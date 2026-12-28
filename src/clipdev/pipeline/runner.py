"""Sequential 12-stage batch pipeline runner with checkpoints, resume, and safe cleanup."""

from __future__ import annotations

import logging
import threading
import time
from pathlib import Path
from typing import Callable

from clipdev.config import ClipDevConfig, get_profile
from clipdev.exceptions import CancelledError, ClipDevError
from clipdev.hardware import ensure_disk_space
from clipdev.integrations.media_tools import (
    find_executable,
    get_tool_version,
    resolve_ffmpeg,
    resolve_ffprobe,
    verify_rendered_clip,
)
from clipdev.integrations.ollama_client import OllamaClient
from clipdev.models import (
    BatchStatus,
    BatchWindow,
    CandidateClip,
    DetectionResult,
    ProgressEvent,
    SourceInfo,
    Stage,
    TranscriptResult,
)
from clipdev.pipeline.audio import select_music_track
from clipdev.pipeline.candidates import discover_candidates
from clipdev.pipeline.captions import generate_ass_captions
from clipdev.pipeline.crop_planner import CropPlan, plan_dynamic_crop, slice_crop_plan_for_clip
from clipdev.pipeline.cutter import refine_boundaries
from clipdev.pipeline.detector import detect_content_profile, find_webcam_box
from clipdev.pipeline.downloader import (
    download_batch_audio,
    download_batch_segment,
    download_clip_slice,
    download_youtube_transcript,
)
from clipdev.pipeline.layout import choose_layout_mode
from clipdev.pipeline.renderer import render_clip
from clipdev.pipeline.selector import assign_unique_filenames, evaluate_candidates, prepare_clips_without_llm
from clipdev.pipeline.tracking import Scene, detect_scenes_list, track_video_faces
from clipdev.pipeline.transcriber import transcribe_media_chunked
from clipdev.storage.cache import (
    compute_config_hash,
    is_checkpoint_valid,
    reconcile_config_hashes,
)
from clipdev.storage.manifest import (
    BatchManifest,
    ManifestStore,
    atomic_write_json,
    read_json,
)
from clipdev.storage.paths import ClipDevPaths, get_paths

logger = logging.getLogger(__name__)

ProgressCallback = Callable[[ProgressEvent], None]
ProfileConfirmCallback = Callable[[DetectionResult], str]


class BatchRunner:
    """Executes all 12 pipeline stages for a single selected batch with full checkpointing."""

    def __init__(
        self,
        cfg: ClipDevConfig | None = None,
        paths: ClipDevPaths | None = None,
        ollama_client: OllamaClient | None = None,
    ) -> None:
        self.cfg = cfg or ClipDevConfig()
        self.paths = paths or get_paths()
        self.paths.ensure_dirs()
        self.store = ManifestStore(self.paths)
        self.ollama = ollama_client or OllamaClient(self.cfg)

    def _stage_hashes(self, profile_override: str = "") -> dict[Stage, str]:
        return {
            Stage.DOWNLOAD: compute_config_hash(
                {
                    "version": 1,
                    "transcript_first": self.cfg.transcript_first_llm,
                    "audio_first": self.cfg.audio_first_youtube,
                }
            ),
            Stage.CONTENT_DETECTION: compute_config_hash(
                {
                    "profile_override": profile_override,
                    "vision": self.cfg.vision.__dict__,
                    "tracking_schema": 1,
                }
            ),
            Stage.TRANSCRIPTION: compute_config_hash(
                {
                    "model": self.cfg.whisper_model,
                    "compute": self.cfg.whisper_compute_type,
                    "device": self.cfg.whisper_device,
                    "chunk_sec": self.cfg.whisper_chunk_sec,
                    "overlap_sec": self.cfg.whisper_overlap_sec,
                }
            ),
            Stage.CANDIDATE_DISCOVERY: compute_config_hash(
                {
                    "max_candidates": self.cfg.default_max_candidates,
                    "min_gap": self.cfg.min_candidate_gap_sec,
                }
            ),
            Stage.LLM_EVALUATION: compute_config_hash(
                {
                    "enabled": self.cfg.enable_llm_evaluation,
                    "provider": self.cfg.llm_provider,
                    "model": self.cfg.ollama_model if self.cfg.llm_provider == "ollama" else self.cfg.openai_compat_model,
                    "max_keep": self.cfg.max_keep_per_batch,
                    "keep_all_valuable": self.cfg.keep_all_valuable,
                }
            ),
            Stage.BOUNDARY_REFINEMENT: compute_config_hash({"profile_override": profile_override}),
            Stage.LAYOUT: compute_config_hash({"profile_override": profile_override}),
            Stage.CAPTIONS: compute_config_hash(self.cfg.caption_style.__dict__),
            Stage.MUSIC: compute_config_hash(self.cfg.music.__dict__),
            Stage.RENDERING: compute_config_hash(
                {
                    "encoder": self.cfg.video_encoder,
                    "crf": self.cfg.video_crf,
                    "preset": self.cfg.video_preset,
                    "audio_bitrate": self.cfg.audio_bitrate,
                    "render_skipped": self.cfg.render_skipped,
                }
            ),
        }

    def _collect_tool_versions(self) -> dict[str, str]:
        versions: dict[str, str] = {}
        try:
            versions["ffmpeg"] = get_tool_version(resolve_ffmpeg(), "-version")
        except ClipDevError:
            versions["ffmpeg"] = "missing"
        try:
            versions["ffprobe"] = get_tool_version(resolve_ffprobe(), "-version")
        except ClipDevError:
            versions["ffprobe"] = "missing"
        ytdlp = find_executable("yt-dlp")
        if ytdlp:
            versions["yt-dlp"] = get_tool_version(ytdlp, "--version")
        return versions

    def run_batch(
        self,
        source: SourceInfo,
        window: BatchWindow,
        profile_override: str = "",
        progress_cb: ProgressCallback | None = None,
        profile_confirm_cb: ProfileConfirmCallback | None = None,
        cancel_event: threading.Event | None = None,
    ) -> BatchManifest:
        def emit(
            stage: Stage,
            message: str,
            completed: int = 0,
            total: int = 0,
            current_item: str = "",
            warning: str = "",
            eta_sec: float | None = None,
        ) -> None:
            if progress_cb:
                progress_cb(
                    ProgressEvent(
                        stage=stage,
                        message=message,
                        completed=completed,
                        total=total,
                        current_item=current_item,
                        warning=warning,
                        eta_sec=eta_sec,
                    )
                )

        def check_cancel() -> None:
            if cancel_event is not None and cancel_event.is_set():
                raise CancelledError("Batch processing cancelled by user.")

        ensure_disk_space(self.paths.output, required_mb=250.0)
        self.store.save_source(source)

        batch_cache = self.paths.batch_cache_dir(source.source_id, window.batch_index)
        clips_dir = self.paths.batch_clips_dir(source.source_id, window.batch_index)
        transcript_path = batch_cache / "transcript.json"
        detection_path = batch_cache / "detection.json"
        captions_dir = batch_cache / "captions"
        captions_dir.mkdir(parents=True, exist_ok=True)

        manifest = self.store.load_batch(source.source_id, window.batch_index) or BatchManifest(
            source_id=source.source_id,
            batch_index=window.batch_index,
            window=window,
        )
        manifest.tool_versions = self._collect_tool_versions()
        manifest.config_snapshot = self.cfg.to_dict()
        manifest.status = BatchStatus.PROCESSING.value
        manifest.last_error = ""

        hashes = self._stage_hashes(profile_override)
        invalidated = reconcile_config_hashes(manifest, hashes)
        if invalidated:
            logger.info("Invalidated checkpoints due to config change: %s", invalidated)
        self.store.save_batch(manifest)

        media_path: Path | None = None
        is_temp_segment = False
        transcript: TranscriptResult | None = None
        detection: DetectionResult | None = None

        try:
            media_duration = max(0.5, window.download_end_sec - window.download_start_sec)
            use_transcript_first = (
                source.source_type == "url"
                and source.has_audio
                and self.cfg.transcript_first_llm
            )
            use_audio_first = (
                source.source_type == "url"
                and source.has_audio
                and (use_transcript_first or self.cfg.audio_first_youtube)
            )
            used_yt_captions = False
            temp_slice_files: list[Path] = []

            # STAGE 1/12: Fetch transcript (fastest), audio-only, or video segment
            check_cancel()
            dl_cp = manifest.checkpoints.get(Stage.DOWNLOAD.value)
            if is_checkpoint_valid(manifest, Stage.DOWNLOAD, hashes[Stage.DOWNLOAD]) and dl_cp:
                media_path = Path(dl_cp.artifact_path)
                used_yt_captions = bool(dl_cp.details.get("yt_captions", False))
                emit(Stage.DOWNLOAD, f"Reusing cached {window.label} source.", 1, 1)
            else:
                yt_tr: TranscriptResult | None = None
                if use_transcript_first:
                    emit(Stage.DOWNLOAD, f"Fetching YouTube captions for {window.label}...")
                    yt_tr = download_youtube_transcript(source, window, batch_cache, cancel_event=cancel_event)

                if yt_tr is not None:
                    used_yt_captions = True
                    transcript = yt_tr
                    atomic_write_json(transcript_path, yt_tr.to_dict())
                    media_path = transcript_path
                    manifest.set_checkpoint(
                        Stage.DOWNLOAD.value,
                        True,
                        hashes[Stage.DOWNLOAD],
                        str(transcript_path),
                        details={"yt_captions": True},
                    )
                    manifest.set_checkpoint(
                        Stage.TRANSCRIPTION.value,
                        True,
                        hashes[Stage.TRANSCRIPTION],
                        str(transcript_path),
                    )
                    self.store.save_batch(manifest)
                    emit(
                        Stage.DOWNLOAD,
                        f"Fetched YouTube captions ({len(yt_tr.segments)} cues; no full video download).",
                        1,
                        1,
                    )
                elif use_audio_first:
                    emit(Stage.DOWNLOAD, f"No YT captions found; downloading {window.label} audio track...")
                    media_path = download_batch_audio(
                        source,
                        window,
                        batch_cache,
                        cancel_event=cancel_event,
                        progress_cb=lambda msg: emit(Stage.DOWNLOAD, msg),
                        concurrent_fragments=self.cfg.yt_dlp_concurrent_fragments,
                    )
                    manifest.set_checkpoint(Stage.DOWNLOAD.value, True, hashes[Stage.DOWNLOAD], str(media_path))
                    self.store.save_batch(manifest)
                    emit(Stage.DOWNLOAD, f"{window.label} audio ready.", 1, 1)
                else:
                    emit(Stage.DOWNLOAD, f"Preparing {window.label} media window...")
                    media_path = download_batch_segment(
                        source,
                        window,
                        batch_cache,
                        cancel_event=cancel_event,
                        progress_cb=lambda msg: emit(Stage.DOWNLOAD, msg),
                        concurrent_fragments=self.cfg.yt_dlp_concurrent_fragments,
                    )
                    manifest.set_checkpoint(Stage.DOWNLOAD.value, True, hashes[Stage.DOWNLOAD], str(media_path))
                    self.store.save_batch(manifest)
                    emit(Stage.DOWNLOAD, f"{window.label} segment ready.", 1, 1)

            is_temp_segment = media_path.parent == batch_cache and media_path != transcript_path

            # STAGE 2/12: Chunked transcription (skipped when YouTube captions were already loaded)
            check_cancel()
            if transcript is None:
                emit(Stage.TRANSCRIPTION, "Transcribing speech with word timestamps...")
                if is_checkpoint_valid(manifest, Stage.TRANSCRIPTION, hashes[Stage.TRANSCRIPTION]) and transcript_path.is_file():
                    try:
                        transcript = TranscriptResult.from_dict(read_json(transcript_path))
                        emit(
                            Stage.TRANSCRIPTION,
                            f"Reusing cached transcript ({len(transcript.segments)} segments).",
                            1,
                            1,
                        )
                    except Exception as exc:
                        logger.warning("Corrupt transcript cache detected (%s); regenerating.", exc)
                        transcript = None
                if transcript is None:
                    transcript = transcribe_media_chunked(
                        media_path=media_path,
                        media_duration_sec=media_duration,
                        source_offset_sec=window.download_start_sec,
                        cfg=self.cfg,
                        has_audio=source.has_audio,
                        progress_cb=lambda c, t, msg: emit(Stage.TRANSCRIPTION, msg, c, t),
                        cancel_event=cancel_event,
                    )
                    atomic_write_json(transcript_path, transcript.to_dict())
                    manifest.set_checkpoint(
                        Stage.TRANSCRIPTION.value, True, hashes[Stage.TRANSCRIPTION], str(transcript_path)
                    )
                    self.store.save_batch(manifest)
                    emit(Stage.TRANSCRIPTION, f"Transcribed {len(transcript.all_words())} words.", 1, 1)

            # STAGE 3/12: Content detection + scene boundary detection + scene-aware face tracking (reuses transcript.speech_ratio)
            check_cancel()
            emit(Stage.CONTENT_DETECTION, "Detecting content type, scenes, and face tracks...")
            scenes: list[Scene] = []
            batch_crop_plan: CropPlan | None = None
            tracking_stats: dict[str, object] = {}
            if is_checkpoint_valid(manifest, Stage.CONTENT_DETECTION, hashes[Stage.CONTENT_DETECTION]) and detection_path.is_file():
                det_raw = read_json(detection_path)
                detection = DetectionResult.from_dict(det_raw)
                raw_scenes = det_raw.get("scenes", [])
                for idx_s, s in enumerate(raw_scenes, start=1):
                    if isinstance(s, dict):
                        scenes.append(Scene.from_dict(s))
                    elif isinstance(s, list) and len(s) == 2:
                        scenes.append(Scene(scene_id=idx_s, start_time=float(s[0]), end_time=float(s[1])))
                cp_raw = det_raw.get("crop_plan")
                if isinstance(cp_raw, dict):
                    batch_crop_plan = CropPlan.from_dict(cp_raw)
                tracking_stats = dict(det_raw.get("tracking_stats", {}))
                manifest.detection = detection
                if not manifest.profile:
                    manifest.profile = profile_override or detection.profile
                emit(Stage.CONTENT_DETECTION, f"Reusing detected profile: {manifest.profile}", 1, 1)
            else:
                chosen_profile = profile_override
                chosen_prof_obj = get_profile(chosen_profile) if chosen_profile else None

                if chosen_profile and chosen_prof_obj is not None:
                    # User explicitly selected the video category: skip profile classification
                    # and run ONLY the visual work required for that specific layout.
                    if chosen_prof_obj.layout_mode == "blur_background":
                        detection = DetectionResult(
                            profile=chosen_profile,
                            confidence=1.0,
                            reason=f"User selected '{chosen_profile}'; skipped visual detection.",
                            speech_ratio=round(transcript.speech_ratio, 4),
                            needs_confirmation=False,
                        )
                        scenes = []
                        emit(Stage.CONTENT_DETECTION, f"Using '{chosen_profile}' directly (skipped detection).", 1, 1)
                    elif chosen_prof_obj.layout_mode == "facecam_stack":
                        if use_audio_first:
                            # Video slices haven't been downloaded yet; webcam_box will be located on the first clip slice.
                            detection = DetectionResult(
                                profile=chosen_profile,
                                confidence=1.0,
                                reason=f"User selected '{chosen_profile}'; webcam check deferred to clip slices.",
                                speech_ratio=round(transcript.speech_ratio, 4),
                                needs_confirmation=False,
                            )
                        else:
                            webcam_box, backend = find_webcam_box(media_path, sample_count=8, paths=self.paths)
                            detection = DetectionResult(
                                profile=chosen_profile,
                                confidence=1.0,
                                reason=f"User selected '{chosen_profile}'; located corner webcam ({backend}).",
                                webcam_box=webcam_box,
                                speech_ratio=round(transcript.speech_ratio, 4),
                                needs_confirmation=False,
                            )
                        scenes = []
                    else:
                        # face_crop (talking_head / podcast): skip ALL full-video detection/tracking in Stage 3;
                        # scene detection + YuNet face tracking runs per-slice during rendering (only on selected clips).
                        detection = DetectionResult(
                            profile=chosen_profile,
                            confidence=1.0,
                            reason=f"User selected '{chosen_profile}'; face tracking deferred to selected clip slices.",
                            speech_ratio=round(transcript.speech_ratio, 4),
                            needs_confirmation=False,
                        )
                        scenes = []
                        emit(Stage.CONTENT_DETECTION, f"Using '{chosen_profile}' directly (tracking deferred to slices).", 1, 1)
                elif use_audio_first:
                    # Audio-first auto-detect: pick initial profile from metadata + speech_ratio;
                    # visual scene/face detection runs later on each downloaded clip slice.
                    title_cat = f"{source.title} {source.category}".lower()
                    if any(k in title_cat for k in ("podcast", "interview", "episode", "ep.", "talk show")):
                        inferred = "podcast"
                        reason = "Audio-first metadata hint (podcast/interview); visual detection deferred to clip slices."
                    elif any(k in title_cat for k in ("gameplay", "walkthrough", "playthrough", "speedrun", "horror", "game")):
                        inferred = "facecam_stream"
                        reason = "Audio-first metadata hint (gameplay/stream); visual detection deferred to clip slices."
                    elif transcript.speech_ratio >= 0.55:
                        inferred = "talking_head"
                        reason = f"Audio-first speech ratio {transcript.speech_ratio:.0%}; visual detection deferred to clip slices."
                    else:
                        inferred = "gameplay"
                        reason = f"Audio-first default (speech ratio {transcript.speech_ratio:.0%}); visual detection deferred to clip slices."
                    detection = DetectionResult(
                        profile=inferred,
                        confidence=0.6,
                        reason=reason,
                        speech_ratio=transcript.speech_ratio,
                    )
                    scenes = []
                else:
                    detection = detect_content_profile(
                        media_path,
                        source,
                        speech_ratio=transcript.speech_ratio,
                        paths=self.paths,
                    )
                    scenes = detect_scenes_list(
                        media_path,
                        source_offset_sec=window.download_start_sec,
                        duration_sec=media_duration,
                        detector_mode=self.cfg.vision.scene_detector,
                    )
                if not chosen_profile:
                    chosen_profile = detection.profile
                    if profile_confirm_cb is not None:
                        confirmed = profile_confirm_cb(detection)
                        if confirmed is None:
                            raise CancelledError("Profile confirmation cancelled by user.")
                        chosen_profile = confirmed or detection.profile
                manifest.profile = chosen_profile
                manifest.detection = detection

                # Run temporal face tracking + dynamic crop planning on the full video ONLY for local files
                # (all YouTube URLs run face tracking strictly per-slice during rendering at analysis_fps).
                chosen_prof_obj = get_profile(chosen_profile)
                if not use_audio_first and chosen_prof_obj.layout_mode == "face_crop":
                    is_podcast_profile = chosen_prof_obj.name == "podcast"
                    scenes, frame_tracks, tracking_stats = track_video_faces(
                        media_path=media_path,
                        scenes=scenes,
                        source_offset_sec=window.download_start_sec,
                        analysis_fps=self.cfg.vision.analysis_fps,
                        analysis_width=self.cfg.vision.analysis_width,
                        confidence_threshold=self.cfg.vision.detection_confidence,
                        max_faces=self.cfg.vision.maximum_faces,
                        tracker_max_age=self.cfg.vision.tracker_max_age,
                        paths=self.paths,
                        measure_mouth_activity=is_podcast_profile,
                    )
                    if tracking_stats.get("available"):
                        batch_crop_plan = plan_dynamic_crop(
                            source_width=int(tracking_stats["source_width"]),
                            source_height=int(tracking_stats["source_height"]),
                            scenes=scenes,
                            frame_tracks=frame_tracks,
                            smoothing_strength=self.cfg.vision.smoothing_strength,
                            min_confidence=max(0.4, self.cfg.vision.detection_confidence - 0.05),
                            speaker_switching=is_podcast_profile,
                        )

                det_payload = detection.to_dict()
                det_payload["scenes"] = [s.to_dict() for s in scenes]
                det_payload["tracking_stats"] = tracking_stats
                det_payload["crop_plan"] = batch_crop_plan.to_dict() if batch_crop_plan else None
                atomic_write_json(detection_path, det_payload)
                manifest.set_checkpoint(
                    Stage.CONTENT_DETECTION.value,
                    True,
                    hashes[Stage.CONTENT_DETECTION],
                    str(detection_path),
                    details={
                        "scene_count": len(scenes),
                        "detector_backend": str(tracking_stats.get("detector_backend", "")),
                        "crop_keyframes": len(batch_crop_plan.keyframes) if batch_crop_plan else 0,
                    },
                )
                self.store.save_batch(manifest)
                emit(
                    Stage.CONTENT_DETECTION,
                    f"Profile: {chosen_profile} — {detection.reason} ({len(scenes)} scene(s))",
                    1,
                    1,
                )

            profile = get_profile(manifest.profile)

            # STAGE 4 & 5/12: Whole-batch 1-call LLM selection (transcript-first) OR classic discovery
            check_cancel()
            if use_transcript_first and transcript is not None and transcript.segments:
                if is_checkpoint_valid(manifest, Stage.CANDIDATE_DISCOVERY, hashes[Stage.CANDIDATE_DISCOVERY], require_artifact=False) and manifest.clips:
                    assign_unique_filenames(manifest.clips)
                    emit(Stage.CANDIDATE_DISCOVERY, f"Reusing {len(manifest.clips)} selected moments.", 1, 1)
                else:
                    emit(Stage.LLM_EVALUATION, f"Analyzing full {window.label} transcript with 1 LLM call...")
                    selected_moments = []
                    try:
                        selected_moments = self.ollama.select_viral_moments(
                            segments=transcript.segments,
                            window_start_sec=window.download_start_sec,
                            window_end_sec=window.download_end_sec,
                            profile_label=profile.label,
                            source_title=source.title,
                            min_dur_sec=profile.min_duration_sec,
                            max_dur_sec=profile.max_duration_sec,
                            max_moments=min(12, max(6, profile.max_candidates)),
                        )
                    except Exception as exc:
                        logger.warning("Whole-batch LLM selection failed (%s); falling back to signal discovery.", exc)
                        manifest.warnings.append(f"LLM selection unavailable ({exc}); used audio/transcript signals.")

                    if selected_moments:
                        candidates = []
                        for idx_m, m in enumerate(selected_moments, start=1):
                            if not window.contains_midpoint(m.start_sec, m.end_sec):
                                continue
                            candidates.append(
                                CandidateClip(
                                    id=f"batch_{window.batch_index}_cand_{idx_m:03d}",
                                    batch_index=window.batch_index,
                                    start_sec=m.start_sec,
                                    end_sec=m.end_sec,
                                    decision="keep",
                                    title=m.title,
                                    mood=m.mood,
                                    signals=["llm_selected"],
                                    transcript_excerpt=transcript.text_in_range(m.start_sec, m.end_sec),
                                )
                            )
                        assign_unique_filenames(candidates)
                        manifest.clips = candidates
                        emit(
                            Stage.LLM_EVALUATION,
                            f"LLM selected {len(candidates)} attention-holding clip(s) across {window.label}.",
                            1,
                            1,
                        )
                    else:
                        # Safe fallback: never leave the user with zero clips if LLM returned empty/failed
                        candidates = discover_candidates(
                            media_path=media_path,
                            media_duration_sec=media_duration,
                            batch_window=window,
                            transcript=transcript,
                            profile=profile,
                            has_audio=source.has_audio and media_path != transcript_path,
                        )
                        prepare_clips_without_llm(candidates)
                        manifest.clips = candidates
                        emit(
                            Stage.CANDIDATE_DISCOVERY,
                            f"Selected {len(candidates)} candidate clip(s) via fallback signals.",
                            1,
                            1,
                        )

                    manifest.set_checkpoint(Stage.CANDIDATE_DISCOVERY.value, True, hashes[Stage.CANDIDATE_DISCOVERY])
                    manifest.set_checkpoint(Stage.LLM_EVALUATION.value, True, hashes[Stage.LLM_EVALUATION])
                    self.store.save_batch(manifest)
            else:
                emit(Stage.CANDIDATE_DISCOVERY, "Discovering candidate moments...")
                if is_checkpoint_valid(manifest, Stage.CANDIDATE_DISCOVERY, hashes[Stage.CANDIDATE_DISCOVERY], require_artifact=False) and manifest.clips:
                    emit(Stage.CANDIDATE_DISCOVERY, f"Reusing {len(manifest.clips)} candidates.", 1, 1)
                else:
                    candidates = discover_candidates(
                        media_path=media_path,
                        media_duration_sec=media_duration,
                        batch_window=window,
                        transcript=transcript,
                        profile=profile,
                        has_audio=source.has_audio,
                    )
                    manifest.clips = candidates
                    manifest.set_checkpoint(Stage.CANDIDATE_DISCOVERY.value, True, hashes[Stage.CANDIDATE_DISCOVERY])
                    self.store.save_batch(manifest)
                    emit(Stage.CANDIDATE_DISCOVERY, f"Found {len(candidates)} candidate moments.", 1, 1)

                # STAGE 5/12: Fast clip prep (no LLM) OR optional LLM evaluation
                check_cancel()
                if not self.cfg.enable_llm_evaluation:
                    emit(Stage.LLM_EVALUATION, f"Skipping LLM evaluation; keeping all {len(manifest.clips)} clip(s).")
                    prepare_clips_without_llm(manifest.clips)
                    manifest.set_checkpoint(Stage.LLM_EVALUATION.value, True, hashes[Stage.LLM_EVALUATION])
                    self.store.save_batch(manifest)
                    emit(Stage.LLM_EVALUATION, f"Prepared {len(manifest.clips)} clip(s) (LLM skipped).", 1, 1)
                elif not is_checkpoint_valid(manifest, Stage.LLM_EVALUATION, hashes[Stage.LLM_EVALUATION], require_artifact=False):
                    emit(Stage.LLM_EVALUATION, "Evaluating candidates with LLM...")
                    evaluate_candidates(
                        candidates=manifest.clips,
                        client=self.ollama,
                        profile=profile,
                        source_title=source.title,
                        max_keep=len(manifest.clips) if self.cfg.keep_all_valuable else self.cfg.max_keep_per_batch,
                        progress_cb=lambda c, t, msg: emit(Stage.LLM_EVALUATION, msg, c, t),
                        cancel_event=cancel_event,
                    )
                    if self.cfg.keep_all_valuable:
                        for cand in manifest.clips:
                            cand.decision = "keep"
                            cand.capped_from_keep = False
                    manifest.set_checkpoint(Stage.LLM_EVALUATION.value, True, hashes[Stage.LLM_EVALUATION])
                    self.store.save_batch(manifest)
                else:
                    if self.cfg.keep_all_valuable:
                        for cand in manifest.clips:
                            cand.decision = "keep"
                            cand.capped_from_keep = False
                    assign_unique_filenames(manifest.clips)
                    emit(Stage.LLM_EVALUATION, "Reusing saved LLM decisions.", 1, 1)

            # STAGE 6/12: Boundary refinement
            check_cancel()
            emit(Stage.BOUNDARY_REFINEMENT, "Refining word-safe clip boundaries...")
            if not is_checkpoint_valid(manifest, Stage.BOUNDARY_REFINEMENT, hashes[Stage.BOUNDARY_REFINEMENT], require_artifact=False):
                for cand in manifest.clips:
                    ns, ne = refine_boundaries(
                        cand.start_sec,
                        cand.end_sec,
                        window.download_start_sec,
                        window.download_end_sec,
                        transcript,
                        profile,
                    )
                    cand.start_sec = ns
                    cand.end_sec = ne
                manifest.set_checkpoint(Stage.BOUNDARY_REFINEMENT.value, True, hashes[Stage.BOUNDARY_REFINEMENT])
                self.store.save_batch(manifest)
            emit(Stage.BOUNDARY_REFINEMENT, f"Refined {len(manifest.clips)} clip boundaries.", 1, 1)

            # STAGE 7/12: Layout preparation
            check_cancel()
            emit(Stage.LAYOUT, "Preparing 9:16 vertical layouts...")
            if not is_checkpoint_valid(manifest, Stage.LAYOUT, hashes[Stage.LAYOUT], require_artifact=False):
                det_face = detection.primary_face_box if detection else None
                det_cam = detection.webcam_box if detection else None
                for cand in manifest.clips:
                    mode, note = choose_layout_mode(profile.layout_mode, det_face, det_cam)
                    cand.layout_mode = mode
                    cand.face_box = det_face
                    cand.webcam_box = det_cam
                    # Suppress premature fallback warning when face tracking / webcam check is deferred to clip slices
                    deferred_visual = profile.layout_mode in ("face_crop", "facecam_stack") and (
                        use_audio_first or bool(profile_override)
                    )
                    if note and not deferred_visual and note not in manifest.warnings:
                        manifest.warnings.append(note)
                manifest.set_checkpoint(Stage.LAYOUT.value, True, hashes[Stage.LAYOUT])
                self.store.save_batch(manifest)
            emit(Stage.LAYOUT, "Layouts ready.", 1, 1)

            # STAGE 8/12: Caption generation
            check_cancel()
            emit(Stage.CAPTIONS, "Generating word-highlighted ASS captions...")
            if not is_checkpoint_valid(manifest, Stage.CAPTIONS, hashes[Stage.CAPTIONS], require_artifact=False):
                all_words = transcript.all_words() if transcript else []
                for cand in manifest.clips:
                    ass_out = captions_dir / f"{cand.id}.ass"
                    created = generate_ass_captions(
                        words=all_words,
                        clip_start_sec=cand.start_sec,
                        clip_end_sec=cand.end_sec,
                        output_path=ass_out,
                        style_cfg=self.cfg.caption_style,
                    )
                    cand.caption_path = str(created) if created else ""
                manifest.set_checkpoint(Stage.CAPTIONS.value, True, hashes[Stage.CAPTIONS])
                self.store.save_batch(manifest)
            emit(Stage.CAPTIONS, "Captions prepared.", 1, 1)

            # STAGE 9/12: Optional mood-matched background music
            check_cancel()
            emit(Stage.MUSIC, "Selecting optional mood-matched music...")
            if not is_checkpoint_valid(manifest, Stage.MUSIC, hashes[Stage.MUSIC], require_artifact=False):
                missing_moods: set[str] = set()
                for cand in manifest.clips:
                    if not self.cfg.music.enabled:
                        cand.music_path = ""
                        continue
                    track = select_music_track(cand.mood, paths=self.paths)
                    cand.music_path = str(track) if track else ""
                    if track is None:
                        missing_moods.add(cand.mood)
                for m in sorted(missing_moods):
                    msg = f"No instrumental track found in ~/.clipdev/music/{m}/; rendering {m} clips without music."
                    if msg not in manifest.warnings:
                        manifest.warnings.append(msg)
                manifest.set_checkpoint(Stage.MUSIC.value, True, hashes[Stage.MUSIC])
                self.store.save_batch(manifest)
            emit(Stage.MUSIC, "Music selection complete.", 1, 1)

            # STAGE 10 & 11/12: Render KEEP clips first; render SKIPPED only if render_skipped is enabled
            ordered_clips = sorted(manifest.clips, key=lambda c: (0 if c.decision == "keep" else 1))
            clips_to_render = [c for c in ordered_clips if c.decision == "keep" or self.cfg.render_skipped]
            for skipped_cand in ordered_clips:
                if skipped_cand.decision != "keep" and not self.cfg.render_skipped:
                    skipped_cand.render_status = "skipped_unrendered"
                    skipped_cand.verified = False

            total_clips = len(clips_to_render)
            failed_clips = 0
            render_start_time = time.monotonic()

            for idx, cand in enumerate(clips_to_render):
                check_cancel()
                if not cand.filename:
                    assign_unique_filenames(manifest.clips)
                out_file = clips_dir / cand.filename
                cand.output_path = str(out_file)

                # Skip re-rendering already verified, intact clips when rendering hash hasn't changed
                render_cp = manifest.checkpoints.get(Stage.RENDERING.value)
                hash_unchanged = render_cp is None or not render_cp.config_hash or render_cp.config_hash == hashes[Stage.RENDERING]
                if cand.verified and hash_unchanged and out_file.is_file() and out_file.stat().st_size > 0:
                    recheck = verify_rendered_clip(out_file, expect_audio=source.has_audio)
                    if recheck.valid:
                        emit(Stage.RENDERING, f"Already verified: {cand.filename}", idx + 1, total_clips, cand.title)
                        continue
                    logger.warning("Corrupt rendered clip detected (%s: %s); re-rendering.", out_file, recheck.error)
                    cand.verified = False
                    cand.render_status = "pending"

                elapsed = time.monotonic() - render_start_time
                eta = ((elapsed / idx) * (total_clips - idx)) if idx > 0 else None
                emit(
                    Stage.RENDERING,
                    f"Rendering {idx + 1}/{total_clips}: {cand.title or cand.id}",
                    idx,
                    total_clips,
                    cand.title or cand.id,
                    eta_sec=eta,
                )

                clip_source_video = media_path
                clip_start_in_source = max(0.0, cand.start_sec - window.download_start_sec)
                clip_crop_plan: CropPlan | None = None
                effective_layout = cand.layout_mode or profile.layout_mode
                clip_face_box = cand.face_box
                clip_webcam_box = cand.webcam_box

                try:
                    if use_audio_first:
                        pad = 2.0
                        slice_start = max(window.download_start_sec, cand.start_sec - pad)
                        slice_end = min(window.download_end_sec, cand.end_sec + pad)
                        slice_path = batch_cache / f"slice_{cand.id}.mp4"
                        emit(Stage.RENDERING, f"Downloading clip slice {idx + 1}/{total_clips}: {cand.title or cand.id}", idx, total_clips, cand.title or cand.id)
                        clip_source_video = download_clip_slice(
                            source=source,
                            start_sec=slice_start,
                            end_sec=slice_end,
                            target_path=slice_path,
                            cancel_event=cancel_event,
                            progress_cb=lambda msg: emit(Stage.RENDERING, msg, idx, total_clips, cand.title or cand.id),
                            concurrent_fragments=self.cfg.yt_dlp_concurrent_fragments,
                        )
                        temp_slice_files.append(clip_source_video)
                        clip_start_in_source = max(0.0, cand.start_sec - slice_start)

                        # If YouTube auto-captions were used, run fast Whisper ONLY on this short slice
                        # so animated word-highlighted captions are tightly synced.
                        if used_yt_captions and source.has_audio:
                            try:
                                slice_dur_for_asr = max(1.0, slice_end - slice_start)
                                slice_tr = transcribe_media_chunked(
                                    media_path=clip_source_video,
                                    media_duration_sec=slice_dur_for_asr,
                                    source_offset_sec=slice_start,
                                    cfg=self.cfg,
                                    has_audio=True,
                                    cancel_event=cancel_event,
                                )
                                slice_words = slice_tr.all_words()
                                if slice_words:
                                    ass_out = captions_dir / f"{cand.id}.ass"
                                    created = generate_ass_captions(
                                        words=slice_words,
                                        clip_start_sec=cand.start_sec,
                                        clip_end_sec=cand.end_sec,
                                        output_path=ass_out,
                                        style_cfg=self.cfg.caption_style,
                                    )
                                    cand.caption_path = str(created) if created else ""
                            except CancelledError:
                                raise
                            except Exception as exc:
                                logger.warning("Per-slice caption sync failed for %s: %s", cand.id, exc)

                        # Run lightweight visual detection ONLY on this short clip slice
                        if profile.layout_mode == "facecam_stack" and clip_webcam_box is None:
                            # Always probe THIS slice first so a different webcam position isn't masked
                            # by a cached box from an earlier clip; fall back to cached box only if None.
                            found_cam, _ = find_webcam_box(clip_source_video, sample_count=8, paths=self.paths)
                            if found_cam is not None:
                                clip_webcam_box = found_cam
                                if manifest.detection is not None and manifest.detection.webcam_box is None:
                                    manifest.detection.webcam_box = found_cam
                            elif manifest.detection and manifest.detection.webcam_box:
                                clip_webcam_box = manifest.detection.webcam_box
                            cand.webcam_box = clip_webcam_box
                            effective_layout, note = choose_layout_mode("facecam_stack", clip_face_box, clip_webcam_box)
                            cand.layout_mode = effective_layout
                            if note and note not in manifest.warnings:
                                manifest.warnings.append(note)
                        if profile.layout_mode == "face_crop":
                            effective_layout = "face_crop"
                            is_podcast_profile = profile.name == "podcast"
                            slice_dur = max(0.5, slice_end - slice_start)
                            slice_scenes = detect_scenes_list(
                                clip_source_video,
                                source_offset_sec=slice_start,
                                duration_sec=slice_dur,
                                detector_mode=self.cfg.vision.scene_detector,
                            )
                            slice_scenes, frame_tracks, slice_stats = track_video_faces(
                                media_path=clip_source_video,
                                scenes=slice_scenes,
                                source_offset_sec=slice_start,
                                analysis_fps=self.cfg.vision.analysis_fps,
                                analysis_width=self.cfg.vision.analysis_width,
                                confidence_threshold=self.cfg.vision.detection_confidence,
                                max_faces=self.cfg.vision.maximum_faces,
                                tracker_max_age=self.cfg.vision.tracker_max_age,
                                paths=self.paths,
                                measure_mouth_activity=is_podcast_profile,
                            )
                            if slice_stats.get("available"):
                                clip_crop_plan = plan_dynamic_crop(
                                    source_width=int(slice_stats["source_width"]),
                                    source_height=int(slice_stats["source_height"]),
                                    scenes=slice_scenes,
                                    frame_tracks=frame_tracks,
                                    smoothing_strength=self.cfg.vision.smoothing_strength,
                                    min_confidence=max(0.4, self.cfg.vision.detection_confidence - 0.05),
                                    speaker_switching=is_podcast_profile,
                                )
                                clip_crop_plan = slice_crop_plan_for_clip(clip_crop_plan, cand.start_sec, cand.end_sec)
                                if clip_crop_plan.fallback_mode == "blur_background":
                                    effective_layout = "blur_background"
                            if clip_crop_plan is None or not clip_crop_plan.keyframes:
                                note = "No face detected in clip slice; using centered 9:16 crop fallback."
                                if note not in manifest.warnings:
                                    manifest.warnings.append(note)
                    elif effective_layout == "face_crop" and batch_crop_plan is not None:
                        clip_crop_plan = slice_crop_plan_for_clip(batch_crop_plan, cand.start_sec, cand.end_sec)
                        if clip_crop_plan.fallback_mode == "blur_background":
                            effective_layout = "blur_background"

                    ver, r_warnings = render_clip(
                        source_video=clip_source_video,
                        output_path=out_file,
                        clip_start_in_source_sec=clip_start_in_source,
                        duration_sec=cand.duration_sec,
                        layout_mode=effective_layout,
                        face_box=clip_face_box,
                        webcam_box=clip_webcam_box,
                        facecam_ratio=profile.facecam_ratio,
                        subtitle_path=Path(cand.caption_path) if cand.caption_path else None,
                        music_path=Path(cand.music_path) if cand.music_path else None,
                        cfg=self.cfg,
                        clip_fade_sec=profile.audio_fade_sec,
                        cancel_event=cancel_event,
                        crop_plan=clip_crop_plan,
                    )
                    for w in r_warnings:
                        if w not in manifest.warnings:
                            manifest.warnings.append(w)
                    cand.verified = ver.valid
                    cand.render_status = "verified" if ver.valid else "failed"
                    cand.error = ver.error
                except CancelledError:
                    raise
                except Exception as exc:
                    cand.verified = False
                    cand.render_status = "failed"
                    cand.error = str(exc)
                    failed_clips += 1
                    logger.error("Failed rendering candidate %s: %s", cand.id, exc)

                self.store.save_batch(manifest)
                emit(Stage.RENDERING, f"Finished {cand.filename}", idx + 1, total_clips, cand.title or cand.id)

            manifest.set_checkpoint(Stage.RENDERING.value, failed_clips == 0, hashes[Stage.RENDERING])

            # STAGE 11/12: Final verification pass
            emit(Stage.VERIFICATION, "Verifying all rendered clips...")
            all_verified = True
            for cand in manifest.clips:
                if cand.render_status == "skipped_unrendered":
                    continue
                out_p = Path(cand.output_path) if cand.output_path else (clips_dir / cand.filename)
                if not cand.verified or not out_p.is_file():
                    if out_p.is_file():
                        vr = verify_rendered_clip(out_p, expect_audio=source.has_audio)
                        cand.verified = vr.valid
                        cand.render_status = "verified" if vr.valid else "failed"
                        cand.error = vr.error
                    if not cand.verified:
                        all_verified = False
            manifest.set_checkpoint(Stage.VERIFICATION.value, all_verified, hashes[Stage.RENDERING])

            # STAGE 12/12: Commit manifest and conditional cleanup
            emit(Stage.SAVING, "Saving manifest...")
            if all_verified:
                manifest.status = BatchStatus.DONE.value
                manifest.set_checkpoint(Stage.SAVING.value, True)
            else:
                manifest.status = BatchStatus.FAILED.value
                manifest.last_error = f"{failed_clips or 'One or more'} clip(s) failed rendering or verification."
                manifest.set_checkpoint(Stage.SAVING.value, False, error=manifest.last_error)
            self.store.save_batch(manifest)

            # Cleanup temporary downloaded batch and clip slices only after safe commit and full verification
            if all_verified and not self.cfg.keep_temp_batch:
                if is_temp_segment and media_path.exists():
                    try:
                        media_path.unlink()
                        logger.info("Cleaned up temporary batch segment: %s", media_path)
                    except OSError as exc:
                        logger.warning("Could not delete temporary segment %s: %s", media_path, exc)
                for sp in temp_slice_files:
                    if sp.exists():
                        try:
                            sp.unlink()
                        except OSError:
                            pass

            emit(Stage.SAVING, f"Complete: {manifest.status_display()}", 1, 1)
            return manifest

        except CancelledError:
            manifest.status = BatchStatus.PAUSED.value
            manifest.last_error = "Cancelled by user; progress preserved for resume."
            self.store.save_batch(manifest)
            raise
        except Exception as exc:
            manifest.status = BatchStatus.FAILED.value
            manifest.last_error = str(exc)
            self.store.save_batch(manifest)
            raise
