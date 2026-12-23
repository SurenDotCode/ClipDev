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
from clipdev.pipeline.detector import detect_content_profile
from clipdev.pipeline.downloader import download_batch_segment
from clipdev.pipeline.layout import choose_layout_mode
from clipdev.pipeline.renderer import render_clip
from clipdev.pipeline.selector import assign_unique_filenames, evaluate_candidates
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
            Stage.DOWNLOAD: compute_config_hash({"version": 1}),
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
                    "provider": self.cfg.llm_provider,
                    "model": self.cfg.ollama_model if self.cfg.llm_provider == "ollama" else self.cfg.openai_compat_model,
                    "max_keep": self.cfg.max_keep_per_batch,
                }
            ),
            Stage.BOUNDARY_REFINEMENT: compute_config_hash({"profile_override": profile_override}),
            Stage.LAYOUT: compute_config_hash({"profile_override": profile_override}),
            Stage.CAPTIONS: compute_config_hash(self.cfg.caption_style.__dict__),
            Stage.MUSIC: compute_config_hash(self.cfg.music.__dict__),
            Stage.RENDERING: compute_config_hash(
                {
                    "crf": self.cfg.video_crf,
                    "preset": self.cfg.video_preset,
                    "audio_bitrate": self.cfg.audio_bitrate,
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
            # STAGE 1/12: Download or extract selected batch window
            check_cancel()
            emit(Stage.DOWNLOAD, f"Preparing {window.label} media window...")
            dl_cp = manifest.checkpoints.get(Stage.DOWNLOAD.value)
            if is_checkpoint_valid(manifest, Stage.DOWNLOAD, hashes[Stage.DOWNLOAD]) and dl_cp:
                media_path = Path(dl_cp.artifact_path)
                emit(Stage.DOWNLOAD, f"Reusing cached {window.label} segment.", 1, 1)
            else:
                media_path = download_batch_segment(
                    source,
                    window,
                    batch_cache,
                    cancel_event=cancel_event,
                    progress_cb=lambda msg: emit(Stage.DOWNLOAD, msg),
                )
                manifest.set_checkpoint(Stage.DOWNLOAD.value, True, hashes[Stage.DOWNLOAD], str(media_path))
                self.store.save_batch(manifest)
                emit(Stage.DOWNLOAD, f"{window.label} segment ready.", 1, 1)

            is_temp_segment = media_path.parent == batch_cache
            media_duration = max(0.5, window.download_end_sec - window.download_start_sec)

            # STAGE 2/12: Chunked transcription (runs before content detection so real speech_ratio is available once)
            check_cancel()
            emit(Stage.TRANSCRIPTION, "Transcribing speech with word timestamps...")
            transcript = None
            if is_checkpoint_valid(manifest, Stage.TRANSCRIPTION, hashes[Stage.TRANSCRIPTION]) and transcript_path.is_file():
                try:
                    transcript = TranscriptResult.from_dict(read_json(transcript_path))
                    emit(Stage.TRANSCRIPTION, f"Reusing cached transcript ({len(transcript.all_words())} words).", 1, 1)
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
                chosen_profile = profile_override or detection.profile
                if not profile_override and profile_confirm_cb is not None:
                    confirmed = profile_confirm_cb(detection)
                    if confirmed is None:
                        raise CancelledError("Profile confirmation cancelled by user.")
                    chosen_profile = confirmed or detection.profile
                manifest.profile = chosen_profile
                manifest.detection = detection

                # Run temporal face tracking + dynamic crop planning only for face_crop profiles
                chosen_prof_obj = get_profile(chosen_profile)
                if chosen_prof_obj.layout_mode == "face_crop":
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
                    )
                    if tracking_stats.get("available"):
                        batch_crop_plan = plan_dynamic_crop(
                            source_width=int(tracking_stats["source_width"]),
                            source_height=int(tracking_stats["source_height"]),
                            scenes=scenes,
                            frame_tracks=frame_tracks,
                            smoothing_strength=self.cfg.vision.smoothing_strength,
                            min_confidence=max(0.4, self.cfg.vision.detection_confidence - 0.05),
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

            # STAGE 4/12: Candidate discovery
            check_cancel()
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

            # STAGE 5/12: Binary Ollama KEEP/SKIP evaluation
            check_cancel()
            emit(Stage.LLM_EVALUATION, "Evaluating candidates with LLM...")
            if not is_checkpoint_valid(manifest, Stage.LLM_EVALUATION, hashes[Stage.LLM_EVALUATION], require_artifact=False):
                evaluate_candidates(
                    candidates=manifest.clips,
                    client=self.ollama,
                    profile=profile,
                    source_title=source.title,
                    max_keep=self.cfg.max_keep_per_batch,
                    progress_cb=lambda c, t, msg: emit(Stage.LLM_EVALUATION, msg, c, t),
                    cancel_event=cancel_event,
                )
                manifest.set_checkpoint(Stage.LLM_EVALUATION.value, True, hashes[Stage.LLM_EVALUATION])
                self.store.save_batch(manifest)
            else:
                assign_unique_filenames(manifest.clips)
                emit(Stage.LLM_EVALUATION, "Reusing saved LLM KEEP/SKIP decisions.", 1, 1)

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
                    if note and note not in manifest.warnings:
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

            # STAGE 10 & 11/12: Render and verify EVERY candidate (KEEP + SKIPPED)
            total_clips = len(manifest.clips)
            failed_clips = 0
            render_start_time = time.monotonic()

            for idx, cand in enumerate(manifest.clips):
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

                clip_start_in_source = max(0.0, cand.start_sec - window.download_start_sec)
                clip_crop_plan: CropPlan | None = None
                effective_layout = cand.layout_mode or profile.layout_mode
                if effective_layout == "face_crop" and batch_crop_plan is not None:
                    clip_crop_plan = slice_crop_plan_for_clip(batch_crop_plan, cand.start_sec, cand.end_sec)
                    if clip_crop_plan.fallback_mode == "blur_background":
                        effective_layout = "blur_background"
                try:
                    ver, r_warnings = render_clip(
                        source_video=media_path,
                        output_path=out_file,
                        clip_start_in_source_sec=clip_start_in_source,
                        duration_sec=cand.duration_sec,
                        layout_mode=effective_layout,
                        face_box=cand.face_box,
                        webcam_box=cand.webcam_box,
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

            # Cleanup temporary downloaded batch only after safe commit and full verification
            if all_verified and is_temp_segment and not self.cfg.keep_temp_batch and media_path.exists():
                try:
                    media_path.unlink()
                    logger.info("Cleaned up temporary batch segment: %s", media_path)
                except OSError as exc:
                    logger.warning("Could not delete temporary segment %s: %s", media_path, exc)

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
