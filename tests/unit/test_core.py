"""Unit tests covering ClipDev's core invariants and production logic."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from clipdev.exceptions import LLMValidationError
from clipdev.integrations.ollama_client import parse_and_validate_decision
from clipdev.models import (
    BatchStatus,
    BatchWindow,
    CandidateClip,
    ContentProfile,
    Decision,
    MAX_KEEP_PER_BATCH,
    Stage,
    TranscriptResult,
    TranscriptSegment,
    WordTiming,
)
from clipdev.pipeline.captions import generate_ass_captions
from clipdev.pipeline.cutter import refine_boundaries
from clipdev.pipeline.downloader import build_batch_windows
from clipdev.pipeline.layout import choose_layout_mode, compute_face_crop
from clipdev.pipeline.selector import assign_unique_filenames, enforce_keep_limit
from clipdev.pipeline.transcriber import merge_transcript_chunks
from clipdev.storage.cache import compute_config_hash, invalidate_stage, is_checkpoint_valid, reconcile_config_hashes
from clipdev.storage.manifest import BatchManifest, ManifestStore
from clipdev.storage.paths import ClipDevPaths, escape_ffmpeg_subtitle_path, safe_resolve_within, sanitize_slug


def test_eight_hour_video_produces_eight_batches_with_overlap() -> None:
    windows = build_batch_windows(8 * 3600.0)
    # 8 hours / 20 minutes = 24 batches
    assert len(windows) == 24
    # Batch 1 has no leading overlap, 2-min trailing overlap
    assert windows[0].own_start_sec == 0.0
    assert windows[0].own_end_sec == 1200.0
    assert windows[0].download_start_sec == 0.0
    assert windows[0].download_end_sec == 1320.0
    # Batch 3 has 2-min overlap on both sides
    b3 = windows[2]
    assert b3.own_start_sec == 2400.0
    assert b3.own_end_sec == 3600.0
    assert b3.download_start_sec == 2280.0
    assert b3.download_end_sec == 3720.0
    # Final batch has no trailing overlap
    assert windows[-1].download_end_sec == 8 * 3600.0


def test_overlap_midpoint_ownership_prevents_duplicates() -> None:
    windows = build_batch_windows(3 * 1200.0)
    # Candidate centered at 00:19:50 belongs strictly to Batch 1
    assert windows[0].contains_midpoint(1170.0, 1210.0) is True
    assert windows[1].contains_midpoint(1170.0, 1210.0) is False
    # Candidate centered at 00:20:10 belongs strictly to Batch 2
    assert windows[0].contains_midpoint(1190.0, 1230.0) is False
    assert windows[1].contains_midpoint(1190.0, 1230.0) is True


def test_ollama_json_validation_valid_and_invalid() -> None:
    ok = parse_and_validate_decision('{"decision": "KEEP", "title": "Unexpected Final Reveal", "mood": "hype"}')
    assert ok.decision == "keep"
    assert ok.title == "Unexpected Final Reveal"
    assert ok.mood == "hype"

    # Markdown code fence accepted
    fenced = parse_and_validate_decision('```json\n{"decision":"skip","title":"Dead Air Moment","mood":"chill"}\n```')
    assert fenced.decision == "skip"

    # Invalid JSON rejected
    with pytest.raises(LLMValidationError):
        parse_and_validate_decision("not json at all")
    # Invalid decision enum rejected
    with pytest.raises(LLMValidationError):
        parse_and_validate_decision('{"decision": "maybe", "title": "Test", "mood": "chill"}')
    # Invalid mood enum rejected
    with pytest.raises(LLMValidationError):
        parse_and_validate_decision('{"decision": "keep", "title": "Test", "mood": "angry"}')
    # Missing required field rejected
    with pytest.raises(LLMValidationError):
        parse_and_validate_decision('{"decision": "keep", "title": "Missing Mood"}')


def test_max_eight_keep_cap_moves_excess_to_skipped() -> None:
    cands = [
        CandidateClip(id=f"c{i}", batch_index=1, start_sec=i * 100.0, end_sec=i * 100.0 + 30.0, decision="keep", title=f"Clip {i}")
        for i in range(11)
    ]
    enforce_keep_limit(cands, max_keep=MAX_KEEP_PER_BATCH)
    keeps = [c for c in cands if c.decision == Decision.KEEP.value]
    skips = [c for c in cands if c.decision == Decision.SKIP.value]
    assert len(keeps) == 8
    assert len(skips) == 3
    assert all(c.capped_from_keep for c in skips)
    assign_unique_filenames(cands)
    assert len({c.filename for c in cands}) == 11


def test_whisper_chunk_merge_deduplicates_overlap() -> None:
    c1 = [
        TranscriptSegment(
            start=0.0,
            end=4.0,
            text="hello world today",
            words=[
                WordTiming("hello", 0.0, 1.0),
                WordTiming("world", 1.1, 2.0),
                WordTiming("today", 2.1, 3.0),
            ],
        )
    ]
    c2 = [
        TranscriptSegment(
            start=2.0,
            end=6.0,
            text="today is great",
            words=[
                WordTiming("today", 2.1, 3.0),
                WordTiming("is", 3.1, 3.8),
                WordTiming("great", 3.9, 4.8),
            ],
        )
    ]
    merged = merge_transcript_chunks([(0.0, c1), (2.0, c2)])
    words = [w.word for s in merged for w in s.words]
    assert words == ["hello", "world", "today", "is", "great"]


def test_boundary_refinement_does_not_cut_mid_word() -> None:
    tr = TranscriptResult(
        language="en",
        segments=[
            TranscriptSegment(
                start=10.0,
                end=15.0,
                text="First sentence. Second starts now.",
                words=[
                    WordTiming("First", 10.0, 10.5),
                    WordTiming("sentence.", 10.6, 11.2),
                    WordTiming("Second", 11.5, 12.1),
                    WordTiming("starts", 12.2, 12.8),
                    WordTiming("now.", 12.9, 13.5),
                ],
            )
        ],
    )
    prof = ContentProfile(name="podcast", label="Podcast", description="", layout_mode="face_crop", padding_sec=0.2)
    ns, ne = refine_boundaries(11.8, 12.5, 0.0, 60.0, tr, prof)
    # Should expand to include full words without slicing "Second" or "starts"
    assert ns <= 11.5
    assert ne >= 12.8


def test_layout_fallbacks_never_fail() -> None:
    mode, note = choose_layout_mode("facecam_stack", face_box=None, webcam_box=None)
    assert mode == "blur_background"
    assert "falling back" in note.lower()

    crop = compute_face_crop(1920, 1080, face_box=None)
    assert crop.w > 0 and crop.h > 0
    assert crop.x >= 0 and crop.y >= 0
    assert crop.x + crop.w <= 1920 and crop.y + crop.h <= 1080


def test_captions_handle_empty_speech_and_generate_real_word_events(tmp_path: Path) -> None:
    empty_out = generate_ass_captions([], 0.0, 10.0, tmp_path / "empty.ass")
    assert empty_out is None

    words = [
        WordTiming("THIS", 10.0, 10.4),
        WordTiming("is", 10.4, 10.7),
        WordTiming("100", 10.7, 11.2),
        WordTiming("percent", 11.2, 11.6),
    ]
    out = generate_ass_captions(words, 10.0, 12.0, tmp_path / "caps.ass")
    assert out is not None and out.is_file()
    content = out.read_text(encoding="utf-8")
    assert "Dialogue:" in content
    assert "100" in content


def test_cache_invalidation_graph_respects_dependencies() -> None:
    window = BatchWindow(1, 0.0, 3600.0, 0.0, 3600.0)
    mf = BatchManifest(source_id="src1", batch_index=1, window=window)
    for st in (Stage.DOWNLOAD, Stage.TRANSCRIPTION, Stage.CANDIDATE_DISCOVERY, Stage.CAPTIONS, Stage.MUSIC, Stage.RENDERING):
        mf.set_checkpoint(st.value, True, config_hash="old")

    # Changing caption style must NOT invalidate transcription or candidate discovery
    invalidated = invalidate_stage(mf, Stage.CAPTIONS, "style change")
    assert Stage.CAPTIONS.value in invalidated
    assert Stage.RENDERING.value in invalidated
    assert mf.checkpoints[Stage.TRANSCRIPTION.value].completed is True
    assert mf.checkpoints[Stage.CANDIDATE_DISCOVERY.value].completed is True

    # Changing music hash must NOT invalidate candidate discovery
    hashes = {Stage.MUSIC: compute_config_hash({"vol": -18.0})}
    reconcile_config_hashes(mf, hashes)
    assert mf.checkpoints[Stage.MUSIC.value].completed is False
    assert mf.checkpoints[Stage.CANDIDATE_DISCOVERY.value].completed is True
    assert is_checkpoint_valid(mf, Stage.MUSIC, hashes[Stage.MUSIC], require_artifact=False) is False


def test_manifest_atomic_persistence_and_sanitization(tmp_path: Path) -> None:
    paths = ClipDevPaths(root=tmp_path)
    paths.ensure_dirs()
    store = ManifestStore(paths)
    window = BatchWindow(1, 0.0, 60.0, 0.0, 60.0)
    mf = BatchManifest(source_id="vid_1", batch_index=1, window=window, status=BatchStatus.DONE.value)
    mf.upsert_clip(CandidateClip(id="c1", batch_index=1, start_sec=5.0, end_sec=25.0, decision="keep", title="Win!"))
    mf.upsert_clip(CandidateClip(id="c2", batch_index=1, start_sec=30.0, end_sec=50.0, decision="skip", title="Meh"))
    saved = store.save_batch(mf)
    assert saved.is_file()
    reloaded = store.load_batch("vid_1", 1)
    assert reloaded is not None
    assert reloaded.status_display() == "DONE — 1 KEEP / 1 SKIPPED"
    assert len(reloaded.all_clips_chronological) == 2

    # Validate JSON readable
    raw = json.loads(saved.read_text(encoding="utf-8"))
    assert raw["source_id"] == "vid_1"

    # Filename sanitization & traversal guard
    assert sanitize_slug("CON") == "con_file"
    assert sanitize_slug("Hello: World? / Test!") == "hello_world_test"
    with pytest.raises(ValueError):
        safe_resolve_within(tmp_path, "../escape.mp4")

    escaped = escape_ffmpeg_subtitle_path(tmp_path / "sub file.ass")
    assert "\\:" in escaped or "/" in escaped


def test_load_pcm16_wav_float32_bypasses_pyav(tmp_path: Path) -> None:
    import math
    import struct
    import wave

    import numpy as np

    from clipdev.pipeline.transcriber import _load_pcm16_wav_float32

    wav_path = tmp_path / "tone_16k.wav"
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        samples = [int(16000 * math.sin(2.0 * math.pi * 440.0 * i / 16000)) for i in range(1600)]
        wf.writeframes(struct.pack(f"<{len(samples)}h", *samples))

    arr = _load_pcm16_wav_float32(wav_path)
    assert isinstance(arr, np.ndarray)
    assert arr.dtype == np.float32
    assert arr.shape == (1600,)
    assert -1.0 <= float(arr.min()) <= float(arr.max()) <= 1.0


def test_configure_runtime_env_directs_caches_and_tmp(tmp_path: Path, monkeypatch) -> None:
    import os

    from clipdev.storage.paths import configure_runtime_env, get_paths

    target = tmp_path / "ClipDevData"
    monkeypatch.setenv("CLIPDEV_HOME", str(target))
    monkeypatch.delenv("HF_HOME", raising=False)
    monkeypatch.delenv("HUGGINGFACE_HUB_CACHE", raising=False)
    monkeypatch.delenv("TEMP", raising=False)
    monkeypatch.delenv("TMP", raising=False)

    paths = configure_runtime_env()
    assert paths.root == target.resolve()
    assert paths.hf_cache.is_dir()
    assert paths.tmp.is_dir()
    assert os.environ["HF_HOME"] == str(paths.hf_cache)
    assert os.environ["HUGGINGFACE_HUB_CACHE"] == str(paths.hf_cache)
    assert os.environ["TEMP"] == str(paths.tmp)
    assert os.environ["TMP"] == str(paths.tmp)

    monkeypatch.delenv("CLIPDEV_HOME", raising=False)
    default_paths = get_paths()
    if os.name == "nt" and Path("D:\\").exists():
        assert default_paths.root == Path(r"D:\ClipDevData").resolve()
