"""Milestone 4 tests: FaceDetection, FaceTracker, CropPlanner, dynamic FFmpeg crop, and cache invalidation."""

from __future__ import annotations

import subprocess
from pathlib import Path

from clipdev.config import ClipDevConfig
from clipdev.integrations.media_tools import resolve_ffmpeg, verify_rendered_clip
from clipdev.models import BatchWindow, Stage
from clipdev.pipeline.crop_planner import (
    CropKeyframe,
    CropPlan,
    build_ffmpeg_crop_xy_expr,
    plan_dynamic_crop,
    slice_crop_plan_for_clip,
)
from clipdev.pipeline.face_detector import FaceDetection
from clipdev.pipeline.renderer import render_clip
from clipdev.pipeline.runner import BatchRunner
from clipdev.pipeline.tracking import FaceTracker, Scene
from clipdev.storage.cache import compute_config_hash, reconcile_config_hashes
from clipdev.storage.manifest import BatchManifest


def test_face_detection_scaling_and_normalization() -> None:
    d = FaceDetection(bbox_xyxy=(100.0, 50.0, 200.0, 150.0), confidence=0.9, timestamp=1.5)
    norm = d.normalized(400, 200)
    assert norm == (0.25, 0.25, 0.5, 0.75)
    scaled = d.scaled(2.0, 2.0)
    assert scaled.bbox_xyxy == (200.0, 100.0, 400.0, 300.0)
    assert scaled.to_xywh_int() == (200, 100, 200, 200)


def test_tracker_continuity_missed_frames_expiration_and_reset() -> None:
    tracker = FaceTracker(frame_w=1280, frame_h=720, max_age=2, min_confirm_age=2)

    # Frame 0: face appears
    t0 = tracker.update([FaceDetection((200, 150, 320, 290), 0.9, 0.0)], 0.0)
    assert len(t0) == 1
    tid = t0[0].track_id
    assert t0[0].is_confirmed is False

    # Frame 1: face moves slightly -> same ID, now confirmed
    t1 = tracker.update([FaceDetection((215, 152, 335, 292), 0.9, 0.5)], 0.5)
    assert len(t1) == 1 and t1[0].track_id == tid and t1[0].is_confirmed is True

    # Frame 2 & 3: temporary missed detections -> track survives within max_age=2
    t2 = tracker.update([], 1.0)
    assert len(t2) == 1 and t2[0].track_id == tid and t2[0].missed_frames == 1
    t3 = tracker.update([], 1.5)
    assert len(t3) == 1 and t3[0].missed_frames == 2

    # Frame 4: still missing -> expires (missed_frames=3 > max_age=2)
    t4 = tracker.update([], 2.0)
    assert len(t4) == 0

    # Multiple faces tracked independently
    tm = tracker.update(
        [
            FaceDetection((100, 120, 220, 260), 0.9, 2.5),
            FaceDetection((900, 120, 1020, 260), 0.85, 2.5),
        ],
        2.5,
    )
    assert len(tm) == 2
    assert tm[0].track_id != tm[1].track_id

    # Hard scene cut reset
    tracker.reset()
    assert len(tracker.active_tracks) == 0
    tr_after = tracker.update([FaceDetection((100, 120, 220, 260), 0.9, 3.0)], 3.0)
    assert tr_after[0].track_id == 1


def test_tracker_rejects_implausible_jump() -> None:
    tracker = FaceTracker(frame_w=1280, frame_h=720, max_age=1, min_confirm_age=1)
    t0 = tracker.update([FaceDetection((50, 100, 150, 220), 0.9, 0.0)], 0.0)
    old_id = t0[0].track_id
    # Huge jump across the entire frame must spawn a new track ID
    t1 = tracker.update([FaceDetection((1050, 450, 1150, 570), 0.9, 0.5)], 0.5)
    visible = [t for t in t1 if t.missed_frames == 0]
    assert len(visible) == 1 and visible[0].track_id != old_id


def test_crop_planner_smoothing_scene_reset_clamping_and_slice() -> None:
    scenes = [Scene(1, 0.0, 2.0), Scene(2, 2.0, 4.0)]
    frame_tracks = [
        {"timestamp": 0.0, "scene_id": 1, "tracks": [{"track_id": 1, "bbox_xyxy": [100, 100, 260, 280], "confidence": 0.9, "is_confirmed": True}]},
        {"timestamp": 1.0, "scene_id": 1, "tracks": [{"track_id": 1, "bbox_xyxy": [300, 100, 460, 280], "confidence": 0.9, "is_confirmed": True}]},
        # Scene 2 jumps cleanly to right side without averaging across scene 1
        {"timestamp": 2.5, "scene_id": 2, "tracks": [{"track_id": 1, "bbox_xyxy": [960, 120, 1120, 300], "confidence": 0.9, "is_confirmed": True}]},
    ]
    plan = plan_dynamic_crop(1280, 720, scenes, frame_tracks, smoothing_strength=0.4)
    assert len(plan.keyframes) == 3
    # Scene 1 keyframe 1 is smoothed (between 180 and 380, not snapped abruptly)
    assert 180.0 < plan.keyframes[1].center_x < 380.0
    # Scene 2 keyframe resets directly to the new face center (1040.0)
    assert abs(plan.keyframes[2].center_x - 1040.0) < 1.0

    # Clip slicing rebases timestamps to [0, duration]
    sliced = slice_crop_plan_for_clip(plan, 1.0, 3.0)
    assert [k.timestamp for k in sliced.keyframes] == [0.0, 1.5]
    cw, ch, x_expr, y_expr = build_ffmpeg_crop_xy_expr(sliced)
    assert cw > 0 and ch > 0 and "min(max(0" in x_expr and "min(max(0" in y_expr


def test_crop_planner_low_confidence_and_two_face_wide_fallbacks() -> None:
    scenes = [Scene(1, 0.0, 3.0)]
    empty_plan = plan_dynamic_crop(1280, 720, scenes, [], min_confidence=0.6)
    assert empty_plan.fallback_mode == "center_crop"

    wide_tracks = [
        {
            "timestamp": float(i),
            "scene_id": 1,
            "tracks": [
                {"track_id": 1, "bbox_xyxy": [40, 120, 180, 280], "confidence": 0.9, "is_confirmed": True},
                {"track_id": 2, "bbox_xyxy": [1040, 120, 1180, 280], "confidence": 0.9, "is_confirmed": True},
            ],
        }
        for i in range(4)
    ]
    wide_plan = plan_dynamic_crop(1280, 720, scenes, wide_tracks)
    assert wide_plan.fallback_mode == "blur_background"


def test_real_ffmpeg_dynamic_crop_plan_tracks_moving_subject(tmp_path: Path) -> None:
    import cv2

    ffmpeg = resolve_ffmpeg()
    src = tmp_path / "moving_marker.mp4"
    out = tmp_path / "dynamic_crop.mp4"

    # Blue 1280x720 video with a bright red 160x160 overlay moving linearly from x=120 to x=960 over 3s
    proc = subprocess.run(
        [
            ffmpeg,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=blue:s=1280x720:d=3.0:r=24",
            "-f",
            "lavfi",
            "-i",
            "color=c=red:s=160x160:d=3.0:r=24",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=3.0",
            "-filter_complex",
            "[0:v][1:v]overlay=x='120+280*t':y=160[v]",
            "-map",
            "[v]",
            "-map",
            "2:a",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            str(src),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr

    plan = CropPlan(
        source_width=1280,
        source_height=720,
        keyframes=[
            CropKeyframe(timestamp=0.0, center_x=200.0, center_y=240.0, confidence=0.95, track_id=1, scene_id=1),
            CropKeyframe(timestamp=1.5, center_x=620.0, center_y=240.0, confidence=0.95, track_id=1, scene_id=1),
            CropKeyframe(timestamp=3.0, center_x=1040.0, center_y=240.0, confidence=0.95, track_id=1, scene_id=1),
        ],
        scene_ranges=[Scene(scene_id=1, start_time=0.0, end_time=3.0)],
    )

    cfg = ClipDevConfig()
    cfg.video_preset = "ultrafast"
    cfg.music.enabled = False
    ver, _ = render_clip(
        source_video=src,
        output_path=out,
        clip_start_in_source_sec=0.0,
        duration_sec=3.0,
        layout_mode="face_crop",
        crop_plan=plan,
        cfg=cfg,
    )
    assert ver.valid is True, ver.error
    assert ver.width == 1080 and ver.height == 1920 and ver.has_audio is True

    # Verify the red marker remains centered at both start (0.2s) and end (2.6s)!
    cap = cv2.VideoCapture(str(out))
    for t_sec in (0.2, 2.6):
        cap.set(cv2.CAP_PROP_POS_MSEC, t_sec * 1000.0)
        ok, frame = cap.read()
        assert ok and frame is not None
        sample = frame[int(1920 * 0.25) : int(1920 * 0.48), int(1080 * 0.35) : int(1080 * 0.65)]
        b, g, r = sample.mean(axis=(0, 1))
        assert r > 140 and r > b + 60, f"At t={t_sec}s expected tracked red marker, got BGR=({b:.1f}, {g:.1f}, {r:.1f})"
    cap.release()


def test_vision_config_change_invalidates_only_detection_and_downstream(tmp_path: Path) -> None:
    cfg = ClipDevConfig()
    runner = BatchRunner(cfg=cfg, paths=None)
    old_hashes = runner._stage_hashes("")
    window = BatchWindow(1, 0.0, 60.0, 0.0, 60.0)
    mf = BatchManifest(source_id="v1", batch_index=1, window=window)
    for st, h in old_hashes.items():
        mf.set_checkpoint(st.value, True, h)

    # Change smoothing strength -> must NOT invalidate download, transcription, candidate discovery, or Ollama
    cfg.vision.smoothing_strength = 0.75
    new_hashes = runner._stage_hashes("")
    inv = reconcile_config_hashes(mf, new_hashes)
    assert Stage.CONTENT_DETECTION.value in inv
    assert Stage.LAYOUT.value in inv
    assert Stage.RENDERING.value in inv
    assert mf.checkpoints[Stage.DOWNLOAD.value].completed is True
    assert mf.checkpoints[Stage.TRANSCRIPTION.value].completed is True
    assert mf.checkpoints[Stage.CANDIDATE_DISCOVERY.value].completed is True
    assert mf.checkpoints[Stage.LLM_EVALUATION.value].completed is True


def test_podcast_active_speaker_switching_and_non_podcast_isolation() -> None:
    scenes = [Scene(scene_id=1, start_time=0.0, end_time=6.0)]
    frame_tracks = []
    # Host A (track 1, x~250) speaks from 0-2s; Host B (track 2, x~1030) speaks from 2.5-6s
    for idx in range(13):
        t = idx * 0.5
        a_act = 0.08 if t <= 2.0 else 0.004
        b_act = 0.004 if t <= 2.0 else 0.09
        frame_tracks.append(
            {
                "timestamp": t,
                "scene_id": 1,
                "tracks": [
                    {
                        "track_id": 1,
                        "bbox_xyxy": [190, 180, 310, 340],
                        "confidence": 0.92,
                        "is_confirmed": True,
                        "mouth_activity": a_act,
                    },
                    {
                        "track_id": 2,
                        "bbox_xyxy": [970, 180, 1090, 340],
                        "confidence": 0.92,
                        "is_confirmed": True,
                        "mouth_activity": b_act,
                    },
                ],
            }
        )

    # Podcast mode: switches cleanly to Host B once dwell threshold is passed
    pod_plan = plan_dynamic_crop(1280, 720, scenes, frame_tracks, speaker_switching=True)
    assert pod_plan.fallback_mode == ""
    start_kf = pod_plan.keyframes[0]
    end_kf = pod_plan.keyframes[-1]
    assert start_kf.track_id == 1 and start_kf.center_x < 400.0
    assert end_kf.track_id == 2 and end_kf.center_x > 900.0

    # Non-podcast mode: keeps exact original single-track behavior (never switches mid-scene)
    other_plan = plan_dynamic_crop(1280, 720, scenes, frame_tracks, speaker_switching=False)
    track_ids = {k.track_id for k in other_plan.keyframes}
    assert len(track_ids) == 1
