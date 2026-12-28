"""Scene-aware dynamic CropPlanner with confidence-aware EMA smoothing and FFmpeg expression export."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from clipdev.models import TARGET_HEIGHT, TARGET_WIDTH
from clipdev.pipeline.tracking import Scene


@dataclass(frozen=True)
class CropKeyframe:
    timestamp: float  # source timeline seconds (or clip-relative after slicing)
    center_x: float  # source-frame pixels
    center_y: float  # source-frame pixels (headroom-biased)
    confidence: float
    track_id: int
    scene_id: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "timestamp": round(self.timestamp, 3),
            "center_x": round(self.center_x, 2),
            "center_y": round(self.center_y, 2),
            "confidence": round(self.confidence, 3),
            "track_id": self.track_id,
            "scene_id": self.scene_id,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CropKeyframe:
        return cls(
            timestamp=float(data["timestamp"]),
            center_x=float(data["center_x"]),
            center_y=float(data["center_y"]),
            confidence=float(data.get("confidence", 0.0)),
            track_id=int(data.get("track_id", 0)),
            scene_id=int(data.get("scene_id", 1)),
        )


@dataclass
class CropPlan:
    source_width: int
    source_height: int
    target_aspect_ratio: float = TARGET_WIDTH / TARGET_HEIGHT
    keyframes: list[CropKeyframe] = field(default_factory=list)
    scene_ranges: list[Scene] = field(default_factory=list)
    fallback_mode: str = ""  # "" | "center_crop" | "blur_background"

    def crop_dimensions(self) -> tuple[int, int]:
        crop_h = int(self.source_height)
        crop_h = crop_h if crop_h % 2 == 0 else max(2, crop_h - 1)
        crop_w = int(round(crop_h * self.target_aspect_ratio))
        crop_w = crop_w if crop_w % 2 == 0 else max(2, crop_w - 1)
        if crop_w > self.source_width:
            crop_w = int(self.source_width)
            crop_w = crop_w if crop_w % 2 == 0 else max(2, crop_w - 1)
            crop_h = int(round(crop_w / self.target_aspect_ratio))
            crop_h = crop_h if crop_h % 2 == 0 else max(2, crop_h - 1)
        return max(2, crop_w), max(2, crop_h)

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_width": self.source_width,
            "source_height": self.source_height,
            "target_aspect_ratio": round(self.target_aspect_ratio, 6),
            "keyframes": [k.to_dict() for k in self.keyframes],
            "scene_ranges": [s.to_dict() for s in self.scene_ranges],
            "fallback_mode": self.fallback_mode,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CropPlan:
        return cls(
            source_width=int(data["source_width"]),
            source_height=int(data["source_height"]),
            target_aspect_ratio=float(data.get("target_aspect_ratio", TARGET_WIDTH / TARGET_HEIGHT)),
            keyframes=[CropKeyframe.from_dict(k) for k in data.get("keyframes", [])],
            scene_ranges=[Scene.from_dict(s) for s in data.get("scene_ranges", [])],
            fallback_mode=str(data.get("fallback_mode", "")),
        )


def _clamp_top_left(cx: float, cy: float, crop_w: int, crop_h: int, src_w: int, src_h: int) -> tuple[float, float]:
    max_x = max(0.0, float(src_w - crop_w))
    max_y = max(0.0, float(src_h - crop_h))
    x = max(0.0, min(max_x, cx - crop_w / 2.0))
    y = max(0.0, min(max_y, cy - crop_h * 0.38))
    return x, y


def _select_scene_primary_track_id(scene_frames: list[dict[str, Any]]) -> int | None:
    """Pick the most stable, prominent track within a single scene (prefers confirmed tracks)."""
    stats: dict[int, dict[str, float]] = {}
    for entry in scene_frames:
        for tr in entry.get("tracks", []):
            tid = int(tr["track_id"])
            x1, y1, x2, y2 = tr["bbox_xyxy"]
            area = max(0.0, (x2 - x1) * (y2 - y1))
            conf = float(tr.get("confidence", 0.0))
            confirmed = 1.0 if tr.get("is_confirmed") else 0.0
            st = stats.setdefault(tid, {"count": 0.0, "confirmed": 0.0, "score": 0.0})
            st["count"] += 1.0
            st["confirmed"] = max(st["confirmed"], confirmed)
            st["score"] += area * conf

    if not stats:
        return None

    # Reject single accidental detections when any multi-frame track exists
    multi = {tid: s for tid, s in stats.items() if s["count"] >= 2.0 or s["confirmed"] > 0.0}
    pool = multi if multi else stats
    best_tid = max(pool.items(), key=lambda item: (item[1]["confirmed"], item[1]["score"]))[0]
    return best_tid


def _two_face_too_wide(tracks: list[dict[str, Any]], crop_w: int) -> bool:
    confirmed = [t for t in tracks if t.get("is_confirmed")]
    if len(confirmed) < 2:
        return False
    xs = [(t["bbox_xyxy"][0] + t["bbox_xyxy"][2]) / 2.0 for t in confirmed]
    span = max(xs) - min(xs)
    return span > crop_w * 0.78


def _select_active_speaker_id(
    entry_tracks: list[dict[str, Any]],
    activity_ema: dict[int, float],
    current_tid: int | None,
    ts: float,
    last_switch_ts: float,
    min_dwell_sec: float = 1.5,
    switch_margin: float = 1.25,
    ema_alpha: float = 0.45,
) -> tuple[int | None, bool]:
    """Podcast-only active-speaker selector with EMA smoothing and dwell hysteresis.

    Returns (chosen_track_id, did_switch).
    """
    visible: dict[int, dict[str, Any]] = {}
    for tr in entry_tracks:
        tid = int(tr["track_id"])
        act = float(tr.get("mouth_activity", 0.0))
        prev = activity_ema.get(tid, act)
        activity_ema[tid] = (1.0 - ema_alpha) * prev + ema_alpha * act
        visible[tid] = tr

    if not visible:
        return current_tid, False

    confirmed = [tid for tid, tr in visible.items() if tr.get("is_confirmed")]
    pool = confirmed if confirmed else list(visible.keys())

    if current_tid is None or current_tid not in visible:
        best = max(pool, key=lambda tid: activity_ema.get(tid, 0.0))
        return best, current_tid is not None

    if len(pool) < 2:
        return current_tid, False

    challenger = max(pool, key=lambda tid: activity_ema.get(tid, 0.0))
    if challenger == current_tid:
        return current_tid, False

    cur_score = activity_ema.get(current_tid, 0.0)
    chal_score = activity_ema.get(challenger, 0.0)
    if (ts - last_switch_ts) >= min_dwell_sec and chal_score > max(0.012, cur_score * switch_margin):
        return challenger, True
    return current_tid, False


def plan_dynamic_crop(
    source_width: int,
    source_height: int,
    scenes: list[Scene],
    frame_tracks: list[dict[str, Any]],
    smoothing_strength: float = 0.35,
    min_confidence: float = 0.55,
    deadzone_pct: float = 0.02,
    speaker_switching: bool = False,
) -> CropPlan:
    """Build a smoothed, scene-reset dynamic CropPlan from tracked faces.

    - Never averages or interpolates across hard scene boundaries.
    - Applies confidence-aware EMA smoothing within continuous scenes.
    - Applies a small deadzone so stationary subjects don't cause crop jitter.
    """
    plan = CropPlan(source_width=source_width, source_height=source_height, scene_ranges=list(scenes))
    crop_w, crop_h = plan.crop_dimensions()
    alpha = max(0.05, min(1.0, float(smoothing_strength)))
    deadzone_px = source_width * max(0.0, deadzone_pct)

    by_scene: dict[int, list[dict[str, Any]]] = {}
    for entry in frame_tracks:
        by_scene.setdefault(int(entry["scene_id"]), []).append(entry)

    wide_multi_face_count = 0
    for sc in scenes:
        sc_frames = sorted(by_scene.get(sc.scene_id, []), key=lambda e: float(e["timestamp"]))
        if not sc_frames:
            continue

        if not speaker_switching:
            for e in sc_frames:
                if _two_face_too_wide(e.get("tracks", []), crop_w):
                    wide_multi_face_count += 1

        primary_tid = _select_scene_primary_track_id(sc_frames)
        if primary_tid is None:
            continue

        # Reset smoothing state at the start of every scene
        smooth_cx: float | None = None
        smooth_cy: float | None = None
        active_tid: int | None = primary_tid
        activity_ema: dict[int, float] = {}
        last_switch_ts = float(sc_frames[0]["timestamp"])

        for entry in sc_frames:
            ts = float(entry["timestamp"])
            entry_tracks = entry.get("tracks", [])
            if speaker_switching:
                next_tid, did_switch = _select_active_speaker_id(
                    entry_tracks,
                    activity_ema,
                    active_tid,
                    ts,
                    last_switch_ts,
                )
                if next_tid is not None:
                    active_tid = next_tid
                if did_switch:
                    # Snap cleanly on speaker switch like a multi-cam podcast cut
                    smooth_cx, smooth_cy = None, None
                    last_switch_ts = ts

            chosen = next(
                (t for t in entry_tracks if int(t["track_id"]) == active_tid),
                None,
            )
            if chosen is None:
                continue
            conf = float(chosen.get("confidence", 0.0))
            if conf < min_confidence:
                continue

            x1, y1, x2, y2 = chosen["bbox_xyxy"]
            raw_cx = (x1 + x2) / 2.0
            raw_cy = y1 + (y2 - y1) * 0.42

            if smooth_cx is None or smooth_cy is None:
                smooth_cx, smooth_cy = raw_cx, raw_cy
            else:
                if abs(raw_cx - smooth_cx) < deadzone_px and abs(raw_cy - smooth_cy) < deadzone_px:
                    # Stationary subject: hold steady to eliminate jitter
                    pass
                else:
                    eff_alpha = max(0.05, min(1.0, alpha * conf))
                    smooth_cx = (1.0 - eff_alpha) * smooth_cx + eff_alpha * raw_cx
                    smooth_cy = (1.0 - eff_alpha) * smooth_cy + eff_alpha * raw_cy

            plan.keyframes.append(
                CropKeyframe(
                    timestamp=ts,
                    center_x=smooth_cx,
                    center_y=smooth_cy,
                    confidence=conf,
                    track_id=active_tid if active_tid is not None else primary_tid,
                    scene_id=sc.scene_id,
                )
            )

    if not plan.keyframes:
        plan.fallback_mode = "center_crop"
    elif wide_multi_face_count >= max(3, len(frame_tracks) // 2):
        plan.fallback_mode = "blur_background"

    return plan


def slice_crop_plan_for_clip(
    plan: CropPlan,
    clip_start_sec: float,
    clip_end_sec: float,
) -> CropPlan:
    """Rebase a batch CropPlan onto clip-relative timestamps [0, duration]."""
    duration = max(0.0, clip_end_sec - clip_start_sec)
    rel_kfs: list[CropKeyframe] = []
    for kf in plan.keyframes:
        if clip_start_sec <= kf.timestamp <= clip_end_sec:
            rel_kfs.append(
                CropKeyframe(
                    timestamp=round(kf.timestamp - clip_start_sec, 3),
                    center_x=kf.center_x,
                    center_y=kf.center_y,
                    confidence=kf.confidence,
                    track_id=kf.track_id,
                    scene_id=kf.scene_id,
                )
            )
    rel_scenes: list[Scene] = []
    for sc in plan.scene_ranges:
        if sc.end_time > clip_start_sec and sc.start_time < clip_end_sec:
            rel_scenes.append(
                Scene(
                    scene_id=sc.scene_id,
                    start_time=round(max(0.0, sc.start_time - clip_start_sec), 3),
                    end_time=round(min(duration, sc.end_time - clip_start_sec), 3),
                )
            )
    fallback = plan.fallback_mode if not rel_kfs else ""
    return CropPlan(
        source_width=plan.source_width,
        source_height=plan.source_height,
        target_aspect_ratio=plan.target_aspect_ratio,
        keyframes=rel_kfs,
        scene_ranges=rel_scenes,
        fallback_mode=fallback,
    )


def _downsample_keyframes(kfs: list[CropKeyframe], max_points: int = 24) -> list[CropKeyframe]:
    """Downsample keyframes while ALWAYS preserving scene boundaries and speaker-switch frames."""
    if len(kfs) <= max_points:
        return kfs
    must_keep: set[int] = {0, len(kfs) - 1}
    for i in range(1, len(kfs)):
        if kfs[i].scene_id != kfs[i - 1].scene_id or kfs[i].track_id != kfs[i - 1].track_id:
            must_keep.add(i - 1)
            must_keep.add(i)
    if len(must_keep) >= max_points:
        return [kfs[i] for i in sorted(must_keep)]

    remaining_budget = max_points - len(must_keep)
    others = [i for i in range(len(kfs)) if i not in must_keep]
    if remaining_budget > 0 and others:
        step = (len(others) - 1) / float(max(1, remaining_budget - 1))
        for j in range(remaining_budget):
            must_keep.add(others[int(round(j * step))])
    return [kfs[i] for i in sorted(must_keep)]


def build_ffmpeg_crop_xy_expr(plan: CropPlan, max_points: int = 24) -> tuple[int, int, str, str]:
    """Build safe, clamped FFmpeg `crop=w:h:x:y` expressions from a clip-relative CropPlan.

    Interpolates linearly only within the same (scene_id, track_id).
    Steps instantaneously at exact scene cut boundaries and speaker switches.
    """
    crop_w, crop_h = plan.crop_dimensions()
    if not plan.keyframes:
        cx, cy = plan.source_width / 2.0, plan.source_height / 2.0
        x0, y0 = _clamp_top_left(cx, cy, crop_w, crop_h, plan.source_width, plan.source_height)
        return crop_w, crop_h, str(int(round(x0))), str(int(round(y0)))

    scene_start_map = {sc.scene_id: sc.start_time for sc in plan.scene_ranges}
    kfs = _downsample_keyframes(sorted(plan.keyframes, key=lambda k: k.timestamp), max_points=max_points)
    pts = [
        (
            kf.timestamp,
            kf.scene_id,
            kf.track_id,
            *_clamp_top_left(kf.center_x, kf.center_y, crop_w, crop_h, plan.source_width, plan.source_height),
        )
        for kf in kfs
    ]
    if len(pts) == 1:
        _, _, _, x0, y0 = pts[0]
        return crop_w, crop_h, str(int(round(x0))), str(int(round(y0)))

    max_x = max(0, plan.source_width - crop_w)
    max_y = max(0, plan.source_height - crop_h)

    def _build_axis(coord_idx: int, max_val: int) -> str:
        # Build nested if(lt(t, switch_t), expr, ...) right-to-left
        expr = f"{pts[-1][coord_idx]:.1f}"
        for i in range(len(pts) - 2, -1, -1):
            t0, s0, tid0 = pts[i][0], pts[i][1], pts[i][2]
            v0 = pts[i][coord_idx]
            t1, s1, tid1 = pts[i + 1][0], pts[i + 1][1], pts[i + 1][2]
            v1 = pts[i + 1][coord_idx]
            dt = max(0.001, t1 - t0)
            if s0 == s1 and tid0 == tid1 and abs(v1 - v0) > 0.5:
                switch_t = t1
                seg = f"{v0:.1f}+({v1 - v0:.1f})*(t-{t0:.3f})/{dt:.3f}"
            else:
                # Hard scene cut (use exact scene start time!) or speaker switch (instant snap)
                switch_t = scene_start_map.get(s1, t1) if s0 != s1 else t1
                seg = f"{v0:.1f}"
            expr = f"if(lt(t\\,{switch_t:.3f})\\,{seg}\\,{expr})"
        return f"min(max(0\\,{expr})\\,{max_val})"

    return crop_w, crop_h, _build_axis(3, max_x), _build_axis(4, max_y)
