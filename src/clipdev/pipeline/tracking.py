"""Scene-aware temporal face tracking-by-detection (zero extra dependencies; preserves NumPy 2.x/Python 3.14)."""

from __future__ import annotations

import logging
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from clipdev.pipeline.face_detector import FaceDetection, FaceDetector, create_face_detector
from clipdev.storage.paths import ClipDevPaths

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Scene:
    """Timestamped scene interval in original source timeline seconds."""

    scene_id: int
    start_time: float
    end_time: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Scene:
        return cls(
            scene_id=int(data["scene_id"]),
            start_time=float(data["start_time"]),
            end_time=float(data["end_time"]),
        )


@dataclass
class TrackedFace:
    """Temporary video-local face track (no identity recognition)."""

    track_id: int
    bbox_xyxy: tuple[float, float, float, float]
    confidence: float
    timestamp: float
    detection_age: int = 1
    missed_frames: int = 0
    is_confirmed: bool = False

    @property
    def center(self) -> tuple[float, float]:
        return ((self.bbox_xyxy[0] + self.bbox_xyxy[2]) / 2.0, (self.bbox_xyxy[1] + self.bbox_xyxy[3]) / 2.0)

    @property
    def width(self) -> float:
        return max(0.0, self.bbox_xyxy[2] - self.bbox_xyxy[0])

    @property
    def height(self) -> float:
        return max(0.0, self.bbox_xyxy[3] - self.bbox_xyxy[1])

    @property
    def area(self) -> float:
        return self.width * self.height

    def to_dict(self) -> dict[str, Any]:
        return {
            "track_id": self.track_id,
            "bbox_xyxy": [round(v, 1) for v in self.bbox_xyxy],
            "confidence": round(self.confidence, 3),
            "timestamp": round(self.timestamp, 3),
            "detection_age": self.detection_age,
            "missed_frames": self.missed_frames,
            "is_confirmed": self.is_confirmed,
        }


def _bbox_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def association_cost(
    track: TrackedFace,
    det: FaceDetection,
    frame_w: int,
    frame_h: int,
    max_norm_dist: float = 0.22,
    max_scale_ratio: float = 2.5,
) -> float | None:
    """Compute a resolution-normalized matching cost, or None to reject implausible jumps."""
    diag = math.hypot(float(max(1, frame_w)), float(max(1, frame_h)))
    tcx, tcy = track.center
    dcx, dcy = det.center
    norm_dist = math.hypot(tcx - dcx, tcy - dcy) / diag

    t_area = max(1.0, track.area)
    d_area = max(1.0, det.area)
    scale_ratio = max(t_area / d_area, d_area / t_area)
    iou = _bbox_iou(track.bbox_xyxy, det.bbox_xyxy)

    if norm_dist > max_norm_dist and iou < 0.15:
        return None
    if scale_ratio > max_scale_ratio:
        return None
    # Favor high IoU and small normalized center distance
    return norm_dist - 0.15 * iou


class FaceTracker:
    """Scene-local tracking-by-detection manager using resolution-normalized distance & IoU."""

    def __init__(
        self,
        frame_w: int,
        frame_h: int,
        max_age: int = 3,
        min_confirm_age: int = 2,
        max_norm_dist: float = 0.22,
    ) -> None:
        self.frame_w = max(1, int(frame_w))
        self.frame_h = max(1, int(frame_h))
        self.max_age = max(0, int(max_age))
        self.min_confirm_age = max(1, int(min_confirm_age))
        self.max_norm_dist = float(max_norm_dist)
        self._next_track_id = 1
        self._tracks: list[TrackedFace] = []
        self.id_switches = 0

    def reset(self) -> None:
        """Reset all active tracks (called at every confirmed hard scene cut)."""
        self._tracks.clear()
        self._next_track_id = 1

    @property
    def active_tracks(self) -> list[TrackedFace]:
        return list(self._tracks)

    def update(self, detections: list[FaceDetection], timestamp: float) -> list[TrackedFace]:
        """Associate frame detections with existing tracks and return current active tracks."""
        pairs: list[tuple[float, int, int]] = []
        for ti, tr in enumerate(self._tracks):
            for di, det in enumerate(detections):
                cost = association_cost(tr, det, self.frame_w, self.frame_h, max_norm_dist=self.max_norm_dist)
                if cost is not None:
                    pairs.append((cost, ti, di))
        pairs.sort(key=lambda item: item[0])

        matched_tracks: set[int] = set()
        matched_dets: set[int] = set()
        for _, ti, di in pairs:
            if ti in matched_tracks or di in matched_dets:
                continue
            matched_tracks.add(ti)
            matched_dets.add(di)
            tr = self._tracks[ti]
            det = detections[di]
            tr.bbox_xyxy = det.bbox_xyxy
            tr.confidence = det.confidence
            tr.timestamp = timestamp
            tr.detection_age += 1
            tr.missed_frames = 0
            if tr.detection_age >= self.min_confirm_age:
                tr.is_confirmed = True

        # Age unmatched tracks and expire stale ones
        surviving: list[TrackedFace] = []
        for ti, tr in enumerate(self._tracks):
            if ti in matched_tracks:
                surviving.append(tr)
            else:
                tr.missed_frames += 1
                if tr.missed_frames <= self.max_age:
                    surviving.append(tr)
        self._tracks = surviving

        # Start new tracks for unmatched detections
        for di, det in enumerate(detections):
            if di in matched_dets:
                continue
            new_track = TrackedFace(
                track_id=self._next_track_id,
                bbox_xyxy=det.bbox_xyxy,
                confidence=det.confidence,
                timestamp=timestamp,
                detection_age=1,
                missed_frames=0,
                is_confirmed=(self.min_confirm_age <= 1),
            )
            self._next_track_id += 1
            self._tracks.append(new_track)

        return list(self._tracks)


def _scene_for_timestamp(scenes: list[Scene], timestamp: float) -> Scene:
    for sc in scenes:
        if sc.start_time <= timestamp < sc.end_time:
            return sc
    return scenes[-1]


def detect_scenes_list(
    media_path: Path,
    source_offset_sec: float = 0.0,
    duration_sec: float = 0.0,
    detector_mode: str = "adaptive",
) -> list[Scene]:
    """Detect scene intervals in original source time using PySceneDetect (AdaptiveDetector default)."""
    raw_bounds: list[tuple[float, float]] = []
    try:
        from scenedetect import AdaptiveDetector, ContentDetector, detect  # type: ignore[import-not-found]

        sc_det = AdaptiveDetector() if detector_mode == "adaptive" else ContentDetector(threshold=27.0)
        detected = detect(str(media_path), sc_det)
        for start_tc, end_tc in detected:
            s = float(start_tc.seconds)
            e = float(end_tc.seconds)
            if e > s:
                raw_bounds.append((source_offset_sec + s, source_offset_sec + e))
    except Exception as exc:
        logger.debug("Scene detection failed for %s: %s", media_path, exc)

    if not raw_bounds:
        end_t = source_offset_sec + max(0.1, duration_sec)
        return [Scene(scene_id=1, start_time=round(source_offset_sec, 3), end_time=round(end_t, 3))]

    return [
        Scene(scene_id=idx, start_time=round(s, 3), end_time=round(e, 3))
        for idx, (s, e) in enumerate(raw_bounds, start=1)
    ]


def _compute_mouth_patch(cv2_mod: Any, frame: Any, bbox_xyxy: tuple[float, float, float, float]) -> Any | None:
    """Extract a tiny normalized grayscale patch covering the lower-face mouth region."""
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = bbox_xyxy
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    mx1 = max(0, min(w - 1, int(round(x1 + bw * 0.20))))
    mx2 = max(mx1 + 1, min(w, int(round(x1 + bw * 0.80))))
    my1 = max(0, min(h - 1, int(round(y1 + bh * 0.62))))
    my2 = max(my1 + 1, min(h, int(round(y1 + bh * 0.96))))
    roi = frame[my1:my2, mx1:mx2]
    if roi.size == 0:
        return None
    gray = cv2_mod.cvtColor(roi, cv2_mod.COLOR_BGR2GRAY)
    return cv2_mod.resize(gray, (32, 16))


def track_video_faces(
    media_path: Path,
    scenes: list[Scene] | None = None,
    source_offset_sec: float = 0.0,
    analysis_fps: float = 2.0,
    analysis_width: int = 640,
    confidence_threshold: float = 0.6,
    max_faces: int = 4,
    tracker_max_age: int = 3,
    detector: FaceDetector | None = None,
    paths: ClipDevPaths | None = None,
    measure_mouth_activity: bool = False,
) -> tuple[list[Scene], list[dict[str, Any]], dict[str, Any]]:
    """Sample frames, run FaceDetector once per frame, reset FaceTracker at hard cuts.

    Returns (scenes, frame_tracks, stats) where frame_tracks holds compact dicts in source coordinates.
    """
    import cv2  # type: ignore[import-not-found]

    cap = cv2.VideoCapture(str(media_path))
    if not cap.isOpened():
        return scenes or [], [], {"available": False, "detector_backend": "none"}

    owns_detector = detector is None
    det = detector or create_face_detector(
        confidence_threshold=confidence_threshold,
        max_faces=max_faces,
        paths=paths,
    )
    if det is None:
        cap.release()
        return scenes or [], [], {"available": False, "detector_backend": "none"}

    try:
        src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        duration = total_frames / src_fps if src_fps > 0 else 0.0
        if src_w <= 0 or src_h <= 0 or total_frames <= 0:
            return scenes or [], [], {"available": False, "detector_backend": det.backend_name}

        active_scenes = scenes or [Scene(scene_id=1, start_time=round(source_offset_sec, 3), end_time=round(source_offset_sec + duration, 3))]
        target_w = min(src_w, max(160, int(analysis_width)))
        target_h = max(90, int(round(target_w * src_h / src_w)))
        scale_x = src_w / float(target_w)
        scale_y = src_h / float(target_h)

        step = max(1, int(round(src_fps / max(0.25, float(analysis_fps)))))
        tracker = FaceTracker(frame_w=src_w, frame_h=src_h, max_age=tracker_max_age)

        frame_tracks: list[dict[str, Any]] = []
        current_scene_id: int | None = None
        total_detections = 0
        infer_ms: list[float] = []
        prev_confirmed_ids: set[int] = set()
        prev_mouth_patches: dict[int, Any] = {}
        frames_sampled = 0

        for idx in range(0, total_frames, step):
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            ts = round(source_offset_sec + (idx / src_fps), 3)
            sc = _scene_for_timestamp(active_scenes, ts)

            # Hard scene boundary: reset tracker so tracks never leak across cuts
            if current_scene_id is not None and sc.scene_id != current_scene_id:
                tracker.reset()
                prev_confirmed_ids.clear()
                prev_mouth_patches.clear()
            current_scene_id = sc.scene_id

            small = cv2.resize(frame, (target_w, target_h)) if (target_w != src_w or target_h != src_h) else frame
            t_inf = time.monotonic()
            raw_dets = det.detect(small, timestamp=ts)
            infer_ms.append((time.monotonic() - t_inf) * 1000.0)
            frames_sampled += 1

            # Scale detections back into original source-frame coordinates
            src_dets = [d.scaled(scale_x, scale_y) for d in raw_dets]
            total_detections += len(src_dets)

            tracks = tracker.update(src_dets, timestamp=ts)
            visible_tracks = [tr for tr in tracks if tr.missed_frames == 0]
            confirmed_ids = {tr.track_id for tr in visible_tracks if tr.is_confirmed}
            if prev_confirmed_ids and confirmed_ids and not (prev_confirmed_ids & confirmed_ids):
                tracker.id_switches += 1
            if confirmed_ids:
                prev_confirmed_ids = confirmed_ids

            if visible_tracks:
                track_dicts: list[dict[str, Any]] = []
                for tr in visible_tracks:
                    td = tr.to_dict()
                    if measure_mouth_activity:
                        patch = _compute_mouth_patch(cv2, frame, tr.bbox_xyxy)
                        activity = 0.0
                        if patch is not None:
                            prev = prev_mouth_patches.get(tr.track_id)
                            if prev is not None and prev.shape == patch.shape:
                                activity = float(cv2.absdiff(prev, patch).mean()) / 255.0
                            prev_mouth_patches[tr.track_id] = patch
                        td["mouth_activity"] = round(activity, 5)
                    track_dicts.append(td)
                frame_tracks.append(
                    {
                        "timestamp": ts,
                        "scene_id": sc.scene_id,
                        "tracks": track_dicts,
                    }
                )

        avg_infer_ms = sum(infer_ms) / len(infer_ms) if infer_ms else 0.0
        stats = {
            "available": True,
            "detector_backend": det.backend_name,
            "model_version": det.model_version,
            "source_width": src_w,
            "source_height": src_h,
            "duration_sec": round(duration, 3),
            "frames_sampled": frames_sampled,
            "total_detections": total_detections,
            "avg_inference_ms": round(avg_infer_ms, 2),
            "within_scene_id_switches": tracker.id_switches,
            "scene_count": len(active_scenes),
        }
        return active_scenes, frame_tracks, stats
    finally:
        cap.release()
        if owns_detector:
            det.close()
