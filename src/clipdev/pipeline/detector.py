"""Cheap-to-expensive content profile detection using metadata, OpenCV YuNet faces/motion, scenedetect, and speech ratio."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import httpx

from clipdev.models import DetectionResult, SourceInfo
from clipdev.storage.paths import ClipDevPaths, get_paths

logger = logging.getLogger(__name__)

YUNET_FILENAME = "face_detection_yunet_2023mar.onnx"
YUNET_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/"
    "face_detection_yunet_2023mar.onnx"
)


def resolve_yunet_model(paths: ClipDevPaths | None = None, allow_download: bool = True) -> Path | None:
    """Locate (or download once) the compact (~227 KB) OpenCV YuNet ONNX face model."""
    target_paths = paths or get_paths()
    model_path = target_paths.models / "vision" / YUNET_FILENAME
    if model_path.is_file() and model_path.stat().st_size > 10_000:
        return model_path
    if not allow_download:
        return None
    try:
        model_path.parent.mkdir(parents=True, exist_ok=True)
        with httpx.Client(follow_redirects=True, timeout=20.0) as client:
            resp = client.get(YUNET_URL)
            resp.raise_for_status()
            if len(resp.content) > 10_000:
                model_path.write_bytes(resp.content)
                return model_path
    except Exception as exc:
        logger.debug("Could not download YuNet model: %s", exc)
    return None


def _metadata_hint(source: SourceInfo) -> str | None:
    text = f"{source.title} {source.category}".lower()
    if any(k in text for k in ("podcast", "interview", "episode", "ep.", "ep ", "talk show")):
        return "podcast"
    if any(k in text for k in ("gameplay", "walkthrough", "playthrough", "speedrun", "valorant", "fortnite", "minecraft")):
        return "gameplay"
    return None


def _is_corner_box(x: int, y: int, w: int, h: int, frame_w: int, frame_h: int) -> bool:
    cx = (x + w / 2.0) / max(1, frame_w)
    cy = (y + h / 2.0) / max(1, frame_h)
    area_ratio = (w * h) / max(1.0, float(frame_w * frame_h))
    in_corner_x = cx < 0.30 or cx > 0.70
    in_corner_y = cy < 0.35 or cy > 0.65
    return area_ratio < 0.08 and (in_corner_x and in_corner_y)


def _is_webcam_box(x: int, y: int, w: int, h: int, frame_w: int, frame_h: int) -> bool:
    """Match a webcam overlay in ANY corner OR middle-left / middle-right side edge."""
    cx = (x + w / 2.0) / max(1, frame_w)
    cy = (y + h / 2.0) / max(1, frame_h)
    area_ratio = (w * h) / max(1.0, float(frame_w * frame_h))
    if area_ratio >= 0.08:
        return False
    in_side_band = cx < 0.30 or cx > 0.70
    in_vertical_band = cy < 0.35 or cy > 0.65
    return in_side_band or (in_vertical_band and (cx < 0.40 or cx > 0.60))


def _corner_label(box: tuple[int, int, int, int], frame_w: int, frame_h: int) -> str:
    x, y, w, h = box
    cx = (x + w / 2.0) / max(1, frame_w)
    cy = (y + h / 2.0) / max(1, frame_h)
    vert = "top" if cy < 0.5 else "bottom"
    horiz = "left" if cx < 0.5 else "right"
    return f"{vert}-{horiz} corner"


def _create_face_detector(
    cv2_mod: Any,
    frame_w: int,
    frame_h: int,
    paths: ClipDevPaths | None = None,
) -> tuple[str, Any]:
    """Create the best available CPU face detector (OpenCV YuNet DNN preferred, Haar fallback)."""
    if hasattr(cv2_mod, "FaceDetectorYN"):
        model_path = resolve_yunet_model(paths=paths, allow_download=True)
        if model_path is not None:
            try:
                det = cv2_mod.FaceDetectorYN.create(
                    str(model_path),
                    "",
                    (frame_w, frame_h),
                    0.6,
                    0.3,
                    5000,
                )
                return "yunet", det
            except Exception as exc:
                logger.debug("FaceDetectorYN initialization failed: %s", exc)

    cascade_cls = getattr(cv2_mod, "CascadeClassifier", None)
    if cascade_cls is not None and hasattr(cv2_mod, "data"):
        cascade_path = str(Path(cv2_mod.data.haarcascades) / "haarcascade_frontalface_default.xml")
        if Path(cascade_path).is_file():
            cand = cascade_cls(cascade_path)
            if not cand.empty():
                return "haar", cand

    return "none", None


def _detect_faces_in_frame(
    detector_kind: str,
    detector: Any,
    frame: Any,
    gray: Any,
) -> list[tuple[int, int, int, int]]:
    if detector_kind == "yunet" and detector is not None:
        h, w = frame.shape[:2]
        detector.setInputSize((w, h))
        _, faces = detector.detect(frame)
        if faces is None or len(faces) == 0:
            return []
        boxes: list[tuple[int, int, int, int]] = []
        for row in faces:
            x, y, bw, bh = int(row[0]), int(row[1]), int(row[2]), int(row[3])
            if bw >= 24 and bh >= 24:
                boxes.append((max(0, x), max(0, y), bw, bh))
        return boxes

    if detector_kind == "haar" and detector is not None:
        faces = detector.detectMultiScale(gray, scaleFactor=1.15, minNeighbors=5, minSize=(40, 40))
        return [(int(f[0]), int(f[1]), int(f[2]), int(f[3])) for f in faces]

    return []


def detect_scene_boundaries(
    media_path: Path,
    threshold: float = 27.0,
) -> list[tuple[float, float]]:
    """Detect scene intervals in seconds using PySceneDetect ContentDetector.

    Returns an empty list on error or when no cuts are found (caller falls back to a single layout).
    """
    try:
        from scenedetect import ContentDetector, detect  # type: ignore[import-not-found]

        scenes = detect(str(media_path), ContentDetector(threshold=threshold))
        result: list[tuple[float, float]] = []
        for start_tc, end_tc in scenes:
            s = float(start_tc.seconds)
            e = float(end_tc.seconds)
            if e > s:
                result.append((round(s, 3), round(e, 3)))
        return result
    except Exception as exc:
        logger.debug("Scene detection skipped for %s: %s", media_path, exc)
        return []


def _analyze_frames_opencv(
    media_path: Path,
    sample_count: int = 20,
    paths: ClipDevPaths | None = None,
) -> dict[str, Any]:
    """Sample evenly distributed frames and measure face presence, placement, size, and motion."""
    try:
        import cv2  # type: ignore[import-not-found]
    except Exception as exc:
        logger.debug("OpenCV unavailable for visual content detection: %s", exc)
        return {"available": False}

    cap = cv2.VideoCapture(str(media_path))
    if not cap.isOpened():
        return {"available": False}

    try:
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        if frame_count <= 0 or frame_w <= 0 or frame_h <= 0:
            return {"available": False}

        detector_kind, detector = _create_face_detector(cv2, frame_w, frame_h, paths=paths)
        step = max(1, frame_count // max(1, sample_count))
        indices = list(range(0, frame_count, step))[:sample_count]

        prev_gray = None
        motion_values: list[float] = []
        face_frames = 0
        corner_boxes: list[tuple[int, int, int, int]] = []
        center_boxes: list[tuple[int, int, int, int]] = []

        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            small_gray = cv2.resize(gray, (320, max(1, int(round(320 * frame_h / frame_w)))))
            if prev_gray is not None and prev_gray.shape == small_gray.shape:
                diff = cv2.absdiff(prev_gray, small_gray)
                motion_values.append(float(diff.mean()) / 255.0)
            prev_gray = small_gray

            boxes = _detect_faces_in_frame(detector_kind, detector, frame, gray)
            if boxes:
                face_frames += 1
                largest = max(boxes, key=lambda b: b[2] * b[3])
                if _is_corner_box(*largest, frame_w, frame_h):
                    corner_boxes.append(largest)
                else:
                    center_boxes.append(largest)

        avg_motion = sum(motion_values) / len(motion_values) if motion_values else 0.0
        sampled = max(1, len(indices))
        return {
            "available": True,
            "face_detector_available": detector is not None,
            "detector_backend": detector_kind,
            "frame_w": frame_w,
            "frame_h": frame_h,
            "face_ratio": face_frames / sampled,
            "corner_boxes": corner_boxes,
            "center_boxes": center_boxes,
            "motion_score": round(avg_motion, 4),
        }
    finally:
        cap.release()


def _median_box(boxes: list[tuple[int, int, int, int]]) -> tuple[int, int, int, int] | None:
    if not boxes:
        return None
    xs = sorted(b[0] for b in boxes)
    ys = sorted(b[1] for b in boxes)
    ws = sorted(b[2] for b in boxes)
    hs = sorted(b[3] for b in boxes)
    mid = len(boxes) // 2
    return (xs[mid], ys[mid], ws[mid], hs[mid])


def find_webcam_box(
    media_path: Path,
    sample_count: int = 8,
    paths: ClipDevPaths | None = None,
) -> tuple[tuple[int, int, int, int] | None, str]:
    """Fast corner webcam locator for user-selected `facecam_stream` batches (skips classification & scene detection)."""
    try:
        import cv2  # type: ignore[import-not-found]
    except Exception as exc:
        logger.debug("OpenCV unavailable for webcam detection: %s", exc)
        return None, "none"

    cap = cv2.VideoCapture(str(media_path))
    if not cap.isOpened():
        return None, "none"

    try:
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        if frame_count <= 0 or frame_w <= 0 or frame_h <= 0:
            return None, "none"

        detector_kind, detector = _create_face_detector(cv2, frame_w, frame_h, paths=paths)
        if detector is None:
            return None, detector_kind

        step = max(1, frame_count // max(1, sample_count))
        indices = list(range(0, frame_count, step))[:sample_count]
        corner_boxes: list[tuple[int, int, int, int]] = []
        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            boxes = _detect_faces_in_frame(detector_kind, detector, frame, gray)
            if boxes:
                largest = max(boxes, key=lambda b: b[2] * b[3])
                if _is_webcam_box(*largest, frame_w, frame_h):
                    corner_boxes.append(largest)
        return _median_box(corner_boxes), detector_kind
    finally:
        cap.release()


def detect_content_profile(
    media_path: Path,
    source: SourceInfo,
    speech_ratio: float = 0.0,
    paths: ClipDevPaths | None = None,
) -> DetectionResult:
    """Run metadata + visual (YuNet/Haar) + speech-ratio cascade to classify the batch content profile."""
    hint = _metadata_hint(source)
    visual = _analyze_frames_opencv(media_path, sample_count=20, paths=paths)

    if not visual.get("available"):
        profile = hint or ("podcast" if speech_ratio >= 0.55 else "gameplay")
        return DetectionResult(
            profile=profile,
            confidence=0.45,
            reason="Visual frame inspection unavailable; inferred from metadata and speech ratio.",
            speech_ratio=round(speech_ratio, 4),
            needs_confirmation=True,
        )

    if not visual.get("face_detector_available", False):
        motion = float(visual["motion_score"])
        profile = hint or ("podcast" if speech_ratio >= 0.55 else "gameplay")
        return DetectionResult(
            profile=profile,
            confidence=0.50,
            reason="Face detector model unavailable; confirm profile manually.",
            speech_ratio=round(speech_ratio, 4),
            motion_score=motion,
            needs_confirmation=True,
        )

    face_ratio = float(visual["face_ratio"])
    motion = float(visual["motion_score"])
    backend = str(visual.get("detector_backend", "opencv"))
    corner_boxes: list[tuple[int, int, int, int]] = visual["corner_boxes"]
    center_boxes: list[tuple[int, int, int, int]] = visual["center_boxes"]
    frame_w = int(visual["frame_w"])
    frame_h = int(visual["frame_h"])

    if len(corner_boxes) >= 3 and len(corner_boxes) >= len(center_boxes):
        webcam = _median_box(corner_boxes)
        pos_desc = _corner_label(webcam, frame_w, frame_h) if webcam else "corner"
        return DetectionResult(
            profile="facecam_stream",
            confidence=0.85,
            reason=f"Webcam face detected consistently in {pos_desc} ({backend}).",
            webcam_box=webcam,
            speech_ratio=round(speech_ratio, 4),
            motion_score=motion,
            needs_confirmation=False,
        )

    if face_ratio >= 0.35 and center_boxes:
        face_box = _median_box(center_boxes)
        if hint == "podcast":
            return DetectionResult(
                profile="podcast",
                confidence=0.82,
                reason=f"Centered speaker(s) with podcast metadata ({backend}).",
                primary_face_box=face_box,
                speech_ratio=round(speech_ratio, 4),
                motion_score=motion,
                needs_confirmation=False,
            )
        return DetectionResult(
            profile="talking_head" if speech_ratio >= 0.45 or motion < 0.08 else "podcast",
            confidence=0.75,
            reason=f"Centered face(s) detected across sampled frames ({backend}).",
            primary_face_box=face_box,
            speech_ratio=round(speech_ratio, 4),
            motion_score=motion,
            needs_confirmation=motion >= 0.12,
        )

    if face_ratio < 0.15:
        return DetectionResult(
            profile="gameplay",
            confidence=0.78 if motion >= 0.04 else 0.50,
            reason=f"No consistent faces detected ({backend}); using blur-background layout.",
            speech_ratio=round(speech_ratio, 4),
            motion_score=motion,
            needs_confirmation=motion < 0.04 or speech_ratio >= 0.70,
        )

    return DetectionResult(
        profile=hint or "talking_head",
        confidence=0.45,
        reason=f"Mixed visual signals ({backend}); please confirm the content profile.",
        primary_face_box=_median_box(center_boxes),
        webcam_box=_median_box(corner_boxes),
        speech_ratio=round(speech_ratio, 4),
        motion_score=motion,
        needs_confirmation=True,
    )
