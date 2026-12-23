"""Common FaceDetector adapter interface and OpenCV YuNet / Haar implementations.

Model license notice:
- YuNet (face_detection_yunet_2023mar.onnx) from OpenCV Zoo is MIT-licensed:
  https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from clipdev.storage.paths import ClipDevPaths, get_paths

logger = logging.getLogger(__name__)

YUNET_FILENAME = "face_detection_yunet_2023mar.onnx"
YUNET_MODEL_VERSION = "yunet_2023mar"
YUNET_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/"
    "face_detection_yunet_2023mar.onnx"
)


@dataclass(frozen=True)
class FaceDetection:
    """Single detected face in source-frame pixel coordinates (x1, y1, x2, y2)."""

    bbox_xyxy: tuple[float, float, float, float]
    confidence: float
    timestamp: float = 0.0
    landmarks: tuple[tuple[float, float], ...] | None = None

    @property
    def width(self) -> float:
        return max(0.0, self.bbox_xyxy[2] - self.bbox_xyxy[0])

    @property
    def height(self) -> float:
        return max(0.0, self.bbox_xyxy[3] - self.bbox_xyxy[1])

    @property
    def area(self) -> float:
        return self.width * self.height

    @property
    def center(self) -> tuple[float, float]:
        return ((self.bbox_xyxy[0] + self.bbox_xyxy[2]) / 2.0, (self.bbox_xyxy[1] + self.bbox_xyxy[3]) / 2.0)

    def to_xywh_int(self) -> tuple[int, int, int, int]:
        x1, y1, x2, y2 = self.bbox_xyxy
        return (int(round(x1)), int(round(y1)), int(round(max(0.0, x2 - x1))), int(round(max(0.0, y2 - y1))))

    def normalized(self, frame_w: int, frame_h: int) -> tuple[float, float, float, float]:
        fw = float(max(1, frame_w))
        fh = float(max(1, frame_h))
        x1, y1, x2, y2 = self.bbox_xyxy
        return (x1 / fw, y1 / fh, x2 / fw, y2 / fh)

    def scaled(self, scale_x: float, scale_y: float) -> FaceDetection:
        x1, y1, x2, y2 = self.bbox_xyxy
        scaled_lm = (
            tuple((px * scale_x, py * scale_y) for px, py in self.landmarks)
            if self.landmarks is not None
            else None
        )
        return FaceDetection(
            bbox_xyxy=(x1 * scale_x, y1 * scale_y, x2 * scale_x, y2 * scale_y),
            confidence=self.confidence,
            timestamp=self.timestamp,
            landmarks=scaled_lm,
        )


class FaceDetector(ABC):
    """Abstract interface isolating ClipDev from specific face-detection libraries."""

    backend_name: str = "none"
    model_version: str = "none"

    @abstractmethod
    def initialize(self) -> bool:
        """Initialize underlying model resources. Returns True if ready."""

    @abstractmethod
    def detect(self, frame: Any, timestamp: float = 0.0) -> list[FaceDetection]:
        """Detect faces in a BGR image frame, returning FaceDetection objects in frame coordinates."""

    @abstractmethod
    def close(self) -> None:
        """Release any held model resources cleanly."""


def resolve_yunet_model(paths: ClipDevPaths | None = None, allow_download: bool = True) -> Path | None:
    """Locate (or download once) the compact (~227 KB) OpenCV YuNet ONNX model under D:\\ClipDevData."""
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


class YuNetFaceDetector(FaceDetector):
    """OpenCV FaceDetectorYN (YuNet) CPU detector adapter."""

    backend_name = "yunet"
    model_version = YUNET_MODEL_VERSION

    def __init__(
        self,
        confidence_threshold: float = 0.6,
        max_faces: int = 4,
        paths: ClipDevPaths | None = None,
        allow_download: bool = True,
    ) -> None:
        self.confidence_threshold = float(confidence_threshold)
        self.max_faces = max(1, int(max_faces))
        self.paths = paths
        self.allow_download = allow_download
        self._det: Any | None = None

    def initialize(self) -> bool:
        try:
            import cv2  # type: ignore[import-not-found]
        except Exception:
            return False
        if not hasattr(cv2, "FaceDetectorYN"):
            return False
        model_path = resolve_yunet_model(paths=self.paths, allow_download=self.allow_download)
        if model_path is None:
            return False
        try:
            self._det = cv2.FaceDetectorYN.create(
                str(model_path),
                "",
                (320, 320),
                self.confidence_threshold,
                0.3,
                5000,
            )
            return True
        except Exception as exc:
            logger.debug("YuNet initialization failed: %s", exc)
            self._det = None
            return False

    def detect(self, frame: Any, timestamp: float = 0.0) -> list[FaceDetection]:
        if self._det is None or frame is None:
            return []
        h, w = frame.shape[:2]
        self._det.setInputSize((w, h))
        _, faces = self._det.detect(frame)
        if faces is None or len(faces) == 0:
            return []
        detections: list[FaceDetection] = []
        for row in faces:
            x, y, bw, bh = float(row[0]), float(row[1]), float(row[2]), float(row[3])
            score = float(row[14]) if len(row) >= 15 else 1.0
            if bw < 20.0 or bh < 20.0 or score < self.confidence_threshold:
                continue
            x1 = max(0.0, x)
            y1 = max(0.0, y)
            x2 = min(float(w), x + bw)
            y2 = min(float(h), y + bh)
            if x2 <= x1 or y2 <= y1:
                continue
            lm = None
            if len(row) >= 14:
                lm = tuple((float(row[i]), float(row[i + 1])) for i in range(4, 14, 2))
            detections.append(
                FaceDetection(
                    bbox_xyxy=(x1, y1, x2, y2),
                    confidence=score,
                    timestamp=timestamp,
                    landmarks=lm,
                )
            )
        detections.sort(key=lambda d: d.area * d.confidence, reverse=True)
        return detections[: self.max_faces]

    def close(self) -> None:
        self._det = None


class HaarFaceDetector(FaceDetector):
    """Fallback OpenCV 4.x Haar Cascade adapter."""

    backend_name = "haar"
    model_version = "haarcascade_frontalface_default"

    def __init__(self, max_faces: int = 4) -> None:
        self.max_faces = max(1, int(max_faces))
        self._det: Any | None = None

    def initialize(self) -> bool:
        try:
            import cv2  # type: ignore[import-not-found]
        except Exception:
            return False
        cascade_cls = getattr(cv2, "CascadeClassifier", None)
        if cascade_cls is None or not hasattr(cv2, "data"):
            return False
        cascade_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
        if not cascade_path.is_file():
            return False
        det = cascade_cls(str(cascade_path))
        if det.empty():
            return False
        self._det = det
        return True

    def detect(self, frame: Any, timestamp: float = 0.0) -> list[FaceDetection]:
        if self._det is None or frame is None:
            return []
        import cv2  # type: ignore[import-not-found]

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        h, w = frame.shape[:2]
        faces = self._det.detectMultiScale(gray, scaleFactor=1.15, minNeighbors=5, minSize=(36, 36))
        detections: list[FaceDetection] = []
        for f in faces:
            x1, y1, bw, bh = float(f[0]), float(f[1]), float(f[2]), float(f[3])
            detections.append(
                FaceDetection(
                    bbox_xyxy=(max(0.0, x1), max(0.0, y1), min(float(w), x1 + bw), min(float(h), y1 + bh)),
                    confidence=0.75,
                    timestamp=timestamp,
                )
            )
        detections.sort(key=lambda d: d.area, reverse=True)
        return detections[: self.max_faces]

    def close(self) -> None:
        self._det = None


def create_face_detector(
    confidence_threshold: float = 0.6,
    max_faces: int = 4,
    paths: ClipDevPaths | None = None,
    allow_download: bool = True,
) -> FaceDetector | None:
    """Create and initialize the best available CPU face detector (YuNet preferred, Haar fallback)."""
    for candidate in (
        YuNetFaceDetector(
            confidence_threshold=confidence_threshold,
            max_faces=max_faces,
            paths=paths,
            allow_download=allow_download,
        ),
        HaarFaceDetector(max_faces=max_faces),
    ):
        if candidate.initialize():
            return candidate
    return None
