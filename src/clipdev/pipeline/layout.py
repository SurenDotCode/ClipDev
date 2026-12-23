"""Scene-aware 9:16 layout calculation and FFmpeg video filtergraph builders."""

from __future__ import annotations

from dataclasses import dataclass

from clipdev.models import TARGET_HEIGHT, TARGET_WIDTH
from clipdev.pipeline.crop_planner import CropPlan, build_ffmpeg_crop_xy_expr


@dataclass(frozen=True)
class CropRect:
    x: int
    y: int
    w: int
    h: int


def _even(val: int, minimum: int = 2) -> int:
    v = max(minimum, int(val))
    return v if v % 2 == 0 else v - 1


def clamp_rect(x: int, y: int, w: int, h: int, src_w: int, src_h: int) -> CropRect:
    w = min(_even(w), _even(src_w))
    h = min(_even(h), _even(src_h))
    x = max(0, min(int(x), max(0, src_w - w)))
    y = max(0, min(int(y), max(0, src_h - h)))
    return CropRect(x=x, y=y, w=w, h=h)


def compute_face_crop(
    src_w: int,
    src_h: int,
    face_box: tuple[int, int, int, int] | None,
    target_w: int = TARGET_WIDTH,
    target_h: int = TARGET_HEIGHT,
) -> CropRect:
    """Compute a 9:16 crop centered on the face box with comfortable headroom."""
    target_aspect = target_w / target_h
    crop_h = _even(src_h)
    crop_w = _even(int(round(crop_h * target_aspect)))
    if crop_w > src_w:
        crop_w = _even(src_w)
        crop_h = _even(int(round(crop_w / target_aspect)))

    if face_box is not None:
        fx, fy, fw, fh = face_box
        face_cx = fx + fw / 2.0
        # Slight headroom bias: keep face center around 38% from top
        face_cy = fy + fh * 0.42
        x = int(round(face_cx - crop_w / 2.0))
        y = int(round(face_cy - crop_h * 0.38))
    else:
        x = (src_w - crop_w) // 2
        y = (src_h - crop_h) // 2

    return clamp_rect(x, y, crop_w, crop_h, src_w, src_h)


def compute_facecam_stack_rects(
    src_w: int,
    src_h: int,
    webcam_box: tuple[int, int, int, int] | None,
    facecam_ratio: float = 0.40,
    target_w: int = TARGET_WIDTH,
    target_h: int = TARGET_HEIGHT,
) -> tuple[CropRect, int, int]:
    """Compute webcam crop rect and upper/lower canvas heights for stacked 9:16 layout."""
    ratio = max(0.25, min(0.55, facecam_ratio))
    top_h = _even(int(round(target_h * ratio)))
    bottom_h = target_h - top_h
    top_aspect = target_w / top_h

    if webcam_box is not None:
        fx, fy, fw, fh = webcam_box
        # Expand tightly detected face box into a natural webcam framing
        cam_w = max(fw * 3.0, src_w * 0.22)
        cam_h = cam_w / top_aspect
        if cam_h > src_h:
            cam_h = float(src_h)
            cam_w = cam_h * top_aspect
        cx = fx + fw / 2.0
        cy = fy + fh * 0.48
        x = int(round(cx - cam_w / 2.0))
        y = int(round(cy - cam_h / 2.0))
        cam_rect = clamp_rect(x, y, int(round(cam_w)), int(round(cam_h)), src_w, src_h)
    else:
        # Fallback: should have already switched to blur_background, but return safe center crop
        cam_w = int(round(src_h * 0.5 * top_aspect))
        cam_h = int(round(src_h * 0.5))
        cam_rect = clamp_rect((src_w - cam_w) // 2, 0, cam_w, cam_h, src_w, src_h)

    return cam_rect, top_h, bottom_h


def choose_layout_mode(
    requested_mode: str,
    face_box: tuple[int, int, int, int] | None,
    webcam_box: tuple[int, int, int, int] | None,
) -> tuple[str, str]:
    """Choose a valid layout mode with explicit fallback reasoning."""
    if requested_mode == "facecam_stack":
        if webcam_box is not None:
            return "facecam_stack", ""
        return "blur_background", "No webcam region detected; falling back to blurred-background layout."

    if requested_mode == "face_crop":
        if face_box is not None:
            return "face_crop", ""
        return "face_crop", "No face detected; using centered 9:16 crop fallback."

    return "blur_background", ""


def build_video_filtergraph(
    layout_mode: str,
    src_w: int,
    src_h: int,
    face_box: tuple[int, int, int, int] | None = None,
    webcam_box: tuple[int, int, int, int] | None = None,
    facecam_ratio: float = 0.40,
    subtitle_filter_path: str | None = None,
    target_w: int = TARGET_WIDTH,
    target_h: int = TARGET_HEIGHT,
    crop_plan: CropPlan | None = None,
) -> tuple[str, str]:
    """Build an FFmpeg filter_complex string returning (filtergraph, final_video_label)."""
    if layout_mode == "facecam_stack" and webcam_box is not None:
        cam_rect, top_h, bottom_h = compute_facecam_stack_rects(
            src_w, src_h, webcam_box, facecam_ratio=facecam_ratio, target_w=target_w, target_h=target_h
        )
        # Split source: top = cropped webcam scaled to fill; bottom = centered gameplay cropped/fitted
        fg = (
            f"[0:v]split=2[vtop_in][vbot_in];"
            f"[vtop_in]crop={cam_rect.w}:{cam_rect.h}:{cam_rect.x}:{cam_rect.y},"
            f"scale={target_w}:{top_h}:force_original_aspect_ratio=increase,"
            f"crop={target_w}:{top_h},setsar=1[vtop];"
            f"[vbot_in]scale={target_w}:{bottom_h}:force_original_aspect_ratio=increase,"
            f"crop={target_w}:{bottom_h},setsar=1[vbot];"
            f"[vtop][vbot]vstack=inputs=2[vbase]"
        )
    elif layout_mode == "face_crop":
        if crop_plan is not None and crop_plan.keyframes:
            cw, ch, x_expr, y_expr = build_ffmpeg_crop_xy_expr(crop_plan)
            fg = (
                f"[0:v]crop={cw}:{ch}:{x_expr}:{y_expr},"
                f"scale={target_w}:{target_h}:flags=lanczos,setsar=1[vbase]"
            )
        else:
            crop = compute_face_crop(src_w, src_h, face_box, target_w=target_w, target_h=target_h)
            fg = (
                f"[0:v]crop={crop.w}:{crop.h}:{crop.x}:{crop.y},"
                f"scale={target_w}:{target_h}:flags=lanczos,setsar=1[vbase]"
            )
    else:
        # blur_background: preserve original aspect ratio centered over blurred vertical fill
        fg = (
            f"[0:v]split=2[vbg_in][vfg_in];"
            f"[vbg_in]scale={target_w}:{target_h}:force_original_aspect_ratio=increase,"
            f"crop={target_w}:{target_h},boxblur=20:5,setsar=1[vbg];"
            f"[vfg_in]scale={target_w}:{target_h}:force_original_aspect_ratio=decrease,setsar=1[vfg];"
            f"[vbg][vfg]overlay=(W-w)/2:(H-h)/2[vbase]"
        )

    if subtitle_filter_path:
        fg += f";[vbase]ass='{subtitle_filter_path}'[vout]"
        return fg, "[vout]"

    return fg, "[vbase]"
