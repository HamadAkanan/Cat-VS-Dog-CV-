"""
OpenCV Image Editing Engine for Cat vs. Dog Studio.

Combines Adobe Lightroom-style interactive adjustments with core computer vision
operations from course chapters:
  - Ch 1.3 (Sampling & Quantization): Spatial downsampling/pixelation, bit-depth quantization.
  - Ch 2   (Image Enhancement): Brightness, contrast, noise reduction, Pillow/OpenCV ops.
  - Ch 5   (OpenCV Core Operations): ROI cropping, BGR channel split/merge/drop,
            copyMakeBorder padding (constant, reflect, reflect_101, replicate, wrap),
            medianBlur noise reduction, and cv2.getTickCount performance timing.
  - Ch 5.2 (Colorspaces & Geometric Transforms): BGR/Gray/HSV conversions, hue shift,
            interpolation modes (INTER_AREA, INTER_LINEAR, INTER_CUBIC), translation,
            rotation, affine shear, and perspective warp.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any, Dict, Tuple

import cv2
import numpy as np


INTERPOLATION_MAP = {
    "linear": cv2.INTER_LINEAR,
    "area": cv2.INTER_AREA,
    "cubic": cv2.INTER_CUBIC,
}

BORDER_MAP = {
    "none": None,
    "constant": cv2.BORDER_CONSTANT,
    "reflect": cv2.BORDER_REFLECT,
    "reflect_101": cv2.BORDER_REFLECT_101,
    "replicate": cv2.BORDER_REPLICATE,
    "wrap": cv2.BORDER_WRAP,
}


@dataclass
class EditParams:
    # Geometry (User + Ch 5 + Ch 5.2)
    crop_x: float = 0.0        # % from left (0..45)
    crop_y: float = 0.0        # % from top (0..45)
    crop_w: float = 100.0      # % width (10..100)
    crop_h: float = 100.0      # % height (10..100)
    rotate: float = 0.0        # degrees (-180..180)
    flip_h: bool = False       # horizontal reflection
    flip_v: bool = False       # vertical reflection
    translate_x: float = 0.0   # % shift (-40..40)
    translate_y: float = 0.0   # % shift (-40..40)
    shear_x: float = 0.0       # affine horizontal shear (-0.4..0.4)
    perspective: float = 0.0   # trapezoidal tilt (-0.35..0.35)
    scale: float = 1.0         # zoom factor (0.5..2.0)
    interpolation: str = "linear"  # linear | area | cubic

    # Borders / Padding (Ch 5: cv2.copyMakeBorder)
    border_type: str = "none"  # none | constant | reflect | reflect_101 | replicate | wrap
    border_size: int = 0       # px (0..80)
    border_color: str = "#1c1c1e"

    # Light (User + Ch 2)
    brightness: float = 0.0    # -100..100
    contrast: float = 0.0      # -100..100
    highlights: float = 0.0    # -100..100
    gamma: float = 1.0         # 0.3..2.5 (exposure tone curve)

    # Color (User + Ch 5 + Ch 5.2)
    saturation: float = 0.0    # -100..100
    hue_shift: float = 0.0     # -90..90 degrees (OpenCV H domain)
    color_space: str = "rgb"   # rgb | gray | hsv_vis
    red_gain: float = 1.0      # 0.0..2.0 (Ch 5 channel split/merge)
    green_gain: float = 1.0    # 0.0..2.0
    blue_gain: float = 1.0     # 0.0..2.0

    # Detail & Effects (User + Ch 1.3 + Ch 2 + Ch 5)
    sharpness: float = 0.0         # 0..100 (unsharp mask)
    noise_type: str = "none"       # none | gaussian | salt_pepper
    noise_amount: float = 0.0      # 0..100
    denoise_median: int = 0        # 0 (off) or odd kernel 3..15 (Ch 5: cv2.medianBlur)
    sampling_factor: int = 1       # 1, 2, 4, 8, 12 (Ch 1.3 spatial subsampling)
    bit_depth: int = 8             # 1..8 bits per channel (Ch 1.3 quantization)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "EditParams":
        valid = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in (data or {}).items() if k in valid}
        return cls(**filtered)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _hex_to_bgr(hex_color: str) -> Tuple[int, int, int]:
    h = (hex_color or "#1c1c1e").lstrip("#")
    if len(h) != 6:
        return (30, 28, 28)
    try:
        r = int(h[0:2], 16)
        g = int(h[2:4], 16)
        b = int(h[4:6], 16)
        return (b, g, r)
    except ValueError:
        return (30, 28, 28)


def _apply_roi_crop(img: np.ndarray, p: EditParams) -> np.ndarray:
    """Crop a Region of Interest using NumPy slicing (Ch 5)."""
    h, w = img.shape[:2]
    x_start = int(np.clip(p.crop_x, 0, 90) / 100.0 * w)
    y_start = int(np.clip(p.crop_y, 0, 90) / 100.0 * h)
    crop_w = max(int(np.clip(p.crop_w, 10, 100) / 100.0 * w), 16)
    crop_h = max(int(np.clip(p.crop_h, 10, 100) / 100.0 * h), 16)
    x_end = min(w, x_start + crop_w)
    y_end = min(h, y_start + crop_h)
    if x_end - x_start < 16 or y_end - y_start < 16:
        return img
    return img[y_start:y_end, x_start:x_end].copy()


def _apply_geometry(img: np.ndarray, p: EditParams) -> np.ndarray:
    """Apply flip, rotation, scale, translation, affine shear, and perspective (Ch 5.2)."""
    out = img
    interp = INTERPOLATION_MAP.get(p.interpolation, cv2.INTER_LINEAR)

    # Reflection (flip)
    if p.flip_h and p.flip_v:
        out = cv2.flip(out, -1)
    elif p.flip_h:
        out = cv2.flip(out, 1)
    elif p.flip_v:
        out = cv2.flip(out, 0)

    h, w = out.shape[:2]

    # Rotation + Scale (cv2.getRotationMatrix2D + cv2.warpAffine)
    scale = float(np.clip(p.scale, 0.5, 2.0))
    angle = float(np.clip(p.rotate, -180.0, 180.0))
    if abs(angle) > 0.01 or abs(scale - 1.0) > 0.01:
        center = (w / 2.0, h / 2.0)
        rot_mat = cv2.getRotationMatrix2D(center, angle, scale)
        out = cv2.warpAffine(
            out, rot_mat, (w, h), flags=interp, borderMode=cv2.BORDER_REFLECT_101
        )

    # Translation (Ch 5.2: 2x3 matrix in warpAffine)
    tx = float(np.clip(p.translate_x, -45.0, 45.0)) / 100.0 * w
    ty = float(np.clip(p.translate_y, -45.0, 45.0)) / 100.0 * h
    if abs(tx) > 0.5 or abs(ty) > 0.5:
        t_mat = np.float32([[1, 0, tx], [0, 1, ty]])
        out = cv2.warpAffine(
            out, t_mat, (w, h), flags=interp, borderMode=cv2.BORDER_CONSTANT, borderValue=(20, 20, 22)
        )

    # Affine shear (Ch 5.2: cv2.getAffineTransform)
    shear = float(np.clip(p.shear_x, -0.4, 0.4))
    if abs(shear) > 0.005:
        shift = shear * h * 0.5
        src_pts = np.float32([[0, 0], [w - 1, 0], [0, h - 1]])
        dst_pts = np.float32([[shift, 0], [w - 1 + shift, 0], [-shift, h - 1]])
        aff_mat = cv2.getAffineTransform(src_pts, dst_pts)
        out = cv2.warpAffine(
            out, aff_mat, (w, h), flags=interp, borderMode=cv2.BORDER_REFLECT_101
        )

    # Perspective tilt (Ch 5.2: cv2.getPerspectiveTransform + warpPerspective)
    persp = float(np.clip(p.perspective, -0.35, 0.35))
    if abs(persp) > 0.005:
        inset = abs(persp) * w * 0.45
        src_pts = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
        if persp > 0:
            dst_pts = np.float32([[inset, 0], [w - 1 - inset, 0], [w - 1, h - 1], [0, h - 1]])
        else:
            dst_pts = np.float32([[0, 0], [w - 1, 0], [w - 1 - inset, h - 1], [inset, h - 1]])
        p_mat = cv2.getPerspectiveTransform(src_pts, dst_pts)
        out = cv2.warpPerspective(
            out, p_mat, (w, h), flags=interp, borderMode=cv2.BORDER_CONSTANT, borderValue=(20, 20, 22)
        )

    return out


def _apply_light(img: np.ndarray, p: EditParams) -> np.ndarray:
    """Adjust brightness, contrast, highlights, and gamma (Ch 2)."""
    out = img.astype(np.float32)

    # Contrast & Brightness (alpha/beta linear transform)
    contrast = float(np.clip(p.contrast, -100, 100))
    brightness = float(np.clip(p.brightness, -100, 100))
    if abs(contrast) > 0.01 or abs(brightness) > 0.01:
        # Map contrast [-100, 100] smoothly to alpha [0.2, 2.2]
        alpha = 1.0 + (contrast / 100.0) * (1.2 if contrast >= 0 else 0.8)
        beta = brightness * 1.28
        out = (out - 127.5) * alpha + 127.5 + beta

    # Highlights adjustment targeting brighter luminance region
    highlights = float(np.clip(p.highlights, -100, 100))
    if abs(highlights) > 0.01:
        norm = np.clip(out / 255.0, 0.0, 1.0)
        # Smooth mask focusing on upper tones (luminance > 0.5)
        lum = 0.114 * norm[:, :, 0] + 0.587 * norm[:, :, 1] + 0.299 * norm[:, :, 2]
        mask = np.clip((lum - 0.45) / 0.55, 0.0, 1.0) ** 1.5
        delta = (highlights / 100.0) * 95.0
        out = out + mask[:, :, np.newaxis] * delta

    out = np.clip(out, 0, 255).astype(np.uint8)

    # Gamma correction (LUT for speed)
    gamma = float(np.clip(p.gamma, 0.3, 2.5))
    if abs(gamma - 1.0) > 0.01:
        inv_g = 1.0 / gamma
        lut = np.array([((i / 255.0) ** inv_g) * 255 for i in range(256)], dtype=np.uint8)
        out = cv2.LUT(out, lut)

    return out


def _apply_color(img: np.ndarray, p: EditParams) -> np.ndarray:
    """Adjust saturation, hue, channel gains (Ch 5), and color space (Ch 5.2)."""
    out = img.copy()

    # Channel gains using NumPy indexing (Ch 5 notes NumPy slicing is faster than cv2.split)
    b_g = float(np.clip(p.blue_gain, 0.0, 2.0))
    g_g = float(np.clip(p.green_gain, 0.0, 2.0))
    r_g = float(np.clip(p.red_gain, 0.0, 2.0))
    if abs(b_g - 1.0) > 0.01 or abs(g_g - 1.0) > 0.01 or abs(r_g - 1.0) > 0.01:
        f = out.astype(np.float32)
        f[:, :, 0] *= b_g
        f[:, :, 1] *= g_g
        f[:, :, 2] *= r_g
        out = np.clip(f, 0, 255).astype(np.uint8)

    # HSV saturation & hue shift (Ch 5.2: cv2.cvtColor)
    sat = float(np.clip(p.saturation, -100, 100))
    hue = float(np.clip(p.hue_shift, -90, 90))
    if abs(sat) > 0.01 or abs(hue) > 0.01:
        hsv = cv2.cvtColor(out, cv2.COLOR_BGR2HSV).astype(np.float32)
        if abs(hue) > 0.01:
            hsv[:, :, 0] = (hsv[:, :, 0] + hue) % 180.0
        if abs(sat) > 0.01:
            sat_scale = 1.0 + (sat / 100.0)
            hsv[:, :, 1] = np.clip(hsv[:, :, 1] * sat_scale, 0, 255)
        out = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

    # Color space preview mode (Ch 5.2)
    if p.color_space == "gray":
        gray = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
        out = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    elif p.color_space == "hsv_vis":
        out = cv2.cvtColor(out, cv2.COLOR_BGR2HSV)

    return out


def _apply_detail_and_effects(img: np.ndarray, p: EditParams) -> np.ndarray:
    """Apply median blur, sharpness, noise, sampling, and quantization."""
    out = img.copy()

    # Noise reduction — Median Blur (Ch 5 example: cv2.medianBlur)
    k = int(np.clip(p.denoise_median, 0, 15))
    if k >= 3:
        if k % 2 == 0:
            k += 1
        out = cv2.medianBlur(out, k)

    # Sharpness via unsharp masking
    sharp = float(np.clip(p.sharpness, 0, 100))
    if sharp > 0.5:
        amount = (sharp / 100.0) * 2.2
        blurred = cv2.GaussianBlur(out, (0, 0), sigmaX=1.8)
        out = cv2.addWeighted(out, 1.0 + amount, blurred, -amount, 0)

    # Synthetic noise (Gaussian or Salt & Pepper)
    n_amt = float(np.clip(p.noise_amount, 0, 100))
    if p.noise_type != "none" and n_amt > 0.5:
        rng = np.random.default_rng(seed=42)
        if p.noise_type == "gaussian":
            sigma = (n_amt / 100.0) * 65.0
            noise = rng.normal(0.0, sigma, out.shape).astype(np.float32)
            out = np.clip(out.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        elif p.noise_type == "salt_pepper":
            prob = (n_amt / 100.0) * 0.18
            rand_mask = rng.random(out.shape[:2])
            out[rand_mask < (prob / 2.0)] = 0
            out[rand_mask > 1.0 - (prob / 2.0)] = 255

    # Spatial Sampling / Subsampling (Ch 1.3: pixelation / aliasing)
    factor = int(np.clip(p.sampling_factor, 1, 16))
    if factor > 1:
        h, w = out.shape[:2]
        sw = max(8, w // factor)
        sh = max(8, h // factor)
        small = cv2.resize(out, (sw, sh), interpolation=cv2.INTER_AREA)
        out = cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)

    # Quantization / Bit-Depth Reduction (Ch 1.3: L = 2^b levels)
    bits = int(np.clip(p.bit_depth, 1, 8))
    if bits < 8:
        levels = 2 ** bits
        step = 255.0 / max(1, levels - 1)
        out = np.round(out.astype(np.float32) / step) * step
        out = np.clip(out, 0, 255).astype(np.uint8)

    return out


def _apply_border(img: np.ndarray, p: EditParams) -> np.ndarray:
    """Apply padding border using cv2.copyMakeBorder (Ch 5)."""
    border_flag = BORDER_MAP.get(p.border_type)
    size = int(np.clip(p.border_size, 0, 80))
    if border_flag is None or size <= 0:
        return img
    if border_flag == cv2.BORDER_CONSTANT:
        return cv2.copyMakeBorder(
            img, size, size, size, size, border_flag, value=_hex_to_bgr(p.border_color)
        )
    return cv2.copyMakeBorder(img, size, size, size, size, border_flag)


def apply_edits(img_bgr: np.ndarray, params: EditParams) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Execute the full OpenCV pipeline and measure elapsed time with cv2.getTickCount (Ch 5).

    Returns:
        (edited_bgr_image, metadata_dict)
    """
    t_start = cv2.getTickCount()

    out = _apply_roi_crop(img_bgr, params)
    out = _apply_geometry(out, params)
    out = _apply_light(out, params)
    out = _apply_color(out, params)
    out = _apply_detail_and_effects(out, params)
    out = _apply_border(out, params)

    t_end = cv2.getTickCount()
    elapsed_ms = ((t_end - t_start) / cv2.getTickFrequency()) * 1000.0

    h, w = out.shape[:2]
    levels = 2 ** int(np.clip(params.bit_depth, 1, 8))
    meta = {
        "process_time_ms": round(elapsed_ms, 2),
        "width": int(w),
        "height": int(h),
        "channels": int(out.shape[2]) if out.ndim == 3 else 1,
        "dtype": str(out.dtype),
        "quantization_levels": levels,
        "sampling_factor": int(np.clip(params.sampling_factor, 1, 16)),
    }
    return out, meta
