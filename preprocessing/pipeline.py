"""Image preprocessing engine for Bengali handwriting recognition.

Implements EXIF correction, resizing, grayscale, contrast/CLAHE, denoising,
shadow/background normalization, adaptive thresholding, deskew, page-boundary
perspective correction, region/line segmentation, reading-order sorting, and
quality assessment while preserving the original image.
"""
from __future__ import annotations

import io
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageOps


@dataclass
class PreprocessConfig:
    preset: str = "safe_hybrid"
    enable_exif_fix: bool = True
    enable_resize: bool = True
    max_dimension: int = 2400
    enable_perspective_correction: bool = False
    enable_deskew: bool = True
    deskew_min_angle: float = 0.75
    deskew_max_angle: float = 15.0
    enable_shadow_removal: bool = False
    enable_contrast_enhance: bool = False
    enable_clahe: bool = False
    enable_denoise: bool = False
    denoise_method: str = "bilateral"
    enable_adaptive_threshold: bool = False
    output_grayscale: bool = False

    @classmethod
    def from_preset(cls, preset: str) -> "PreprocessConfig":
        if preset == "raw":
            return cls(preset="raw", enable_deskew=False)
        if preset == "safe_hybrid":
            # Preserves ink stroke greyscale gradients that CTC/ViT models rely on
            return cls(preset="safe_hybrid", enable_deskew=True)
        if preset == "photo_cleanup":
            return cls(
                preset="photo_cleanup",
                enable_perspective_correction=True,
                enable_deskew=True,
                enable_shadow_removal=True,
                enable_clahe=True,
                enable_denoise=True,
            )
        if preset == "scan_enhance":
            return cls(
                preset="scan_enhance",
                enable_deskew=True,
                enable_shadow_removal=True,
                enable_contrast_enhance=True,
            )
        if preset == "aggressive_binary":
            return cls(
                preset="aggressive_binary",
                enable_deskew=True,
                enable_shadow_removal=True,
                enable_denoise=True,
                enable_adaptive_threshold=True,
                output_grayscale=True,
            )
        raise ValueError(f"Unknown preprocessing preset: {preset}")


@dataclass
class PreprocessResult:
    original_bgr: np.ndarray
    processed_bgr: np.ndarray
    processed_gray: np.ndarray
    applied_steps: list[str] = field(default_factory=list)
    skew_angle_deg: float = 0.0
    perspective_corrected: bool = False
    quality: dict[str, Any] = field(default_factory=dict)
    text_regions: list[list[float]] = field(default_factory=list)
    segmented_lines: list[list[float]] = field(default_factory=list)


def fix_exif_orientation(pil_img: Image.Image) -> tuple[Image.Image, bool]:
    """Apply EXIF orientation tag if present; return (image, was_rotated)."""
    exif = pil_img.getexif()
    orientation = exif.get(274, 1) if exif else 1
    fixed = ImageOps.exif_transpose(pil_img)
    return fixed, orientation not in (1, None)


def load_image_preserving_original(source: str | Path | bytes | np.ndarray) -> tuple[np.ndarray, bool]:
    """Load an image as BGR uint8 while honoring EXIF orientation."""
    exif_fixed = False
    if isinstance(source, np.ndarray):
        arr = source.copy()
        if arr.ndim == 2:
            arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
        elif arr.shape[2] == 4:
            arr = cv2.cvtColor(arr, cv2.COLOR_BGRA2BGR)
        return arr, False

    if isinstance(source, (str, Path)):
        p = Path(source)
        if not p.exists():
            raise FileNotFoundError(f"Image file not found: {p}")
        data = p.read_bytes()
    elif isinstance(source, (bytes, bytearray)):
        data = bytes(source)
    else:
        raise TypeError(f"Unsupported image input type: {type(source)}")

    try:
        with Image.open(io.BytesIO(data)) as pil_img:
            pil_img.load()
            fixed, exif_fixed = fix_exif_orientation(pil_img)
            rgb = fixed.convert("RGB")
            bgr = cv2.cvtColor(np.array(rgb, dtype=np.uint8), cv2.COLOR_RGB2BGR)
            return bgr, exif_fixed
    except Exception as exc:
        # Fallback to cv2 imdecode for edge formats, fail clearly if corrupt
        arr = np.frombuffer(data, dtype=np.uint8)
        decoded = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if decoded is None:
            raise ValueError(f"Corrupt or unreadable image data: {exc}") from exc
        return decoded, False


def resize_if_needed(image: np.ndarray, max_dimension: int = 2400) -> tuple[np.ndarray, float]:
    """Downscale overly large images preserving aspect ratio; never upscale."""
    h, w = image.shape[:2]
    longest = max(h, w)
    if longest <= max_dimension or max_dimension <= 0:
        return image, 1.0
    scale = max_dimension / float(longest)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
    return resized, scale


def to_grayscale(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return image.copy()
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def enhance_contrast(gray: np.ndarray, low_pct: float = 1.0, high_pct: float = 99.0) -> np.ndarray:
    """Gentle percentile contrast stretching without clipping ink."""
    lo, hi = np.percentile(gray, (low_pct, high_pct))
    if hi - lo < 10:
        return gray.copy()
    stretched = np.clip((gray.astype(np.float32) - lo) * (255.0 / (hi - lo)), 0, 255)
    return stretched.astype(np.uint8)


def apply_clahe(gray: np.ndarray, clip_limit: float = 2.0, tile_grid: tuple[int, int] = (8, 8)) -> np.ndarray:
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid)
    return clahe.apply(gray)


def denoise_image(gray: np.ndarray, method: str = "bilateral") -> np.ndarray:
    if method == "bilateral":
        return cv2.bilateralFilter(gray, d=5, sigmaColor=35, sigmaSpace=35)
    if method == "nlmeans":
        return cv2.fastNlMeansDenoising(gray, h=7, templateWindowSize=7, searchWindowSize=21)
    if method == "median":
        return cv2.medianBlur(gray, 3)
    return gray.copy()


def remove_background_and_shadow(gray: np.ndarray) -> np.ndarray:
    """Estimate uneven paper illumination via morphological closing and divide it out."""
    k = max(15, (min(gray.shape[:2]) // 25) | 1)
    k = min(k, 61)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    bg = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel)
    bg = np.maximum(bg, 1).astype(np.float32)
    norm = np.clip((gray.astype(np.float32) / bg) * 255.0, 0, 255).astype(np.uint8)
    return norm


def adaptive_threshold(gray: np.ndarray, block_size: int = 31, c: int = 12) -> np.ndarray:
    bs = block_size if block_size % 2 == 1 else block_size + 1
    bs = max(3, min(bs, min(gray.shape[:2]) - 1 | 1))
    return cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, bs, c
    )


def estimate_skew_angle(gray: np.ndarray, max_angle: float = 15.0) -> float:
    """Estimate dominant text skew angle in degrees using foreground projection/minAreaRect."""
    h, w = gray.shape[:2]
    scale = min(1.0, 800.0 / max(h, w))
    small = cv2.resize(gray, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
    # Invert adaptive-thresholded foreground
    inv = 255 - small
    thr = cv2.threshold(inv, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    # Connect horizontal words into line blobs
    kx = max(15, small.shape[1] // 30)
    dil = cv2.dilate(thr, cv2.getStructuringElement(cv2.MORPH_RECT, (kx, 3)))
    contours, _ = cv2.findContours(dil, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    angles: list[float] = []
    weights: list[float] = []
    for cnt in contours:
        rect = cv2.minAreaRect(cnt)
        (_, _), (rw, rh), ang = rect
        if rw < 15 or rh < 4:
            continue
        if rw < rh:
            ang += 90.0
            rw, rh = rh, rw
        if rw / max(rh, 1.0) < 2.0:
            continue
        if abs(ang) <= max_angle:
            angles.append(ang)
            weights.append(rw * rh)
    if not angles:
        return 0.0
    # Weighted median-like mean around median
    med = float(np.median(angles))
    if abs(med) > max_angle:
        return 0.0
    return med


def deskew_image(
    image: np.ndarray, min_angle: float = 0.75, max_angle: float = 15.0
) -> tuple[np.ndarray, float]:
    gray = to_grayscale(image)
    angle = estimate_skew_angle(gray, max_angle=max_angle)
    if abs(angle) < min_angle:
        return image, 0.0
    h, w = image.shape[:2]
    center = (w / 2.0, h / 2.0)
    mat = cv2.getRotationMatrix2D(center, angle, 1.0)
    cos = abs(mat[0, 0])
    sin = abs(mat[0, 1])
    new_w = int((h * sin) + (w * cos))
    new_h = int((h * cos) + (w * sin))
    mat[0, 2] += (new_w / 2.0) - center[0]
    mat[1, 2] += (new_h / 2.0) - center[1]
    border = (255, 255, 255) if image.ndim == 3 else 255
    rotated = cv2.warpAffine(
        image, mat, (new_w, new_h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=border
    )
    return rotated, round(float(angle), 3)


def _order_quad_points(pts: np.ndarray) -> np.ndarray:
    rect = np.zeros((4, 2), dtype="float32")
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect


def detect_page_boundary_and_dewarp(
    image: np.ndarray, min_area_ratio: float = 0.35
) -> tuple[np.ndarray, bool]:
    """Detect dominant 4-corner document contour and apply perspective rectification."""
    h, w = image.shape[:2]
    gray = to_grayscale(image)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 50, 150)
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=1)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:5]

    img_area = float(h * w)
    target_quad = None
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area_ratio * img_area or area > 0.96 * img_area:
            continue
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)
        if len(approx) == 4:
            target_quad = approx.reshape(4, 2).astype("float32")
            break

    if target_quad is None:
        return image, False

    rect = _order_quad_points(target_quad)
    (tl, tr, br, bl) = rect
    width_a = np.linalg.norm(br - bl)
    width_b = np.linalg.norm(tr - tl)
    max_w = max(int(width_a), int(width_b))
    height_a = np.linalg.norm(tr - br)
    height_b = np.linalg.norm(tl - bl)
    max_h = max(int(height_a), int(height_b))
    if max_w < 64 or max_h < 64:
        return image, False

    dst = np.array(
        [[0, 0], [max_w - 1, 0], [max_w - 1, max_h - 1], [0, max_h - 1]], dtype="float32"
    )
    m = cv2.getPerspectiveTransform(rect, dst)
    warped = cv2.warpPerspective(image, m, (max_w, max_h), flags=cv2.INTER_CUBIC)
    return warped, True


def sort_reading_order(boxes: list[list[float]]) -> list[list[float]]:
    """Cluster boxes into horizontal rows top-to-bottom, then left-to-right."""
    if not boxes:
        return []
    heights = [max(1.0, b[3] - b[1]) for b in boxes]
    med_h = float(np.median(heights))
    sorted_by_y = sorted(boxes, key=lambda b: (b[1] + b[3]) / 2.0)
    rows: list[list[list[float]]] = []
    row_cys: list[float] = []
    for box in sorted_by_y:
        cy = (box[1] + box[3]) / 2.0
        if rows and abs(cy - row_cys[-1]) < 0.55 * med_h:
            rows[-1].append(box)
            row_cys[-1] = float(np.mean([(b[1] + b[3]) / 2.0 for b in rows[-1]]))
        else:
            rows.append([box])
            row_cys.append(cy)
    ordered: list[list[float]] = []
    for row in rows:
        ordered.extend(sorted(row, key=lambda b: b[0]))
    return ordered


def detect_text_regions(gray: np.ndarray) -> list[list[float]]:
    """Detect coarse text block bounding boxes [x0, y0, x1, y1]."""
    inv = 255 - gray
    thr = cv2.adaptiveThreshold(
        inv, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 25, -10
    )
    h, w = gray.shape[:2]
    kx = max(12, w // 45)
    ky = max(6, h // 90)
    dil = cv2.dilate(thr, cv2.getStructuringElement(cv2.MORPH_RECT, (kx, ky)))
    num, _, stats, _ = cv2.connectedComponentsWithStats(dil, connectivity=8)
    boxes: list[list[float]] = []
    for i in range(1, num):
        x, y, bw, bh, area = stats[i]
        if bw < 12 or bh < 8 or area < 120:
            continue
        boxes.append([float(x), float(y), float(x + bw), float(y + bh)])
    return sort_reading_order(boxes)


def segment_lines(gray: np.ndarray) -> list[list[float]]:
    """Classical horizontal projection + CC line segmentation fallback."""
    inv = 255 - gray
    _, thr = cv2.threshold(inv, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kx = max(10, gray.shape[1] // 60)
    merged = cv2.dilate(thr, cv2.getStructuringElement(cv2.MORPH_RECT, (kx, 2)))
    proj = merged.sum(axis=1) / 255.0
    threshold = max(2.0, 0.015 * gray.shape[1])

    bands: list[tuple[int, int]] = []
    in_band = False
    start = 0
    for y, val in enumerate(proj):
        if val > threshold and not in_band:
            in_band = True
            start = y
        elif val <= threshold and in_band:
            in_band = False
            if y - start >= 6:
                bands.append((start, y))
    if in_band and len(proj) - start >= 6:
        bands.append((start, len(proj)))

    lines: list[list[float]] = []
    for y0, y1 in bands:
        slice_thr = thr[y0:y1, :]
        cols = np.where(slice_thr.sum(axis=0) > 0)[0]
        if len(cols) == 0:
            continue
        x0 = max(0, int(cols[0]) - 2)
        x1 = min(gray.shape[1], int(cols[-1]) + 3)
        if x1 - x0 >= 8:
            lines.append([float(x0), float(y0), float(x1), float(y1)])
    return sort_reading_order(lines)


def assess_image_quality(gray: np.ndarray) -> dict[str, Any]:
    """Compute objective image quality indicators (sharpness, contrast, uneven illumination)."""
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    mean_brightness = float(gray.mean())
    p5, p95 = np.percentile(gray, (5, 95))
    contrast_span = float(p95 - p5)

    # Local background unevenness across 4x4 grid
    h, w = gray.shape[:2]
    gh, gw = max(1, h // 4), max(1, w // 4)
    grid_means = []
    for r in range(4):
        for c in range(4):
            patch = gray[r * gh : min(h, (r + 1) * gh), c * gw : min(w, (c + 1) * gw)]
            if patch.size > 0:
                grid_means.append(float(np.percentile(patch, 85)))
    shadow_unevenness = float(np.std(grid_means)) if grid_means else 0.0

    blur_score = min(1.0, lap_var / 150.0)
    contrast_score = min(1.0, contrast_span / 140.0)
    lighting_score = max(0.0, 1.0 - (shadow_unevenness / 55.0))
    overall = round(0.40 * blur_score + 0.35 * contrast_score + 0.25 * lighting_score, 3)

    warnings: list[str] = []
    if lap_var < 35.0:
        warnings.append("blurry_image")
    if contrast_span < 55.0:
        warnings.append("low_contrast")
    if mean_brightness < 75.0:
        warnings.append("underexposed_dark")
    if shadow_unevenness > 28.0:
        warnings.append("uneven_shadow_lighting")

    return {
        "quality_score": overall,
        "laplacian_variance": round(lap_var, 2),
        "contrast_span_p5_p95": round(contrast_span, 2),
        "mean_brightness": round(mean_brightness, 2),
        "shadow_unevenness": round(shadow_unevenness, 2),
        "warnings": warnings,
        "is_poor_quality": overall < 0.35 or len(warnings) >= 2,
    }


class Preprocessor:
    """Configurable preprocessing pipeline preserving the original image."""

    def __init__(self, config: PreprocessConfig | None = None):
        self.config = config or PreprocessConfig()

    def process(self, source: str | Path | bytes | np.ndarray) -> PreprocessResult:
        original_bgr, exif_fixed = load_image_preserving_original(source)
        steps: list[str] = []
        if exif_fixed:
            steps.append("exif_orientation")

        working = original_bgr.copy()
        if self.config.enable_resize:
            working, scale = resize_if_needed(working, self.config.max_dimension)
            if scale < 1.0:
                steps.append(f"resize({scale:.3f})")

        perspective_corrected = False
        if self.config.enable_perspective_correction:
            working, perspective_corrected = detect_page_boundary_and_dewarp(working)
            if perspective_corrected:
                steps.append("perspective_correction")

        skew_angle = 0.0
        if self.config.enable_deskew:
            working, skew_angle = deskew_image(
                working,
                min_angle=self.config.deskew_min_angle,
                max_angle=self.config.deskew_max_angle,
            )
            if abs(skew_angle) >= self.config.deskew_min_angle:
                steps.append(f"deskew({skew_angle:.2f}deg)")

        gray = to_grayscale(working)
        quality = assess_image_quality(gray)

        if self.config.enable_shadow_removal:
            gray = remove_background_and_shadow(gray)
            steps.append("shadow_removal")

        if self.config.enable_contrast_enhance:
            gray = enhance_contrast(gray)
            steps.append("contrast_stretch")

        if self.config.enable_clahe:
            gray = apply_clahe(gray)
            steps.append("clahe")

        if self.config.enable_denoise:
            gray = denoise_image(gray, method=self.config.denoise_method)
            steps.append(f"denoise({self.config.denoise_method})")

        if self.config.enable_adaptive_threshold:
            gray = adaptive_threshold(gray)
            steps.append("adaptive_threshold")

        if self.config.output_grayscale or any(
            s in steps for s in ("shadow_removal", "contrast_stretch", "clahe", "adaptive_threshold")
        ) or any(s.startswith("denoise") for s in steps):
            processed_bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        else:
            processed_bgr = working

        text_regions = detect_text_regions(gray)
        segmented_lines = segment_lines(gray)

        return PreprocessResult(
            original_bgr=original_bgr,
            processed_bgr=processed_bgr,
            processed_gray=gray,
            applied_steps=steps,
            skew_angle_deg=skew_angle,
            perspective_corrected=perspective_corrected,
            quality=quality,
            text_regions=text_regions,
            segmented_lines=segmented_lines,
        )
