"""
Image Preprocessing Pipeline using OpenCV for Food Label OCR
Seshadripuram Institute of Technology, Mysuru - AIML Miniproject (BCS586)
"""

import cv2
import numpy as np
from PIL import Image
from typing import Dict, Tuple, Any


class LabelPreprocessor:
    """
    Adaptive Computer Vision Preprocessor for packaged food labels:
    - Canonical resolution scaling (upscales tiny labels, caps huge camera shots)
    - Noise-suppressed Tenengrad & Laplacian blur detection
    - Exposure & contrast span diagnostics (distinguishes white paper from washed-out glare)
    - Projection-profile deskewing applied consistently to both display and OCR images
    - Multi-variant OCR representations (CLAHE, Adaptive Gaussian, Polarity-Inverted)
    """

    @staticmethod
    def pil_to_cv(pil_image: Image.Image) -> np.ndarray:
        """Convert PIL Image to OpenCV BGR format."""
        rgb = np.array(pil_image.convert("RGB"))
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    @staticmethod
    def cv_to_pil(cv_image: np.ndarray) -> Image.Image:
        """Convert OpenCV BGR or grayscale image to PIL Image format."""
        if len(cv_image.shape) == 2:
            return Image.fromarray(cv_image)
        rgb = cv2.cvtColor(cv_image, cv2.COLOR_BGR2RGB)
        return Image.fromarray(rgb)

    @staticmethod
    def normalize_resolution(bgr_image: np.ndarray, min_dim: int = 1200, max_dim: int = 1800) -> np.ndarray:
        """
        Resize image into an optimal OCR scale range while preserving aspect ratio.
        Upscales small phone label photos cleanly and caps huge images without coordinate drift.
        """
        h, w = bgr_image.shape[:2]
        longest = max(h, w)
        if longest == 0:
            return bgr_image
        if longest > max_dim:
            scale = max_dim / float(longest)
            return cv2.resize(bgr_image, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
        if longest < min_dim:
            scale = min_dim / float(longest)
            return cv2.resize(bgr_image, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_CUBIC)
        return bgr_image.copy()

    @staticmethod
    def estimate_quality(bgr_image: np.ndarray) -> Dict[str, Any]:
        """
        Estimate label readability and OCR viability metrics:
        - Noise-suppressed edge sharpness (Gaussian-smoothed Laplacian + Tenengrad energy)
        - Percentile contrast span (P95 - P05)
        - Specular wash-out / underexposure detection
        """
        gray = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2GRAY)

        # Mild smoothing suppresses high-frequency sensor/Gaussian noise before measuring edge sharpness
        smoothed = cv2.GaussianBlur(gray, (5, 5), 1.0)
        smoothed_lap_var = float(cv2.Laplacian(smoothed, cv2.CV_64F).var())

        gx = cv2.Sobel(smoothed, cv2.CV_64F, 1, 0, ksize=3)
        gy = cv2.Sobel(smoothed, cv2.CV_64F, 0, 1, ksize=3)
        grad_mag = np.sqrt(gx * gx + gy * gy)
        tenengrad_p95 = float(np.percentile(grad_mag, 95))

        mean_brightness = float(np.mean(gray))
        contrast_std = float(np.std(gray))
        p02, p98 = np.percentile(gray, [2, 98])
        dynamic_span = float(p98 - p02)

        is_blurry = (smoothed_lap_var < 55.0) or (tenengrad_p95 < 32.0)
        is_too_dark = (p98 < 75.0) or (mean_brightness < 25.0 and dynamic_span < 55.0)
        is_washed_out = (mean_brightness > 236.0 and dynamic_span < 80.0) or (p02 > 195.0 and dynamic_span < 55.0)
        is_low_contrast = (dynamic_span < 65.0) or (contrast_std < 18.0)

        sharpness_factor = min(1.0, (smoothed_lap_var / 220.0) * 0.5 + (tenengrad_p95 / 110.0) * 0.5)
        contrast_factor = min(1.0, (dynamic_span / 160.0) * 0.65 + (contrast_std / 45.0) * 0.35)
        exposure_penalty = 0.25 if (is_too_dark or is_washed_out) else 0.0

        raw_score = (sharpness_factor * 0.58 + contrast_factor * 0.42 - exposure_penalty) * 100.0
        viability_score = int(np.clip(round(raw_score), 0, 100))

        reasons = []
        if is_blurry:
            reasons.append(f"Low text edge sharpness (smoothed Laplacian {smoothed_lap_var:.1f}, gradient {tenengrad_p95:.1f})")
        if is_too_dark:
            reasons.append("Image underexposed / insufficient illumination")
        if is_washed_out:
            reasons.append("Image overexposed / washed-out glare obscures print")
        if is_low_contrast:
            reasons.append(f"Low foreground-background contrast (span {dynamic_span:.1f})")

        quality_status = "Degraded" if (reasons or viability_score < 42) else "Good"
        is_viable = (viability_score >= 42) and not (is_blurry and is_low_contrast)

        return {
            "score": viability_score,
            "status": quality_status,
            "laplacian_variance": round(smoothed_lap_var, 2),
            "tenengrad_p95": round(tenengrad_p95, 2),
            "mean_brightness": round(mean_brightness, 2),
            "contrast_std": round(contrast_std, 2),
            "dynamic_span": round(dynamic_span, 2),
            "issues": reasons,
            "is_viable": is_viable
        }

    @staticmethod
    def estimate_skew_angle(gray: np.ndarray) -> float:
        """
        Estimate text-line skew angle in degrees using horizontal projection-profile
        variance maximization over [-18, +18] degrees (OpenCV-version independent).
        """
        h, w = gray.shape[:2]
        if h < 40 or w < 40:
            return 0.0

        # Downscale for rapid projection scoring
        scale = min(1.0, 450.0 / max(h, w))
        small = cv2.resize(gray, (max(32, int(w * scale)), max(32, int(h * scale))), interpolation=cv2.INTER_AREA)

        # Extract edge energy so both light-on-dark and dark-on-light text contribute cleanly
        edges = cv2.Canny(small, 60, 160)
        if np.count_nonzero(edges) < 120:
            return 0.0

        sh, sw = edges.shape
        center = (sw // 2, sh // 2)

        def score_angle(ang: float) -> float:
            mat = cv2.getRotationMatrix2D(center, ang, 1.0)
            rot = cv2.warpAffine(edges, mat, (sw, sh), flags=cv2.INTER_NEAREST, borderValue=0)
            proj = np.sum(rot > 0, axis=1, dtype=np.float64)
            return float(np.var(proj))

        best_angle = 0.0
        best_score = score_angle(0.0)

        # Coarse sweep [-18, +18] at 1.0 deg step
        for ang in range(-18, 19, 1):
            if ang == 0:
                continue
            sc = score_angle(float(ang))
            if sc > best_score * 1.02:
                best_score = sc
                best_angle = float(ang)

        if abs(best_angle) < 1.0:
            return 0.0

        # Fine sweep around best_angle
        refined_angle = best_angle
        refined_score = best_score
        for delta in (-0.5, -0.25, 0.25, 0.5):
            cand = best_angle + delta
            sc = score_angle(cand)
            if sc > refined_score:
                refined_score = sc
                refined_angle = cand

        return round(refined_angle, 2)

    @staticmethod
    def rotate_image(img: np.ndarray, angle: float, border_value: Any = None) -> np.ndarray:
        """Rotate BGR or grayscale image around its center preserving dimensions."""
        if abs(angle) < 0.5:
            return img
        h, w = img.shape[:2]
        center = (w // 2, h // 2)
        mat = cv2.getRotationMatrix2D(center, angle, 1.0)
        if border_value is None:
            border_mode = cv2.BORDER_REPLICATE
            return cv2.warpAffine(img, mat, (w, h), flags=cv2.INTER_CUBIC, borderMode=border_mode)
        return cv2.warpAffine(img, mat, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=border_value)

    @classmethod
    def deskew(cls, gray: np.ndarray) -> Tuple[np.ndarray, float]:
        """Deskew a grayscale label image and return (deskewed_gray, angle_deg)."""
        angle = cls.estimate_skew_angle(gray)
        if abs(angle) < 0.5:
            return gray, 0.0
        return cls.rotate_image(gray, angle), angle

    @classmethod
    def get_pipeline_stages(cls, bgr_image: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Generate all intermediate digital image processing stages in the canonical
        coordinate frame (consistent resolution + consistent deskew rotation).
        """
        canonical = cls.normalize_resolution(bgr_image)
        gray = cv2.cvtColor(canonical, cv2.COLOR_BGR2GRAY)

        # Mild edge-preserving bilateral denoising (keeps small-print letter strokes crisp)
        denoised = cv2.bilateralFilter(gray, d=3, sigmaColor=22, sigmaSpace=22)

        # Contrast Limited Adaptive Histogram Equalization (CLAHE)
        clahe = cv2.createCLAHE(clipLimit=1.9, tileGridSize=(8, 8))
        enhanced = clahe.apply(denoised)

        # Deskew computed on enhanced grayscale and applied consistently to canonical BGR & raw gray
        skew_angle = cls.estimate_skew_angle(enhanced)
        deskewed_gray = cls.rotate_image(enhanced, skew_angle)
        deskewed_bgr = cls.rotate_image(canonical, skew_angle)
        deskewed_raw_gray = cls.rotate_image(gray, skew_angle)

        # Illumination-flattened normalized map for curved bags, glare spots, & shadow bands
        denoised_flat = cv2.bilateralFilter(deskewed_raw_gray, d=3, sigmaColor=18, sigmaSpace=18)
        k = max(35, int(min(denoised_flat.shape[:2]) * 0.10) | 1)
        bg_close = cv2.morphologyEx(denoised_flat, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        bg_smooth = cv2.GaussianBlur(bg_close, (0, 0), sigmaX=k * 0.6)
        flat_div = cv2.divide(denoised_flat, np.maximum(bg_smooth, 1), scale=238)
        p05, p995 = np.percentile(flat_div, [0.5, 99.5])
        flat_norm = np.clip((flat_div.astype(np.float32) - p05) * (255.0 / max(1.0, p995 - p05)), 0, 255).astype(np.uint8)

        # Polarity check: detect white/light text on dark packaging background
        inverted_clahe = cv2.bitwise_not(deskewed_gray)

        # Otsu & Adaptive Gaussian Thresholding on deskewed grayscale
        _, otsu = cv2.threshold(deskewed_gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        adaptive_gauss = cv2.adaptiveThreshold(
            deskewed_gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 25, 11
        )

        return {
            "Original (Canonical)": deskewed_bgr,
            "Grayscale": gray,
            "Bilateral Denoised": denoised,
            "CLAHE Enhanced": enhanced,
            f"Deskewed ({skew_angle:.1f}°)": deskewed_gray,
            "Illumination Flattened": flat_norm,
            "Otsu Binarization": otsu,
            "Adaptive Threshold": adaptive_gauss,
            "Polarity Inverted": inverted_clahe
        }

    @classmethod
    def preprocess_for_ocr(cls, bgr_image: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Backward-compatible helper returning the primary deskewed CLAHE image and quality stats.
        """
        canonical, candidates, quality = cls.prepare_ocr_bundle(bgr_image)
        return candidates["deskewed_clahe"], quality

    @classmethod
    def prepare_ocr_bundle(cls, bgr_image: np.ndarray) -> Tuple[np.ndarray, Dict[str, np.ndarray], Dict[str, Any]]:
        """
        Full end-to-end preprocessing returning:
        - canonical_bgr: resized & deskewed BGR image (exact coordinate frame for evidence boxes)
        - candidates: dict of OCR-ready image variants ('deskewed_clahe', 'flat_norm', 'adaptive', 'inverted_clahe')
        - quality: image quality diagnostics dictionary
        """
        stages = cls.get_pipeline_stages(bgr_image)
        canonical_bgr = stages["Original (Canonical)"]
        quality = cls.estimate_quality(canonical_bgr)

        deskewed_key = next(k for k in stages if k.startswith("Deskewed"))
        deskewed_clahe = stages[deskewed_key]

        # Mild unsharp mask boosts crispness of small-print ingredient letters without haloing
        blurred = cv2.GaussianBlur(deskewed_clahe, (0, 0), 0.9)
        sharpened = cv2.addWeighted(deskewed_clahe, 1.25, blurred, -0.25, 0)

        angle_str = deskewed_key.split("(", 1)[1].split("°", 1)[0]
        deskewed_raw = cls.rotate_image(stages["Grayscale"], float(angle_str))

        # White-on-colored/dark illumination flattening (MORPH_OPEN removes darker jar/wrapper background)
        k_inv = max(35, int(min(deskewed_raw.shape[:2]) * 0.08) | 1)
        bg_open = cv2.morphologyEx(
            deskewed_raw,
            cv2.MORPH_OPEN,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_inv, k_inv)),
        )
        bg_open = cv2.GaussianBlur(bg_open, (0, 0), sigmaX=k_inv * 0.4)
        fg_diff = cv2.subtract(deskewed_raw, bg_open)
        p995_fg = max(20.0, float(np.percentile(fg_diff, 99.5)))
        fg_norm = np.clip(fg_diff.astype(np.float32) * (255.0 / p995_fg), 0, 255).astype(np.uint8)
        flat_inv = cv2.bitwise_not(fg_norm)

        candidates = {
            "deskewed_clahe": sharpened,
            "deskewed_raw": deskewed_raw,
            "flat_norm": stages["Illumination Flattened"],
            "flat_inv": flat_inv,
            "adaptive": stages["Adaptive Threshold"],
            "inverted_clahe": stages["Polarity Inverted"],
            "raw_gray": cv2.cvtColor(bgr_image, cv2.COLOR_BGR2GRAY)
        }
        return canonical_bgr, candidates, quality
