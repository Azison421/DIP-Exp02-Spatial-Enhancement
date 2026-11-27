"""Enhance the scan with a guided Scharr mask and highlight-aware gamma."""

import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.special import expit

# The installed Windows Python omits the script directory in isolated mode.
if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from baseline_gonzalez import DEFAULT_GAMMA, EPSILON, laplacian_response, signed_preview
from image_io import PROJECT_ROOT, load_gray_float, save_16bit_png


MASK_RADIUS = 3
MASK_EPSILON = 0.001


def guided_filter(guide, source, *, radius, epsilon):
    """Apply the grayscale local linear guided filter (He, Sun & Tang, ECCV 2010)."""
    guide = np.asarray(guide, dtype=np.float64)
    source = np.asarray(source, dtype=np.float64)
    width = 2 * radius + 1

    def mean_window(values):
        return cv2.boxFilter(values, cv2.CV_64F, (width, width))

    guide_mean = mean_window(guide)
    source_mean = mean_window(source)
    guide_variance = np.maximum(mean_window(guide**2) - guide_mean**2, 0.0)
    covariance = mean_window(guide * source) - guide_mean * source_mean
    slope = covariance / (guide_variance + epsilon)
    intercept = source_mean - slope * guide_mean
    return mean_window(slope) * guide + mean_window(intercept)


def scharr_guided_mask(image, *, radius=MASK_RADIUS, epsilon=MASK_EPSILON):
    """Return the Scharr magnitude and the normalized guided gradient mask."""
    original = np.asarray(image, dtype=np.float64)
    gradient_x = cv2.Scharr(original, cv2.CV_64F, 1, 0)
    gradient_y = cv2.Scharr(original, cv2.CV_64F, 0, 1)
    gradient = np.hypot(gradient_x, gradient_y)
    smoothed = np.maximum(
        guided_filter(original, gradient, radius=radius, epsilon=epsilon), 0.0
    )
    return gradient, smoothed / (smoothed.max() + EPSILON)


def scharr_guided_ablation(image, *, radius=MASK_RADIUS, epsilon=MASK_EPSILON):
    """Return the classic v2 result with only the gradient and mask filter replaced."""
    original = np.asarray(image, dtype=np.float64)
    gradient, mask = scharr_guided_mask(original, radius=radius, epsilon=epsilon)
    laplacian = laplacian_response(original)
    sharpened = np.clip(original + laplacian, 0.0, 1.0)
    added = np.clip(original + sharpened * mask, 0.0, 1.0)
    return {
        "scharr": gradient,
        "guided_mask": mask,
        "laplacian": laplacian,
        "scharr_guided_only": added**DEFAULT_GAMMA,
    }


def smoothstep(values, low, high):
    """Smoothly ramp from zero below low to one above high."""
    position = np.clip((values - low) / (high - low), 0.0, 1.0)
    return position**2 * (3.0 - 2.0 * position)


def normalized_sigmoid_gate(mask):
    """Map a normalized gradient through a sigmoid anchored at zero and one."""
    slope = 15.0
    threshold = 0.12
    gate_at_zero = expit(-slope * threshold)
    gate_at_one = expit(slope * (1.0 - threshold))
    return (expit(slope * (mask - threshold)) - gate_at_zero) / (gate_at_one - gate_at_zero)


def improved_mask_steps(
    image,
    *,
    radius=MASK_RADIUS,
    epsilon=MASK_EPSILON,
    detail_threshold=0.06,
    alpha=0.30,
    dark_gamma=0.48,
):
    """Return the ablative control, intermediate maps, and full enhancement."""
    original = np.asarray(image, dtype=np.float64)
    stages = scharr_guided_ablation(original, radius=radius, epsilon=epsilon)
    laplacian = stages["laplacian"]
    detail = np.sign(laplacian) * np.maximum(np.abs(laplacian) - detail_threshold, 0.0)

    gate = normalized_sigmoid_gate(stages["guided_mask"])
    injection = alpha * gate * detail
    pre_gamma = np.clip(original + injection, 0.0, 1.0)

    tone_base = np.clip(guided_filter(original, pre_gamma, radius=7, epsilon=0.005), 0.0, 1.0)
    # Keep the darkest levels near identity and ease back to identity at highlights.
    shadow_weight = smoothstep(tone_base, 0.015, 0.058)
    highlight_weight = smoothstep(tone_base, 0.44, 0.69)
    gamma_map = 1.0 - (1.0 - dark_gamma) * shadow_weight * (1.0 - highlight_weight)

    return {
        **stages,
        "laplacian_soft": detail,
        "sigmoid_gate": gate,
        "detail_injection": injection,
        "pre_gamma": pre_gamma,
        "tone_base": tone_base,
        "gamma_map": gamma_map,
        "enhanced": pre_gamma**gamma_map,
    }


def main():
    original = load_gray_float(PROJECT_ROOT / "data" / "bone_scan_A.png")
    stages = improved_mask_steps(original)
    gradient = stages["scharr"]
    previews = {
        "scharr": gradient / (gradient.max() + EPSILON),
        "guided_mask": stages["guided_mask"],
        "scharr_guided_only": stages["scharr_guided_only"],
        "laplacian_soft": signed_preview(stages["laplacian_soft"]),
        "sigmoid_gate": stages["sigmoid_gate"],
        "detail_injection": signed_preview(stages["detail_injection"]),
        "pre_gamma": stages["pre_gamma"],
        "tone_base": stages["tone_base"],
        "gamma_map": stages["gamma_map"],
        "enhanced": stages["enhanced"],
    }
    output_dir = PROJECT_ROOT / "results" / "intermediate" / "improved_mask"
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, preview in previews.items():
        save_16bit_png(output_dir / f"{name}.png", preview)
    print(f"Saved {len(previews)} grayscale PNGs to {output_dir.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
