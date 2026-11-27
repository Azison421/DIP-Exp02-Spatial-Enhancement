"""Fuse guided-filter Retinex with multiscale white and black top hats."""

import sys
from pathlib import Path

import cv2
import numpy as np
from skimage.morphology import disk

# The installed Windows Python omits the script directory in isolated mode.
if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from baseline_gonzalez import signed_preview
from image_io import PROJECT_ROOT, load_gray_float, save_16bit_png
from improved_mask import guided_filter, smoothstep


SCALE_WEIGHTS = ((3, 0.50), (5, 0.30), (7, 0.20))
LOG_OFFSET = 0.01


def multiscale_tophats(image):
    """Return disk top-hat responses and their weighted sums."""
    white = np.zeros_like(image)
    black = np.zeros_like(image)
    responses = {}
    for radius, weight in SCALE_WEIGHTS:
        footprint = disk(radius)
        white_response = cv2.morphologyEx(image, cv2.MORPH_TOPHAT, footprint)
        black_response = cv2.morphologyEx(image, cv2.MORPH_BLACKHAT, footprint)
        responses[f"white_tophat_r{radius}"] = white_response
        responses[f"black_tophat_r{radius}"] = black_response
        white += weight * white_response
        black += weight * black_response
    return {**responses, "white_tophat": white, "black_tophat": black}


def advanced_spatial_steps(image, *, illumination_radius=8, illumination_epsilon=0.002):
    """Return the Retinex layers, morphological responses and enhanced image."""
    original = np.asarray(image, dtype=np.float64)
    illumination = np.clip(
        guided_filter(
            original, original, radius=illumination_radius, epsilon=illumination_epsilon
        ),
        0.0,
        1.0,
    )
    reflectance = np.log(original + LOG_OFFSET) - np.log(illumination + LOG_OFFSET)

    shadow_weight = smoothstep(illumination, 0.018, 0.067)
    highlights = smoothstep(np.maximum(illumination, original), 0.38, 0.75)
    gamma = 1.0 - 0.54 * shadow_weight * (1.0 - highlights)
    tone = illumination**gamma
    retinex = np.clip((tone + LOG_OFFSET) * np.exp(0.65 * reflectance) - LOG_OFFSET, 0.0, 1.0)

    hats = multiscale_tophats(original)
    white_gain = 0.18 * (1.0 - retinex) * hats["white_tophat"]
    black_gain = 0.065 * hats["black_tophat"]
    adjustment = shadow_weight * (white_gain - black_gain)
    black_support = smoothstep(original, 0.005, 0.035)
    enhanced = np.clip(retinex + adjustment, 0.0, 1.0) * black_support
    return {
        "illumination": illumination,
        "reflectance": reflectance,
        **hats,
        "retinex": retinex * black_support,
        "enhanced": enhanced,
    }


def main():
    original = load_gray_float(PROJECT_ROOT / "data" / "bone_scan_A.png")
    stages = advanced_spatial_steps(original)
    stages["reflectance"] = signed_preview(stages["reflectance"])

    output_dir = PROJECT_ROOT / "results" / "intermediate" / "advanced_spatial"
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, image in stages.items():
        save_16bit_png(output_dir / f"{name}.png", image)
    print(f"Saved {len(stages)} grayscale PNGs to {output_dir.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
