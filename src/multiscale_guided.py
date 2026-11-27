"""Denoise with Anscombe and enhance two guided-filter detail scales."""

import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.special import ndtri
from skimage.restoration import denoise_nl_means

# The installed Windows Python omits the script directory in isolated mode.
if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from baseline_gonzalez import signed_preview
from image_io import PROJECT_ROOT, load_gray_float, save_16bit_png
from improved_mask import guided_filter, normalized_sigmoid_gate, scharr_guided_mask, smoothstep


COUNT_SCALE = 255.0
ANSCOMBE_OFFSET = 3.0 / 8.0


def anscombe_nlm(image):
    """Denoise normalized intensities in a variance-stabilized count domain."""
    original = np.asarray(image, dtype=np.float64)
    stabilized = 2.0 * np.sqrt(COUNT_SCALE * original + ANSCOMBE_OFFSET)

    # This unit-energy diagonal difference estimates noise without a wavelet dependency.
    diagonal = 0.5 * (
        stabilized[:-1, :-1] - stabilized[:-1, 1:]
        - stabilized[1:, :-1] + stabilized[1:, 1:]
    )
    # The 65th percentile avoids a zero estimate when much of the scan is exactly black.
    quantile = 0.65
    sigma = float(np.quantile(np.abs(diagonal), quantile) / ndtri((1.0 + quantile) / 2.0))
    filtered = denoise_nl_means(
        stabilized,
        patch_size=3,
        patch_distance=5,
        h=max(0.25, 0.9 * sigma),
        sigma=sigma,
        fast_mode=True,
        preserve_range=True,
    )

    # Factor the algebraic inverse to map the stabilized zero back to exact zero.
    black_level = 2.0 * np.sqrt(ANSCOMBE_OFFSET)
    restored = (filtered - black_level) * (filtered + black_level) / (4.0 * COUNT_SCALE)
    restored = np.clip(restored, 0.0, 1.0)
    return restored * smoothstep(restored, 0.006, 0.018)


def multiscale_backend(denoised, *, beta_1=1.15, beta_2=1.35):
    """Return the guided layers, tone-mapped base, and enhanced grayscale output."""
    image = np.asarray(denoised, dtype=np.float64)
    fine_base = np.clip(guided_filter(image, image, radius=4, epsilon=0.0008), 0.0, 1.0)
    coarse_base = np.clip(guided_filter(image, image, radius=12, epsilon=0.0025), 0.0, 1.0)
    fine_detail = image - fine_base
    coarse_detail = fine_base - coarse_base

    # OpenCV's histogram operation accepts uint16; the tone fusion remains float64.
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    base_bins = np.rint(coarse_base * 65535.0).astype(np.uint16)
    clahe_base = clahe.apply(base_bins).astype(np.float64) / 65535.0
    shadow_weight = smoothstep(coarse_base, 0.020, 0.075)
    highlight_weight = smoothstep(coarse_base, 0.20, 0.68)
    gamma = 1.0 - 0.55 * shadow_weight * (1.0 - highlight_weight)
    clahe_weight = 0.18 * shadow_weight
    enhanced_base = (1.0 - clahe_weight) * coarse_base**gamma + clahe_weight * clahe_base

    _, gradient_mask = scharr_guided_mask(image)
    gate = normalized_sigmoid_gate(gradient_mask)
    reconstruction = np.clip(
        enhanced_base + gate * (beta_1 * fine_detail + beta_2 * coarse_detail), 0.0, 1.0
    )
    # Use the denoised intensity to suppress dark drift from either base operation.
    enhanced = reconstruction * smoothstep(image, 0.003, 0.035)
    return {
        "B1": fine_base,
        "B2": coarse_base,
        "D1": fine_detail,
        "D2": coarse_detail,
        "base_clahe": clahe_base,
        "gamma_map": gamma,
        "B_enh": enhanced_base,
        "detail_gate": gate,
        "enhanced": enhanced,
    }


def multiscale_steps(image, *, beta_1=1.15, beta_2=1.35):
    """Run the Anscombe–NLM front end and the multiscale enhancement."""
    denoised = anscombe_nlm(image)
    return {
        "denoised": denoised,
        **multiscale_backend(denoised, beta_1=beta_1, beta_2=beta_2),
    }


def main():
    original = load_gray_float(PROJECT_ROOT / "data" / "bone_scan_A.png")
    stages = multiscale_steps(original)
    stages["D1"] = signed_preview(stages["D1"])
    stages["D2"] = signed_preview(stages["D2"])

    output_dir = PROJECT_ROOT / "results" / "intermediate" / "multiscale_guided"
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, image in stages.items():
        save_16bit_png(output_dir / f"{name}.png", image)
    print(f"Saved {len(stages)} grayscale PNGs to {output_dir.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
