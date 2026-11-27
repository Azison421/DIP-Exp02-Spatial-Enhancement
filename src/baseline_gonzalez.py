"""Reproduce the classical Gonzalez A–H workflow and its single-method controls."""

import sys
from pathlib import Path

import cv2
import numpy as np

# The installed Windows Python omits the script directory in isolated mode.
if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from image_io import PROJECT_ROOT, load_gray_float, save_16bit_png


LAPLACIAN_KERNEL = np.array(
    [
        [-1, -1, -1],
        [-1, 8, -1],
        [-1, -1, -1],
    ],
    dtype=np.float64,
)
EPSILON = 1e-8
DEFAULT_GAMMA = 0.5


def laplacian_response(image):
    """Return the signed response of the positive-center eight-neighbor kernel."""
    return cv2.filter2D(image, cv2.CV_64F, LAPLACIAN_KERNEL)


def classic_steps(image, *, gamma=DEFAULT_GAMMA, alpha=1.0):
    """Return all stages for a normalized grayscale image, keeping signed responses."""
    original = np.asarray(image, dtype=np.float64)
    laplacian = laplacian_response(original)
    sharpened = np.clip(original + laplacian, 0.0, 1.0)

    gradient_x = cv2.Sobel(original, cv2.CV_64F, 1, 0, ksize=3)
    gradient_y = cv2.Sobel(original, cv2.CV_64F, 0, 1, ksize=3)
    gradient = np.hypot(gradient_x, gradient_y)
    # The running sum in the box filter can leave tiny negatives near zero.
    smoothed = np.maximum(cv2.blur(gradient, (5, 5)), 0.0)
    mask = smoothed / (smoothed.max() + EPSILON)

    product = sharpened * mask
    added = np.clip(original + alpha * product, 0.0, 1.0)
    product_v3 = laplacian * mask
    added_v3 = np.clip(original + alpha * product_v3, 0.0, 1.0)
    return {
        "A": original,
        "B": laplacian,
        "C": sharpened,
        "D": gradient,
        "E": mask,
        "F": product,
        "G": added,
        "H": added**gamma,
        "F_v3": product_v3,
        "G_v3": added_v3,
        "H_v3": added_v3**gamma,
    }


def histogram_equalization(image):
    """Equalize the exact discrete CDF, mapping the lowest present level to zero."""
    _, level_indices, counts = np.unique(
        image.ravel(), return_inverse=True, return_counts=True
    )
    if counts.size == 1:
        return image.copy()
    cdf = np.cumsum(counts, dtype=np.float64)
    equalized_levels = (cdf - cdf[0]) / (cdf[-1] - cdf[0])
    return equalized_levels[level_indices].reshape(image.shape)


def single_method_results(stages):
    """Return HE, Gamma 0.5 and the unmasked Laplacian sharpening stage C."""
    original = stages["A"]
    return {
        "HE_only": histogram_equalization(original),
        "Gamma_only": original**DEFAULT_GAMMA,
        "Laplacian_only": stages["C"],
    }


def signed_preview(response):
    """Map zero to mid-gray for display of signed Laplacian and product arrays."""
    return 0.5 + response / (2.0 * (np.abs(response).max() + EPSILON))


def main():
    original = load_gray_float(PROJECT_ROOT / "data" / "bone_scan_A.png")
    stages = classic_steps(original)
    previews = {**stages, **single_method_results(stages)}
    previews["B"] = signed_preview(stages["B"])
    previews["D"] = stages["D"] / (stages["D"].max() + EPSILON)
    previews["F_v3"] = signed_preview(stages["F_v3"])

    output_dir = PROJECT_ROOT / "results" / "intermediate" / "baseline"
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, preview in previews.items():
        save_16bit_png(output_dir / f"{name}.png", preview)

    print(f"Saved {len(previews)} grayscale PNGs to {output_dir.relative_to(PROJECT_ROOT)}")
    for name in ("F", "H"):
        difference = np.abs(stages[name] - stages[f"{name}_v3"])
        print(
            f"{name} (2nd vs 3rd/4th): "
            f"mean absolute difference={difference.mean():.6f}"
        )


if __name__ == "__main__":
    main()
