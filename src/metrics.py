"""Fixed-ROI and full-reference metrics for normalized grayscale scans."""

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.ndimage import binary_closing, binary_dilation, binary_fill_holes
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


SATURATION_LEVEL = 250.0 / 255.0


@dataclass(frozen=True)
class FixedROIs:
    foreground: np.ndarray
    background: np.ndarray
    pure_black: np.ndarray


def fixed_rois(original):
    """Identify the skeleton and a low-gray ring once, using original A only."""
    threshold = original >= 22.0 / 255.0
    body = binary_fill_holes(binary_closing(threshold, iterations=3))
    foreground = threshold & body
    outside_ring = binary_dilation(body, iterations=3) & ~body
    background = outside_ring & (original <= 16.0 / 255.0)
    if not foreground.any() or not background.any() or np.ptp(original[background]) == 0:
        raise ValueError("Original A must provide a foreground and a variable low-gray rim.")
    return FixedROIs(foreground, background, original == 0.0)


def contrast_and_background_noise(image, rois):
    background_pixels = image[rois.background]
    background_sigma = float(background_pixels.std())
    contrast = abs(float(image[rois.foreground].mean() - background_pixels.mean()))
    return contrast / (background_sigma + 1e-8), background_sigma


def average_gradient(image, foreground):
    """Mean forward-difference magnitude at fixed foreground anchors."""
    dy = image[1:, :-1] - image[:-1, :-1]
    dx = image[:-1, 1:] - image[:-1, :-1]
    return float(np.hypot(dx, dy)[foreground[:-1, :-1]].mean() / np.sqrt(2.0))


def foreground_eme(image, foreground, block_size=8):
    """Mean stabilized log range ratio in blocks with at least four foreground pixels."""
    values = []
    floor = 1.0 / 255.0
    for y in range(0, image.shape[0], block_size):
        for x in range(0, image.shape[1], block_size):
            block = np.s_[y : y + block_size, x : x + block_size]
            selected = image[block][foreground[block]]
            if selected.size >= 4:
                values.append(20.0 * np.log10((selected.max() + floor) / (selected.min() + floor)))
    return float(np.mean(values))


def image_quality(image, rois):
    """Evaluate one result with the same foreground, rim and zero masks as A."""
    cnr, sigma = contrast_and_background_noise(image, rois)
    roi_union = rois.foreground | rois.background
    gx = cv2.Sobel(image, cv2.CV_64F, 1, 0, ksize=3, scale=1.0 / 8.0)
    gy = cv2.Sobel(image, cv2.CV_64F, 0, 1, ksize=3, scale=1.0 / 8.0)
    counts = np.histogram(image[rois.foreground], bins=256, range=(0.0, 1.0))[0]
    probability = counts[counts > 0] / counts.sum()
    black_total = int(rois.pure_black.sum())
    black_preserved = int(np.count_nonzero(image[rois.pure_black] == 0.0))
    return {
        "cnr": cnr,
        "sigma_bg": sigma,
        "ag": average_gradient(image, rois.foreground),
        "tenengrad": float((gx[rois.foreground] ** 2 + gy[rois.foreground] ** 2).mean()),
        "en": float(-np.sum(probability * np.log2(probability))),
        "eme": foreground_eme(image, rois.foreground),
        "saturation_ratio": float(np.mean(image[roi_union] >= SATURATION_LEVEL)),
        "black_preserved": black_preserved,
        "black_total": black_total,
        "black_preservation_rate": black_preserved / black_total,
    }


def reference_scores(reference, estimate):
    """PSNR and SSIM at the experiment's common normalized data range."""
    return (
        float(peak_signal_noise_ratio(reference, estimate, data_range=1)),
        float(structural_similarity(reference, estimate, data_range=1)),
    )
