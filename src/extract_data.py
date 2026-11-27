"""Extract the course scans and generate the synthetic noise test set."""

from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter


ROOT = Path(__file__).resolve().parent.parent
PRESENTATION = ROOT / "DIP-Exp02-03 空域增强技术-医学图像增强-上机.pptx"
DATA_DIR = ROOT / "data"
ORIGINAL_SCAN = DATA_DIR / "bone_scan_A.png"
SYNTHETIC_DIR = DATA_DIR / "synthetic_noisy"
WHITE_LINE_LEVEL = 240
NOISE_SEED = 2026
NOISE_LEVELS = (
    ("low", 100, 0.01),
    ("medium", 40, 0.02),
    ("high", 15, 0.04),
)


def panel_spans(gray, axis):
    """Return the two half-open panel spans between the three bright bands."""
    # A separator is bright across its full length. Local highlights cannot
    # meet this condition unless they cover a complete row or column.
    white_lines = gray.min(axis=axis) >= WHITE_LINE_LEVEL
    edges = np.flatnonzero(np.diff(np.pad(white_lines, 1)))
    if len(edges) != 6 or edges[0] != 0 or edges[-1] != white_lines.size:
        direction = "rows" if axis == 1 else "columns"
        raise ValueError(f"Expected two panels between three bright bands along {direction}")
    return ((int(edges[1]), int(edges[2])), (int(edges[3]), int(edges[4])))


def extract_data():
    """Save A (top left of image3) and H (bottom right of image4) as grayscale PNGs."""
    targets = (
        ("image3.png", 0, ORIGINAL_SCAN),
        ("image4.png", 1, DATA_DIR / "bone_scan_ref_H.png"),
    )
    DATA_DIR.mkdir(exist_ok=True)

    with ZipFile(PRESENTATION, "r") as presentation:
        for media_name, panel, output_path in targets:
            with Image.open(BytesIO(presentation.read(f"ppt/media/{media_name}"))) as source:
                gray = np.asarray(source.convert("L"))
            left, right = panel_spans(gray, axis=0)[panel]
            top, bottom = panel_spans(gray, axis=1)[panel]
            # The white-line crop leaves one gray column on the right and one
            # (A) or two (H) gray rows at the bottom. Use the same inset for A/H.
            right -= 1
            bottom -= 2
            cropped = gray[top:bottom, left:right]
            Image.fromarray(cropped).save(output_path)

            print(
                f"{output_path.name}: {right - left} x {bottom - top} px, "
                f"crop x=[{left},{right}), y=[{top},{bottom}), "
                f"min={cropped.min()}, max={cropped.max()}, "
                f"mean={cropped.mean():.3f}, std={cropped.std():.3f}"
            )
            print(
                f"  Edge means (top/bottom/left/right): "
                f"{cropped[0].mean():.3f}/{cropped[-1].mean():.3f}/"
                f"{cropped[:, 0].mean():.3f}/{cropped[:, -1].mean():.3f}"
            )


def save_16bit_png(path, image):
    """Encode a normalized float image as a 16-bit grayscale PNG."""
    pixels = np.rint(np.clip(image, 0.0, 1.0) * 65535).astype(np.uint16)
    Image.fromarray(pixels).save(path)


def generate_synthetic_noisy():
    """Generate three Poisson-plus-Gaussian inputs and their shared reference."""
    SYNTHETIC_DIR.mkdir(exist_ok=True)
    with Image.open(ORIGINAL_SCAN) as source:
        original = np.asarray(source, dtype=np.float64) / 255.0
    reference = gaussian_filter(original, sigma=0.65, mode="reflect")
    save_16bit_png(SYNTHETIC_DIR / "reference.png", reference)

    rng = np.random.default_rng(NOISE_SEED)
    for label, poisson_peak, gaussian_sigma in NOISE_LEVELS:
        photon_counts = rng.poisson(reference * poisson_peak)
        gaussian_noise = rng.normal(0.0, gaussian_sigma, size=reference.shape)
        noisy = photon_counts / poisson_peak + gaussian_noise
        filename = f"noise_{label}.png"
        save_16bit_png(SYNTHETIC_DIR / filename, noisy)
        print(f"{filename}: Poisson peak={poisson_peak}, Gaussian sigma={gaussian_sigma}")


if __name__ == "__main__":
    extract_data()
    generate_synthetic_noisy()
