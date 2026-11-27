"""Train a compact Noise2Fast-style denoiser and apply multiscale enhancement."""

import os
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.ndimage import binary_closing, binary_fill_holes
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

# Keep the CUDA driver from writing a kernel cache outside the project.
os.environ.setdefault("CUDA_CACHE_DISABLE", "1")
import torch
from torch import nn
from torch.nn import functional as F

# The installed Windows Python omits the script directory in isolated mode.
if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from advanced_spatial import advanced_spatial_steps
from baseline_gonzalez import classic_steps
from image_io import PROJECT_ROOT, load_gray_float, save_16bit_png
from improved_mask import improved_mask_steps, smoothstep
from multiscale_guided import anscombe_nlm, multiscale_backend, multiscale_steps


DEFAULT_STEPS = 320
DEFAULT_SEED = 2026
CHANNELS = 8
PATCH_SIZE = 32
PATCHES_PER_STEP = 4
CHECKPOINT_INTERVAL = 32


def checkerboard_pairs(image):
    """Return horizontal and vertical Noise2Fast pairs in both directions."""
    def split_rows(pixels):
        width = pixels.shape[1] // 2 * 2
        left = pixels[:, :width:2]
        right = pixels[:, 1:width:2]
        odd_row = np.arange(pixels.shape[0])[:, None] % 2 == 1
        return np.where(odd_row, right, left), np.where(odd_row, left, right)

    horizontal_even, horizontal_odd = split_rows(image)
    vertical_even, vertical_odd = split_rows(image.T)
    vertical_even, vertical_odd = vertical_even.T, vertical_odd.T
    return (
        (horizontal_even, horizontal_odd),
        (horizontal_odd, horizontal_even),
        (vertical_even, vertical_odd),
        (vertical_odd, vertical_even),
    )


def _compact_cnn(seed):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = nn.Sequential(
            nn.Conv2d(1, CHANNELS, 3, padding=1, dtype=torch.float64),
            nn.ReLU(),
            nn.Conv2d(CHANNELS, CHANNELS, 3, padding=1, dtype=torch.float64),
            nn.ReLU(),
            nn.Conv2d(CHANNELS, CHANNELS, 3, padding=1, dtype=torch.float64),
            nn.ReLU(),
            nn.Conv2d(CHANNELS, 1, 1, dtype=torch.float64),
        )
        nn.init.constant_(model[-1].bias, -2.0)
    return model


def _train_single_image(original, device, steps, seed):
    pairs = [
        torch.as_tensor(np.stack(pair), device=device) for pair in checkerboard_pairs(original)
    ]
    full = torch.as_tensor(original, device=device)[None, None]
    rng = np.random.default_rng(seed)
    model = _compact_cnn(seed).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
    best_prediction = None
    best_error = float("inf")

    with torch.backends.cudnn.flags(enabled=True, benchmark=False, deterministic=True):
        for step in range(1, steps + 1):
            pair = pairs[(step - 1) % len(pairs)]
            height, width = pair.shape[-2:]
            size = min(PATCH_SIZE, height, width)
            rows = rng.integers(0, height - size + 1, size=PATCHES_PER_STEP)
            cols = rng.integers(0, width - size + 1, size=PATCHES_PER_STEP)
            patches = torch.stack(
                [pair[:, r : r + size, c : c + size] for r, c in zip(rows, cols)]
            )
            optimizer.zero_grad(set_to_none=True)
            loss = F.binary_cross_entropy_with_logits(model(patches[:, :1]), patches[:, 1:])
            loss.backward()
            optimizer.step()

            if step % CHECKPOINT_INTERVAL == 0 or step == steps:
                with torch.no_grad():
                    prediction = torch.sigmoid(model(full))
                    error = F.mse_loss(prediction, full).item()
                if error < best_error:
                    best_error = error
                    best_prediction = prediction

    return best_prediction[0, 0].cpu().numpy()


def _preserve_black(original, prediction):
    positive = original > 0.0
    # A gap above zero makes the measured black level reliable. Otherwise keep
    # exterior-connected zeros and let the model recover interior noise dropouts.
    if positive.any() and np.quantile(original[positive], 0.02) < 0.02:
        positive = binary_fill_holes(positive)
    return prediction * smoothstep(prediction, 0.008, 0.025) * positive


def noise2fast_denoise(image, *, device=None, steps=DEFAULT_STEPS, seed=DEFAULT_SEED):
    """Train from one grayscale image and return its float64 denoised estimate."""
    original = np.asarray(image, dtype=np.float64)
    if original.ndim != 2 or min(original.shape) < 2 or steps < 1:
        raise ValueError("Training requires a 2D image of at least 2 x 2 and a positive step count.")
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    previous_threads = torch.get_num_threads()
    if device.type == "cpu" and previous_threads > 4:
        torch.set_num_threads(4)
    try:
        prediction = _train_single_image(original, device, steps, seed)
    finally:
        if device.type == "cpu" and previous_threads > 4:
            torch.set_num_threads(previous_threads)
    return _preserve_black(original, prediction)


def ai_hybrid_steps(image, *, device=None, steps=DEFAULT_STEPS, seed=DEFAULT_SEED):
    """Run the self-supervised front end and the shared multiscale backend."""
    denoised = noise2fast_denoise(image, device=device, steps=steps, seed=seed)
    return {"denoised": denoised, **multiscale_backend(denoised)}


def _timed_runs(denoiser, image):
    elapsed_ms = []
    for _ in range(4):
        started = perf_counter()
        result = denoiser(image)
        elapsed_ms.append(1000.0 * (perf_counter() - started))
    return result, elapsed_ms[0], float(np.median(elapsed_ms[1:]))


def _quality(reference, estimate):
    return (
        peak_signal_noise_ratio(reference, estimate, data_range=1),
        structural_similarity(reference, estimate, data_range=1),
    )


def _average_gradient(image, foreground):
    dy = image[1:, :-1] - image[:-1, :-1]
    dx = image[:-1, 1:] - image[:-1, :-1]
    return np.hypot(dx, dy)[foreground[:-1, :-1]].mean() / np.sqrt(2.0)


def main():
    data = PROJECT_ROOT / "data"
    original = load_gray_float(data / "bone_scan_A.png")
    reference = load_gray_float(data / "synthetic_noisy" / "reference.png")
    noisy = load_gray_float(data / "synthetic_noisy" / "noise_medium.png")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def train_frontend(image):
        return noise2fast_denoise(image, device=device)

    ai_a, ai_first, ai_ms = _timed_runs(train_frontend, original)
    nlm_a, nlm_first, nlm_ms = _timed_runs(anscombe_nlm, original)
    ai_noisy = train_frontend(noisy)
    ai_reference = train_frontend(reference)
    enhanced = multiscale_backend(ai_a)["enhanced"]
    ai_outputs = (
        enhanced,
        multiscale_backend(ai_noisy)["enhanced"],
        multiscale_backend(ai_reference)["enhanced"],
    )
    nlm_noisy = anscombe_nlm(noisy)
    nlm_outputs = (
        multiscale_backend(nlm_a)["enhanced"],
        multiscale_backend(nlm_noisy)["enhanced"],
        multiscale_backend(anscombe_nlm(reference))["enhanced"],
    )
    samples = (original, noisy, reference)
    methods = (
        ("经典基线", tuple(classic_steps(x)["H"] for x in samples), None),
        ("优化掩模", tuple(improved_mask_steps(x)["enhanced"] for x in samples), None),
        ("Anscombe + NLM 多尺度", nlm_outputs, nlm_noisy),
        ("Retinex + 多尺度顶帽", tuple(advanced_spatial_steps(x)["enhanced"] for x in samples), None),
        ("Noise2Fast 风格混合增强", ai_outputs, ai_noisy),
    )
    raw_score = _quality(reference, noisy)
    gpu_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    report = [
        "# 单图自监督去噪对照",
        "",
        f"设备为 {gpu_name}，PyTorch {torch.__version__}。"
        f"训练使用四层 CNN（隐藏层 8 通道）、种子 {DEFAULT_SEED}、{DEFAULT_STEPS} 步和 float64。",
        "",
        "## 原图 A 去噪前端耗时",
        "",
        "AI 从模型创建计到推理结果转回主机，NLM 计完整去噪前端。"
        "两者均在后端增强和存盘前结束计时。首轮含首次调用开销，随后三次取中位数。",
        "",
        "| 前端 | 设备 | 首轮（ms） | 后三轮中位数（ms） |",
        "|---|---|---:|---:|",
        f"| Noise2Fast 风格 | {device.type.upper()} | {ai_first:.2f} | {ai_ms:.2f} |",
        f"| Anscombe + NLM | CPU | {nlm_first:.2f} | {nlm_ms:.2f} |",
        "",
        "## 原图 A 增强结果",
        "",
        "平均梯度使用水平及竖直前向差分的均方根。前景来自原图阈值 22/255，"
        "经三次形态学闭运算和填孔后与阈值掩模相交，各方法复用该区域。",
        "",
        "| 方法 | 平均灰度 | ≥250/255 占比 | 原纯黑保留像素 | 前景平均梯度 |",
        "|---|---:|---:|---:|---:|",
    ]
    black = original == 0.0
    threshold = original >= 22.0 / 255.0
    foreground = threshold & binary_fill_holes(binary_closing(threshold, iterations=3))
    for label, x in (("原图 A", original), *((name, out[0]) for name, out, _ in methods)):
        report.append(
            f"| {label} | {x.mean():.6f} | {np.mean(x >= 250.0 / 255.0):.4%} | "
            f"{np.count_nonzero(x[black] == 0.0)}/{black.sum()} | "
            f"{_average_gradient(x, foreground):.6f} |"
        )

    report.extend([
        "",
        "## 中噪样本",
        "",
        f"未去噪输入直接对参考图为 {raw_score[0]:.2f} dB / {raw_score[1]:.4f}。"
        "前端列直接对参考图，完整流程列比较同一方法各自处理的加噪图与参考图。"
        "自监督模型在每个输入上单独训练。",
        "",
        "| 方法 | 前端 PSNR（dB） | 前端 SSIM | 完整流程 PSNR（dB） | 完整流程 SSIM |",
        "|---|---:|---:|---:|---:|",
    ])
    for label, outputs, denoised in methods:
        front_columns = "— | —"
        if denoised is not None:
            front_psnr, front_ssim = _quality(reference, denoised)
            front_columns = f"{front_psnr:.2f} | {front_ssim:.4f}"
        psnr, ssim = _quality(outputs[2], outputs[1])
        report.append(f"| {label} | {front_columns} | {psnr:.2f} | {ssim:.4f} |")

    output_dir = PROJECT_ROOT / "results" / "intermediate" / "ai_hybrid"
    output_dir.mkdir(parents=True, exist_ok=True)
    save_16bit_png(output_dir / "denoised.png", ai_a)
    save_16bit_png(output_dir / "enhanced.png", enhanced)
    (output_dir / "benchmark.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(f"Saved two grayscale PNGs and benchmark.md to {output_dir.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
