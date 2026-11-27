"""Run the complete spatial enhancement comparison and export tables and figures."""

import os
import sys
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

# The installed Windows Python omits the script directory in isolated mode.
if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from advanced_spatial import advanced_spatial_steps
from ai_hybrid import ai_hybrid_steps
from baseline_gonzalez import classic_steps, single_method_results
from image_io import PROJECT_ROOT, load_gray_float
from improved_mask import improved_mask_steps
from metrics import (
    average_gradient, contrast_and_background_noise, fixed_rois, image_quality, reference_scores,
)
from multiscale_guided import multiscale_backend, multiscale_steps


METHODS = {
    "original": "原图 A",
    "he": "仅直方图均衡",
    "gamma": "仅 Gamma",
    "laplacian": "仅拉普拉斯",
    "classic": "经典第 2 版",
    "classic_v3": "经典第 3/4 版",
    "guided_only": "仅 Scharr + 引导滤波",
    "improved": "优化掩模完整版",
    "multiscale_only": "仅多尺度后端",
    "multiscale": "Anscombe + NLM 多尺度",
    "retinex": "Retinex + 多尺度顶帽",
    "ai": "Noise2Fast 混合增强",
}

ABLATION_COMPARISONS = {
    "original": "original",
    "he": "original",
    "gamma": "original",
    "laplacian": "original",
    "classic": "original",
    "classic_v3": "classic",
    "guided_only": "classic",
    "improved": "guided_only",
    "multiscale_only": "original",
    "multiscale": "multiscale_only",
    "retinex": "original",
    "ai": "multiscale",
}

NOISE_LEVELS = ("low", "medium", "high")
PIPELINE_COMPARISON = "f(noisy) vs f(reference)"
FRONTEND_COMPARISON = "denoise(noisy) vs reference"


@dataclass(frozen=True)
class Experiment:
    images: dict[str, np.ndarray]
    baseline_stages: dict[str, np.ndarray]
    frontends: dict[str, np.ndarray]


def run_methods(image):
    classic = classic_steps(image)
    single = single_method_results(classic)
    improved = improved_mask_steps(image)
    multiscale = multiscale_steps(image)
    ai = ai_hybrid_steps(image)
    images = {
        "original": image,
        "he": single["HE_only"],
        "gamma": single["Gamma_only"],
        "laplacian": single["Laplacian_only"],
        "classic": classic["H"],
        "classic_v3": classic["H_v3"],
        "guided_only": improved["scharr_guided_only"],
        "improved": improved["enhanced"],
        "multiscale_only": multiscale_backend(image)["enhanced"],
        "multiscale": multiscale["enhanced"],
        "retinex": advanced_spatial_steps(image)["enhanced"],
        "ai": ai["enhanced"],
    }
    return Experiment(images, classic, {"multiscale": multiscale["denoised"], "ai": ai["denoised"]})


def main_scores(experiment, rois):
    return pd.DataFrame(
        {
            "method_id": key,
            "method": label,
            **image_quality(experiment.images[key], rois),
        }
        for key, label in METHODS.items()
    )


def ablation_scores(summary):
    lookup = summary.set_index("method_id")
    rows = []
    for method_id, parent_id in ABLATION_COMPARISONS.items():
        method = lookup.loc[method_id]
        parent = lookup.loc[parent_id]
        rows.append({
            "method_id": method_id,
            "method": method["method"],
            "comparison_id": parent_id,
            "comparison": parent["method"],
            **{k: method[k] for k in ("cnr", "sigma_bg", "ag", "saturation_ratio")},
            **{
                f"delta_{k}": method[k] - parent[k]
                for k in ("cnr", "sigma_bg", "ag", "saturation_ratio")
            },
        })
    return pd.DataFrame(rows)


def noise_scores(synthetic_dir):
    reference = load_gray_float(synthetic_dir / "reference.png")
    print("Running the reference image for noise-stress comparisons", flush=True)
    reference_run = run_methods(reference)
    rows = []
    for level in NOISE_LEVELS:
        print(f"Running {level} noise", flush=True)
        noisy_run = run_methods(load_gray_float(synthetic_dir / f"noise_{level}.png"))
        for method_id, label in METHODS.items():
            psnr, ssim = reference_scores(
                reference_run.images[method_id], noisy_run.images[method_id]
            )
            rows.append((level, method_id, label, PIPELINE_COMPARISON, psnr, ssim))
        for method_id, denoised in noisy_run.frontends.items():
            psnr, ssim = reference_scores(reference, denoised)
            rows.append((level, method_id, METHODS[method_id], FRONTEND_COMPARISON, psnr, ssim))
    return pd.DataFrame(rows, columns=["noise", "method_id", "method", "comparison", "psnr_db", "ssim"])


def parameter_scores(experiment, rois):
    original = experiment.images["original"]

    def scores(image):
        cnr, _ = contrast_and_background_noise(image, rois)
        return {"cnr": cnr, "ag": average_gradient(image, rois.foreground)}

    gamma = pd.DataFrame(
        {"gamma": value, **scores(experiment.baseline_stages["G"]**value)}
        for value in np.linspace(0.30, 0.80, 11).round(2)
    )
    guided = pd.DataFrame(
        {
            "radius": r, "epsilon": e,
            **scores(improved_mask_steps(original, radius=r, epsilon=e)["enhanced"]),
        }
        for r in (2, 3, 4, 5, 6)
        for e in (0.00025, 0.0005, 0.001, 0.002, 0.005, 0.01)
    )
    beta = pd.DataFrame(
        {
            "beta_1": value,
            **scores(multiscale_backend(experiment.frontends["multiscale"], beta_1=value)["enhanced"]),
        }
        for value in (0.50, 0.75, 1.00, 1.15, 1.35, 1.60, 1.90)
    )
    return gamma, guided, beta


def markdown_table(headers, rows):
    return [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] + ["---:"] * (len(headers) - 1)) + " |",
        *("| " + " | ".join(str(cell) for cell in row) + " |" for row in rows),
    ]


def report_markdown(summary, ablation, noise, parameters, original, rois):
    gamma, guided, beta = parameters
    original_rim = original[rois.background]
    lookup = summary.set_index("method_id")
    medium = noise[(noise.noise == "medium") & (noise.comparison == PIPELINE_COMPARISON)]
    medium = medium.set_index("method_id")
    best_medium = medium.loc[["classic", "improved", "multiscale", "retinex", "ai"]]
    best_medium = best_medium.loc[best_medium.ssim.idxmax()]
    enhanced_best_cnr = summary[summary.method_id != "original"]
    enhanced_best_cnr = enhanced_best_cnr.loc[enhanced_best_cnr.cnr.idxmax()]
    high_frontends = noise[
        (noise.noise == "high") & (noise.comparison == FRONTEND_COMPARISON)
    ].set_index("method_id")
    gamma_start, gamma_end = gamma.iloc[0], gamma.iloc[-1]

    lines = [
        "# 空域增强综合实验结果",
        "",
        "## 课程报告数据分析摘要",
        "",
        f"- 原图的 CNR 为 {lookup.loc['original', 'cnr']:.3f}，"
        f"增强结果中最高的是{enhanced_best_cnr['method']}（{enhanced_best_cnr['cnr']:.3f}）。"
        f"经典第 2 版将前景 AG 从 {lookup.loc['original', 'ag']:.4f} 提高到 "
        f"{lookup.loc['classic', 'ag']:.4f}，背景环带标准差也由 {lookup.loc['original', 'sigma_bg']:.4f} "
        f"增至 {lookup.loc['classic', 'sigma_bg']:.4f}。",
        f"- 在中噪样本的五套完整方法中，{best_medium['method']}的 SSIM 最高，"
        f"同方法输出一致性为 {best_medium['psnr_db']:.2f} dB / {best_medium['ssim']:.4f}。"
        f"该指标衡量加噪扰动下处理结果的一致性。结构细节需结合同窗宽的图 3 和剖面图判断。",
        f"- 高噪条件下，AI 前端的 PSNR 为 {high_frontends.loc['ai', 'psnr_db']:.2f} dB，"
        f"SSIM 为 {high_frontends.loc['ai', 'ssim']:.4f}。NLM 前端对应 "
        f"{high_frontends.loc['multiscale', 'psnr_db']:.2f} dB 和 {high_frontends.loc['multiscale', 'ssim']:.4f}。",
        f"- 多尺度、Retinex 与 AI 三种结果的固定 ROI 过曝率分别为 "
        f"{lookup.loc['multiscale', 'saturation_ratio']:.2%}、"
        f"{lookup.loc['retinex', 'saturation_ratio']:.2%} 和 {lookup.loc['ai', 'saturation_ratio']:.2%}。"
        f"三者均完整保留了原纯黑像素。在体表旁的低灰背景环带，标准差依次为 "
        f"{lookup.loc['multiscale', 'sigma_bg']:.4f}、{lookup.loc['retinex', 'sigma_bg']:.4f} 和 "
        f"{lookup.loc['ai', 'sigma_bg']:.4f}。所有数值来自同一张扫描图及其合成噪声样本。",
        f"- 经典法的 γ 从 {gamma_start.gamma:.2f} 增至 {gamma_end.gamma:.2f} 时，"
        f"CNR 从 {gamma_start.cnr:.3f} 变为 {gamma_end.cnr:.3f}，"
        f"前景 AG 从 {gamma_start.ag:.5f} 变为 {gamma_end.ag:.5f}。"
        f"在本次引导滤波网格内，CNR 介于 {guided.cnr.min():.3f} 和 "
        f"{guided.cnr.max():.3f}，默认组合仍取 r=3、ε=0.001。",
        "",
        "## 指标和区域",
        "",
        f"- A 的前景从灰度 ≥22/255 的像素出发，闭运算的四邻域膨胀、腐蚀各迭代 3 次。"
        f"填孔后与原阈值掩模相交得到 {rois.foreground.sum():,} px。背景为该体表以四邻域"
        f"外扩 3 px 的环带中 A≤16/255 的 "
        f"{rois.background.sum():,} px，其中 {np.count_nonzero(original_rim):,} px 灰度大于零。",
        "- CNR 为前景与背景均值差的绝对值除以背景标准差加 10⁻⁸。"
        "AG 和 Tenengrad 在固定前景中心点取平均，分别使用前向差分幅值除以 √2 和 Sobel 幅值平方。"
        "Sobel 的核系数缩放为 1/8。",
        "- EN 使用固定前景的 256 箱灰度直方图。EME 对含至少 4 个前景像素的 8×8 区块"
        "计算前景像素的 20 log₁₀((最大值+1/255)/(最小值+1/255))，再取均值。",
        "- 过曝率在前景和背景的并集中统计灰度 ≥250/255 的像素。"
        "纯黑保留率单独以 A 中严格为零的像素为分母。",
        "- PSNR 和 SSIM 的数据范围为 [0, 1]。完整流程使用每种方法分别处理带噪图与参考图。"
        "前端评估直接比较去噪输出与仿真参考图。原图 A 行在压测中作为恒等映射。",
        "",
        "## 原图 A 主对比",
        "",
    ]
    lines += markdown_table(
        ("方法", "CNR", "背景 σ", "前景 AG", "Tenengrad", "EN（bit）", "EME（dB）", "ROI 过曝率", "原纯黑保留（率）"),
        (
            (
                r.method, f"{r.cnr:.3f}", f"{r.sigma_bg:.5f}", f"{r.ag:.5f}",
                f"{r.tenengrad:.6f}", f"{r.en:.3f}", f"{r.eme:.3f}", f"{r.saturation_ratio:.2%}",
                f"{r.black_preserved}/{r.black_total}（{r.black_preservation_rate:.2%}）",
            )
            for r in summary.itertuples()
        ),
    )
    lines += [
        "", "## 消融和对照", "",
        "差值以同行指定的对照为基准。经典第 3/4 版只改变乘积来源，"
        "Scharr + 引导滤波行只改变梯度与掩模平滑，完整版包含其余门控、细节和色调处理。",
        "",
    ]
    lines += markdown_table(
        ("方法", "对照", "ΔCNR", "Δ背景 σ", "Δ前景 AG", "Δ过曝率（百分点）"),
        (
            (
                r.method, r.comparison, f"{r.delta_cnr:+.3f}", f"{r.delta_sigma_bg:+.5f}",
                f"{r.delta_ag:+.5f}", f"{100 * r.delta_saturation_ratio:+.2f}",
            )
            for r in ablation.itertuples()
        ),
    )
    lines += ["", "## 三档加噪压测", ""]
    pipelines = noise[noise.comparison == PIPELINE_COMPARISON].set_index(["method_id", "noise"])
    frontends = noise[noise.comparison == FRONTEND_COMPARISON].set_index(["method_id", "noise"])

    def noise_rows(table, method_ids):
        for key in method_ids:
            yield (
                METHODS[key],
                *(f"{table.loc[(key, n), 'psnr_db']:.2f} / {table.loc[(key, n), 'ssim']:.4f}"
                  for n in NOISE_LEVELS),
            )

    headers = ("方法", "低噪", "中噪", "高噪")
    lines += ["完整流程一致性，值为 PSNR（dB） / SSIM。", ""]
    lines += markdown_table(headers, noise_rows(pipelines, METHODS))
    lines += ["", "去噪前端直接对参考图，值为 PSNR（dB） / SSIM。", ""]
    lines += markdown_table(headers, noise_rows(frontends, ("multiscale", "ai")))
    lines += ["", "## 参数敏感性", "", "### 经典 Gamma 和多尺度细节增益", ""]
    curves = (
        *((f"γ={r.gamma:.2f}", f"{r.cnr:.3f}", f"{r.ag:.5f}") for r in gamma.itertuples()),
        *((f"β₁={r.beta_1:.2f}", f"{r.cnr:.3f}", f"{r.ag:.5f}") for r in beta.itertuples()),
    )
    lines += markdown_table(("参数", "CNR", "前景 AG"), curves)
    lines += ["", "### 优化掩模引导滤波", "", "单元格为 CNR / 前景 AG。", ""]
    epsilon_values = sorted(guided.epsilon.unique())
    grid = guided.set_index(["radius", "epsilon"])
    lines += markdown_table(
        ("半径 r", *(f"ε={e:g}" for e in epsilon_values)),
        (
            (r, *(f"{grid.loc[(r, e), 'cnr']:.3f} / {grid.loc[(r, e), 'ag']:.5f}"
                  for e in epsilon_values))
            for r in sorted(guided.radius.unique())
        ),
    )
    lines += [
        "", "## 图像显示", "",
        "全图对照使用相同的 0–1 灰度窗。图 1 的有符号拉普拉斯使用中灰表示零，"
        "Sobel 幅值按其最大值显示。图 3 的背景局部使用共同的 0–0.22 灰度窗，"
        "其余局部沿用 0–1 灰度窗。裁剪和剖面位置在所有方法之间固定。",
    ]
    return "\n".join(lines) + "\n"


def main():
    data = PROJECT_ROOT / "data"
    results = PROJECT_ROOT / "results"
    tables = results / "tables"
    figures = results / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    original = load_gray_float(data / "bone_scan_A.png")
    rois = fixed_rois(original)
    print("Running the original scan", flush=True)
    experiment = run_methods(original)
    summary = main_scores(experiment, rois)
    ablation = ablation_scores(summary)
    noise = noise_scores(data / "synthetic_noisy")
    print("Running parameter scans", flush=True)
    parameters = parameter_scores(experiment, rois)
    for frame in (summary, ablation, noise, *parameters):
        if not np.isfinite(frame.select_dtypes(include="number").to_numpy()).all():
            raise ValueError("The experiment produced a non-finite metric.")

    for name, frame in (
        ("metrics_summary", summary), ("ablation_study", ablation), ("noise_stress_test", noise),
    ):
        frame.to_csv(tables / f"{name}.csv", index=False, encoding="utf-8-sig", float_format="%.8f")
    (tables / "report_tables.md").write_text(
        report_markdown(summary, ablation, noise, parameters, original, rois), encoding="utf-8"
    )

    print("Rendering six figures", flush=True)
    with TemporaryDirectory(dir=results, prefix=".matplotlib-") as config:
        os.environ["MPLCONFIGDIR"] = config
        from experiment_figures import export_figures

        export_figures(
            figures, experiment.images, experiment.baseline_stages, METHODS, ablation, parameters
        )
    print("Saved 6 figures and 4 tables under results.", flush=True)


if __name__ == "__main__":
    main()
