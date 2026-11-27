"""Render the experiment's six 300-DPI figures with shared image display ranges."""

import matplotlib as mpl
import numpy as np

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator, PercentFormatter

from baseline_gonzalez import EPSILON, signed_preview


MAIN_METHODS = ("original", "classic", "improved", "multiscale", "retinex", "ai")
SHORT_LABELS = {
    "original": "原图 A",
    "classic": "经典第 2 版",
    "classic_v3": "经典第 3/4 版",
    "guided_only": "Scharr + 引导",
    "improved": "优化掩模",
    "multiscale_only": "仅多尺度后端",
    "multiscale": "多尺度完整版",
    "retinex": "Retinex + 顶帽",
    "ai": "Noise2Fast 混合",
}
METHOD_COLORS = {
    "original": "#626a77",
    "classic": "#a5573a",
    "classic_v3": "#bd8b68",
    "guided_only": "#bb965d",
    "improved": "#a27318",
    "multiscale_only": "#6499a8",
    "multiscale": "#146a87",
    "retinex": "#825585",
    "ai": "#347451",
}
DPI = 300


def _scan_axis(axis, image, *, vmax=1.0):
    axis.imshow(image, cmap="gray", vmin=0.0, vmax=vmax, interpolation="nearest")
    axis.set_axis_off()


def _save(figure, directory, filename):
    figure.savefig(directory / filename, dpi=DPI, facecolor="white")
    plt.close(figure)


def _baseline_figure(directory, stages):
    names = (
        ("A", "原始扫描"), ("B", "拉普拉斯响应"), ("C", "拉普拉斯锐化"),
        ("D", "Sobel 梯度"), ("E", "均值平滑掩模"), ("F", "掩模乘积"),
        ("G", "加回原图"), ("H", "Gamma 增强"),
    )
    images = dict(stages)
    images["B"] = signed_preview(stages["B"])
    images["D"] = stages["D"] / (stages["D"].max() + EPSILON)
    fig, axes = plt.subplots(2, 4, figsize=(9.8, 8.0), layout="constrained")
    fig.suptitle("经典第 2 版空域增强流程", fontweight="bold")
    for ax, (key, label) in zip(axes.flat, names):
        _scan_axis(ax, images[key])
        ax.set_title(f"{key}  {label}")
    _save(fig, directory, "fig1_baseline_A_to_H.png")


def _single_figure(directory, images, labels):
    keys = ("original", "he", "gamma", "laplacian", "classic")
    fig, axes = plt.subplots(1, len(keys), figsize=(10.9, 4.25), layout="constrained")
    fig.suptitle("单方法增强与经典组合", fontweight="bold")
    for ax, key in zip(axes, keys):
        _scan_axis(ax, images[key])
        ax.set_title(labels[key])
    _save(fig, directory, "fig2_single_method_failure.png")


def _zoom_figure(directory, images):
    # The same original pixel boxes are used for every method in each row.
    regions = (
        ("胸腔肋骨", (22, 62, 54, 43), "#e6a449", 1.0),
        ("脊柱椎体", (127, 67, 54, 43), "#77b7d6", 1.0),
        ("骨盆热点", (125, 124, 54, 43), "#d985ae", 1.0),
        ("外缘暗背景", (92, 70, 26, 43), "#78bc90", 0.22),
    )
    fig = plt.figure(figsize=(13.5, 10.5))
    fig.suptitle("骨骼扫描增强全图与局部对照", y=0.985, fontweight="bold")
    fig.text(
        0.5, 0.948, "全图及骨骼局部灰度窗 0–1   ·   背景局部共同灰度窗 0–0.22",
        ha="center", color="#495164",
    )
    grid = fig.add_gridspec(
        5, 7, width_ratios=(0.68, 1, 1, 1, 1, 1, 1),
        height_ratios=(2.15, 1, 1, 1, 1),
        left=0.025, right=0.985, top=0.907, bottom=0.025, hspace=0.19, wspace=0.12,
    )
    for col, key in enumerate(MAIN_METHODS, start=1):
        ax = fig.add_subplot(grid[0, col])
        _scan_axis(ax, images[key])
        ax.set_title(SHORT_LABELS[key])
        if key == "original":
            for _, (x, y, w, h), color, _ in regions:
                ax.add_patch(Rectangle((x - 0.5, y - 0.5), w, h, fill=False,
                                       edgecolor=color, linewidth=1.35))
        for row, (_, (x, y, w, h), _, vmax) in enumerate(regions, start=1):
            local = fig.add_subplot(grid[row, col])
            _scan_axis(local, images[key][y : y + h, x : x + w], vmax=vmax)
    for row, (name, _, color, _) in enumerate(regions, start=1):
        ax = fig.add_subplot(grid[row, 0])
        ax.set_axis_off()
        ax.plot([0.08, 0.30], [0.63, 0.63], color=color, linewidth=3, transform=ax.transAxes)
        ax.text(0.08, 0.47, name, transform=ax.transAxes, ha="left", va="center")
    _save(fig, directory, "fig3_methods_comparison_zoom.png")


def _histogram_figure(directory, images):
    row = 91
    fig, (locator, hist, profile) = plt.subplots(
        1, 3, figsize=(13.4, 4.6), layout="constrained",
        gridspec_kw={"width_ratios": [0.82, 2.05, 2.55]},
    )
    fig.suptitle("灰度分布与胸腔肋骨剖面", fontweight="bold")
    _scan_axis(locator, images["original"])
    locator.axhline(row, color="#ffc774", linewidth=1.2)
    locator.set_title(f"剖面位置 y = {row} px")
    edges = np.linspace(0.0, 1.0, 65)
    handles = []
    for key in MAIN_METHODS:
        image = images[key]
        color = METHOD_COLORS[key]
        counts = np.histogram(image, bins=edges)[0]
        hist.stairs(counts / image.size, edges, color=color, linewidth=1.28)
        (line,) = profile.plot(image[row], color=color, linewidth=1.18, alpha=0.90)
        handles.append(line)
    hist.set(
        title="全图灰度分布", xlabel="归一化灰度", ylabel="像素比例（对数刻度）",
        xlim=(0, 1), ylim=(1e-5, 1), yscale="log",
    )
    profile.set(
        title="同一行灰度剖面", xlabel="横向像素坐标 x（px）", ylabel="归一化灰度",
        xlim=(0, images["original"].shape[1] - 1), ylim=(0, 1.02),
    )
    for ax in (hist, profile):
        ax.grid(axis="y", color="#e5e7eb", linewidth=0.6)
        ax.set_axisbelow(True)
    fig.legend(handles, [SHORT_LABELS[k] for k in MAIN_METHODS],
               loc="outside lower center", ncols=6)
    _save(fig, directory, "fig4_histograms_and_profile.png")


def _ablation_figure(directory, frame):
    order = (
        "original", "classic", "classic_v3", "guided_only", "improved",
        "multiscale_only", "multiscale", "retinex", "ai",
    )
    selected = frame.set_index("method_id").loc[list(order)]
    specs = (
        ("cnr", "骨骼–背景 CNR", ".2f"),
        ("sigma_bg", "背景环带标准差", ".4f"),
        ("ag", "前景平均梯度", ".4f"),
        ("saturation_ratio", "ROI 高亮过曝率", ".2%"),
    )
    fig, axes = plt.subplots(2, 2, figsize=(12.3, 8.2), layout="constrained")
    fig.suptitle("消融与主要指标对照", fontweight="bold")
    y = np.arange(len(order))
    colors = [METHOD_COLORS[key] for key in order]
    for ax, (column, title, precision) in zip(axes.flat, specs):
        values = selected[column].to_numpy()
        ax.barh(y, values, color=colors, height=0.64)
        limit = values.max() * 1.26
        for index, value in enumerate(values):
            ax.text(value + limit * 0.022, index, format(value, precision), va="center", fontsize=8.6)
        ax.set_yticks(y, [SHORT_LABELS[key] for key in order])
        ax.set(xlim=(0, limit), ylim=(len(y) - 0.42, -0.62), title=title)
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.grid(axis="x", color="#e6e9ee", linewidth=0.65)
        ax.set_axisbelow(True)
        if column == "saturation_ratio":
            ax.xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=1))
    _save(fig, directory, "fig5_ablation_and_metrics_bar.png")


def _sensitivity_figure(directory, parameters):
    gamma, guided, beta = parameters
    fig, axes = plt.subplots(2, 3, figsize=(13.1, 7.8), layout="constrained")
    fig.suptitle("关键参数对 CNR 与前景梯度的影响", fontweight="bold")
    for row, (metric, label, precision) in enumerate(
        (("cnr", "CNR", ".3f"), ("ag", "前景 AG", ".4f"))
    ):
        for col, (frame, field, default, xlabel, color) in zip((0, 2), (
            (gamma, "gamma", 0.50, "经典幂律指数 γ", METHOD_COLORS["classic"]),
            (beta, "beta_1", 1.15, r"多尺度细节增益 $\beta_1$", METHOD_COLORS["multiscale"]),
        )):
            ax = axes[row, col]
            ax.plot(frame[field], frame[metric], color=color, marker="o", markersize=4, linewidth=1.5)
            ax.axvline(default, color="#6d7582", linewidth=1, linestyle="--")
            ax.set(xlabel=xlabel, ylabel=label)
            ax.grid(axis="y", color="#e6e9ee", linewidth=0.65)
            ax.set_axisbelow(True)

        ax = axes[row, 1]
        grid = guided.pivot(index="radius", columns="epsilon", values=metric)
        values = grid.to_numpy()
        heat = ax.imshow(values, cmap="GnBu", aspect="auto", interpolation="nearest")
        ax.set_xticks(np.arange(grid.shape[1]), [f"{x:g}" for x in grid.columns], fontsize=8.2)
        ax.set_yticks(np.arange(grid.shape[0]), grid.index)
        ax.set(xlabel="引导滤波正则项 ε", ylabel="半径 r（px）", title=f"{label} 参数网格")
        for y, x in np.ndindex(values.shape):
            value = values[y, x]
            color = "white" if heat.norm(value) > 0.60 else "#17293b"
            ax.text(x, y, format(value, precision), ha="center", va="center", color=color, fontsize=8.3)
        x0, y0 = grid.columns.get_loc(0.001), grid.index.get_loc(3)
        ax.add_patch(Rectangle((x0 - 0.5, y0 - 0.5), 1, 1, fill=False,
                               edgecolor="#efb64e", linewidth=1.8))
        fig.colorbar(heat, ax=ax, fraction=0.036, pad=0.033)
    _save(fig, directory, "fig6_param_sensitivity.png")


def export_figures(directory, images, baseline_stages, labels, ablation, parameters):
    with mpl.rc_context({
        "font.family": "sans-serif",
        "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
        "font.size": 10.5,
        "axes.unicode_minus": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.75,
        "axes.titleweight": "normal",
        "legend.frameon": False,
        "figure.facecolor": "white",
        "figure.titlesize": 16,
    }):
        _baseline_figure(directory, baseline_stages)
        _single_figure(directory, images, labels)
        _zoom_figure(directory, images)
        _histogram_figure(directory, images)
        _ablation_figure(directory, ablation)
        _sensitivity_figure(directory, parameters)
