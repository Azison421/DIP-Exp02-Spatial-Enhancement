# 人体骨骼核医学图像空域增强

《数字图像处理》实验二。围绕全身骨骼核医学扫描图像，在 `float64` 归一化域实现经典冈萨雷斯 A–H 空域组合流程与 3 组单方法反面对照，并完成优化梯度掩模、Anscombe 多尺度引导滤波分解、Retinex + 多尺度形态学顶帽以及单图零样本 Noise2Fast 自监督混合增强等 12 组受控实验与三档泊松-高斯抗噪压测。

## 实验结果

所有无参考指标基于原图 A 一次性锁定的前景骨骼 ROI（`18,202 px`）与体表外低灰环带 ROI（`9,107 px`，其中 `7,701 px` 非零）计算；全部 12 组方法均 `100.00%` 保留了原图 `33,816` 个纯黑背景像素。三档加噪压测统计各方法对带噪图与参考图的同方法输出一致性（PSNR / SSIM）。

| 方法 | CNR | 背景 σ | 前景 AG | ROI 过曝率 | 中噪一致性（PSNR / SSIM） | 高噪一致性（PSNR / SSIM） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 原图 A | 8.144 | 0.02101 | 0.04324 | 0.04% | 27.07 dB / 0.5913 | 22.73 dB / 0.3189 |
| 经典第 2 版（A→H） | 3.351 | 0.08996 | 0.09150 | 2.00% | 17.75 dB / 0.2550 | 14.34 dB / 0.1476 |
| 优化掩模完整版（Scharr + 引导滤波 + Sigmoid + 解耦 Gamma） | 3.245 | 0.08885 | 0.09343 | 0.30% | 16.16 dB / 0.3144 | 13.56 dB / 0.1073 |
| **Anscombe + NLM 多尺度引导滤波** | 3.494 | 0.09667 | 0.04023 | **0.00%** | 25.89 dB / 0.8142 | 23.15 dB / 0.7322 |
| **Retinex + 多尺度顶帽** | **3.640** | 0.09043 | 0.05634 | **0.00%** | 20.79 dB / 0.5547 | 16.94 dB / 0.2190 |
| Noise2Fast 风格混合增强（CUDA） | 3.463 | 0.10655 | 0.03501 | **0.00%** | **29.69 dB / 0.9099** | **27.10 dB / 0.7823** |

- 完整定量分析与表格：[报告数据分析与汇总表](results/tables/report_tables.md) · [主对比 CSV](results/tables/metrics_summary.csv) · [消融对比 CSV](results/tables/ablation_study.csv) · [三档加噪压测 CSV](results/tables/noise_stress_test.csv) · [AI 去噪前端基准](results/intermediate/ai_hybrid/benchmark.md)
- 高清对比图表：[经典 A–H 流程](results/figures/fig1_baseline_A_to_H.png) · [单方法失效对照](results/figures/fig2_single_method_failure.png) · [全图与四处 ROI 放大](results/figures/fig3_methods_comparison_zoom.png) · [灰度直方图与剖面线](results/figures/fig4_histograms_and_profile.png) · [消融与指标柱状图](results/figures/fig5_ablation_and_metrics_bar.png) · [参数敏感性分析](results/figures/fig6_param_sensitivity.png)

## 工程发现与权衡要点

- **方差尺度匹配与色调解耦**：原图暗骨骼局部方差中位数仅 `0.00245`，引导滤波取 `r=3, ε=0.001` 才能紧贴骨骼边界消除 `5×5` 均值光晕；自适应 Gamma 需与高阈值梯度门控解耦，方能兼顾暗肋骨提亮与骨盆热点防过曝。
- **传统物理前端 vs 单图自监督 AI**：在 RTX 5060 上，4 层 8 通道 Noise2Fast（320 步）热态单图耗时 `624.14 ms`（冷启动 `18.71 s`），是 CPU 端 `Anscombe + NLM`（`39.58 ms`）的 `15.8×`；AI 前端在中低噪下 PSNR/SSIM 领先，但在高噪（`peak=15, σ=0.04`）下 `Anscombe + NLM` 对参考图的 SSIM（`0.8000`）反超 AI 前端（`0.7631`），且无任何纹理柔化或黑箱伪影风险。
- **指标陷阱提醒**：有效暗部提亮会拉开体表过渡环带与纯黑外缘间的双峰方差，使环带 `σ_bg` 上升、CNR 数值低于原图；评价医学图像增强须联合过曝率、强噪一致性与同窗局部剖面图综合判断。

## 复现实验

仓库已包含由课件提取并去灰边清洗后的 `data/bone_scan_A.png`、`data/bone_scan_ref_H.png` 及三档合成噪声基准 `data/synthetic_noisy/`（原 `.pptx` 课件通过 `.gitignore` 排除在版本库外）。在项目根目录使用 Python 3.12 安装依赖即可复现：

```powershell
pip install numpy scipy pillow opencv-python scikit-image matplotlib pandas
```

若需运行 `src/ai_hybrid.py` 或完整流水线 `src/run_all.py`，请额外安装 PyTorch（支持 CUDA 13.2 构建，无 GPU 时自动回退至 CPU）：

```powershell
pip install torch==2.12.1 --index-url https://download.pytorch.org/whl/cu132
```

运行全量实验、导出全部 CSV / Markdown 表格与 6 张 300 DPI 图表：

```powershell
python src/run_all.py
```

也可按模块单独运行各阶段脚本：

```powershell
python src/baseline_gonzalez.py
python src/improved_mask.py
python src/multiscale_guided.py
python src/advanced_spatial.py
python src/ai_hybrid.py
```

若本机放有原始课件 `.pptx`，可执行 `python src/extract_data.py` 重新生成 `data/` 下全部输入图像（固定随机种子 `2026`）。

## 目录结构

```text
├── data/
│   ├── bone_scan_A.png               # 裁剪去灰边后的原图 A (206×331, 8-bit)
│   ├── bone_scan_ref_H.png           # 教材参考图 H (206×331, 8-bit)
│   └── synthetic_noisy/              # 共同参考图与 low/medium/high 三档 16-bit 加噪基准
├── src/
│   ├── image_io.py                   # 8/16 位灰度统一浮点读写封装
│   ├── extract_data.py               # 课件图像提取与合成噪声基准生成
│   ├── baseline_gonzalez.py          # 经典 A–H 流程（2nd vs 3rd/4th 版）与单方法对照
│   ├── improved_mask.py              # Scharr + 手写引导滤波 + Sigmoid 门控 + 解耦 Gamma
│   ├── multiscale_guided.py          # Anscombe + NLM + 两级引导滤波分解 + CLAHE/Gamma
│   ├── advanced_spatial.py           # 引导滤波 Retinex + 多尺度圆盘白/黑顶帽
│   ├── ai_hybrid.py                  # Noise2Fast 风格单图自监督 CNN + 共享多尺度后端
│   ├── metrics.py                    # 固定 ROI 无参考指标与全参考 PSNR/SSIM
│   ├── experiment_figures.py         # 6 张 300 DPI 中文论文级图表渲染
│   └── run_all.py                    # 全实验、消融、三档压测与参数扫描一键入口
└── results/
    ├── figures/                      # 6 张 300 DPI 高清结果图
    ├── intermediate/                 # 各方案中间过程图与 AI 耗时基准
    └── tables/                       # 汇总 CSV 与 report_tables.md
```
