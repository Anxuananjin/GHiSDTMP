#!/usr/bin/env python3
"""GHiSDTMP v0.0.4 对比测试条形图。

图 1  perf_v0.0.4_rdna3_wmma.{png,svg}
  RDNA3 (gfx1100) WMMA 对比测试（解析屋顶线模型，本机 gfx1031 无 WMMA 指令，无硬件实测）：
  - 左：RX 7900 XTX 上 5 个 WMMA 候选内核的屋顶线吞吐（模型 tools/sim_wmma_perf.py）；
        WMMA 峰值 61.4 TFLOP/s、FP32 VALU 30.7 TFLOP/s 参考线。
  - 右：RDNA3 三档 SKU 的 WMMA 峰值 vs FP32 VALU 峰值。
  候选内核均通过 ghisc wmma-selftest（gfx1100 编译静态检查 + fragment 布局模拟 rel ≤ 3.6e-7）。

图 2  perf_v0.0.4_runtime.{png,svg}
  RX 6700 XT (gfx1031) 实测，v0.0.4 二进制复测：
  - LLM（DeepSeek R1 0528 Qwen3 8B Q4_K_M）：Decode / Prefill，Vulkan vs 原生 ROCm（不可用）vs Ghi
    Vulkan：Ollama 0.40.23，decode 54.6 tok/s，prefill 487.9 tok/s（2027-01-02 实测）；
    Ghi v0.0.4：ghisllm gen 端到端 decode 45.4 tok/s（64 token），bench 纯前向 48.1 tok/s，
    prefill 92.9 tok/s（881 token，9.49 s）。
  - GEMM（ghisgemm 4096³ --rep 3）：SGEMM v5 11.29 T，HGEMM v4 21.35 T；
    ghisc peak：fma_peak 12.55 T、dot_peak 24.66 T。
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(os.path.dirname(HERE), "docs", "charts")
os.makedirs(OUT, exist_ok=True)

for f in (r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\msyhbd.ttc", r"C:\Windows\Fonts\simhei.ttf"):
    if os.path.isfile(f):
        font_manager.fontManager.addfont(f)
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

BG = "#F7F8FA"
FG = "#1F2937"
MUTED = "#6B7280"
C_VK = "#F59E0B"
C_ROCM = "#9CA3AF"
C_GHI = "#2563EB"
C_GHI2 = "#0EA5E9"
C_PEAK = "#DC2626"
C_AMBER = "#F59E0B"
C_GRAY = "#9CA3AF"


def style(ax, title, unit):
    ax.set_facecolor(BG)
    ax.set_title(title, fontsize=12.5, color=FG, pad=12, loc="left", fontweight="bold")
    ax.grid(axis="y", color="#E5E7EB", linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#D1D5DB")
    ax.tick_params(colors=MUTED, labelsize=9.5)
    ax.set_ylabel(unit, color=MUTED, fontsize=10)


# ================= 图 1：RDNA3 WMMA 对比测试 =================
# tools/sim_wmma_perf.py 输出（RX 7900 XTX：96 CU x 2 SIMD32 @ 2.5 GHz，DRAM 960 GB/s）
WMMA_TILES = ["128×64×32", "128×64×64", "128×128×32", "64×128×32", "64×64×32"]
XTX_BOUND = [41.0, 41.0, 61.4, 41.0, 30.7]   # DRAM-bound（最坏）
XTX_PEAK = 61.4
XTX_VALU = 30.7
SKUS = ["RX 7900 XTX\n96 CU · 2.5 GHz", "RX 7900 XT\n84 CU · 2.4 GHz", "RX 7900 GRE\n80 CU · 2.245 GHz"]
SKU_WMMA = [61.4, 51.6, 46.0]
SKU_VALU = [30.7, 25.8, 23.0]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 5.5), dpi=160,
                               gridspec_kw={"width_ratios": [1.55, 1.0]})
fig.patch.set_facecolor("white")
style(ax1, "RX 7900 XTX：5 个 WMMA 候选内核的屋顶线吞吐（DRAM-bound）", "TFLOP/s")
colors = [C_GHI if v >= XTX_PEAK else C_AMBER for v in XTX_BOUND]
bars = ax1.bar(WMMA_TILES, XTX_BOUND, color=colors, width=0.56, zorder=3)
for b, v in zip(bars, XTX_BOUND):
    ax1.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.1f}", ha="center", va="bottom",
             fontsize=11.5, color=FG, fontweight="bold", zorder=6)
ax1.axhline(XTX_PEAK, color=C_PEAK, linestyle="--", linewidth=1.6, zorder=5)
ax1.axhline(XTX_VALU, color=C_GRAY, linestyle=":", linewidth=1.6, zorder=5)
from matplotlib.lines import Line2D
ax1.legend(handles=[
    Line2D([0], [0], color=C_PEAK, linestyle="--", linewidth=1.6, label=f"WMMA 峰值 {XTX_PEAK:.1f}"),
    Line2D([0], [0], color=C_GRAY, linestyle=":", linewidth=1.6, label=f"FP32 VALU 峰值 {XTX_VALU:.1f}"),
], loc="upper left", fontsize=9, frameon=False)
ax1.set_ylim(0, XTX_PEAK * 1.22)
ax1.set_xticks(range(len(WMMA_TILES)))
ax1.set_xticklabels(WMMA_TILES, fontsize=9.5)

style(ax2, "RDNA3 三档 SKU：WMMA 峰值 vs FP32 VALU 峰值", "TFLOP/s")
x = range(len(SKUS))
w = 0.36
b1 = ax2.bar([i - w / 2 for i in x], SKU_WMMA, width=w, color=C_GHI, label="WMMA (FP16→FP32)", zorder=3)
b2 = ax2.bar([i + w / 2 for i in x], SKU_VALU, width=w, color=C_GRAY, label="FP32 VALU", zorder=3)
for bars_, vals in ((b1, SKU_WMMA), (b2, SKU_VALU)):
    for b, v in zip(bars_, vals):
        ax2.text(b.get_x() + b.get_width() / 2, v + 1.0, f"{v:.1f}", ha="center", va="bottom",
                 fontsize=9.5, color=FG, fontweight="bold", zorder=6)
ax2.set_ylim(0, max(SKU_WMMA) * 1.24)
ax2.set_xticks(list(x))
ax2.set_xticklabels(SKUS, fontsize=8.8)
ax2.legend(fontsize=8.5, frameon=False, loc="upper right")

fig.suptitle("GHiSDTMP v0.0.4 · RDNA3 (gfx1100) WMMA 对比测试（解析屋顶线模型，无 gfx1100 硬件）",
             fontsize=14, color=FG, fontweight="bold", y=0.985)
fig.text(0.5, 0.014,
         "模型：WMMA = 2× FP32 VALU（128 FLOP/cycle/SIMD，一条 16×16×16×16 = 8192 FLOP 占 64 cycle）；5 个候选均通过 ghisc wmma-selftest：\n"
         "gfx1100 编译静态检查（vgpr 152–256，LDS 16–48 KB）+ fragment 布局模拟 rel 1.2e-7–3.6e-7 + 门控检查；gfx1031 无 WMMA 指令，图中数值为模型预测，非硬件实测。",
         ha="center", va="bottom", fontsize=8.4, color=MUTED, linespacing=1.5)
fig.tight_layout(rect=(0, 0.085, 1, 0.95))
for ext in ("png", "svg"):
    fig.savefig(os.path.join(OUT, "perf_v0.0.4_rdna3_wmma.%s" % ext), facecolor="white")
plt.close(fig)

# ================= 图 2：运行时对比（LLM + GEMM） =================
DECODE = {"Vulkan": 54.6, "ROCm": None, "Ghi": 45.4}
PREFILL = {"Vulkan": 487.9, "ROCm": None, "Ghi": 92.9}
LABELS = ["Vulkan\n(Ollama 0.40.23)", "原生 ROCm\n(ROCm 7.x HIP)", "Ghi\n(v0.0.4)"]
COLORS = [C_VK, C_ROCM, C_GHI]
NAN_NOTE = "不可用\nROCm 不支持 gfx1031\n(hipInfo 0xC0000005)"


def bar_panel(ax, data, title, unit, extra_top=0.0):
    style(ax, title, unit)
    vals = [data["Vulkan"], data["ROCm"], data["Ghi"]]
    heights = [v if v is not None else 0.0 for v in vals]
    bars = ax.bar(LABELS, heights, color=COLORS, width=0.56, zorder=3)
    top = max(h for h in heights) * 1.28 + extra_top
    ax.set_ylim(0, top * 1.08)
    if extra_top:
        b = bars[2]
        ax.bar([b.get_x()], [extra_top], width=0.56, facecolor="none", edgecolor=C_GHI,
               linestyle="--", linewidth=1.2, zorder=4)
        ax.text(b.get_x() + 0.28, extra_top + top * 0.015, "纯前向 48.1（虚线）", ha="center",
                va="bottom", fontsize=8.5, color=C_GHI)
    for b, v in zip(bars, vals):
        if v is None:
            continue
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() * 0.5,
                f"{v:.1f}", ha="center", va="center", fontsize=13, color="white", fontweight="bold", zorder=6)
    ax.text(1, top * 0.16, NAN_NOTE, ha="center", va="bottom", fontsize=8.2, color=MUTED,
            linespacing=1.35)
    ax.set_xticks(range(3))
    ax.set_xticklabels(LABELS, fontsize=9)


fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.4), dpi=160)
fig.patch.set_facecolor("white")
bar_panel(axes[0], DECODE, "Decode 吞吐（tok/s，越高越好）", "tok/s", extra_top=48.1)
bar_panel(axes[1], PREFILL, "Prefill 吞吐（tok/s，约 880 token 提示）", "tok/s")
fig.suptitle("GHiSDTMP v0.0.4 运行时对比 · RX 6700 XT (gfx1031) · DeepSeek R1 0528 Qwen3 8B Q4_K_M",
             fontsize=14, color=FG, fontweight="bold", y=0.985)
fig.text(0.5, 0.014,
         "Vulkan：Ollama 0.40.23，decode 3 轮均值 54.6 tok/s，prefill 487.9 tok/s（883 token，temp 0，num_ctx 2048）。\n"
         "Ghi v0.0.4：ghisllm gen 端到端 decode 45.4 tok/s（64 token），虚线框为 bench 纯前向 48.1 tok/s（20.78 ms/token）；prefill 92.9 tok/s（881 token，9.49 s）。ROCm：gfx1031 上不可用。",
         ha="center", va="bottom", fontsize=8.4, color=MUTED, linespacing=1.5)
fig.tight_layout(rect=(0, 0.07, 1, 0.95))
for ext in ("png", "svg"):
    fig.savefig(os.path.join(OUT, "perf_v0.0.4_runtime.%s" % ext), facecolor="white")
plt.close(fig)

# ---- GEMM vs peak（v0.0.4 复测） ----
fig, ax = plt.subplots(figsize=(8.8, 4.9), dpi=160)
fig.patch.set_facecolor("white")
style(ax, "Ghi GEMM 实测 vs 架构峰值（4096³，RX 6700 XT gfx1031，v0.0.4 复测）", "TFLOP/s")
names = ["SGEMM v5\n(FP32 FMA)", "HGEMM v4\n(FP16 dot2, 累加 FP32)"]
meas = [11.29, 21.35]
peak = [12.55, 24.66]
top = max(peak) * 1.3
bars = ax.bar(names, meas, color=[C_GHI, C_GHI2], width=0.5, zorder=3)
for i, (b, m, p) in enumerate(zip(bars, meas, peak)):
    ax.hlines(p, i - 0.36, i + 0.36, colors=C_PEAK, linestyles="--", linewidth=1.6, zorder=5)
    ax.text(i + 0.38, p, f"峰值 {p:.2f}", va="center", ha="left", fontsize=9.5, color=C_PEAK)
    ax.text(b.get_x() + b.get_width() / 2, p + top * 0.035,
            f"{m:.2f} T（{m / p * 100:.0f}% 峰值）", ha="center", va="bottom", fontsize=10.5,
            color=FG, fontweight="bold")
    ax.text(b.get_x() + b.get_width() / 2, m * 0.5, f"{m:.2f} T", ha="center", va="center",
            fontsize=13, color="white", fontweight="bold", zorder=6)
ax.set_ylim(0, top * 1.08)
ax.set_xlim(-0.5, 1.95)
ax.set_xticks(range(2))
ax.set_xticklabels(names, fontsize=10)
fig.text(0.5, 0.012, "ghisc peak（v0.0.4）：fma_peak 12.55 T、dot_peak 24.66 T（多次运行 12.41–12.55 / 24.6–25.3）；\n"
         "实测为 ghisgemm 4096³ --rep 3，worst diff vs f64 2.075e-3 (SGEMM) / 1.160e-3 (HGEMM)。",
         ha="center", va="bottom", fontsize=8.2, color=MUTED, linespacing=1.5)
fig.tight_layout(rect=(0, 0.06, 1, 1))
for ext in ("png", "svg"):
    fig.savefig(os.path.join(OUT, "perf_v0.0.4_gemm.%s" % ext), facecolor="white")
plt.close(fig)
print("charts written to", OUT)
