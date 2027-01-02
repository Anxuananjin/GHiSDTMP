#!/usr/bin/env python3
"""GHiSDTMP v0.0.3-beta 性能对比条形图（LLM 推理 Vulkan / 原生 ROCm / Ghi；Ghi GEMM vs 峰值）。

数据来自 2027-01-02 在 RX 6700 XT (gfx1031) 上的实测：
- Vulkan：本机 Ollama 0.40.23（Vulkan 后端），deepseek-r1:8b-0528-qwen3-q4_K_M，
  decode 54.6 tok/s（3 轮 64 token，temp 0，54.1–55.2），
  prefill 487.9 tok/s（883 token，加唯一前缀破缓存，3 轮 484.8–493.8）。
- 原生 ROCm：不可用（Ollama rocm_v7_1 后端 + HSA_OVERRIDE_GFX_VERSION=10.3.0 →
  no ROCm-capable device；HIP SDK 7.2.1 hipInfo.exe 0xC0000005）。
- Ghi：v0.0.3-beta，ghisllm gen 端到端 45.1 tok/s（64 token，temp 0，5-token 提示词），
  ghisllm bench 纯前向 47.6 tok/s（21.00 ms/token）；
  prefill 93.4 tok/s（881 token，9.43 s）。
- GEMM：ghisgemm 4096^3，SGEMM v5 11.26 TFLOP/s（12.210 ms，worst 2.075e-3），
  HGEMM v4 21.60 TFLOP/s（6.363 ms，worst 1.160e-3）；ghisc peak 12.52 / 25.26 T。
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
C_PEAK = "#DC2626"

DECODE = {"Vulkan": 54.6, "ROCm": None, "Ghi": 45.1}
PREFILL = {"Vulkan": 487.9, "ROCm": None, "Ghi": 93.4}
LABELS = ["Vulkan\n(Ollama 0.40.23)", "原生 ROCm\n(ROCm 7.x HIP)", "Ghi\n(v0.0.3-beta)"]
COLORS = [C_VK, C_ROCM, C_GHI]
NAN_NOTE = "不可用\nROCm 不支持 gfx1031\n(hipInfo 0xC0000005)"


def style(ax, title, unit):
    ax.set_facecolor(BG)
    ax.set_title(title, fontsize=13, color=FG, pad=12, loc="left", fontweight="bold")
    ax.grid(axis="y", color="#E5E7EB", linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#D1D5DB")
    ax.tick_params(colors=MUTED, labelsize=10)
    ax.set_ylabel(unit, color=MUTED, fontsize=10)


def bar_panel(ax, data, title, unit, extra_top=0.0):
    style(ax, title, unit)
    vals = [data["Vulkan"], data["ROCm"], data["Ghi"]]
    heights = [v if v is not None else 0.0 for v in vals]
    bars = ax.bar(LABELS, heights, color=COLORS, width=0.56, zorder=3)
    top = max(h for h in heights) * 1.28 + extra_top
    ax.set_ylim(0, top * 1.08)
    if extra_top:
        # 纯前向虚框（Ghi）
        b = bars[2]
        ax.bar([b.get_x()], [extra_top], width=0.56, facecolor="none", edgecolor=C_GHI,
               linestyle="--", linewidth=1.2, zorder=4)
        ax.text(b.get_x() + 0.28, extra_top + top * 0.015, "纯前向 47.6（虚线）", ha="center",
                va="bottom", fontsize=9, color=C_GHI)
    for b, v in zip(bars, vals):
        if v is None:
            continue
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() * 0.5,
                f"{v:.1f}", ha="center", va="center", fontsize=13, color="white", fontweight="bold", zorder=6)
    # ROCm 标注
    ax.text(1, top * 0.16, NAN_NOTE, ha="center", va="bottom", fontsize=8.2, color=MUTED,
            linespacing=1.35)
    ax.set_xticks(range(3))
    ax.set_xticklabels(LABELS, fontsize=9.5)


fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.4), dpi=160)
fig.patch.set_facecolor("white")
bar_panel(axes[0], DECODE, "Decode 吞吐（tok/s，越高越好）", "tok/s", extra_top=47.6)
bar_panel(axes[1], PREFILL, "Prefill 吞吐（tok/s，约 880 token 提示）", "tok/s")
fig.suptitle("GHiSDTMP v0.0.3-beta 性能对比 · RX 6700 XT (gfx1031) · DeepSeek R1 0528 Qwen3 8B Q4_K_M",
             fontsize=14.5, color=FG, fontweight="bold", y=0.985)
fig.text(0.5, 0.014,
         "Vulkan：Ollama 0.40.23，3 轮均值，temp 0，num_ctx 2048。Ghi：ghisllm gen 端到端 64 token（45.1 tok/s）；虚线框为 ghisllm bench 纯前向 47.6 tok/s（21.00 ms/token）。\n"
         "Prefill：883 token（Vulkan，487.9 tok/s） / 881 token（Ghi，9.43 s，93.4 tok/s）。ROCm：Ollama rocm_v7_1 后端与 HIP SDK 7.2.1 在 gfx1031 上均不可用（no ROCm-capable device / 0xC0000005）。",
         ha="center", va="bottom", fontsize=8.4, color=MUTED, linespacing=1.5)
fig.tight_layout(rect=(0, 0.07, 1, 0.95))
for ext in ("png", "svg"):
    fig.savefig(os.path.join(OUT, "perf_v0.0.3_llm_backends.%s" % ext), facecolor="white")
plt.close(fig)

# ---- GEMM vs peak ----
fig, ax = plt.subplots(figsize=(8.6, 4.9), dpi=160)
fig.patch.set_facecolor("white")
style(ax, "Ghi GEMM 实测 vs 架构峰值（4096³，RX 6700 XT gfx1031）", "TFLOP/s")
names = ["SGEMM v5\n(FP32 FMA)", "HGEMM v4\n(FP16 dot2, 累加 FP32)"]
meas = [11.26, 21.60]
peak = [12.52, 25.26]
top = max(peak) * 1.3
bars = ax.bar(names, meas, color=[C_GHI, "#0EA5E9"], width=0.5, zorder=3)
for i, (b, m, p) in enumerate(zip(bars, meas, peak)):
    ax.hlines(p, i - 0.36, i + 0.36, colors=C_PEAK, linestyles="--", linewidth=1.6, zorder=5)
    ax.text(i + 0.38, p, f"峰值 {p:.2f}", va="center", ha="left", fontsize=9.5, color=C_PEAK)
    ax.text(b.get_x() + b.get_width() / 2, p + top * 0.035,
            f"{m:.2f} T（{m / p * 100:.0f}% 峰值）", ha="center", va="bottom", fontsize=10.5,
            color=FG, fontweight="bold")
    ax.text(b.get_x() + b.get_width() / 2, m * 0.5, f"{m:.2f} T", ha="center", va="center",
            fontsize=13, color="white", fontweight="bold", zorder=6)
ax.set_ylim(0, top * 1.08)
ax.set_xticks(range(2))
ax.set_xticklabels(names, fontsize=10)
fig.text(0.5, 0.012, "ghisc peak：fma_peak 12.52 T、dot_peak 25.26 T；实测为 ghisgemm 4096³ --rep 3，"
         "worst diff vs f64 2.075e-3 (SGEMM) / 1.160e-3 (HGEMM)。",
         ha="center", va="bottom", fontsize=8.6, color=MUTED)
fig.tight_layout(rect=(0, 0.045, 1, 1))
for ext in ("png", "svg"):
    fig.savefig(os.path.join(OUT, "perf_v0.0.3_gemm.%s" % ext), facecolor="white")
plt.close(fig)
print("charts written to", OUT)
