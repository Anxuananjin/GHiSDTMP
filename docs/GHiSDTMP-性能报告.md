# GHiSDTMP Performance Report — V0.0.2

Test platform: AMD Radeon RX 6700 XT (gfx1031, 40 CU, 12 GB), Windows x64, HIP runtime `native/hip/amdhip64_7.dll`.
All numbers are measured, not estimated; reproduction commands are at the end.

## 1. Summary

| Workload | Result | Reference |
|---|---|---|
| LLM decode (DeepSeek R1 0528 Qwen3 8B, Q4_K_M, HIP Graph) | **~48–49 tok/s** (20.4–21.0 ms/token) | 36-layer forward, all weights resident in VRAM |
| LLM batch prefill (86-token prompt, 8-token batch) | **123.6 tok/s** | 46.9 tok/s with batching disabled (2.6×) |
| LLM batch prefill (22-token prompt) | **78.9 tok/s** | 40.9 tok/s with batching disabled |
| FP32 SGEMM (`sgemm_128x128x16_t16x8_v5`, 4096³) | **10.76 TFLOP/s** | 87% of measured FP32 FMA peak (12.36 T) |
| FP16 HGEMM native f16 (`hgemm_f16_128x128x32_t16x8_v4 --f16in 1`, 4096³) | **20.28 TFLOP/s** | 81% of measured dot2 peak (24.89 T) |
| FP32 / FP16 peak microbenchmarks (`ghisc peak fma_peak / dot_peak`) | 12.36 / 24.89 TFLOP/s | instruction-issue ceiling |

## 2. LLM (M1: batch prefill)

### 2.1 What was fixed

`rope_qkv` / `rope_qkv_b` paired RoPE(K) wrongly: all 64 lanes handled pair `(2t, 2t+64)`, so for
`t ≥ 32` the load `k[kb2+64+2t]` ran past the head into the next one, and KV words 32..63 (dims
64..127) were never written. Only lanes `t < 32` now run, each owning pairs `(2t,2t+64)` and
`(2t+1,2t+65)`; KV layout is word `t` = dims `(2t,2t+1)`, word `32+t` = dims `(64+2t,64+2t+1)`.

### 2.2 Correctness (pcheck, all worst-diff 0.000e0)

```
[pcheck] q(Q4K k4096) batch-vs-single worst=0.000e0
[pcheck] v(F16)      batch-vs-single worst=0.000e0
[pcheck] down(l4)    batch-vs-single worst=0.000e0
[pcheck] e2e logits batch-vs-decode worst=0.000e0; batch top1=2977 decode top1=2977
[pstep] embed_b worst=0.000e0
[pstep] rope_qkv_b repeat determinism worst=0.000e0
[pstep] rope CPU-ref (rotate_half i,i+64): q=0.000e0 k=0.000e0 kv_f16=0.000e0
[pstep] rmsnorm multi-row worst=0.000e0
[pstep] attn_batch worst=0.000e0
[pstep] q6k down(l0) worst=0.000e0
[pstep] o(add_res=1) worst=0.000e0
```

### 2.3 Speed (temperature 0, greedy, identical text with batch on/off)

| Prompt | batch on | batch off |
|---|---|---|
| 22 tokens | 0.28 s (78.9 tok/s) | 0.54 s (40.9 tok/s) |
| 86 tokens | 0.70 s (123.6 tok/s) | 1.83 s (46.9 tok/s) |

Decode stays at ~48–49 tok/s (`ghisllm bench --n 16`: 20.4, 20.8, 21.0 ms/token) — no regression.
Batch path: `GHISLLM_NT=8` (default 8 tokens/call), `GHISLLM_BATCH=0` disables for A/B.

## 3. GEMM (M2 sprint)

| Kernel | 4096³ | Notes |
|---|---|---|
| `sgemm_128x128x16_t16x8_v5` | **10.76 TFLOP/s** (12.77 ms) | ld4 (16 B) global staging + next-k-tile prefetch; single B base register |
| `sgemm_128x128x16_t16x8_v4` | 9.76 TFLOP/s | previous |
| `hgemm_f16_128x128x32_t16x8_v4` | **20.28 TFLOP/s** (6.78 ms) | native f16x2 (u32) inputs, dot2, same ld4 prefetch pipeline |
| `hgemm_f16_128x128x32_t16x8` (v3) | 18.57 TFLOP/s | previous |

Loop instruction mix (SGEMM v5, per 16-k-tile iteration, 2312 instructions):

| Instruction | Count |
|---|---:|
| `v_fma_f32` | 2048 (88.6%) |
| `ds_read_b128` | 96 |
| `v_lshlrev_b32` | 48 |
| `ds_write_b32` | 32 |
| `s_waitcnt` | 35 |
| `global_load_dwordx4` | 8 |
| addressing / misc | ~35 |
| `s_barrier` | 2 |

Issue-bound ceiling with this mix: 12.36 T × 2048/2312 ≈ 10.95 T; measured 10.76 T = 98% of it.
The remaining gap to 12 T / 25 T is the per-tile LDS traffic (6 `ds_read_b128` per 128 FMAs → a 4.5%
floor at 16×8 thread tile, register-capped at 244/256 VGPR); closing it needs larger thread tiles
(> 256 VGPR) or a shared-memory vector store — both out of the kernel-only M2 scope.

Autotune: `tools/autotune_gemm.py` sweeps tile shapes and ranks with `ghisgemm`;
`tools/gen_gemm_sprint.py` generates the v5 / v4 kernels. Selected from that sweep.

## 4. Reproduce

```bat
ghisllm.exe pcheck <deepseek-r1-8b-q4_K_M.gguf>
ghisllm.exe gen <model.gguf> --prompt "<86-token prompt>" --max-new 6 --temp 0
ghisllm.exe bench <model.gguf> --n 16 --rep 4
ghisgemm.exe kernels\gemm\sgemm_128x128x16_t16x8_v5.Ghisprog --m 4096 --n 4096 --k 4096 --check 1
ghisgemm.exe kernels\gemm\hgemm_f16_128x128x32_t16x8_v4.Ghisprog --m 4096 --n 4096 --k 4096 --f16in 1 --check 1
ghisc.exe peak fma_peak
ghisc.exe peak dot_peak
```

---

## 中文摘要

平台：RX 6700 XT（gfx1031）。所有数字为实测。

| 项目 | 结果 |
|---|---|
| LLM decode（DeepSeek R1 0528 Qwen3 8B Q4_K_M，HIP Graph） | **48–49 tok/s**（20.4–21.0 ms/token） |
| LLM 批量 prefill（86 token prompt，8 token/批） | **123.6 tok/s**（关批处理 46.9，2.6×） |
| FP32 SGEMM（`sgemm_128x128x16_t16x8_v5`，4096³） | **10.76 TFLOP/s**（实测峰值 12.36 的 87%） |
| FP16 HGEMM native f16（`hgemm_f16_128x128x32_t16x8_v4 --f16in 1`，4096³） | **20.28 TFLOP/s**（峰值 24.89 的 81%） |

- **M1 prefill**：修复 `rope_qkv` / `rope_qkv_b` 的 RoPE(K) 配对错误（t≥32 时越界写下一 head，KV word 32..63 未写）；
  `pcheck` 全部 worst = 0.000e0，端到端 logits 与逐 token decode 完全一致（top1 2977）；decode 不退化。
- **M2 GEMM**：v5 改为 `ld4` 16 字节全局 staging + 下一 k-tile 预取 + 单 B 基址寄存器；FP32 9.76 → 10.76 T，FP16 18.57 → 20.28 T。
  指令构成上 FMA 占 88.6%，已达指令发射上界（10.95 T）的 98%；要再往上需要更大线程块（>256 VGPR）或共享内存向量写，超出「只改内核/autotune」的范围。
- **M3 R1 8B**：模型元数据 `general.name = DeepSeek R1 0528 Qwen3 8B`；新增 `ModelSpec`（GGUF 元数据 + 张量映射抽象），R1 8B 加载与前向通过。
