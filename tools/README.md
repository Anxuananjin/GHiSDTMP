# 内核源码生成脚本（可选）

这些 Python 脚本是**开发期用来生成 `.Ghisprog` 内核源码**的辅助工具，输出就是 `../kernels/` 下的
`.Ghisprog` 文件。它们**不参与编译和运行**：编译后的 `ghisc.exe`、`ghisllm.exe`、`ghisgemm.exe`
与 `kernels\` 里的 `.Ghisprog` 全部独立工作，使用 GHiSDTMP 不需要 Python。

若要重新生成内核，需要 Python 3：

| 脚本 | 生成到 | 说明 |
|---|---|---|
| `gen_conv_kernels.py [root] [px] [outdir] [suffix]` | `kernels/conv3x3*.Ghisprog` | 3×3 卷积 fp32 / fp16 内核（`conv3x3`、`conv3x3h` 及 1..4 输入缓冲变体） |
| `gen_gemm_kernels.py` | `kernels/gemm/sgemm_*` | FP32 SGEMM（fma）多种分块 |
| `gen_sgemm_db.py` | `kernels/gemm/sgemm_*_v4` | SGEMM 全局双缓冲版本 |
| `gen_hgemm_kernel.py` | `kernels/gemm/hgemm_*` | HGEMM（f32 输入，共享内存转 f16，`dot2`） |
| `gen_hgemm_v3.py` | `kernels/gemm/hgemm_*_v3*` | HGEMM v3（全局 `ld4` 16 字节 staging） |
| `gen_hgemm_f16.py` | `kernels/gemm/hgemm_f16_*` | HGEMM native f16 输入（u32 f16x2） |
| `gen_llm_kernels.py` | `kernels/llm/*` | LLM 内核：量化、Q4_K/Q6_K/F16 GEMV、RMSNorm、RoPE+KV、注意力、SiLU |
| `gen_llm_batch.py` | `kernels/llm/*_b*` | LLM 批处理（prefill）内核 |

脚本里的输出根目录按脚本所在位置相对计算（`tools/` 的上一级即项目根），直接运行即可把内核写回 `kernels\`。
