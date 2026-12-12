# Gorgonzola-Opt Overnight Engineering Notes

Working copy: `/home/rampanttiger/repos/gorgonzola-opt` (`~/repos/gorgonzola` untouched; no GPU/SSH workloads run on `camel`).

## 1. HTTP Server Exocortex Compatibility (`src/server.h`, `src/server.c`)

- **`POST /tokenize` (and alias `POST /v1/tokenize`):**
  - Accepts `{"content": "..."}` (with fallback to `"text"` / `"prompt"`), encodes via `gzla_gguf_encode_simple`, and returns `{"tokens": [...]}`.
  - Dynamically allocates both text and token buffers (up to 4M tokens, independent of `model->max_ctx`) so `deep-needle.py` binary-search sizing works accurately beyond `max_ctx`.
  - Empty string returns `200 OK` with `{"tokens":[]}`.
- **`reasoning_effort` & `chat_template_kwargs` support in `/v1/chat/completions`:**
  - `gzla_server_thinking_disabled()` checks top-level `reasoning_effort` (`"off"` / `"none"` / `"disabled"` / `"0"`), `chat_template_kwargs.reasoning_effort`, `chat_template_kwargs.enable_thinking`, `chat_template_kwargs.thinking`, and top-level `enable_thinking`.
  - When disabled, `gzla_server_build_chatml_prompt()` appends `<|im_start|>assistant\n<think>\n\n</think>\n\n` so Qwen4 closes `</think>` cleanly without burning tokens on tight `max_tokens` budgets.
- **Robust JSON parser & OpenAI compatibility fixes:**
  - Replaced raw `strstr` key search with string- and depth-aware `json_find_key_obj()` so 256K–1M needle prompts containing JSON-like substrings cannot false-match top-level API keys.
  - Upgraded `json_parse_str_len()` to decode `\b`, `\f`, `\uXXXX`, and UTF-16 surrogate pairs to UTF-8, and added OpenAI multimodal text-parts array support (`[{"type":"text","text":"..."}]`).
  - Implemented OpenAI `stop` sequences (single string or array up to 16 strings) with exact non-streaming truncation and SSE streaming prefix holdback (`gzla_server_stop_holdback`) so multi-token stop strings never leak across chunks.
  - Clamped `max_tokens` to `model->max_ctx - n_prompt` (returning `400` OpenAI error object if `n_prompt > max_ctx`), made non-streaming output buffer dynamically growable (removing the 128 KB cap), added `role:"assistant"` on first SSE delta, supported `stream_options.include_usage`, and expanded `timings` with standard llama.cpp fields (`prompt_n`, `prompt_ms`, `prompt_per_token_ms`, `prompt_per_second`, `predicted_n`, `predicted_ms`, `predicted_per_token_ms`, `predicted_per_second`).
  - Handled `Expect: 100-continue` (eliminating 1s curl stalls on large POSTs), query-string stripping, JSON-escaped `model_id`, and bumped `req_max` to 64 MB.

## 2. Prefill Attention & WMMA MoE Optimization (`kernels/qwen4_prefill.cl`, `src/qwen4.h`, `src/qwen4.c`)

### Root Cause of Quadratic Prefill Scaling in `qsa_gqa_attn_gated_batch`
- The v0 kernel computed both `QK^T` and `PV` via scalar SIMT FP32 FMAs (`~3–5 TFLOPS` effective on `gfx1151`), executed 5 `ds_bpermute`s + 2 `v_exp_f32` + full `acc` rescaling on **every single KV token**, and only tiled `Q_TILE=8` (`64` Q vectors/WG -> `64 FLOPs/byte`, reading ~88 TB of KV at 256K depth).

### Optimizations Implemented
- **Split-D Double-Buffered WMMA FlashAttention-2 (`qsa_gqa_attn_gated_batch`):**
  - Upgraded to `wg_x = 512` (16 waves = 8 wave-pairs) covering all 8 GQA Q heads × `Q_TILE = 16` query tokens (**128 Q vectors/WG -> 2× less KV DRAM bandwidth**).
  - Each wave-pair splits `head_dim = 256` into two 128-dim halves (`d_half = 0, 1`), keeping `Q[8]` (64 VGPRs) and `acc[8]` (64 VGPRs) 100% resident in VGPRs with **zero private scratch** and zero `ds_bpermute`s for Q.
  - Uses **16 hardware `v_wmma_f32_16x16x16_f16_w32`** ops per wave per 16-KV tile (`A=K, B=Q` for `QK^T`; `A=V^T, B=P` for `PV`), reducing online softmax to **1 `ds_bpermute` for max + 1 for sum + 4 for register `P` packing** (zero LDS for `P`), rescaling `acc` once per 16 KV tokens, with a uniform branchless fast path (`t0 + 15 <= pos0 + qt0`) for 99.9%+ of tiles at long context.
  - Double-buffered LDS (`s_K[2][16][264]` + transposed `s_VT[2][16][392]` + `s_S0/s_S1` = `59,392 B < 64 KB`) overlaps next-tile global prefetch with current `QK^T + PV` using only **2 barriers per 16 KV tokens**.
  - Tuned instruction scheduling (`__builtin_amdgcn_sched_barrier`) to bring VGPR count from `241` down to **`190` (<= 192 -> 8 waves/SIMD = 16 waves/CU)**.
- **WMMA Grouped MoE (`moe_gate_up_grouped_q4`, `moe_down_grouped_q4`, `moe_down_grouped_q4a`):**
  - Converted all 3 grouped MoE prefill kernels to `v_wmma_f32_16x16x16_f16_w32` (`64` output rows/WG × up to `32` tokens/pass, `wg_x = 128`), with a workgroup-uniform `if (n_cur > 16u)` fast path so experts with `<= 16` tokens skip the second tile.
  - Eliminates 64× redundant global `x`/`act_exps` reads via LDS tiling (`X_lds[32][72]`), cuts weight re-reads on hot experts (32 tokens/pass vs 8), fuses `SwiGLU` in VGPRs, and switches outputs to 16-lane coalesced writes.
- **Prefill Batch & Host Loop (`src/qwen4.h`, `src/qwen4.c`):**
  - Raised `Q4_BATCH_MAX` from `256` to **`640`** (`10 × 64` exact WMMA GEMM tiles; `80 = 2 × 40` exact CU waves for attention; mean `20` tok/expert -> 2.5× less MoE weight bandwidth per token).
  - Hoisted `inv_freq[]` out of the `for (t = 0; t < T; t++)` loop in `qwen4_prefill_chunk`, sized `pb_sh_gate` dynamically for `B`, updated dispatches for the 4 upgraded kernels, and raised prefill wait timeout to `120s` for 512K/1M chunks.

### Local AMDGPU `gfx1151` Kernel Verification (`clang 23.1.7 --target=amdgcn-amd-amdhsa -mcpu=gfx1151 -nogpulib -O3 -S`)
All kernels across every `kernels/*.cl` compiled cleanly with **`.private_segment_fixed_size: 0`** and zero spills:

| Kernel | `.private_segment_fixed_size` | LDS (bytes) | VGPRs | SGPRs | `v_wmma` | `ds_load_b128` |
|---|---:|---:|---:|---:|---:|---:|
| `qsa_gqa_attn_gated_batch` | **0** | 59,392 | 190 | 27 | 16 | 32 |
| `moe_gate_up_grouped_q4` | **0** | 23,296 | 142 | 29 | 16 | 32 |
| `moe_down_grouped_q4` | **0** | 13,952 | 88 | 26 | 8 | 24 |
| `moe_down_grouped_q4a` | **0** | 13,952 | 88 | 27 | 8 | 24 |

*(Note: `ld.lld` is not installed locally; run `make kernels` on `camel` with ROCm LLVM to link `.hsaco` binaries before benchmarking.)*

## 3. Native MTP Speculative Decoding (`src/gguf.{h,c}`, `src/qwen4.{h,c}`, `kernels/qwen4_ops.cl`, `kernels/qwen4_prefill.cl`, `src/main.c`, `src/server.c`)

### Read-Only `camel` GGUF Inventory (Zero GPU Usage)
- Base model: `/home/camel/models/qwen4-q4_0/Qwen4-35B-A3B-Q4_0.gguf` (`qwen4exp`, `L=40`, `D=2048`, `H=16`, `KVH=2`, `E=256`, `topK=8`, `F=512`, `882` tensors, no embedded MTP tensors).
- Existing `qwen4exp` MTP GGUFs on `camel` (for Qwen3.8-Flash-Next, `D=2560`): `/home/camel/models/gufo-models/flash-next-q4/MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf` (32 tensors, `blk.48.nextn.*` + `blk.48.*`) and `/home/camel/models/qwen38fn-iq4xs-bart/mtp-Qwen3.8-Flash-Next-Q8_0.gguf` (34 tensors, includes `token_embd.weight` + `output.weight`).
  - Confirmed real `qwen4exp` MTP schema: `blk.<L>.nextn.enorm.weight` (`[D]` F32), `blk.<L>.nextn.hnorm.weight` (`[4*D]` F32), `blk.<L>.nextn.eh_proj.weight` (`[2*D, D]` Q8_0), `blk.<L>.nextn.hc_head_{norm,down,up}.weight`, separate `blk.<L>.hc_{attn,ffn}_{down,inject}.weight` (`Q8_0`), plus full QSA + MoE block (`Q8_0` weights, `F32` norms/routers).
  - Note: No standalone `D=2048` Qwen4-35B-A3B MTP GGUF is currently on `camel` (only `/home/camel/models/gufo-drafters/Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf`, arch `dflash`). `gzla_mtp_validate_compat()` explicitly guards against pairing mismatched `D` (e.g. `2560 != 2048`).

### Full Native MTP Runtime Implemented
- **Weight loading & schema auto-detection (`gzla_qwen4_mtp_load`, `gzla_mtp_inspect_gguf`, `gzla_mtp_validate_compat`):**
  - Supports both `qwen4exp` HC MTP (`blk.<L>.nextn.*` + `blk.<L>.*` with fused or separate `hc_*_down` + `hc_*_inject` and `hc_head_*`) and standard non-HC MTP (`mtp.*` / `mtp.blk.0.*` / `blk.0.*`).
  - Supports `Q8_0` (dequantized to F32 on load, with `inv_hc` pre-scaling for HC down projections), `Q4_0`, `Q4_1`, `F32`, `F16`, `BF16`.
- **Hidden-state capture & autoregressive `K`-step drafting (`qwen4_mtp_draft_one`):**
  - Captures base `b_res_hc` (`[4*D]`) and `b_cur` (`[D]`) after prefill/forward/verify.
  - Runs `K` autoregressive MTP steps: `[RMSNorm(e), RMSNorm(h)] -> mtp_concat_eh -> eh_proj -> 1-layer QSA+MoE (Q4 or F32 experts) -> head HC/final_norm -> shared base Q6_K LM head -> GPU argmax`.
- **Batched `K+1` verify + per-step GDN/PLE checkpoint & GPU rollback (`qwen4_verify_chunk`, `qwen4_mtp_rollback_gpu`, `gzla_qwen4_mtp_step`):**
  - Added 3 checkpointing verify kernels in `kernels/qwen4_prefill.cl` (`ple_dilated_conv_add_batch_ckpt`, `gdn_conv_silu_l2_batch_ckpt`, `gdn_recurrence_batch_ckpt`) writing per-step state `ckpt[0..K]` during the single batched `K+1` verify pass.
  - Runs `gzla_mtp_verify_greedy()` across all `K+1` GPU argmax outputs; on partial acceptance (`n_acc < actual_k`), restores `ckpt[n_acc]` via GPU `buf_copy_f32` (zero CPU cache pollution, zero recomputation) and rewinds `tok_pos` + `mtp.kv_pos`.
- **CLI & HTTP server wiring (`src/main.c`, `src/server.c`):**
  - Added `--mtp-model <path>` and `--mtp-steps <K>` (and `GZLA_MTP_MODEL` / `GZLA_MTP_STEPS` env fallbacks) to both `run` and `serve`.
  - `run` reports MTP stats (`steps`, `drafted`, `accepted`, `%`, `avg_tok/step`, `rollbacks`); `serve` uses MTP automatically on greedy requests (`temperature == 0`) while preserving full SSE streaming, `stop` holdback, and `max_tokens` semantics.

### New MTP & Checkpoint Kernels (`gfx1151`, Zero-Scratch Verified)
| Kernel | File | `.private_segment_fixed_size` | LDS (B) | VGPRs | SGPRs |
|---|---|---:|---:|---:|---:|
| `moe_gate_up_swiglu_f32` | `qwen4_ops.cl` | **0** | 0 | 39 | 20 |
| `moe_down_reduce_f32` | `qwen4_ops.cl` | **0** | 0 | 28 | 26 |
| `mtp_concat_eh` | `qwen4_ops.cl` | **0** | 0 | 9 | 12 |
| `mtp_broadcast_hc` | `qwen4_ops.cl` | **0** | 0 | 5 | 8 |
| `vec_add_inplace_f32` | `qwen4_ops.cl` | **0** | 0 | 4 | 6 |
| `buf_copy_f32` | `qwen4_ops.cl` | **0** | 0 | 4 | 6 |
| `ple_dilated_conv_add_batch_ckpt` | `qwen4_prefill.cl` | **0** | 0 | 37 | 32 |
| `gdn_conv_silu_l2_batch_ckpt` | `qwen4_prefill.cl` | **0** | 0 | 71 | 20 |
| `gdn_recurrence_batch_ckpt` | `qwen4_prefill.cl` | **0** | 0 | 39 | 22 |

## 4. Camel Qualification Harness (`scripts/qualify_gorgonzola_opt.sh`)
- Ready-to-run qualification script for `camel` (syntax-checked via `bash -n`):
  - Guards against running while `overnight-gorg-mag.service` is active.
  - `trap restore_halogen EXIT` cleanly stops `gorgonzola` and restarts `halogen-qwen38-flash-next-hgnv2.service` on any exit.
  - Runs `make clean && make all && make kernels && make test` + fail-closed `llvm-readobj --notes` zero-scratch gate across all built `.hsaco` objects.
  - Runs 128-token short decode speed benchmark (`gorgonzola run`), launches `gorgonzola serve` (`max_ctx=270336`, optional `MTP_GGUF`), verifies `/health` + `/tokenize`, runs `/home/camel/eval/eval-smoke.py`, and runs cold `/home/camel/eval/deep-needle.py --depth 256000`.

## Files Touched
- `Makefile`
- `src/server.h`, `src/server.c`
- `src/gguf.h`, `src/gguf.c`
- `src/qwen4.h`, `src/qwen4.c`
- `src/main.c`
- `kernels/qwen4_ops.cl`, `kernels/qwen4_prefill.cl`
- `tests/test_unit.c`
- `scripts/qualify_gorgonzola_opt.sh`
- `OVERNIGHT_NOTES.md`

## Local Build & Test Results
- `make clean && make all TARGET=495 && make test TARGET=495`: **PASS** (0 warnings with `-std=c11 -O3 -Wall -Wextra`).
- `make clean && make all TARGET=395 && make test TARGET=395`: **PASS** (0 warnings):
  - `test_arch_profiles` — PASS
  - `test_aql_packet_layout` — PASS
  - `test_gzla_pack_unpack_gemv` — PASS
  - `test_server_reasoning_and_chatml` — PASS
  - `test_server_stops_and_tokenize` — PASS
  - `test_q8_0_dequant` — PASS
  - `test_wmma_flash_attn_reference` (`pos0/T` edge cases: `cos > 0.9999`) — PASS
  - `test_wmma_moe_grouped_reference` (`Q4_0` + `Q4_1`, 37 tokens: `cos > 0.9999`) — PASS
  - `test_mtp_verifiers_and_inspector` — PASS
  - `test_mtp_qwen4exp_schema_compat_and_rollback` — PASS
  - `python3 tests/test_pack.py` (`max_q4_err=0.0891`) — PASS
- AMDGPU `gfx1151` zero-scratch gate across all 10 `kernels/*.cl` (73 kernels total: 40 in `qwen4_ops.cl`, 24 in `qwen4_prefill.cl`, 9 standalone): **PASS (`ALL_KERNELS_ZERO_SCRATCH_OK`)**.
- `bash -n scripts/qualify_gorgonzola_opt.sh`: **PASS (`SYNTAX_OK`)**.
