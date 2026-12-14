# Gorgonzola

**Bare-metal `/dev/kfd` + native RDNA 3.5+ ISA single-model inference engine for AMD Ryzen AI Max+ 395 (Strix Halo, `gfx1151`), 495 (Gorgon Halo), and multi-node 25GbE SFP28 (Intel E810 RoCEv2) clusters.**

Zero Vulkan. Zero ROCm runtime (`libhsa-runtime64`). Zero HIP runtime. Zero `rocBLAS` / `hipBLASLt`.

Gorgonzola talks directly to the Linux `amdkfd` kernel driver (`/dev/kfd`), maps a user-mode AQL ring and MMIO doorbell, and loads AMDGPU ELF (`.hsaco`) kernels compiled with `clang --target=amdgcn-amd-amdhsa -mcpu=gfx1151 -nogpulib`. Packet submission stays in userspace. Each drain also polls KFD for memory and hardware exceptions.

## Measured Hardware Results (`donkey`, Ryzen AI Max+ 395 / `gfx1151`, Linux 7.2.15)

These historical measurements predate the per-drain exception poll and finite checks.

Verified directly on `gfx1151` (`gpu_id=25886`, 40 CUs / 80 SIMDs, 128 GB unified LPDDR5X-8000, KFD ABI v1.23):

- **End-to-End `Qwen4-35B-A3B` (`Q4_0`, 30 GiB, 40L hybrid Gated DeltaNet + QSA + 256-expert MoE + 11.5 GB zero-copy host-mmap PLE):**
  - **Decode throughput:** **`73.1 tok/s`** (short) / **`71.6 tok/s`** (@ 621 tok) / **`67.8 tok/s`** (@ 2K depth, 8-wave Flash-Decoding GQA) — **+16–20% faster** than `llama.cpp` HIP (`61.2` / `58.3 tok/s`) on the same box and GGUF.
  - **Batched WMMA prefill:** **`1,033.6 tok/s`** (@ 621 tok) / **`1,006.1 tok/s`** (@ 2K tok) — **13.1×** faster than token-by-token prefill, using hardware `v_wmma_f32_16x16x16_f16`, VGPR-resident GDN state, and GPU expert-grouped MoE.
  - **Cold load time:** **`1.42 s`** (16-thread parallel GGUF → wave32 repacker + `clflush`, vs `2.40 s` for `llama.cpp` HIP).
  - **Correctness:** **`96/96` greedy tokens bit-for-bit identical** to `llama.cpp` HIP across prose and code prompts.
  - **OpenAI HTTP/1.1 + SSE server (`gorgonzola serve`):** Zero-dependency C11 server (`/health`, `/v1/models`, `/v1/completions`, `/v1/chat/completions` JSON + SSE streaming) delivering **`72.7 tok/s`** completions.
- **Full 14-op Transformer Decoder Layer + WMMA Prefill GEMM (GPU `/dev/kfd` vs CPU FP32 oracle):**
  - `RoPE + Q/K/V cache update (H=8, HD=128)` — **`cosine = 1.0000000`**
  - `GQA online-softmax attention (SEQ=16)` — **`cosine = 1.0000000`**
  - `Full Decoder Layer Out (D=1024)` (`RMSNorm -> QKV -> RoPE -> GQA -> O-proj -> Residual -> RMSNorm -> Gate/Up -> SwiGLU -> Down -> Residual`) — **`cosine = 1.0000000`**, `max_abs_err = 1.007e-05` (`PASS`)
  - `Prefill Q4_G32 WMMA GEMM (T=16)` (`v_wmma_f32_16x16x16_f16`) — **`cosine = 1.0000000`**, `max_abs_err = 1.021e-03` (`PASS`)
- **Direct `/dev/kfd` AQL MMIO doorbell round-trip (sync, 2,000 iters, zero syscalls):** **`4.76 µs/dispatch`**
- **LPDDR5X stream roofline (`256 MB` coalesced `uint4` copy):** **`228.9 GB/s`** (**89.4%** of 256 GB/s theoretical peak)
- **Vectorized `uint4` Pre-Swizzled `Q4_G32` Decode GEMV (`8192x8192`, 40.0 MB > 32 MB MALL):** **`213.4 GB/s`** (**93.2%** of stream roofline, `0.197 ms/op`)
- **Native RDNA 3.5 WMMA `Q4_G32` Prefill GEMM (`T=512`, `4096x4096`):** **`26.02 TFLOPS`** (`0.66 ms/op`, **~4,336 tok/s** equivalent @ 3B-active)
- **Pipelined 32-Layer Full Decoder Pass (`448` async AQL ops, `1` host sync/token, `28.8 MB/layer`):** **`0.347 ms/layer`** (**~90.2 tok/s** @ 32L)
- **Zero-Copy `USERPTR` + Intel E810 SFP28 RDMA (`irdma0`, `ibv_reg_mr`):** **`GPU=PASS`**, **`RDMA=PASS`** (`rc=0`, anonymous host pages mapped simultaneously into KFD GPUVM and `libibverbs` MR).

> **Strix Halo UMA Engineering Note (`gzla_kfd_flush_cpu_cache`):** Ryzen AI Max+ 395 has a **64 MB Zen 5 CPU L3 cache**. Weight buffers written by the CPU stay dirty in CPU L3 and force GPU reads to snoop CPU L3 over Infinity Fabric (~85 GB/s). Evicting weight buffers once at load time with `clflush` unlocks the full **213–220 GB/s** LPDDR5X/MALL decode bandwidth (+2.5×) and **26.0 TFLOPS** WMMA prefill (+6.7×).

## Architecture

```
  Node 0 (395 / 495 APU, 128 GB UMA)          Node 1..N (395 / 495 APU, 128 GB UMA)
  +------------------------------------+      +------------------------------------+
  | C11 Host Control Plane             |      | TP Worker (rank 1..N-1)            |
  | .gzla wave32 pre-swizzled weights  | E810 | .gzla weight shard (mmap)          |
  | Direct /dev/kfd AQL ring + doorbell|<====>| Direct /dev/kfd AQL ring + doorbell|
  | Native gfx115x HSACO (-nogpulib)   |25GbE | Native gfx115x HSACO (-nogpulib)   |
  | 32 MB MALL residency + fused ops   |SFP28 | RoCEv2 RDMA AllReduce (libibverbs) |
  +------------------------------------+ RDMA +------------------------------------+
```

## Layout

- `src/kfd.{h,c}` — Direct `/dev/kfd` ioctl runtime (topology discovery, SVM/CWSR setup, unified GTT allocation, user-mode AQL ring, hardware MMIO doorbell, HSA user signal).
- `src/hsaco.{h,c}` — Raw AMDGPU ELF64 (`EM_AMDGPU`) loader parsing `PT_LOAD` segments and `<kernel>.kd` descriptors.
- `src/arch.{h,c}` — Compile-time and runtime profiles for **Ryzen AI Max+ 395 (Strix Halo, `gfx1151`)** and **495 (Gorgon Halo)** (`make TARGET=495`).
- `src/gzla.{h,c}` & `tools/gzla_pack.py` — Open-source `.gzla` offline wave32-pre-swizzled 4-bit weight format (640 B per 1024 weights = 5.0 bpw; 100% coalesced 32-lane cache-line reads).
- `src/rdma.{h,c}` — Intel E810-XXVDA2 25GbE SFP28 RoCEv2 (`libibverbs`) transport (auto-detected at build time; clean fallback when `libibverbs` is absent).
- `src/gguf.{h,c}` & `src/qwen4.{h,c}` — Native GGUF reader, 16-thread parallel wave32 repacker, zero-copy mmap PLE table, and full 40-layer `Qwen4-35B-A3B` runner with GPU argmax.
- `src/server.{h,c}` — Zero-dependency C11 OpenAI-compatible HTTP/1.1 + SSE streaming server (`serve`).
- `src/engine.{h,c}` & `src/main.c` — Hardware verification (`verify`), microbenchmark suite (`bench`), CLI runner (`run`), HTTP server (`serve`), and system inspector (`info`, `rdma`).
- `kernels/*.cl` & `kernels/build_kernels.sh` — Native RDNA 3.5+ OpenCL-C kernels using `__builtin_amdgcn_*` intrinsics (`ds_bpermute`, `v_rsq_f32`, `v_exp_f32`), compiled with `-nogpulib` and linked with `ld.lld`.
- `tests/` — C unit tests (`test_unit.c`) and Python `.gzla` packer round-trip tests (`test_pack.py`).

## Quickstart

```bash
# Build host binary + run unit tests (works on any Linux machine)
make all test
./build/gorgonzola info

# Compile native gfx1151 HSACO kernels (requires clang with AMDGPU backend + ld.lld)
make kernels

# Check base and optional draft GGUFs without opening KFD
./build/gorgonzola --dry-run /path/to/base.gguf 270336 --mtp-model /path/to/draft.gguf

# Run on Strix Halo (395) or Gorgon Halo (495) hardware
./build/gorgonzola verify
./build/gorgonzola bench
./build/gorgonzola run /path/to/Qwen4-35B-A3B-Q4_0.gguf "The capital of France is" 64
./build/gorgonzola serve /path/to/Qwen4-35B-A3B-Q4_0.gguf 8080 0.0.0.0

# Target Gorgon Halo (495) compile-time profile
make clean all TARGET=495
```

## Offline checks

`make` generates `src/abi_hash.h` from the kernel sources and headers. Each module carries the same 64-bit SHA-256 prefix. Rebuild the host and kernels together after changing those files. The loader checks each descriptor against its named entry point and requires the wave32 kernarg pointer in `s[0:1]`. Dispatch accepts the compiled argument size or that size rounded up to an 8-byte boundary for host struct padding.

`make kernels` checks each linked module for the expected identity, wave32, zero private memory, no dynamic stack, LDS up to 64 KiB and arguments up to 256 bytes. `make test-kernels` also loads synthetic GGUFs and the compiled descriptors into a CPU-backed mock queue. It exercises packet submission and HTTP responses without executing GPU instructions. The WMMA unit tests are CPU references.

`--dry-run` validates the model schema and prints each tensor's storage path. Native weights can still need repacking. Dense Q5_0 and unsupported dense kernel layouts use F32, which costs extra memory. Embeddings are converted one row at a time. Unsupported expert combinations are refused. A malformed GGUF or unknown block format can stop parsing before an inventory is available. A successful report does not measure memory availability or GPU behavior.

## Inference limits

The engine logs each inference window from its first submission through signal completion. The initial deadline is 30 seconds for decode and MTP or 120 seconds for batched prefill, plus one microsecond per token times the ending context length. `GZLA_TIMEOUT_SCALE` multiplies the total (default 1). These are initial estimates for hardware calibration. A prefill window using more than 25% of its deadline halves the token limit for subsequent chunks. The reduced limit persists for the loaded model.

A timeout, GPU exception, wave trap, failed event poll or nonfinite result disables the queue. Long waits poll for exceptions every 20 ms. A KFD memory or hardware exception or failed event poll skips the teardown wait. For other outstanding work, `GZLA_QUEUE_GRACE_S` sets the wait before queue destruction (default 600 seconds, zero for immediate destruction). Both settings accept values up to 86400 and `GZLA_TIMEOUT_SCALE` must be positive. Destruction failure keeps GPU mappings alive until process exit. The gfx1151 trap handler still needs an on-device trap test before production use.

HTTP generation treats a TCP FIN as cancellation. Keep the write side open while reading the response. Wildcard CORS headers are enabled only on loopback binds. Streaming holds incomplete UTF-8 characters across tokens and emits U+FFFD for an unfinished character at the end of a response.

`--mtp-steps` and `GZLA_MTP_STEPS` accept integers from 1 to 8 (default 3). MTP starts its draft KV cache empty after prompt prefill. Draft positions use absolute RoPE positions, and missing prompt KV may lower acceptance. Greedy verification uses the base model's batched results. Prefill and verification use FP16 WMMA inputs where single-token decode uses F32, so rounding near a tie can change the selected token.

## License

Apache License 2.0 — see [LICENSE](LICENSE).
