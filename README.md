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
  Node 0 (395 / 495 APU, 128 GB UMA)          Node 1 (395 / 495 APU, 128 GB UMA)
  +------------------------------------+      +------------------------------------+
  | run / serve (rank 0)               |      | worker (rank 1)                    |
  | GGUF experts [0,E/2) + shared      | E810 | GGUF experts [E/2,E)               |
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

# Compile gfx1151 kernels and regenerate the host ABI manifest (AMDGPU Clang 23, LLD, Python 3)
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

## Two-node inference (TP=2)

Build the same kernels and host on both nodes (`make kernels` then `make -j4 all test`). Use identical GGUF files and context lengths. Both `--tp-peer` values name **rank 0's listening address**. Start rank 0 first for each pair; the benchmark and inference use separate connections.

```bash
# camel (rank 0)
TP=(--tp-rank 0 --tp-peer 192.168.50.1:18515 --tp-transport rdma --tp-rdma-dev rocep101s0f0 --tp-gid-index 2)
./build/gorgonzola rdma-bench "${TP[@]}" --floats 2560 --iters 10000
./build/gorgonzola run "$MODEL" "The capital of France is" 64 build/kernels 8192 --tp-world-size 2 "${TP[@]}"

# donkey (rank 1)
TP=(--tp-rank 1 --tp-peer 192.168.50.1:18515 --tp-transport rdma --tp-rdma-dev irdma0 --tp-gid-index 2)
./build/gorgonzola rdma-bench "${TP[@]}" --floats 2560 --iters 10000
./build/gorgonzola worker --model "$MODEL" --ctx 8192 --tp-world-size 2 "${TP[@]}"
```

Set `MODEL` to the local base GGUF path on each node (the first shard for a split model). To serve multiple requests, use `./build/gorgonzola serve "$MODEL" 8080 127.0.0.1 build/kernels 8192 --tp-world-size 2 "${TP[@]}"` on rank 0. For TCP, replace the transport, device and GID options on both nodes with `--tp-transport tcp`. With those options omitted, each rank selects a matching active IPv4 RoCEv2 GID if available, otherwise TCP. Startup fails if the transports differ or an explicitly requested RDMA device or GID is unavailable.

Both ranks run the full router, attention and GDN. Each loads half the routed experts and rank 0 alone runs the shared expert and output head. One FP32 sum per MoE layer exchanges the partials in chunks of up to 4 MiB. The grouping of floating-point additions can change rounding versus single-node inference. MTP requires single-node mode.

## Offline checks

Each module carries the same 64-bit SHA-256 prefix from the kernel sources and headers in `src/abi_hash.h`. After a kernel edit, run `make kernels` before rebuilding the host with `make all test`. Review and commit the regenerated `src/kernel_abi_manifest.h`. A host-only checkout uses that manifest and rejects a stale source hash at compile time.

The build derives each kernel's ABI from fresh Clang assembly and unlinked objects. The host and `check_hsaco` verify the linked descriptor against its named entry point, exact argument size, static LDS size, zero private memory, properties `0x0408` (wave32, kernarg pointer, no dynamic stack) and all bits of `COMPUTE_PGM_RSRC1`, `RSRC2` and `RSRC3`. The manifest binds VGPR allocation, FP modes and instruction prefetch per kernel. RSRC2 is `0x84` or `0x184` for two user SGPRs, group X and optional Y. Dispatch copies only the payload and permits four bytes of host tail padding to reach an eight-byte boundary. Verify independent artifact digests before deployment because the descriptor checks do not authenticate shader instructions.

`make test-kernels` runs the offline checker and CPU-backed queue, model and HTTP tests. With `llvm-readobj`, `llvm-objcopy`, PyYAML, GCC and Clang on PATH, `python3 tests/check_abi.py` verifies the trap bytes, compares every dispatch layout and argument kind with linked LLVM metadata and runs the attention bodies with host implementations of wave intrinsics. Device timing, trap delivery and WMMA rounding still need hardware tests.

`--dry-run` validates the schema and reports tensor storage, including repacking, F32 expansions and CPU embeddings. It does not measure memory availability. Each metadata key may occur once per shard. Later shards may carry just split fields. Any repeated model or tokenizer fields must match the primary's type and content. Base blocks must cover exactly `0..block_count-1`. Only the declared PLE layer may contain PLE weights. Its offsets and sizes each have `(ngram_size - 1) * heads_per_ngram` entries and its multipliers have `ngram_size` entries. Unused table rows are allowed if every head span fits.

Pass the single draft block in a separate `--mtp-model` file. Supported prefixes are `blk.<base block_count>.` with `nextn.*` projections, `blk.0.` with either direct or `nextn.*` projections and `mtp.blk.0.` with global `mtp.*` projections. The draft shares the base tokenizer and output head. Any supplied vocabulary must match byte for byte. A draft without a vocabulary has its special IDs checked at pairing. Explicit RMS epsilon and RoPE settings must agree with the base. All Q/K normalization paths use the model RMS epsilon.

Flash-Next drafts can contain 32 block weights plus optional global embedding and output weights. Dense attention leaves the optional indexer weights in the GGUF mapping. Both loaders check for F32 query and key norms of length 128 and BF16 query and key projections of shape `[D,512]` and `[D,128]` respectively. Only hyper-connection (HC) drafts can use a four-lane hidden norm or HC head. Ordinary drafts require `attn_norm.weight` and `ffn_norm.weight`, which HC drafts reject.

## Isolated gfx1151 trap diagnostic

Qualify each driver and firmware combination on an idle GPU before running models. Explicitly disabled CWSR prevents startup. The per-queue program writes the full fault address into `ttmp14` and `ttmp15` using literal moves, sets EXEC_LO to one, sets v0 to zero and v1 to two, then executes a global atomic OR, a VScnt wait and `s_endpgm`. The exact assembly is in [tests/trap.s](tests/trap.s). The two literal words are patched from the uncached GPU control page address. The handler requires no incoming TMA register values.

These commands intentionally exercise hardware. Run each in a fresh process and stop on any failure.

```bash
./build/gorgonzola trap-canary control
./build/gorgonzola trap-canary active
./build/gorgonzola trap-canary inactive
./build/gorgonzola trap-canary empty
```

The control requires a successful sentinel store. The other cases issue `s_trap 1` in one wave with lane zero active, lane zero inactive and EXEC empty. Fallthrough restores EXEC and would overwrite the old sentinel. Success requires the old value to remain, fault bit 1 to be visible, the wait to fail with EIO, the next submission to be refused and queue destruction to succeed. A timeout or exception alone fails the diagnostic.

## Inference limits

The engine logs each inference window from its first submission through signal completion. The initial deadline is 30 seconds for decode and MTP or 120 seconds for batched prefill, plus one microsecond per token times the ending context length. `GZLA_TIMEOUT_SCALE` multiplies the total (default 1). These are initial estimates for hardware calibration. A prefill window using more than 25% of its deadline halves the token limit for subsequent chunks. The reduced limit persists for the loaded model.

A timeout, GPU exception, wave trap, failed event poll or nonfinite result disables the queue. Long waits poll for exceptions every 20 ms. A wave trap, KFD memory or hardware exception, or failed event poll skips the teardown wait, including when it arrives during grace. For other outstanding work, `GZLA_QUEUE_GRACE_S` sets the wait before queue destruction (default 600 seconds, zero for immediate destruction). Both settings accept values up to 86400 and `GZLA_TIMEOUT_SCALE` must be positive. Destruction failure keeps GPU mappings alive until process exit. The gfx1151 trap handler still needs an on-device trap test before production use.

By default a TCP FIN cancels generation, including a client write half-close. Keep the write side open while reading the response. Set `GZLA_ALLOW_HALF_CLOSE=1` to tolerate read EOF after a complete request. This mode uses resets and write failures for cancellation, a 600-second generation deadline and SSE keepalive comments at host boundaries after five seconds. A running GPU window can finish before the next check. Each connection serves one request. Pipelined bytes detected before response headers receive HTTP 400. Later bytes cancel the stream. Stops are limited to 16 strings of up to 255 decoded UTF-8 bytes each. Larger requests fail with HTTP 400 before prefill.

CLI, JSON and SSE output retain long tokens and embedded zero bytes. Wildcard CORS headers are enabled only on loopback binds. Streaming holds incomplete UTF-8 characters across tokens and emits U+FFFD for an unfinished character at the end of a response.

Request field names use decoded JSON strings. For example, `"st\u006fp"` and `"stop"` have the same limits and behavior. Repeating a recognized field within one object returns HTTP 400 before prefill, including in nested objects.

`--mtp-steps` and `GZLA_MTP_STEPS` accept integers from 1 to 8 (default 3). MTP starts its draft KV cache empty after prompt prefill. Missing prompt KV may lower acceptance. During speculative decode the draft consumes every committed input. Full acceptance adds the final accepted proposal using the preceding verified hidden row and its absolute RoPE position before the next bonus token. Partial acceptance rewinds the draft to the committed prefix. Greedy verification uses the base model's batched results. Prefill and verification use FP16 WMMA inputs where single-token decode uses F32, so rounding near a tie can change the selected token.

## License

Apache License 2.0 — see [LICENSE](LICENSE).
