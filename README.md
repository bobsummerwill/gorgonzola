# Gorgonzola

**Bare-metal `/dev/kfd` + native RDNA 3.5+ ISA single-model inference engine for AMD Ryzen AI Max+ 395 (Strix Halo, `gfx1151`), 495 (Gorgon Halo), and multi-node 25GbE SFP28 (Intel E810 RoCEv2) clusters.**

Zero Vulkan. Zero ROCm runtime (`libhsa-runtime64`). Zero HIP runtime. Zero `rocBLAS` / `hipBLASLt`.

Gorgonzola talks directly to the Linux `amdkfd` kernel driver (`/dev/kfd`), maps a hardware user-mode AQL ring buffer and MMIO doorbell into userspace, loads raw AMDGPU ELF (`.hsaco`) kernels compiled with `clang --target=amdgcn-amd-amdhsa -mcpu=gfx1151 -nogpulib`, and dispatches kernels with **zero syscalls**.

## Measured Hardware Results (`donkey`, Ryzen AI Max+ 395 / `gfx1151`, Linux 7.2.15)

Verified directly on `gfx1151` (`gpu_id=25886`, 40 CUs / 80 SIMDs, 128 GB unified LPDDR5X-8000, KFD ABI v1.23):

- **End-to-end Transformer FFN block (`RMSNorm -> Q4_G32 Gate/Up GEMV -> SwiGLU -> Q4_G32 Down GEMV` vs CPU FP32 oracle):**
  - `RMSNorm (D=2048)` — `cosine = 1.0000000`
  - `Q4_G32 GEMV (4096x2048)` — `cosine = 1.0000000`
  - `SwiGLU (F=4096)` — `cosine = 1.0000000`
  - `FFN Out (D=2048)` — **`cosine = 1.0000000`**, `max_abs_err = 7.820e-05` (`PASS`)
- **Direct `/dev/kfd` AQL MMIO doorbell round-trip (sync, 2,000 iters, zero syscalls):** **`4.74 µs/dispatch`**
- **LPDDR5X stream roofline (`256 MB` coalesced `uint4` copy):** **`230.2 GB/s`** (**89.9%** of 256 GB/s theoretical peak)
- **Pre-swizzled `Q4_G32` GEMV v0 (`8192x8192`, 40 MB > 32 MB MALL):** **`59.7 GB/s`** (`0.704 ms/op` — v0 scalar byte-load baseline; `uint4` vectorized loads + multi-wave/row planned next)
- **E810 SFP28 RDMA (`irdma0`/`irdma1`):** enumerated via `libibverbs`; DRM-mmapped GTT BOs reject `ibv_reg_mr` (expected `VM_PFNMAP` behavior — zero-copy RDMA+GPU buffers will use anonymous host pages registered via both `ibv_reg_mr` and `AMDKFD_IOC_ALLOC_MEMORY_OF_GPU(USERPTR)` / `AMDKFD_IOC_SVM`).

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
- `src/engine.{h,c}` & `src/main.c` — Hardware verification (`verify`), microbenchmark suite (`bench`), and system inspector (`info`, `rdma`).
- `kernels/*.cl` & `kernels/build_kernels.sh` — Native RDNA 3.5+ OpenCL-C kernels using `__builtin_amdgcn_*` intrinsics (`ds_bpermute`, `v_rsq_f32`, `v_exp_f32`), compiled with `-nogpulib` and linked with `ld.lld`.
- `tests/` — C unit tests (`test_unit.c`) and Python `.gzla` packer round-trip tests (`test_pack.py`).

## Quickstart

```bash
# Build host binary + run unit tests (works on any Linux machine)
make all test
./build/gorgonzola info

# Compile native gfx1151 HSACO kernels (requires clang with AMDGPU backend + ld.lld)
make kernels

# Run on Strix Halo (395) or Gorgon Halo (495) hardware
./build/gorgonzola verify
./build/gorgonzola bench

# Target Gorgon Halo (495) compile-time profile
make clean all TARGET=495
```

## License

MIT — see [LICENSE](LICENSE).
