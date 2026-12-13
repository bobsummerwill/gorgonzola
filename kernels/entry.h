#pragma once
__constant unsigned long gzla_abi_hash __attribute__((used)) = GZLA_ABI_HASH;

/* These are AQL entry points only. Clang 23's OpenCL `kernel` spelling also
 * emits a callable non-kernel copy, which cannot legally access kernel LDS. */
#if __has_attribute(amdgpu_kernel)
#define GZLA_KERNEL __attribute__((amdgpu_kernel))
#else
#define GZLA_KERNEL kernel
#endif

/* Keep indices bounded while the rest of this window drains. The host will
 * reject all results from the window, even if later math masks the error. */
static inline float checked_f32(float x, global unsigned int *fault) {
    if (__builtin_isfinite(x)) return x;
    __atomic_fetch_or(fault, 1u, __ATOMIC_RELAXED);
    return 0.0f;
}
