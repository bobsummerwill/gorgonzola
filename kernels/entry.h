/* These are AQL entry points only. Clang 23's OpenCL `kernel` spelling also
 * emits a callable non-kernel copy, which cannot legally access kernel LDS. */
#if __has_attribute(amdgpu_kernel)
#define GZLA_KERNEL __attribute__((amdgpu_kernel))
#else
#define GZLA_KERNEL kernel
#endif
