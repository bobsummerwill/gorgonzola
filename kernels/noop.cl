/*
 * Gorgonzola bare-metal AQL doorbell dispatch latency probe (gfx1151).
 * Zero ROCm/HIP/OpenCL device libraries (-nogpulib).
 */
kernel void noop(global unsigned int *out, unsigned int magic) {
    if (__builtin_amdgcn_workgroup_id_x() == 0 && __builtin_amdgcn_workitem_id_x() == 0) {
        out[0] = magic;
    }
}
