/*
 * Elementwise residual / TP AllReduce sum kernel: dst[i] += src[i] (gfx1151, -nogpulib).
 */
kernel void vec_add_f32(global float *restrict dst,
                        global const float *restrict src,
                        unsigned int N) {
    unsigned int idx = __builtin_amdgcn_workgroup_id_x() * 256u + __builtin_amdgcn_workitem_id_x();
    if (idx < N) {
        dst[idx] += src[idx];
    }
}
