/*
 * Fused wave32 RMSNorm (gfx1151, -nogpulib).
 * One wave32 per row; uses hardware ds_bpermute + v_rsq_f32.
 */
static inline float wave32_sum(float v) {
    unsigned int lane = __builtin_amdgcn_workitem_id_x() & 31u;
    for (unsigned int off = 16u; off > 0u; off >>= 1u) {
        int other = __builtin_amdgcn_ds_bpermute((int)((lane ^ off) * 4u), as_int(v));
        v += as_float(other);
    }
    return v;
}

kernel void rmsnorm_f32(global const float *restrict x,
                        global const float *restrict weight,
                        global float *restrict out,
                        unsigned int D,
                        float eps) {
    unsigned int row  = __builtin_amdgcn_workgroup_id_x();
    unsigned int lane = __builtin_amdgcn_workitem_id_x();
    global const float *xr = x   + (unsigned long)row * D;
    global float       *yr = out + (unsigned long)row * D;

    float ss = 0.0f;
    for (unsigned int i = lane; i < D; i += 32u) {
        float v = xr[i];
        ss += v * v;
    }
    ss = wave32_sum(ss);
    float inv_rms = __builtin_amdgcn_rsqf(ss / (float)D + eps);

    for (unsigned int i = lane; i < D; i += 32u) {
        yr[i] = xr[i] * inv_rms * weight[i];
    }
}
