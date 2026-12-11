/*
 * Fused SwiGLU kernel (gfx1151, -nogpulib).
 * out[i] = (gate[i] / (1.0 + exp(-gate[i]))) * up[i]
 * Uses hardware v_exp_f32 via __builtin_amdgcn_exp2f.
 */
kernel void swiglu_f32(global const float *restrict gate,
                       global const float *restrict up,
                       global float *restrict out,
                       unsigned int N) {
    unsigned int idx = __builtin_amdgcn_workgroup_id_x() * 256u + __builtin_amdgcn_workitem_id_x();
    if (idx < N) {
        float g = gate[idx];
        float e = __builtin_amdgcn_exp2f(-g * 1.4426950408889634f);
        float silu = g / (1.0f + e);
        out[idx] = silu * up[idx];
    }
}
