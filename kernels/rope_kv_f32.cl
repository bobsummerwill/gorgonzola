/*
 * Fused NeoX/Qwen half-split RoPE + KV-cache append kernel (gfx1151, -nogpulib).
 *
 * Grid: (n_heads + n_kv_heads) workgroups, wg_x = head_dim / 2.
 *   - wg < n_heads: rotates Q[wg] in-place using precomputed cos/sin[pos]
 *   - wg >= n_heads: rotates K[kvh] into k_cache[pos, kvh] and copies V[kvh] into v_cache[pos, kvh]
 */
kernel void rope_kv_f32(global float *restrict q,
                        global const float *restrict k,
                        global const float *restrict v,
                        global float *restrict k_cache,
                        global float *restrict v_cache,
                        global const float *restrict cos_row,
                        global const float *restrict sin_row,
                        unsigned int n_heads,
                        unsigned int n_kv_heads,
                        unsigned int head_dim,
                        unsigned int pos) {
    unsigned int wg     = __builtin_amdgcn_workgroup_id_x();
    unsigned int half_d = head_dim >> 1;
    unsigned int i      = __builtin_amdgcn_workitem_id_x();
    if (i >= half_d) return;

    float c = cos_row[i];
    float s = sin_row[i];

    if (wg < n_heads) {
        global float *qh = q + (unsigned long)wg * head_dim;
        float x0 = qh[i];
        float x1 = qh[i + half_d];
        qh[i]          = x0 * c - x1 * s;
        qh[i + half_d] = x0 * s + x1 * c;
    } else {
        unsigned int kvh = wg - n_heads;
        if (kvh >= n_kv_heads) return;
        unsigned long kv_stride = (unsigned long)n_kv_heads * head_dim;
        global const float *kh  = k + (unsigned long)kvh * head_dim;
        global const float *vh  = v + (unsigned long)kvh * head_dim;
        global float *kc = k_cache + (unsigned long)pos * kv_stride + (unsigned long)kvh * head_dim;
        global float *vc = v_cache + (unsigned long)pos * kv_stride + (unsigned long)kvh * head_dim;

        float k0 = kh[i];
        float k1 = kh[i + half_d];
        kc[i]          = k0 * c - k1 * s;
        kc[i + half_d] = k0 * s + k1 * c;
        vc[i]          = vh[i];
        vc[i + half_d] = vh[i + half_d];
    }
}
