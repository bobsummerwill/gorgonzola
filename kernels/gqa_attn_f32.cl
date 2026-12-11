/*
 * Fused Grouped-Query Attention (GQA) decode kernel with online softmax (gfx1151, -nogpulib).
 *
 * One wave32 per query head (wg_x = 32, grid_x = n_heads * 32).
 * Supports head_dim = 32, 64, 96, 128 (up to 4 floats/lane in VGPRs).
 * Uses hardware ds_bpermute for wave32 dot-product reductions and v_exp_f32.
 */
static inline float wave32_sum(float v) {
    unsigned int lane = __builtin_amdgcn_workitem_id_x() & 31u;
    for (unsigned int off = 16u; off > 0u; off >>= 1u) {
        int other = __builtin_amdgcn_ds_bpermute((int)((lane ^ off) * 4u), as_int(v));
        v += as_float(other);
    }
    return v;
}

kernel void gqa_attn_f32(global const float *restrict q,
                         global const float *restrict k_cache,
                         global const float *restrict v_cache,
                         global float *restrict out,
                         unsigned int n_heads,
                         unsigned int n_kv_heads,
                         unsigned int head_dim,
                         unsigned int seq_len,
                         float inv_sqrt_d) {
    unsigned int qh   = __builtin_amdgcn_workgroup_id_x();
    unsigned int lane = __builtin_amdgcn_workitem_id_x();
    if (qh >= n_heads || lane >= 32u) return;

    unsigned int gqa_ratio = n_heads / n_kv_heads;
    unsigned int kvh       = qh / gqa_ratio;
    unsigned int elems     = head_dim >> 5; /* head_dim / 32 (1..4) */

    global const float *qp = q + (unsigned long)qh * head_dim;
    float qv[4]  = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (unsigned int j = 0; j < elems; j++) {
        qv[j] = qp[j * 32u + lane];
    }

    unsigned long kv_stride = (unsigned long)n_kv_heads * head_dim;
    unsigned long kv_off    = (unsigned long)kvh * head_dim;

    float m = -1e30f;
    float l = 0.0f;
    const float LOG2E = 1.4426950408889634f;

    for (unsigned int t = 0; t < seq_len; t++) {
        global const float *kp = k_cache + (unsigned long)t * kv_stride + kv_off;
        global const float *vp = v_cache + (unsigned long)t * kv_stride + kv_off;

        float dot = 0.0f;
        for (unsigned int j = 0; j < elems; j++) {
            dot = fma(qv[j], kp[j * 32u + lane], dot);
        }
        float score = wave32_sum(dot) * inv_sqrt_d;

        float m_new = (score > m) ? score : m;
        float alpha = __builtin_amdgcn_exp2f((m - m_new) * LOG2E);
        float p     = __builtin_amdgcn_exp2f((score - m_new) * LOG2E);
        l = fma(l, alpha, p);
        for (unsigned int j = 0; j < elems; j++) {
            acc[j] = fma(acc[j], alpha, p * vp[j * 32u + lane]);
        }
        m = m_new;
    }

    float inv_l = 1.0f / l;
    global float *op = out + (unsigned long)qh * head_dim;
    for (unsigned int j = 0; j < elems; j++) {
        op[j * 32u + lane] = acc[j] * inv_l;
    }
}
