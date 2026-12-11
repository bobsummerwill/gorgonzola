/*
 * Gorgonzola native RDNA 3.5 (gfx1151, -nogpulib) kernels for Qwen4-35B-A3B.
 * Zero ROCm/HIP/Vulkan runtime dependencies.
 */

static __attribute__((always_inline)) float fast_exp(float x) {
    return __builtin_amdgcn_exp2f(x * 1.4426950408889634f);
}

static __attribute__((always_inline)) float fast_sigmoid(float x) {
    return 1.0f / (1.0f + fast_exp(-x));
}

static __attribute__((always_inline)) float fast_silu(float x) {
    return x / (1.0f + fast_exp(-x));
}

static __attribute__((always_inline)) float fast_softplus(float x) {
    return (x > 20.0f) ? x : (__builtin_amdgcn_logf(1.0f + fast_exp(x)) * 0.6931471805599453f);
}

static __attribute__((always_inline)) float fp16_to_f32(unsigned short h) {
    unsigned int sign = ((unsigned int)(h & 0x8000u)) << 16;
    unsigned int exp  = (h >> 10) & 0x1Fu;
    unsigned int mant = h & 0x03FFu;
    unsigned int bits;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            exp = 113u;
            while ((mant & 0x0400u) == 0u) { mant <<= 1; exp--; }
            mant &= 0x03FFu;
            bits = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    return as_float(bits);
}

static __attribute__((always_inline)) float wave32_sum(float v) {
    unsigned int lane = __builtin_amdgcn_workitem_id_x() & 31u;
    for (unsigned int off = 16u; off > 0u; off >>= 1u) {
        int other = __builtin_amdgcn_ds_bpermute((int)((lane ^ off) * 4u), as_int(v));
        v += as_float(other);
    }
    return v;
}

static __attribute__((always_inline)) float wave16_sum(float v) {
    unsigned int lane = __builtin_amdgcn_workitem_id_x() & 31u;
    for (unsigned int off = 8u; off > 0u; off >>= 1u) {
        int other = __builtin_amdgcn_ds_bpermute((int)((lane ^ off) * 4u), as_int(v));
        v += as_float(other);
    }
    return v;
}

static __attribute__((always_inline)) float wave8_sum(float v) {
    unsigned int lane = __builtin_amdgcn_workitem_id_x() & 31u;
    for (unsigned int off = 4u; off > 0u; off >>= 1u) {
        int other = __builtin_amdgcn_ds_bpermute((int)((lane ^ off) * 4u), as_int(v));
        v += as_float(other);
    }
    return v;
}

static __attribute__((always_inline)) float wave32_max(float v) {
    unsigned int lane = __builtin_amdgcn_workitem_id_x() & 31u;
    for (unsigned int off = 16u; off > 0u; off >>= 1u) {
        float other = as_float(__builtin_amdgcn_ds_bpermute((int)((lane ^ off) * 4u), as_int(v)));
        v = (other > v) ? other : v;
    }
    return v;
}

static __attribute__((always_inline)) float dot_u32_s4(unsigned int w, float4 x0, float4 x1) {
    float acc = (float)(int)__builtin_amdgcn_sbfe(w,  0u, 4u) * x0.x;
    acc = fma((float)(int)__builtin_amdgcn_sbfe(w,  4u, 4u), x0.y, acc);
    acc = fma((float)(int)__builtin_amdgcn_sbfe(w,  8u, 4u), x0.z, acc);
    acc = fma((float)(int)__builtin_amdgcn_sbfe(w, 12u, 4u), x0.w, acc);
    acc = fma((float)(int)__builtin_amdgcn_sbfe(w, 16u, 4u), x1.x, acc);
    acc = fma((float)(int)__builtin_amdgcn_sbfe(w, 20u, 4u), x1.y, acc);
    acc = fma((float)(int)__builtin_amdgcn_sbfe(w, 24u, 4u), x1.z, acc);
    acc = fma((float)(int)__builtin_amdgcn_sbfe(w, 28u, 4u), x1.w, acc);
    return acc;
}

static __attribute__((always_inline)) float dot_u32_u4(unsigned int w, float4 x0, float4 x1) {
    float acc = (float)__builtin_amdgcn_ubfe(w,  0u, 4u) * x0.x;
    acc = fma((float)__builtin_amdgcn_ubfe(w,  4u, 4u), x0.y, acc);
    acc = fma((float)__builtin_amdgcn_ubfe(w,  8u, 4u), x0.z, acc);
    acc = fma((float)__builtin_amdgcn_ubfe(w, 12u, 4u), x0.w, acc);
    acc = fma((float)__builtin_amdgcn_ubfe(w, 16u, 4u), x1.x, acc);
    acc = fma((float)__builtin_amdgcn_ubfe(w, 20u, 4u), x1.y, acc);
    acc = fma((float)__builtin_amdgcn_ubfe(w, 24u, 4u), x1.z, acc);
    acc = fma((float)__builtin_amdgcn_ubfe(w, 28u, 4u), x1.w, acc);
    return acc;
}

static __attribute__((always_inline)) float sum_f4(float4 v) {
    return (v.x + v.y) + (v.z + v.w);
}

/* 1. Scaled Q4_G32 GEMV (K multiple of 1024, 4 rows/WG, wg_x=128) */
kernel void gemv_q4_scaled(global const unsigned char *restrict w_q4,
                           global const float4 *restrict x,
                           global float *restrict y,
                           unsigned int M,
                           unsigned int K,
                           float scale_out) {
    unsigned int tid     = __builtin_amdgcn_workitem_id_x();
    unsigned int wave_id = tid >> 5;
    unsigned int lane    = tid & 31u;
    unsigned int row     = __builtin_amdgcn_workgroup_id_x() * 4u + wave_id;
    if (row >= M) return;

    unsigned int n_sb = K >> 10;
    global const unsigned char *rp = w_q4 + (unsigned long)row * (unsigned long)n_sb * 640ul;

    float acc = 0.0f;
    for (unsigned int sb = 0; sb < n_sb; sb++) {
        global const unsigned char *sbp = rp + (unsigned long)sb * 640ul;
        float s = ((global const float *)sbp)[lane];
        uint4 q = ((global const uint4 *)(sbp + 128u))[lane];
        global const float4 *xp = x + (unsigned long)sb * 256ul + (unsigned long)lane * 8ul;
        float d = dot_u32_s4(q.x, xp[0], xp[1])
                + dot_u32_s4(q.y, xp[2], xp[3])
                + dot_u32_s4(q.z, xp[4], xp[5])
                + dot_u32_s4(q.w, xp[6], xp[7]);
        acc = fma(d, s, acc);
    }
    float total = wave32_sum(acc);
    if (lane == 0u) y[row] = total * scale_out;
}

/* 2. Q4_G32 GEMV for K=256 (L=8 lanes/row, 4 rows/wave32, 16 rows/WG, wg_x=128) */
kernel void gemv_q4_k256(global const unsigned char *restrict w_q4,
                         global const float4 *restrict x,
                         global float *restrict y,
                         unsigned int M) {
    unsigned int tid   = __builtin_amdgcn_workitem_id_x();
    unsigned int sub   = tid >> 3;   /* 0..15 */
    unsigned int lane8 = tid & 7u;   /* 0..7 */
    unsigned int row   = __builtin_amdgcn_workgroup_id_x() * 16u + sub;
    if (row >= M) return;

    global const unsigned char *rp = w_q4 + (unsigned long)row * 160ul;
    float s = ((global const float *)rp)[lane8];
    uint4 q = ((global const uint4 *)(rp + 32u))[lane8];
    global const float4 *xp = x + (unsigned long)lane8 * 8ul;
    float d = dot_u32_s4(q.x, xp[0], xp[1])
            + dot_u32_s4(q.y, xp[2], xp[3])
            + dot_u32_s4(q.z, xp[4], xp[5])
            + dot_u32_s4(q.w, xp[6], xp[7]);
    float total = wave8_sum(d * s);
    if (lane8 == 0u) y[row] = total;
}

/* 2b. Q4_G32 GEMV for K=512 (L=16 lanes/row, 2 rows/wave32, 8 rows/WG, wg_x=128) */
kernel void gemv_q4_k512(global const unsigned char *restrict w_q4,
                         global const float4 *restrict x,
                         global float *restrict y,
                         unsigned int M) {
    unsigned int tid    = __builtin_amdgcn_workitem_id_x();
    unsigned int sub    = tid >> 4;   /* 0..7 */
    unsigned int lane16 = tid & 15u;  /* 0..15 */
    unsigned int row    = __builtin_amdgcn_workgroup_id_x() * 8u + sub;
    if (row >= M) return;

    global const unsigned char *rp = w_q4 + (unsigned long)row * 320ul;
    float s = ((global const float *)rp)[lane16];
    uint4 q = ((global const uint4 *)(rp + 64u))[lane16];
    global const float4 *xp = x + (unsigned long)lane16 * 8ul;
    float d = dot_u32_s4(q.x, xp[0], xp[1])
            + dot_u32_s4(q.y, xp[2], xp[3])
            + dot_u32_s4(q.z, xp[4], xp[5])
            + dot_u32_s4(q.w, xp[6], xp[7]);
    float total = wave16_sum(d * s);
    if (lane16 == 0u) y[row] = total;
}

/* 3. Scaled Q4A_G32 (Q4_1 asymmetric) GEMV (K multiple of 1024, 4 rows/WG, wg_x=128) */
kernel void gemv_q4a_scaled(global const unsigned char *restrict w_q4a,
                            global const float4 *restrict x,
                            global float *restrict y,
                            unsigned int M,
                            unsigned int K,
                            float scale_out) {
    unsigned int tid     = __builtin_amdgcn_workitem_id_x();
    unsigned int wave_id = tid >> 5;
    unsigned int lane    = tid & 31u;
    unsigned int row     = __builtin_amdgcn_workgroup_id_x() * 4u + wave_id;
    if (row >= M) return;

    unsigned int n_sb = K >> 10;
    global const unsigned char *rp = w_q4a + (unsigned long)row * (unsigned long)n_sb * 768ul;

    float acc = 0.0f;
    for (unsigned int sb = 0; sb < n_sb; sb++) {
        global const unsigned char *sbp = rp + (unsigned long)sb * 768ul;
        float s = ((global const float *)sbp)[lane];
        float m = ((global const float *)(sbp + 128u))[lane];
        uint4 q = ((global const uint4 *)(sbp + 256u))[lane];
        global const float4 *xp = x + (unsigned long)sb * 256ul + (unsigned long)lane * 8ul;
        float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        float4 x4 = xp[4], x5 = xp[5], x6 = xp[6], x7 = xp[7];
        float d = dot_u32_u4(q.x, x0, x1) + dot_u32_u4(q.y, x2, x3)
                + dot_u32_u4(q.z, x4, x5) + dot_u32_u4(q.w, x6, x7);
        float xs = sum_f4(x0) + sum_f4(x1) + sum_f4(x2) + sum_f4(x3)
                 + sum_f4(x4) + sum_f4(x5) + sum_f4(x6) + sum_f4(x7);
        acc = fma(d, s, fma(xs, m, acc));
    }
    float total = wave32_sum(acc);
    if (lane == 0u) y[row] = total * scale_out;
}

/* 4. Q4A_G32 (Q4_1) GEMV for K=512 (L=16 lanes/row, 2 rows/wave32, 8 rows/WG, wg_x=128) */
kernel void gemv_q4a_k512(global const unsigned char *restrict w_q4a,
                          global const float4 *restrict x,
                          global float *restrict y,
                          unsigned int M) {
    unsigned int tid    = __builtin_amdgcn_workitem_id_x();
    unsigned int sub    = tid >> 4;   /* 0..7 */
    unsigned int lane16 = tid & 15u;  /* 0..15 */
    unsigned int row    = __builtin_amdgcn_workgroup_id_x() * 8u + sub;
    if (row >= M) return;

    global const unsigned char *rp = w_q4a + (unsigned long)row * 384ul;
    float s = ((global const float *)rp)[lane16];
    float m = ((global const float *)(rp + 64u))[lane16];
    uint4 q = ((global const uint4 *)(rp + 128u))[lane16];
    global const float4 *xp = x + (unsigned long)lane16 * 8ul;
    float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
    float4 x4 = xp[4], x5 = xp[5], x6 = xp[6], x7 = xp[7];
    float d = dot_u32_u4(q.x, x0, x1) + dot_u32_u4(q.y, x2, x3)
            + dot_u32_u4(q.z, x4, x5) + dot_u32_u4(q.w, x6, x7);
    float xs = sum_f4(x0) + sum_f4(x1) + sum_f4(x2) + sum_f4(x3)
             + sum_f4(x4) + sum_f4(x5) + sum_f4(x6) + sum_f4(x7);
    float total = wave16_sum(fma(d, s, xs * m));
    if (lane16 == 0u) y[row] = total;
}

/* 5. F32 GEMV (K multiple of 128, 4 rows/WG, wg_x=128) */
kernel void gemv_f32(global const float4 *restrict w,
                     global const float4 *restrict x,
                     global float *restrict y,
                     unsigned int M,
                     unsigned int K) {
    unsigned int tid     = __builtin_amdgcn_workitem_id_x();
    unsigned int wave_id = tid >> 5;
    unsigned int lane    = tid & 31u;
    unsigned int row     = __builtin_amdgcn_workgroup_id_x() * 4u + wave_id;
    if (row >= M) return;

    unsigned int k4 = K >> 2;
    global const float4 *wr = w + (unsigned long)row * k4;
    float acc = 0.0f;
    for (unsigned int i = lane; i < k4; i += 32u) {
        float4 wv = wr[i];
        float4 xv = x[i];
        acc = fma(wv.x, xv.x, acc);
        acc = fma(wv.y, xv.y, acc);
        acc = fma(wv.z, xv.z, acc);
        acc = fma(wv.w, xv.w, acc);
    }
    float total = wave32_sum(acc);
    if (lane == 0u) y[row] = total;
}

/* 6. Exact GGUF Q6_K GEMV (K multiple of 256, 4 rows/WG, wg_x=128) for LM head */
kernel void gemv_q6k(global const unsigned char *restrict w_q6k,
                     global const float *restrict x,
                     global float *restrict y,
                     unsigned int M,
                     unsigned int K) {
    unsigned int tid     = __builtin_amdgcn_workitem_id_x();
    unsigned int wave_id = tid >> 5;
    unsigned int l       = tid & 31u;
    unsigned int row     = __builtin_amdgcn_workgroup_id_x() * 4u + wave_id;
    if (row >= M) return;

    unsigned int nb = K >> 8; /* K / 256 */
    global const unsigned char *rp = w_q6k + (unsigned long)row * (unsigned long)nb * 210ul;
    unsigned int is = l >> 4; /* 0 or 1 */

    float acc = 0.0f;
    for (unsigned int b = 0; b < nb; b++) {
        global const unsigned char *blk = rp + (unsigned long)b * 210ul;
        unsigned short dh = (unsigned short)blk[208] | ((unsigned short)blk[209] << 8);
        float d = fp16_to_f32(dh);
        global const signed char *sc = (global const signed char *)(blk + 192);
        global const float *xb = x + (unsigned long)b * 256ul;

        /* Half 0 (0..127) */
        {
            unsigned char ql0 = blk[l];
            unsigned char ql1 = blk[l + 32u];
            unsigned char qh0 = blk[128u + l];
            int q1 = (int)((ql0 & 0xFu) | (((qh0 >> 0) & 3u) << 4)) - 32;
            int q2 = (int)((ql1 & 0xFu) | (((qh0 >> 2) & 3u) << 4)) - 32;
            int q3 = (int)((ql0 >>  4u) | (((qh0 >> 4) & 3u) << 4)) - 32;
            int q4 = (int)((ql1 >>  4u) | (((qh0 >> 6) & 3u) << 4)) - 32;
            float s0 = (float)sc[is + 0u] * (float)q1 * xb[l +  0u]
                     + (float)sc[is + 2u] * (float)q2 * xb[l + 32u]
                     + (float)sc[is + 4u] * (float)q3 * xb[l + 64u]
                     + (float)sc[is + 6u] * (float)q4 * xb[l + 96u];
            acc = fma(d, s0, acc);
        }
        /* Half 1 (128..255) */
        {
            unsigned char ql0 = blk[64u + l];
            unsigned char ql1 = blk[96u + l];
            unsigned char qh0 = blk[160u + l];
            int q1 = (int)((ql0 & 0xFu) | (((qh0 >> 0) & 3u) << 4)) - 32;
            int q2 = (int)((ql1 & 0xFu) | (((qh0 >> 2) & 3u) << 4)) - 32;
            int q3 = (int)((ql0 >>  4u) | (((qh0 >> 4) & 3u) << 4)) - 32;
            int q4 = (int)((ql1 >>  4u) | (((qh0 >> 6) & 3u) << 4)) - 32;
            float s1 = (float)sc[8u + is + 0u] * (float)q1 * xb[128u + l +  0u]
                     + (float)sc[8u + is + 2u] * (float)q2 * xb[128u + l + 32u]
                     + (float)sc[8u + is + 4u] * (float)q3 * xb[128u + l + 64u]
                     + (float)sc[8u + is + 6u] * (float)q4 * xb[128u + l + 96u];
            acc = fma(d, s1, acc);
        }
    }
    float total = wave32_sum(acc);
    if (l == 0u) y[row] = total;
}

/* 7. MoE Router Softmax + Top-K + Renorm + Shared Expert Sigmoid Gate (1 WG, wg_x=32) */
kernel void moe_topk_softmax(global const float *restrict router_logits,
                             global const float *restrict sh_logit,
                             global unsigned int *restrict exp_ids,
                             global float *restrict exp_weights,
                             global float *restrict sh_gate_out,
                             unsigned int n_exp,
                             unsigned int top_k) {
    unsigned int lane = __builtin_amdgcn_workitem_id_x() & 31u;
    local float probs[256];

    /* Max for numerical stability */
    float lmax = -1e30f;
    for (unsigned int i = lane; i < n_exp; i += 32u) {
        float v = router_logits[i];
        if (v > lmax) lmax = v;
    }
    float gmax = wave32_max(lmax);

    /* Exp & sum */
    float lsum = 0.0f;
    for (unsigned int i = lane; i < n_exp; i += 32u) {
        float e = fast_exp(router_logits[i] - gmax);
        probs[i] = e;
        lsum += e;
    }
    float inv_sum = 1.0f / wave32_sum(lsum);
    for (unsigned int i = lane; i < n_exp; i += 32u) {
        probs[i] *= inv_sum;
    }
    __builtin_amdgcn_fence(__ATOMIC_ACQ_REL, "workgroup");
    __builtin_amdgcn_s_barrier();

    /* Top-K selection on lane 0 (n_exp=256, top_k=8 -> ~2000 comparisons = <2 us) */
    if (lane == 0u) {
        float wsum = 0.0f;
        for (unsigned int k = 0; k < top_k; k++) {
            float best_v = -1.0f;
            unsigned int best_i = 0u;
            for (unsigned int i = 0; i < n_exp; i++) {
                float p = probs[i];
                if (p > best_v) { best_v = p; best_i = i; }
            }
            exp_ids[k] = best_i;
            exp_weights[k] = best_v;
            wsum += best_v;
            probs[best_i] = -2.0f;
        }
        float inv_w = (wsum > 0.0f) ? (1.0f / wsum) : 1.0f;
        for (unsigned int k = 0; k < top_k; k++) {
            exp_weights[k] *= inv_w;
        }
        sh_gate_out[0] = fast_sigmoid(sh_logit[0]);
    }
}

/* 8. FUSED 8-Expert MoE Gate + Up + SwiGLU (Q4_G32, K=2048, F=512)
 * Grid: grid_x = ((F+3)/4)*128, grid_y = top_k (8), wg_x = 128 */
kernel void moe_gate_up_swiglu_q4(global const unsigned char *restrict w_gate_exps,
                                  global const unsigned char *restrict w_up_exps,
                                  global const float4 *restrict x,
                                  global const unsigned int *restrict exp_ids,
                                  global float *restrict act_out,
                                  unsigned int F,
                                  unsigned int K) {
    unsigned int tid     = __builtin_amdgcn_workitem_id_x();
    unsigned int wave_id = tid >> 5;
    unsigned int lane    = tid & 31u;
    unsigned int row     = __builtin_amdgcn_workgroup_id_x() * 4u + wave_id;
    unsigned int k_idx   = __builtin_amdgcn_workgroup_id_y();
    if (row >= F) return;

    unsigned int e = exp_ids[k_idx];
    unsigned int n_sb = K >> 10;
    unsigned long row_bytes = (unsigned long)n_sb * 640ul;
    unsigned long exp_bytes = (unsigned long)F * row_bytes;
    global const unsigned char *rg = w_gate_exps + (unsigned long)e * exp_bytes + (unsigned long)row * row_bytes;
    global const unsigned char *ru = w_up_exps   + (unsigned long)e * exp_bytes + (unsigned long)row * row_bytes;

    float ag = 0.0f, au = 0.0f;
    for (unsigned int sb = 0; sb < n_sb; sb++) {
        global const float4 *xp = x + (unsigned long)sb * 256ul + (unsigned long)lane * 8ul;
        float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        float4 x4 = xp[4], x5 = xp[5], x6 = xp[6], x7 = xp[7];

        global const unsigned char *sbg = rg + (unsigned long)sb * 640ul;
        float sg = ((global const float *)sbg)[lane];
        uint4 qg = ((global const uint4 *)(sbg + 128u))[lane];
        float dg = dot_u32_s4(qg.x, x0, x1) + dot_u32_s4(qg.y, x2, x3)
                 + dot_u32_s4(qg.z, x4, x5) + dot_u32_s4(qg.w, x6, x7);
        ag = fma(dg, sg, ag);

        global const unsigned char *sbu = ru + (unsigned long)sb * 640ul;
        float su = ((global const float *)sbu)[lane];
        uint4 qu = ((global const uint4 *)(sbu + 128u))[lane];
        float du = dot_u32_s4(qu.x, x0, x1) + dot_u32_s4(qu.y, x2, x3)
                 + dot_u32_s4(qu.z, x4, x5) + dot_u32_s4(qu.w, x6, x7);
        au = fma(du, su, au);
    }
    float tg = wave32_sum(ag);
    float tu = wave32_sum(au);
    if (lane == 0u) {
        act_out[(unsigned long)k_idx * F + row] = fast_silu(tg) * tu;
    }
}

/* 9. FUSED 8-Expert MoE Down (Q4A_G32, K=512) + Weighted Reduce + Shared Expert Add
 * Grid: grid_x = ((D+7)/8)*128, wg_x = 128 (2 rows/wave32, 8 rows/WG) */
kernel void moe_down_reduce_q4a(global const unsigned char *restrict w_down_exps,
                                global const float4 *restrict act_exps,
                                global const unsigned int *restrict exp_ids,
                                global const float *restrict exp_weights,
                                global const float *restrict sh_down,
                                global const float *restrict sh_gate,
                                global float *restrict out,
                                unsigned int D,
                                unsigned int F,
                                unsigned int top_k) {
    unsigned int tid    = __builtin_amdgcn_workitem_id_x();
    unsigned int sub    = tid >> 4;   /* 0..7 */
    unsigned int lane16 = tid & 15u;  /* 0..15 */
    unsigned int row    = __builtin_amdgcn_workgroup_id_x() * 8u + sub;
    if (row >= D) return;

    /* F=512 -> 384 bytes/row */
    unsigned long exp_bytes = (unsigned long)D * 384ul;
    float total = 0.0f;
    for (unsigned int k = 0; k < top_k; k++) {
        unsigned int e = exp_ids[k];
        float ew = exp_weights[k];
        global const unsigned char *rp = w_down_exps + (unsigned long)e * exp_bytes + (unsigned long)row * 384ul;
        float s = ((global const float *)rp)[lane16];
        float m = ((global const float *)(rp + 64u))[lane16];
        uint4 q = ((global const uint4 *)(rp + 128u))[lane16];
        global const float4 *xp = act_exps + (unsigned long)k * (F >> 2) + (unsigned long)lane16 * 8ul;
        float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        float4 x4 = xp[4], x5 = xp[5], x6 = xp[6], x7 = xp[7];
        float d = dot_u32_u4(q.x, x0, x1) + dot_u32_u4(q.y, x2, x3)
                + dot_u32_u4(q.z, x4, x5) + dot_u32_u4(q.w, x6, x7);
        float xs = sum_f4(x0) + sum_f4(x1) + sum_f4(x2) + sum_f4(x3)
                 + sum_f4(x4) + sum_f4(x5) + sum_f4(x6) + sum_f4(x7);
        float dot = wave16_sum(fma(d, s, xs * m));
        total = fma(ew, dot, total);
    }
    if (lane16 == 0u) {
        out[row] = fma(sh_gate[0], sh_down[row], total);
    }
}

/* 9b. FUSED 8-Expert MoE Down (Q4_G32, K=512) + Weighted Reduce + Shared Expert Add
 * Grid: grid_x = ((D+7)/8)*128, wg_x = 128 (2 rows/wave32, 8 rows/WG) */
kernel void moe_down_reduce_q4(global const unsigned char *restrict w_down_exps,
                               global const float4 *restrict act_exps,
                               global const unsigned int *restrict exp_ids,
                               global const float *restrict exp_weights,
                               global const float *restrict sh_down,
                               global const float *restrict sh_gate,
                               global float *restrict out,
                               unsigned int D,
                               unsigned int F,
                               unsigned int top_k) {
    unsigned int tid    = __builtin_amdgcn_workitem_id_x();
    unsigned int sub    = tid >> 4;   /* 0..7 */
    unsigned int lane16 = tid & 15u;  /* 0..15 */
    unsigned int row    = __builtin_amdgcn_workgroup_id_x() * 8u + sub;
    if (row >= D) return;

    /* F=512 -> 320 bytes/row */
    unsigned long exp_bytes = (unsigned long)D * 320ul;
    float total = 0.0f;
    for (unsigned int k = 0; k < top_k; k++) {
        unsigned int e = exp_ids[k];
        float ew = exp_weights[k];
        global const unsigned char *rp = w_down_exps + (unsigned long)e * exp_bytes + (unsigned long)row * 320ul;
        float s = ((global const float *)rp)[lane16];
        uint4 q = ((global const uint4 *)(rp + 64u))[lane16];
        global const float4 *xp = act_exps + (unsigned long)k * (F >> 2) + (unsigned long)lane16 * 8ul;
        float d = dot_u32_s4(q.x, xp[0], xp[1])
                + dot_u32_s4(q.y, xp[2], xp[3])
                + dot_u32_s4(q.z, xp[4], xp[5])
                + dot_u32_s4(q.w, xp[6], xp[7]);
        float dot = wave16_sum(d * s);
        total = fma(ew, dot, total);
    }
    if (lane16 == 0u) {
        out[row] = fma(sh_gate[0], sh_down[row], total);
    }
}

/* 10. Hyper-Connection 4-stream grouped RMSNorm (grid_x = 4*32, wg_x = 32) */
kernel void hc_rmsnorm_4(global const float *restrict x,
                         global const float *restrict weight,
                         global float *restrict out,
                         unsigned int D,
                         float eps) {
    unsigned int c    = __builtin_amdgcn_workgroup_id_x();
    unsigned int lane = __builtin_amdgcn_workitem_id_x();
    global const float *xc = x      + (unsigned long)c * D;
    global const float *wc = weight + (unsigned long)c * D;
    global float       *yc = out    + (unsigned long)c * D;

    float ss = 0.0f;
    for (unsigned int i = lane; i < D; i += 32u) {
        float v = xc[i];
        ss = fma(v, v, ss);
    }
    ss = wave32_sum(ss);
    float inv_rms = __builtin_amdgcn_rsqf(ss / (float)D + eps);
    for (unsigned int i = lane; i < D; i += 32u) {
        yc[i] = xc[i] * inv_rms * wc[i];
    }
}

/* 11. In-place SiLU on low-rank HC vector (grid_x = N, wg_x = 256) */
kernel void silu_inplace(global float *restrict x, unsigned int N) {
    unsigned int idx = __builtin_amdgcn_workgroup_id_x() * 256u + __builtin_amdgcn_workitem_id_x();
    if (idx < N) x[idx] = fast_silu(x[idx]);
}

/* 12. HC pre-gate + mean over 4 streams (grid_x = D, wg_x = 256) */
kernel void hc_pre_gate_mean(global const float *restrict xn,
                             global const float *restrict gate,
                             global float *restrict mixed,
                             unsigned int D) {
    unsigned int i = __builtin_amdgcn_workgroup_id_x() * 256u + __builtin_amdgcn_workitem_id_x();
    if (i >= D) return;
    float acc = 0.0f;
    for (unsigned int c = 0; c < 4u; c++) {
        unsigned int off = c * D + i;
        acc = fma(xn[off], fast_sigmoid(gate[off]), acc);
    }
    mixed[i] = acc * 0.25f;
}

/* 13. HC post-combine: res_hc[c][i] += block_out[i] * (2 * sigmoid(inject[c])) (grid_x = 4*D, wg_x = 256) */
kernel void hc_post_combine(global float *restrict res_hc,
                            global const float *restrict block_out,
                            global const float *restrict inject,
                            unsigned int D) {
    unsigned int idx = __builtin_amdgcn_workgroup_id_x() * 256u + __builtin_amdgcn_workitem_id_x();
    if (idx >= 4u * D) return;
    unsigned int c = idx / D;
    unsigned int i = idx - c * D;
    float w = 2.0f * fast_sigmoid(inject[c]);
    res_hc[idx] = fma(block_out[i], w, res_hc[idx]);
}

/* 14a. GDN causal depthwise conv1d (kern=4) + state update + SiLU (grid_x = 8192, wg_x = 256) */
kernel void gdn_conv_silu(global const float *restrict qkv_in,
                          global float *restrict conv_state,
                          global const float *restrict conv_w,
                          global float *restrict conv_out,
                          unsigned int C) {
    unsigned int ch = __builtin_amdgcn_workgroup_id_x() * 256u + __builtin_amdgcn_workitem_id_x();
    if (ch >= C) return;
    global float *st = conv_state + (unsigned long)ch * 3ul;
    global const float *w = conv_w + (unsigned long)ch * 4ul;
    float h0 = st[0], h1 = st[1], h2 = st[2];
    float x  = qkv_in[ch];
    float y  = fma(w[0], h0, fma(w[1], h1, fma(w[2], h2, w[3] * x)));
    st[0] = h1; st[1] = h2; st[2] = x;
    conv_out[ch] = fast_silu(y);
}

/* 14b. GDN L2-norm per head on Q (16x128) and K (16x128) in-place (grid_x = 32*32, wg_x = 32) */
kernel void gdn_l2_norm(global float *restrict qk,
                        unsigned int head_dim,
                        float eps) {
    unsigned int h    = __builtin_amdgcn_workgroup_id_x();
    unsigned int lane = __builtin_amdgcn_workitem_id_x();
    global float *xh  = qk + (unsigned long)h * head_dim;
    float ss = 0.0f;
    for (unsigned int i = lane; i < head_dim; i += 32u) {
        float v = xh[i];
        ss = fma(v, v, ss);
    }
    ss = wave32_sum(ss);
    float inv_l2 = __builtin_amdgcn_rsqf(ss + eps);
    for (unsigned int i = lane; i < head_dim; i += 32u) {
        xh[i] *= inv_l2;
    }
}

/* 14c. GDN beta = sigmoid(ba[0..31]), g = softplus(ba[32..63] + dt) * ssm_a (1 WG, wg_x=32) */
kernel void gdn_beta_gate(global const float *restrict ba,
                          global const float *restrict ssm_dt,
                          global const float *restrict ssm_a,
                          global float *restrict beta_out,
                          global float *restrict g_out,
                          unsigned int n_v_heads) {
    unsigned int h = __builtin_amdgcn_workitem_id_x();
    if (h >= n_v_heads) return;
    beta_out[h] = fast_sigmoid(ba[h]);
    g_out[h]    = fast_softplus(ba[n_v_heads + h] + ssm_dt[h]) * ssm_a[h];
}

/* 15. Gated DeltaNet recurrence (32 V-heads x 128 rows = 4096 rows, 4 rows/WG, wg_x=128) */
kernel void gdn_recurrence(global const float4 *restrict q,
                           global const float4 *restrict k,
                           global const float *restrict v,
                           global const float *restrict beta,
                           global const float *restrict g,
                           global float4 *restrict state,
                           global float *restrict out,
                           unsigned int n_k_heads,
                           unsigned int n_v_heads) {
    unsigned int tid     = __builtin_amdgcn_workitem_id_x();
    unsigned int wave_id = tid >> 5;
    unsigned int lane    = tid & 31u;
    unsigned int grow    = __builtin_amdgcn_workgroup_id_x() * 4u + wave_id;
    unsigned int h       = grow >> 7;     /* 0..31 */
    unsigned int j       = grow & 127u;   /* 0..127 */
    if (h >= n_v_heads) return;

    unsigned int kh = h % n_k_heads; /* 0..15 */
    float decay = fast_exp(g[h]);
    float bval  = beta[h];
    float vj    = v[(unsigned long)h * 128ul + j];

    /* State row j of head h: 128 floats = 32 float4s (1 float4 per lane) */
    global float4 *s_ptr = state + ((unsigned long)h * 128ul + j) * 32ul;
    float4 sv = s_ptr[lane] * decay;
    float4 kv = k[(unsigned long)kh * 32ul + lane];
    float4 qv = q[(unsigned long)kh * 32ul + lane];

    float pk = fma(sv.x, kv.x, fma(sv.y, kv.y, fma(sv.z, kv.z, sv.w * kv.w)));
    float pred = wave32_sum(pk);
    float delta = (vj - pred) * bval;

    sv = fma((float4)(delta), kv, sv);
    s_ptr[lane] = sv;

    float pq = fma(sv.x, qv.x, fma(sv.y, qv.y, fma(sv.z, qv.z, sv.w * qv.w)));
    float o  = wave32_sum(pq) * 0.08838834764831844f; /* 1 / sqrt(128) */
    if (lane == 0u) {
        out[(unsigned long)h * 128ul + j] = o;
    }
}

/* 16. GDN per-head gated RMSNorm: rmsnorm(out[h], ssm_norm) * sigmoid(z[h]) (grid_x=32*32, wg_x=32) */
kernel void gdn_gated_rmsnorm(global const float *restrict attn_out,
                              global const float *restrict z,
                              global const float *restrict ssm_norm,
                              global float *restrict final_out,
                              unsigned int head_dim,
                              float eps) {
    unsigned int h    = __builtin_amdgcn_workgroup_id_x();
    unsigned int lane = __builtin_amdgcn_workitem_id_x();
    global const float *oh = attn_out  + (unsigned long)h * head_dim;
    global const float *zh = z         + (unsigned long)h * head_dim;
    global float       *yh = final_out + (unsigned long)h * head_dim;

    float ss = 0.0f;
    for (unsigned int i = lane; i < head_dim; i += 32u) {
        float v = oh[i];
        ss = fma(v, v, ss);
    }
    ss = wave32_sum(ss);
    float inv_rms = __builtin_amdgcn_rsqf(ss / (float)head_dim + eps);
    for (unsigned int i = lane; i < head_dim; i += 32u) {
        yh[i] = oh[i] * inv_rms * ssm_norm[i] * fast_sigmoid(zh[i]);
    }
}

/* 17. Full-Attention QSA Q/K per-head RMSNorm + partial NeoX IMRoPE (n_rot=64) + KV cache write
 * Grid: grid_x = (n_head + n_kv_head) * 32, wg_x = 32 */
kernel void qsa_qk_norm_rope_kv(global const float *restrict q_full,
                                global const float *restrict k_in,
                                global const float *restrict v_in,
                                global const float *restrict q_norm,
                                global const float *restrict k_norm,
                                global const float *restrict cos_tab,
                                global const float *restrict sin_tab,
                                global float *restrict q_out,
                                global float *restrict gate_out,
                                global float *restrict k_cache,
                                global float *restrict v_cache,
                                unsigned int n_head,
                                unsigned int n_kv_head,
                                unsigned int head_dim,
                                unsigned int n_rot,
                                unsigned int pos) {
    unsigned int wg   = __builtin_amdgcn_workgroup_id_x();
    unsigned int lane = __builtin_amdgcn_workitem_id_x();
    unsigned int half_rot = n_rot >> 1;
    const float eps = 1e-6f;

    if (wg < n_head) {
        unsigned int h = wg;
        global const float *qs = q_full + (unsigned long)h * (head_dim * 2u);
        global const float *gs = qs + head_dim;
        global float *qd = q_out    + (unsigned long)h * head_dim;
        global float *gd = gate_out + (unsigned long)h * head_dim;

        float ss = 0.0f;
        for (unsigned int i = lane; i < head_dim; i += 32u) {
            float v = qs[i];
            ss = fma(v, v, ss);
            gd[i] = gs[i];
        }
        ss = wave32_sum(ss);
        float inv_rms = __builtin_amdgcn_rsqf(ss / (float)head_dim + eps);

        /* NeoX partial RoPE on dims [0..n_rot-1], copy [n_rot..head_dim-1] */
        if (lane < half_rot) {
            float x0 = qs[lane]            * inv_rms * q_norm[lane];
            float x1 = qs[lane + half_rot] * inv_rms * q_norm[lane + half_rot];
            float c  = cos_tab[lane];
            float s  = sin_tab[lane];
            qd[lane]            = x0 * c - x1 * s;
            qd[lane + half_rot] = x0 * s + x1 * c;
        }
        for (unsigned int i = n_rot + lane; i < head_dim; i += 32u) {
            qd[i] = qs[i] * inv_rms * q_norm[i];
        }
    } else {
        unsigned int kvh = wg - n_head;
        if (kvh >= n_kv_head) return;
        global const float *ks = k_in + (unsigned long)kvh * head_dim;
        global const float *vs = v_in + (unsigned long)kvh * head_dim;
        unsigned long kv_off = ((unsigned long)pos * n_kv_head + kvh) * head_dim;
        global float *kd = k_cache + kv_off;
        global float *vd = v_cache + kv_off;

        float ss = 0.0f;
        for (unsigned int i = lane; i < head_dim; i += 32u) {
            float v = ks[i];
            ss = fma(v, v, ss);
            vd[i] = vs[i];
        }
        ss = wave32_sum(ss);
        float inv_rms = __builtin_amdgcn_rsqf(ss / (float)head_dim + eps);

        if (lane < half_rot) {
            float x0 = ks[lane]            * inv_rms * k_norm[lane];
            float x1 = ks[lane + half_rot] * inv_rms * k_norm[lane + half_rot];
            float c  = cos_tab[lane];
            float s  = sin_tab[lane];
            kd[lane]            = x0 * c - x1 * s;
            kd[lane + half_rot] = x0 * s + x1 * c;
        }
        for (unsigned int i = n_rot + lane; i < head_dim; i += 32u) {
            kd[i] = ks[i] * inv_rms * k_norm[i];
        }
    }
}

/* 18. Full-Attention GQA online-softmax (H=16, KVH=2, HD=256) + sigmoid output gate
 * Grid: grid_x = n_head * 32, wg_x = 32 */
kernel void qsa_gqa_attn_gated(global const float *restrict q,
                               global const float *restrict gate,
                               global const float *restrict k_cache,
                               global const float *restrict v_cache,
                               global float *restrict out,
                               unsigned int n_head,
                               unsigned int n_kv_head,
                               unsigned int head_dim,
                               unsigned int seq_len,
                               float inv_sqrt_d) {
    unsigned int h    = __builtin_amdgcn_workgroup_id_x();
    unsigned int lane = __builtin_amdgcn_workitem_id_x();
    if (h >= n_head) return;
    unsigned int kvh = h / (n_head / n_kv_head);
    global const float *qh = q    + (unsigned long)h * head_dim;
    global const float *gh = gate + (unsigned long)h * head_dim;
    global float       *oh = out  + (unsigned long)h * head_dim;

    /* HD=256, wave32 -> 8 floats/lane in registers */
    float qv[8], acc[8];
    #pragma unroll
    for (unsigned int k = 0; k < 8u; k++) {
        qv[k]  = qh[lane + k * 32u];
        acc[k] = 0.0f;
    }

    float m_max = -1e30f;
    float l_sum = 0.0f;
    for (unsigned int t = 0; t < seq_len; t++) {
        unsigned long kv_off = ((unsigned long)t * n_kv_head + kvh) * head_dim;
        global const float *kt = k_cache + kv_off;
        global const float *vt = v_cache + kv_off;

        float dot = 0.0f;
        #pragma unroll
        for (unsigned int k = 0; k < 8u; k++) {
            dot = fma(qv[k], kt[lane + k * 32u], dot);
        }
        float score = wave32_sum(dot) * inv_sqrt_d;
        float m_new = (score > m_max) ? score : m_max;
        float alpha = fast_exp(m_max - m_new);
        float p     = fast_exp(score - m_new);
        l_sum = l_sum * alpha + p;
        #pragma unroll
        for (unsigned int k = 0; k < 8u; k++) {
            acc[k] = fma(p, vt[lane + k * 32u], acc[k] * alpha);
        }
        m_max = m_new;
    }
    float inv_l = 1.0f / l_sum;
    #pragma unroll
    for (unsigned int k = 0; k < 8u; k++) {
        unsigned int idx = lane + k * 32u;
        oh[idx] = (acc[k] * inv_l) * fast_sigmoid(gh[idx]);
    }
}

/* 19a. PLE grouped RMSNorm + signed-sqrt sigmoid gate + norm_conv (grid_x=4*32, wg_x=32) */
kernel void ple_gate_norm(global const float *restrict key,
                          global const float *restrict value,
                          global const float *restrict res_hc,
                          global const float *restrict norm_key,
                          global const float *restrict norm_query,
                          global const float *restrict norm_conv,
                          global float *restrict gated_out,
                          global float *restrict normed_out,
                          unsigned int D,
                          float eps) {
    unsigned int c    = __builtin_amdgcn_workgroup_id_x();
    unsigned int lane = __builtin_amdgcn_workitem_id_x();
    global const float *kc  = key        + (unsigned long)c * D;
    global const float *qc  = res_hc     + (unsigned long)c * D;
    global const float *nkc = norm_key   + (unsigned long)c * D;
    global const float *nqc = norm_query + (unsigned long)c * D;
    global const float *ncc = norm_conv  + (unsigned long)c * D;
    global float       *gc  = gated_out  + (unsigned long)c * D;
    global float       *nc  = normed_out + (unsigned long)c * D;

    float ssk = 0.0f, ssq = 0.0f;
    for (unsigned int i = lane; i < D; i += 32u) {
        float kv = kc[i], qv = qc[i];
        ssk = fma(kv, kv, ssk);
        ssq = fma(qv, qv, ssq);
    }
    float inv_k = __builtin_amdgcn_rsqf(wave32_sum(ssk) / (float)D + eps);
    float inv_q = __builtin_amdgcn_rsqf(wave32_sum(ssq) / (float)D + eps);

    float dot = 0.0f;
    for (unsigned int i = lane; i < D; i += 32u) {
        float kn = kc[i] * inv_k * nkc[i];
        float qn = qc[i] * inv_q * nqc[i];
        dot = fma(kn, qn, dot);
    }
    float s = wave32_sum(dot) * __builtin_amdgcn_rsqf((float)D);
    float abss = (s < 0.0f) ? -s : s;
    if (abss < 1e-6f) abss = 1e-6f;
    float mag = abss * __builtin_amdgcn_rsqf(abss);
    float sgn = (s > 0.0f) ? 1.0f : ((s < 0.0f) ? -1.0f : 0.0f);
    float g = fast_sigmoid(sgn * mag);

    float ssg = 0.0f;
    for (unsigned int i = lane; i < D; i += 32u) {
        float gv = value[i] * g;
        gc[i] = gv;
        ssg = fma(gv, gv, ssg);
    }
    float inv_g = __builtin_amdgcn_rsqf(wave32_sum(ssg) / (float)D + eps);
    for (unsigned int i = lane; i < D; i += 32u) {
        nc[i] = gc[i] * inv_g * ncc[i];
    }
}

/* 19b. PLE dilated depthwise conv1d (kern=4, dil=3, hist=9) + SiLU + add to res_hc (grid_x=8192, wg_x=256) */
kernel void ple_dilated_conv_add(global const float *restrict normed,
                                 global const float *restrict gated,
                                 global float *restrict conv_state,
                                 global const float *restrict conv_w,
                                 global float *restrict res_hc,
                                 unsigned int C) {
    unsigned int ch = __builtin_amdgcn_workgroup_id_x() * 256u + __builtin_amdgcn_workitem_id_x();
    if (ch >= C) return;
    global float *st = conv_state + (unsigned long)ch * 9ul;
    global const float *w = conv_w + (unsigned long)ch * 4ul;
    float x = normed[ch];
    /* Dilated by 3: t-9 -> st[0], t-6 -> st[3], t-3 -> st[6], t -> x */
    float y = fma(w[0], st[0], fma(w[1], st[3], fma(w[2], st[6], w[3] * x)));
    for (int i = 0; i < 8; i++) st[i] = st[i + 1];
    st[8] = x;
    res_hc[ch] += gated[ch] + fast_silu(y);
}
