/*
 * Gorgonzola Batched WMMA Prefill Kernels for Qwen4-35B-A3B (gfx1151, -nogpulib).
 *
 * All linear projections use hardware RDNA 3.5 v_wmma_f32_16x16x16_f16 (64x64x64 tiles).
 * GDN recurrence keeps the 2 MB state matrix in VGPRs across the entire chunk T (64x BW cut).
 * MoE experts group tokens by expert ID so each active expert weight is read ONCE per chunk.
 */
#pragma OPENCL EXTENSION cl_khr_fp16 : enable

typedef half  half8  __attribute__((ext_vector_type(8)));
typedef half  half16 __attribute__((ext_vector_type(16)));
typedef float float8 __attribute__((ext_vector_type(8)));

static __attribute__((always_inline)) float wave32_sum(float v) {
    v += as_float(__builtin_amdgcn_ds_bpermute((int)(((__builtin_amdgcn_workitem_id_x() & 31u) ^ 16u) * 4u), as_int(v)));
    v += as_float(__builtin_amdgcn_ds_bpermute((int)(((__builtin_amdgcn_workitem_id_x() & 31u) ^  8u) * 4u), as_int(v)));
    v += as_float(__builtin_amdgcn_ds_bpermute((int)(((__builtin_amdgcn_workitem_id_x() & 31u) ^  4u) * 4u), as_int(v)));
    v += as_float(__builtin_amdgcn_ds_bpermute((int)(((__builtin_amdgcn_workitem_id_x() & 31u) ^  2u) * 4u), as_int(v)));
    v += as_float(__builtin_amdgcn_ds_bpermute((int)(((__builtin_amdgcn_workitem_id_x() & 31u) ^  1u) * 4u), as_int(v)));
    return v;
}

static __attribute__((always_inline)) float wave16_sum(float v) {
    unsigned int lane = __builtin_amdgcn_workitem_id_x() & 31u;
    v += as_float(__builtin_amdgcn_ds_bpermute((int)((lane ^ 8u) * 4u), as_int(v)));
    v += as_float(__builtin_amdgcn_ds_bpermute((int)((lane ^ 4u) * 4u), as_int(v)));
    v += as_float(__builtin_amdgcn_ds_bpermute((int)((lane ^ 2u) * 4u), as_int(v)));
    v += as_float(__builtin_amdgcn_ds_bpermute((int)((lane ^ 1u) * 4u), as_int(v)));
    return v;
}

static __attribute__((always_inline)) float fast_exp(float x) {
    return __builtin_amdgcn_exp2f(x * 1.4426950408889634f);
}

static __attribute__((always_inline)) float fast_sigmoid(float x) {
    return 1.0f / (1.0f + fast_exp(-x));
}

static __attribute__((always_inline)) float fast_silu(float x) {
    return x * fast_sigmoid(x);
}

static __attribute__((always_inline)) float fast_softplus(float x) {
    return (x > 20.0f) ? x : (__builtin_amdgcn_logf(1.0f + fast_exp(x)) * 0.6931471805599453f);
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

static __attribute__((always_inline)) void unpack_s4_to_half8(unsigned int w, float s, local half *dst) {
    half8 v;
    v[0] = (half)((float)(int)__builtin_amdgcn_sbfe(w,  0u, 4u) * s);
    v[1] = (half)((float)(int)__builtin_amdgcn_sbfe(w,  4u, 4u) * s);
    v[2] = (half)((float)(int)__builtin_amdgcn_sbfe(w,  8u, 4u) * s);
    v[3] = (half)((float)(int)__builtin_amdgcn_sbfe(w, 12u, 4u) * s);
    v[4] = (half)((float)(int)__builtin_amdgcn_sbfe(w, 16u, 4u) * s);
    v[5] = (half)((float)(int)__builtin_amdgcn_sbfe(w, 20u, 4u) * s);
    v[6] = (half)((float)(int)__builtin_amdgcn_sbfe(w, 24u, 4u) * s);
    v[7] = (half)((float)(int)__builtin_amdgcn_sbfe(w, 28u, 4u) * s);
    *((local half8 *)dst) = v;
}

static __attribute__((always_inline)) void unpack_u4_to_half8(unsigned int w, float s, float mn, local half *dst) {
    half8 v;
    v[0] = (half)fma((float)__builtin_amdgcn_ubfe(w,  0u, 4u), s, mn);
    v[1] = (half)fma((float)__builtin_amdgcn_ubfe(w,  4u, 4u), s, mn);
    v[2] = (half)fma((float)__builtin_amdgcn_ubfe(w,  8u, 4u), s, mn);
    v[3] = (half)fma((float)__builtin_amdgcn_ubfe(w, 12u, 4u), s, mn);
    v[4] = (half)fma((float)__builtin_amdgcn_ubfe(w, 16u, 4u), s, mn);
    v[5] = (half)fma((float)__builtin_amdgcn_ubfe(w, 20u, 4u), s, mn);
    v[6] = (half)fma((float)__builtin_amdgcn_ubfe(w, 24u, 4u), s, mn);
    v[7] = (half)fma((float)__builtin_amdgcn_ubfe(w, 28u, 4u), s, mn);
    *((local half8 *)dst) = v;
}

static __attribute__((always_inline)) half16 load_half16_vec(local const half *p) {
    local const half8 *p8 = (local const half8 *)p;
    half16 out;
    out.s01234567 = p8[0];
    out.s89abcdef = p8[1];
    return out;
}

/* ======================================================================
 * 1. WMMA Q4_0 Prefill GEMM: Y[T, M] = scale_out * X[T, K] * W[M, K]^T
 * Supports K in {256, 512, 1024, 2048, 4096, 8192}.
 * Grid: grid_x = ceil(M/64)*128, grid_y = ceil(T/64), wg_x = 128
 * ====================================================================== */
kernel void gemm_q4_batch(global const unsigned char *restrict w_q4,
                          global const float *restrict X,
                          global float *restrict Y,
                          unsigned int M,
                          unsigned int K,
                          unsigned int T,
                          float scale_out) {
    local half X_lds[64][72];
    local half W_lds[64][72];

    unsigned int tid     = __builtin_amdgcn_workitem_id_x();
    unsigned int wave_id = tid >> 5;
    unsigned int lane    = tid & 31u;
    unsigned int lane16  = lane & 15u;
    unsigned int lane_hi = lane >> 4;

    unsigned int wg_m = __builtin_amdgcn_workgroup_id_x() * 64u;
    unsigned int wg_t = __builtin_amdgcn_workgroup_id_y() * 64u;

    unsigned int wave_t = (wave_id >> 1) * 32u;
    unsigned int wave_m = (wave_id & 1u) * 32u;

    float8 c00 = (float8)(0.0f), c01 = (float8)(0.0f);
    float8 c10 = (float8)(0.0f), c11 = (float8)(0.0f);

    unsigned int lg2L       = (K == 256u) ? 3u : ((K == 512u) ? 4u : 5u);
    unsigned int L          = 1u << lg2L;
    unsigned int L_mask     = L - 1u;
    unsigned int sb_bytes   = L * 20u;
    unsigned int q_off      = L * 4u;
    unsigned int n_sb       = K >> (lg2L + 5u);
    unsigned long row_stride = (unsigned long)n_sb * sb_bytes;
    unsigned int n_ktiles   = K >> 6;

    unsigned int t_local = tid >> 1;
    unsigned int x_koff  = (tid & 1u) * 32u;
    unsigned int m_local = tid & 63u;
    unsigned int w_half  = tid >> 6;
    unsigned int w_koff  = w_half * 32u;
    unsigned int t_glob  = wg_t + t_local;
    unsigned int m_glob  = wg_m + m_local;

    for (unsigned int kt = 0; kt < n_ktiles; kt++) {
        unsigned int g_idx  = (kt << 1) + w_half;
        unsigned int sb     = g_idx >> lg2L;
        unsigned int lg     = g_idx & L_mask;
        unsigned int k_base = kt << 6;

        {
            local half8 *dst8 = (local half8 *)(&X_lds[t_local][x_koff]);
            if (t_glob < T) {
                global const float4 *xp = (global const float4 *)(X + (unsigned long)t_glob * K + k_base + x_koff);
                #pragma unroll
                for (unsigned int j = 0; j < 4u; j++) {
                    float4 v0 = xp[2u * j + 0u];
                    float4 v1 = xp[2u * j + 1u];
                    half8 h = {(half)v0.x, (half)v0.y, (half)v0.z, (half)v0.w,
                               (half)v1.x, (half)v1.y, (half)v1.z, (half)v1.w};
                    dst8[j] = h;
                }
            } else {
                dst8[0] = (half8)((half)0.0f); dst8[1] = (half8)((half)0.0f);
                dst8[2] = (half8)((half)0.0f); dst8[3] = (half8)((half)0.0f);
            }
        }

        {
            local half *dst = &W_lds[m_local][w_koff];
            if (m_glob < M) {
                global const unsigned char *sb_ptr = w_q4 + (unsigned long)m_glob * row_stride + (unsigned long)sb * sb_bytes;
                float s = ((global const float *)sb_ptr)[lg];
                uint4 q = ((global const uint4 *)(sb_ptr + q_off))[lg];
                unpack_s4_to_half8(q.x, s, dst +  0u);
                unpack_s4_to_half8(q.y, s, dst +  8u);
                unpack_s4_to_half8(q.z, s, dst + 16u);
                unpack_s4_to_half8(q.w, s, dst + 24u);
            } else {
                local half8 *dst8 = (local half8 *)dst;
                dst8[0] = (half8)((half)0.0f); dst8[1] = (half8)((half)0.0f);
                dst8[2] = (half8)((half)0.0f); dst8[3] = (half8)((half)0.0f);
            }
        }

        __builtin_amdgcn_fence(__ATOMIC_ACQ_REL, "workgroup");
        __builtin_amdgcn_s_barrier();

        #pragma unroll
        for (unsigned int kk = 0; kk < 64u; kk += 16u) {
            half16 a0 = load_half16_vec(&X_lds[wave_t +       lane16][kk]);
            half16 a1 = load_half16_vec(&X_lds[wave_t + 16u + lane16][kk]);
            half16 b0 = load_half16_vec(&W_lds[wave_m +       lane16][kk]);
            half16 b1 = load_half16_vec(&W_lds[wave_m + 16u + lane16][kk]);

            c00 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b0, c00);
            c01 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b1, c01);
            c10 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b0, c10);
            c11 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b1, c11);
        }

        __builtin_amdgcn_fence(__ATOMIC_ACQ_REL, "workgroup");
        __builtin_amdgcn_s_barrier();
    }

    unsigned int m0 = wg_m + wave_m + lane16;
    unsigned int m1 = m0 + 16u;
    #pragma unroll
    for (unsigned int i = 0; i < 8u; i++) {
        unsigned int t0 = wg_t + wave_t + lane_hi + 2u * i;
        unsigned int t1 = t0 + 16u;
        if (t0 < T) {
            if (m0 < M) Y[(unsigned long)t0 * M + m0] = c00[i] * scale_out;
            if (m1 < M) Y[(unsigned long)t0 * M + m1] = c01[i] * scale_out;
        }
        if (t1 < T) {
            if (m0 < M) Y[(unsigned long)t1 * M + m0] = c10[i] * scale_out;
            if (m1 < M) Y[(unsigned long)t1 * M + m1] = c11[i] * scale_out;
        }
    }
}

/* ======================================================================
 * 2. WMMA Q4_1 Prefill GEMM: Y[T, M] = scale_out * X[T, K] * W_q4a[M, K]^T
 * ====================================================================== */
kernel void gemm_q4a_batch(global const unsigned char *restrict w_q4a,
                           global const float *restrict X,
                           global float *restrict Y,
                           unsigned int M,
                           unsigned int K,
                           unsigned int T,
                           float scale_out) {
    local half X_lds[64][72];
    local half W_lds[64][72];

    unsigned int tid     = __builtin_amdgcn_workitem_id_x();
    unsigned int wave_id = tid >> 5;
    unsigned int lane    = tid & 31u;
    unsigned int lane16  = lane & 15u;
    unsigned int lane_hi = lane >> 4;

    unsigned int wg_m = __builtin_amdgcn_workgroup_id_x() * 64u;
    unsigned int wg_t = __builtin_amdgcn_workgroup_id_y() * 64u;

    unsigned int wave_t = (wave_id >> 1) * 32u;
    unsigned int wave_m = (wave_id & 1u) * 32u;

    float8 c00 = (float8)(0.0f), c01 = (float8)(0.0f);
    float8 c10 = (float8)(0.0f), c11 = (float8)(0.0f);

    unsigned int lg2L       = (K == 256u) ? 3u : ((K == 512u) ? 4u : 5u);
    unsigned int L          = 1u << lg2L;
    unsigned int L_mask     = L - 1u;
    unsigned int sb_bytes   = L * 24u;
    unsigned int m_off      = L * 4u;
    unsigned int q_off      = L * 8u;
    unsigned int n_sb       = K >> (lg2L + 5u);
    unsigned long row_stride = (unsigned long)n_sb * sb_bytes;
    unsigned int n_ktiles   = K >> 6;

    unsigned int t_local = tid >> 1;
    unsigned int x_koff  = (tid & 1u) * 32u;
    unsigned int m_local = tid & 63u;
    unsigned int w_half  = tid >> 6;
    unsigned int w_koff  = w_half * 32u;
    unsigned int t_glob  = wg_t + t_local;
    unsigned int m_glob  = wg_m + m_local;

    for (unsigned int kt = 0; kt < n_ktiles; kt++) {
        unsigned int g_idx  = (kt << 1) + w_half;
        unsigned int sb     = g_idx >> lg2L;
        unsigned int lg     = g_idx & L_mask;
        unsigned int k_base = kt << 6;

        {
            local half8 *dst8 = (local half8 *)(&X_lds[t_local][x_koff]);
            if (t_glob < T) {
                global const float4 *xp = (global const float4 *)(X + (unsigned long)t_glob * K + k_base + x_koff);
                #pragma unroll
                for (unsigned int j = 0; j < 4u; j++) {
                    float4 v0 = xp[2u * j + 0u];
                    float4 v1 = xp[2u * j + 1u];
                    half8 h = {(half)v0.x, (half)v0.y, (half)v0.z, (half)v0.w,
                               (half)v1.x, (half)v1.y, (half)v1.z, (half)v1.w};
                    dst8[j] = h;
                }
            } else {
                dst8[0] = (half8)((half)0.0f); dst8[1] = (half8)((half)0.0f);
                dst8[2] = (half8)((half)0.0f); dst8[3] = (half8)((half)0.0f);
            }
        }

        {
            local half *dst = &W_lds[m_local][w_koff];
            if (m_glob < M) {
                global const unsigned char *sb_ptr = w_q4a + (unsigned long)m_glob * row_stride + (unsigned long)sb * sb_bytes;
                float s  = ((global const float *)sb_ptr)[lg];
                float mn = ((global const float *)(sb_ptr + m_off))[lg];
                uint4 q  = ((global const uint4 *)(sb_ptr + q_off))[lg];
                unpack_u4_to_half8(q.x, s, mn, dst +  0u);
                unpack_u4_to_half8(q.y, s, mn, dst +  8u);
                unpack_u4_to_half8(q.z, s, mn, dst + 16u);
                unpack_u4_to_half8(q.w, s, mn, dst + 24u);
            } else {
                local half8 *dst8 = (local half8 *)dst;
                dst8[0] = (half8)((half)0.0f); dst8[1] = (half8)((half)0.0f);
                dst8[2] = (half8)((half)0.0f); dst8[3] = (half8)((half)0.0f);
            }
        }

        __builtin_amdgcn_fence(__ATOMIC_ACQ_REL, "workgroup");
        __builtin_amdgcn_s_barrier();

        #pragma unroll
        for (unsigned int kk = 0; kk < 64u; kk += 16u) {
            half16 a0 = load_half16_vec(&X_lds[wave_t +       lane16][kk]);
            half16 a1 = load_half16_vec(&X_lds[wave_t + 16u + lane16][kk]);
            half16 b0 = load_half16_vec(&W_lds[wave_m +       lane16][kk]);
            half16 b1 = load_half16_vec(&W_lds[wave_m + 16u + lane16][kk]);

            c00 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b0, c00);
            c01 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b1, c01);
            c10 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b0, c10);
            c11 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b1, c11);
        }

        __builtin_amdgcn_fence(__ATOMIC_ACQ_REL, "workgroup");
        __builtin_amdgcn_s_barrier();
    }

    unsigned int m0 = wg_m + wave_m + lane16;
    unsigned int m1 = m0 + 16u;
    #pragma unroll
    for (unsigned int i = 0; i < 8u; i++) {
        unsigned int t0 = wg_t + wave_t + lane_hi + 2u * i;
        unsigned int t1 = t0 + 16u;
        if (t0 < T) {
            if (m0 < M) Y[(unsigned long)t0 * M + m0] = c00[i] * scale_out;
            if (m1 < M) Y[(unsigned long)t0 * M + m1] = c01[i] * scale_out;
        }
        if (t1 < T) {
            if (m0 < M) Y[(unsigned long)t1 * M + m0] = c10[i] * scale_out;
            if (m1 < M) Y[(unsigned long)t1 * M + m1] = c11[i] * scale_out;
        }
    }
}

/* ======================================================================
 * 3. WMMA F32 Prefill GEMM (Router: M=256, K=2048)
 * ====================================================================== */
kernel void gemm_f32_batch(global const float *restrict W,
                           global const float *restrict X,
                           global float *restrict Y,
                           unsigned int M,
                           unsigned int K,
                           unsigned int T) {
    local half X_lds[64][72];
    local half W_lds[64][72];

    unsigned int tid     = __builtin_amdgcn_workitem_id_x();
    unsigned int wave_id = tid >> 5;
    unsigned int lane    = tid & 31u;
    unsigned int lane16  = lane & 15u;
    unsigned int lane_hi = lane >> 4;

    unsigned int wg_m = __builtin_amdgcn_workgroup_id_x() * 64u;
    unsigned int wg_t = __builtin_amdgcn_workgroup_id_y() * 64u;

    unsigned int wave_t = (wave_id >> 1) * 32u;
    unsigned int wave_m = (wave_id & 1u) * 32u;

    float8 c00 = (float8)(0.0f), c01 = (float8)(0.0f);
    float8 c10 = (float8)(0.0f), c11 = (float8)(0.0f);

    unsigned int n_ktiles = K >> 6;
    unsigned int row_l = tid >> 1;
    unsigned int koff  = (tid & 1u) * 32u;
    unsigned int t_glob = wg_t + row_l;
    unsigned int m_glob = wg_m + row_l;

    for (unsigned int kt = 0; kt < n_ktiles; kt++) {
        unsigned int k_base = kt << 6;
        local half8 *xdst = (local half8 *)(&X_lds[row_l][koff]);
        if (t_glob < T) {
            global const float4 *xp = (global const float4 *)(X + (unsigned long)t_glob * K + k_base + koff);
            #pragma unroll
            for (unsigned int j = 0; j < 4u; j++) {
                float4 v0 = xp[2u * j + 0u];
                float4 v1 = xp[2u * j + 1u];
                xdst[j] = (half8){(half)v0.x,(half)v0.y,(half)v0.z,(half)v0.w,(half)v1.x,(half)v1.y,(half)v1.z,(half)v1.w};
            }
        } else {
            xdst[0]=(half8)((half)0.0f); xdst[1]=(half8)((half)0.0f); xdst[2]=(half8)((half)0.0f); xdst[3]=(half8)((half)0.0f);
        }
        local half8 *wdst = (local half8 *)(&W_lds[row_l][koff]);
        if (m_glob < M) {
            global const float4 *wp = (global const float4 *)(W + (unsigned long)m_glob * K + k_base + koff);
            #pragma unroll
            for (unsigned int j = 0; j < 4u; j++) {
                float4 v0 = wp[2u * j + 0u];
                float4 v1 = wp[2u * j + 1u];
                wdst[j] = (half8){(half)v0.x,(half)v0.y,(half)v0.z,(half)v0.w,(half)v1.x,(half)v1.y,(half)v1.z,(half)v1.w};
            }
        } else {
            wdst[0]=(half8)((half)0.0f); wdst[1]=(half8)((half)0.0f); wdst[2]=(half8)((half)0.0f); wdst[3]=(half8)((half)0.0f);
        }
        __builtin_amdgcn_fence(__ATOMIC_ACQ_REL, "workgroup");
        __builtin_amdgcn_s_barrier();
        #pragma unroll
        for (unsigned int kk = 0; kk < 64u; kk += 16u) {
            half16 a0 = load_half16_vec(&X_lds[wave_t +       lane16][kk]);
            half16 a1 = load_half16_vec(&X_lds[wave_t + 16u + lane16][kk]);
            half16 b0 = load_half16_vec(&W_lds[wave_m +       lane16][kk]);
            half16 b1 = load_half16_vec(&W_lds[wave_m + 16u + lane16][kk]);
            c00 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b0, c00);
            c01 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b1, c01);
            c10 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b0, c10);
            c11 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b1, c11);
        }
        __builtin_amdgcn_fence(__ATOMIC_ACQ_REL, "workgroup");
        __builtin_amdgcn_s_barrier();
    }
    unsigned int m0 = wg_m + wave_m + lane16;
    unsigned int m1 = m0 + 16u;
    #pragma unroll
    for (unsigned int i = 0; i < 8u; i++) {
        unsigned int t0 = wg_t + wave_t + lane_hi + 2u * i;
        unsigned int t1 = t0 + 16u;
        if (t0 < T) {
            if (m0 < M) Y[(unsigned long)t0 * M + m0] = c00[i];
            if (m1 < M) Y[(unsigned long)t0 * M + m1] = c01[i];
        }
        if (t1 < T) {
            if (m0 < M) Y[(unsigned long)t1 * M + m0] = c10[i];
            if (m1 < M) Y[(unsigned long)t1 * M + m1] = c11[i];
        }
    }
}

/* ======================================================================
 * 4. Batched Hyper-Connections (grid_y = T)
 * ====================================================================== */
kernel void hc_rmsnorm_4_batch(global const float *restrict x,
                               global const float *restrict weight,
                               global float *restrict out,
                               unsigned int D,
                               float eps) {
    local float s_red[8];
    unsigned int c       = __builtin_amdgcn_workgroup_id_x();
    unsigned int t       = __builtin_amdgcn_workgroup_id_y();
    unsigned int tid     = __builtin_amdgcn_workitem_id_x();
    unsigned int wave_id = tid >> 5;
    unsigned int lane    = tid & 31u;
    unsigned long base   = ((unsigned long)t * 4ul + c) * D;
    global const float *xc = x + base;
    global const float *wc = weight + (unsigned long)c * D;
    global float       *yc = out + base;

    float ss = 0.0f;
    for (unsigned int i = tid; i < D; i += 256u) {
        float v = xc[i];
        ss = fma(v, v, ss);
    }
    ss = wave32_sum(ss);
    if (lane == 0u) s_red[wave_id] = ss;
    __builtin_amdgcn_fence(__ATOMIC_ACQ_REL, "workgroup");
    __builtin_amdgcn_s_barrier();
    float tot = (s_red[0] + s_red[1]) + (s_red[2] + s_red[3])
              + (s_red[4] + s_red[5]) + (s_red[6] + s_red[7]);
    float inv_rms = __builtin_amdgcn_rsqf(tot / (float)D + eps);
    for (unsigned int i = tid; i < D; i += 256u) {
        yc[i] = xc[i] * inv_rms * wc[i];
    }
}

/* Extract & SiLU first N=256 elements of each [T, stride_in] row into contiguous [T, 256] */
kernel void silu_extract_batch(global const float *restrict src,
                               global float *restrict dst,
                               unsigned int stride_in,
                               unsigned int N) {
    unsigned int t = __builtin_amdgcn_workgroup_id_y();
    unsigned int i = __builtin_amdgcn_workgroup_id_x() * 256u + __builtin_amdgcn_workitem_id_x();
    if (i < N) {
        dst[(unsigned long)t * N + i] = fast_silu(src[(unsigned long)t * stride_in + i]);
    }
}

kernel void hc_pre_gate_mean_batch(global const float *restrict xn,
                                   global const float *restrict gate,
                                   global float *restrict mixed,
                                   unsigned int D) {
    unsigned int t = __builtin_amdgcn_workgroup_id_y();
    unsigned int i = __builtin_amdgcn_workgroup_id_x() * 256u + __builtin_amdgcn_workitem_id_x();
    if (i >= D) return;
    unsigned long base = (unsigned long)t * 4ul * D + i;
    float acc = 0.0f;
    #pragma unroll
    for (unsigned int c = 0; c < 4u; c++) {
        unsigned long off = base + (unsigned long)c * D;
        acc = fma(xn[off], fast_sigmoid(gate[off]), acc);
    }
    mixed[(unsigned long)t * D + i] = acc * 0.25f;
}

kernel void hc_post_combine_batch(global float *restrict res_hc,
                                  global const float *restrict block_out,
                                  global const float *restrict lo_inj,
                                  unsigned int D,
                                  unsigned int inj_off,
                                  unsigned int inj_stride) {
    unsigned int t   = __builtin_amdgcn_workgroup_id_y();
    unsigned int idx = __builtin_amdgcn_workgroup_id_x() * 256u + __builtin_amdgcn_workitem_id_x();
    if (idx >= 4u * D) return;
    unsigned int c = idx / D;
    unsigned int i = idx - c * D;
    float w = 2.0f * fast_sigmoid(lo_inj[(unsigned long)t * inj_stride + inj_off + c]);
    unsigned long roff = (unsigned long)t * 4ul * D + idx;
    res_hc[roff] = fma(block_out[(unsigned long)t * D + i], w, res_hc[roff]);
}

/* ======================================================================
 * 5. Batched PLE (Layer 1)
 * ====================================================================== */
kernel void ple_gate_norm_batch(global const float *restrict key,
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
    unsigned int t    = __builtin_amdgcn_workgroup_id_y();
    unsigned int lane = __builtin_amdgcn_workitem_id_x();
    unsigned long base = ((unsigned long)t * 4ul + c) * D;
    global const float *kc  = key        + base;
    global const float *qc  = res_hc     + base;
    global const float *vc  = value      + (unsigned long)t * D;
    global const float *nkc = norm_key   + (unsigned long)c * D;
    global const float *nqc = norm_query + (unsigned long)c * D;
    global const float *ncc = norm_conv  + (unsigned long)c * D;
    global float       *gc  = gated_out  + base;
    global float       *nc  = normed_out + base;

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
        dot = fma(kc[i] * inv_k * nkc[i], qc[i] * inv_q * nqc[i], dot);
    }
    float s = wave32_sum(dot) * __builtin_amdgcn_rsqf((float)D);
    float abss = (s < 0.0f) ? -s : s;
    if (abss < 1e-6f) abss = 1e-6f;
    float mag = abss * __builtin_amdgcn_rsqf(abss);
    float sgn = (s > 0.0f) ? 1.0f : ((s < 0.0f) ? -1.0f : 0.0f);
    float g = fast_sigmoid(sgn * mag);

    float ssg = 0.0f;
    for (unsigned int i = lane; i < D; i += 32u) {
        float gv = vc[i] * g;
        gc[i] = gv;
        ssg = fma(gv, gv, ssg);
    }
    float inv_g = __builtin_amdgcn_rsqf(wave32_sum(ssg) / (float)D + eps);
    for (unsigned int i = lane; i < D; i += 32u) {
        nc[i] = gc[i] * inv_g * ncc[i];
    }
}

kernel void ple_dilated_conv_add_batch(global const float *restrict normed,
                                       global const float *restrict gated,
                                       global float *restrict conv_state,
                                       global const float *restrict conv_w,
                                       global float *restrict res_hc,
                                       unsigned int C,
                                       unsigned int T) {
    unsigned int ch = __builtin_amdgcn_workgroup_id_x() * 256u + __builtin_amdgcn_workitem_id_x();
    if (ch >= C) return;
    global float *st = conv_state + (unsigned long)ch * 9ul;
    global const float *w = conv_w + (unsigned long)ch * 4ul;
    float s0 = st[0], s1 = st[1], s2 = st[2], s3 = st[3], s4 = st[4];
    float s5 = st[5], s6 = st[6], s7 = st[7], s8 = st[8];
    float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];
    for (unsigned int t = 0; t < T; t++) {
        unsigned long off = (unsigned long)t * C + ch;
        float x = normed[off];
        float y = fma(w0, s0, fma(w1, s3, fma(w2, s6, w3 * x)));
        s0 = s1; s1 = s2; s2 = s3; s3 = s4; s4 = s5; s5 = s6; s6 = s7; s7 = s8; s8 = x;
        res_hc[off] += gated[off] + fast_silu(y);
    }
    st[0]=s0; st[1]=s1; st[2]=s2; st[3]=s3; st[4]=s4; st[5]=s5; st[6]=s6; st[7]=s7; st[8]=s8;
}

/* ======================================================================
 * 6. Batched Gated DeltaNet (30 layers) — State stays in VGPRs across all T!
 * ====================================================================== */
kernel void gdn_conv_silu_l2_batch(global const float *restrict qkv_in,
                                   global float *restrict conv_state,
                                   global const float *restrict conv_w,
                                   global float *restrict conv_out,
                                   unsigned int n_qk_heads,
                                   float eps,
                                   unsigned int T) {
    unsigned int h    = __builtin_amdgcn_workgroup_id_x(); /* 0..63 */
    unsigned int lane = __builtin_amdgcn_workitem_id_x();
    unsigned int base = h * 128u;
    float h0[4], h1[4], h2[4];
    float w0[4], w1[4], w2[4], w3[4];
    #pragma unroll
    for (unsigned int k = 0; k < 4u; k++) {
        unsigned int ch = base + lane + k * 32u;
        global const float *st = conv_state + (unsigned long)ch * 3ul;
        global const float *w  = conv_w + (unsigned long)ch * 4ul;
        h0[k] = st[0]; h1[k] = st[1]; h2[k] = st[2];
        w0[k] = w[0];  w1[k] = w[1];  w2[k] = w[2]; w3[k] = w[3];
    }
    for (unsigned int t = 0; t < T; t++) {
        float vals[4];
        float ss = 0.0f;
        unsigned long in_base  = (unsigned long)t * 12288ul + base;
        unsigned long out_base = (unsigned long)t * 8192ul  + base;
        #pragma unroll
        for (unsigned int k = 0; k < 4u; k++) {
            unsigned int idx = lane + k * 32u;
            float x = qkv_in[in_base + idx];
            float y = fma(w0[k], h0[k], fma(w1[k], h1[k], fma(w2[k], h2[k], w3[k] * x)));
            h0[k] = h1[k]; h1[k] = h2[k]; h2[k] = x;
            float v = fast_silu(y);
            vals[k] = v;
            ss = fma(v, v, ss);
        }
        if (h < n_qk_heads) {
            float inv_l2 = __builtin_amdgcn_rsqf(wave32_sum(ss) + eps);
            #pragma unroll
            for (unsigned int k = 0; k < 4u; k++) {
                conv_out[out_base + lane + k * 32u] = vals[k] * inv_l2;
            }
        } else {
            #pragma unroll
            for (unsigned int k = 0; k < 4u; k++) {
                conv_out[out_base + lane + k * 32u] = vals[k];
            }
        }
    }
    #pragma unroll
    for (unsigned int k = 0; k < 4u; k++) {
        unsigned int ch = base + lane + k * 32u;
        global float *st = conv_state + (unsigned long)ch * 3ul;
        st[0] = h0[k]; st[1] = h1[k]; st[2] = h2[k];
    }
}

/* State matrix [32, 128, 128] read ONCE, updated in VGPRs for all T tokens, written ONCE */
kernel void gdn_recurrence_batch(global const float *restrict conv_out,
                                 global const float *restrict ba,
                                 global const float *restrict ssm_dt,
                                 global const float *restrict ssm_a,
                                 global float4 *restrict state,
                                 global float *restrict out,
                                 unsigned int n_k_heads,
                                 unsigned int n_v_heads,
                                 unsigned int T) {
    unsigned int tid     = __builtin_amdgcn_workitem_id_x();
    unsigned int wave_id = tid >> 5;
    unsigned int lane    = tid & 31u;
    unsigned int grow    = __builtin_amdgcn_workgroup_id_x() * 4u + wave_id;
    unsigned int h       = grow >> 7;
    unsigned int j       = grow & 127u;
    if (h >= n_v_heads) return;

    unsigned int kh = h % n_k_heads;
    float dt_h = ssm_dt[h];
    float a_h  = ssm_a[h];

    global float4 *s_ptr = state + ((unsigned long)h * 128ul + j) * 32ul;
    float4 sv = s_ptr[lane];

    for (unsigned int t = 0; t < T; t++) {
        global const float *ba_t = ba + (unsigned long)t * 64ul;
        float bval  = fast_sigmoid(ba_t[h]);
        float gval  = fast_softplus(ba_t[n_v_heads + h] + dt_h) * a_h;
        float decay = fast_exp(gval);
        sv *= decay;

        global const float *co = conv_out + (unsigned long)t * 8192ul;
        float4 qv = ((global const float4 *)(co + (unsigned long)kh * 128ul))[lane];
        float4 kv = ((global const float4 *)(co + 2048ul + (unsigned long)kh * 128ul))[lane];
        float  vj = co[4096ul + (unsigned long)h * 128ul + j];

        float pk    = fma(sv.x, kv.x, fma(sv.y, kv.y, fma(sv.z, kv.z, sv.w * kv.w)));
        float pred  = wave32_sum(pk);
        float delta = (vj - pred) * bval;
        sv = fma((float4)(delta), kv, sv);

        float pq = fma(sv.x, qv.x, fma(sv.y, qv.y, fma(sv.z, qv.z, sv.w * qv.w)));
        float o  = wave32_sum(pq) * 0.08838834764831844f;
        if (lane == 0u) {
            out[(unsigned long)t * 4096ul + (unsigned long)h * 128ul + j] = o;
        }
    }
    s_ptr[lane] = sv;
}

kernel void gdn_gated_rmsnorm_batch(global const float *restrict attn_out,
                                    global const float *restrict qkvz,
                                    global const float *restrict ssm_norm,
                                    global float *restrict final_out,
                                    unsigned int head_dim,
                                    float eps) {
    unsigned int h    = __builtin_amdgcn_workgroup_id_x();
    unsigned int t    = __builtin_amdgcn_workgroup_id_y();
    unsigned int lane = __builtin_amdgcn_workitem_id_x();
    global const float *oh = attn_out  + (unsigned long)t * 4096ul  + (unsigned long)h * head_dim;
    global const float *zh = qkvz      + (unsigned long)t * 12288ul + 8192ul + (unsigned long)h * head_dim;
    global float       *yh = final_out + (unsigned long)t * 4096ul  + (unsigned long)h * head_dim;

    float ss = 0.0f;
    for (unsigned int i = lane; i < head_dim; i += 32u) {
        float v = oh[i];
        ss = fma(v, v, ss);
    }
    float inv_rms = __builtin_amdgcn_rsqf(wave32_sum(ss) / (float)head_dim + eps);
    for (unsigned int i = lane; i < head_dim; i += 32u) {
        yh[i] = oh[i] * inv_rms * ssm_norm[i] * fast_sigmoid(zh[i]);
    }
}

/* ======================================================================
 * 7. Batched QSA Full Attention (10 layers, grid_y = T)
 * ====================================================================== */
kernel void qsa_qk_norm_rope_kv_batch(global const float *restrict q_full,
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
                                      unsigned int pos0) {
    unsigned int wg   = __builtin_amdgcn_workgroup_id_x();
    unsigned int t    = __builtin_amdgcn_workgroup_id_y();
    unsigned int lane = __builtin_amdgcn_workitem_id_x();
    unsigned int half_rot = n_rot >> 1;
    const float eps = 1e-6f;
    global const float *ct = cos_tab + (unsigned long)t * half_rot;
    global const float *st = sin_tab + (unsigned long)t * half_rot;

    if (wg < n_head) {
        unsigned int h = wg;
        global const float *qs = q_full   + ((unsigned long)t * n_head + h) * (head_dim * 2u);
        global const float *gs = qs + head_dim;
        global float       *qd = q_out    + ((unsigned long)t * n_head + h) * head_dim;
        global float       *gd = gate_out + ((unsigned long)t * n_head + h) * head_dim;

        float ss = 0.0f;
        for (unsigned int i = lane; i < head_dim; i += 32u) {
            float v = qs[i];
            ss = fma(v, v, ss);
            gd[i] = gs[i];
        }
        float inv_rms = __builtin_amdgcn_rsqf(wave32_sum(ss) / (float)head_dim + eps);
        if (lane < half_rot) {
            float x0 = qs[lane]            * inv_rms * q_norm[lane];
            float x1 = qs[lane + half_rot] * inv_rms * q_norm[lane + half_rot];
            float c  = ct[lane];
            float s  = st[lane];
            qd[lane]            = x0 * c - x1 * s;
            qd[lane + half_rot] = x0 * s + x1 * c;
        }
        for (unsigned int i = n_rot + lane; i < head_dim; i += 32u) {
            qd[i] = qs[i] * inv_rms * q_norm[i];
        }
    } else {
        unsigned int kvh = wg - n_head;
        if (kvh >= n_kv_head) return;
        global const float *ks = k_in + ((unsigned long)t * n_kv_head + kvh) * head_dim;
        global const float *vs = v_in + ((unsigned long)t * n_kv_head + kvh) * head_dim;
        unsigned long kv_off = ((unsigned long)(pos0 + t) * n_kv_head + kvh) * head_dim;
        global float *kd = k_cache + kv_off;
        global float *vd = v_cache + kv_off;

        float ss = 0.0f;
        for (unsigned int i = lane; i < head_dim; i += 32u) {
            float v = ks[i];
            ss = fma(v, v, ss);
            vd[i] = vs[i];
        }
        float inv_rms = __builtin_amdgcn_rsqf(wave32_sum(ss) / (float)head_dim + eps);
        if (lane < half_rot) {
            float x0 = ks[lane]            * inv_rms * k_norm[lane];
            float x1 = ks[lane + half_rot] * inv_rms * k_norm[lane + half_rot];
            float c  = ct[lane];
            float s  = st[lane];
            kd[lane]            = x0 * c - x1 * s;
            kd[lane + half_rot] = x0 * s + x1 * c;
        }
        for (unsigned int i = n_rot + lane; i < head_dim; i += 32u) {
            kd[i] = ks[i] * inv_rms * k_norm[i];
        }
    }
}

kernel void qsa_gqa_attn_gated_batch(global const float *restrict q,
                                     global const float *restrict gate,
                                     global const float *restrict k_cache,
                                     global const float *restrict v_cache,
                                     global float *restrict out,
                                     unsigned int n_head,
                                     unsigned int n_kv_head,
                                     unsigned int head_dim,
                                     unsigned int pos0,
                                     float inv_sqrt_d) {
    unsigned int h    = __builtin_amdgcn_workgroup_id_x();
    unsigned int qt   = __builtin_amdgcn_workgroup_id_y();
    unsigned int lane = __builtin_amdgcn_workitem_id_x();
    if (h >= n_head) return;
    unsigned int kvh = h / (n_head / n_kv_head);
    unsigned int seq_len = pos0 + qt + 1u;
    unsigned long qoff = ((unsigned long)qt * n_head + h) * head_dim;
    global const float *qh = q    + qoff;
    global const float *gh = gate + qoff;
    global float       *oh = out  + qoff;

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

/* ======================================================================
 * 8. Batched MoE Routing, Expert Grouping & Grouped Expert GEMM
 * ====================================================================== */
kernel void moe_topk_softmax_shexp_batch(global const float *restrict router_logits,
                                         global const float4 *restrict w_shexp,
                                         global const float4 *restrict x,
                                         global unsigned int *restrict exp_ids,
                                         global float *restrict exp_w,
                                         global float *restrict sh_gate_out,
                                         unsigned int n_expert,
                                         unsigned int top_k,
                                         unsigned int K) {
    unsigned int t    = __builtin_amdgcn_workgroup_id_y();
    unsigned int lane = __builtin_amdgcn_workitem_id_x();

    global const float4 *xt = x + (unsigned long)t * (K >> 2);
    float d = 0.0f;
    for (unsigned int i = lane; i < (K >> 2); i += 32u) {
        float4 a = w_shexp[i], b = xt[i];
        d = fma(a.x, b.x, fma(a.y, b.y, fma(a.z, b.z, fma(a.w, b.w, d))));
    }
    float sh_logit = wave32_sum(d);
    if (lane == 0u) sh_gate_out[t] = fast_sigmoid(sh_logit);

    global const float *rl = router_logits + (unsigned long)t * n_expert;
    float v[8];
    float lmax = -1e30f;
    #pragma unroll
    for (unsigned int j = 0; j < 8u; j++) {
        unsigned int idx = lane + j * 32u;
        v[j] = (idx < n_expert) ? rl[idx] : -1e30f;
        if (v[j] > lmax) lmax = v[j];
    }
    /* wave32 max */
    float m = lmax;
    m = fmax(m, as_float(__builtin_amdgcn_ds_bpermute((int)((lane ^ 16u) * 4u), as_int(m))));
    m = fmax(m, as_float(__builtin_amdgcn_ds_bpermute((int)((lane ^  8u) * 4u), as_int(m))));
    m = fmax(m, as_float(__builtin_amdgcn_ds_bpermute((int)((lane ^  4u) * 4u), as_int(m))));
    m = fmax(m, as_float(__builtin_amdgcn_ds_bpermute((int)((lane ^  2u) * 4u), as_int(m))));
    m = fmax(m, as_float(__builtin_amdgcn_ds_bpermute((int)((lane ^  1u) * 4u), as_int(m))));

    float lsum = 0.0f;
    #pragma unroll
    for (unsigned int j = 0; j < 8u; j++) {
        v[j] = ((lane + j * 32u) < n_expert) ? fast_exp(v[j] - m) : 0.0f;
        lsum += v[j];
    }
    float inv_sum = 1.0f / wave32_sum(lsum);
    #pragma unroll
    for (unsigned int j = 0; j < 8u; j++) v[j] *= inv_sum;

    float top_sum = 0.0f;
    unsigned int top_ids[8];
    float top_vals[8];
    for (unsigned int k = 0; k < top_k; k++) {
        float lb = -1.0f;
        unsigned int li = 0u;
        #pragma unroll
        for (unsigned int j = 0; j < 8u; j++) {
            if (v[j] > lb) { lb = v[j]; li = lane + j * 32u; }
        }
        float gb = lb;
        gb = fmax(gb, as_float(__builtin_amdgcn_ds_bpermute((int)((lane ^ 16u) * 4u), as_int(gb))));
        gb = fmax(gb, as_float(__builtin_amdgcn_ds_bpermute((int)((lane ^  8u) * 4u), as_int(gb))));
        gb = fmax(gb, as_float(__builtin_amdgcn_ds_bpermute((int)((lane ^  4u) * 4u), as_int(gb))));
        gb = fmax(gb, as_float(__builtin_amdgcn_ds_bpermute((int)((lane ^  2u) * 4u), as_int(gb))));
        gb = fmax(gb, as_float(__builtin_amdgcn_ds_bpermute((int)((lane ^  1u) * 4u), as_int(gb))));
        unsigned int mask = (unsigned int)__builtin_amdgcn_ballot_w32(lb == gb);
        unsigned int win_lane = (unsigned int)__builtin_ctz(mask);
        unsigned int win_id = (unsigned int)__builtin_amdgcn_ds_bpermute((int)(win_lane * 4u), (int)li);
        top_ids[k] = win_id;
        top_vals[k] = gb;
        top_sum += gb;
        if (lane == win_lane) {
            unsigned int jw = (win_id - lane) >> 5;
            v[jw] = -1.0f;
        }
    }
    if (lane == 0u) {
        float inv_top = (top_sum > 0.0f) ? (1.0f / top_sum) : 1.0f;
        global unsigned int *eid_t = exp_ids + (unsigned long)t * top_k;
        global float        *ew_t  = exp_w   + (unsigned long)t * top_k;
        for (unsigned int k = 0; k < top_k; k++) {
            eid_t[k] = top_ids[k];
            ew_t[k]  = top_vals[k] * inv_top;
        }
    }
}

/* Group T*8 routed slots by expert ID (1 WG x 256 threads -> runs in ~2 us) */
kernel void moe_group_experts(global const unsigned int *restrict exp_ids,
                              global unsigned int *restrict exp_off,
                              global unsigned int *restrict sorted_slots,
                              unsigned int n_slots,
                              unsigned int n_expert) {
    local unsigned int cnt[256];
    local unsigned int off[257];
    unsigned int tid = __builtin_amdgcn_workitem_id_x();
    cnt[tid] = 0u;
    __builtin_amdgcn_fence(__ATOMIC_ACQ_REL, "workgroup");
    __builtin_amdgcn_s_barrier();

    for (unsigned int s = tid; s < n_slots; s += 256u) {
        unsigned int e = exp_ids[s];
        if (e < n_expert) __atomic_fetch_add(&cnt[e], 1u, __ATOMIC_RELAXED);
    }
    __builtin_amdgcn_fence(__ATOMIC_ACQ_REL, "workgroup");
    __builtin_amdgcn_s_barrier();

    if (tid == 0u) {
        unsigned int acc = 0u;
        for (unsigned int e = 0u; e < n_expert; e++) {
            off[e] = acc;
            exp_off[e] = acc;
            acc += cnt[e];
        }
        off[n_expert] = acc;
        exp_off[n_expert] = acc;
    }
    __builtin_amdgcn_fence(__ATOMIC_ACQ_REL, "workgroup");
    __builtin_amdgcn_s_barrier();

    for (unsigned int s = tid; s < n_slots; s += 256u) {
        unsigned int e = exp_ids[s];
        if (e < n_expert) {
            unsigned int pos = __atomic_fetch_add(&off[e], 1u, __ATOMIC_RELAXED);
            sorted_slots[pos] = s;
        }
    }
}

/* Grouped MoE Gate+Up+SwiGLU: each active expert's weights loaded ONCE across all its tokens!
 * Grid: grid_x = ((F+3)/4)*128, grid_y = n_expert (256), wg_x = 128 (4 rows/WG, 1 row/wave) */
kernel void moe_gate_up_grouped_q4(global const unsigned char *restrict w_gate_exps,
                                   global const unsigned char *restrict w_up_exps,
                                   global const float4 *restrict x,
                                   global const unsigned int *restrict exp_off,
                                   global const unsigned int *restrict sorted_slots,
                                   global float *restrict act_out,
                                   unsigned int F,
                                   unsigned int K,
                                   unsigned int top_k) {
    unsigned int e = __builtin_amdgcn_workgroup_id_y();
    unsigned int s0 = exp_off[e];
    unsigned int s1 = exp_off[e + 1u];
    if (s0 >= s1) return;

    unsigned int tid     = __builtin_amdgcn_workitem_id_x();
    unsigned int wave_id = tid >> 5;
    unsigned int lane    = tid & 31u;
    unsigned int row     = __builtin_amdgcn_workgroup_id_x() * 4u + wave_id;
    if (row >= F) return;

    unsigned int n_sb = K >> 10;
    unsigned long row_bytes = (unsigned long)n_sb * 640ul;
    unsigned long exp_bytes = (unsigned long)F * row_bytes;
    global const unsigned char *rg = w_gate_exps + (unsigned long)e * exp_bytes + (unsigned long)row * row_bytes;
    global const unsigned char *ru = w_up_exps   + (unsigned long)e * exp_bytes + (unsigned long)row * row_bytes;
    unsigned int k4 = K >> 2;

    /* Process up to 8 tokens per weight-read pass (covers mean 8 tok/exp at B=256 in 1 pass!) */
    for (unsigned int p = s0; p < s1; p += 8u) {
        unsigned int n_cur = (s1 - p < 8u) ? (s1 - p) : 8u;
        unsigned int sl[8], tk[8];
        #pragma unroll
        for (unsigned int u = 0; u < 8u; u++) {
            unsigned int s = sorted_slots[p + ((u < n_cur) ? u : 0u)];
            sl[u] = s;
            tk[u] = s / top_k;
        }
        float ag[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        float au[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        for (unsigned int sb = 0; sb < n_sb; sb++) {
            global const unsigned char *sbg = rg + (unsigned long)sb * 640ul;
            global const unsigned char *sbu = ru + (unsigned long)sb * 640ul;
            float sg = ((global const float *)sbg)[lane];
            uint4 qg = ((global const uint4 *)(sbg + 128u))[lane];
            float su = ((global const float *)sbu)[lane];
            uint4 qu = ((global const uint4 *)(sbu + 128u))[lane];

            for (unsigned int u = 0; u < n_cur; u++) {
                global const float4 *xp = x + (unsigned long)tk[u] * k4 + (unsigned long)sb * 256ul + (unsigned long)lane * 8ul;
                float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
                float4 x4 = xp[4], x5 = xp[5], x6 = xp[6], x7 = xp[7];
                ag[u] = fma(dot_u32_s4(qg.x, x0, x1) + dot_u32_s4(qg.y, x2, x3)
                          + dot_u32_s4(qg.z, x4, x5) + dot_u32_s4(qg.w, x6, x7), sg, ag[u]);
                au[u] = fma(dot_u32_s4(qu.x, x0, x1) + dot_u32_s4(qu.y, x2, x3)
                          + dot_u32_s4(qu.z, x4, x5) + dot_u32_s4(qu.w, x6, x7), su, au[u]);
            }
        }
        for (unsigned int u = 0; u < n_cur; u++) {
            float tg = wave32_sum(ag[u]);
            float tu = wave32_sum(au[u]);
            if (lane == 0u) act_out[(unsigned long)sl[u] * F + row] = fast_silu(tg) * tu;
        }
    }
}

/* Grouped MoE Down (Q4_0, K=F=512, L=16): each active expert's down weights loaded ONCE!
 * Grid: grid_x = ((D+7)/8)*128, grid_y = n_expert (256), wg_x = 128 (8 rows/WG, 2 rows/wave) */
kernel void moe_down_grouped_q4(global const unsigned char *restrict w_down_exps,
                                global const float4 *restrict act_exps,
                                global const unsigned int *restrict exp_off,
                                global const unsigned int *restrict sorted_slots,
                                global float *restrict down_out,
                                unsigned int D,
                                unsigned int F) {
    unsigned int e = __builtin_amdgcn_workgroup_id_y();
    unsigned int s0 = exp_off[e];
    unsigned int s1 = exp_off[e + 1u];
    if (s0 >= s1) return;

    unsigned int tid    = __builtin_amdgcn_workitem_id_x();
    unsigned int sub    = tid >> 4;   /* 0..7 */
    unsigned int lane16 = tid & 15u;  /* 0..15 */
    unsigned int row    = __builtin_amdgcn_workgroup_id_x() * 8u + sub;
    if (row >= D) return;

    unsigned long exp_bytes = (unsigned long)D * 320ul;
    global const unsigned char *rp = w_down_exps + (unsigned long)e * exp_bytes + (unsigned long)row * 320ul;
    float s = ((global const float *)rp)[lane16];
    uint4 q = ((global const uint4 *)(rp + 64u))[lane16];
    unsigned int f4 = F >> 2;

    for (unsigned int p = s0; p < s1; p++) {
        unsigned int sl = sorted_slots[p];
        global const float4 *xp = act_exps + (unsigned long)sl * f4 + (unsigned long)lane16 * 8ul;
        float d = dot_u32_s4(q.x, xp[0], xp[1]) + dot_u32_s4(q.y, xp[2], xp[3])
                + dot_u32_s4(q.z, xp[4], xp[5]) + dot_u32_s4(q.w, xp[6], xp[7]);
        float val = wave16_sum(d * s);
        if (lane16 == 0u) down_out[(unsigned long)sl * D + row] = val;
    }
}

/* Grouped MoE Down (Q4_1, K=F=512, L=16) for layers 0..4 */
kernel void moe_down_grouped_q4a(global const unsigned char *restrict w_down_exps,
                                 global const float4 *restrict act_exps,
                                 global const unsigned int *restrict exp_off,
                                 global const unsigned int *restrict sorted_slots,
                                 global float *restrict down_out,
                                 unsigned int D,
                                 unsigned int F) {
    unsigned int e = __builtin_amdgcn_workgroup_id_y();
    unsigned int s0 = exp_off[e];
    unsigned int s1 = exp_off[e + 1u];
    if (s0 >= s1) return;

    unsigned int tid    = __builtin_amdgcn_workitem_id_x();
    unsigned int sub    = tid >> 4;
    unsigned int lane16 = tid & 15u;
    unsigned int row    = __builtin_amdgcn_workgroup_id_x() * 8u + sub;
    if (row >= D) return;

    unsigned long exp_bytes = (unsigned long)D * 384ul;
    global const unsigned char *rp = w_down_exps + (unsigned long)e * exp_bytes + (unsigned long)row * 384ul;
    float s  = ((global const float *)rp)[lane16];
    float mn = ((global const float *)(rp + 64u))[lane16];
    uint4 q  = ((global const uint4 *)(rp + 128u))[lane16];
    unsigned int f4 = F >> 2;

    for (unsigned int p = s0; p < s1; p++) {
        unsigned int sl = sorted_slots[p];
        global const float4 *xp = act_exps + (unsigned long)sl * f4 + (unsigned long)lane16 * 8ul;
        float4 x0=xp[0], x1=xp[1], x2=xp[2], x3=xp[3], x4=xp[4], x5=xp[5], x6=xp[6], x7=xp[7];
        float d = dot_u32_u4(q.x, x0, x1) + dot_u32_u4(q.y, x2, x3)
                + dot_u32_u4(q.z, x4, x5) + dot_u32_u4(q.w, x6, x7);
        float xsum = (x0.x+x0.y+x0.z+x0.w) + (x1.x+x1.y+x1.z+x1.w)
                   + (x2.x+x2.y+x2.z+x2.w) + (x3.x+x3.y+x3.z+x3.w)
                   + (x4.x+x4.y+x4.z+x4.w) + (x5.x+x5.y+x5.z+x5.w)
                   + (x6.x+x6.y+x6.z+x6.w) + (x7.x+x7.y+x7.z+x7.w);
        float val = wave16_sum(fma(d, s, xsum * mn));
        if (lane16 == 0u) down_out[(unsigned long)sl * D + row] = val;
    }
}

/* Shared-expert SwiGLU + MoE weighted-sum combine */
kernel void swiglu_batch(global const float *restrict gate,
                         global const float *restrict up,
                         global float *restrict out,
                         unsigned int N) {
    unsigned int idx = __builtin_amdgcn_workgroup_id_x() * 256u + __builtin_amdgcn_workitem_id_x();
    if (idx < N) out[idx] = fast_silu(gate[idx]) * up[idx];
}

kernel void moe_combine_batch(global const float *restrict down_out,
                              global const float *restrict exp_w,
                              global const float *restrict sh_down,
                              global const float *restrict sh_gate,
                              global float *restrict block_out,
                              unsigned int D,
                              unsigned int top_k) {
    unsigned int t = __builtin_amdgcn_workgroup_id_y();
    unsigned int i = __builtin_amdgcn_workgroup_id_x() * 256u + __builtin_amdgcn_workitem_id_x();
    if (i >= D) return;
    float acc = sh_gate[t] * sh_down[(unsigned long)t * D + i];
    unsigned long base_sl = (unsigned long)t * top_k;
    for (unsigned int k = 0; k < top_k; k++) {
        acc = fma(exp_w[base_sl + k], down_out[(base_sl + k) * D + i], acc);
    }
    block_out[(unsigned long)t * D + i] = acc;
}
