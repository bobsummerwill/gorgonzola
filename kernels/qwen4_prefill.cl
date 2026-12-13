/*
 * Gorgonzola Batched WMMA Prefill Kernels for Qwen4-35B-A3B (gfx1151, -nogpulib).
 *
 * All linear projections use hardware RDNA 3.5 v_wmma_f32_16x16x16_f16 (64x64x64 tiles).
 * GDN recurrence keeps the 2 MB state matrix in VGPRs across the entire chunk T (64x BW cut).
 * MoE experts group tokens by expert ID so each active expert weight is read ONCE per chunk.
 */
#include "entry.h"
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
GZLA_KERNEL void gemm_q4_batch(global const unsigned char *restrict w_q4,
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
GZLA_KERNEL void gemm_q4a_batch(global const unsigned char *restrict w_q4a,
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
 * 3. WMMA F32 Prefill GEMM (Router / HC down_inject: arbitrary M, K%64==0)
 * ====================================================================== */
GZLA_KERNEL void gemm_f32_batch(global const float *restrict W,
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
            if (m0 < M) Y[(unsigned long)t0 * M + m0] = c00[i] * scale_out;
            if (m1 < M) Y[(unsigned long)t0 * M + m1] = c01[i] * scale_out;
        }
        if (t1 < T) {
            if (m0 < M) Y[(unsigned long)t1 * M + m0] = c10[i] * scale_out;
            if (m1 < M) Y[(unsigned long)t1 * M + m1] = c11[i] * scale_out;
        }
    }
}

static __attribute__((always_inline)) void unpack_q8_0_to_lds(global const unsigned char *blk, local half *dst) {
    float d = (float)(*(global const half *)blk);
    global const signed char *qs = (global const signed char *)(blk + 2);
    local half8 *dst8 = (local half8 *)dst;
    #pragma unroll
    for (unsigned int j = 0; j < 4u; j++) {
        unsigned int o = j * 8u;
        dst8[j] = (half8){
            (half)((float)qs[o+0u] * d), (half)((float)qs[o+1u] * d),
            (half)((float)qs[o+2u] * d), (half)((float)qs[o+3u] * d),
            (half)((float)qs[o+4u] * d), (half)((float)qs[o+5u] * d),
            (half)((float)qs[o+6u] * d), (half)((float)qs[o+7u] * d)
        };
    }
}

/* ======================================================================
 * 3b. WMMA Q8_0 Prefill GEMM: Y[T, M] = scale_out * X[T, K] * W_q8[M, K]^T
 * Supports any K multiple of 64 (320, 640, 2560, 5120, 6144, 10240).
 * ====================================================================== */
GZLA_KERNEL void gemm_q8_0_batch(global const unsigned char *restrict w_q8,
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

    unsigned int nb         = K >> 5;
    unsigned long row_stride = (unsigned long)nb * 34ul;
    unsigned int n_ktiles   = K >> 6;

    unsigned int t_local = tid >> 1;
    unsigned int x_koff  = (tid & 1u) * 32u;
    unsigned int m_local = tid & 63u;
    unsigned int w_half  = tid >> 6;
    unsigned int w_koff  = w_half * 32u;
    unsigned int t_glob  = wg_t + t_local;
    unsigned int m_glob  = wg_m + m_local;

    for (unsigned int kt = 0; kt < n_ktiles; kt++) {
        unsigned int k_base = kt << 6;
        {
            local half8 *dst8 = (local half8 *)(&X_lds[t_local][x_koff]);
            if (t_glob < T) {
                global const float4 *xp = (global const float4 *)(X + (unsigned long)t_glob * K + k_base + x_koff);
                #pragma unroll
                for (unsigned int j = 0; j < 4u; j++) {
                    float4 v0 = xp[2u * j + 0u];
                    float4 v1 = xp[2u * j + 1u];
                    dst8[j] = (half8){(half)v0.x,(half)v0.y,(half)v0.z,(half)v0.w,(half)v1.x,(half)v1.y,(half)v1.z,(half)v1.w};
                }
            } else {
                dst8[0]=(half8)((half)0.0f); dst8[1]=(half8)((half)0.0f);
                dst8[2]=(half8)((half)0.0f); dst8[3]=(half8)((half)0.0f);
            }
        }
        {
            local half *dst = &W_lds[m_local][w_koff];
            if (m_glob < M) {
                global const unsigned char *blk = w_q8 + (unsigned long)m_glob * row_stride + (unsigned long)((kt << 1) + w_half) * 34ul;
                unpack_q8_0_to_lds(blk, dst);
            } else {
                local half8 *dst8 = (local half8 *)dst;
                dst8[0]=(half8)((half)0.0f); dst8[1]=(half8)((half)0.0f);
                dst8[2]=(half8)((half)0.0f); dst8[3]=(half8)((half)0.0f);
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
 * 4. Batched Hyper-Connections (grid_y = T)
 * ====================================================================== */
GZLA_KERNEL void hc_rmsnorm_4_batch(global const float *restrict x,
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
GZLA_KERNEL void silu_extract_batch(global const float *restrict src,
                               global float *restrict dst,
                               unsigned int stride_in,
                               unsigned int N) {
    unsigned int t = __builtin_amdgcn_workgroup_id_y();
    unsigned int i = __builtin_amdgcn_workgroup_id_x() * 256u + __builtin_amdgcn_workitem_id_x();
    if (i < N) {
        dst[(unsigned long)t * N + i] = fast_silu(src[(unsigned long)t * stride_in + i]);
    }
}

GZLA_KERNEL void hc_pre_gate_mean_batch(global const float *restrict xn,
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

GZLA_KERNEL void hc_post_combine_batch(global float *restrict res_hc,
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
GZLA_KERNEL void ple_gate_norm_batch(global const float *restrict key,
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

GZLA_KERNEL void ple_dilated_conv_add_batch(global const float *restrict normed,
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
GZLA_KERNEL void gdn_conv_silu_l2_batch(global const float *restrict qkv_in,
                                   global float *restrict conv_state,
                                   global const float *restrict conv_w,
                                   global float *restrict conv_out,
                                   unsigned int n_qk_heads,
                                   float eps,
                                   unsigned int T,
                                   unsigned int in_stride,
                                   unsigned int conv_c) {
    unsigned int h    = __builtin_amdgcn_workgroup_id_x();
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
        unsigned long in_base  = (unsigned long)t * (unsigned long)in_stride + base;
        unsigned long out_base = (unsigned long)t * (unsigned long)conv_c    + base;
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
GZLA_KERNEL void gdn_recurrence_batch(global const float *restrict conv_out,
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

    unsigned long ba_stride   = (unsigned long)n_v_heads * 2ul;
    unsigned long k_off       = (unsigned long)n_k_heads * 128ul;
    unsigned long v_off       = k_off * 2ul;
    unsigned long out_stride  = (unsigned long)n_v_heads * 128ul;
    unsigned long conv_stride = v_off + out_stride;

    global float4 *s_ptr = state + ((unsigned long)h * 128ul + j) * 32ul;
    float4 sv = s_ptr[lane];

    for (unsigned int t = 0; t < T; t++) {
        global const float *ba_t = ba + (unsigned long)t * ba_stride;
        float bval  = fast_sigmoid(ba_t[h]);
        float gval  = fast_softplus(ba_t[n_v_heads + h] + dt_h) * a_h;
        float decay = fast_exp(gval);
        sv *= decay;

        global const float *co = conv_out + (unsigned long)t * conv_stride;
        float4 qv = ((global const float4 *)(co + (unsigned long)kh * 128ul))[lane];
        float4 kv = ((global const float4 *)(co + k_off + (unsigned long)kh * 128ul))[lane];
        float  vj = co[v_off + (unsigned long)h * 128ul + j];

        float pk    = fma(sv.x, kv.x, fma(sv.y, kv.y, fma(sv.z, kv.z, sv.w * kv.w)));
        float pred  = wave32_sum(pk);
        float delta = (vj - pred) * bval;
        sv = fma((float4)(delta), kv, sv);

        float pq = fma(sv.x, qv.x, fma(sv.y, qv.y, fma(sv.z, qv.z, sv.w * qv.w)));
        float o  = wave32_sum(pq) * 0.08838834764831844f;
        if (lane == 0u) {
            out[(unsigned long)t * out_stride + (unsigned long)h * 128ul + j] = o;
        }
    }
    s_ptr[lane] = sv;
}

GZLA_KERNEL void gdn_gated_rmsnorm_batch(global const float *restrict attn_out,
                                    global const float *restrict qkvz,
                                    global const float *restrict ssm_norm,
                                    global float *restrict final_out,
                                    unsigned int head_dim,
                                    float eps,
                                    unsigned int n_v_heads,
                                    unsigned int z_stride,
                                    unsigned int z_off) {
    unsigned int h    = __builtin_amdgcn_workgroup_id_x();
    unsigned int t    = __builtin_amdgcn_workgroup_id_y();
    unsigned int lane = __builtin_amdgcn_workitem_id_x();
    unsigned long out_stride = (unsigned long)n_v_heads * (unsigned long)head_dim;
    global const float *oh = attn_out  + (unsigned long)t * out_stride + (unsigned long)h * head_dim;
    global const float *zh = qkvz      + (unsigned long)t * (unsigned long)z_stride + (unsigned long)z_off + (unsigned long)h * head_dim;
    global float       *yh = final_out + (unsigned long)t * out_stride + (unsigned long)h * head_dim;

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
GZLA_KERNEL void qsa_qk_norm_rope_kv_batch(global const float *restrict q_full,
                                      global const float *restrict k_in,
                                      global const float *restrict v_in,
                                      global const float *restrict q_norm,
                                      global const float *restrict k_norm,
                                      global const float *restrict cos_tab,
                                      global const float *restrict sin_tab,
                                      global float *restrict q_out,
                                      global float *restrict gate_out,
                                      global half *restrict k_cache,
                                      global half *restrict v_cache,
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
        global half *kd = k_cache + kv_off;
        global half *vd = v_cache + kv_off;

        float ss = 0.0f;
        for (unsigned int i = lane; i < head_dim; i += 32u) {
            float v = ks[i];
            ss = fma(v, v, ss);
            vd[i] = (half)vs[i];
        }
        float inv_rms = __builtin_amdgcn_rsqf(wave32_sum(ss) / (float)head_dim + eps);
        if (lane < half_rot) {
            float x0 = ks[lane]            * inv_rms * k_norm[lane];
            float x1 = ks[lane + half_rot] * inv_rms * k_norm[lane + half_rot];
            float c  = ct[lane];
            float s  = st[lane];
            kd[lane]            = (half)(x0 * c - x1 * s);
            kd[lane + half_rot] = (half)(x0 * s + x1 * c);
        }
        for (unsigned int i = n_rot + lane; i < head_dim; i += 32u) {
            kd[i] = (half)(ks[i] * inv_rms * k_norm[i]);
        }
    }
}

/* FlashAttention-2 Split-D Double-Buffered WMMA (v_wmma_f32_16x16x16_f16_w32) GQA-8 prefill.
 * 1 WG (512 threads = 16 waves = 8 wave-pairs) handles all 8 Q heads of 1 KV head x 16 Q tokens
 * (128 Q vectors share every KV load from DRAM -> 2x less KV bandwidth vs Q_TILE=8!).
 * Each wave-pair splits head_dim=256 into two 128-dim halves (d_half=0,1) so Q[8] (64 VGPRs) +
 * acc[8] (64 VGPRs) stay 100% in VGPRs with ZERO private scratch and ZERO ds_bpermute for Q.
 * Double-buffered LDS (s_K[2], s_VT[2]) overlaps next-tile DRAM loads with current QK^T + PV.
 * Grid: grid_x = n_kv_head * 512, grid_y = ceil(T/16), wg_x = 512 */
GZLA_KERNEL __attribute__((amdgpu_flat_work_group_size(512, 512)))
void qsa_gqa_attn_gated_batch(global const float *restrict q,
                                     global const float *restrict gate,
                                     global const half *restrict k_cache,
                                     global const half *restrict v_cache,
                                     global float *restrict out,
                                     unsigned int n_head,
                                     unsigned int n_kv_head,
                                     unsigned int head_dim,
                                     unsigned int pos0,
                                     unsigned int T,
                                     float inv_sqrt_d) {
    /* 58.0 KB total LDS (< 64 KB CU limit): 16896 + 25088 + 8704 + 8704 = 59392 B */
    local half  s_K[2][16][264];
    local half  s_VT[2][16][392];   /* [buf][d_blk=0..15][d_in*24 + kt], 784 B/blk (16B-aligned) */
    local float s_S0[8][16][17];    /* d_half=0 partial QK^T scores */
    local float s_S1[8][16][17];    /* d_half=1 partial QK^T scores */

    unsigned int gqa     = n_head / n_kv_head;
    unsigned int n_qgrp  = (gqa + 7u) >> 3;
    unsigned int wg_x    = __builtin_amdgcn_workgroup_id_x();
    unsigned int kvh     = wg_x / n_qgrp;
    unsigned int qgrp    = wg_x - kvh * n_qgrp;
    unsigned int qt0     = __builtin_amdgcn_workgroup_id_y() * 16u;
    unsigned int tid     = __builtin_amdgcn_workitem_id_x();
    unsigned int wave_id = tid >> 5;       /* 0..15 */
    unsigned int pair_id = wave_id >> 1;   /* 0..7 (GQA Q-head index within group) */
    unsigned int q_local = qgrp * 8u + pair_id;
    unsigned int d_half  = wave_id & 1u;   /* 0: dims 0..127, 1: dims 128..255 */
    unsigned int lane    = tid & 31u;
    unsigned int lane16  = lane & 15u;     /* 0..15 (Q token offset within tile) */
    unsigned int lane_hi = lane >> 4;      /* 0 or 1 */
    if (kvh >= n_kv_head || qt0 >= T) return;

    unsigned int h       = kvh * gqa + q_local;
    unsigned int q_cnt   = (qt0 + 16u <= T) ? 16u : (T - qt0);
    unsigned int max_kv  = pos0 + qt0 + q_cnt;
    unsigned int q_pos   = pos0 + qt0 + lane16;
    unsigned int d_base  = d_half * 128u;

    /* Load 128 dims of Q for this wave's 16 query tokens into VGPRs (64 VGPRs) */
    half16 q_reg[8];
    if (q_local < gqa && lane16 < q_cnt) {
        unsigned long qoff = ((unsigned long)(qt0 + lane16) * n_head + h) * head_dim + d_base;
        global const float4 *qp = (global const float4 *)(q + qoff);
        #pragma unroll
        for (unsigned int db = 0; db < 8u; db++) {
            float4 v0 = qp[db * 4u + 0u];
            float4 v1 = qp[db * 4u + 1u];
            float4 v2 = qp[db * 4u + 2u];
            float4 v3 = qp[db * 4u + 3u];
            q_reg[db] = (half16){
                (half)v0.x, (half)v0.y, (half)v0.z, (half)v0.w,
                (half)v1.x, (half)v1.y, (half)v1.z, (half)v1.w,
                (half)v2.x, (half)v2.y, (half)v2.z, (half)v2.w,
                (half)v3.x, (half)v3.y, (half)v3.z, (half)v3.w
            };
            if ((db & 1u) == 1u) __builtin_amdgcn_sched_barrier(0);
        }
    } else {
        #pragma unroll
        for (unsigned int db = 0; db < 8u; db++) {
            q_reg[db] = (half16)((half)0.0f);
        }
    }

    float8 acc[8];
    #pragma unroll
    for (unsigned int db = 0; db < 8u; db++) acc[db] = (float8)(0.0f);
    float m_max = -1e30f;
    float l_sum = 0.0f;

    /* Cooperative load coordinates: 512 threads load 16 KV tokens x 256 dims = 512 half8s */
    unsigned int tl     = tid >> 5;           /* 0..15 */
    unsigned int dl     = (tid & 31u) << 3;   /* 0, 8, ..., 248 */
    unsigned int v_dblk = dl >> 4;            /* 0..15 */
    unsigned int v_din  = dl & 15u;           /* 0 or 8 */
    int peer_lane       = (int)((lane ^ 16u) * 4u);

    /* Prologue: load KV tile 0 into double-buffer slot 0 */
    {
        half8 kv8 = (half8)((half)0.0f);
        half8 vv8 = (half8)((half)0.0f);
        if (tl < max_kv) {
            unsigned long kv_off = ((unsigned long)tl * n_kv_head + kvh) * head_dim + dl;
            kv8 = *((global const half8 *)(k_cache + kv_off));
            vv8 = *((global const half8 *)(v_cache + kv_off));
        }
        *((local half8 *)(&s_K[0][tl][dl])) = kv8;
        s_VT[0][v_dblk][(v_din + 0u) * 24u + tl] = vv8.s0;
        s_VT[0][v_dblk][(v_din + 1u) * 24u + tl] = vv8.s1;
        s_VT[0][v_dblk][(v_din + 2u) * 24u + tl] = vv8.s2;
        s_VT[0][v_dblk][(v_din + 3u) * 24u + tl] = vv8.s3;
        s_VT[0][v_dblk][(v_din + 4u) * 24u + tl] = vv8.s4;
        s_VT[0][v_dblk][(v_din + 5u) * 24u + tl] = vv8.s5;
        s_VT[0][v_dblk][(v_din + 6u) * 24u + tl] = vv8.s6;
        s_VT[0][v_dblk][(v_din + 7u) * 24u + tl] = vv8.s7;
        __builtin_amdgcn_fence(__ATOMIC_ACQ_REL, "workgroup");
        __builtin_amdgcn_s_barrier();
    }

    unsigned int buf = 0u;
    for (unsigned int t0 = 0; t0 < max_kv; t0 += 16u) {
        unsigned int t_next = t0 + 16u;
        unsigned int nxt = buf ^ 1u;

        /* 1. Issue global prefetch of next KV tile (overlaps with QK^T + Softmax + PV) */
        half8 k_nxt = (half8)((half)0.0f);
        half8 v_nxt = (half8)((half)0.0f);
        if (t_next + tl < max_kv) {
            unsigned long kv_off = ((unsigned long)(t_next + tl) * n_kv_head + kvh) * head_dim + dl;
            k_nxt = *((global const half8 *)(k_cache + kv_off));
            v_nxt = *((global const half8 *)(v_cache + kv_off));
        }

        /* 2. QK^T partial dot product via 8 hardware WMMAs (A=K_tile, B=Q_reg) */
        float8 s_part = (float8)(0.0f);
        if (q_local < gqa) {
            /* QK^T partial dot product via 8 hardware WMMAs (2-deep LDS/WMMA schedule) */
            #pragma unroll
            for (unsigned int db = 0; db < 8u; db += 2u) {
                half16 k0 = load_half16_vec(&s_K[buf][lane16][d_base + (db + 0u) * 16u]);
                half16 k1 = load_half16_vec(&s_K[buf][lane16][d_base + (db + 1u) * 16u]);
                s_part = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(k0, q_reg[db + 0u], s_part);
                s_part = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(k1, q_reg[db + 1u], s_part);
                __builtin_amdgcn_sched_barrier(0);
            }
            if (d_half == 0u) {
                #pragma unroll
                for (unsigned int i = 0; i < 8u; i++) {
                    s_S0[pair_id][lane16][lane_hi + 2u * i] = s_part[i];
                }
            } else {
                #pragma unroll
                for (unsigned int i = 0; i < 8u; i++) {
                    s_S1[pair_id][lane16][lane_hi + 2u * i] = s_part[i];
                }
            }
        }
        __builtin_amdgcn_fence(__ATOMIC_ACQ_REL, "workgroup");
        __builtin_amdgcn_s_barrier();

        /* 3. Combine S_lo + S_hi, branchless online softmax, register P pack, and PV WMMA */
        if (q_local < gqa) {
            if (d_half == 0u) {
                #pragma unroll
                for (unsigned int i = 0; i < 8u; i++) {
                    s_part[i] += s_S1[pair_id][lane16][lane_hi + 2u * i];
                }
            } else {
                #pragma unroll
                for (unsigned int i = 0; i < 8u; i++) {
                    s_part[i] += s_S0[pair_id][lane16][lane_hi + 2u * i];
                }
            }

            float m_loc = -1e30f;
            if (t0 + 15u <= pos0 + qt0) {
                /* Uniform fast path: 99.9%+ of tiles at long context need zero causal mask */
                #pragma unroll
                for (unsigned int i = 0; i < 8u; i++) {
                    float sv = s_part[i] * inv_sqrt_d;
                    s_part[i] = sv;
                    if (sv > m_loc) m_loc = sv;
                }
            } else {
                #pragma unroll
                for (unsigned int i = 0; i < 8u; i++) {
                    unsigned int t_glob = t0 + lane_hi + 2u * i;
                    if (t_glob <= q_pos) {
                        float sv = s_part[i] * inv_sqrt_d;
                        s_part[i] = sv;
                        if (sv > m_loc) m_loc = sv;
                    } else {
                        s_part[i] = -1e30f;
                    }
                }
            }

            float m_other = as_float(__builtin_amdgcn_ds_bpermute(peer_lane, as_int(m_loc)));
            float m_tile  = (m_other > m_loc) ? m_other : m_loc;
            bool any_valid = (m_tile > -1e29f);
            float m_new   = (any_valid && m_tile > m_max) ? m_tile : m_max;
            float alpha   = (l_sum > 0.0f) ? (any_valid ? fast_exp(m_max - m_new) : 1.0f) : 0.0f;

            float l_loc = 0.0f;
            half p_h[8];
            #pragma unroll
            for (unsigned int i = 0; i < 8u; i++) {
                float pv = (s_part[i] > -1e29f) ? fast_exp(s_part[i] - m_new) : 0.0f;
                p_h[i] = (half)pv;
                l_loc += pv;
            }
            float l_other = as_float(__builtin_amdgcn_ds_bpermute(peer_lane, as_int(l_loc)));
            l_sum = fma(l_sum, alpha, l_loc + l_other);
            m_max = m_new;

            /* Rescale output accumulators ONCE per 16 KV tokens */
            float8 v_alpha = (float8)(alpha);
            #pragma unroll
            for (unsigned int db = 0; db < 8u; db++) {
                acc[db] *= v_alpha;
            }

            /* Exchange even/odd P probabilities across lane_hi=0/1 via 4 ds_bpermutes (0 LDS) */
            half2 my0 = (half2)(p_h[0], p_h[1]);
            half2 my1 = (half2)(p_h[2], p_h[3]);
            half2 my2 = (half2)(p_h[4], p_h[5]);
            half2 my3 = (half2)(p_h[6], p_h[7]);
            half2 ot0 = as_half2(__builtin_amdgcn_ds_bpermute(peer_lane, as_int(my0)));
            half2 ot1 = as_half2(__builtin_amdgcn_ds_bpermute(peer_lane, as_int(my1)));
            half2 ot2 = as_half2(__builtin_amdgcn_ds_bpermute(peer_lane, as_int(my2)));
            half2 ot3 = as_half2(__builtin_amdgcn_ds_bpermute(peer_lane, as_int(my3)));

            half2 ev0 = (lane_hi == 0u) ? my0 : ot0;
            half2 od0 = (lane_hi == 0u) ? ot0 : my0;
            half2 ev1 = (lane_hi == 0u) ? my1 : ot1;
            half2 od1 = (lane_hi == 0u) ? ot1 : my1;
            half2 ev2 = (lane_hi == 0u) ? my2 : ot2;
            half2 od2 = (lane_hi == 0u) ? ot2 : my2;
            half2 ev3 = (lane_hi == 0u) ? my3 : ot3;
            half2 od3 = (lane_hi == 0u) ? ot3 : my3;

            half16 p_vec = (half16){
                ev0.x, od0.x, ev0.y, od0.y,
                ev1.x, od1.x, ev1.y, od1.y,
                ev2.x, od2.x, ev2.y, od2.y,
                ev3.x, od3.x, ev3.y, od3.y
            };

            /* PV via 8 hardware WMMAs (1-deep schedule keeps VGPRs <= 192 for 8 waves/SIMD) */
            #pragma unroll
            for (unsigned int db = 0; db < 8u; db++) {
                unsigned int d_blk = d_half * 8u + db;
                half16 vt = load_half16_vec(&s_VT[buf][d_blk][lane16 * 24u]);
                acc[db] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(vt, p_vec, acc[db]);
                __builtin_amdgcn_sched_barrier(0);
            }
        }

        /* 4. Store prefetched next KV tile into alternate LDS slot & sync */
        if (t_next < max_kv) {
            *((local half8 *)(&s_K[nxt][tl][dl])) = k_nxt;
            s_VT[nxt][v_dblk][(v_din + 0u) * 24u + tl] = v_nxt.s0;
            s_VT[nxt][v_dblk][(v_din + 1u) * 24u + tl] = v_nxt.s1;
            s_VT[nxt][v_dblk][(v_din + 2u) * 24u + tl] = v_nxt.s2;
            s_VT[nxt][v_dblk][(v_din + 3u) * 24u + tl] = v_nxt.s3;
            s_VT[nxt][v_dblk][(v_din + 4u) * 24u + tl] = v_nxt.s4;
            s_VT[nxt][v_dblk][(v_din + 5u) * 24u + tl] = v_nxt.s5;
            s_VT[nxt][v_dblk][(v_din + 6u) * 24u + tl] = v_nxt.s6;
            s_VT[nxt][v_dblk][(v_din + 7u) * 24u + tl] = v_nxt.s7;
        }
        __builtin_amdgcn_fence(__ATOMIC_ACQ_REL, "workgroup");
        __builtin_amdgcn_s_barrier();
        buf = nxt;
    }

    /* Epilogue: normalize by 1/l_sum, apply sigmoid output gate, store out */
    if (q_local < gqa && lane16 < q_cnt) {
        unsigned long qoff = ((unsigned long)(qt0 + lane16) * n_head + h) * head_dim + d_base;
        global const float *gh = gate + qoff;
        global float       *oh = out  + qoff;
        float inv_l = 1.0f / l_sum;
        #pragma unroll
        for (unsigned int db = 0; db < 8u; db++) {
            #pragma unroll
            for (unsigned int i = 0; i < 8u; i++) {
                unsigned int idx = db * 16u + lane_hi + 2u * i;
                oh[idx] = (acc[db][i] * inv_l) * fast_sigmoid(gh[idx]);
            }
        }
    }
}

/* ======================================================================
 * 8. Batched MoE Routing, Expert Grouping & Grouped Expert GEMM
 * ====================================================================== */
GZLA_KERNEL void moe_topk_softmax_shexp_batch(global const float *restrict router_logits,
                                         global const float4 *restrict w_shexp,
                                         global const float4 *restrict x,
                                         global unsigned int *restrict exp_ids,
                                         global float *restrict exp_w,
                                         global float *restrict sh_gate_out,
                                         unsigned int n_expert,
                                         unsigned int top_k,
                                         unsigned int K, global unsigned int *fault) {
    unsigned int t    = __builtin_amdgcn_workgroup_id_y();
    unsigned int lane = __builtin_amdgcn_workitem_id_x();

    global const float4 *xt = x + (unsigned long)t * (K >> 2);
    float d = 0.0f;
    for (unsigned int i = lane; i < (K >> 2); i += 32u) {
        float4 a = w_shexp[i], b = xt[i];
        d = fma(a.x, b.x, fma(a.y, b.y, fma(a.z, b.z, fma(a.w, b.w, d))));
    }
    float sh_logit = checked_f32(wave32_sum(d), fault);
    if (lane == 0u) sh_gate_out[t] = fast_sigmoid(sh_logit);

    global const float *rl = router_logits + (unsigned long)t * n_expert;
    float v[16];
    float lmax = -__FLT_MAX__;
    #pragma unroll
    for (unsigned int j = 0; j < 16u; j++) {
        unsigned int idx = lane + j * 32u;
        v[j] = (idx < n_expert) ? checked_f32(rl[idx], fault) : -__FLT_MAX__;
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
    for (unsigned int j = 0; j < 16u; j++) {
        v[j] = ((lane + j * 32u) < n_expert) ? fast_exp(v[j] - m) : 0.0f;
        lsum += v[j];
    }
    float inv_sum = 1.0f / wave32_sum(lsum);
    #pragma unroll
    for (unsigned int j = 0; j < 16u; j++) {
        float prob = v[j] * inv_sum;
        v[j] = lane + j * 32u < n_expert ? checked_f32(prob, fault) : -2.0f;
    }

    global unsigned int *eid_t = exp_ids + (unsigned long)t * top_k;
    global float        *ew_t  = exp_w   + (unsigned long)t * top_k;
    float top_sum = 0.0f;
    for (unsigned int k = 0; k < top_k; k++) {
        float lb = -1.0f;
        unsigned int lj = 0u;
        #pragma unroll
        for (unsigned int j = 0; j < 16u; j++) {
            if (v[j] > lb) { lb = v[j]; lj = j; }
        }
        float gb = lb;
        gb = fmax(gb, as_float(__builtin_amdgcn_ds_bpermute((int)((lane ^ 16u) * 4u), as_int(gb))));
        gb = fmax(gb, as_float(__builtin_amdgcn_ds_bpermute((int)((lane ^  8u) * 4u), as_int(gb))));
        gb = fmax(gb, as_float(__builtin_amdgcn_ds_bpermute((int)((lane ^  4u) * 4u), as_int(gb))));
        gb = fmax(gb, as_float(__builtin_amdgcn_ds_bpermute((int)((lane ^  2u) * 4u), as_int(gb))));
        gb = fmax(gb, as_float(__builtin_amdgcn_ds_bpermute((int)((lane ^  1u) * 4u), as_int(gb))));
        unsigned int mask = (unsigned int)__builtin_amdgcn_ballot_w32(lb == gb);
        unsigned int win_lane = (unsigned int)__builtin_ctz(mask);
        unsigned int li = lane + lj * 32u;
        unsigned int win_id = (unsigned int)__builtin_amdgcn_ds_bpermute((int)(win_lane * 4u), (int)li);
        if (lane == 0u) {
            eid_t[k] = win_id;
            ew_t[k]  = gb;
        }
        top_sum += gb;
        if (lane == win_lane) {
            #pragma unroll
            for (unsigned int j = 0; j < 16u; j++) {
                if (j == lj) v[j] = -1.0f;
            }
        }
    }
    if (lane == 0u) {
        float inv_top = (top_sum > 0.0f) ? (1.0f / top_sum) : 1.0f;
        for (unsigned int k = 0; k < top_k; k++) {
            ew_t[k] *= inv_top;
        }
    }
}

/* Group T*8 routed slots by expert ID (1 WG x 256 threads -> runs in ~2 us) */
GZLA_KERNEL void moe_group_experts(global const unsigned int *restrict exp_ids,
                              global unsigned int *restrict exp_off,
                              global unsigned int *restrict sorted_slots,
                              unsigned int n_slots,
                              unsigned int n_expert) {
    local unsigned int cnt[512];
    local unsigned int off[513];
    unsigned int tid = __builtin_amdgcn_workitem_id_x();
    for (unsigned int e = tid; e < n_expert; e += 256u) cnt[e] = 0u;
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

/* WMMA Grouped MoE Gate+Up+SwiGLU (Q4_0, 64 rows/WG x up to 32 tokens/pass, wg_x=128).
 * Unpacks active expert gate & up weights ONCE per 32-token tile, caches X in LDS (64x fewer
 * X global loads), computes Gate+Up via v_wmma_f32_16x16x16_f16_w32, fuses SwiGLU in VGPRs,
 * and writes coalesced 16-lane contiguous rows to act_out.
 * Grid: grid_x = ((F+63)/64)*128, grid_y = n_expert (256), wg_x = 128 */
GZLA_KERNEL void moe_gate_up_grouped_q4(global const unsigned char *restrict w_gate_exps,
                                   global const unsigned char *restrict w_up_exps,
                                   global const float4 *restrict x,
                                   global const unsigned int *restrict exp_off,
                                   global const unsigned int *restrict sorted_slots,
                                   global float *restrict act_out,
                                   unsigned int F,
                                   unsigned int K,
                                   unsigned int top_k) {
    local half X_lds[32][72];
    local half Wg_lds[64][72];
    local half Wu_lds[64][72];
    local unsigned int s_slots[32];
    local unsigned int s_toks[32];

    unsigned int e  = __builtin_amdgcn_workgroup_id_y();
    unsigned int s0 = exp_off[e];
    unsigned int s1 = exp_off[e + 1u];
    if (s0 >= s1) return;

    unsigned int tid     = __builtin_amdgcn_workitem_id_x();
    unsigned int wave_id = tid >> 5;       /* 0..3 */
    unsigned int lane    = tid & 31u;
    unsigned int lane16  = lane & 15u;
    unsigned int lane_hi = lane >> 4;
    unsigned int wg_f    = __builtin_amdgcn_workgroup_id_x() * 64u;

    unsigned int lg2L      = (K == 256u) ? 3u : ((K == 512u) ? 4u : 5u);
    unsigned int L         = 1u << lg2L;
    unsigned int L_mask    = L - 1u;
    unsigned int sb_bytes  = L * 20u;
    unsigned int q_off     = L * 4u;
    unsigned int n_sb      = K >> (lg2L + 5u);
    unsigned long row_bytes = (unsigned long)n_sb * sb_bytes;
    unsigned long exp_bytes = (unsigned long)F * row_bytes;
    global const unsigned char *eg = w_gate_exps + (unsigned long)e * exp_bytes;
    global const unsigned char *eu = w_up_exps   + (unsigned long)e * exp_bytes;
    unsigned int n_ktiles  = K >> 6;
    unsigned int k4        = K >> 2;

    /* Cooperative load coordinates */
    unsigned int x_row   = tid >> 2;             /* 0..31 */
    unsigned int x_col   = (tid & 3u) * 16u;     /* 0, 16, 32, 48 */
    unsigned int m_local = tid & 63u;            /* 0..63 */
    unsigned int w_half  = tid >> 6;             /* 0 or 1 */
    unsigned int w_koff  = w_half * 32u;
    unsigned int f_glob  = wg_f + m_local;

    for (unsigned int p = s0; p < s1; p += 32u) {
        unsigned int n_cur = (s1 - p < 32u) ? (s1 - p) : 32u;
        if (tid < n_cur) {
            unsigned int sl = sorted_slots[p + tid];
            s_slots[tid] = sl;
            s_toks[tid]  = sl / top_k;
        }
        __builtin_amdgcn_fence(__ATOMIC_ACQ_REL, "workgroup");
        __builtin_amdgcn_s_barrier();

        float8 cg0 = (float8)(0.0f), cu0 = (float8)(0.0f);
        float8 cg1 = (float8)(0.0f), cu1 = (float8)(0.0f);

        for (unsigned int kt = 0; kt < n_ktiles; kt++) {
            unsigned int k_base = kt << 6;
            /* Load 32x64 X tile -> FP16 in LDS (4 float4s = 2 half8s per thread) */
            local half8 *xdst = (local half8 *)(&X_lds[x_row][x_col]);
            if (x_row < n_cur) {
                global const float4 *xp = x + (unsigned long)s_toks[x_row] * k4 + ((k_base + x_col) >> 2);
                float4 v0 = xp[0], v1 = xp[1], v2 = xp[2], v3 = xp[3];
                xdst[0] = (half8){(half)v0.x, (half)v0.y, (half)v0.z, (half)v0.w,
                                  (half)v1.x, (half)v1.y, (half)v1.z, (half)v1.w};
                xdst[1] = (half8){(half)v2.x, (half)v2.y, (half)v2.z, (half)v2.w,
                                  (half)v3.x, (half)v3.y, (half)v3.z, (half)v3.w};
            } else {
                xdst[0] = (half8)((half)0.0f);
                xdst[1] = (half8)((half)0.0f);
            }

            /* Unpack 64x64 Gate + Up Q4_0 weights -> FP16 in LDS */
            unsigned int g_idx = (kt << 1) + w_half;
            unsigned int sb    = g_idx >> lg2L;
            unsigned int lg    = g_idx & L_mask;
            local half *dg = &Wg_lds[m_local][w_koff];
            local half *du = &Wu_lds[m_local][w_koff];
            if (f_glob < F) {
                global const unsigned char *sbg = eg + (unsigned long)f_glob * row_bytes + (unsigned long)sb * sb_bytes;
                float sg = ((global const float *)sbg)[lg];
                uint4 qg = ((global const uint4 *)(sbg + q_off))[lg];
                unpack_s4_to_half8(qg.x, sg, dg +  0u);
                unpack_s4_to_half8(qg.y, sg, dg +  8u);
                unpack_s4_to_half8(qg.z, sg, dg + 16u);
                unpack_s4_to_half8(qg.w, sg, dg + 24u);

                global const unsigned char *sbu = eu + (unsigned long)f_glob * row_bytes + (unsigned long)sb * sb_bytes;
                float su = ((global const float *)sbu)[lg];
                uint4 qu = ((global const uint4 *)(sbu + q_off))[lg];
                unpack_s4_to_half8(qu.x, su, du +  0u);
                unpack_s4_to_half8(qu.y, su, du +  8u);
                unpack_s4_to_half8(qu.z, su, du + 16u);
                unpack_s4_to_half8(qu.w, su, du + 24u);
            } else {
                local half8 *dg8 = (local half8 *)dg;
                local half8 *du8 = (local half8 *)du;
                dg8[0] = (half8)((half)0.0f); dg8[1] = (half8)((half)0.0f);
                dg8[2] = (half8)((half)0.0f); dg8[3] = (half8)((half)0.0f);
                du8[0] = (half8)((half)0.0f); du8[1] = (half8)((half)0.0f);
                du8[2] = (half8)((half)0.0f); du8[3] = (half8)((half)0.0f);
            }

            __builtin_amdgcn_fence(__ATOMIC_ACQ_REL, "workgroup");
            __builtin_amdgcn_s_barrier();

            unsigned int wave_f = wave_id * 16u;
            #pragma unroll
            for (unsigned int kk = 0; kk < 64u; kk += 16u) {
                half16 a0 = load_half16_vec(&X_lds[lane16][kk]);
                half16 bg = load_half16_vec(&Wg_lds[wave_f + lane16][kk]);
                half16 bu = load_half16_vec(&Wu_lds[wave_f + lane16][kk]);
                cg0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, bg, cg0);
                cu0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, bu, cu0);
                if (n_cur > 16u) {
                    half16 a1 = load_half16_vec(&X_lds[16u + lane16][kk]);
                    cg1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, bg, cg1);
                    cu1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, bu, cu1);
                }
            }

            __builtin_amdgcn_fence(__ATOMIC_ACQ_REL, "workgroup");
            __builtin_amdgcn_s_barrier();
        }

        unsigned int f_out = wg_f + wave_id * 16u + lane16;
        if (f_out < F) {
            #pragma unroll
            for (unsigned int i = 0; i < 8u; i++) {
                unsigned int t0 = lane_hi + 2u * i;
                if (t0 < n_cur) {
                    act_out[(unsigned long)s_slots[t0] * F + f_out] = fast_silu(cg0[i]) * cu0[i];
                }
            }
            if (n_cur > 16u) {
                #pragma unroll
                for (unsigned int i = 0; i < 8u; i++) {
                    unsigned int t1 = 16u + lane_hi + 2u * i;
                    if (t1 < n_cur) {
                        act_out[(unsigned long)s_slots[t1] * F + f_out] = fast_silu(cg1[i]) * cu1[i];
                    }
                }
            }
        }
        __builtin_amdgcn_fence(__ATOMIC_ACQ_REL, "workgroup");
        __builtin_amdgcn_s_barrier();
    }
}

/* WMMA Grouped MoE Down (Q4_0, K=F=512, 64 rows/WG x up to 32 tokens/pass, wg_x=128).
 * Grid: grid_x = ((D+63)/64)*128, grid_y = n_expert (256), wg_x = 128 */
GZLA_KERNEL void moe_down_grouped_q4(global const unsigned char *restrict w_down_exps,
                                global const float4 *restrict act_exps,
                                global const unsigned int *restrict exp_off,
                                global const unsigned int *restrict sorted_slots,
                                global float *restrict down_out,
                                unsigned int D,
                                unsigned int F) {
    local half X_lds[32][72];
    local half W_lds[64][72];
    local unsigned int s_slots[32];

    unsigned int e  = __builtin_amdgcn_workgroup_id_y();
    unsigned int s0 = exp_off[e];
    unsigned int s1 = exp_off[e + 1u];
    if (s0 >= s1) return;

    unsigned int tid     = __builtin_amdgcn_workitem_id_x();
    unsigned int wave_id = tid >> 5;
    unsigned int lane    = tid & 31u;
    unsigned int lane16  = lane & 15u;
    unsigned int lane_hi = lane >> 4;
    unsigned int wg_d    = __builtin_amdgcn_workgroup_id_x() * 64u;

    unsigned int lg2L      = (F == 256u) ? 3u : ((F == 512u) ? 4u : 5u);
    unsigned int L         = 1u << lg2L;
    unsigned int L_mask    = L - 1u;
    unsigned int sb_bytes  = L * 20u;
    unsigned int q_off     = L * 4u;
    unsigned int n_sb      = F >> (lg2L + 5u);
    unsigned long row_bytes = (unsigned long)n_sb * sb_bytes;
    unsigned long exp_bytes = (unsigned long)D * row_bytes;
    global const unsigned char *ed = w_down_exps + (unsigned long)e * exp_bytes;
    unsigned int n_ktiles  = F >> 6;
    unsigned int f4        = F >> 2;

    unsigned int x_row   = tid >> 2;
    unsigned int x_col   = (tid & 3u) * 16u;
    unsigned int m_local = tid & 63u;
    unsigned int w_half  = tid >> 6;
    unsigned int w_koff  = w_half * 32u;
    unsigned int d_glob  = wg_d + m_local;

    for (unsigned int p = s0; p < s1; p += 32u) {
        unsigned int n_cur = (s1 - p < 32u) ? (s1 - p) : 32u;
        if (tid < n_cur) s_slots[tid] = sorted_slots[p + tid];
        __builtin_amdgcn_fence(__ATOMIC_ACQ_REL, "workgroup");
        __builtin_amdgcn_s_barrier();

        float8 c0 = (float8)(0.0f), c1 = (float8)(0.0f);

        for (unsigned int kt = 0; kt < n_ktiles; kt++) {
            unsigned int k_base = kt << 6;
            local half8 *xdst = (local half8 *)(&X_lds[x_row][x_col]);
            if (x_row < n_cur) {
                global const float4 *xp = act_exps + (unsigned long)s_slots[x_row] * f4 + ((k_base + x_col) >> 2);
                float4 v0 = xp[0], v1 = xp[1], v2 = xp[2], v3 = xp[3];
                xdst[0] = (half8){(half)v0.x, (half)v0.y, (half)v0.z, (half)v0.w,
                                  (half)v1.x, (half)v1.y, (half)v1.z, (half)v1.w};
                xdst[1] = (half8){(half)v2.x, (half)v2.y, (half)v2.z, (half)v2.w,
                                  (half)v3.x, (half)v3.y, (half)v3.z, (half)v3.w};
            } else {
                xdst[0] = (half8)((half)0.0f);
                xdst[1] = (half8)((half)0.0f);
            }

            unsigned int g_idx = (kt << 1) + w_half;
            unsigned int sb    = g_idx >> lg2L;
            unsigned int lg    = g_idx & L_mask;
            local half *dw = &W_lds[m_local][w_koff];
            if (d_glob < D) {
                global const unsigned char *sbp = ed + (unsigned long)d_glob * row_bytes + (unsigned long)sb * sb_bytes;
                float s = ((global const float *)sbp)[lg];
                uint4 q = ((global const uint4 *)(sbp + q_off))[lg];
                unpack_s4_to_half8(q.x, s, dw +  0u);
                unpack_s4_to_half8(q.y, s, dw +  8u);
                unpack_s4_to_half8(q.z, s, dw + 16u);
                unpack_s4_to_half8(q.w, s, dw + 24u);
            } else {
                local half8 *dw8 = (local half8 *)dw;
                dw8[0] = (half8)((half)0.0f); dw8[1] = (half8)((half)0.0f);
                dw8[2] = (half8)((half)0.0f); dw8[3] = (half8)((half)0.0f);
            }

            __builtin_amdgcn_fence(__ATOMIC_ACQ_REL, "workgroup");
            __builtin_amdgcn_s_barrier();

            unsigned int wave_d = wave_id * 16u;
            #pragma unroll
            for (unsigned int kk = 0; kk < 64u; kk += 16u) {
                half16 a0 = load_half16_vec(&X_lds[lane16][kk]);
                half16 b0 = load_half16_vec(&W_lds[wave_d + lane16][kk]);
                c0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b0, c0);
                if (n_cur > 16u) {
                    half16 a1 = load_half16_vec(&X_lds[16u + lane16][kk]);
                    c1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b0, c1);
                }
            }

            __builtin_amdgcn_fence(__ATOMIC_ACQ_REL, "workgroup");
            __builtin_amdgcn_s_barrier();
        }

        unsigned int d_out = wg_d + wave_id * 16u + lane16;
        if (d_out < D) {
            #pragma unroll
            for (unsigned int i = 0; i < 8u; i++) {
                unsigned int t0 = lane_hi + 2u * i;
                if (t0 < n_cur) down_out[(unsigned long)s_slots[t0] * D + d_out] = c0[i];
            }
            if (n_cur > 16u) {
                #pragma unroll
                for (unsigned int i = 0; i < 8u; i++) {
                    unsigned int t1 = 16u + lane_hi + 2u * i;
                    if (t1 < n_cur) down_out[(unsigned long)s_slots[t1] * D + d_out] = c1[i];
                }
            }
        }
        __builtin_amdgcn_fence(__ATOMIC_ACQ_REL, "workgroup");
        __builtin_amdgcn_s_barrier();
    }
}

/* WMMA Grouped MoE Down (Q4_1, K=F=512, 64 rows/WG x up to 32 tokens/pass, wg_x=128) for layers 0..4 */
GZLA_KERNEL void moe_down_grouped_q4a(global const unsigned char *restrict w_down_exps,
                                 global const float4 *restrict act_exps,
                                 global const unsigned int *restrict exp_off,
                                 global const unsigned int *restrict sorted_slots,
                                 global float *restrict down_out,
                                 unsigned int D,
                                 unsigned int F) {
    local half X_lds[32][72];
    local half W_lds[64][72];
    local unsigned int s_slots[32];

    unsigned int e  = __builtin_amdgcn_workgroup_id_y();
    unsigned int s0 = exp_off[e];
    unsigned int s1 = exp_off[e + 1u];
    if (s0 >= s1) return;

    unsigned int tid     = __builtin_amdgcn_workitem_id_x();
    unsigned int wave_id = tid >> 5;
    unsigned int lane    = tid & 31u;
    unsigned int lane16  = lane & 15u;
    unsigned int lane_hi = lane >> 4;
    unsigned int wg_d    = __builtin_amdgcn_workgroup_id_x() * 64u;

    unsigned int lg2L      = (F == 256u) ? 3u : ((F == 512u) ? 4u : 5u);
    unsigned int L         = 1u << lg2L;
    unsigned int L_mask    = L - 1u;
    unsigned int sb_bytes  = L * 24u;
    unsigned int m_off     = L * 4u;
    unsigned int q_off     = L * 8u;
    unsigned int n_sb      = F >> (lg2L + 5u);
    unsigned long row_bytes = (unsigned long)n_sb * sb_bytes;
    unsigned long exp_bytes = (unsigned long)D * row_bytes;
    global const unsigned char *ed = w_down_exps + (unsigned long)e * exp_bytes;
    unsigned int n_ktiles  = F >> 6;
    unsigned int f4        = F >> 2;

    unsigned int x_row   = tid >> 2;
    unsigned int x_col   = (tid & 3u) * 16u;
    unsigned int m_local = tid & 63u;
    unsigned int w_half  = tid >> 6;
    unsigned int w_koff  = w_half * 32u;
    unsigned int d_glob  = wg_d + m_local;

    for (unsigned int p = s0; p < s1; p += 32u) {
        unsigned int n_cur = (s1 - p < 32u) ? (s1 - p) : 32u;
        if (tid < n_cur) s_slots[tid] = sorted_slots[p + tid];
        __builtin_amdgcn_fence(__ATOMIC_ACQ_REL, "workgroup");
        __builtin_amdgcn_s_barrier();

        float8 c0 = (float8)(0.0f), c1 = (float8)(0.0f);

        for (unsigned int kt = 0; kt < n_ktiles; kt++) {
            unsigned int k_base = kt << 6;
            local half8 *xdst = (local half8 *)(&X_lds[x_row][x_col]);
            if (x_row < n_cur) {
                global const float4 *xp = act_exps + (unsigned long)s_slots[x_row] * f4 + ((k_base + x_col) >> 2);
                float4 v0 = xp[0], v1 = xp[1], v2 = xp[2], v3 = xp[3];
                xdst[0] = (half8){(half)v0.x, (half)v0.y, (half)v0.z, (half)v0.w,
                                  (half)v1.x, (half)v1.y, (half)v1.z, (half)v1.w};
                xdst[1] = (half8){(half)v2.x, (half)v2.y, (half)v2.z, (half)v2.w,
                                  (half)v3.x, (half)v3.y, (half)v3.z, (half)v3.w};
            } else {
                xdst[0] = (half8)((half)0.0f);
                xdst[1] = (half8)((half)0.0f);
            }

            unsigned int g_idx = (kt << 1) + w_half;
            unsigned int sb    = g_idx >> lg2L;
            unsigned int lg    = g_idx & L_mask;
            local half *dw = &W_lds[m_local][w_koff];
            if (d_glob < D) {
                global const unsigned char *sbp = ed + (unsigned long)d_glob * row_bytes + (unsigned long)sb * sb_bytes;
                float s  = ((global const float *)sbp)[lg];
                float mn = ((global const float *)(sbp + m_off))[lg];
                uint4 q  = ((global const uint4 *)(sbp + q_off))[lg];
                unpack_u4_to_half8(q.x, s, mn, dw +  0u);
                unpack_u4_to_half8(q.y, s, mn, dw +  8u);
                unpack_u4_to_half8(q.z, s, mn, dw + 16u);
                unpack_u4_to_half8(q.w, s, mn, dw + 24u);
            } else {
                local half8 *dw8 = (local half8 *)dw;
                dw8[0] = (half8)((half)0.0f); dw8[1] = (half8)((half)0.0f);
                dw8[2] = (half8)((half)0.0f); dw8[3] = (half8)((half)0.0f);
            }

            __builtin_amdgcn_fence(__ATOMIC_ACQ_REL, "workgroup");
            __builtin_amdgcn_s_barrier();

            unsigned int wave_d = wave_id * 16u;
            #pragma unroll
            for (unsigned int kk = 0; kk < 64u; kk += 16u) {
                half16 a0 = load_half16_vec(&X_lds[lane16][kk]);
                half16 b0 = load_half16_vec(&W_lds[wave_d + lane16][kk]);
                c0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b0, c0);
                if (n_cur > 16u) {
                    half16 a1 = load_half16_vec(&X_lds[16u + lane16][kk]);
                    c1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b0, c1);
                }
            }

            __builtin_amdgcn_fence(__ATOMIC_ACQ_REL, "workgroup");
            __builtin_amdgcn_s_barrier();
        }

        unsigned int d_out = wg_d + wave_id * 16u + lane16;
        if (d_out < D) {
            #pragma unroll
            for (unsigned int i = 0; i < 8u; i++) {
                unsigned int t0 = lane_hi + 2u * i;
                if (t0 < n_cur) down_out[(unsigned long)s_slots[t0] * D + d_out] = c0[i];
            }
            if (n_cur > 16u) {
                #pragma unroll
                for (unsigned int i = 0; i < 8u; i++) {
                    unsigned int t1 = 16u + lane_hi + 2u * i;
                    if (t1 < n_cur) down_out[(unsigned long)s_slots[t1] * D + d_out] = c1[i];
                }
            }
        }
        __builtin_amdgcn_fence(__ATOMIC_ACQ_REL, "workgroup");
        __builtin_amdgcn_s_barrier();
    }
}

/* Shared-expert SwiGLU + MoE weighted-sum combine */
GZLA_KERNEL void swiglu_batch(global const float *restrict gate,
                         global const float *restrict up,
                         global float *restrict out,
                         unsigned int N) {
    unsigned int idx = __builtin_amdgcn_workgroup_id_x() * 256u + __builtin_amdgcn_workitem_id_x();
    if (idx < N) out[idx] = fast_silu(gate[idx]) * up[idx];
}

GZLA_KERNEL void moe_combine_batch(global const float *restrict down_out,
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

/* ======================================================================
 * 9. MTP Verify Checkpoint Kernels (save per-step PLE/GDN state for rollback)
 * ====================================================================== */

GZLA_KERNEL void ple_dilated_conv_add_batch_ckpt(global const float *restrict normed,
                                            global const float *restrict gated,
                                            global float *restrict conv_state,
                                            global const float *restrict conv_w,
                                            global float *restrict res_hc,
                                            global float *restrict ckpt_out,
                                            unsigned int C,
                                            unsigned int T) {
    unsigned int ch = __builtin_amdgcn_workgroup_id_x() * 256u + __builtin_amdgcn_workitem_id_x();
    if (ch >= C) return;
    global float *st = conv_state + (unsigned long)ch * 9ul;
    global const float *w = conv_w + (unsigned long)ch * 4ul;
    float s0 = st[0], s1 = st[1], s2 = st[2], s3 = st[3], s4 = st[4];
    float s5 = st[5], s6 = st[6], s7 = st[7], s8 = st[8];
    float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];
    unsigned long step_stride = (unsigned long)C * 9ul;
    for (unsigned int t = 0; t < T; t++) {
        unsigned long off = (unsigned long)t * C + ch;
        float x = normed[off];
        float y = fma(w0, s0, fma(w1, s3, fma(w2, s6, w3 * x)));
        s0 = s1; s1 = s2; s2 = s3; s3 = s4; s4 = s5; s5 = s6; s6 = s7; s7 = s8; s8 = x;
        res_hc[off] += gated[off] + fast_silu(y);
        global float *ck = ckpt_out + (unsigned long)t * step_stride + (unsigned long)ch * 9ul;
        ck[0]=s0; ck[1]=s1; ck[2]=s2; ck[3]=s3; ck[4]=s4; ck[5]=s5; ck[6]=s6; ck[7]=s7; ck[8]=s8;
    }
    st[0]=s0; st[1]=s1; st[2]=s2; st[3]=s3; st[4]=s4; st[5]=s5; st[6]=s6; st[7]=s7; st[8]=s8;
}

GZLA_KERNEL void gdn_conv_silu_l2_batch_ckpt(global const float *restrict qkv_in,
                                        global float *restrict conv_state,
                                        global const float *restrict conv_w,
                                        global float *restrict conv_out,
                                        global float *restrict ckpt_out,
                                        unsigned int n_qk_heads,
                                        float eps,
                                        unsigned int T,
                                        unsigned int in_stride,
                                        unsigned int conv_c) {
    unsigned int h    = __builtin_amdgcn_workgroup_id_x();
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
    unsigned long step_stride = (unsigned long)conv_c * 3ul;
    for (unsigned int t = 0; t < T; t++) {
        float vals[4];
        float ss = 0.0f;
        unsigned long in_base  = (unsigned long)t * (unsigned long)in_stride + base;
        unsigned long out_base = (unsigned long)t * (unsigned long)conv_c    + base;
        #pragma unroll
        for (unsigned int k = 0; k < 4u; k++) {
            unsigned int idx = lane + k * 32u;
            float x = qkv_in[in_base + idx];
            float y = fma(w0[k], h0[k], fma(w1[k], h1[k], fma(w2[k], h2[k], w3[k] * x)));
            h0[k] = h1[k]; h1[k] = h2[k]; h2[k] = x;
            float v = fast_silu(y);
            vals[k] = v;
            ss = fma(v, v, ss);
            unsigned int ch = base + idx;
            global float *ck = ckpt_out + (unsigned long)t * step_stride + (unsigned long)ch * 3ul;
            ck[0] = h0[k]; ck[1] = h1[k]; ck[2] = h2[k];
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

GZLA_KERNEL void gdn_recurrence_batch_ckpt(global const float *restrict conv_out,
                                      global const float *restrict ba,
                                      global const float *restrict ssm_dt,
                                      global const float *restrict ssm_a,
                                      global float4 *restrict state,
                                      global float *restrict out,
                                      global float4 *restrict ckpt_out,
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

    unsigned long ba_stride   = (unsigned long)n_v_heads * 2ul;
    unsigned long k_off       = (unsigned long)n_k_heads * 128ul;
    unsigned long v_off       = k_off * 2ul;
    unsigned long out_stride  = (unsigned long)n_v_heads * 128ul;
    unsigned long conv_stride = v_off + out_stride;

    unsigned long row_off = ((unsigned long)h * 128ul + j) * 32ul;
    unsigned long step_stride = (unsigned long)n_v_heads * 128ul * 32ul;
    global float4 *s_ptr = state + row_off;
    float4 sv = s_ptr[lane];

    for (unsigned int t = 0; t < T; t++) {
        global const float *ba_t = ba + (unsigned long)t * ba_stride;
        float bval  = fast_sigmoid(ba_t[h]);
        float gval  = fast_softplus(ba_t[n_v_heads + h] + dt_h) * a_h;
        float decay = fast_exp(gval);
        sv *= decay;

        global const float *co = conv_out + (unsigned long)t * conv_stride;
        float4 qv = ((global const float4 *)(co + (unsigned long)kh * 128ul))[lane];
        float4 kv = ((global const float4 *)(co + k_off + (unsigned long)kh * 128ul))[lane];
        float  vj = co[v_off + (unsigned long)h * 128ul + j];

        float pk    = fma(sv.x, kv.x, fma(sv.y, kv.y, fma(sv.z, kv.z, sv.w * kv.w)));
        float pred  = wave32_sum(pk);
        float delta = (vj - pred) * bval;
        sv = fma((float4)(delta), kv, sv);

        ckpt_out[(unsigned long)t * step_stride + row_off + lane] = sv;

        float pq = fma(sv.x, qv.x, fma(sv.y, qv.y, fma(sv.z, qv.z, sv.w * qv.w)));
        float o  = wave32_sum(pq) * 0.08838834764831844f;
        if (lane == 0u) {
            out[(unsigned long)t * out_stride + (unsigned long)h * 128ul + j] = o;
        }
    }
    s_ptr[lane] = sv;
}

/* ======================================================================
 * 10. WMMA Grouped MoE Kernels for Q8_0 / Q4_K / Q5_K / Q5_1 (Flash-Next)
 * ====================================================================== */

static __attribute__((always_inline)) void pf_get_scale_min_k4(unsigned int j,
                                                               global const unsigned char *sc,
                                                               unsigned int *d_out,
                                                               unsigned int *m_out) {
    if (j < 4u) {
        *d_out = (unsigned int)(sc[j] & 63u);
        *m_out = (unsigned int)(sc[j + 4u] & 63u);
    } else {
        *d_out = (unsigned int)((sc[j + 4u] & 0x0Fu) | ((sc[j - 4u] >> 6) << 4));
        *m_out = (unsigned int)((sc[j + 4u] >> 4)    | ((sc[j]      >> 6) << 4));
    }
}

static __attribute__((always_inline)) void unpack_q5_1_to_lds(global const unsigned char *blk, local half *dst) {
    float d = (float)(*(global const half *)blk);
    float m = (float)(*(global const half *)(blk + 2));
    unsigned int qh = *(global const unsigned int *)(blk + 4);
    global const unsigned char *qs = blk + 8;
    #pragma unroll
    for (unsigned int i = 0; i < 16u; i++) {
        unsigned char qb = qs[i];
        unsigned int h0 = ((qh >> i) & 1u) << 4;
        unsigned int h1 = ((qh >> (i + 16u)) & 1u) << 4;
        dst[i]       = (half)fma((float)((qb & 0x0Fu) | h0), d, m);
        dst[i + 16u] = (half)fma((float)((qb >> 4)    | h1), d, m);
    }
}

static __attribute__((always_inline)) void unpack_q4k_32_to_lds(global const unsigned char *blk,
                                                                unsigned int g,
                                                                unsigned int wh,
                                                                local half *dst) {
    float d    = (float)(*(global const half *)blk);
    float dmin = (float)(*(global const half *)(blk + 2));
    unsigned int sc, mn;
    pf_get_scale_min_k4(2u * g + wh, blk + 4, &sc, &mn);
    float ds = d * (float)sc;
    float dm = -(dmin * (float)mn);
    global const unsigned char *q = blk + 16u + g * 32u;
    #pragma unroll
    for (unsigned int l = 0; l < 32u; l++) {
        unsigned int v = wh ? (unsigned int)(q[l] >> 4) : (unsigned int)(q[l] & 0x0Fu);
        dst[l] = (half)fma(ds, (float)v, dm);
    }
}

static __attribute__((always_inline)) void unpack_q5k_32_to_lds(global const unsigned char *blk,
                                                                unsigned int g,
                                                                unsigned int wh,
                                                                local half *dst) {
    float d    = (float)(*(global const half *)blk);
    float dmin = (float)(*(global const half *)(blk + 2));
    unsigned int sc, mn;
    pf_get_scale_min_k4(2u * g + wh, blk + 4, &sc, &mn);
    float ds = d * (float)sc;
    float dm = -(dmin * (float)mn);
    unsigned int u = 1u << (2u * g + wh);
    global const unsigned char *qh = blk + 16u;
    global const unsigned char *q  = blk + 48u + g * 32u;
    #pragma unroll
    for (unsigned int l = 0; l < 32u; l++) {
        unsigned int v = (wh ? (unsigned int)(q[l] >> 4) : (unsigned int)(q[l] & 0x0Fu)) + ((qh[l] & u) ? 16u : 0u);
        dst[l] = (half)fma(ds, (float)v, dm);
    }
}

/* 10a. WMMA Grouped MoE Gate+Up+SwiGLU (Q8_0, K%64==0) */
GZLA_KERNEL void moe_gate_up_grouped_q8_0(global const unsigned char *restrict w_gate_exps,
                                     global const unsigned char *restrict w_up_exps,
                                     global const float4 *restrict x,
                                     global const unsigned int *restrict exp_off,
                                     global const unsigned int *restrict sorted_slots,
                                     global float *restrict act_out,
                                     unsigned int F,
                                     unsigned int K,
                                     unsigned int top_k) {
    local half X_lds[32][72];
    local half Wg_lds[64][72];
    local half Wu_lds[64][72];
    local unsigned int s_slots[32];
    local unsigned int s_toks[32];

    unsigned int e  = __builtin_amdgcn_workgroup_id_y();
    unsigned int s0 = exp_off[e];
    unsigned int s1 = exp_off[e + 1u];
    if (s0 >= s1) return;

    unsigned int tid     = __builtin_amdgcn_workitem_id_x();
    unsigned int wave_id = tid >> 5;
    unsigned int lane    = tid & 31u;
    unsigned int lane16  = lane & 15u;
    unsigned int lane_hi = lane >> 4;
    unsigned int wg_f    = __builtin_amdgcn_workgroup_id_x() * 64u;

    unsigned long row_bytes = (unsigned long)(K >> 5) * 34ul;
    unsigned long exp_bytes = (unsigned long)F * row_bytes;
    global const unsigned char *eg = w_gate_exps + (unsigned long)e * exp_bytes;
    global const unsigned char *eu = w_up_exps   + (unsigned long)e * exp_bytes;
    unsigned int n_ktiles  = K >> 6;
    unsigned int k4        = K >> 2;

    unsigned int x_row   = tid >> 2;
    unsigned int x_col   = (tid & 3u) * 16u;
    unsigned int m_local = tid & 63u;
    unsigned int w_half  = tid >> 6;
    unsigned int w_koff  = w_half * 32u;
    unsigned int f_glob  = wg_f + m_local;

    for (unsigned int p = s0; p < s1; p += 32u) {
        unsigned int n_cur = (s1 - p < 32u) ? (s1 - p) : 32u;
        if (tid < n_cur) {
            unsigned int sl = sorted_slots[p + tid];
            s_slots[tid] = sl;
            s_toks[tid]  = sl / top_k;
        }
        __builtin_amdgcn_fence(__ATOMIC_ACQ_REL, "workgroup");
        __builtin_amdgcn_s_barrier();

        float8 cg0 = (float8)(0.0f), cu0 = (float8)(0.0f);
        float8 cg1 = (float8)(0.0f), cu1 = (float8)(0.0f);
        for (unsigned int kt = 0; kt < n_ktiles; kt++) {
            unsigned int k_base = kt << 6;
            local half8 *xdst = (local half8 *)(&X_lds[x_row][x_col]);
            if (x_row < n_cur) {
                global const float4 *xp = x + (unsigned long)s_toks[x_row] * k4 + ((k_base + x_col) >> 2);
                float4 v0 = xp[0], v1 = xp[1], v2 = xp[2], v3 = xp[3];
                xdst[0] = (half8){(half)v0.x,(half)v0.y,(half)v0.z,(half)v0.w,(half)v1.x,(half)v1.y,(half)v1.z,(half)v1.w};
                xdst[1] = (half8){(half)v2.x,(half)v2.y,(half)v2.z,(half)v2.w,(half)v3.x,(half)v3.y,(half)v3.z,(half)v3.w};
            } else {
                xdst[0] = (half8)((half)0.0f); xdst[1] = (half8)((half)0.0f);
            }
            local half *dg = &Wg_lds[m_local][w_koff];
            local half *du = &Wu_lds[m_local][w_koff];
            if (f_glob < F) {
                unsigned long boff = (unsigned long)((kt << 1) + w_half) * 34ul;
                unpack_q8_0_to_lds(eg + (unsigned long)f_glob * row_bytes + boff, dg);
                unpack_q8_0_to_lds(eu + (unsigned long)f_glob * row_bytes + boff, du);
            } else {
                local half8 *dg8 = (local half8 *)dg, *du8 = (local half8 *)du;
                dg8[0]=(half8)((half)0.0f); dg8[1]=(half8)((half)0.0f); dg8[2]=(half8)((half)0.0f); dg8[3]=(half8)((half)0.0f);
                du8[0]=(half8)((half)0.0f); du8[1]=(half8)((half)0.0f); du8[2]=(half8)((half)0.0f); du8[3]=(half8)((half)0.0f);
            }
            __builtin_amdgcn_fence(__ATOMIC_ACQ_REL, "workgroup");
            __builtin_amdgcn_s_barrier();
            unsigned int wave_f = wave_id * 16u;
            #pragma unroll
            for (unsigned int kk = 0; kk < 64u; kk += 16u) {
                half16 a0 = load_half16_vec(&X_lds[lane16][kk]);
                half16 bg = load_half16_vec(&Wg_lds[wave_f + lane16][kk]);
                half16 bu = load_half16_vec(&Wu_lds[wave_f + lane16][kk]);
                cg0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, bg, cg0);
                cu0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, bu, cu0);
                if (n_cur > 16u) {
                    half16 a1 = load_half16_vec(&X_lds[16u + lane16][kk]);
                    cg1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, bg, cg1);
                    cu1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, bu, cu1);
                }
            }
            __builtin_amdgcn_fence(__ATOMIC_ACQ_REL, "workgroup");
            __builtin_amdgcn_s_barrier();
        }
        unsigned int f_out = wg_f + wave_id * 16u + lane16;
        if (f_out < F) {
            #pragma unroll
            for (unsigned int i = 0; i < 8u; i++) {
                unsigned int t0 = lane_hi + 2u * i;
                if (t0 < n_cur) act_out[(unsigned long)s_slots[t0] * F + f_out] = fast_silu(cg0[i]) * cu0[i];
            }
            if (n_cur > 16u) {
                #pragma unroll
                for (unsigned int i = 0; i < 8u; i++) {
                    unsigned int t1 = 16u + lane_hi + 2u * i;
                    if (t1 < n_cur) act_out[(unsigned long)s_slots[t1] * F + f_out] = fast_silu(cg1[i]) * cu1[i];
                }
            }
        }
        __builtin_amdgcn_fence(__ATOMIC_ACQ_REL, "workgroup");
        __builtin_amdgcn_s_barrier();
    }
}

/* 10b. WMMA Grouped MoE Gate+Up+SwiGLU (Q4_K, K%256==0) */
GZLA_KERNEL void moe_gate_up_grouped_q4k(global const unsigned char *restrict w_gate_exps,
                                    global const unsigned char *restrict w_up_exps,
                                    global const float4 *restrict x,
                                    global const unsigned int *restrict exp_off,
                                    global const unsigned int *restrict sorted_slots,
                                    global float *restrict act_out,
                                    unsigned int F,
                                    unsigned int K,
                                    unsigned int top_k) {
    local half X_lds[32][72];
    local half Wg_lds[64][72];
    local half Wu_lds[64][72];
    local unsigned int s_slots[32];
    local unsigned int s_toks[32];

    unsigned int e  = __builtin_amdgcn_workgroup_id_y();
    unsigned int s0 = exp_off[e];
    unsigned int s1 = exp_off[e + 1u];
    if (s0 >= s1) return;

    unsigned int tid     = __builtin_amdgcn_workitem_id_x();
    unsigned int wave_id = tid >> 5;
    unsigned int lane    = tid & 31u;
    unsigned int lane16  = lane & 15u;
    unsigned int lane_hi = lane >> 4;
    unsigned int wg_f    = __builtin_amdgcn_workgroup_id_x() * 64u;

    unsigned long row_bytes = (unsigned long)(K >> 8) * 144ul;
    unsigned long exp_bytes = (unsigned long)F * row_bytes;
    global const unsigned char *eg = w_gate_exps + (unsigned long)e * exp_bytes;
    global const unsigned char *eu = w_up_exps   + (unsigned long)e * exp_bytes;
    unsigned int n_ktiles  = K >> 6;
    unsigned int k4        = K >> 2;

    unsigned int x_row   = tid >> 2;
    unsigned int x_col   = (tid & 3u) * 16u;
    unsigned int m_local = tid & 63u;
    unsigned int w_half  = tid >> 6;
    unsigned int w_koff  = w_half * 32u;
    unsigned int f_glob  = wg_f + m_local;

    for (unsigned int p = s0; p < s1; p += 32u) {
        unsigned int n_cur = (s1 - p < 32u) ? (s1 - p) : 32u;
        if (tid < n_cur) {
            unsigned int sl = sorted_slots[p + tid];
            s_slots[tid] = sl;
            s_toks[tid]  = sl / top_k;
        }
        __builtin_amdgcn_fence(__ATOMIC_ACQ_REL, "workgroup");
        __builtin_amdgcn_s_barrier();

        float8 cg0 = (float8)(0.0f), cu0 = (float8)(0.0f);
        float8 cg1 = (float8)(0.0f), cu1 = (float8)(0.0f);
        for (unsigned int kt = 0; kt < n_ktiles; kt++) {
            unsigned int k_base = kt << 6;
            local half8 *xdst = (local half8 *)(&X_lds[x_row][x_col]);
            if (x_row < n_cur) {
                global const float4 *xp = x + (unsigned long)s_toks[x_row] * k4 + ((k_base + x_col) >> 2);
                float4 v0 = xp[0], v1 = xp[1], v2 = xp[2], v3 = xp[3];
                xdst[0] = (half8){(half)v0.x,(half)v0.y,(half)v0.z,(half)v0.w,(half)v1.x,(half)v1.y,(half)v1.z,(half)v1.w};
                xdst[1] = (half8){(half)v2.x,(half)v2.y,(half)v2.z,(half)v2.w,(half)v3.x,(half)v3.y,(half)v3.z,(half)v3.w};
            } else {
                xdst[0] = (half8)((half)0.0f); xdst[1] = (half8)((half)0.0f);
            }
            local half *dg = &Wg_lds[m_local][w_koff];
            local half *du = &Wu_lds[m_local][w_koff];
            if (f_glob < F) {
                unsigned long sboff = (unsigned long)(kt >> 2) * 144ul;
                unsigned int g = kt & 3u;
                unpack_q4k_32_to_lds(eg + (unsigned long)f_glob * row_bytes + sboff, g, w_half, dg);
                unpack_q4k_32_to_lds(eu + (unsigned long)f_glob * row_bytes + sboff, g, w_half, du);
            } else {
                local half8 *dg8 = (local half8 *)dg, *du8 = (local half8 *)du;
                dg8[0]=(half8)((half)0.0f); dg8[1]=(half8)((half)0.0f); dg8[2]=(half8)((half)0.0f); dg8[3]=(half8)((half)0.0f);
                du8[0]=(half8)((half)0.0f); du8[1]=(half8)((half)0.0f); du8[2]=(half8)((half)0.0f); du8[3]=(half8)((half)0.0f);
            }
            __builtin_amdgcn_fence(__ATOMIC_ACQ_REL, "workgroup");
            __builtin_amdgcn_s_barrier();
            unsigned int wave_f = wave_id * 16u;
            #pragma unroll
            for (unsigned int kk = 0; kk < 64u; kk += 16u) {
                half16 a0 = load_half16_vec(&X_lds[lane16][kk]);
                half16 bg = load_half16_vec(&Wg_lds[wave_f + lane16][kk]);
                half16 bu = load_half16_vec(&Wu_lds[wave_f + lane16][kk]);
                cg0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, bg, cg0);
                cu0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, bu, cu0);
                if (n_cur > 16u) {
                    half16 a1 = load_half16_vec(&X_lds[16u + lane16][kk]);
                    cg1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, bg, cg1);
                    cu1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, bu, cu1);
                }
            }
            __builtin_amdgcn_fence(__ATOMIC_ACQ_REL, "workgroup");
            __builtin_amdgcn_s_barrier();
        }
        unsigned int f_out = wg_f + wave_id * 16u + lane16;
        if (f_out < F) {
            #pragma unroll
            for (unsigned int i = 0; i < 8u; i++) {
                unsigned int t0 = lane_hi + 2u * i;
                if (t0 < n_cur) act_out[(unsigned long)s_slots[t0] * F + f_out] = fast_silu(cg0[i]) * cu0[i];
            }
            if (n_cur > 16u) {
                #pragma unroll
                for (unsigned int i = 0; i < 8u; i++) {
                    unsigned int t1 = 16u + lane_hi + 2u * i;
                    if (t1 < n_cur) act_out[(unsigned long)s_slots[t1] * F + f_out] = fast_silu(cg1[i]) * cu1[i];
                }
            }
        }
        __builtin_amdgcn_fence(__ATOMIC_ACQ_REL, "workgroup");
        __builtin_amdgcn_s_barrier();
    }
}

/* 10c. WMMA Grouped MoE Gate+Up+SwiGLU (Q5_K, K%256==0) */
GZLA_KERNEL void moe_gate_up_grouped_q5k(global const unsigned char *restrict w_gate_exps,
                                    global const unsigned char *restrict w_up_exps,
                                    global const float4 *restrict x,
                                    global const unsigned int *restrict exp_off,
                                    global const unsigned int *restrict sorted_slots,
                                    global float *restrict act_out,
                                    unsigned int F,
                                    unsigned int K,
                                    unsigned int top_k) {
    local half X_lds[32][72];
    local half Wg_lds[64][72];
    local half Wu_lds[64][72];
    local unsigned int s_slots[32];
    local unsigned int s_toks[32];

    unsigned int e  = __builtin_amdgcn_workgroup_id_y();
    unsigned int s0 = exp_off[e];
    unsigned int s1 = exp_off[e + 1u];
    if (s0 >= s1) return;

    unsigned int tid     = __builtin_amdgcn_workitem_id_x();
    unsigned int wave_id = tid >> 5;
    unsigned int lane    = tid & 31u;
    unsigned int lane16  = lane & 15u;
    unsigned int lane_hi = lane >> 4;
    unsigned int wg_f    = __builtin_amdgcn_workgroup_id_x() * 64u;

    unsigned long row_bytes = (unsigned long)(K >> 8) * 176ul;
    unsigned long exp_bytes = (unsigned long)F * row_bytes;
    global const unsigned char *eg = w_gate_exps + (unsigned long)e * exp_bytes;
    global const unsigned char *eu = w_up_exps   + (unsigned long)e * exp_bytes;
    unsigned int n_ktiles  = K >> 6;
    unsigned int k4        = K >> 2;

    unsigned int x_row   = tid >> 2;
    unsigned int x_col   = (tid & 3u) * 16u;
    unsigned int m_local = tid & 63u;
    unsigned int w_half  = tid >> 6;
    unsigned int w_koff  = w_half * 32u;
    unsigned int f_glob  = wg_f + m_local;

    for (unsigned int p = s0; p < s1; p += 32u) {
        unsigned int n_cur = (s1 - p < 32u) ? (s1 - p) : 32u;
        if (tid < n_cur) {
            unsigned int sl = sorted_slots[p + tid];
            s_slots[tid] = sl;
            s_toks[tid]  = sl / top_k;
        }
        __builtin_amdgcn_fence(__ATOMIC_ACQ_REL, "workgroup");
        __builtin_amdgcn_s_barrier();

        float8 cg0 = (float8)(0.0f), cu0 = (float8)(0.0f);
        float8 cg1 = (float8)(0.0f), cu1 = (float8)(0.0f);
        for (unsigned int kt = 0; kt < n_ktiles; kt++) {
            unsigned int k_base = kt << 6;
            local half8 *xdst = (local half8 *)(&X_lds[x_row][x_col]);
            if (x_row < n_cur) {
                global const float4 *xp = x + (unsigned long)s_toks[x_row] * k4 + ((k_base + x_col) >> 2);
                float4 v0 = xp[0], v1 = xp[1], v2 = xp[2], v3 = xp[3];
                xdst[0] = (half8){(half)v0.x,(half)v0.y,(half)v0.z,(half)v0.w,(half)v1.x,(half)v1.y,(half)v1.z,(half)v1.w};
                xdst[1] = (half8){(half)v2.x,(half)v2.y,(half)v2.z,(half)v2.w,(half)v3.x,(half)v3.y,(half)v3.z,(half)v3.w};
            } else {
                xdst[0] = (half8)((half)0.0f); xdst[1] = (half8)((half)0.0f);
            }
            local half *dg = &Wg_lds[m_local][w_koff];
            local half *du = &Wu_lds[m_local][w_koff];
            if (f_glob < F) {
                unsigned long sboff = (unsigned long)(kt >> 2) * 176ul;
                unsigned int g = kt & 3u;
                unpack_q5k_32_to_lds(eg + (unsigned long)f_glob * row_bytes + sboff, g, w_half, dg);
                unpack_q5k_32_to_lds(eu + (unsigned long)f_glob * row_bytes + sboff, g, w_half, du);
            } else {
                local half8 *dg8 = (local half8 *)dg, *du8 = (local half8 *)du;
                dg8[0]=(half8)((half)0.0f); dg8[1]=(half8)((half)0.0f); dg8[2]=(half8)((half)0.0f); dg8[3]=(half8)((half)0.0f);
                du8[0]=(half8)((half)0.0f); du8[1]=(half8)((half)0.0f); du8[2]=(half8)((half)0.0f); du8[3]=(half8)((half)0.0f);
            }
            __builtin_amdgcn_fence(__ATOMIC_ACQ_REL, "workgroup");
            __builtin_amdgcn_s_barrier();
            unsigned int wave_f = wave_id * 16u;
            #pragma unroll
            for (unsigned int kk = 0; kk < 64u; kk += 16u) {
                half16 a0 = load_half16_vec(&X_lds[lane16][kk]);
                half16 bg = load_half16_vec(&Wg_lds[wave_f + lane16][kk]);
                half16 bu = load_half16_vec(&Wu_lds[wave_f + lane16][kk]);
                cg0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, bg, cg0);
                cu0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, bu, cu0);
                if (n_cur > 16u) {
                    half16 a1 = load_half16_vec(&X_lds[16u + lane16][kk]);
                    cg1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, bg, cg1);
                    cu1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, bu, cu1);
                }
            }
            __builtin_amdgcn_fence(__ATOMIC_ACQ_REL, "workgroup");
            __builtin_amdgcn_s_barrier();
        }
        unsigned int f_out = wg_f + wave_id * 16u + lane16;
        if (f_out < F) {
            #pragma unroll
            for (unsigned int i = 0; i < 8u; i++) {
                unsigned int t0 = lane_hi + 2u * i;
                if (t0 < n_cur) act_out[(unsigned long)s_slots[t0] * F + f_out] = fast_silu(cg0[i]) * cu0[i];
            }
            if (n_cur > 16u) {
                #pragma unroll
                for (unsigned int i = 0; i < 8u; i++) {
                    unsigned int t1 = 16u + lane_hi + 2u * i;
                    if (t1 < n_cur) act_out[(unsigned long)s_slots[t1] * F + f_out] = fast_silu(cg1[i]) * cu1[i];
                }
            }
        }
        __builtin_amdgcn_fence(__ATOMIC_ACQ_REL, "workgroup");
        __builtin_amdgcn_s_barrier();
    }
}

/* 10d. WMMA Grouped MoE Down (Q8_0, F%64==0) */
GZLA_KERNEL void moe_down_grouped_q8_0(global const unsigned char *restrict w_down_exps,
                                  global const float4 *restrict act_exps,
                                  global const unsigned int *restrict exp_off,
                                  global const unsigned int *restrict sorted_slots,
                                  global float *restrict down_out,
                                  unsigned int D,
                                  unsigned int F) {
    local half X_lds[32][72];
    local half W_lds[64][72];
    local unsigned int s_slots[32];

    unsigned int e  = __builtin_amdgcn_workgroup_id_y();
    unsigned int s0 = exp_off[e];
    unsigned int s1 = exp_off[e + 1u];
    if (s0 >= s1) return;

    unsigned int tid     = __builtin_amdgcn_workitem_id_x();
    unsigned int wave_id = tid >> 5;
    unsigned int lane    = tid & 31u;
    unsigned int lane16  = lane & 15u;
    unsigned int lane_hi = lane >> 4;
    unsigned int wg_d    = __builtin_amdgcn_workgroup_id_x() * 64u;

    unsigned long row_bytes = (unsigned long)(F >> 5) * 34ul;
    unsigned long exp_bytes = (unsigned long)D * row_bytes;
    global const unsigned char *ed = w_down_exps + (unsigned long)e * exp_bytes;
    unsigned int n_ktiles  = F >> 6;
    unsigned int f4        = F >> 2;

    unsigned int x_row   = tid >> 2;
    unsigned int x_col   = (tid & 3u) * 16u;
    unsigned int m_local = tid & 63u;
    unsigned int w_half  = tid >> 6;
    unsigned int w_koff  = w_half * 32u;
    unsigned int d_glob  = wg_d + m_local;

    for (unsigned int p = s0; p < s1; p += 32u) {
        unsigned int n_cur = (s1 - p < 32u) ? (s1 - p) : 32u;
        if (tid < n_cur) s_slots[tid] = sorted_slots[p + tid];
        __builtin_amdgcn_fence(__ATOMIC_ACQ_REL, "workgroup");
        __builtin_amdgcn_s_barrier();

        float8 c0 = (float8)(0.0f), c1 = (float8)(0.0f);
        for (unsigned int kt = 0; kt < n_ktiles; kt++) {
            unsigned int k_base = kt << 6;
            local half8 *xdst = (local half8 *)(&X_lds[x_row][x_col]);
            if (x_row < n_cur) {
                global const float4 *xp = act_exps + (unsigned long)s_slots[x_row] * f4 + ((k_base + x_col) >> 2);
                float4 v0 = xp[0], v1 = xp[1], v2 = xp[2], v3 = xp[3];
                xdst[0] = (half8){(half)v0.x,(half)v0.y,(half)v0.z,(half)v0.w,(half)v1.x,(half)v1.y,(half)v1.z,(half)v1.w};
                xdst[1] = (half8){(half)v2.x,(half)v2.y,(half)v2.z,(half)v2.w,(half)v3.x,(half)v3.y,(half)v3.z,(half)v3.w};
            } else {
                xdst[0] = (half8)((half)0.0f); xdst[1] = (half8)((half)0.0f);
            }
            local half *dw = &W_lds[m_local][w_koff];
            if (d_glob < D) {
                unsigned long boff = (unsigned long)((kt << 1) + w_half) * 34ul;
                unpack_q8_0_to_lds(ed + (unsigned long)d_glob * row_bytes + boff, dw);
            } else {
                local half8 *dw8 = (local half8 *)dw;
                dw8[0]=(half8)((half)0.0f); dw8[1]=(half8)((half)0.0f); dw8[2]=(half8)((half)0.0f); dw8[3]=(half8)((half)0.0f);
            }
            __builtin_amdgcn_fence(__ATOMIC_ACQ_REL, "workgroup");
            __builtin_amdgcn_s_barrier();
            unsigned int wave_d = wave_id * 16u;
            #pragma unroll
            for (unsigned int kk = 0; kk < 64u; kk += 16u) {
                half16 a0 = load_half16_vec(&X_lds[lane16][kk]);
                half16 b0 = load_half16_vec(&W_lds[wave_d + lane16][kk]);
                c0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b0, c0);
                if (n_cur > 16u) {
                    half16 a1 = load_half16_vec(&X_lds[16u + lane16][kk]);
                    c1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b0, c1);
                }
            }
            __builtin_amdgcn_fence(__ATOMIC_ACQ_REL, "workgroup");
            __builtin_amdgcn_s_barrier();
        }
        unsigned int d_out = wg_d + wave_id * 16u + lane16;
        if (d_out < D) {
            #pragma unroll
            for (unsigned int i = 0; i < 8u; i++) {
                unsigned int t0 = lane_hi + 2u * i;
                if (t0 < n_cur) down_out[(unsigned long)s_slots[t0] * D + d_out] = c0[i];
            }
            if (n_cur > 16u) {
                #pragma unroll
                for (unsigned int i = 0; i < 8u; i++) {
                    unsigned int t1 = 16u + lane_hi + 2u * i;
                    if (t1 < n_cur) down_out[(unsigned long)s_slots[t1] * D + d_out] = c1[i];
                }
            }
        }
        __builtin_amdgcn_fence(__ATOMIC_ACQ_REL, "workgroup");
        __builtin_amdgcn_s_barrier();
    }
}

/* 10e. WMMA Grouped MoE Down (Q5_1, F%64==0) */
GZLA_KERNEL void moe_down_grouped_q5_1(global const unsigned char *restrict w_down_exps,
                                  global const float4 *restrict act_exps,
                                  global const unsigned int *restrict exp_off,
                                  global const unsigned int *restrict sorted_slots,
                                  global float *restrict down_out,
                                  unsigned int D,
                                  unsigned int F) {
    local half X_lds[32][72];
    local half W_lds[64][72];
    local unsigned int s_slots[32];

    unsigned int e  = __builtin_amdgcn_workgroup_id_y();
    unsigned int s0 = exp_off[e];
    unsigned int s1 = exp_off[e + 1u];
    if (s0 >= s1) return;

    unsigned int tid     = __builtin_amdgcn_workitem_id_x();
    unsigned int wave_id = tid >> 5;
    unsigned int lane    = tid & 31u;
    unsigned int lane16  = lane & 15u;
    unsigned int lane_hi = lane >> 4;
    unsigned int wg_d    = __builtin_amdgcn_workgroup_id_x() * 64u;

    unsigned long row_bytes = (unsigned long)(F >> 5) * 24ul;
    unsigned long exp_bytes = (unsigned long)D * row_bytes;
    global const unsigned char *ed = w_down_exps + (unsigned long)e * exp_bytes;
    unsigned int n_ktiles  = F >> 6;
    unsigned int f4        = F >> 2;

    unsigned int x_row   = tid >> 2;
    unsigned int x_col   = (tid & 3u) * 16u;
    unsigned int m_local = tid & 63u;
    unsigned int w_half  = tid >> 6;
    unsigned int w_koff  = w_half * 32u;
    unsigned int d_glob  = wg_d + m_local;

    for (unsigned int p = s0; p < s1; p += 32u) {
        unsigned int n_cur = (s1 - p < 32u) ? (s1 - p) : 32u;
        if (tid < n_cur) s_slots[tid] = sorted_slots[p + tid];
        __builtin_amdgcn_fence(__ATOMIC_ACQ_REL, "workgroup");
        __builtin_amdgcn_s_barrier();

        float8 c0 = (float8)(0.0f), c1 = (float8)(0.0f);
        for (unsigned int kt = 0; kt < n_ktiles; kt++) {
            unsigned int k_base = kt << 6;
            local half8 *xdst = (local half8 *)(&X_lds[x_row][x_col]);
            if (x_row < n_cur) {
                global const float4 *xp = act_exps + (unsigned long)s_slots[x_row] * f4 + ((k_base + x_col) >> 2);
                float4 v0 = xp[0], v1 = xp[1], v2 = xp[2], v3 = xp[3];
                xdst[0] = (half8){(half)v0.x,(half)v0.y,(half)v0.z,(half)v0.w,(half)v1.x,(half)v1.y,(half)v1.z,(half)v1.w};
                xdst[1] = (half8){(half)v2.x,(half)v2.y,(half)v2.z,(half)v2.w,(half)v3.x,(half)v3.y,(half)v3.z,(half)v3.w};
            } else {
                xdst[0] = (half8)((half)0.0f); xdst[1] = (half8)((half)0.0f);
            }
            local half *dw = &W_lds[m_local][w_koff];
            if (d_glob < D) {
                unsigned long boff = (unsigned long)((kt << 1) + w_half) * 24ul;
                unpack_q5_1_to_lds(ed + (unsigned long)d_glob * row_bytes + boff, dw);
            } else {
                local half8 *dw8 = (local half8 *)dw;
                dw8[0]=(half8)((half)0.0f); dw8[1]=(half8)((half)0.0f); dw8[2]=(half8)((half)0.0f); dw8[3]=(half8)((half)0.0f);
            }
            __builtin_amdgcn_fence(__ATOMIC_ACQ_REL, "workgroup");
            __builtin_amdgcn_s_barrier();
            unsigned int wave_d = wave_id * 16u;
            #pragma unroll
            for (unsigned int kk = 0; kk < 64u; kk += 16u) {
                half16 a0 = load_half16_vec(&X_lds[lane16][kk]);
                half16 b0 = load_half16_vec(&W_lds[wave_d + lane16][kk]);
                c0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b0, c0);
                if (n_cur > 16u) {
                    half16 a1 = load_half16_vec(&X_lds[16u + lane16][kk]);
                    c1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b0, c1);
                }
            }
            __builtin_amdgcn_fence(__ATOMIC_ACQ_REL, "workgroup");
            __builtin_amdgcn_s_barrier();
        }
        unsigned int d_out = wg_d + wave_id * 16u + lane16;
        if (d_out < D) {
            #pragma unroll
            for (unsigned int i = 0; i < 8u; i++) {
                unsigned int t0 = lane_hi + 2u * i;
                if (t0 < n_cur) down_out[(unsigned long)s_slots[t0] * D + d_out] = c0[i];
            }
            if (n_cur > 16u) {
                #pragma unroll
                for (unsigned int i = 0; i < 8u; i++) {
                    unsigned int t1 = 16u + lane_hi + 2u * i;
                    if (t1 < n_cur) down_out[(unsigned long)s_slots[t1] * D + d_out] = c1[i];
                }
            }
        }
        __builtin_amdgcn_fence(__ATOMIC_ACQ_REL, "workgroup");
        __builtin_amdgcn_s_barrier();
    }
}
