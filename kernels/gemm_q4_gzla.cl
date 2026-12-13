/*
 * Gorgonzola native RDNA 3.5 WMMA Q4_G32 Prefill GEMM kernel (gfx1151, -nogpulib).
 * Computes Y[T, M] = X[T, K] * W_q4[M, K]^T using hardware v_wmma_f32_16x16x16_f16.
 *
 * Optimizations:
 *  - K_TILE = 64 (2 Q4_G32 lane groups per barrier -> 16 WMMAs per barrier!)
 *  - All 128 threads dequant W_q4 in parallel (0 idle threads during weight load)
 *  - Padded LDS stride (72 halves = 144B, 16B aligned for ds_load_b128)
 *  - 2D Grid: wg_x = 128 (4 wave32s), grid_x = ceil(M/64)*128, grid_y = ceil(T/64)
 */
#include "entry.h"
#pragma OPENCL EXTENSION cl_khr_fp16 : enable

typedef half  half8  __attribute__((ext_vector_type(8)));
typedef half  half16 __attribute__((ext_vector_type(16)));
typedef float float8 __attribute__((ext_vector_type(8)));

static __attribute__((always_inline)) void unpack_u32_to_half8(unsigned int w, float s, local half *dst) {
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

static __attribute__((always_inline)) half16 load_half16_vec(local const half *p) {
    local const half8 *p8 = (local const half8 *)p;
    half8 lo = p8[0];
    half8 hi = p8[1];
    half16 out;
    out.s01234567 = lo;
    out.s89abcdef = hi;
    return out;
}

GZLA_KERNEL void gemm_q4_gzla(global const unsigned char *restrict w_q4,
                         global const float *restrict X,
                         global float *restrict Y,
                         unsigned int M,
                         unsigned int K,
                         unsigned int T) {
    /* K_TILE = 64, padded stride 72 halves (144B, 16B aligned for ds_load_b128) */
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

    unsigned int n_sb = K >> 10;
    unsigned long row_stride = (unsigned long)n_sb * 640ul;
    unsigned int n_ktiles = K >> 6; /* K / 64 */

    /* Precompute load coordinates for all 128 threads */
    unsigned int t_local = tid >> 1;          /* 0..63 */
    unsigned int x_koff  = (tid & 1u) * 32u;  /* 0 or 32 */
    unsigned int m_local = tid & 63u;         /* 0..63 */
    unsigned int w_half  = tid >> 6;          /* 0 or 1 (which 32-weight group) */
    unsigned int w_koff  = w_half * 32u;      /* 0 or 32 */
    unsigned int t_glob  = wg_t + t_local;
    unsigned int m_glob  = wg_m + m_local;

    for (unsigned int kt = 0; kt < n_ktiles; kt++) {
        unsigned int sb     = kt >> 4;            /* 16 tiles of 64 per 1024-weight superblock */
        unsigned int lg     = ((kt & 15u) << 1) + w_half; /* 0..31 */
        unsigned int k_base = kt << 6;

        /* 1. Coalesced 64x64 X load: each of 128 threads loads 32 floats (8 x float4) */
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

        /* 2. All 128 threads dequant 64x64 W_q4 in parallel (each thread = 1 row x 32 weights) */
        {
            local half *dst = &W_lds[m_local][w_koff];
            if (m_glob < M) {
                global const unsigned char *sb_ptr = w_q4 + (unsigned long)m_glob * row_stride + (unsigned long)sb * 640ul;
                float s = ((global const float *)sb_ptr)[lg];
                uint4 q = ((global const uint4 *)(sb_ptr + 128u))[lg];
                unpack_u32_to_half8(q.x, s, dst +  0u);
                unpack_u32_to_half8(q.y, s, dst +  8u);
                unpack_u32_to_half8(q.z, s, dst + 16u);
                unpack_u32_to_half8(q.w, s, dst + 24u);
            } else {
                local half8 *dst8 = (local half8 *)dst;
                dst8[0] = (half8)((half)0.0f); dst8[1] = (half8)((half)0.0f);
                dst8[2] = (half8)((half)0.0f); dst8[3] = (half8)((half)0.0f);
            }
        }

        __builtin_amdgcn_fence(__ATOMIC_ACQ_REL, "workgroup");
        __builtin_amdgcn_s_barrier();

        /* 3. Execute 4 K-steps x 2x2 WMMA 16x16x16 = 16 WMMAs per wave per barrier */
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

    /* 4. Store 2x2 WMMA output tiles to Y[T, M] */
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
