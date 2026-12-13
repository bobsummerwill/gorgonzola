/*
 * Gorgonzola native RDNA 3.5 (gfx1151, -nogpulib) kernels for Qwen4-35B-A3B.
 * Zero ROCm/HIP/Vulkan runtime dependencies.
 */
#include "entry.h"
#pragma OPENCL EXTENSION cl_khr_fp16 : enable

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

/* 1. High-BW Scaled Q4_G32 GEMV (K multiple of 1024, 2 rows/wave, 16 rows/WG, wg_x=256, LDS x cache) */
static __attribute__((always_inline)) float dot_u32_s4_lds(unsigned int w, local const float *xp) {
    float acc = (float)(int)__builtin_amdgcn_sbfe(w,  0u, 4u) * xp[0];
    acc = fma((float)(int)__builtin_amdgcn_sbfe(w,  4u, 4u), xp[1], acc);
    acc = fma((float)(int)__builtin_amdgcn_sbfe(w,  8u, 4u), xp[2], acc);
    acc = fma((float)(int)__builtin_amdgcn_sbfe(w, 12u, 4u), xp[3], acc);
    acc = fma((float)(int)__builtin_amdgcn_sbfe(w, 16u, 4u), xp[4], acc);
    acc = fma((float)(int)__builtin_amdgcn_sbfe(w, 20u, 4u), xp[5], acc);
    acc = fma((float)(int)__builtin_amdgcn_sbfe(w, 24u, 4u), xp[6], acc);
    acc = fma((float)(int)__builtin_amdgcn_sbfe(w, 28u, 4u), xp[7], acc);
    return acc;
}

static __attribute__((always_inline)) float dot_u32_u4_lds(unsigned int w, local const float *xp) {
    float acc = (float)__builtin_amdgcn_ubfe(w,  0u, 4u) * xp[0];
    acc = fma((float)__builtin_amdgcn_ubfe(w,  4u, 4u), xp[1], acc);
    acc = fma((float)__builtin_amdgcn_ubfe(w,  8u, 4u), xp[2], acc);
    acc = fma((float)__builtin_amdgcn_ubfe(w, 12u, 4u), xp[3], acc);
    acc = fma((float)__builtin_amdgcn_ubfe(w, 16u, 4u), xp[4], acc);
    acc = fma((float)__builtin_amdgcn_ubfe(w, 20u, 4u), xp[5], acc);
    acc = fma((float)__builtin_amdgcn_ubfe(w, 24u, 4u), xp[6], acc);
    acc = fma((float)__builtin_amdgcn_ubfe(w, 28u, 4u), xp[7], acc);
    return acc;
}

GZLA_KERNEL void gemv_q4_scaled(global const unsigned char *restrict w_q4,
                           global const float4 *restrict x,
                           global float *restrict y,
                           unsigned int M,
                           unsigned int K,
                           float scale_out) {
    local float x_lds[32][33];
    unsigned int tid     = __builtin_amdgcn_workitem_id_x();
    unsigned int wave_id = tid >> 5;
    unsigned int lane    = tid & 31u;
    unsigned int row0    = (__builtin_amdgcn_workgroup_id_x() * 8u + wave_id) * 2u;
    unsigned int valid0  = (row0 < M);
    unsigned int valid1  = (row0 + 1u < M);

    unsigned int n_sb = K >> 10;
    unsigned long row_stride = (unsigned long)n_sb * 640ul;
    global const unsigned char *rp0 = w_q4 + (unsigned long)(valid0 ? row0 : 0u) * row_stride;
    global const unsigned char *rp1 = w_q4 + (unsigned long)(valid1 ? (row0 + 1u) : 0u) * row_stride;

    unsigned int dst_lane = tid >> 3;
    unsigned int dst_off  = (tid & 7u) * 4u;

    float acc0 = 0.0f, acc1 = 0.0f;
    for (unsigned int sb = 0; sb < n_sb; sb++) {
        float4 xv = x[(unsigned long)sb * 256ul + tid];
        x_lds[dst_lane][dst_off + 0u] = xv.x;
        x_lds[dst_lane][dst_off + 1u] = xv.y;
        x_lds[dst_lane][dst_off + 2u] = xv.z;
        x_lds[dst_lane][dst_off + 3u] = xv.w;
        __builtin_amdgcn_fence(__ATOMIC_ACQ_REL, "workgroup");
        __builtin_amdgcn_s_barrier();

        local const float *xp = &x_lds[lane][0];
        if (valid0) {
            global const unsigned char *sb0 = rp0 + (unsigned long)sb * 640ul;
            float s0 = ((global const float *)sb0)[lane];
            uint4 q0 = ((global const uint4 *)(sb0 + 128u))[lane];
            float d0 = dot_u32_s4_lds(q0.x, xp +  0u) + dot_u32_s4_lds(q0.y, xp +  8u)
                     + dot_u32_s4_lds(q0.z, xp + 16u) + dot_u32_s4_lds(q0.w, xp + 24u);
            acc0 = fma(d0, s0, acc0);
        }
        if (valid1) {
            global const unsigned char *sb1 = rp1 + (unsigned long)sb * 640ul;
            float s1 = ((global const float *)sb1)[lane];
            uint4 q1 = ((global const uint4 *)(sb1 + 128u))[lane];
            float d1 = dot_u32_s4_lds(q1.x, xp +  0u) + dot_u32_s4_lds(q1.y, xp +  8u)
                     + dot_u32_s4_lds(q1.z, xp + 16u) + dot_u32_s4_lds(q1.w, xp + 24u);
            acc1 = fma(d1, s1, acc1);
        }
        __builtin_amdgcn_fence(__ATOMIC_ACQ_REL, "workgroup");
        __builtin_amdgcn_s_barrier();
    }
    if (valid0) {
        float t0 = wave32_sum(acc0);
        if (lane == 0u) y[row0] = t0 * scale_out;
    }
    if (valid1) {
        float t1 = wave32_sum(acc1);
        if (lane == 0u) y[row0 + 1u] = t1 * scale_out;
    }
}

/* 2. Q4_G32 GEMV for K=256 (L=8 lanes/row, 4 rows/wave32, 16 rows/WG, wg_x=128) */
GZLA_KERNEL void gemv_q4_k256(global const unsigned char *restrict w_q4,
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
GZLA_KERNEL void gemv_q4_k512(global const unsigned char *restrict w_q4,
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

/* 3. High-BW Scaled Q4A_G32 (Q4_1) GEMV (K multiple of 1024, 2 rows/wave, 16 rows/WG, wg_x=256, LDS x cache) */
GZLA_KERNEL void gemv_q4a_scaled(global const unsigned char *restrict w_q4a,
                            global const float4 *restrict x,
                            global float *restrict y,
                            unsigned int M,
                            unsigned int K,
                            float scale_out) {
    local float x_lds[32][33];
    unsigned int tid     = __builtin_amdgcn_workitem_id_x();
    unsigned int wave_id = tid >> 5;
    unsigned int lane    = tid & 31u;
    unsigned int row0    = (__builtin_amdgcn_workgroup_id_x() * 8u + wave_id) * 2u;
    unsigned int valid0  = (row0 < M);
    unsigned int valid1  = (row0 + 1u < M);

    unsigned int n_sb = K >> 10;
    unsigned long row_stride = (unsigned long)n_sb * 768ul;
    global const unsigned char *rp0 = w_q4a + (unsigned long)(valid0 ? row0 : 0u) * row_stride;
    global const unsigned char *rp1 = w_q4a + (unsigned long)(valid1 ? (row0 + 1u) : 0u) * row_stride;

    unsigned int dst_lane = tid >> 3;
    unsigned int dst_off  = (tid & 7u) * 4u;

    float acc0 = 0.0f, acc1 = 0.0f;
    for (unsigned int sb = 0; sb < n_sb; sb++) {
        float4 xv = x[(unsigned long)sb * 256ul + tid];
        x_lds[dst_lane][dst_off + 0u] = xv.x;
        x_lds[dst_lane][dst_off + 1u] = xv.y;
        x_lds[dst_lane][dst_off + 2u] = xv.z;
        x_lds[dst_lane][dst_off + 3u] = xv.w;
        __builtin_amdgcn_fence(__ATOMIC_ACQ_REL, "workgroup");
        __builtin_amdgcn_s_barrier();

        local const float *xp = &x_lds[lane][0];
        float xs = 0.0f;
        for (unsigned int i = 0; i < 32u; i++) xs += xp[i];
        if (valid0) {
            global const unsigned char *sb0 = rp0 + (unsigned long)sb * 768ul;
            float s0 = ((global const float *)sb0)[lane];
            float m0 = ((global const float *)(sb0 + 128u))[lane];
            uint4 q0 = ((global const uint4 *)(sb0 + 256u))[lane];
            float d0 = dot_u32_u4_lds(q0.x, xp +  0u) + dot_u32_u4_lds(q0.y, xp +  8u)
                     + dot_u32_u4_lds(q0.z, xp + 16u) + dot_u32_u4_lds(q0.w, xp + 24u);
            acc0 = fma(d0, s0, fma(xs, m0, acc0));
        }
        if (valid1) {
            global const unsigned char *sb1 = rp1 + (unsigned long)sb * 768ul;
            float s1 = ((global const float *)sb1)[lane];
            float m1 = ((global const float *)(sb1 + 128u))[lane];
            uint4 q1 = ((global const uint4 *)(sb1 + 256u))[lane];
            float d1 = dot_u32_u4_lds(q1.x, xp +  0u) + dot_u32_u4_lds(q1.y, xp +  8u)
                     + dot_u32_u4_lds(q1.z, xp + 16u) + dot_u32_u4_lds(q1.w, xp + 24u);
            acc1 = fma(d1, s1, fma(xs, m1, acc1));
        }
        __builtin_amdgcn_fence(__ATOMIC_ACQ_REL, "workgroup");
        __builtin_amdgcn_s_barrier();
    }
    if (valid0) {
        float t0 = wave32_sum(acc0);
        if (lane == 0u) y[row0] = t0 * scale_out;
    }
    if (valid1) {
        float t1 = wave32_sum(acc1);
        if (lane == 0u) y[row0 + 1u] = t1 * scale_out;
    }
}

/* 4. Q4A_G32 (Q4_1) GEMV for K=512 (L=16 lanes/row, 2 rows/wave32, 8 rows/WG, wg_x=128) */
GZLA_KERNEL void gemv_q4a_k512(global const unsigned char *restrict w_q4a,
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

/* 1b. Small-M Q4_G32 GEMV (0 LDS, 0 barriers, 4 rows/WG, wg_x=128 -> x hot in L1/L2, saturates 40 CUs) */
GZLA_KERNEL void gemv_q4_smallm(global const unsigned char *restrict w_q4,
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
        float d = dot_u32_s4(q.x, xp[0], xp[1]) + dot_u32_s4(q.y, xp[2], xp[3])
                + dot_u32_s4(q.z, xp[4], xp[5]) + dot_u32_s4(q.w, xp[6], xp[7]);
        acc = fma(d, s, acc);
    }
    float total = wave32_sum(acc);
    if (lane == 0u) y[row] = total * scale_out;
}

/* 3b. Small-M Q4A_G32 (Q4_1) GEMV (0 LDS, 0 barriers, 4 rows/WG, wg_x=128) */
GZLA_KERNEL void gemv_q4a_smallm(global const unsigned char *restrict w_q4a,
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

/* 5. High-BW F32 GEMV (0 LDS, 2 rows/wave, 8 rows/WG, wg_x=128 -> x hits L1/L2, 2x ILP) */
GZLA_KERNEL void gemv_f32(global const float4 *restrict w,
                     global const float4 *restrict x,
                     global float *restrict y,
                     unsigned int M,
                     unsigned int K,
                     float scale_out) {
    unsigned int tid     = __builtin_amdgcn_workitem_id_x();
    unsigned int wave_id = tid >> 5;
    unsigned int lane    = tid & 31u;
    unsigned int row0    = (__builtin_amdgcn_workgroup_id_x() * 4u + wave_id) * 2u;
    if (row0 >= M) return;
    unsigned int valid1  = (row0 + 1u < M);

    unsigned int k4 = K >> 2;
    global const float4 *wr0 = w + (unsigned long)row0 * k4;
    global const float4 *wr1 = w + (unsigned long)(valid1 ? (row0 + 1u) : row0) * k4;
    float acc0 = 0.0f, acc1 = 0.0f;
    for (unsigned int i = lane; i < k4; i += 32u) {
        float4 xv  = x[i];
        float4 wv0 = wr0[i];
        acc0 = fma(wv0.x, xv.x, fma(wv0.y, xv.y, fma(wv0.z, xv.z, fma(wv0.w, xv.w, acc0))));
        if (valid1) {
            float4 wv1 = wr1[i];
            acc1 = fma(wv1.x, xv.x, fma(wv1.y, xv.y, fma(wv1.z, xv.z, fma(wv1.w, xv.w, acc1))));
        }
    }
    float t0 = wave32_sum(acc0);
    if (lane == 0u) y[row0] = t0 * scale_out;
    if (valid1) {
        float t1 = wave32_sum(acc1);
        if (lane == 0u) y[row0 + 1u] = t1 * scale_out;
    }
}

/* 5b. Native GGUF Q8_0 GEMV (K multiple of 32, 4 rows/WG, wg_x=128, 0 LDS, 0 scratch) */
GZLA_KERNEL void gemv_q8_0(global const unsigned char *restrict w_q8,
                      global const float *restrict x,
                      global float *restrict y,
                      unsigned int M,
                      unsigned int K,
                      float scale_out) {
    unsigned int tid     = __builtin_amdgcn_workitem_id_x();
    unsigned int wave_id = tid >> 5;
    unsigned int lane    = tid & 31u;
    unsigned int row     = __builtin_amdgcn_workgroup_id_x() * 4u + wave_id;
    if (row >= M) return;

    unsigned int nb = K >> 5;
    global const unsigned char *rp = w_q8 + (unsigned long)row * (unsigned long)nb * 34ul;
    float acc = 0.0f;
    for (unsigned int b = 0; b < nb; b++) {
        global const unsigned char *blk = rp + (unsigned long)b * 34ul;
        float d = (float)(*(global const half *)blk);
        signed char q = ((global const signed char *)(blk + 2))[lane];
        acc = fma(d * (float)q, x[(unsigned long)b * 32ul + lane], acc);
    }
    float total = wave32_sum(acc);
    if (lane == 0u) y[row] = total * scale_out;
}

/* 6. Exact GGUF Q6_K GEMV (K multiple of 256, 4 rows/WG, wg_x=128) for LM head */
GZLA_KERNEL void gemv_q6k(global const unsigned char *restrict w_q6k,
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
        float d = (float)(*(global const half *)(blk + 208));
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

/* Signalled last in every inference window, after all producers. */
GZLA_KERNEL void check_finite(global const float *hidden, global const float *logits,
                             global unsigned int *fault, unsigned int n, unsigned int vocab) {
    unsigned int i = __builtin_amdgcn_workgroup_id_x() * 256u + __builtin_amdgcn_workitem_id_x();
    int bad = (i < n && !__builtin_isfinite(hidden[i])) ||
              (i < vocab && !__builtin_isfinite(logits[i]));
    if (__builtin_amdgcn_ballot_w32(bad) && !(i & 31u))
        __atomic_fetch_or(fault, 1u, __ATOMIC_RELAXED);
}

/* 6b. GPU Argmax Stage 1 (128 WGs x 256 threads -> 128 partial (val, idx) pairs in MALL) */
GZLA_KERNEL void argmax_stage1(global const float *restrict logits,
                          global float *restrict part_val,
                          global unsigned int *restrict part_idx,
                          unsigned int N, global unsigned int *fault) {
    local float        s_val[8];
    local unsigned int s_idx[8];
    unsigned int wg      = __builtin_amdgcn_workgroup_id_x();
    unsigned int tid     = __builtin_amdgcn_workitem_id_x();
    unsigned int wave_id = tid >> 5;
    unsigned int lane    = tid & 31u;
    unsigned int stride  = 128u * 256u; /* 32768 */

    float best_v = -__FLT_MAX__;
    unsigned int best_i = ~0u;
    for (unsigned int i = wg * 256u + tid; i < N; i += stride) {
        float v = checked_f32(logits[i], fault);
        if (v > best_v || (v == best_v && i < best_i)) { best_v = v; best_i = i; }
    }
    float wmax = wave32_max(best_v);
    unsigned int mask = (unsigned int)__builtin_amdgcn_ballot_w32(best_v == wmax);
    unsigned int win_lane = (unsigned int)__builtin_ctz(mask);
    unsigned int widx = (unsigned int)__builtin_amdgcn_ds_bpermute((int)(win_lane * 4u), (int)best_i);
    if (lane == 0u) { s_val[wave_id] = wmax; s_idx[wave_id] = widx; }
    __builtin_amdgcn_fence(__ATOMIC_ACQ_REL, "workgroup");
    __builtin_amdgcn_s_barrier();
    if (tid == 0u) {
        float bv = s_val[0]; unsigned int bi = s_idx[0];
        for (unsigned int w = 1u; w < 8u; w++) {
            if (s_val[w] > bv || (s_val[w] == bv && s_idx[w] < bi)) { bv = s_val[w]; bi = s_idx[w]; }
        }
        part_val[wg] = bv;
        part_idx[wg] = bi;
    }
}

/* 6c. GPU Argmax Stage 2 (1 WG x 32 threads reduces 128 partials -> 1 token ID) */
GZLA_KERNEL void argmax_stage2(global const float *restrict part_val,
                          global const unsigned int *restrict part_idx,
                          global int *restrict out_tok,
                          unsigned int M, global unsigned int *fault) {
    unsigned int lane = __builtin_amdgcn_workitem_id_x();
    float best_v = -__FLT_MAX__;
    unsigned int best_i = ~0u;
    for (unsigned int i = lane; i < M; i += 32u) {
        float v = checked_f32(part_val[i], fault);
        unsigned int idx = part_idx[i];
        if (v > best_v || (v == best_v && idx < best_i)) { best_v = v; best_i = idx; }
    }
    float gmax = wave32_max(best_v);
    unsigned int mask = (unsigned int)__builtin_amdgcn_ballot_w32(best_v == gmax);
    unsigned int win_lane = (unsigned int)__builtin_ctz(mask);
    unsigned int widx = (unsigned int)__builtin_amdgcn_ds_bpermute((int)(win_lane * 4u), (int)best_i);
    if (lane == 0u) out_tok[0] = (int)widx;
}

/* 7. MoE Router Softmax + Top-K + Renorm + Shared Expert Sigmoid Gate (1 WG, wg_x=32) */
GZLA_KERNEL void moe_topk_softmax(global const float *restrict router_logits,
                             global const float *restrict sh_logit,
                             global unsigned int *restrict exp_ids,
                             global float *restrict exp_weights,
                             global float *restrict sh_gate_out,
                             unsigned int n_exp,
                             unsigned int top_k, global unsigned int *fault) {
    unsigned int lane = __builtin_amdgcn_workitem_id_x() & 31u;
    local float probs[512];

    /* Max for numerical stability */
    float lmax = -__FLT_MAX__;
    for (unsigned int i = lane; i < n_exp; i += 32u) {
        float v = checked_f32(router_logits[i], fault);
        if (v > lmax) lmax = v;
    }
    float gmax = wave32_max(lmax);

    /* Exp & sum */
    float lsum = 0.0f;
    for (unsigned int i = lane; i < n_exp; i += 32u) {
        float e = fast_exp(checked_f32(router_logits[i], fault) - gmax);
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
        sh_gate_out[0] = fast_sigmoid(checked_f32(sh_logit[0], fault));
    }
}

/* 7b. FUSED Shared-Expert Gate Dot + Parallel Wave32 Register Top-K Softmax (0 LDS, 0 barriers, wg_x=32) */
GZLA_KERNEL void moe_topk_softmax_shexp(global const float *restrict router_logits,
                                   global const float4 *restrict w_sh_gate,
                                   global const float4 *restrict x,
                                   global unsigned int *restrict exp_ids,
                                   global float *restrict exp_weights,
                                   global float *restrict sh_gate_out,
                                   unsigned int n_exp,
                                   unsigned int top_k,
                                   unsigned int K, global unsigned int *fault) {
    unsigned int lane = __builtin_amdgcn_workitem_id_x() & 31u;

    /* Compute shared-expert gate logit inline (eliminates 1-wave GEMV dispatch) */
    unsigned int k4 = K >> 2;
    float sh_acc = 0.0f;
    for (unsigned int i = lane; i < k4; i += 32u) {
        float4 wv = w_sh_gate[i];
        float4 xv = x[i];
        sh_acc = fma(wv.x, xv.x, fma(wv.y, xv.y, fma(wv.z, xv.z, fma(wv.w, xv.w, sh_acc))));
    }
    float sh_logit = checked_f32(wave32_sum(sh_acc), fault);

    /* Load up to 16 router logits/lane into registers (supports n_exp <= 512, 0 LDS, 0 scratch) */
    float p[16];
    float lmax = -__FLT_MAX__;
    #pragma unroll
    for (unsigned int j = 0; j < 16u; j++) {
        unsigned int idx = lane + j * 32u;
        float v = (idx < n_exp) ? checked_f32(router_logits[idx], fault) : -__FLT_MAX__;
        p[j] = v;
        if (v > lmax) lmax = v;
    }
    float gmax = wave32_max(lmax);

    float lsum = 0.0f;
    #pragma unroll
    for (unsigned int j = 0; j < 16u; j++) {
        unsigned int idx = lane + j * 32u;
        float e = (idx < n_exp) ? fast_exp(p[j] - gmax) : 0.0f;
        p[j] = e;
        lsum += e;
    }
    float inv_sum = 1.0f / wave32_sum(lsum);
    #pragma unroll
    for (unsigned int j = 0; j < 16u; j++) {
        /* Padding must never win a tie with underflowed expert probabilities. */
        float prob = p[j] * inv_sum;
        p[j] = lane + j * 32u < n_exp ? checked_f32(prob, fault) : -2.0f;
    }

    /* Parallel wave32 top-K in registers (supports any top_k with 0 scratch) */
    float wsum = 0.0f;
    for (unsigned int k = 0; k < top_k; k++) {
        float lv = -1.0f;
        unsigned int lj = 0u;
        #pragma unroll
        for (unsigned int j = 0; j < 16u; j++) {
            if (p[j] > lv) { lv = p[j]; lj = j; }
        }
        float gv = wave32_max(lv);
        unsigned int mask = (unsigned int)__builtin_amdgcn_ballot_w32(lv == gv);
        unsigned int win_lane = (unsigned int)__builtin_ctz(mask);
        unsigned int my_idx = lane + lj * 32u;
        unsigned int win_idx = (unsigned int)__builtin_amdgcn_ds_bpermute((int)(win_lane * 4u), (int)my_idx);
        if (lane == win_lane) {
            #pragma unroll
            for (unsigned int j = 0; j < 16u; j++) {
                if (j == lj) p[j] = -2.0f;
            }
        }
        if (lane == 0u) {
            exp_ids[k] = win_idx;
            exp_weights[k] = gv;
        }
        wsum += gv;
    }
    if (lane == 0u) {
        float inv_w = (wsum > 0.0f) ? (1.0f / wsum) : 1.0f;
        for (unsigned int k = 0; k < top_k; k++) {
            exp_weights[k] *= inv_w;
        }
        sh_gate_out[0] = fast_sigmoid(sh_logit);
    }
}

/* 7c. FUSED Shared-Expert Gate + Up + SwiGLU (Q4_G32, K multiple of 1024, 8 rows/WG, wg_x=256, LDS x cache) */
GZLA_KERNEL void sh_gate_up_swiglu_q4(global const unsigned char *restrict w_gate,
                                 global const unsigned char *restrict w_up,
                                 global const float4 *restrict x,
                                 global float *restrict act_out,
                                 unsigned int F,
                                 unsigned int K) {
    local float x_lds[32][33];
    unsigned int tid     = __builtin_amdgcn_workitem_id_x();
    unsigned int wave_id = tid >> 5;
    unsigned int lane    = tid & 31u;
    unsigned int row     = __builtin_amdgcn_workgroup_id_x() * 8u + wave_id;
    unsigned int valid   = (row < F);

    unsigned int n_sb = K >> 10;
    unsigned long row_bytes = (unsigned long)n_sb * 640ul;
    global const unsigned char *rg = w_gate + (unsigned long)(valid ? row : 0u) * row_bytes;
    global const unsigned char *ru = w_up   + (unsigned long)(valid ? row : 0u) * row_bytes;

    unsigned int dst_lane = tid >> 3;
    unsigned int dst_off  = (tid & 7u) * 4u;

    float ag = 0.0f, au = 0.0f;
    for (unsigned int sb = 0; sb < n_sb; sb++) {
        float4 xv = x[(unsigned long)sb * 256ul + tid];
        x_lds[dst_lane][dst_off + 0u] = xv.x;
        x_lds[dst_lane][dst_off + 1u] = xv.y;
        x_lds[dst_lane][dst_off + 2u] = xv.z;
        x_lds[dst_lane][dst_off + 3u] = xv.w;
        __builtin_amdgcn_fence(__ATOMIC_ACQ_REL, "workgroup");
        __builtin_amdgcn_s_barrier();

        if (valid) {
            local const float *xp = &x_lds[lane][0];
            global const unsigned char *sbg = rg + (unsigned long)sb * 640ul;
            float sg = ((global const float *)sbg)[lane];
            uint4 qg = ((global const uint4 *)(sbg + 128u))[lane];
            float dg = dot_u32_s4_lds(qg.x, xp +  0u) + dot_u32_s4_lds(qg.y, xp +  8u)
                     + dot_u32_s4_lds(qg.z, xp + 16u) + dot_u32_s4_lds(qg.w, xp + 24u);
            ag = fma(dg, sg, ag);

            global const unsigned char *sbu = ru + (unsigned long)sb * 640ul;
            float su = ((global const float *)sbu)[lane];
            uint4 qu = ((global const uint4 *)(sbu + 128u))[lane];
            float du = dot_u32_s4_lds(qu.x, xp +  0u) + dot_u32_s4_lds(qu.y, xp +  8u)
                     + dot_u32_s4_lds(qu.z, xp + 16u) + dot_u32_s4_lds(qu.w, xp + 24u);
            au = fma(du, su, au);
        }
        __builtin_amdgcn_fence(__ATOMIC_ACQ_REL, "workgroup");
        __builtin_amdgcn_s_barrier();
    }
    if (valid) {
        float tg = wave32_sum(ag);
        float tu = wave32_sum(au);
        if (lane == 0u) act_out[row] = fast_silu(tg) * tu;
    }
}

/* 8. High-Occupancy FUSED 8-Expert MoE Gate + Up + SwiGLU (Q4_G32, K=2048, F=512, 0 LDS, 0 barriers, 8 rows/WG, wg_x=128)
 * Grid: grid_x = ((F+7)/8)*128, grid_y = top_k (8), wg_x = 128 (2 rows/wave -> 4x weight reuse per x load) */
GZLA_KERNEL void moe_gate_up_swiglu_q4(global const unsigned char *restrict w_gate_exps,
                                  global const unsigned char *restrict w_up_exps,
                                  global const float4 *restrict x,
                                  global const unsigned int *restrict exp_ids,
                                  global float *restrict act_out,
                                  unsigned int F,
                                  unsigned int K) {
    unsigned int tid     = __builtin_amdgcn_workitem_id_x();
    unsigned int wave_id = tid >> 5;
    unsigned int lane    = tid & 31u;
    unsigned int row0    = (__builtin_amdgcn_workgroup_id_x() * 4u + wave_id) * 2u;
    unsigned int k_idx   = __builtin_amdgcn_workgroup_id_y();
    if (row0 >= F) return;
    unsigned int valid1  = (row0 + 1u < F);

    unsigned int e = exp_ids[k_idx];
    unsigned int n_sb = K >> 10;
    unsigned long row_bytes = (unsigned long)n_sb * 640ul;
    unsigned long exp_bytes = (unsigned long)F * row_bytes;
    global const unsigned char *rg0 = w_gate_exps + (unsigned long)e * exp_bytes + (unsigned long)row0 * row_bytes;
    global const unsigned char *ru0 = w_up_exps   + (unsigned long)e * exp_bytes + (unsigned long)row0 * row_bytes;
    global const unsigned char *rg1 = rg0 + (valid1 ? row_bytes : 0ul);
    global const unsigned char *ru1 = ru0 + (valid1 ? row_bytes : 0ul);

    float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
    for (unsigned int sb = 0; sb < n_sb; sb++) {
        global const float4 *xp = x + (unsigned long)sb * 256ul + (unsigned long)lane * 8ul;
        float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        float4 x4 = xp[4], x5 = xp[5], x6 = xp[6], x7 = xp[7];

        global const unsigned char *sbg0 = rg0 + (unsigned long)sb * 640ul;
        global const unsigned char *sbu0 = ru0 + (unsigned long)sb * 640ul;
        float sg0 = ((global const float *)sbg0)[lane];
        uint4 qg0 = ((global const uint4 *)(sbg0 + 128u))[lane];
        float su0 = ((global const float *)sbu0)[lane];
        uint4 qu0 = ((global const uint4 *)(sbu0 + 128u))[lane];
        ag0 = fma(dot_u32_s4(qg0.x, x0, x1) + dot_u32_s4(qg0.y, x2, x3)
                + dot_u32_s4(qg0.z, x4, x5) + dot_u32_s4(qg0.w, x6, x7), sg0, ag0);
        au0 = fma(dot_u32_s4(qu0.x, x0, x1) + dot_u32_s4(qu0.y, x2, x3)
                + dot_u32_s4(qu0.z, x4, x5) + dot_u32_s4(qu0.w, x6, x7), su0, au0);

        if (valid1) {
            global const unsigned char *sbg1 = rg1 + (unsigned long)sb * 640ul;
            global const unsigned char *sbu1 = ru1 + (unsigned long)sb * 640ul;
            float sg1 = ((global const float *)sbg1)[lane];
            uint4 qg1 = ((global const uint4 *)(sbg1 + 128u))[lane];
            float su1 = ((global const float *)sbu1)[lane];
            uint4 qu1 = ((global const uint4 *)(sbu1 + 128u))[lane];
            ag1 = fma(dot_u32_s4(qg1.x, x0, x1) + dot_u32_s4(qg1.y, x2, x3)
                    + dot_u32_s4(qg1.z, x4, x5) + dot_u32_s4(qg1.w, x6, x7), sg1, ag1);
            au1 = fma(dot_u32_s4(qu1.x, x0, x1) + dot_u32_s4(qu1.y, x2, x3)
                    + dot_u32_s4(qu1.z, x4, x5) + dot_u32_s4(qu1.w, x6, x7), su1, au1);
        }
    }
    float tg0 = wave32_sum(ag0);
    float tu0 = wave32_sum(au0);
    if (lane == 0u) act_out[(unsigned long)k_idx * F + row0] = fast_silu(tg0) * tu0;
    if (valid1) {
        float tg1 = wave32_sum(ag1);
        float tu1 = wave32_sum(au1);
        if (lane == 0u) act_out[(unsigned long)k_idx * F + row0 + 1u] = fast_silu(tg1) * tu1;
    }
}

/* 9. High-Occupancy FUSED 8-Expert MoE Down (Q4A_G32, K=512, 0 LDS -> 100% L1/L2 hit, 8 rows/WG, wg_x=128) */
GZLA_KERNEL void moe_down_reduce_q4a(global const unsigned char *restrict w_down_exps,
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

/* 9b. High-Occupancy FUSED 8-Expert MoE Down (Q4_G32, K=512, 0 LDS -> 100% L1/L2 hit, 8 rows/WG, wg_x=128) */
GZLA_KERNEL void moe_down_reduce_q4(global const unsigned char *restrict w_down_exps,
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

    unsigned long exp_bytes = (unsigned long)D * 320ul;
    float total = 0.0f;
    /* 2x unrolled MLP: overlap 2 experts' global_load_b128s to hide DRAM latency */
    for (unsigned int k = 0; k < top_k; k += 2u) {
        unsigned int e0 = exp_ids[k], e1 = exp_ids[k + 1u];
        float ew0 = exp_weights[k], ew1 = exp_weights[k + 1u];
        global const unsigned char *rp0 = w_down_exps + (unsigned long)e0 * exp_bytes + (unsigned long)row * 320ul;
        global const unsigned char *rp1 = w_down_exps + (unsigned long)e1 * exp_bytes + (unsigned long)row * 320ul;
        float s0 = ((global const float *)rp0)[lane16];
        uint4 q0 = ((global const uint4 *)(rp0 + 64u))[lane16];
        float s1 = ((global const float *)rp1)[lane16];
        uint4 q1 = ((global const uint4 *)(rp1 + 64u))[lane16];
        global const float4 *xp0 = act_exps + (unsigned long)k * (F >> 2) + (unsigned long)lane16 * 8ul;
        global const float4 *xp1 = act_exps + (unsigned long)(k + 1u) * (F >> 2) + (unsigned long)lane16 * 8ul;
        float d0 = dot_u32_s4(q0.x, xp0[0], xp0[1]) + dot_u32_s4(q0.y, xp0[2], xp0[3])
                 + dot_u32_s4(q0.z, xp0[4], xp0[5]) + dot_u32_s4(q0.w, xp0[6], xp0[7]);
        float d1 = dot_u32_s4(q1.x, xp1[0], xp1[1]) + dot_u32_s4(q1.y, xp1[2], xp1[3])
                 + dot_u32_s4(q1.z, xp1[4], xp1[5]) + dot_u32_s4(q1.w, xp1[6], xp1[7]);
        total = fma(ew0, wave16_sum(d0 * s0), total);
        total = fma(ew1, wave16_sum(d1 * s1), total);
    }
    if (lane16 == 0u) {
        out[row] = fma(sh_gate[0], sh_down[row], total);
    }
}

/* 10. Hyper-Connection 4-stream grouped RMSNorm (grid_x = 4*256, wg_x = 256 -> 8 waves/stream) */
GZLA_KERNEL void hc_rmsnorm_4(global const float *restrict x,
                         global const float *restrict weight,
                         global float *restrict out,
                         unsigned int D,
                         float eps) {
    local float s_red[8];
    unsigned int c       = __builtin_amdgcn_workgroup_id_x();
    unsigned int tid     = __builtin_amdgcn_workitem_id_x();
    unsigned int wave_id = tid >> 5;
    unsigned int lane    = tid & 31u;
    global const float *xc = x      + (unsigned long)c * D;
    global const float *wc = weight + (unsigned long)c * D;
    global float       *yc = out    + (unsigned long)c * D;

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

/* 11. In-place SiLU on low-rank HC vector (grid_x = N, wg_x = 256) */
GZLA_KERNEL void silu_inplace(global float *restrict x, unsigned int N) {
    unsigned int idx = __builtin_amdgcn_workgroup_id_x() * 256u + __builtin_amdgcn_workitem_id_x();
    if (idx < N) x[idx] = fast_silu(x[idx]);
}

/* 12. HC pre-gate + mean over 4 streams (grid_x = D, wg_x = 256) */
GZLA_KERNEL void hc_pre_gate_mean(global const float *restrict xn,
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

/* 12b. FUSED HC SiLU(lo[0..255]) + Up GEMV (Q4_G32 K=256, 4 streams) + Sigmoid Gate + Mean
 * Eliminates silu_inplace, b_hc_gate R/W, and hc_pre_gate_mean (162 dispatches/token).
 * Grid: grid_x = ((D + 31) / 32) * 256, wg_x = 256 (32 sub-waves of 8 lanes -> 32 cols/WG) */
GZLA_KERNEL void hc_up_gate_mean_q4_k256(global const unsigned char *restrict w_up,
                                    global const float *restrict lo_in,
                                    global const float *restrict xn,
                                    global float *restrict mixed,
                                    unsigned int D) {
    local float lo_lds[256];
    unsigned int tid   = __builtin_amdgcn_workitem_id_x();
    lo_lds[tid] = fast_silu(lo_in[tid]);
    __builtin_amdgcn_fence(__ATOMIC_ACQ_REL, "workgroup");
    __builtin_amdgcn_s_barrier();

    unsigned int sub   = tid >> 3;  /* 0..31 */
    unsigned int lane8 = tid & 7u;  /* 0..7 */
    unsigned int col   = __builtin_amdgcn_workgroup_id_x() * 32u + sub;
    if (col >= D) return;

    /* Preload 32 floats (8 float4s) from LDS into registers ONCE, reused across all 4 streams */
    local const float4 *xp4 = (local const float4 *)(lo_lds + lane8 * 32u);
    float4 x0 = xp4[0], x1 = xp4[1], x2 = xp4[2], x3 = xp4[3];
    float4 x4 = xp4[4], x5 = xp4[5], x6 = xp4[6], x7 = xp4[7];
    float acc = 0.0f;
    #pragma unroll
    for (unsigned int c = 0; c < 4u; c++) {
        unsigned int row = c * D + col;
        global const unsigned char *rp = w_up + (unsigned long)row * 160ul;
        float s = ((global const float *)rp)[lane8];
        uint4 q = ((global const uint4 *)(rp + 32u))[lane8];
        float d = dot_u32_s4(q.x, x0, x1) + dot_u32_s4(q.y, x2, x3)
                + dot_u32_s4(q.z, x4, x5) + dot_u32_s4(q.w, x6, x7);
        float gate = wave8_sum(d * s);
        if (lane8 == 0u) {
            acc = fma(xn[row], fast_sigmoid(gate), acc);
        }
    }
    if (lane8 == 0u) {
        mixed[col] = acc * 0.25f;
    }
}

/* 13. HC post-combine: res_hc[c][i] += block_out[i] * (2 * sigmoid(inject[c])) (grid_x = 4*D, wg_x = 256) */
GZLA_KERNEL void hc_post_combine(global float *restrict res_hc,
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

/* 13b. FUSED HC post-combine + next grouped RMSNorm (grid_x = 4*256, wg_x = 256)
 * Updates res_hc[c][i] in-place AND writes xn_out[c][i] in one pass (eliminates 79 dispatches/token) */
GZLA_KERNEL void hc_post_combine_rmsnorm_4(global float *restrict res_hc,
                                      global const float *restrict block_out,
                                      global const float *restrict inject,
                                      global const float *restrict norm_w,
                                      global float *restrict xn_out,
                                      unsigned int D,
                                      float eps) {
    local float s_red[8];
    unsigned int c       = __builtin_amdgcn_workgroup_id_x();
    unsigned int tid     = __builtin_amdgcn_workitem_id_x();
    unsigned int wave_id = tid >> 5;
    unsigned int lane    = tid & 31u;
    global float       *rc = res_hc + (unsigned long)c * D;
    global const float *wc = norm_w + (unsigned long)c * D;
    global float       *yc = xn_out + (unsigned long)c * D;

    float w = 2.0f * fast_sigmoid(inject[c]);
    float ss = 0.0f;
    for (unsigned int i = tid; i < D; i += 256u) {
        float v = fma(block_out[i], w, rc[i]);
        rc[i] = v;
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
        yc[i] = rc[i] * inv_rms * wc[i];
    }
}

/* 14a. GDN causal depthwise conv1d (kern=4) + state update + SiLU (grid_x = 8192, wg_x = 256) */
GZLA_KERNEL void gdn_conv_silu(global const float *restrict qkv_in,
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
GZLA_KERNEL void gdn_l2_norm(global float *restrict qk,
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

/* 14b2. FUSED GDN causal conv1d + SiLU + Q/K L2-norm (grid_x = 64*32, wg_x = 32, 1 head=128ch/WG) */
GZLA_KERNEL void gdn_conv_silu_l2(global const float *restrict qkv_in,
                             global float *restrict conv_state,
                             global const float *restrict conv_w,
                             global float *restrict conv_out,
                             unsigned int n_qk_heads,
                             float eps) {
    unsigned int h    = __builtin_amdgcn_workgroup_id_x(); /* 0..63 (0..31=Q/K, 32..63=V) */
    unsigned int lane = __builtin_amdgcn_workitem_id_x();  /* 0..31 */
    unsigned int base = h * 128u;
    float vals[4];
    float ss = 0.0f;
    #pragma unroll
    for (unsigned int k = 0; k < 4u; k++) {
        unsigned int ch = base + lane + k * 32u;
        global float *st = conv_state + (unsigned long)ch * 3ul;
        global const float *w = conv_w + (unsigned long)ch * 4ul;
        float h0 = st[0], h1 = st[1], h2 = st[2];
        float x  = qkv_in[ch];
        float y  = fma(w[0], h0, fma(w[1], h1, fma(w[2], h2, w[3] * x)));
        st[0] = h1; st[1] = h2; st[2] = x;
        float v = fast_silu(y);
        vals[k] = v;
        ss = fma(v, v, ss);
    }
    if (h < n_qk_heads) {
        float inv_l2 = __builtin_amdgcn_rsqf(wave32_sum(ss) + eps);
        #pragma unroll
        for (unsigned int k = 0; k < 4u; k++) {
            conv_out[base + lane + k * 32u] = vals[k] * inv_l2;
        }
    } else {
        #pragma unroll
        for (unsigned int k = 0; k < 4u; k++) {
            conv_out[base + lane + k * 32u] = vals[k];
        }
    }
}

/* 14c. GDN beta = sigmoid(ba[0..31]), g = softplus(ba[32..63] + dt) * ssm_a (1 WG, wg_x=32) */
GZLA_KERNEL void gdn_beta_gate(global const float *restrict ba,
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
GZLA_KERNEL void gdn_recurrence(global const float4 *restrict q,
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

/* 15b. FUSED GDN beta/decay + recurrence (eliminates 30 gdn_beta_gate dispatches) */
GZLA_KERNEL void gdn_recurrence_fused(global const float4 *restrict q,
                                 global const float4 *restrict k,
                                 global const float *restrict v,
                                 global const float *restrict ba,
                                 global const float *restrict ssm_dt,
                                 global const float *restrict ssm_a,
                                 global float4 *restrict state,
                                 global float *restrict out,
                                 unsigned int n_k_heads,
                                 unsigned int n_v_heads) {
    unsigned int tid     = __builtin_amdgcn_workitem_id_x();
    unsigned int wave_id = tid >> 5;
    unsigned int lane    = tid & 31u;
    unsigned int grow    = __builtin_amdgcn_workgroup_id_x() * 4u + wave_id;
    unsigned int h       = grow >> 7;
    unsigned int j       = grow & 127u;
    if (h >= n_v_heads) return;

    unsigned int kh = h % n_k_heads;
    float bval  = fast_sigmoid(ba[h]);
    float gval  = fast_softplus(ba[n_v_heads + h] + ssm_dt[h]) * ssm_a[h];
    float decay = fast_exp(gval);
    float vj    = v[(unsigned long)h * 128ul + j];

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
    float o  = wave32_sum(pq) * 0.08838834764831844f;
    if (lane == 0u) {
        out[(unsigned long)h * 128ul + j] = o;
    }
}

/* 16. GDN per-head gated RMSNorm: rmsnorm(out[h], ssm_norm) * sigmoid(z[h]) (grid_x=32*32, wg_x=32) */
GZLA_KERNEL void gdn_gated_rmsnorm(global const float *restrict attn_out,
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
GZLA_KERNEL void qsa_qk_norm_rope_kv(global const float *restrict q_full,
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
        global half *kd = k_cache + kv_off;
        global half *vd = v_cache + kv_off;

        float ss = 0.0f;
        for (unsigned int i = lane; i < head_dim; i += 32u) {
            float v = ks[i];
            ss = fma(v, v, ss);
            vd[i] = (half)vs[i];
        }
        ss = wave32_sum(ss);
        float inv_rms = __builtin_amdgcn_rsqf(ss / (float)head_dim + eps);

        if (lane < half_rot) {
            float x0 = ks[lane]            * inv_rms * k_norm[lane];
            float x1 = ks[lane + half_rot] * inv_rms * k_norm[lane + half_rot];
            float c  = cos_tab[lane];
            float s  = sin_tab[lane];
            kd[lane]            = (half)(x0 * c - x1 * s);
            kd[lane + half_rot] = (half)(x0 * s + x1 * c);
        }
        for (unsigned int i = n_rot + lane; i < head_dim; i += 32u) {
            kd[i] = (half)(ks[i] * inv_rms * k_norm[i]);
        }
    }
}

/* 18. Flash-Decoding 8-wave GQA online-softmax (H=16, KVH=2, HD=256) + sigmoid output gate
 * 8 waves/WG split seq_len across 128 waves (saturates all 80 SIMDs at long context!).
 * Grid: grid_x = n_head * 256, wg_x = 256 */
GZLA_KERNEL void qsa_gqa_attn_gated(global const float *restrict q,
                               global const float *restrict gate,
                               global const half *restrict k_cache,
                               global const half *restrict v_cache,
                               global float *restrict out,
                               unsigned int n_head,
                               unsigned int n_kv_head,
                               unsigned int head_dim,
                               unsigned int seq_len,
                               float inv_sqrt_d) {
    local float s_m[8];
    local float s_l[8];
    local float s_acc[8][256];
    unsigned int h       = __builtin_amdgcn_workgroup_id_x();
    unsigned int tid     = __builtin_amdgcn_workitem_id_x();
    unsigned int wave_id = tid >> 5;
    unsigned int lane    = tid & 31u;
    if (h >= n_head) return;
    unsigned int kvh = h / (n_head / n_kv_head);
    global const float *qh = q    + (unsigned long)h * head_dim;
    global const float *gh = gate + (unsigned long)h * head_dim;
    global float       *oh = out  + (unsigned long)h * head_dim;

    float qv[8], acc[8];
    #pragma unroll
    for (unsigned int k = 0; k < 8u; k++) {
        qv[k]  = qh[lane + k * 32u];
        acc[k] = 0.0f;
    }

    float m_max = -1e30f;
    float l_sum = 0.0f;
    for (unsigned int t = wave_id; t < seq_len; t += 8u) {
        unsigned long kv_off = ((unsigned long)t * n_kv_head + kvh) * head_dim;
        global const half *kt = k_cache + kv_off;
        global const half *vt = v_cache + kv_off;
        float dot = 0.0f;
        #pragma unroll
        for (unsigned int k = 0; k < 8u; k++) {
            dot = fma(qv[k], (float)kt[lane + k * 32u], dot);
        }
        float score = wave32_sum(dot) * inv_sqrt_d;
        float m_new = (score > m_max) ? score : m_max;
        float alpha = (l_sum > 0.0f) ? fast_exp(m_max - m_new) : 0.0f;
        float p     = fast_exp(score - m_new);
        l_sum = l_sum * alpha + p;
        #pragma unroll
        for (unsigned int k = 0; k < 8u; k++) {
            acc[k] = fma(p, (float)vt[lane + k * 32u], acc[k] * alpha);
        }
        m_max = m_new;
    }
    if (lane == 0u) { s_m[wave_id] = m_max; s_l[wave_id] = l_sum; }
    #pragma unroll
    for (unsigned int k = 0; k < 8u; k++) {
        s_acc[wave_id][lane + k * 32u] = acc[k];
    }
    __builtin_amdgcn_fence(__ATOMIC_ACQ_REL, "workgroup");
    __builtin_amdgcn_s_barrier();

    /* All 256 threads reduce 1 output dim each across the 8 waves */
    float mg = s_m[0];
    #pragma unroll
    for (unsigned int w = 1u; w < 8u; w++) if (s_m[w] > mg) mg = s_m[w];
    float lg = 0.0f, og = 0.0f;
    #pragma unroll
    for (unsigned int w = 0u; w < 8u; w++) {
        if (s_l[w] > 0.0f) {
            float sc = fast_exp(s_m[w] - mg);
            lg = fma(s_l[w], sc, lg);
            og = fma(s_acc[w][tid], sc, og);
        }
    }
    oh[tid] = (og / lg) * fast_sigmoid(gh[tid]);
}

/* 19a. PLE grouped RMSNorm + signed-sqrt sigmoid gate + norm_conv (grid_x=4*32, wg_x=32) */
GZLA_KERNEL void ple_gate_norm(global const float *restrict key,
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
GZLA_KERNEL void ple_dilated_conv_add(global const float *restrict normed,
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

/* ======================================================================
 * 20. Native MTP Speculative Decoding & F32 MoE Helpers (0 LDS, 0 scratch)
 * ====================================================================== */

/* 20a. F32 MoE Gate + Up + SwiGLU (for Q8_0-dequantized MTP experts, 8 rows/WG, wg_x=128, grid_y=top_k) */
GZLA_KERNEL void moe_gate_up_swiglu_f32(global const float4 *restrict w_gate_exps,
                                   global const float4 *restrict w_up_exps,
                                   global const float4 *restrict x,
                                   global const unsigned int *restrict exp_ids,
                                   global float *restrict act_out,
                                   unsigned int F,
                                   unsigned int K) {
    unsigned int tid     = __builtin_amdgcn_workitem_id_x();
    unsigned int wave_id = tid >> 5;
    unsigned int lane    = tid & 31u;
    unsigned int row0    = (__builtin_amdgcn_workgroup_id_x() * 4u + wave_id) * 2u;
    unsigned int k_idx   = __builtin_amdgcn_workgroup_id_y();
    if (row0 >= F) return;
    unsigned int valid1  = (row0 + 1u < F);

    unsigned int e  = exp_ids[k_idx];
    unsigned int k4 = K >> 2;
    unsigned long exp_stride = (unsigned long)F * k4;
    global const float4 *rg0 = w_gate_exps + (unsigned long)e * exp_stride + (unsigned long)row0 * k4;
    global const float4 *ru0 = w_up_exps   + (unsigned long)e * exp_stride + (unsigned long)row0 * k4;
    global const float4 *rg1 = rg0 + (valid1 ? (unsigned long)k4 : 0ul);
    global const float4 *ru1 = ru0 + (valid1 ? (unsigned long)k4 : 0ul);

    float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
    for (unsigned int i = lane; i < k4; i += 32u) {
        float4 xv = x[i];
        float4 g0 = rg0[i];
        float4 u0 = ru0[i];
        ag0 = fma(g0.x, xv.x, fma(g0.y, xv.y, fma(g0.z, xv.z, fma(g0.w, xv.w, ag0))));
        au0 = fma(u0.x, xv.x, fma(u0.y, xv.y, fma(u0.z, xv.z, fma(u0.w, xv.w, au0))));
        if (valid1) {
            float4 g1 = rg1[i];
            float4 u1 = ru1[i];
            ag1 = fma(g1.x, xv.x, fma(g1.y, xv.y, fma(g1.z, xv.z, fma(g1.w, xv.w, ag1))));
            au1 = fma(u1.x, xv.x, fma(u1.y, xv.y, fma(u1.z, xv.z, fma(u1.w, xv.w, au1))));
        }
    }
    float tg0 = wave32_sum(ag0);
    float tu0 = wave32_sum(au0);
    if (lane == 0u) act_out[(unsigned long)k_idx * F + row0] = fast_silu(tg0) * tu0;
    if (valid1) {
        float tg1 = wave32_sum(ag1);
        float tu1 = wave32_sum(au1);
        if (lane == 0u) act_out[(unsigned long)k_idx * F + row0 + 1u] = fast_silu(tg1) * tu1;
    }
}

/* 20b. F32 MoE Down + Weighted Sum + Shared Expert Add (4 rows/WG, wg_x=128) */
GZLA_KERNEL void moe_down_reduce_f32(global const float4 *restrict w_down_exps,
                                global const float4 *restrict act_exps,
                                global const unsigned int *restrict exp_ids,
                                global const float *restrict exp_weights,
                                global const float *restrict sh_down,
                                global const float *restrict sh_gate,
                                global float *restrict out,
                                unsigned int D,
                                unsigned int F,
                                unsigned int top_k) {
    unsigned int tid     = __builtin_amdgcn_workitem_id_x();
    unsigned int wave_id = tid >> 5;
    unsigned int lane    = tid & 31u;
    unsigned int row     = __builtin_amdgcn_workgroup_id_x() * 4u + wave_id;
    if (row >= D) return;

    unsigned int f4 = F >> 2;
    unsigned long exp_stride = (unsigned long)D * f4;
    float total = 0.0f;
    for (unsigned int k = 0; k < top_k; k++) {
        unsigned int e = exp_ids[k];
        float ew = exp_weights[k];
        global const float4 *rp = w_down_exps + (unsigned long)e * exp_stride + (unsigned long)row * f4;
        global const float4 *xp = act_exps + (unsigned long)k * f4;
        float acc = 0.0f;
        for (unsigned int i = lane; i < f4; i += 32u) {
            float4 wv = rp[i];
            float4 xv = xp[i];
            acc = fma(wv.x, xv.x, fma(wv.y, xv.y, fma(wv.z, xv.z, fma(wv.w, xv.w, acc))));
        }
        total = fma(ew, wave32_sum(acc), total);
    }
    if (lane == 0u) {
        out[row] = fma(sh_gate[0], sh_down[row], total);
    }
}

/* 20c. MTP concat [e_norm(D), h_norm(D or mean-over-4-HC)] -> out_2d[2*D] (grid_x=D, wg_x=256) */
GZLA_KERNEL void mtp_concat_eh(global const float *restrict e_norm,
                          global const float *restrict h_norm,
                          global float *restrict out_2d,
                          unsigned int D,
                          unsigned int h_is_hc) {
    unsigned int i = __builtin_amdgcn_workgroup_id_x() * 256u + __builtin_amdgcn_workitem_id_x();
    if (i >= D) return;
    out_2d[i] = e_norm[i];
    float hv;
    if (h_is_hc != 0u) {
        hv = 0.25f * ((h_norm[i] + h_norm[D + i]) + (h_norm[2u * D + i] + h_norm[3u * D + i]));
    } else {
        hv = h_norm[i];
    }
    out_2d[D + i] = hv;
}

/* 20d. Broadcast [D] -> [hc_count * D] (grid_x = hc_count * D, wg_x = 256) */
GZLA_KERNEL void mtp_broadcast_hc(global const float *restrict src_d,
                             global float *restrict dst_hc,
                             unsigned int D,
                             unsigned int hc_count) {
    unsigned int idx = __builtin_amdgcn_workgroup_id_x() * 256u + __builtin_amdgcn_workitem_id_x();
    if (idx >= hc_count * D) return;
    dst_hc[idx] = src_d[idx % D];
}

/* 20e. In-place vector add: dst[i] += src[i] (grid_x = N, wg_x = 256) */
GZLA_KERNEL void vec_add_inplace_f32(global float *restrict dst,
                                global const float *restrict src,
                                unsigned int N) {
    unsigned int idx = __builtin_amdgcn_workgroup_id_x() * 256u + __builtin_amdgcn_workitem_id_x();
    if (idx < N) dst[idx] += src[idx];
}

/* 20f. Coalesced GPU float copy for GDN/PLE state rollback & hidden capture (grid_x = N, wg_x = 256) */
GZLA_KERNEL void buf_copy_f32(global float *restrict dst,
                         global const float *restrict src,
                         unsigned int N) {
    unsigned int idx = __builtin_amdgcn_workgroup_id_x() * 256u + __builtin_amdgcn_workitem_id_x();
    if (idx < N) dst[idx] = src[idx];
}

/* ======================================================================
 * 21. Qwen3.8-Flash-Next Native Quantized MoE Kernels (Q8_0, Q5_1, Q4_K, Q5_K)
 *     All 0 LDS, 0 private scratch, arbitrary D/F/top_k.
 * ====================================================================== */

static __attribute__((always_inline)) void get_scale_min_k4_dev(unsigned int j,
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

/* 21a. Q8_0 MoE Gate + Up + SwiGLU (4 rows/WG, wg_x=128, grid_y=top_k) */
GZLA_KERNEL void moe_gate_up_swiglu_q8_0(global const unsigned char *restrict w_gate_exps,
                                    global const unsigned char *restrict w_up_exps,
                                    global const float *restrict x,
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

    unsigned int e  = exp_ids[k_idx];
    unsigned int nb = K >> 5;
    unsigned long row_bytes = (unsigned long)nb * 34ul;
    unsigned long exp_bytes = (unsigned long)F * row_bytes;
    global const unsigned char *rg = w_gate_exps + (unsigned long)e * exp_bytes + (unsigned long)row * row_bytes;
    global const unsigned char *ru = w_up_exps   + (unsigned long)e * exp_bytes + (unsigned long)row * row_bytes;

    float ag = 0.0f, au = 0.0f;
    for (unsigned int b = 0; b < nb; b++) {
        float xv = x[(unsigned long)b * 32ul + lane];
        global const unsigned char *bg = rg + (unsigned long)b * 34ul;
        global const unsigned char *bu = ru + (unsigned long)b * 34ul;
        float dg = (float)(*(global const half *)bg);
        float du = (float)(*(global const half *)bu);
        signed char qg = ((global const signed char *)(bg + 2))[lane];
        signed char qu = ((global const signed char *)(bu + 2))[lane];
        ag = fma(dg * (float)qg, xv, ag);
        au = fma(du * (float)qu, xv, au);
    }
    float tg = wave32_sum(ag);
    float tu = wave32_sum(au);
    if (lane == 0u) act_out[(unsigned long)k_idx * F + row] = fast_silu(tg) * tu;
}

/* 21b. Q4_K MoE Gate + Up + SwiGLU (K multiple of 256, 4 rows/WG, wg_x=128, grid_y=top_k) */
GZLA_KERNEL void moe_gate_up_swiglu_q4k(global const unsigned char *restrict w_gate_exps,
                                   global const unsigned char *restrict w_up_exps,
                                   global const float *restrict x,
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

    unsigned int e  = exp_ids[k_idx];
    unsigned int nb = K >> 8;
    unsigned long row_bytes = (unsigned long)nb * 144ul;
    unsigned long exp_bytes = (unsigned long)F * row_bytes;
    global const unsigned char *rg = w_gate_exps + (unsigned long)e * exp_bytes + (unsigned long)row * row_bytes;
    global const unsigned char *ru = w_up_exps   + (unsigned long)e * exp_bytes + (unsigned long)row * row_bytes;

    float ag = 0.0f, au = 0.0f;
    for (unsigned int b = 0; b < nb; b++) {
        global const float *xb = x + (unsigned long)b * 256ul;
        global const unsigned char *bg = rg + (unsigned long)b * 144ul;
        global const unsigned char *bu = ru + (unsigned long)b * 144ul;
        float dg = (float)(*(global const half *)bg), dmg = (float)(*(global const half *)(bg + 2));
        float du = (float)(*(global const half *)bu), dmu = (float)(*(global const half *)(bu + 2));
        global const unsigned char *scg = bg + 4;
        global const unsigned char *scu = bu + 4;
        #pragma unroll
        for (unsigned int g = 0; g < 4u; g++) {
            float x0 = xb[g * 64u + lane];
            float x1 = xb[g * 64u + 32u + lane];
            unsigned int s1, m1, s2, m2;
            get_scale_min_k4_dev(2u * g + 0u, scg, &s1, &m1);
            get_scale_min_k4_dev(2u * g + 1u, scg, &s2, &m2);
            unsigned char qg = bg[16u + g * 32u + lane];
            float wg0 = fma(dg * (float)s1, (float)(qg & 0x0Fu), -(dmg * (float)m1));
            float wg1 = fma(dg * (float)s2, (float)(qg >> 4),    -(dmg * (float)m2));
            ag = fma(wg0, x0, fma(wg1, x1, ag));

            get_scale_min_k4_dev(2u * g + 0u, scu, &s1, &m1);
            get_scale_min_k4_dev(2u * g + 1u, scu, &s2, &m2);
            unsigned char qu = bu[16u + g * 32u + lane];
            float wu0 = fma(du * (float)s1, (float)(qu & 0x0Fu), -(dmu * (float)m1));
            float wu1 = fma(du * (float)s2, (float)(qu >> 4),    -(dmu * (float)m2));
            au = fma(wu0, x0, fma(wu1, x1, au));
        }
    }
    float tg = wave32_sum(ag);
    float tu = wave32_sum(au);
    if (lane == 0u) act_out[(unsigned long)k_idx * F + row] = fast_silu(tg) * tu;
}

/* 21c. Q5_K MoE Gate + Up + SwiGLU (K multiple of 256, 4 rows/WG, wg_x=128, grid_y=top_k) */
GZLA_KERNEL void moe_gate_up_swiglu_q5k(global const unsigned char *restrict w_gate_exps,
                                   global const unsigned char *restrict w_up_exps,
                                   global const float *restrict x,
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

    unsigned int e  = exp_ids[k_idx];
    unsigned int nb = K >> 8;
    unsigned long row_bytes = (unsigned long)nb * 176ul;
    unsigned long exp_bytes = (unsigned long)F * row_bytes;
    global const unsigned char *rg = w_gate_exps + (unsigned long)e * exp_bytes + (unsigned long)row * row_bytes;
    global const unsigned char *ru = w_up_exps   + (unsigned long)e * exp_bytes + (unsigned long)row * row_bytes;

    float ag = 0.0f, au = 0.0f;
    for (unsigned int b = 0; b < nb; b++) {
        global const float *xb = x + (unsigned long)b * 256ul;
        global const unsigned char *bg = rg + (unsigned long)b * 176ul;
        global const unsigned char *bu = ru + (unsigned long)b * 176ul;
        float dg = (float)(*(global const half *)bg), dmg = (float)(*(global const half *)(bg + 2));
        float du = (float)(*(global const half *)bu), dmu = (float)(*(global const half *)(bu + 2));
        global const unsigned char *scg = bg + 4;
        global const unsigned char *scu = bu + 4;
        unsigned char qhg = bg[16u + lane];
        unsigned char qhu = bu[16u + lane];
        #pragma unroll
        for (unsigned int g = 0; g < 4u; g++) {
            float x0 = xb[g * 64u + lane];
            float x1 = xb[g * 64u + 32u + lane];
            unsigned int u1 = 1u << (2u * g);
            unsigned int u2 = 1u << (2u * g + 1u);
            unsigned int s1, m1, s2, m2;
            get_scale_min_k4_dev(2u * g + 0u, scg, &s1, &m1);
            get_scale_min_k4_dev(2u * g + 1u, scg, &s2, &m2);
            unsigned char qg = bg[48u + g * 32u + lane];
            unsigned int vg0 = (unsigned int)(qg & 0x0Fu) + ((qhg & u1) ? 16u : 0u);
            unsigned int vg1 = (unsigned int)(qg >> 4)    + ((qhg & u2) ? 16u : 0u);
            ag = fma(fma(dg * (float)s1, (float)vg0, -(dmg * (float)m1)), x0,
                     fma(fma(dg * (float)s2, (float)vg1, -(dmg * (float)m2)), x1, ag));

            get_scale_min_k4_dev(2u * g + 0u, scu, &s1, &m1);
            get_scale_min_k4_dev(2u * g + 1u, scu, &s2, &m2);
            unsigned char qu = bu[48u + g * 32u + lane];
            unsigned int vu0 = (unsigned int)(qu & 0x0Fu) + ((qhu & u1) ? 16u : 0u);
            unsigned int vu1 = (unsigned int)(qu >> 4)    + ((qhu & u2) ? 16u : 0u);
            au = fma(fma(du * (float)s1, (float)vu0, -(dmu * (float)m1)), x0,
                     fma(fma(du * (float)s2, (float)vu1, -(dmu * (float)m2)), x1, au));
        }
    }
    float tg = wave32_sum(ag);
    float tu = wave32_sum(au);
    if (lane == 0u) act_out[(unsigned long)k_idx * F + row] = fast_silu(tg) * tu;
}

/* 21d. Q8_0 MoE Down + Weighted Sum + Shared Expert Add (4 rows/WG, wg_x=128) */
GZLA_KERNEL void moe_down_reduce_q8_0(global const unsigned char *restrict w_down_exps,
                                 global const float *restrict act_exps,
                                 global const unsigned int *restrict exp_ids,
                                 global const float *restrict exp_weights,
                                 global const float *restrict sh_down,
                                 global const float *restrict sh_gate,
                                 global float *restrict out,
                                 unsigned int D,
                                 unsigned int F,
                                 unsigned int top_k) {
    unsigned int tid     = __builtin_amdgcn_workitem_id_x();
    unsigned int wave_id = tid >> 5;
    unsigned int lane    = tid & 31u;
    unsigned int row     = __builtin_amdgcn_workgroup_id_x() * 4u + wave_id;
    if (row >= D) return;

    unsigned int nb = F >> 5;
    unsigned long row_bytes = (unsigned long)nb * 34ul;
    unsigned long exp_bytes = (unsigned long)D * row_bytes;
    float total = 0.0f;
    for (unsigned int k = 0; k < top_k; k++) {
        unsigned int e = exp_ids[k];
        float ew = exp_weights[k];
        global const unsigned char *rp = w_down_exps + (unsigned long)e * exp_bytes + (unsigned long)row * row_bytes;
        global const float *xp = act_exps + (unsigned long)k * F;
        float acc = 0.0f;
        for (unsigned int b = 0; b < nb; b++) {
            global const unsigned char *blk = rp + (unsigned long)b * 34ul;
            float d = (float)(*(global const half *)blk);
            signed char q = ((global const signed char *)(blk + 2))[lane];
            acc = fma(d * (float)q, xp[(unsigned long)b * 32ul + lane], acc);
        }
        total = fma(ew, wave32_sum(acc), total);
    }
    if (lane == 0u) {
        out[row] = fma(sh_gate[0], sh_down[row], total);
    }
}

/* 21e. Q5_1 MoE Down + Weighted Sum + Shared Expert Add (4 rows/WG, wg_x=128) */
GZLA_KERNEL void moe_down_reduce_q5_1(global const unsigned char *restrict w_down_exps,
                                 global const float *restrict act_exps,
                                 global const unsigned int *restrict exp_ids,
                                 global const float *restrict exp_weights,
                                 global const float *restrict sh_down,
                                 global const float *restrict sh_gate,
                                 global float *restrict out,
                                 unsigned int D,
                                 unsigned int F,
                                 unsigned int top_k) {
    unsigned int tid     = __builtin_amdgcn_workitem_id_x();
    unsigned int wave_id = tid >> 5;
    unsigned int lane    = tid & 31u;
    unsigned int row     = __builtin_amdgcn_workgroup_id_x() * 4u + wave_id;
    if (row >= D) return;

    unsigned int nb = F >> 5;
    unsigned long row_bytes = (unsigned long)nb * 24ul;
    unsigned long exp_bytes = (unsigned long)D * row_bytes;
    unsigned int l16 = lane & 15u;
    unsigned int hi  = lane >> 4;
    float total = 0.0f;
    for (unsigned int k = 0; k < top_k; k++) {
        unsigned int e = exp_ids[k];
        float ew = exp_weights[k];
        global const unsigned char *rp = w_down_exps + (unsigned long)e * exp_bytes + (unsigned long)row * row_bytes;
        global const float *xp = act_exps + (unsigned long)k * F;
        float acc = 0.0f;
        for (unsigned int b = 0; b < nb; b++) {
            global const unsigned char *blk = rp + (unsigned long)b * 24ul;
            float d = (float)(*(global const half *)blk);
            float m = (float)(*(global const half *)(blk + 2));
            unsigned int qh = *(global const unsigned int *)(blk + 4);
            unsigned char qb = blk[8u + l16];
            unsigned int nib = hi ? (unsigned int)(qb >> 4) : (unsigned int)(qb & 0x0Fu);
            unsigned int hbit = ((qh >> lane) & 1u) << 4;
            float w = fma((float)(nib | hbit), d, m);
            acc = fma(w, xp[(unsigned long)b * 32ul + lane], acc);
        }
        total = fma(ew, wave32_sum(acc), total);
    }
    if (lane == 0u) {
        out[row] = fma(sh_gate[0], sh_down[row], total);
    }
}
