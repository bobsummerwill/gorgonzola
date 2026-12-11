/*
 * Gorgonzola high-occupancy zero-barrier wave32 Q4_G32 GEMV kernel (gfx1151, -nogpulib).
 *
 * Optimizations:
 *  1. Zero LDS, zero workgroup barriers: non-coherent GTT keeps x (<=32 KB) hot in L1/L2.
 *  2. 128 threads/WG = 4 wave32s (4 rows/WG) with minimal VGPRs for max wave occupancy.
 *  3. Software-pipelined 2-superblock prefetch: issues next uint4 weight load before
 *     unpacking current superblock, hiding LPDDR5X latency.
 *  4. Hardware v_bfe_i32 ((int)__builtin_amdgcn_sbfe) 1-cycle signed nibble extraction.
 */
static __attribute__((always_inline)) float wave32_sum(float v) {
    unsigned int lane = __builtin_amdgcn_workitem_id_x() & 31u;
    for (unsigned int off = 16u; off > 0u; off >>= 1u) {
        int other = __builtin_amdgcn_ds_bpermute((int)((lane ^ off) * 4u), as_int(v));
        v += as_float(other);
    }
    return v;
}

static __attribute__((always_inline)) float dot_u32_f4x2(unsigned int w, float4 a, float4 b) {
    float acc = (float)(int)__builtin_amdgcn_sbfe(w,  0u, 4u) * a.x;
    acc = fma((float)(int)__builtin_amdgcn_sbfe(w,  4u, 4u), a.y, acc);
    acc = fma((float)(int)__builtin_amdgcn_sbfe(w,  8u, 4u), a.z, acc);
    acc = fma((float)(int)__builtin_amdgcn_sbfe(w, 12u, 4u), a.w, acc);
    acc = fma((float)(int)__builtin_amdgcn_sbfe(w, 16u, 4u), b.x, acc);
    acc = fma((float)(int)__builtin_amdgcn_sbfe(w, 20u, 4u), b.y, acc);
    acc = fma((float)(int)__builtin_amdgcn_sbfe(w, 24u, 4u), b.z, acc);
    acc = fma((float)(int)__builtin_amdgcn_sbfe(w, 28u, 4u), b.w, acc);
    return acc;
}

kernel void gemv_q4_gzla(global const unsigned char *restrict w_q4,
                         global const float4 *restrict x,
                         global float *restrict y,
                         unsigned int M,
                         unsigned int K) {
    unsigned int tid     = __builtin_amdgcn_workitem_id_x();
    unsigned int wave_id = tid >> 5;
    unsigned int lane    = tid & 31u;
    unsigned int row     = __builtin_amdgcn_workgroup_id_x() * 4u + wave_id;
    if (row >= M) return;

    unsigned int n_sb = K >> 10;
    global const unsigned char *row_ptr = w_q4 + (unsigned long)row * (unsigned long)n_sb * 640ul;

    float acc = 0.0f;

    /* Prefetch superblock 0 */
    float  s_cur = ((global const float *)row_ptr)[lane];
    uint4  q_cur = ((global const uint4 *)(row_ptr + 128u))[lane];

    for (unsigned int sb = 0; sb < n_sb; sb++) {
        float  s_nxt = 0.0f;
        uint4  q_nxt = (uint4)(0u);
        if (sb + 1u < n_sb) {
            global const unsigned char *sb_n = row_ptr + (unsigned long)(sb + 1u) * 640ul;
            s_nxt = ((global const float *)sb_n)[lane];
            q_nxt = ((global const uint4 *)(sb_n + 128u))[lane];
        }

        global const float4 *xl = x + (unsigned long)sb * 256ul + (unsigned long)lane * 8ul;
        float d = dot_u32_f4x2(q_cur.x, xl[0], xl[1]);
        d      += dot_u32_f4x2(q_cur.y, xl[2], xl[3]);
        d      += dot_u32_f4x2(q_cur.z, xl[4], xl[5]);
        d      += dot_u32_f4x2(q_cur.w, xl[6], xl[7]);
        acc     = fma(d, s_cur, acc);

        s_cur = s_nxt;
        q_cur = q_nxt;
    }

    float total = wave32_sum(acc);
    if (lane == 0u) {
        y[row] = total;
    }
}
