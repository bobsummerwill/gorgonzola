/*
 * Gorgonzola wave32 pre-swizzled Q4_G32 GEMV kernel (gfx1151, -nogpulib).
 *
 * Each workgroup has 256 threads = 8 wave32s, computing 8 output rows in parallel.
 * Every wave32 reads one 640-byte superblock (1024 weights) at a time:
 *   - scales[32]  : 128-byte coalesced wave32 load
 *   - quants[16][32] : 16 coalesced 32-byte wave32 loads (2 signed int4/byte)
 * In-register sign-extended 4-bit dequant + wave32 ds_bpermute reduction.
 */
static inline float wave32_sum(float v) {
    unsigned int lane = __builtin_amdgcn_workitem_id_x() & 31u;
    for (unsigned int off = 16u; off > 0u; off >>= 1u) {
        int other = __builtin_amdgcn_ds_bpermute((int)((lane ^ off) * 4u), as_int(v));
        v += as_float(other);
    }
    return v;
}

kernel void gemv_q4_gzla(global const unsigned char *restrict w_q4,
                         global const float *restrict x,
                         global float *restrict y,
                         unsigned int M,
                         unsigned int K) {
    unsigned int tid     = __builtin_amdgcn_workitem_id_x();
    unsigned int wave_id = tid >> 5;
    unsigned int lane    = tid & 31u;
    unsigned int row     = __builtin_amdgcn_workgroup_id_x() * 8u + wave_id;
    if (row >= M) return;

    unsigned int n_sb = K >> 10; /* K / 1024 */
    global const unsigned char *row_ptr = w_q4 + (unsigned long)row * (unsigned long)n_sb * 640ul;

    float acc = 0.0f;
    for (unsigned int sb = 0; sb < n_sb; sb++) {
        global const unsigned char *sb_ptr = row_ptr + (unsigned long)sb * 640ul;
        float scale = ((global const float *)sb_ptr)[lane];
        global const unsigned char *qptr = sb_ptr + 128u;
        global const float *xl = x + (unsigned long)sb * 1024ul + (unsigned long)lane * 32ul;

        float lane_acc = 0.0f;
        #pragma unroll
        for (unsigned int p = 0; p < 16u; p++) {
            unsigned char packed = qptr[p * 32u + lane];
            int q0 = ((int)(char)(packed << 4)) >> 4;
            int q1 = ((int)(char)packed) >> 4;
            lane_acc = fma((float)q0, xl[2u * p + 0u], lane_acc);
            lane_acc = fma((float)q1, xl[2u * p + 1u], lane_acc);
        }
        acc = fma(lane_acc, scale, acc);
    }

    float total = wave32_sum(acc);
    if (lane == 0u) {
        y[row] = total;
    }
}
