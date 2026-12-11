#include "gzla.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static inline int8_t clamp_i4(int v) {
    if (v < -8) return -8;
    if (v >  7) return  7;
    return (int8_t)v;
}

size_t gzla_q4_matrix_bytes(uint32_t M, uint32_t K) {
    uint32_t n_sb = K / GZLA_SUPERBLOCK_WEIGHTS;
    return (size_t)M * (size_t)n_sb * GZLA_SUPERBLOCK_BYTES;
}

void gzla_pack_q4_row(const float *src, uint8_t *dst, uint32_t K) {
    uint32_t n_sb = K / GZLA_SUPERBLOCK_WEIGHTS;
    for (uint32_t sb = 0; sb < n_sb; sb++) {
        const float *in_sb = src + (size_t)sb * GZLA_SUPERBLOCK_WEIGHTS;
        uint8_t *out_sb    = dst + (size_t)sb * GZLA_SUPERBLOCK_BYTES;
        float *scales      = (float *)out_sb;
        uint8_t *quants    = out_sb + 32 * sizeof(float);

        /*
         * Lane l (0..31) owns 32 contiguous weights: in_sb[l*32 .. l*32+31].
         * Its scale sits at scales[l].
         * Its 16 packed nibble pairs sit at quants[p * 32 + l] for p = 0..15,
         * so when all 32 lanes read stripe p simultaneously, they access 32
         * contiguous bytes (100% coalesced wave32 transaction).
         */
        for (uint32_t l = 0; l < 32; l++) {
            const float *g = in_sb + l * 32;
            float amax = 0.0f;
            for (uint32_t i = 0; i < 32; i++) {
                float a = fabsf(g[i]);
                if (a > amax) amax = a;
            }
            float scale = (amax > 0.0f) ? (amax / 7.0f) : 0.0f;
            float inv_s = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
            scales[l] = scale;

            for (uint32_t p = 0; p < 16; p++) {
                int8_t q0 = clamp_i4((int)lrintf(g[2 * p + 0] * inv_s));
                int8_t q1 = clamp_i4((int)lrintf(g[2 * p + 1] * inv_s));
                uint8_t packed = (uint8_t)((q0 & 0x0F) | ((q1 & 0x0F) << 4));
                quants[p * 32 + l] = packed;
            }
        }
    }
}

void gzla_unpack_q4_row(const uint8_t *src, float *dst, uint32_t K) {
    uint32_t n_sb = K / GZLA_SUPERBLOCK_WEIGHTS;
    for (uint32_t sb = 0; sb < n_sb; sb++) {
        const uint8_t *in_sb = src + (size_t)sb * GZLA_SUPERBLOCK_BYTES;
        float *out_sb        = dst + (size_t)sb * GZLA_SUPERBLOCK_WEIGHTS;
        const float *scales  = (const float *)in_sb;
        const uint8_t *quants = in_sb + 32 * sizeof(float);

        for (uint32_t l = 0; l < 32; l++) {
            float s = scales[l];
            float *g = out_sb + l * 32;
            for (uint32_t p = 0; p < 16; p++) {
                uint8_t packed = quants[p * 32 + l];
                int8_t q0 = (int8_t)(packed << 4) >> 4;
                int8_t q1 = (int8_t)packed >> 4;
                g[2 * p + 0] = (float)q0 * s;
                g[2 * p + 1] = (float)q1 * s;
            }
        }
    }
}

void gzla_pack_q4_matrix(const float *src, uint8_t *dst, uint32_t M, uint32_t K) {
    size_t row_bytes = gzla_q4_matrix_bytes(1, K);
    for (uint32_t m = 0; m < M; m++) {
        gzla_pack_q4_row(src + (size_t)m * K, dst + (size_t)m * row_bytes, K);
    }
}

void gzla_cpu_gemv_q4(const uint8_t *w_q4, const float *x, float *y, uint32_t M, uint32_t K) {
    size_t row_bytes = gzla_q4_matrix_bytes(1, K);
    uint32_t n_sb = K / GZLA_SUPERBLOCK_WEIGHTS;
    for (uint32_t m = 0; m < M; m++) {
        const uint8_t *row = w_q4 + (size_t)m * row_bytes;
        float acc = 0.0f;
        for (uint32_t sb = 0; sb < n_sb; sb++) {
            const uint8_t *in_sb  = row + (size_t)sb * GZLA_SUPERBLOCK_BYTES;
            const float *scales   = (const float *)in_sb;
            const uint8_t *quants = in_sb + 32 * sizeof(float);
            const float *x_sb     = x + (size_t)sb * GZLA_SUPERBLOCK_WEIGHTS;
            for (uint32_t l = 0; l < 32; l++) {
                float s = scales[l];
                const float *xl = x_sb + l * 32;
                float lane_acc = 0.0f;
                for (uint32_t p = 0; p < 16; p++) {
                    uint8_t packed = quants[p * 32 + l];
                    int8_t q0 = (int8_t)(packed << 4) >> 4;
                    int8_t q1 = (int8_t)packed >> 4;
                    lane_acc += (float)q0 * xl[2 * p + 0] + (float)q1 * xl[2 * p + 1];
                }
                acc += lane_acc * s;
            }
        }
        y[m] = acc;
    }
}

int gzla_write_single_tensor_file(const char *path, const gzla_header_t *hdr,
                                  const char *tensor_name, uint32_t M, uint32_t K,
                                  const void *data, size_t nbytes) {
    FILE *f = fopen(path, "wb");
    if (!f) return -1;

    gzla_header_t h = *hdr;
    h.magic = GZLA_MAGIC;
    h.version = GZLA_VERSION;
    h.n_tensors = 1;
    h.data_offset = 4096;

    gzla_tensor_desc_t td;
    memset(&td, 0, sizeof(td));
    strncpy(td.name, tensor_name, sizeof(td.name) - 1);
    td.dtype = h.dtype;
    td.ndims = 2;
    td.shape[0] = M;
    td.shape[1] = K;
    td.offset = 0;
    td.nbytes = nbytes;

    if (fwrite(&h, sizeof(h), 1, f) != 1) { fclose(f); return -1; }
    if (fwrite(&td, sizeof(td), 1, f) != 1) { fclose(f); return -1; }

    long pos = ftell(f);
    if (pos < 0 || (uint64_t)pos > h.data_offset) { fclose(f); return -1; }
    size_t pad = (size_t)(h.data_offset - (uint64_t)pos);
    if (pad > 0) {
        uint8_t *zeros = calloc(1, pad);
        if (!zeros) { fclose(f); return -1; }
        fwrite(zeros, 1, pad, f);
        free(zeros);
    }
    if (fwrite(data, 1, nbytes, f) != nbytes) { fclose(f); return -1; }
    fclose(f);
    return 0;
}

int gzla_read_header(const char *path, gzla_header_t *hdr_out) {
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    if (fread(hdr_out, sizeof(*hdr_out), 1, f) != 1) { fclose(f); return -1; }
    fclose(f);
    if (hdr_out->magic != GZLA_MAGIC || hdr_out->version != GZLA_VERSION) return -2;
    return 0;
}
