#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "arch.h"
#include "gzla.h"
#include "kfd.h"
#include "hsaco.h"

static void test_arch_profiles(void) {
    const gzla_arch_profile_t *p395 = gzla_arch_by_id(GZLA_ARCH_STRIX_395);
    const gzla_arch_profile_t *p495 = gzla_arch_by_id(GZLA_ARCH_GORGON_495);
    assert(p395->cu_count == 40 && p395->wave_size == 32 && p395->mall_mb == 32);
    assert(p495->id == GZLA_ARCH_GORGON_495 && p495->peak_bw_gb_s > p395->peak_bw_gb_s);
    assert(gzla_arch_from_gfx_version(110501)->id == GZLA_ARCH_STRIX_395);
    assert(gzla_arch_from_gfx_version(110502)->id == GZLA_ARCH_GORGON_495);
    printf("  [PASS] test_arch_profiles\n");
}

static void test_aql_packet_layout(void) {
    assert(sizeof(gzla_aql_dispatch_pkt_t) == 64);
    assert(sizeof(gzla_amd_signal_t) == 64);
    uint16_t h = gzla_aql_header(GZLA_HSA_PKT_TYPE_KERNEL_DISPATCH, true,
                                 GZLA_HSA_FENCE_SCOPE_SYSTEM, GZLA_HSA_FENCE_SCOPE_SYSTEM);
    assert((h & 0xFFu) == 2u);
    assert(((h >> 8) & 1u) == 1u);
    assert(((h >> 9) & 3u) == 2u);
    assert(((h >> 11) & 3u) == 2u);
    printf("  [PASS] test_aql_packet_layout\n");
}

static void test_gzla_pack_unpack_gemv(void) {
    const uint32_t M = 16, K = 2048;
    float *w_fp32 = (float *)malloc((size_t)M * K * sizeof(float));
    float *w_rec  = (float *)malloc((size_t)M * K * sizeof(float));
    float *x      = (float *)malloc(K * sizeof(float));
    float *y_q4   = (float *)malloc(M * sizeof(float));
    float *y_ref  = (float *)malloc(M * sizeof(float));
    size_t q_bytes = gzla_q4_matrix_bytes(M, K);
    uint8_t *w_q4 = (uint8_t *)malloc(q_bytes);

    for (size_t i = 0; i < (size_t)M * K; i++) w_fp32[i] = sinf((float)i * 0.023f) * 1.5f;
    for (uint32_t k = 0; k < K; k++) x[k] = cosf((float)k * 0.019f);

    gzla_pack_q4_matrix(w_fp32, w_q4, M, K);
    for (uint32_t m = 0; m < M; m++) {
        gzla_unpack_q4_row(w_q4 + (size_t)m * gzla_q4_matrix_bytes(1, K), w_rec + (size_t)m * K, K);
    }
    gzla_cpu_gemv_q4(w_q4, x, y_q4, M, K);
    for (uint32_t m = 0; m < M; m++) {
        float s = 0.0f;
        for (uint32_t k = 0; k < K; k++) s += w_rec[(size_t)m * K + k] * x[k];
        y_ref[m] = s;
        assert(fabsf(y_q4[m] - y_ref[m]) <= 1e-4f * (1.0f + fabsf(y_ref[m])));
    }

    /* File header round-trip */
    gzla_header_t hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.target_arch = 395;
    hdr.dtype = GZLA_DTYPE_Q4_G32;
    hdr.d_model = K;
    hdr.d_ff = M;
    assert(gzla_write_single_tensor_file("/tmp/test_gorgonzola.gzla", &hdr, "w", M, K, w_q4, q_bytes) == 0);
    gzla_header_t hdr2;
    assert(gzla_read_header("/tmp/test_gorgonzola.gzla", &hdr2) == 0);
    assert(hdr2.magic == GZLA_MAGIC && hdr2.d_model == K && hdr2.d_ff == M);
    remove("/tmp/test_gorgonzola.gzla");

    free(w_fp32); free(w_rec); free(x); free(y_q4); free(y_ref); free(w_q4);
    printf("  [PASS] test_gzla_pack_unpack_gemv\n");
}

int main(void) {
    printf("Running Gorgonzola C unit tests...\n");
    test_arch_profiles();
    test_aql_packet_layout();
    test_gzla_pack_unpack_gemv();
    printf("All C unit tests PASSED.\n");
    return 0;
}
