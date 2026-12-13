#define _GNU_SOURCE
#include "engine.h"
#include "gzla.h"
#include "rdma.h"

#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static double cosine_sim(const float *a, const float *b, size_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < n; i++) {
        dot += (double)a[i] * (double)b[i];
        na  += (double)a[i] * (double)a[i];
        nb  += (double)b[i] * (double)b[i];
    }
    if (na == 0.0 || nb == 0.0) return 0.0;
    return dot / (sqrt(na) * sqrt(nb));
}

static float max_abs_diff(const float *a, const float *b, size_t n) {
    float m = 0.0f;
    for (size_t i = 0; i < n; i++) {
        float d = fabsf(a[i] - b[i]);
        if (d > m) m = d;
    }
    return m;
}

static int load_one(gzla_kfd_t *kfd, const char *dir, const char *file,
                    const char *sym, gzla_hsaco_t *mod, gzla_kernel_t *kern) {
    char path[512];
    snprintf(path, sizeof(path), "%s/%s", dir, file);
    if (gzla_hsaco_load(kfd, path, mod) != 0) {
        fprintf(stderr, "[engine] Failed to load %s\n", path);
        return -1;
    }
    if (gzla_hsaco_get_kernel(mod, sym, kern) != 0) {
        fprintf(stderr, "[engine] Symbol %s.kd not found in %s\n", sym, path);
        return -1;
    }
    return 0;
}

int gzla_engine_init(gzla_engine_t *eng, const char *kernel_dir) {
    memset(eng, 0, sizeof(*eng));
    if (gzla_kfd_open(&eng->kfd) != 0) return -1;

    if (load_one(&eng->kfd, kernel_dir, "noop.hsaco",         "noop",         &eng->mod_noop,    &eng->k_noop)    != 0 ||
        load_one(&eng->kfd, kernel_dir, "stream_copy.hsaco",  "stream_copy",  &eng->mod_stream,  &eng->k_stream)  != 0 ||
        load_one(&eng->kfd, kernel_dir, "rmsnorm_f32.hsaco",  "rmsnorm_f32",  &eng->mod_rmsnorm, &eng->k_rmsnorm) != 0 ||
        load_one(&eng->kfd, kernel_dir, "gemv_q4_gzla.hsaco", "gemv_q4_gzla", &eng->mod_gemv,    &eng->k_gemv)    != 0 ||
        load_one(&eng->kfd, kernel_dir, "gemm_q4_gzla.hsaco", "gemm_q4_gzla", &eng->mod_gemm,    &eng->k_gemm)    != 0 ||
        load_one(&eng->kfd, kernel_dir, "swiglu_f32.hsaco",   "swiglu_f32",   &eng->mod_swiglu,  &eng->k_swiglu)  != 0 ||
        load_one(&eng->kfd, kernel_dir, "vec_add_f32.hsaco",  "vec_add_f32",  &eng->mod_vecadd,  &eng->k_vecadd)  != 0 ||
        load_one(&eng->kfd, kernel_dir, "rope_kv_f32.hsaco",  "rope_kv_f32",  &eng->mod_rope,    &eng->k_rope)    != 0 ||
        load_one(&eng->kfd, kernel_dir, "gqa_attn_f32.hsaco", "gqa_attn_f32", &eng->mod_gqa,     &eng->k_gqa)     != 0) {
        gzla_engine_destroy(eng);
        return -1;
    }
    return 0;
}

void gzla_engine_destroy(gzla_engine_t *eng) {
    if (!eng || gzla_kfd_destroy_queue(&eng->kfd)) return;
    gzla_hsaco_unload(&eng->kfd, &eng->mod_gqa);
    gzla_hsaco_unload(&eng->kfd, &eng->mod_rope);
    gzla_hsaco_unload(&eng->kfd, &eng->mod_vecadd);
    gzla_hsaco_unload(&eng->kfd, &eng->mod_swiglu);
    gzla_hsaco_unload(&eng->kfd, &eng->mod_gemm);
    gzla_hsaco_unload(&eng->kfd, &eng->mod_gemv);
    gzla_hsaco_unload(&eng->kfd, &eng->mod_rmsnorm);
    gzla_hsaco_unload(&eng->kfd, &eng->mod_stream);
    gzla_hsaco_unload(&eng->kfd, &eng->mod_noop);
    gzla_kfd_close(&eng->kfd);
}

static int fill_q4_fast(uint8_t *dst, uint32_t M, uint32_t K, float freq, float scale) {
    float *tmp_row = (float *)malloc(K * sizeof(float));
    if (!tmp_row) return -1;
    for (uint32_t k = 0; k < K; k++) tmp_row[k] = cosf((float)k * freq) * scale;
    size_t row_bytes = gzla_q4_matrix_bytes(1, K);
    gzla_pack_q4_row(tmp_row, dst, K);
    for (uint32_t m = 1; m < M; m++) {
        memcpy(dst + (size_t)m * row_bytes, dst, row_bytes);
    }
    free(tmp_row);
    return 0;
}

int gzla_engine_bench(gzla_engine_t *eng) {
    printf("=== Gorgonzola Bare-Metal /dev/kfd Hardware Benchmarks ===\n");
    gzla_arch_print_profile(eng->kfd.arch);
    printf("  KFD ioctl ABI  : v%u.%u  gpu_id=%u  gfx=%u  queue_id=%u\n\n",
           eng->kfd.kfd_major, eng->kfd.kfd_minor,
           eng->kfd.topo.gpu_id, eng->kfd.topo.gfx_target_version, eng->kfd.queue_id);

    /* 1. Direct AQL Doorbell Dispatch Latency */
    {
        gzla_kfd_buf_t out;
        if (gzla_kfd_alloc(&eng->kfd, 4096, false, true, &out) != 0) return -1;
        volatile uint32_t *p = (volatile uint32_t *)out.ptr;
        *p = 0;

        struct __attribute__((packed)) {
            uint64_t out_ptr; uint32_t magic; uint32_t pad;
        } ka = { .out_ptr = out.gpu_va, .magic = 0xC0FFEE42u, .pad = 0 };

        for (int i = 0; i < 100; i++) {
            if (gzla_kfd_dispatch_sync(&eng->kfd, eng->k_noop.kernel_object,
                                       eng->k_noop.group_segment_size, eng->k_noop.private_segment_size,
                                       32, 1, 1, 32, 1, 1, &ka, sizeof(ka), 2000000) != 0) {
                fprintf(stderr, "[bench] noop dispatch timed out!\n");
                return -1;
            }
        }
        const int iters = 2000;
        double t0 = now_sec();
        for (int i = 0; i < iters; i++) {
            if (gzla_kfd_dispatch_sync(&eng->kfd, eng->k_noop.kernel_object,
                                   eng->k_noop.group_segment_size, eng->k_noop.private_segment_size,
                                   32, 1, 1, 32, 1, 1, &ka, sizeof(ka), 2000000) != 0) return -1;
        }
        double dt = now_sec() - t0;
        if (*p != ka.magic) return gzla_kfd_fault(&eng->kfd, -EIO);
        printf("[1] AQL Doorbell Round-Trip (sync, zero-syscall)   : %.2f us/dispatch (%d iters, magic=0x%08x OK)\n",
               (dt * 1e6) / iters, iters, *p);
        gzla_kfd_free(&eng->kfd, &out);
    }

    /* 2. Coalesced 128-bit LPDDR5X Stream Bandwidth Roofline (256 MB copy = 512 MB traffic) */
    double measured_bw = 0.0;
    {
        const size_t bytes = 256ULL * 1024ULL * 1024ULL;
        const uint32_t n_vec4 = (uint32_t)(bytes / 16ULL);
        gzla_kfd_buf_t src, dst;
        if (gzla_kfd_alloc(&eng->kfd, bytes, false, false, &src) != 0) return -1;
        if (gzla_kfd_alloc(&eng->kfd, bytes, false, false, &dst) != 0) { gzla_kfd_free(&eng->kfd, &src); return -1; }
        memset(src.ptr, 0x5A, bytes);
        gzla_kfd_flush_cpu_cache(src.ptr, bytes);

        struct __attribute__((packed)) {
            uint64_t src_ptr; uint64_t dst_ptr; uint32_t n_vec4; uint32_t pad;
        } ka = { .src_ptr = src.gpu_va, .dst_ptr = dst.gpu_va, .n_vec4 = n_vec4, .pad = 0 };

        uint32_t grid_x = ((n_vec4 + 255u) / 256u) * 256u;
        if (gzla_kfd_dispatch_sync(&eng->kfd, eng->k_stream.kernel_object,
                               eng->k_stream.group_segment_size, eng->k_stream.private_segment_size,
                               grid_x, 1, 1, 256, 1, 1, &ka, sizeof(ka), 5000000) != 0) return -1;

        const int iters = 20;
        double t0 = now_sec();
        for (int i = 0; i < iters; i++) {
            if (gzla_kfd_dispatch_sync(&eng->kfd, eng->k_stream.kernel_object,
                                   eng->k_stream.group_segment_size, eng->k_stream.private_segment_size,
                                   grid_x, 1, 1, 256, 1, 1, &ka, sizeof(ka), 5000000) != 0) return -1;
        }
        double dt = now_sec() - t0;
        measured_bw = ((double)bytes * 2.0 * iters) / dt / 1e9;
        uint8_t check = ((uint8_t *)dst.ptr)[bytes - 1];
        printf("[2] LPDDR5X Stream Roofline (256 MB uint4 copy)    : %.1f GB/s (%.1f%% of %.0f GB/s peak, check=0x%02x)\n",
               measured_bw, 100.0 * measured_bw / eng->kfd.arch->peak_bw_gb_s,
               eng->kfd.arch->peak_bw_gb_s, check);
        gzla_kfd_free(&eng->kfd, &dst);
        gzla_kfd_free(&eng->kfd, &src);
    }

    /* 3. Vectorized uint4 Pre-Swizzled Q4_G32 GEMV (M=8192, K=8192 -> 40.0 MB, > 32 MB MALL) */
    {
        const uint32_t M = 8192, K = 8192;
        size_t w_bytes = gzla_q4_matrix_bytes(M, K);
        gzla_kfd_buf_t bw, bx, by;
        if (gzla_kfd_alloc(&eng->kfd, w_bytes, false, false, &bw) != 0) return -1;
        if (gzla_kfd_alloc(&eng->kfd, K * sizeof(float), false, false, &bx) != 0) return -1;
        if (gzla_kfd_alloc(&eng->kfd, M * sizeof(float), false, false, &by) != 0) return -1;

        float *x = (float *)bx.ptr;
        for (uint32_t k = 0; k < K; k++) x[k] = sinf((float)k * 0.013f) * 0.25f;
        if (fill_q4_fast(bw.ptr, M, K, 0.007f, 0.5f)) return -1;
        gzla_kfd_flush_cpu_cache(bw.ptr, w_bytes);
        gzla_kfd_flush_cpu_cache(bx.ptr, K * sizeof(float));

        struct __attribute__((packed)) {
            uint64_t w_ptr; uint64_t x_ptr; uint64_t y_ptr; uint32_t M; uint32_t K;
        } ka = { .w_ptr = bw.gpu_va, .x_ptr = bx.gpu_va, .y_ptr = by.gpu_va, .M = M, .K = K };

        /* 4 wave32s/WG x 1 row/wave = 4 rows/WG (128 threads/WG), async-pipelined */
        uint32_t grid_x = ((M + 3u) / 4u) * 128u;
        for (int i = 0; i < 20; i++) {
            if (gzla_kfd_dispatch_async(&eng->kfd, eng->k_gemv.kernel_object,
                                    eng->k_gemv.group_segment_size, eng->k_gemv.private_segment_size,
                                    grid_x, 1, 1, 128, 1, 1, &ka, sizeof(ka),
                                    (i == 19) ? eng->kfd.signal : NULL) != 0) return -1;
        }
        if (gzla_kfd_wait_signal(&eng->kfd, eng->kfd.signal, 5000000) != 0) return -1;

        const int iters = 100;
        double t0 = now_sec();
        for (int i = 0; i < iters; i++) {
            if (gzla_kfd_dispatch_async(&eng->kfd, eng->k_gemv.kernel_object,
                                    eng->k_gemv.group_segment_size, eng->k_gemv.private_segment_size,
                                    grid_x, 1, 1, 128, 1, 1, &ka, sizeof(ka),
                                    (i == iters - 1) ? eng->kfd.signal : NULL) != 0) return -1;
        }
        if (gzla_kfd_wait_signal(&eng->kfd, eng->kfd.signal, 5000000) != 0) return -1;
        double dt = now_sec() - t0;
        double bw_gb_s = ((double)(w_bytes + K * 4 + M * 4) * iters) / dt / 1e9;
        double pct_stream = (measured_bw > 0.0) ? (100.0 * bw_gb_s / measured_bw) : 0.0;
        printf("[3] Vectorized uint4 Q4_G32 GEMV (%ux%u, %.1f MB) : %.1f GB/s (%.1f%% of stream roofline, %.3f ms/op)\n",
               M, K, (double)w_bytes / (1024.0 * 1024.0), bw_gb_s, pct_stream, (dt * 1e3) / iters);

        gzla_kfd_free(&eng->kfd, &by);
        gzla_kfd_free(&eng->kfd, &bx);
        gzla_kfd_free(&eng->kfd, &bw);
    }

    /* 4. Batched Prefill Q4_G32 GEMM (T=128, M=4096, K=4096) */
    {
        const uint32_t T = 512, M = 4096, K = 4096;
        size_t w_bytes = gzla_q4_matrix_bytes(M, K);
        gzla_kfd_buf_t bw, bx, by;
        if (gzla_kfd_alloc(&eng->kfd, w_bytes, false, false, &bw) != 0) return -1;
        if (gzla_kfd_alloc(&eng->kfd, (size_t)T * K * 4, false, false, &bx) != 0) return -1;
        if (gzla_kfd_alloc(&eng->kfd, (size_t)T * M * 4, false, false, &by) != 0) return -1;

        float *x = (float *)bx.ptr;
        for (size_t i = 0; i < (size_t)T * K; i++) x[i] = sinf((float)(i % 1024) * 0.011f) * 0.2f;
        if (fill_q4_fast(bw.ptr, M, K, 0.009f, 0.4f)) return -1;
        gzla_kfd_flush_cpu_cache(bw.ptr, w_bytes);
        gzla_kfd_flush_cpu_cache(bx.ptr, (size_t)T * K * 4);

        struct __attribute__((packed)) {
            uint64_t w_ptr; uint64_t x_ptr; uint64_t y_ptr; uint32_t M; uint32_t K; uint32_t T; uint32_t pad;
        } ka = { .w_ptr = bw.gpu_va, .x_ptr = bx.gpu_va, .y_ptr = by.gpu_va, .M = M, .K = K, .T = T, .pad = 0 };

        uint32_t grid_x = ((M + 63u) / 64u) * 128u;
        uint32_t grid_y = (T + 63u) / 64u;
        for (int i = 0; i < 10; i++) {
            if (gzla_kfd_dispatch_async(&eng->kfd, eng->k_gemm.kernel_object,
                                    eng->k_gemm.group_segment_size, eng->k_gemm.private_segment_size,
                                    grid_x, grid_y, 1, 128, 1, 1, &ka, sizeof(ka),
                                    (i == 9) ? eng->kfd.signal : NULL) != 0) return -1;
        }
        if (gzla_kfd_wait_signal(&eng->kfd, eng->kfd.signal, 5000000) != 0) return -1;

        const int iters = 50;
        double t0 = now_sec();
        for (int i = 0; i < iters; i++) {
            if (gzla_kfd_dispatch_async(&eng->kfd, eng->k_gemm.kernel_object,
                                    eng->k_gemm.group_segment_size, eng->k_gemm.private_segment_size,
                                    grid_x, grid_y, 1, 128, 1, 1, &ka, sizeof(ka),
                                    (i == iters - 1) ? eng->kfd.signal : NULL) != 0) return -1;
        }
        if (gzla_kfd_wait_signal(&eng->kfd, eng->kfd.signal, 5000000) != 0) return -1;
        double dt = now_sec() - t0;
        double ms = (dt * 1e3) / iters;
        double tflops = (2.0 * (double)T * M * K * iters) / dt / 1e12;
        /* Equivalent 3B-active MoE (~6 GFLOPs/tok) prefill throughput at this compute rate */
        double eq_prefill_tps = (tflops * 1e12) / 6.0e9;
        printf("[4] Prefill Q4_G32 GEMM (T=%u, %ux%u)          : %.2f TFLOPS (%.2f ms/op, ~%.0f tok/s @ 3B-active)\n",
               T, M, K, tflops, ms, eq_prefill_tps);

        gzla_kfd_free(&eng->kfd, &by);
        gzla_kfd_free(&eng->kfd, &bx);
        gzla_kfd_free(&eng->kfd, &bw);
    }

    /* 5. Zero-Copy USERPTR (GPU + E810 RDMA ibv_reg_mr) */
    {
        gzla_kfd_buf_t ub;
        if (gzla_kfd_alloc_userptr(&eng->kfd, 65536, &ub) == 0) {
            volatile uint32_t *up = (volatile uint32_t *)ub.ptr;
            *up = 0;
            struct __attribute__((packed)) {
                uint64_t out_ptr; uint32_t magic; uint32_t pad;
            } ka = { .out_ptr = ub.gpu_va, .magic = 0x5EED1234u, .pad = 0 };
            int grc = gzla_kfd_dispatch_sync(&eng->kfd, eng->k_noop.kernel_object,
                                             eng->k_noop.group_segment_size, eng->k_noop.private_segment_size,
                                             32, 1, 1, 32, 1, 1, &ka, sizeof(ka), 2000000);
            if (grc) return grc;
            if (*up != ka.magic) return gzla_kfd_fault(&eng->kfd, -EIO);
            gzla_rdma_dev_t devs[4];
            int ndev = gzla_rdma_list_devices(devs, 4);
            if (ndev > 0) {
                int rrc = gzla_rdma_test_uma_mr(devs[0].name, ub.ptr, ub.size);
                printf("[5] Zero-Copy USERPTR (GPU + E810 ibv_reg_mr)      : GPU=PASS  RDMA=%s (dev=%s, rc=%d)\n",
                       rrc == 0 ? "PASS" : "FAIL", devs[0].name, rrc);
            } else {
                printf("[5] Zero-Copy USERPTR (GPU)                        : GPU=PASS (no RDMA HCA)\n");
            }
            gzla_kfd_free(&eng->kfd, &ub);
        } else {
            printf("[5] Zero-Copy USERPTR                              : ALLOC FAILED\n");
            return -1;
        }
    }

    /* 6. Pipelined Full Transformer Decoder Layer (3B-active MoE layer: D=2048, F=6144, H=16, KVH=4, HD=128) */
    {
        const uint32_t D = 2048, F = 6144, H = 16, KVH = 4, HD = 128, SEQ = 128;
        const uint32_t KV_D = KVH * HD;
        const float eps = 1e-5f;

        gzla_kfd_buf_t bx, bn1, bn2, bxn, bq, bk, bv, battn, bo, bg, bu, bact, bdown;
        gzla_kfd_buf_t bkc, bvc, bcos, bsin;
        gzla_kfd_buf_t bwq, bwk, bwv, bwo, bwg, bwu, bwd;

        size_t sz_wq = gzla_q4_matrix_bytes(D, D);
        size_t sz_wk = gzla_q4_matrix_bytes(KV_D, D);
        size_t sz_wg = gzla_q4_matrix_bytes(F, D);
        size_t sz_wd = gzla_q4_matrix_bytes(D, F);
        size_t layer_w_bytes = sz_wq * 2 + sz_wk * 2 + sz_wg * 2 + sz_wd;

        if (gzla_kfd_alloc(&eng->kfd, D * 4, false, false, &bx) != 0 ||
            gzla_kfd_alloc(&eng->kfd, D * 4, false, false, &bn1) != 0 ||
            gzla_kfd_alloc(&eng->kfd, D * 4, false, false, &bn2) != 0 ||
            gzla_kfd_alloc(&eng->kfd, D * 4, false, false, &bxn) != 0 ||
            gzla_kfd_alloc(&eng->kfd, D * 4, false, false, &bq) != 0 ||
            gzla_kfd_alloc(&eng->kfd, KV_D * 4, false, false, &bk) != 0 ||
            gzla_kfd_alloc(&eng->kfd, KV_D * 4, false, false, &bv) != 0 ||
            gzla_kfd_alloc(&eng->kfd, D * 4, false, false, &battn) != 0 ||
            gzla_kfd_alloc(&eng->kfd, D * 4, false, false, &bo) != 0 ||
            gzla_kfd_alloc(&eng->kfd, F * 4, false, false, &bg) != 0 ||
            gzla_kfd_alloc(&eng->kfd, F * 4, false, false, &bu) != 0 ||
            gzla_kfd_alloc(&eng->kfd, F * 4, false, false, &bact) != 0 ||
            gzla_kfd_alloc(&eng->kfd, D * 4, false, false, &bdown) != 0 ||
            gzla_kfd_alloc(&eng->kfd, (size_t)SEQ * KV_D * 4, false, false, &bkc) != 0 ||
            gzla_kfd_alloc(&eng->kfd, (size_t)SEQ * KV_D * 4, false, false, &bvc) != 0 ||
            gzla_kfd_alloc(&eng->kfd, (HD / 2) * 4, false, false, &bcos) != 0 ||
            gzla_kfd_alloc(&eng->kfd, (HD / 2) * 4, false, false, &bsin) != 0 ||
            gzla_kfd_alloc(&eng->kfd, sz_wq, false, false, &bwq) != 0 ||
            gzla_kfd_alloc(&eng->kfd, sz_wk, false, false, &bwk) != 0 ||
            gzla_kfd_alloc(&eng->kfd, sz_wk, false, false, &bwv) != 0 ||
            gzla_kfd_alloc(&eng->kfd, sz_wq, false, false, &bwo) != 0 ||
            gzla_kfd_alloc(&eng->kfd, sz_wg, false, false, &bwg) != 0 ||
            gzla_kfd_alloc(&eng->kfd, sz_wg, false, false, &bwu) != 0 ||
            gzla_kfd_alloc(&eng->kfd, sz_wd, false, false, &bwd) != 0) {
            return -1;
        }

        for (uint32_t i = 0; i < D; i++) {
            ((float *)bx.ptr)[i]  = sinf((float)i * 0.01f) * 0.5f;
            ((float *)bn1.ptr)[i] = 1.0f;
            ((float *)bn2.ptr)[i] = 1.0f;
        }
        for (uint32_t i = 0; i < HD / 2; i++) {
            ((float *)bcos.ptr)[i] = cosf((float)i * 0.05f);
            ((float *)bsin.ptr)[i] = sinf((float)i * 0.05f);
        }
        if (fill_q4_fast(bwq.ptr, D, D, 0.01f, 0.1f) ||
            fill_q4_fast(bwk.ptr, KV_D, D, 0.01f, 0.1f) ||
            fill_q4_fast(bwv.ptr, KV_D, D, 0.01f, 0.1f) ||
            fill_q4_fast(bwo.ptr, D, D, 0.01f, 0.1f) ||
            fill_q4_fast(bwg.ptr, F, D, 0.01f, 0.1f) ||
            fill_q4_fast(bwu.ptr, F, D, 0.01f, 0.1f) ||
            fill_q4_fast(bwd.ptr, D, F, 0.01f, 0.1f)) return -1;
        gzla_kfd_flush_cpu_cache(bx.ptr, bx.size);
        gzla_kfd_flush_cpu_cache(bn1.ptr, bn1.size);
        gzla_kfd_flush_cpu_cache(bn2.ptr, bn2.size);
        gzla_kfd_flush_cpu_cache(bcos.ptr, bcos.size);
        gzla_kfd_flush_cpu_cache(bsin.ptr, bsin.size);
        gzla_kfd_flush_cpu_cache(bwq.ptr, sz_wq);
        gzla_kfd_flush_cpu_cache(bwk.ptr, sz_wk);
        gzla_kfd_flush_cpu_cache(bwv.ptr, sz_wk);
        gzla_kfd_flush_cpu_cache(bwo.ptr, sz_wq);
        gzla_kfd_flush_cpu_cache(bwg.ptr, sz_wg);
        gzla_kfd_flush_cpu_cache(bwu.ptr, sz_wg);
        gzla_kfd_flush_cpu_cache(bwd.ptr, sz_wd);

        struct __attribute__((packed)) { uint64_t x, w, out; uint32_t D; float eps; } ka_r1 = { bx.gpu_va, bn1.gpu_va, bxn.gpu_va, D, eps };
        struct __attribute__((packed)) { uint64_t w, x, y; uint32_t M, K; } ka_q  = { bwq.gpu_va, bxn.gpu_va, bq.gpu_va, D, D };
        struct __attribute__((packed)) { uint64_t w, x, y; uint32_t M, K; } ka_k  = { bwk.gpu_va, bxn.gpu_va, bk.gpu_va, KV_D, D };
        struct __attribute__((packed)) { uint64_t w, x, y; uint32_t M, K; } ka_v  = { bwv.gpu_va, bxn.gpu_va, bv.gpu_va, KV_D, D };
        struct __attribute__((packed)) {
            uint64_t q, k, v, kc, vc, cr, sr; uint32_t nh, nkvh, hd, pos;
        } ka_rope = { bq.gpu_va, bk.gpu_va, bv.gpu_va, bkc.gpu_va, bvc.gpu_va, bcos.gpu_va, bsin.gpu_va, H, KVH, HD, SEQ - 1 };
        struct __attribute__((packed)) {
            uint64_t q, kc, vc, out; uint32_t nh, nkvh, hd, sl; float inv_sd;
        } ka_gqa = { bq.gpu_va, bkc.gpu_va, bvc.gpu_va, battn.gpu_va, H, KVH, HD, SEQ, 1.0f / sqrtf((float)HD) };
        struct __attribute__((packed)) { uint64_t w, x, y; uint32_t M, K; } ka_o  = { bwo.gpu_va, battn.gpu_va, bo.gpu_va, D, D };
        struct __attribute__((packed)) { uint64_t dst, src; uint32_t N, pad; } ka_a1 = { bx.gpu_va, bo.gpu_va, D, 0 };
        struct __attribute__((packed)) { uint64_t x, w, out; uint32_t D; float eps; } ka_r2 = { bx.gpu_va, bn2.gpu_va, bxn.gpu_va, D, eps };
        struct __attribute__((packed)) { uint64_t w, x, y; uint32_t M, K; } ka_g  = { bwg.gpu_va, bxn.gpu_va, bg.gpu_va, F, D };
        struct __attribute__((packed)) { uint64_t w, x, y; uint32_t M, K; } ka_u  = { bwu.gpu_va, bxn.gpu_va, bu.gpu_va, F, D };
        struct __attribute__((packed)) { uint64_t g, u, o; uint32_t N, pad; } ka_sw = { bg.gpu_va, bu.gpu_va, bact.gpu_va, F, 0 };
        struct __attribute__((packed)) { uint64_t w, x, y; uint32_t M, K; } ka_d  = { bwd.gpu_va, bact.gpu_va, bdown.gpu_va, D, F };
        struct __attribute__((packed)) { uint64_t dst, src; uint32_t N, pad; } ka_a2 = { bx.gpu_va, bdown.gpu_va, D, 0 };

        /* Queue full 32-layer token forward passes (448 async AQL ops, 1 host sync/token) */
        const int n_layers = 32;
        const int warmup_passes = 2, timed_passes = 10;
        double t0 = 0.0;
        for (int pass = -warmup_passes; pass < timed_passes; pass++) {
            if (pass == 0) t0 = now_sec();
            for (int l = 0; l < n_layers; l++) {
                gzla_amd_signal_t *end_sig = (l == n_layers - 1) ? eng->kfd.signal : NULL;
                if (gzla_kfd_dispatch_async(&eng->kfd, eng->k_rmsnorm.kernel_object, eng->k_rmsnorm.group_segment_size, eng->k_rmsnorm.private_segment_size, 32, 1, 1, 32, 1, 1, &ka_r1, sizeof(ka_r1), NULL) != 0) return -1;
                if (gzla_kfd_dispatch_async(&eng->kfd, eng->k_gemv.kernel_object, eng->k_gemv.group_segment_size, eng->k_gemv.private_segment_size, ((D+3u)/4u)*128u, 1, 1, 128, 1, 1, &ka_q, sizeof(ka_q), NULL) != 0) return -1;
                if (gzla_kfd_dispatch_async(&eng->kfd, eng->k_gemv.kernel_object, eng->k_gemv.group_segment_size, eng->k_gemv.private_segment_size, ((KV_D+3u)/4u)*128u, 1, 1, 128, 1, 1, &ka_k, sizeof(ka_k), NULL) != 0) return -1;
                if (gzla_kfd_dispatch_async(&eng->kfd, eng->k_gemv.kernel_object, eng->k_gemv.group_segment_size, eng->k_gemv.private_segment_size, ((KV_D+3u)/4u)*128u, 1, 1, 128, 1, 1, &ka_v, sizeof(ka_v), NULL) != 0) return -1;
                if (gzla_kfd_dispatch_async(&eng->kfd, eng->k_rope.kernel_object, eng->k_rope.group_segment_size, eng->k_rope.private_segment_size, (H+KVH)*(HD/2), 1, 1, HD/2, 1, 1, &ka_rope, sizeof(ka_rope), NULL) != 0) return -1;
                if (gzla_kfd_dispatch_async(&eng->kfd, eng->k_gqa.kernel_object, eng->k_gqa.group_segment_size, eng->k_gqa.private_segment_size, H*32u, 1, 1, 32, 1, 1, &ka_gqa, sizeof(ka_gqa), NULL) != 0) return -1;
                if (gzla_kfd_dispatch_async(&eng->kfd, eng->k_gemv.kernel_object, eng->k_gemv.group_segment_size, eng->k_gemv.private_segment_size, ((D+3u)/4u)*128u, 1, 1, 128, 1, 1, &ka_o, sizeof(ka_o), NULL) != 0) return -1;
                if (gzla_kfd_dispatch_async(&eng->kfd, eng->k_vecadd.kernel_object, eng->k_vecadd.group_segment_size, eng->k_vecadd.private_segment_size, ((D+255u)/256u)*256u, 1, 1, 256, 1, 1, &ka_a1, sizeof(ka_a1), NULL) != 0) return -1;
                if (gzla_kfd_dispatch_async(&eng->kfd, eng->k_rmsnorm.kernel_object, eng->k_rmsnorm.group_segment_size, eng->k_rmsnorm.private_segment_size, 32, 1, 1, 32, 1, 1, &ka_r2, sizeof(ka_r2), NULL) != 0) return -1;
                if (gzla_kfd_dispatch_async(&eng->kfd, eng->k_gemv.kernel_object, eng->k_gemv.group_segment_size, eng->k_gemv.private_segment_size, ((F+3u)/4u)*128u, 1, 1, 128, 1, 1, &ka_g, sizeof(ka_g), NULL) != 0) return -1;
                if (gzla_kfd_dispatch_async(&eng->kfd, eng->k_gemv.kernel_object, eng->k_gemv.group_segment_size, eng->k_gemv.private_segment_size, ((F+3u)/4u)*128u, 1, 1, 128, 1, 1, &ka_u, sizeof(ka_u), NULL) != 0) return -1;
                if (gzla_kfd_dispatch_async(&eng->kfd, eng->k_swiglu.kernel_object, eng->k_swiglu.group_segment_size, eng->k_swiglu.private_segment_size, ((F+255u)/256u)*256u, 1, 1, 256, 1, 1, &ka_sw, sizeof(ka_sw), NULL) != 0) return -1;
                if (gzla_kfd_dispatch_async(&eng->kfd, eng->k_gemv.kernel_object, eng->k_gemv.group_segment_size, eng->k_gemv.private_segment_size, ((D+3u)/4u)*128u, 1, 1, 128, 1, 1, &ka_d, sizeof(ka_d), NULL) != 0) return -1;
                if (gzla_kfd_dispatch_async(&eng->kfd, eng->k_vecadd.kernel_object, eng->k_vecadd.group_segment_size, eng->k_vecadd.private_segment_size, ((D+255u)/256u)*256u, 1, 1, 256, 1, 1, &ka_a2, sizeof(ka_a2), end_sig) != 0) return -1;
            }
            if (gzla_kfd_wait_signal(&eng->kfd, eng->kfd.signal, 5000000) != 0) return -1;
        }
        double dt = now_sec() - t0;
        int total_layers = timed_passes * n_layers;
        double ms_layer = (dt * 1e3) / total_layers;
        double eff_bw   = ((double)layer_w_bytes * total_layers) / dt / 1e9;
        double tps_32l  = 1000.0 / (ms_layer * 32.0);
        printf("[6] Pipelined Full Decoder Layer (14 async ops)    : %.3f ms/layer (%.1f MB/L, %.1f GB/s eff, ~%.1f tok/s @ 32L)\n",
               ms_layer, (double)layer_w_bytes / (1024.0 * 1024.0), eff_bw, tps_32l);

        gzla_kfd_free(&eng->kfd, &bwd); gzla_kfd_free(&eng->kfd, &bwu); gzla_kfd_free(&eng->kfd, &bwg);
        gzla_kfd_free(&eng->kfd, &bwo); gzla_kfd_free(&eng->kfd, &bwv); gzla_kfd_free(&eng->kfd, &bwk); gzla_kfd_free(&eng->kfd, &bwq);
        gzla_kfd_free(&eng->kfd, &bsin); gzla_kfd_free(&eng->kfd, &bcos); gzla_kfd_free(&eng->kfd, &bvc); gzla_kfd_free(&eng->kfd, &bkc);
        gzla_kfd_free(&eng->kfd, &bdown); gzla_kfd_free(&eng->kfd, &bact); gzla_kfd_free(&eng->kfd, &bu); gzla_kfd_free(&eng->kfd, &bg);
        gzla_kfd_free(&eng->kfd, &bo); gzla_kfd_free(&eng->kfd, &battn); gzla_kfd_free(&eng->kfd, &bv); gzla_kfd_free(&eng->kfd, &bk);
        gzla_kfd_free(&eng->kfd, &bq); gzla_kfd_free(&eng->kfd, &bxn); gzla_kfd_free(&eng->kfd, &bn2); gzla_kfd_free(&eng->kfd, &bn1); gzla_kfd_free(&eng->kfd, &bx);
    }

    return 0;
}

int gzla_engine_verify(gzla_engine_t *eng) {
    printf("=== Gorgonzola Full Transformer Layer + Prefill GEMM Verification (GPU /dev/kfd vs CPU Oracle) ===\n");
    const uint32_t D = 1024, F = 2048, H = 8, KVH = 2, HD = 128, SEQ = 16;
    const uint32_t KV_D = KVH * HD;
    const float eps = 1e-5f;

    size_t sz_wq = gzla_q4_matrix_bytes(D, D);
    size_t sz_wk = gzla_q4_matrix_bytes(KV_D, D);
    size_t sz_wg = gzla_q4_matrix_bytes(F, D);
    size_t sz_wd = gzla_q4_matrix_bytes(D, F);

    gzla_kfd_buf_t bx, bn1, bn2, bxn, bq, bk, bv, battn, bo, bg, bu, bact, bdown;
    gzla_kfd_buf_t bkc, bvc, bcos, bsin;
    gzla_kfd_buf_t bwq, bwk, bwv, bwo, bwg, bwu, bwd;
    if (gzla_kfd_alloc(&eng->kfd, D * 4, false, false, &bx) != 0 ||
        gzla_kfd_alloc(&eng->kfd, D * 4, false, false, &bn1) != 0 ||
        gzla_kfd_alloc(&eng->kfd, D * 4, false, false, &bn2) != 0 ||
        gzla_kfd_alloc(&eng->kfd, D * 4, false, false, &bxn) != 0 ||
        gzla_kfd_alloc(&eng->kfd, D * 4, false, false, &bq) != 0 ||
        gzla_kfd_alloc(&eng->kfd, KV_D * 4, false, false, &bk) != 0 ||
        gzla_kfd_alloc(&eng->kfd, KV_D * 4, false, false, &bv) != 0 ||
        gzla_kfd_alloc(&eng->kfd, D * 4, false, false, &battn) != 0 ||
        gzla_kfd_alloc(&eng->kfd, D * 4, false, false, &bo) != 0 ||
        gzla_kfd_alloc(&eng->kfd, F * 4, false, false, &bg) != 0 ||
        gzla_kfd_alloc(&eng->kfd, F * 4, false, false, &bu) != 0 ||
        gzla_kfd_alloc(&eng->kfd, F * 4, false, false, &bact) != 0 ||
        gzla_kfd_alloc(&eng->kfd, D * 4, false, false, &bdown) != 0 ||
        gzla_kfd_alloc(&eng->kfd, (size_t)SEQ * KV_D * 4, false, false, &bkc) != 0 ||
        gzla_kfd_alloc(&eng->kfd, (size_t)SEQ * KV_D * 4, false, false, &bvc) != 0 ||
        gzla_kfd_alloc(&eng->kfd, (HD / 2) * 4, false, false, &bcos) != 0 ||
        gzla_kfd_alloc(&eng->kfd, (HD / 2) * 4, false, false, &bsin) != 0 ||
        gzla_kfd_alloc(&eng->kfd, sz_wq, false, false, &bwq) != 0 ||
        gzla_kfd_alloc(&eng->kfd, sz_wk, false, false, &bwk) != 0 ||
        gzla_kfd_alloc(&eng->kfd, sz_wk, false, false, &bwv) != 0 ||
        gzla_kfd_alloc(&eng->kfd, sz_wq, false, false, &bwo) != 0 ||
        gzla_kfd_alloc(&eng->kfd, sz_wg, false, false, &bwg) != 0 ||
        gzla_kfd_alloc(&eng->kfd, sz_wg, false, false, &bwu) != 0 ||
        gzla_kfd_alloc(&eng->kfd, sz_wd, false, false, &bwd) != 0) {
        return -1;
    }

    float *x_init = (float *)malloc(D * 4);
    if (!x_init) return -1;
    float *nw1 = (float *)bn1.ptr;
    float *nw2 = (float *)bn2.ptr;
    for (uint32_t i = 0; i < D; i++) {
        x_init[i] = sinf((float)i * 0.031f) * 0.7f;
        ((float *)bx.ptr)[i] = x_init[i];
        nw1[i] = 0.8f + 0.2f * cosf((float)i * 0.017f);
        nw2[i] = 0.9f + 0.1f * sinf((float)i * 0.023f);
    }
    /* Pre-populate KV cache for positions 0 .. SEQ-2 */
    for (uint32_t t = 0; t < SEQ - 1; t++) {
        for (uint32_t i = 0; i < KV_D; i++) {
            ((float *)bkc.ptr)[(size_t)t * KV_D + i] = sinf((float)(t * 37 + i) * 0.05f) * 0.4f;
            ((float *)bvc.ptr)[(size_t)t * KV_D + i] = cosf((float)(t * 29 + i) * 0.04f) * 0.4f;
        }
    }
    uint32_t pos = SEQ - 1;
    for (uint32_t i = 0; i < HD / 2; i++) {
        float freq = powf(10000.0f, -2.0f * (float)i / (float)HD);
        ((float *)bcos.ptr)[i] = cosf((float)pos * freq);
        ((float *)bsin.ptr)[i] = sinf((float)pos * freq);
    }

    float *fw = (float *)malloc((size_t)F * D * 4);
    if (!fw) { free(x_init); return -1; }
    for (size_t i = 0; i < (size_t)D * D; i++) fw[i] = sinf((float)(i % 997) * 0.11f) * 0.12f;
    gzla_pack_q4_matrix(fw, (uint8_t *)bwq.ptr, D, D);
    for (size_t i = 0; i < (size_t)KV_D * D; i++) fw[i] = cosf((float)(i % 991) * 0.09f) * 0.12f;
    gzla_pack_q4_matrix(fw, (uint8_t *)bwk.ptr, KV_D, D);
    for (size_t i = 0; i < (size_t)KV_D * D; i++) fw[i] = sinf((float)(i % 983) * 0.07f) * 0.12f;
    gzla_pack_q4_matrix(fw, (uint8_t *)bwv.ptr, KV_D, D);
    for (size_t i = 0; i < (size_t)D * D; i++) fw[i] = cosf((float)(i % 977) * 0.08f) * 0.10f;
    gzla_pack_q4_matrix(fw, (uint8_t *)bwo.ptr, D, D);
    for (size_t i = 0; i < (size_t)F * D; i++) fw[i] = sinf((float)(i % 971) * 0.10f) * 0.12f;
    gzla_pack_q4_matrix(fw, (uint8_t *)bwg.ptr, F, D);
    for (size_t i = 0; i < (size_t)F * D; i++) fw[i] = cosf((float)(i % 967) * 0.10f) * 0.12f;
    gzla_pack_q4_matrix(fw, (uint8_t *)bwu.ptr, F, D);
    for (size_t i = 0; i < (size_t)D * F; i++) fw[i] = sinf((float)(i % 953) * 0.06f) * 0.08f;
    gzla_pack_q4_matrix(fw, (uint8_t *)bwd.ptr, D, F);
    free(fw);

    /* --- Pipelined GPU execution of ALL 14 ops in one async chain --- */
    struct __attribute__((packed)) { uint64_t x, w, out; uint32_t D; float eps; } ka_r1 = { bx.gpu_va, bn1.gpu_va, bxn.gpu_va, D, eps };
    struct __attribute__((packed)) { uint64_t w, x, y; uint32_t M, K; } ka_q  = { bwq.gpu_va, bxn.gpu_va, bq.gpu_va, D, D };
    struct __attribute__((packed)) { uint64_t w, x, y; uint32_t M, K; } ka_k  = { bwk.gpu_va, bxn.gpu_va, bk.gpu_va, KV_D, D };
    struct __attribute__((packed)) { uint64_t w, x, y; uint32_t M, K; } ka_v  = { bwv.gpu_va, bxn.gpu_va, bv.gpu_va, KV_D, D };
    struct __attribute__((packed)) {
        uint64_t q, k, v, kc, vc, cr, sr; uint32_t nh, nkvh, hd, pos;
    } ka_rope = { bq.gpu_va, bk.gpu_va, bv.gpu_va, bkc.gpu_va, bvc.gpu_va, bcos.gpu_va, bsin.gpu_va, H, KVH, HD, pos };
    struct __attribute__((packed)) {
        uint64_t q, kc, vc, out; uint32_t nh, nkvh, hd, sl; float inv_sd;
    } ka_gqa = { bq.gpu_va, bkc.gpu_va, bvc.gpu_va, battn.gpu_va, H, KVH, HD, SEQ, 1.0f / sqrtf((float)HD) };
    struct __attribute__((packed)) { uint64_t w, x, y; uint32_t M, K; } ka_o  = { bwo.gpu_va, battn.gpu_va, bo.gpu_va, D, D };
    struct __attribute__((packed)) { uint64_t dst, src; uint32_t N, pad; } ka_a1 = { bx.gpu_va, bo.gpu_va, D, 0 };
    struct __attribute__((packed)) { uint64_t x, w, out; uint32_t D; float eps; } ka_r2 = { bx.gpu_va, bn2.gpu_va, bxn.gpu_va, D, eps };
    struct __attribute__((packed)) { uint64_t w, x, y; uint32_t M, K; } ka_g  = { bwg.gpu_va, bxn.gpu_va, bg.gpu_va, F, D };
    struct __attribute__((packed)) { uint64_t w, x, y; uint32_t M, K; } ka_u  = { bwu.gpu_va, bxn.gpu_va, bu.gpu_va, F, D };
    struct __attribute__((packed)) { uint64_t g, u, o; uint32_t N, pad; } ka_sw = { bg.gpu_va, bu.gpu_va, bact.gpu_va, F, 0 };
    struct __attribute__((packed)) { uint64_t w, x, y; uint32_t M, K; } ka_d  = { bwd.gpu_va, bact.gpu_va, bdown.gpu_va, D, F };
    struct __attribute__((packed)) { uint64_t dst, src; uint32_t N, pad; } ka_a2 = { bx.gpu_va, bdown.gpu_va, D, 0 };

    gzla_kfd_buf_t *inputs[] = { &bx, &bn1, &bn2, &bcos, &bsin, &bkc, &bvc,
                                 &bwq, &bwk, &bwv, &bwo, &bwg, &bwu, &bwd };
    for (size_t i = 0; i < sizeof(inputs)/sizeof(inputs[0]); ++i)
        gzla_kfd_flush_cpu_cache(inputs[i]->ptr, inputs[i]->size);
    if (gzla_kfd_dispatch_async(&eng->kfd, eng->k_rmsnorm.kernel_object, eng->k_rmsnorm.group_segment_size, eng->k_rmsnorm.private_segment_size, 32, 1, 1, 32, 1, 1, &ka_r1, sizeof(ka_r1), NULL) != 0) return -1;
    if (gzla_kfd_dispatch_async(&eng->kfd, eng->k_gemv.kernel_object, eng->k_gemv.group_segment_size, eng->k_gemv.private_segment_size, ((D+3u)/4u)*128u, 1, 1, 128, 1, 1, &ka_q, sizeof(ka_q), NULL) != 0) return -1;
    if (gzla_kfd_dispatch_async(&eng->kfd, eng->k_gemv.kernel_object, eng->k_gemv.group_segment_size, eng->k_gemv.private_segment_size, ((KV_D+3u)/4u)*128u, 1, 1, 128, 1, 1, &ka_k, sizeof(ka_k), NULL) != 0) return -1;
    if (gzla_kfd_dispatch_async(&eng->kfd, eng->k_gemv.kernel_object, eng->k_gemv.group_segment_size, eng->k_gemv.private_segment_size, ((KV_D+3u)/4u)*128u, 1, 1, 128, 1, 1, &ka_v, sizeof(ka_v), NULL) != 0) return -1;
    if (gzla_kfd_dispatch_async(&eng->kfd, eng->k_rope.kernel_object, eng->k_rope.group_segment_size, eng->k_rope.private_segment_size, (H+KVH)*(HD/2), 1, 1, HD/2, 1, 1, &ka_rope, sizeof(ka_rope), NULL) != 0) return -1;
    if (gzla_kfd_dispatch_async(&eng->kfd, eng->k_gqa.kernel_object, eng->k_gqa.group_segment_size, eng->k_gqa.private_segment_size, H*32u, 1, 1, 32, 1, 1, &ka_gqa, sizeof(ka_gqa), NULL) != 0) return -1;
    if (gzla_kfd_dispatch_async(&eng->kfd, eng->k_gemv.kernel_object, eng->k_gemv.group_segment_size, eng->k_gemv.private_segment_size, ((D+3u)/4u)*128u, 1, 1, 128, 1, 1, &ka_o, sizeof(ka_o), NULL) != 0) return -1;
    if (gzla_kfd_dispatch_async(&eng->kfd, eng->k_vecadd.kernel_object, eng->k_vecadd.group_segment_size, eng->k_vecadd.private_segment_size, ((D+255u)/256u)*256u, 1, 1, 256, 1, 1, &ka_a1, sizeof(ka_a1), NULL) != 0) return -1;
    if (gzla_kfd_dispatch_async(&eng->kfd, eng->k_rmsnorm.kernel_object, eng->k_rmsnorm.group_segment_size, eng->k_rmsnorm.private_segment_size, 32, 1, 1, 32, 1, 1, &ka_r2, sizeof(ka_r2), NULL) != 0) return -1;
    if (gzla_kfd_dispatch_async(&eng->kfd, eng->k_gemv.kernel_object, eng->k_gemv.group_segment_size, eng->k_gemv.private_segment_size, ((F+3u)/4u)*128u, 1, 1, 128, 1, 1, &ka_g, sizeof(ka_g), NULL) != 0) return -1;
    if (gzla_kfd_dispatch_async(&eng->kfd, eng->k_gemv.kernel_object, eng->k_gemv.group_segment_size, eng->k_gemv.private_segment_size, ((F+3u)/4u)*128u, 1, 1, 128, 1, 1, &ka_u, sizeof(ka_u), NULL) != 0) return -1;
    if (gzla_kfd_dispatch_async(&eng->kfd, eng->k_swiglu.kernel_object, eng->k_swiglu.group_segment_size, eng->k_swiglu.private_segment_size, ((F+255u)/256u)*256u, 1, 1, 256, 1, 1, &ka_sw, sizeof(ka_sw), NULL) != 0) return -1;
    if (gzla_kfd_dispatch_async(&eng->kfd, eng->k_gemv.kernel_object, eng->k_gemv.group_segment_size, eng->k_gemv.private_segment_size, ((D+3u)/4u)*128u, 1, 1, 128, 1, 1, &ka_d, sizeof(ka_d), NULL) != 0) return -1;
    if (gzla_kfd_dispatch_async(&eng->kfd, eng->k_vecadd.kernel_object, eng->k_vecadd.group_segment_size, eng->k_vecadd.private_segment_size, ((D+255u)/256u)*256u, 1, 1, 256, 1, 1, &ka_a2, sizeof(ka_a2), eng->kfd.signal) != 0) return -1;
    if (gzla_kfd_wait_signal(&eng->kfd, eng->kfd.signal, 5000000) != 0) {
        fprintf(stderr, "[verify] pipelined layer timed out!\n");
        return -1;
    }

    gzla_kfd_flush_cpu_cache(bx.ptr, bx.size);
    gzla_kfd_flush_cpu_cache(bq.ptr, bq.size);
    gzla_kfd_flush_cpu_cache(battn.ptr, battn.size);
    /* --- CPU Reference Oracle for Full Decoder Layer --- */
    float *rx = (float *)malloc(D * 4), *rxn = (float *)malloc(D * 4);
    float *rq = (float *)malloc(D * 4), *rk = (float *)malloc(KV_D * 4), *rv = (float *)malloc(KV_D * 4);
    float *rkc = (float *)malloc((size_t)SEQ * KV_D * 4), *rvc = (float *)malloc((size_t)SEQ * KV_D * 4);
    float *rattn = (float *)malloc(D * 4), *ro = (float *)malloc(D * 4);
    float *rg = (float *)malloc(F * 4), *ru = (float *)malloc(F * 4), *ract = (float *)malloc(F * 4), *rd = (float *)malloc(D * 4);
    if (!rx || !rxn || !rq || !rk || !rv || !rkc || !rvc || !rattn || !ro ||
        !rg || !ru || !ract || !rd) return -1;
    memcpy(rx, x_init, D * 4);
    memcpy(rkc, bkc.ptr, (size_t)(SEQ - 1) * KV_D * 4);
    memcpy(rvc, bvc.ptr, (size_t)(SEQ - 1) * KV_D * 4);

    double ss = 0.0;
    for (uint32_t i = 0; i < D; i++) ss += (double)rx[i] * (double)rx[i];
    float inv_rms = 1.0f / sqrtf((float)(ss / D) + eps);
    for (uint32_t i = 0; i < D; i++) rxn[i] = rx[i] * inv_rms * nw1[i];

    gzla_cpu_gemv_q4((const uint8_t *)bwq.ptr, rxn, rq, D, D);
    gzla_cpu_gemv_q4((const uint8_t *)bwk.ptr, rxn, rk, KV_D, D);
    gzla_cpu_gemv_q4((const uint8_t *)bwv.ptr, rxn, rv, KV_D, D);

    const float *cr = (const float *)bcos.ptr, *sr = (const float *)bsin.ptr;
    for (uint32_t h = 0; h < H; h++) {
        for (uint32_t i = 0; i < HD / 2; i++) {
            float x0 = rq[h * HD + i], x1 = rq[h * HD + i + HD / 2];
            rq[h * HD + i]          = x0 * cr[i] - x1 * sr[i];
            rq[h * HD + i + HD / 2] = x0 * sr[i] + x1 * cr[i];
        }
    }
    for (uint32_t kh = 0; kh < KVH; kh++) {
        for (uint32_t i = 0; i < HD / 2; i++) {
            float k0 = rk[kh * HD + i], k1 = rk[kh * HD + i + HD / 2];
            rkc[pos * KV_D + kh * HD + i]          = k0 * cr[i] - k1 * sr[i];
            rkc[pos * KV_D + kh * HD + i + HD / 2] = k0 * sr[i] + k1 * cr[i];
            rvc[pos * KV_D + kh * HD + i]          = rv[kh * HD + i];
            rvc[pos * KV_D + kh * HD + i + HD / 2] = rv[kh * HD + i + HD / 2];
        }
    }
    float inv_sd = 1.0f / sqrtf((float)HD);
    for (uint32_t h = 0; h < H; h++) {
        uint32_t kh = h / (H / KVH);
        float scores[64], max_s = -1e30f;
        for (uint32_t t = 0; t < SEQ; t++) {
            float dot = 0.0f;
            for (uint32_t i = 0; i < HD; i++) dot += rq[h * HD + i] * rkc[t * KV_D + kh * HD + i];
            scores[t] = dot * inv_sd;
            if (scores[t] > max_s) max_s = scores[t];
        }
        float sum_e = 0.0f;
        for (uint32_t t = 0; t < SEQ; t++) { scores[t] = expf(scores[t] - max_s); sum_e += scores[t]; }
        for (uint32_t i = 0; i < HD; i++) {
            float acc = 0.0f;
            for (uint32_t t = 0; t < SEQ; t++) acc += (scores[t] / sum_e) * rvc[t * KV_D + kh * HD + i];
            rattn[h * HD + i] = acc;
        }
    }
    gzla_cpu_gemv_q4((const uint8_t *)bwo.ptr, rattn, ro, D, D);
    for (uint32_t i = 0; i < D; i++) rx[i] += ro[i];

    ss = 0.0;
    for (uint32_t i = 0; i < D; i++) ss += (double)rx[i] * (double)rx[i];
    inv_rms = 1.0f / sqrtf((float)(ss / D) + eps);
    for (uint32_t i = 0; i < D; i++) rxn[i] = rx[i] * inv_rms * nw2[i];

    gzla_cpu_gemv_q4((const uint8_t *)bwg.ptr, rxn, rg, F, D);
    gzla_cpu_gemv_q4((const uint8_t *)bwu.ptr, rxn, ru, F, D);
    for (uint32_t i = 0; i < F; i++) ract[i] = (rg[i] / (1.0f + expf(-rg[i]))) * ru[i];
    gzla_cpu_gemv_q4((const uint8_t *)bwd.ptr, ract, rd, D, F);
    for (uint32_t i = 0; i < D; i++) rx[i] += rd[i];

    double cos_q    = cosine_sim((const float *)bq.ptr,    rq,    D);
    double cos_attn = cosine_sim((const float *)battn.ptr, rattn, D);
    double cos_out  = cosine_sim((const float *)bx.ptr,    rx,    D);
    float  err_out  = max_abs_diff((const float *)bx.ptr,  rx,    D);

    printf("  RoPE+Q   (H=%u,HD=%u)  : cosine=%.7f\n", H, HD, cos_q);
    printf("  GQA Attn (SEQ=%u)      : cosine=%.7f\n", SEQ, cos_attn);
    printf("  Full Layer Out (D=%u): cosine=%.7f  max_abs_err=%.3e  [%s]\n",
           D, cos_out, err_out, (cos_out > 0.9999) ? "PASS" : "FAIL");

    /* --- Verify Batched Prefill Q4_G32 GEMM (T=16, M=1024, K=1024) --- */
    const uint32_t PT = 16;
    gzla_kfd_buf_t bpx, bpy;
    if (gzla_kfd_alloc(&eng->kfd, (size_t)PT * D * 4, false, false, &bpx) != 0) return -1;
    if (gzla_kfd_alloc(&eng->kfd, (size_t)PT * D * 4, false, false, &bpy) != 0) return -1;
    for (size_t i = 0; i < (size_t)PT * D; i++) ((float *)bpx.ptr)[i] = sinf((float)(i * 7) * 0.013f) * 0.5f;
    struct __attribute__((packed)) {
        uint64_t w, x, y; uint32_t M, K, T, pad;
    } ka_pm = { bwq.gpu_va, bpx.gpu_va, bpy.gpu_va, D, D, PT, 0 };
    gzla_kfd_flush_cpu_cache(bpx.ptr, bpx.size);
    if (gzla_kfd_dispatch_sync(&eng->kfd, eng->k_gemm.kernel_object,
                           eng->k_gemm.group_segment_size, eng->k_gemm.private_segment_size,
                           ((D + 63u) / 64u) * 128u, (PT + 63u) / 64u, 1, 128, 1, 1,
                           &ka_pm, sizeof(ka_pm), 5000000) != 0) return -1;
    gzla_kfd_flush_cpu_cache(bpy.ptr, bpy.size);
    float *ref_py = (float *)malloc((size_t)PT * D * 4);
    if (!ref_py) return -1;
    for (uint32_t t = 0; t < PT; t++) {
        gzla_cpu_gemv_q4((const uint8_t *)bwq.ptr, (const float *)bpx.ptr + (size_t)t * D, ref_py + (size_t)t * D, D, D);
    }
    double cos_gemm = cosine_sim((const float *)bpy.ptr, ref_py, (size_t)PT * D);
    float  err_gemm = max_abs_diff((const float *)bpy.ptr, ref_py, (size_t)PT * D);
    printf("  Prefill GEMM (T=%u)    : cosine=%.7f  max_abs_err=%.3e  [%s]\n",
           PT, cos_gemm, err_gemm, (cos_gemm > 0.9999) ? "PASS" : "FAIL");

    free(ref_py); gzla_kfd_free(&eng->kfd, &bpy); gzla_kfd_free(&eng->kfd, &bpx);
    free(x_init); free(rx); free(rxn); free(rq); free(rk); free(rv); free(rkc); free(rvc);
    free(rattn); free(ro); free(rg); free(ru); free(ract); free(rd);
    gzla_kfd_free(&eng->kfd, &bwd); gzla_kfd_free(&eng->kfd, &bwu); gzla_kfd_free(&eng->kfd, &bwg);
    gzla_kfd_free(&eng->kfd, &bwo); gzla_kfd_free(&eng->kfd, &bwv); gzla_kfd_free(&eng->kfd, &bwk); gzla_kfd_free(&eng->kfd, &bwq);
    gzla_kfd_free(&eng->kfd, &bsin); gzla_kfd_free(&eng->kfd, &bcos); gzla_kfd_free(&eng->kfd, &bvc); gzla_kfd_free(&eng->kfd, &bkc);
    gzla_kfd_free(&eng->kfd, &bdown); gzla_kfd_free(&eng->kfd, &bact); gzla_kfd_free(&eng->kfd, &bu); gzla_kfd_free(&eng->kfd, &bg);
    gzla_kfd_free(&eng->kfd, &bo); gzla_kfd_free(&eng->kfd, &battn); gzla_kfd_free(&eng->kfd, &bv); gzla_kfd_free(&eng->kfd, &bk);
    gzla_kfd_free(&eng->kfd, &bq); gzla_kfd_free(&eng->kfd, &bxn); gzla_kfd_free(&eng->kfd, &bn2); gzla_kfd_free(&eng->kfd, &bn1); gzla_kfd_free(&eng->kfd, &bx);
    return (cos_out > 0.9999 && cos_gemm > 0.9999) ? 0 : -1;
}
