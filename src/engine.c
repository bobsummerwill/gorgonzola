#define _GNU_SOURCE
#include "engine.h"
#include "gzla.h"
#include "rdma.h"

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
        load_one(&eng->kfd, kernel_dir, "swiglu_f32.hsaco",   "swiglu_f32",   &eng->mod_swiglu,  &eng->k_swiglu)  != 0) {
        gzla_engine_destroy(eng);
        return -1;
    }
    return 0;
}

void gzla_engine_destroy(gzla_engine_t *eng) {
    if (!eng) return;
    gzla_hsaco_unload(&eng->kfd, &eng->mod_swiglu);
    gzla_hsaco_unload(&eng->kfd, &eng->mod_gemv);
    gzla_hsaco_unload(&eng->kfd, &eng->mod_rmsnorm);
    gzla_hsaco_unload(&eng->kfd, &eng->mod_stream);
    gzla_hsaco_unload(&eng->kfd, &eng->mod_noop);
    gzla_kfd_close(&eng->kfd);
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
            uint64_t out_ptr;
            uint32_t magic;
            uint32_t pad;
        } ka = { .out_ptr = out.gpu_va, .magic = 0xC0FFEE42u, .pad = 0 };

        /* Warmup */
        for (int i = 0; i < 100; i++) {
            if (gzla_kfd_dispatch_sync(&eng->kfd, eng->k_noop.kernel_object,
                                       eng->k_noop.group_segment_size,
                                       eng->k_noop.private_segment_size,
                                       32, 1, 1, 32, 1, 1,
                                       &ka, sizeof(ka), 2000000) != 0) {
                fprintf(stderr, "[bench] noop dispatch timed out!\n");
                gzla_kfd_free(&eng->kfd, &out);
                return -1;
            }
        }
        if (*p != 0xC0FFEE42u) {
            fprintf(stderr, "[bench] noop verification failed: got 0x%x\n", *p);
            gzla_kfd_free(&eng->kfd, &out);
            return -1;
        }

        const int iters = 2000;
        double t0 = now_sec();
        for (int i = 0; i < iters; i++) {
            gzla_kfd_dispatch_sync(&eng->kfd, eng->k_noop.kernel_object,
                                   eng->k_noop.group_segment_size,
                                   eng->k_noop.private_segment_size,
                                   32, 1, 1, 32, 1, 1,
                                   &ka, sizeof(ka), 2000000);
        }
        double dt = now_sec() - t0;
        printf("[1] AQL Doorbell Round-Trip (sync, zero-syscall) : %.2f us/dispatch (%d iters, magic=0x%08x OK)\n",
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
        memset(dst.ptr, 0x00, bytes);

        struct __attribute__((packed)) {
            uint64_t src_ptr;
            uint64_t dst_ptr;
            uint32_t n_vec4;
            uint32_t pad;
        } ka = { .src_ptr = src.gpu_va, .dst_ptr = dst.gpu_va, .n_vec4 = n_vec4, .pad = 0 };

        uint32_t grid_x = ((n_vec4 + 255u) / 256u) * 256u;
        /* Warmup */
        gzla_kfd_dispatch_sync(&eng->kfd, eng->k_stream.kernel_object,
                               eng->k_stream.group_segment_size, eng->k_stream.private_segment_size,
                               grid_x, 1, 1, 256, 1, 1, &ka, sizeof(ka), 5000000);

        const int iters = 20;
        double t0 = now_sec();
        for (int i = 0; i < iters; i++) {
            gzla_kfd_dispatch_sync(&eng->kfd, eng->k_stream.kernel_object,
                                   eng->k_stream.group_segment_size, eng->k_stream.private_segment_size,
                                   grid_x, 1, 1, 256, 1, 1, &ka, sizeof(ka), 5000000);
        }
        double dt = now_sec() - t0;
        measured_bw = ((double)bytes * 2.0 * iters) / dt / 1e9;
        uint8_t check = ((uint8_t *)dst.ptr)[bytes - 1];
        printf("[2] LPDDR5X Stream Roofline (256 MB uint4 copy)  : %.1f GB/s (%.1f%% of %.0f GB/s peak, check=0x%02x)\n",
               measured_bw, 100.0 * measured_bw / eng->kfd.arch->peak_bw_gb_s,
               eng->kfd.arch->peak_bw_gb_s, check);
        gzla_kfd_free(&eng->kfd, &dst);
        gzla_kfd_free(&eng->kfd, &src);
    }

    /* 3. Pre-Swizzled Wave32 Q4_G32 GEMV (M=8192, K=8192 -> 42 MB matrix, exceeds 32 MB MALL) */
    {
        const uint32_t M = 8192, K = 8192;
        size_t w_bytes = gzla_q4_matrix_bytes(M, K);
        gzla_kfd_buf_t bw, bx, by;
        if (gzla_kfd_alloc(&eng->kfd, w_bytes, false, false, &bw) != 0) return -1;
        if (gzla_kfd_alloc(&eng->kfd, K * sizeof(float), false, false, &bx) != 0) return -1;
        if (gzla_kfd_alloc(&eng->kfd, M * sizeof(float), false, false, &by) != 0) return -1;

        float *x = (float *)bx.ptr;
        for (uint32_t k = 0; k < K; k++) x[k] = sinf((float)k * 0.013f) * 0.25f;

        /* Fill one reference row pattern and replicate across matrix for fast init */
        float *tmp_row = (float *)malloc(K * sizeof(float));
        for (uint32_t k = 0; k < K; k++) tmp_row[k] = cosf((float)k * 0.007f) * 0.5f;
        size_t row_bytes = gzla_q4_matrix_bytes(1, K);
        uint8_t *w_base = (uint8_t *)bw.ptr;
        gzla_pack_q4_row(tmp_row, w_base, K);
        for (uint32_t m = 1; m < M; m++) {
            memcpy(w_base + (size_t)m * row_bytes, w_base, row_bytes);
        }
        free(tmp_row);

        struct __attribute__((packed)) {
            uint64_t w_ptr;
            uint64_t x_ptr;
            uint64_t y_ptr;
            uint32_t M;
            uint32_t K;
        } ka = { .w_ptr = bw.gpu_va, .x_ptr = bx.gpu_va, .y_ptr = by.gpu_va, .M = M, .K = K };

        uint32_t n_wg   = (M + 7u) / 8u;
        uint32_t grid_x = n_wg * 256u;

        /* Warmup */
        gzla_kfd_dispatch_sync(&eng->kfd, eng->k_gemv.kernel_object,
                               eng->k_gemv.group_segment_size, eng->k_gemv.private_segment_size,
                               grid_x, 1, 1, 256, 1, 1, &ka, sizeof(ka), 5000000);

        const int iters = 100;
        double t0 = now_sec();
        for (int i = 0; i < iters; i++) {
            gzla_kfd_dispatch_sync(&eng->kfd, eng->k_gemv.kernel_object,
                                   eng->k_gemv.group_segment_size, eng->k_gemv.private_segment_size,
                                   grid_x, 1, 1, 256, 1, 1, &ka, sizeof(ka), 5000000);
        }
        double dt = now_sec() - t0;
        double bw_gb_s = ((double)(w_bytes + K * 4 + M * 4) * iters) / dt / 1e9;
        double pct_stream = (measured_bw > 0.0) ? (100.0 * bw_gb_s / measured_bw) : 0.0;
        printf("[3] Pre-Swizzled Q4_G32 GEMV (%ux%u, %.1f MB) : %.1f GB/s (%.1f%% of stream roofline, %.3f ms/op)\n",
               M, K, (double)w_bytes / (1024.0 * 1024.0), bw_gb_s, pct_stream, (dt * 1e3) / iters);

        /* Test zero-copy RDMA ibv_reg_mr on this KFD unified-memory buffer if libibverbs is present */
        gzla_rdma_dev_t devs[4];
        int ndev = gzla_rdma_list_devices(devs, 4);
        if (ndev > 0) {
            int rrc = gzla_rdma_test_uma_mr(devs[0].name, bx.ptr, K * sizeof(float));
            printf("[4] E810 SFP28 Zero-Copy RDMA ibv_reg_mr(KFD UMA): %s (dev=%s, rc=%d)\n",
                   rrc == 0 ? "PASS" : "FAIL", devs[0].name, rrc);
        }

        gzla_kfd_free(&eng->kfd, &by);
        gzla_kfd_free(&eng->kfd, &bx);
        gzla_kfd_free(&eng->kfd, &bw);
    }

    return 0;
}

int gzla_engine_verify(gzla_engine_t *eng) {
    printf("=== Gorgonzola End-to-End Transformer FFN Block Verification (GPU /dev/kfd vs CPU Oracle) ===\n");
    const uint32_t D = 2048;
    const uint32_t F = 4096;
    const float eps  = 1e-5f;

    size_t wg_bytes = gzla_q4_matrix_bytes(F, D);
    size_t wd_bytes = gzla_q4_matrix_bytes(D, F);

    gzla_kfd_buf_t b_x, b_nw, b_xn, b_wgate, b_wup, b_wdown, b_gate, b_up, b_act, b_out;
    if (gzla_kfd_alloc(&eng->kfd, D * 4,    false, false, &b_x)     != 0 ||
        gzla_kfd_alloc(&eng->kfd, D * 4,    false, false, &b_nw)    != 0 ||
        gzla_kfd_alloc(&eng->kfd, D * 4,    false, false, &b_xn)    != 0 ||
        gzla_kfd_alloc(&eng->kfd, wg_bytes, false, false, &b_wgate) != 0 ||
        gzla_kfd_alloc(&eng->kfd, wg_bytes, false, false, &b_wup)   != 0 ||
        gzla_kfd_alloc(&eng->kfd, wd_bytes, false, false, &b_wdown) != 0 ||
        gzla_kfd_alloc(&eng->kfd, F * 4,    false, false, &b_gate)  != 0 ||
        gzla_kfd_alloc(&eng->kfd, F * 4,    false, false, &b_up)    != 0 ||
        gzla_kfd_alloc(&eng->kfd, F * 4,    false, false, &b_act)   != 0 ||
        gzla_kfd_alloc(&eng->kfd, D * 4,    false, false, &b_out)   != 0) {
        return -1;
    }

    float *x  = (float *)b_x.ptr;
    float *nw = (float *)b_nw.ptr;
    for (uint32_t i = 0; i < D; i++) {
        x[i]  = sinf((float)i * 0.031f) * 0.7f;
        nw[i] = 0.8f + 0.2f * cosf((float)i * 0.017f);
    }

    float *fg = (float *)malloc((size_t)F * D * 4);
    float *fu = (float *)malloc((size_t)F * D * 4);
    float *fd = (float *)malloc((size_t)D * F * 4);
    for (size_t i = 0; i < (size_t)F * D; i++) {
        fg[i] = sinf((float)(i % 997) * 0.11f) * 0.15f;
        fu[i] = cosf((float)(i % 991) * 0.09f) * 0.15f;
    }
    for (size_t i = 0; i < (size_t)D * F; i++) {
        fd[i] = sinf((float)(i % 983) * 0.07f) * 0.12f;
    }
    gzla_pack_q4_matrix(fg, (uint8_t *)b_wgate.ptr, F, D);
    gzla_pack_q4_matrix(fu, (uint8_t *)b_wup.ptr,   F, D);
    gzla_pack_q4_matrix(fd, (uint8_t *)b_wdown.ptr, D, F);
    free(fg); free(fu); free(fd);

    /* --- GPU execution over /dev/kfd AQL --- */
    struct __attribute__((packed)) {
        uint64_t x, w, out; uint32_t D; float eps;
    } ka_rms = { b_x.gpu_va, b_nw.gpu_va, b_xn.gpu_va, D, eps };
    gzla_kfd_dispatch_sync(&eng->kfd, eng->k_rmsnorm.kernel_object,
                           eng->k_rmsnorm.group_segment_size, eng->k_rmsnorm.private_segment_size,
                           32, 1, 1, 32, 1, 1, &ka_rms, sizeof(ka_rms), 5000000);

    struct __attribute__((packed)) {
        uint64_t w, x, y; uint32_t M, K;
    } ka_gate = { b_wgate.gpu_va, b_xn.gpu_va, b_gate.gpu_va, F, D };
    gzla_kfd_dispatch_sync(&eng->kfd, eng->k_gemv.kernel_object,
                           eng->k_gemv.group_segment_size, eng->k_gemv.private_segment_size,
                           ((F + 7u) / 8u) * 256u, 1, 1, 256, 1, 1, &ka_gate, sizeof(ka_gate), 5000000);

    struct __attribute__((packed)) {
        uint64_t w, x, y; uint32_t M, K;
    } ka_up = { b_wup.gpu_va, b_xn.gpu_va, b_up.gpu_va, F, D };
    gzla_kfd_dispatch_sync(&eng->kfd, eng->k_gemv.kernel_object,
                           eng->k_gemv.group_segment_size, eng->k_gemv.private_segment_size,
                           ((F + 7u) / 8u) * 256u, 1, 1, 256, 1, 1, &ka_up, sizeof(ka_up), 5000000);

    struct __attribute__((packed)) {
        uint64_t g, u, o; uint32_t N; uint32_t pad;
    } ka_sw = { b_gate.gpu_va, b_up.gpu_va, b_act.gpu_va, F, 0 };
    gzla_kfd_dispatch_sync(&eng->kfd, eng->k_swiglu.kernel_object,
                           eng->k_swiglu.group_segment_size, eng->k_swiglu.private_segment_size,
                           ((F + 255u) / 256u) * 256u, 1, 1, 256, 1, 1, &ka_sw, sizeof(ka_sw), 5000000);

    struct __attribute__((packed)) {
        uint64_t w, x, y; uint32_t M, K;
    } ka_down = { b_wdown.gpu_va, b_act.gpu_va, b_out.gpu_va, D, F };
    gzla_kfd_dispatch_sync(&eng->kfd, eng->k_gemv.kernel_object,
                           eng->k_gemv.group_segment_size, eng->k_gemv.private_segment_size,
                           ((D + 7u) / 8u) * 256u, 1, 1, 256, 1, 1, &ka_down, sizeof(ka_down), 5000000);

    /* --- CPU reference oracle --- */
    float *ref_xn   = (float *)malloc(D * 4);
    float *ref_gate = (float *)malloc(F * 4);
    float *ref_up   = (float *)malloc(F * 4);
    float *ref_act  = (float *)malloc(F * 4);
    float *ref_out  = (float *)malloc(D * 4);

    double ss = 0.0;
    for (uint32_t i = 0; i < D; i++) ss += (double)x[i] * (double)x[i];
    float inv_rms = 1.0f / sqrtf((float)(ss / D) + eps);
    for (uint32_t i = 0; i < D; i++) ref_xn[i] = x[i] * inv_rms * nw[i];

    gzla_cpu_gemv_q4((const uint8_t *)b_wgate.ptr, ref_xn, ref_gate, F, D);
    gzla_cpu_gemv_q4((const uint8_t *)b_wup.ptr,   ref_xn, ref_up,   F, D);
    for (uint32_t i = 0; i < F; i++) {
        float silu = ref_gate[i] / (1.0f + expf(-ref_gate[i]));
        ref_act[i] = silu * ref_up[i];
    }
    gzla_cpu_gemv_q4((const uint8_t *)b_wdown.ptr, ref_act, ref_out, D, F);

    double cos_rms  = cosine_sim((const float *)b_xn.ptr,  ref_xn,  D);
    double cos_gate = cosine_sim((const float *)b_gate.ptr, ref_gate, F);
    double cos_act  = cosine_sim((const float *)b_act.ptr,  ref_act,  F);
    double cos_out  = cosine_sim((const float *)b_out.ptr,  ref_out,  D);
    float  err_out  = max_abs_diff((const float *)b_out.ptr, ref_out, D);

    printf("  RMSNorm  (D=%u)       : cosine=%.7f\n", D, cos_rms);
    printf("  Q4 GEMV  (F=%u,D=%u) : cosine=%.7f\n", F, D, cos_gate);
    printf("  SwiGLU   (F=%u)       : cosine=%.7f\n", F, cos_act);
    printf("  FFN Out  (D=%u)       : cosine=%.7f  max_abs_err=%.3e  [%s]\n",
           D, cos_out, err_out, (cos_out > 0.9999) ? "PASS" : "FAIL");

    free(ref_xn); free(ref_gate); free(ref_up); free(ref_act); free(ref_out);
    gzla_kfd_free(&eng->kfd, &b_out);  gzla_kfd_free(&eng->kfd, &b_act);
    gzla_kfd_free(&eng->kfd, &b_up);   gzla_kfd_free(&eng->kfd, &b_gate);
    gzla_kfd_free(&eng->kfd, &b_wdown); gzla_kfd_free(&eng->kfd, &b_wup);
    gzla_kfd_free(&eng->kfd, &b_wgate); gzla_kfd_free(&eng->kfd, &b_xn);
    gzla_kfd_free(&eng->kfd, &b_nw);   gzla_kfd_free(&eng->kfd, &b_x);
    return (cos_out > 0.9999) ? 0 : -1;
}
