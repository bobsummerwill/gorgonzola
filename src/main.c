#define _GNU_SOURCE
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "arch.h"
#include "kfd.h"
#include "rdma.h"
#include "engine.h"
#include "qwen4.h"
#include "server.h"

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static void usage(const char *prog) {
    printf("Gorgonzola — bare-metal /dev/kfd + RDNA ISA inference engine (395/495 + SFP28)\n");
    printf("Usage: %s <command> [args]\n", prog);
    printf("  info     Inspect /dev/kfd topology, 395/495 profile, and E810 SFP28 RDMA HCAs\n");
    printf("  bench    Run /dev/kfd AQL latency, LPDDR5X roofline, and Q4_G32 GEMV benchmarks\n");
    printf("  verify   Run GPU full transformer layer + WMMA prefill vs CPU oracle\n");
    printf("  rdma     Inspect SFP28 RoCEv2 (libibverbs) HCAs\n");
    printf("  run      <model.gguf> <prompt|@tok1,tok2,...> [n_predict=32] [kernel_dir=build/kernels]\n");
    printf("  serve    <model.gguf> [port=8080] [host=0.0.0.0] [kernel_dir=build/kernels]\n");
}

static int argmax_top5(const float *logits, uint32_t n, const gzla_gguf_t *g, bool print_top5) {
    int32_t top_id[5] = {0, 0, 0, 0, 0};
    float   top_v[5]  = {-1e30f, -1e30f, -1e30f, -1e30f, -1e30f};
    for (uint32_t i = 0; i < n; i++) {
        float v = logits[i];
        if (v > top_v[4]) {
            int p = 4;
            while (p > 0 && v > top_v[p - 1]) {
                top_v[p] = top_v[p - 1];
                top_id[p] = top_id[p - 1];
                p--;
            }
            top_v[p] = v;
            top_id[p] = (int32_t)i;
        }
    }
    if (print_top5) {
        printf("[qwen4] top-5 logits:");
        for (int k = 0; k < 5; k++) {
            char piece[64];
            gzla_gguf_decode_token(g, top_id[k], piece, sizeof(piece));
            printf("  #%d=%d(%.3f,'%.20s')", k + 1, top_id[k], top_v[k], piece);
        }
        printf("\n");
    }
    return top_id[0];
}

static int cmd_run(int argc, char **argv) {
    if (argc < 4) {
        fprintf(stderr, "Usage: %s run <model.gguf> <prompt|@t1,t2,...> [n_predict] [kernel_dir]\n", argv[0]);
        return 1;
    }
    const char *gguf_path = argv[2];
    const char *prompt    = argv[3];
    int n_predict         = (argc >= 5) ? atoi(argv[4]) : 32;
    const char *kdir      = (argc >= 6) ? argv[5] : "build/kernels";

    gzla_qwen4_t model;
    if (gzla_qwen4_load(&model, gguf_path, kdir, 2048) != 0) {
        fprintf(stderr, "[qwen4] failed to load %s\n", gguf_path);
        return 1;
    }

    int32_t tokens[512];
    int n_prompt = 0;
    if (prompt[0] == '@') {
        const char *p = prompt + 1;
        while (*p && n_prompt < 512) {
            tokens[n_prompt++] = (int32_t)strtol(p, (char **)&p, 10);
            if (*p == ',') p++;
        }
    } else {
        n_prompt = gzla_gguf_encode_simple(&model.gguf, prompt, tokens, 512);
    }
    if (n_prompt <= 0) {
        fprintf(stderr, "[qwen4] empty prompt tokens\n");
        gzla_qwen4_free(&model);
        return 1;
    }
    printf("[qwen4] prompt (%d tokens):", n_prompt);
    for (int i = 0; i < n_prompt; i++) printf(" %d", tokens[i]);
    printf("\n");

    double t_pf0 = now_sec();
    const float *logits = NULL;
    for (int i = 0; i < n_prompt; i++) {
        logits = gzla_qwen4_forward(&model, tokens[i], i == n_prompt - 1);
        if (!logits && i == n_prompt - 1) { gzla_qwen4_free(&model); return 1; }
    }
    double t_pf = now_sec() - t_pf0;
    printf("[qwen4] prefill %d tokens in %.3fs (%.1f tok/s)\n", n_prompt, t_pf, n_prompt / t_pf);

    int32_t next_tok = argmax_top5(logits, model.hp.vocab_size, &model.gguf, true);
    printf("=== OUTPUT ===\n");
    char piece[256];
    gzla_gguf_decode_token(&model.gguf, next_tok, piece, sizeof(piece));
    fputs(piece, stdout); fflush(stdout);

    double t_dec0 = now_sec();
    int gen = 1;
    for (int step = 1; step < n_predict; step++) {
        if (next_tok == model.hp.eos_token_id) break;
        next_tok = gzla_qwen4_forward_argmax(&model, next_tok);
        if (next_tok < 0) break;
        gzla_gguf_decode_token(&model.gguf, next_tok, piece, sizeof(piece));
        fputs(piece, stdout); fflush(stdout);
        gen++;
    }
    double t_dec = now_sec() - t_dec0;
    printf("\n=== END (%d decode tokens in %.3fs -> %.2f tok/s) ===\n",
           gen - 1, t_dec, (gen > 1 && t_dec > 0.0) ? ((gen - 1) / t_dec) : 0.0);

    gzla_qwen4_free(&model);
    return 0;
}

int main(int argc, char **argv) {
    const char *cmd = (argc >= 2) ? argv[1] : "info";
    const char *kdir = (argc >= 3) ? argv[2] : "build/kernels";

    if (strcmp(cmd, "run") == 0) {
        return cmd_run(argc, argv);
    }
    if (strcmp(cmd, "serve") == 0) {
        if (argc < 3) {
            fprintf(stderr, "Usage: %s serve <model.gguf> [port=8080] [host=0.0.0.0] [kernel_dir=build/kernels]\n", argv[0]);
            return 1;
        }
        const char *gguf_path = argv[2];
        int port              = (argc >= 4) ? atoi(argv[3]) : 8080;
        const char *host      = (argc >= 5) ? argv[4] : "0.0.0.0";
        const char *skdir     = (argc >= 6) ? argv[5] : "build/kernels";
        const char *base      = strrchr(gguf_path, '/');
        const char *model_id  = base ? (base + 1) : gguf_path;

        gzla_qwen4_t model;
        if (gzla_qwen4_load(&model, gguf_path, skdir, 2048) != 0) {
            fprintf(stderr, "[serve] failed to load %s\n", gguf_path);
            return 1;
        }
        int rc = gzla_server_run(&model, model_id, host, port);
        gzla_qwen4_free(&model);
        return rc == 0 ? 0 : 1;
    }

    if (strcmp(cmd, "info") == 0) {
        printf("=== Gorgonzola System Info ===\n");
        gzla_kfd_topo_t topo;
        if (gzla_kfd_discover(&topo) == 0) {
            const gzla_arch_profile_t *p = gzla_arch_from_gfx_version(topo.gfx_target_version);
            gzla_arch_print_profile(p);
            printf("  KFD node       : node=%u gpu_id=%u gfx=%u simds=%u wave=%u lds=%uKB vram=%.1fGB renderD%u\n",
                   topo.node_id, topo.gpu_id, topo.gfx_target_version,
                   topo.simd_count, topo.wave_front_size, topo.lds_size_in_kb,
                   (double)topo.vram_bytes / (1024.0 * 1024.0 * 1024.0),
                   topo.drm_render_minor);
        } else {
            printf("  KFD node       : none detected (showing compile-time default profile)\n");
            gzla_arch_print_profile(gzla_arch_default_profile());
        }
        gzla_rdma_print_info();
        return 0;
    }

    if (strcmp(cmd, "rdma") == 0) {
        gzla_rdma_print_info();
        return 0;
    }

    if (strcmp(cmd, "bench") == 0 || strcmp(cmd, "verify") == 0) {
        gzla_engine_t eng;
        if (gzla_engine_init(&eng, kdir) != 0) {
            fprintf(stderr, "Failed to initialize Gorgonzola /dev/kfd engine (kernel_dir=%s)\n", kdir);
            return 1;
        }
        int rc = (strcmp(cmd, "bench") == 0) ? gzla_engine_bench(&eng) : gzla_engine_verify(&eng);
        gzla_engine_destroy(&eng);
        return rc == 0 ? 0 : 1;
    }

    usage(argv[0]);
    return 1;
}
