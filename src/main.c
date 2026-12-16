/*
 * Gorgonzola: DeepSeek-V4.1-Flash-1214 on AMD Strix Halo (gfx1151) through
 * bare-metal /dev/kfd, tensor-parallel over two nodes with Intel E810
 * RoCEv2 (camel rank 0 rocep101s0f0 <-> donkey rank 1 irdma0, GID 2).
 */
#define _GNU_SOURCE
#include <errno.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "ds41.h"
#include "kfd.h"
#include "rdma.h"
#include "server.h"

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static void usage(const char *prog) {
    printf("Gorgonzola - DeepSeek-V4.1-Flash-1214 on gfx1151 /dev/kfd + Intel E810 RoCEv2 TP=2\n");
    printf("Usage: %s <command> [args]\n", prog);
    printf("  info                     /dev/kfd topology and RDMA HCAs\n");
    printf("  rdma                     RoCEv2 (libibverbs) HCAs\n");
    printf("  --dry-run <model.gguf> [max_ctx=8192] [world=1|2]   validate metadata, tensors and TP plan (no GPU)\n");
    printf("  selftest [kernel_dir]    every gfx1151 kernel vs the host reference math\n");
    printf("  trap-canary <control|active|inactive|empty> [kernel_dir]\n");
    printf("  run    <model.gguf> <prompt|@file:path|@tok1,tok2,...> [n_predict=32] [kernel_dir=build/kernels] [max_ctx=8192]\n");
    printf("  verify <model.gguf> <prompt|@file:path|@tok1,...> [kernel_dir=build/kernels] [max_ctx=512]\n");
    printf("  serve  <model.gguf> [port=8080] [host=127.0.0.1] [kernel_dir=build/kernels] [max_ctx=32768]\n");
    printf("  worker --model <model.gguf> --ctx <N> [--kernel-dir build/kernels] [TP options]\n");
    printf("  rdma-bench --tp-rank 0|1 --tp-peer <ip:port> [--iters 10000] [--floats 5120] [TP options]\n");
    printf("  TP options: --tp-world-size 2 --tp-rank 0|1 --tp-peer <ip:port> [--tp-transport rdma|tcp]\n");
    printf("              [--tp-rdma-dev rocep101s0f0|irdma0] [--tp-gid-index 2]\n");
    printf("      Rank 0 (run/serve/verify) binds; rank 1 (worker) connects. Transport defaults to rdma.\n");
    printf("      Rank 1 does not need per_layer_token_embd (shard 6): rank 0 broadcasts the Engram rows.\n");
}

static int positive_int(const char *s) {
    if (*s < '0' || *s > '9') return -1;
    char *end;
    errno = 0;
    long n = strtol(s, &end, 10);
    return errno || *end || n < 1 || n >= INT_MAX ? -1 : (int)n;
}

static int write_token(const gzla_gguf_t *g, int32_t tok) {
    if (tok < 0 || (uint32_t)tok >= g->n_vocab) return -EINVAL;
    size_t cap = (size_t)g->vocab_lens[tok] + 1;
    char *piece = malloc(cap);
    if (!piece) return -ENOMEM;
    size_t len = gzla_gguf_decode_token(g, tok, piece, cap);
    bool ok = len != SIZE_MAX && fwrite(piece, 1, len, stdout) == len;
    free(piece);
    fflush(stdout);
    return ok ? 0 : -EIO;
}

/* Strip TP flags; the remaining positional CLI is command specific. */
static int parse_tp(int *argc, char **argv, gzla_tp_config_t *cfg) {
    const bool bench = !strcmp(argv[1], "rdma-bench"), worker = !strcmp(argv[1], "worker");
    if (bench) cfg->world_size = 2;
    int keep = 2;
    for (int i = 2; i < *argc; ++i) {
        if (strncmp(argv[i], "--tp-", 5)) {
            argv[keep++] = argv[i];
            continue;
        }
        const char *arg = argv[i];
        char name[32];
        size_t n = strcspn(arg, "=");
        if (n >= sizeof(name)) return -EINVAL;
        memcpy(name, arg, n);
        name[n] = 0;
        const char *value = arg[n] ? arg + n + 1 : ++i < *argc ? argv[i] : NULL;
        if (gzla_tp_option(cfg, name, value)) {
            fprintf(stderr, "[tp] invalid option or value for %s\n", name);
            return -EINVAL;
        }
    }
    *argc = keep;
    argv[keep] = NULL;
    if ((bench || worker) && cfg->world_size != 2) return -EINVAL;
    if (cfg->world_size == 2 && cfg->transport == GZLA_TP_AUTO) cfg->transport = GZLA_TP_RDMA;
    if (cfg->world_size == 2 && !bench && cfg->rank != (int)worker) {
        fprintf(stderr, "[tp] run/serve/verify require --tp-rank 0; worker requires --tp-rank 1\n");
        return -EINVAL;
    }
    return gzla_tp_validate(cfg);
}

static int open_tp(gzla_tp_t **tp, const gzla_tp_config_t *cfg) {
    int rc = gzla_tp_open(tp, cfg);
    if (rc) fprintf(stderr, "[tp] connection failed: %s\n", strerror(-rc));
    else if (*tp) fprintf(stderr, "[tp] rank=%d peer=%s transport=%s\n", cfg->rank, cfg->peer, gzla_tp_transport(*tp));
    return rc;
}

static int coordinator_done(gzla_tp_t *tp, int status) {
    if (tp) {
        if (gzla_tp_bcast_ctrl(tp, GZLA_TP_SHUTDOWN, NULL, 0)) status = 1;
        gzla_tp_close(tp);
    }
    return status;
}

static int cmd_worker(int argc, char **argv, const gzla_tp_config_t *cfg) {
    const char *path = NULL, *kdir = "build/kernels";
    int ctx = -1;
    for (int i = 2; i < argc; i += 2) {
        if (i + 1 >= argc || !*argv[i + 1] || !strncmp(argv[i + 1], "--", 2)) return 1;
        if (!strcmp(argv[i], "--model")) path = argv[i + 1];
        else if (!strcmp(argv[i], "--ctx")) ctx = positive_int(argv[i + 1]);
        else if (!strcmp(argv[i], "--kernel-dir")) kdir = argv[i + 1];
        else { fprintf(stderr, "[worker] invalid option: %s\n", argv[i]); return 1; }
    }
    if (!path || ctx < 1) { fprintf(stderr, "[worker] requires --model <gguf> --ctx <N>\n"); return 1; }
    gzla_tp_t *tp;
    if (open_tp(&tp, cfg)) return 1;
    ds41_t *m = calloc(1, sizeof(*m));
    int rc = m ? ds41_load(m, path, kdir, (uint32_t)ctx, tp) : -ENOMEM;
    if (!rc) {
        rc = ds41_worker_loop(m);
        if (m->kfd.faulted && !rc) rc = -EIO;
        ds41_free(m);
    }
    free(m);
    gzla_tp_close(tp);
    if (rc) fprintf(stderr, "[worker] stopped: %s\n", strerror(-rc));
    return rc != 0;
}

static int cmp_latency(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static int cmd_rdma_bench(int argc, char **argv, const gzla_tp_config_t *cfg) {
    int iters = 10000, count = 5120; /* one DS4.1 per-layer partial (n_embd floats) */
    for (int i = 2; i < argc; i += 2) {
        if (i + 1 == argc) return 1;
        int n = positive_int(argv[i + 1]);
        if (n < 1) { fprintf(stderr, "[rdma-bench] expected a positive integer for %s\n", argv[i]); return 1; }
        if (!strcmp(argv[i], "--iters")) iters = n;
        else if (!strcmp(argv[i], "--floats")) count = n;
        else { fprintf(stderr, "[rdma-bench] invalid option: %s\n", argv[i]); return 1; }
    }
    gzla_tp_t *tp;
    if (open_tp(&tp, cfg)) return 1;
    float *buf = malloc((size_t)count * sizeof(*buf));
    double *us = malloc((size_t)iters * sizeof(*us));
    int rc = -ENOMEM;
    if (!buf || !us) goto done;
    if ((rc = gzla_tp_agree(tp, ((uint64_t)iters << 32) | (uint32_t)count))) goto done;
    for (int i = -32; i < iters; ++i) {
        unsigned seed = (unsigned)i * 17u;
        for (int j = 0; j < count; ++j) buf[j] = (float)((seed + j) & 65535u) + (cfg->rank ? 0.75f : -0.25f);
        double start = now_sec();
        rc = gzla_tp_allreduce_f32(tp, buf, count);
        double elapsed = (now_sec() - start) * 1e6;
        if (rc) goto done;
        if (i >= 0) us[i] = elapsed;
        for (int j = 0; j < count; ++j) {
            float want = 2.0f * (float)((seed + j) & 65535u) + 0.5f;
            if (buf[j] != want) {
                fprintf(stderr, "[rdma-bench] iteration %d index %d got %g expected %g\n", i, j, buf[j], want);
                rc = -EIO;
                goto done;
            }
        }
    }
    if ((rc = gzla_tp_agree(tp, 0))) goto done;
    qsort(us, iters, sizeof(*us), cmp_latency);
    double median = us[iters / 2];
    printf("[rdma-bench] rank=%d transport=%s floats=%d iters=%d verified\n"
           "  min %.3f / p50 %.3f / p95 %.3f / p99 %.3f us; effective %.2f MiB/s per direction (p50)\n"
           "  DS4.1 decode: 80 allreduces/token -> %.2f ms/token of link time (p50)\n",
           cfg->rank, gzla_tp_transport(tp), count, iters, us[0], median, us[(size_t)iters * 95 / 100],
           us[(size_t)iters * 99 / 100], (double)count * sizeof(float) * 1e6 / (1048576.0 * median),
           80.0 * median / 1000.0);
done:
    if (rc) fprintf(stderr, "[rdma-bench] failed: %s\n", strerror(-rc));
    free(us);
    free(buf);
    gzla_tp_close(tp);
    return rc != 0;
}

static int cmd_run(int argc, char **argv, bool verify, gzla_tp_t *tp) {
    if (argc < 4) return -EINVAL;
    const char *path = argv[2], *kdir = "build/kernels";
    int n_predict = 32, max_ctx = 8192;
    if (verify) {
        if (argc > 4) kdir = argv[4];
        max_ctx = 512;
        if (argc > 5 && (max_ctx = positive_int(argv[5])) < 1) return -EINVAL;
    } else {
        if (argc > 4 && (n_predict = positive_int(argv[4])) < 1) return -EINVAL;
        if (argc > 5) kdir = argv[5];
        if (argc > 6 && (max_ctx = positive_int(argv[6])) < 1) return -EINVAL;
    }
    ds41_t *m = calloc(1, sizeof(*m));
    if (!m) return -ENOMEM;
    int rc = ds41_load(m, path, kdir, (uint32_t)max_ctx, tp);
    if (rc) { free(m); return rc; }
    int32_t *toks = malloc((size_t)max_ctx * sizeof(int32_t));
    int n = toks ? gzla_gguf_prompt_tokens(&m->gguf, argv[3], toks, max_ctx) : -ENOMEM;
    if (n <= 0) {
        fprintf(stderr, "[run] empty, unencodable or oversized prompt (%d)\n", n);
        rc = n ? n : -EINVAL;
        goto out;
    }
    if (verify) {
        double ma, mr;
        rc = ds41_verify(m, toks, (uint32_t)n, &ma, &mr);
        if (!rc && !(mr < 2e-2)) rc = -ERANGE;
        printf("[%s] verify\n", rc ? "FAIL" : "PASS");
        goto out;
    }
    printf("[run] prompt: %d tokens\n", n);
    int32_t next;
    double t0 = now_sec();
    if ((rc = ds41_reset(m)) || (rc = ds41_prefill(m, toks, (uint32_t)n, NULL, &next))) goto out;
    double t_pf = now_sec() - t0, t1 = now_sec();
    int gen = 0;
    for (; gen < n_predict && n + gen < max_ctx; ++gen) {
        if (next == m->hp.eos) break;
        if ((rc = write_token(&m->gguf, next))) goto out;
        if (gen + 1 == n_predict || n + gen + 1 >= max_ctx) { ++gen; break; }
        if ((rc = ds41_forward(m, next, NULL, &next))) goto out;
    }
    double t_dec = now_sec() - t1;
    printf("\n[run] prefill %d tok in %.2f s (%.2f tok/s), decode %d tok in %.2f s (%.2f tok/s), TP=%d\n", n, t_pf,
           n / fmax(t_pf, 1e-9), gen, t_dec, gen > 1 ? (gen - 1) / fmax(t_dec, 1e-9) : 0.0, tp ? 2 : 1);
out:
    if (!rc && m->kfd.faulted) rc = -EIO;
    free(toks);
    ds41_free(m);
    free(m);
    return rc;
}

static int cmd_serve(int argc, char **argv, gzla_tp_t *tp) {
    if (argc < 3) return -EINVAL;
    const char *path = argv[2], *host = argc > 4 ? argv[4] : "127.0.0.1", *kdir = argc > 5 ? argv[5] : "build/kernels";
    int port = argc > 3 ? positive_int(argv[3]) : 8080, max_ctx = argc > 6 ? positive_int(argv[6]) : 32768;
    if (port < 1 || port > 65535 || max_ctx < 1) return -EINVAL;
    ds41_t *m = calloc(1, sizeof(*m));
    if (!m) return -ENOMEM;
    int rc = ds41_load(m, path, kdir, (uint32_t)max_ctx, tp);
    if (!rc) {
        const char *slash = strrchr(path, '/');
        rc = gzla_server_run(m, slash ? slash + 1 : path, host, port);
        if (!rc && m->kfd.faulted) rc = -EIO;
        ds41_free(m);
    }
    free(m);
    return rc;
}

int main(int argc, char **argv) {
    const char *cmd = argc >= 2 ? argv[1] : "info";

    if (!strcmp(cmd, "-h") || !strcmp(cmd, "--help") || !strcmp(cmd, "help")) {
        usage(argv[0]);
        return 0;
    }
    if (!strcmp(cmd, "--dry-run")) {
        if (argc < 3 || argc > 5) { usage(argv[0]); return 1; }
        int ctx = argc > 3 ? positive_int(argv[3]) : 8192, world = argc > 4 ? positive_int(argv[4]) : 1;
        if (ctx < 1 || (world != 1 && world != 2)) { usage(argv[0]); return 1; }
        int rc = ds41_dry_run(argv[2], (uint32_t)ctx, world);
        printf("[%s] dry-run %s\n", rc ? "FAIL" : "PASS", argv[2]);
        return rc != 0;
    }
    if (!strcmp(cmd, "run") || !strcmp(cmd, "serve") || !strcmp(cmd, "verify") || !strcmp(cmd, "worker") ||
        !strcmp(cmd, "rdma-bench")) {
        gzla_tp_config_t cfg = GZLA_TP_DEFAULTS;
        if (parse_tp(&argc, argv, &cfg)) { usage(argv[0]); return 1; }
        if (!strcmp(cmd, "rdma-bench")) return cmd_rdma_bench(argc, argv, &cfg);
        if (!strcmp(cmd, "worker")) return cmd_worker(argc, argv, &cfg);
        gzla_tp_t *tp = NULL;
        if (open_tp(&tp, &cfg)) return 1;
        int rc = !strcmp(cmd, "serve") ? cmd_serve(argc, argv, tp) : cmd_run(argc, argv, !strcmp(cmd, "verify"), tp);
        if (rc == -EINVAL && argc < 4) usage(argv[0]);
        if (rc) fprintf(stderr, "[%s] failed: %s\n", cmd, strerror(-rc));
        return coordinator_done(tp, rc != 0);
    }
    if (!strcmp(cmd, "selftest")) {
        int rc = ds41_selftest(argc > 2 ? argv[2] : "build/kernels");
        printf("[%s] selftest\n", rc ? "FAIL" : "PASS");
        return rc != 0;
    }
    if (!strcmp(cmd, "trap-canary")) {
        if (argc < 3 || argc > 4) { usage(argv[0]); return 1; }
        uint32_t mask;
        if (!strcmp(argv[2], "control")) mask = 1u;
        else if (!strcmp(argv[2], "active")) mask = UINT32_MAX;
        else if (!strcmp(argv[2], "inactive")) mask = UINT32_MAX - 1u;
        else if (!strcmp(argv[2], "empty")) mask = 0;
        else { usage(argv[0]); return 1; }
        int rc = ds41_trap_canary(argc == 4 ? argv[3] : "build/kernels", mask);
        printf("[%s] trap-canary %s\n", rc ? "FAIL" : "PASS", argv[2]);
        return rc != 0;
    }
    if (!strcmp(cmd, "info")) {
        printf("=== Gorgonzola (DeepSeek-V4.1-Flash-1214 / gfx1151 / E810 TP=2) ===\n");
        gzla_kfd_topo_t topo;
        if (gzla_kfd_discover(&topo) == 0) {
            printf("  KFD node : node=%u gpu_id=%u gfx=%u (%s) simds=%u wave=%u lds=%uKB vram=%.1fGB renderD%u\n",
                   topo.node_id, topo.gpu_id, topo.gfx_target_version,
                   topo.gfx_target_version == GZLA_GFX_TARGET_VERSION ? GZLA_GFX_MCPU " supported" : "UNSUPPORTED",
                   topo.simd_count, topo.wave_front_size, topo.lds_size_in_kb,
                   (double)topo.vram_bytes / (1024.0 * 1024.0 * 1024.0), topo.drm_render_minor);
        } else {
            printf("  KFD node : none detected (target " GZLA_GFX_MCPU ", gfx_target_version %u)\n",
                   GZLA_GFX_TARGET_VERSION);
        }
        gzla_rdma_print_info();
        return 0;
    }
    if (!strcmp(cmd, "rdma")) {
        gzla_rdma_print_info();
        return 0;
    }
    usage(argv[0]);
    return 1;
}
