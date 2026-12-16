#define _GNU_SOURCE
#include <arpa/inet.h>
#include <errno.h>
#include <limits.h>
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
    printf("  trap-canary <control|active|inactive|empty> [kernel_dir]  Isolated gfx1151 trap test\n");
    printf("  verify   Run GPU full transformer layer + WMMA prefill vs CPU oracle\n");
    printf("  rdma     Inspect SFP28 RoCEv2 (libibverbs) HCAs\n");
    printf("  rdma-bench  --tp-rank 0|1 --tp-peer <ip:port> [--iters 10000] [--floats 2560] [TP options]\n");
    printf("  --dry-run   <model.gguf> [max_ctx=262144] [--mtp-model <path>]  Check tensor layouts without KFD\n");
    printf("  run         <model.gguf> <prompt|@file:path|@tok1,tok2,...> [n_predict=32] [kernel_dir=build/kernels] [max_ctx=8192] [--mtp-model <path>] [--mtp-steps <K>]\n");
    printf("  serve       <model.gguf> [port=8080] [host=127.0.0.1] [kernel_dir=build/kernels] [max_ctx=262144] [--mtp-model <path>] [--mtp-steps <K>]\n");
    printf("  worker      --model <model.gguf> --ctx <N> [--kernel-dir build/kernels] [TP options]\n");
    printf("  TP options (run/serve/worker/rdma-bench): --tp-world-size 2 --tp-rank 0|1 --tp-peer <ip:port>\n");
    printf("      [--tp-transport rdma|tcp] [--tp-rdma-dev <dev>] [--tp-gid-index <-1|N>]\n");
    printf("      Rank 0 binds (run/serve); rank 1 connects (worker). Use identical models and context sizes.\n");
    printf("  mtp-inspect <mtp.gguf>  Inspect MTP speculative draft GGUF tensor inventory & schema\n");
}

static int write_token(const gzla_gguf_t *g, int32_t tok, bool preview) {
    if (tok < 0 || (uint32_t)tok >= g->n_vocab) return -EINVAL;
    size_t cap = (size_t)g->vocab_lens[tok] + 1;
    char *piece = malloc(cap);
    if (!piece) return -ENOMEM;
    size_t len = gzla_gguf_decode_token(g, tok, piece, cap);
    size_t shown = preview && len > 20 ? 20 : len;
    bool ok = len != SIZE_MAX && fwrite(piece, 1, shown, stdout) == shown;
    if (ok && shown < len) ok = fputs("...", stdout) >= 0;
    free(piece);
    return ok ? 0 : -EIO;
}

static int argmax_top5(const float *logits, uint32_t n, const gzla_gguf_t *g, bool print_top5) {
    int32_t top_id[5] = {0, 0, 0, 0, 0};
    float   top_v[5]  = {-INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY};
    for (uint32_t i = 0; i < n; i++) {
        float v = logits[i];
        if (!isfinite(v)) return -EIO;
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
        for (int k = 0; k < 5 && (uint32_t)k < n; k++) {
            printf("  #%d=%d(%.3f,'", k + 1, top_id[k], top_v[k]);
            if (write_token(g, top_id[k], true)) return -EIO;
            printf("')");
        }
        printf("\n");
    }
    return top_id[0];
}

static int positive_int(const char *s) {
    if (*s < '0' || *s > '9') return -1;
    char *end;
    errno = 0;
    long n = strtol(s, &end, 10);
    return errno || *end || n < 1 || n >= INT_MAX ? -1 : (int)n;
}

/* Remove only TP flags, retaining the existing positional run/serve CLI. */
static int parse_tp(int *argc, char **argv, gzla_tp_config_t *cfg) {
    bool bench = !strcmp(argv[1], "rdma-bench"), worker = !strcmp(argv[1], "worker");
    bool mtp = (getenv("GZLA_MTP_MODEL") && *getenv("GZLA_MTP_MODEL")) || getenv("GZLA_MTP_STEPS");
    if (bench) cfg->world_size = 2;
    int keep = 2;
    for (int i = 2; i < *argc; ++i) {
        if (strncmp(argv[i], "--tp-", 5)) {
            if (!strncmp(argv[i], "--mtp-", 6)) mtp = true;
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
    if (cfg->world_size == 2 && !bench) {
        if (cfg->rank != (int)worker) {
            fprintf(stderr, "[tp] run/serve require --tp-rank 0; worker requires --tp-rank 1\n");
            return -EINVAL;
        }
        if (mtp) {
            fprintf(stderr, "[tp] MTP is not supported with TP=2; remove MTP flags and GZLA_MTP_* settings\n");
            return -EINVAL;
        }
    }
    return gzla_tp_validate(cfg);
}

static int open_tp(gzla_tp_t **tp, const gzla_tp_config_t *cfg) {
    int rc = gzla_tp_open(tp, cfg);
    if (rc) fprintf(stderr, "[tp] connection failed: %s\n", strerror(-rc));
    else if (*tp) fprintf(stderr, "[tp] rank=%d peer=%s transport=%s\n",
                          cfg->rank, cfg->peer, gzla_tp_transport(*tp));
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
    if (ctx < 2048) ctx = 2048;
    gzla_tp_t *tp;
    if (open_tp(&tp, cfg)) return 1;
    gzla_qwen4_t model;
    int rc = gzla_qwen4_load_tp(&model, path, kdir, ctx, NULL, 0, tp);
    if (!rc) {
        rc = gzla_qwen4_worker_loop(&model);
        gzla_qwen4_free(&model);
        if (model.kfd.faulted && !rc) rc = -EIO;
    }
    gzla_tp_close(tp);
    if (rc) fprintf(stderr, "[worker] stopped: %s\n", strerror(-rc));
    return rc != 0;
}

static int cmp_latency(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static int cmd_rdma_bench(int argc, char **argv, const gzla_tp_config_t *cfg) {
    int iters = 10000, count = 2560;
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
    rc = gzla_tp_agree(tp, ((uint64_t)iters << 32) | (uint32_t)count);
    if (rc) goto done;
    for (int i = -32; i < iters; ++i) {
        unsigned seed = (unsigned)i * 17u;
        for (int j = 0; j < count; ++j)
            buf[j] = (float)((seed + j) & 65535u) + (cfg->rank ? 0.75f : -0.25f);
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
           "  min %.3f / p50 %.3f / p95 %.3f / p99 %.3f us; effective %.2f MiB/s per direction (p50)\n",
           cfg->rank, gzla_tp_transport(tp), count, iters, us[0], median,
           us[(size_t)iters * 95 / 100], us[(size_t)iters * 99 / 100],
           (double)count * sizeof(float) * 1e6 / (1048576.0 * median));
done:
    if (rc) fprintf(stderr, "[rdma-bench] failed: %s\n", strerror(-rc));
    free(us);
    free(buf);
    gzla_tp_close(tp);
    return rc != 0;
}

static int parse_mtp_steps(const char *s) {
    int n = positive_int(s);
    if (n > 0 && n <= Q4_MTP_MAX_DRAFT) return n;
    fprintf(stderr, "Invalid MTP steps (expected 1..%d): %s\n", Q4_MTP_MAX_DRAFT, s);
    return -1;
}

static int parse_flags(int argc, char **argv, int start_idx,
                       const char **pos_out, int max_pos,
                       const char **mtp_model_out, uint32_t *mtp_steps_out, bool *dry_run) {
    const char *mtp_model = getenv("GZLA_MTP_MODEL");
    const char *steps = getenv("GZLA_MTP_STEPS");
    int mtp_steps = steps ? parse_mtp_steps(steps) : 3;
    if (mtp_steps < 0) return -1;
    int n_pos = 0;
    for (int i = start_idx; i < argc; i++) {
        if ((!strcmp(argv[i], "--mtp-model") || !strcmp(argv[i], "--mtp-steps")) &&
            (i + 1 == argc || !strncmp(argv[i + 1], "--", 2))) return -1;
        if (strcmp(argv[i], "--mtp-model") == 0) {
            mtp_model = argv[++i];
        } else if (strncmp(argv[i], "--mtp-model=", 12) == 0) {
            mtp_model = argv[i] + 12;
        } else if (!strcmp(argv[i], "--mtp-steps")) {
            mtp_steps = parse_mtp_steps(argv[++i]);
        } else if (!strncmp(argv[i], "--mtp-steps=", 12)) {
            mtp_steps = parse_mtp_steps(argv[i] + 12);
        } else if (!strcmp(argv[i], "--dry-run")) {
            *dry_run = true;
        } else if (!strncmp(argv[i], "--", 2) || n_pos == max_pos) {
            fprintf(stderr, "Invalid argument: %s\n", argv[i]);
            return -1;
        } else {
            pos_out[n_pos++] = argv[i];
        }
        if (mtp_steps < 0) return -1;
    }
    *mtp_model_out = mtp_model;
    *mtp_steps_out = mtp_steps;
    return n_pos;
}

static int cmd_run(int argc, char **argv, const gzla_tp_config_t *cfg, gzla_tp_t **tp) {
    const char *pos[8] = {0};
    const char *mtp_path = NULL;
    uint32_t mtp_steps = 3u;
    bool dry_run = false;
    int n_pos = parse_flags(argc, argv, 2, pos, 5, &mtp_path, &mtp_steps, &dry_run);
    if (n_pos < (dry_run ? 1 : 2)) {
        fprintf(stderr, "Usage: %s run <model.gguf> <prompt|@t1,t2,...> [n_predict] [kernel_dir] [max_ctx] [--mtp-model <path>] [--mtp-steps <K>]\n", argv[0]);
        return 1;
    }
    const char *gguf_path = pos[0];
    const char *prompt    = pos[1];
    int n_predict         = (n_pos >= 3) ? positive_int(pos[2]) : 32;
    const char *kdir      = (n_pos >= 4) ? pos[3] : "build/kernels";
    int ctx = (n_pos >= 5) ? positive_int(pos[4]) : 8192;
    if (getenv("GZLA_MAX_CTX")) ctx = positive_int(getenv("GZLA_MAX_CTX"));
    if (ctx < 0 || n_predict < 0) return 1;
    uint32_t max_ctx = (uint32_t)ctx;
    if (max_ctx < 2048u) max_ctx = 2048u;

    if (dry_run) return (cfg->world_size == 2 ? gzla_qwen4_dry_run_tp(gguf_path, max_ctx) :
                         gzla_qwen4_dry_run(gguf_path, mtp_path, max_ctx)) != 0;
    gzla_qwen4_t model;
    if (open_tp(tp, cfg)) return 1;
    if (gzla_qwen4_load_tp(&model, gguf_path, kdir, max_ctx, mtp_path, mtp_steps, *tp) != 0) {
        fprintf(stderr, "[qwen4] failed to load %s\n", gguf_path);
        return 1;
    }

    int32_t *tokens = malloc((size_t)max_ctx * sizeof(*tokens));
    if (!tokens) { gzla_qwen4_free(&model); return 1; }
    int n_prompt = 0;
    if (strncmp(prompt, "@file:", 6) == 0) {
        FILE *fp = fopen(prompt + 6, "rb");
        if (!fp) { perror("fopen prompt"); free(tokens); gzla_qwen4_free(&model); return 1; }
        long flen;
        if (fseek(fp, 0, SEEK_END) || (flen = ftell(fp)) < 0 ||
            (uintmax_t)flen >= SIZE_MAX || fseek(fp, 0, SEEK_SET)) {
            fprintf(stderr, "[qwen4] invalid prompt file length\n");
            fclose(fp); free(tokens); gzla_qwen4_free(&model); return 1;
        }
        char *fbuf = (char *)malloc((size_t)flen + 1);
        if (!fbuf) { fclose(fp); free(tokens); gzla_qwen4_free(&model); return 1; }
        size_t nr = fread(fbuf, 1, (size_t)flen, fp);
        fclose(fp);
        if (nr != (size_t)flen || memchr(fbuf, 0, nr)) {
            fprintf(stderr, "[qwen4] incomplete or invalid prompt file\n");
            free(fbuf); free(tokens); gzla_qwen4_free(&model); return 1;
        }
        fbuf[nr] = '\0';
        n_prompt = gzla_gguf_encode_simple(&model.gguf, fbuf, tokens, (int)max_ctx);
        free(fbuf);
    } else if (prompt[0] == '@') {
        const char *p = prompt + 1;
        while (*p) {
            char *end;
            errno = 0;
            long token = strtol(p, &end, 10);
            if (errno || end == p || token < 0 || token >= model.hp.vocab_size ||
                (*end && (*end != ',' || !end[1])) || n_prompt >= (int)max_ctx) {
                fprintf(stderr, "[qwen4] invalid token list at index %d\n", n_prompt);
                free(tokens); gzla_qwen4_free(&model); return 1;
            }
            tokens[n_prompt++] = (int32_t)token;
            p = *end ? end + 1 : end;
        }
    } else {
        n_prompt = gzla_gguf_encode_simple(&model.gguf, prompt, tokens, (int)max_ctx);
    }
    if (n_prompt <= 0 || (uint32_t)n_prompt > max_ctx) {
        if (n_prompt == -ENOSPC) fprintf(stderr, "[qwen4] prompt exceeds max_ctx\n");
        else fprintf(stderr, "[qwen4] empty or invalid prompt\n");
        free(tokens);
        gzla_qwen4_free(&model);
        return 1;
    }
    printf("[qwen4] prompt (%d tokens):", n_prompt);
    for (int i = 0; i < n_prompt && i < 24; i++) printf(" %d", tokens[i]);
    if (n_prompt > 24) printf(" ...");
    printf("\n");

    double t_pf0 = now_sec();
    int avail = (int)max_ctx - n_prompt;
    if (n_predict > avail) n_predict = avail;
    const float *logits = NULL;
    int rc = gzla_qwen4_prefill(&model, tokens, (uint32_t)n_prompt, n_predict > 0, &logits);
    free(tokens);
    if (rc || (n_predict && !logits)) {
        gzla_qwen4_free(&model);
        return 1;
    }
    double t_pf = now_sec() - t_pf0;
    printf("[qwen4] prefill %d tokens in %.3fs (%.1f tok/s)\n", n_prompt, t_pf, n_prompt / t_pf);
    if (!n_predict) {
        printf("[qwen4] prompt fills context, no tokens generated\n");
        gzla_qwen4_free(&model);
        return model.kfd.faulted ? 1 : 0;
    }

    int32_t next_tok = argmax_top5(logits, model.hp.vocab_size, &model.gguf, true);
    if (next_tok < 0) {
        gzla_kfd_fault(&model.kfd, -EIO);
        gzla_qwen4_free(&model);
        return 1;
    }
    printf("=== OUTPUT ===\n");
    if (write_token(&model.gguf, next_tok, false) || fflush(stdout)) {
        gzla_qwen4_free(&model);
        return 1;
    }

    double t_dec0 = now_sec();
    int gen = 1;
    int32_t spec_buf[Q4_MTP_MAX_DRAFT + 1];
    int spec_pos = 0, spec_len = 0;
    for (int step = 1; step < n_predict; step++) {
        if (next_tok == model.hp.eos_token_id) break;
        if (model.mtp.loaded) {
            if (spec_pos < spec_len) {
                next_tok = spec_buf[spec_pos++];
            } else {
                spec_len = gzla_qwen4_mtp_step(&model, next_tok, spec_buf, NULL);
                spec_pos = 0;
                next_tok = (spec_len > 0) ? spec_buf[spec_pos++] : -1;
            }
        } else {
            next_tok = gzla_qwen4_forward_argmax(&model, next_tok);
        }
        if (next_tok < 0 || (uint32_t)next_tok >= model.hp.vocab_size || model.kfd.faulted) {
            fprintf(stderr, "[qwen4] inference failed at decode step %d\n", step);
            gzla_qwen4_free(&model);
            return 1;
        }
        if (write_token(&model.gguf, next_tok, false) || fflush(stdout)) {
            gzla_qwen4_free(&model);
            return 1;
        }
        gen++;
    }
    double t_dec = now_sec() - t_dec0;
    printf("\n=== END (%d decode tokens in %.3fs -> %.2f tok/s) ===\n",
           gen - 1, t_dec, (gen > 1 && t_dec > 0.0) ? ((gen - 1) / t_dec) : 0.0);
    if (model.mtp.loaded && model.mtp.stats.total_steps > 0) {
        gzla_mtp_print_stats(&model.mtp.stats);
    }

    gzla_qwen4_free(&model);
    return model.kfd.faulted ? 1 : 0;
}

int main(int argc, char **argv) {
    const char *cmd = (argc >= 2) ? argv[1] : "info";
    const char *kdir = (argc >= 3) ? argv[2] : "build/kernels";

    if (strcmp(cmd, "--dry-run") == 0) {
        const char *pos[2], *mtp_path;
        uint32_t steps;
        bool dry_run = true;
        int n = parse_flags(argc, argv, 2, pos, 2, &mtp_path, &steps, &dry_run);
        if (n < 1) { usage(argv[0]); return 1; }
        int ctx = n == 2 ? positive_int(pos[1]) : 262144;
        if (getenv("GZLA_MAX_CTX")) ctx = positive_int(getenv("GZLA_MAX_CTX"));
        return ctx < 0 || gzla_qwen4_dry_run(pos[0], mtp_path, (uint32_t)ctx) != 0;
    }
    if (strcmp(cmd, "mtp-inspect") == 0) {
        if (argc < 3) {
            fprintf(stderr, "Usage: %s mtp-inspect <mtp.gguf>\n", argv[0]);
            return 1;
        }
        gzla_mtp_info_t info;
        return (gzla_mtp_inspect_gguf(argv[2], &info, true) == 0) ? 0 : 1;
    }
    gzla_tp_config_t cfg = GZLA_TP_DEFAULTS;
    gzla_tp_t *tp = NULL;
    if (!strcmp(cmd, "run") || !strcmp(cmd, "serve") || !strcmp(cmd, "worker") || !strcmp(cmd, "rdma-bench")) {
        int rc = parse_tp(&argc, argv, &cfg);
        if (rc) {
            fprintf(stderr, "[tp] %s\n", rc == -ENOTSUP ? "RDMA requires a build with libibverbs" :
                    "invalid TP configuration (expected world size 2, rank 0|1, peer ip:port or local mode)");
            return 1;
        }
    }
    if (!strcmp(cmd, "rdma-bench")) return cmd_rdma_bench(argc, argv, &cfg);
    if (!strcmp(cmd, "worker")) return cmd_worker(argc, argv, &cfg);
    if (strcmp(cmd, "run") == 0) {
        int status = cmd_run(argc, argv, &cfg, &tp);
        return coordinator_done(tp, status);
    }
    if (strcmp(cmd, "serve") == 0) {
        const char *pos[8] = {0};
        const char *mtp_path = NULL;
        uint32_t mtp_steps = 3u;
        bool dry_run = false;
        int n_pos = parse_flags(argc, argv, 2, pos, 5, &mtp_path, &mtp_steps, &dry_run);
        if (n_pos < 1) {
            fprintf(stderr, "Usage: %s serve <model.gguf> [port=8080] [host=127.0.0.1] [kernel_dir=build/kernels] [max_ctx=262144] [--mtp-model <path>] [--mtp-steps <K>]\n", argv[0]);
            return 1;
        }
        const char *gguf_path = pos[0];
        int port              = (n_pos >= 2) ? positive_int(pos[1]) : 8080;
        const char *host      = (n_pos >= 3) ? pos[2] : "127.0.0.1";
        const char *skdir     = (n_pos >= 4) ? pos[3] : "build/kernels";
        int ctx = (n_pos >= 5) ? positive_int(pos[4]) : 262144;
        if (getenv("GZLA_MAX_CTX")) ctx = positive_int(getenv("GZLA_MAX_CTX"));
        struct in_addr bind_addr;
        if (ctx < 0 || port < 1 || port > 65535 || inet_pton(AF_INET, host, &bind_addr) != 1) {
            fprintf(stderr, "[serve] invalid IPv4 bind address, port or context length\n");
            return 1;
        }
        uint32_t max_ctx = (uint32_t)ctx;
        if (max_ctx < 2048u) max_ctx = 2048u;
        const char *base      = strrchr(gguf_path, '/');
        const char *model_id  = base ? (base + 1) : gguf_path;

        if (dry_run) return (cfg.world_size == 2 ? gzla_qwen4_dry_run_tp(gguf_path, max_ctx) :
                             gzla_qwen4_dry_run(gguf_path, mtp_path, max_ctx)) != 0;
        gzla_qwen4_t model;
        if (open_tp(&tp, &cfg)) return 1;
        if (gzla_qwen4_load_tp(&model, gguf_path, skdir, max_ctx, mtp_path, mtp_steps, tp) != 0) {
            fprintf(stderr, "[serve] failed to load %s\n", gguf_path);
            return coordinator_done(tp, 1);
        }
        int rc = gzla_server_run(&model, model_id, host, port);
        gzla_qwen4_free(&model);
        return coordinator_done(tp, rc == 0 && !model.kfd.faulted ? 0 : 1);
    }

    if (!strcmp(cmd, "trap-canary")) {
        if (argc < 3 || argc > 4) { usage(argv[0]); return 1; }
        uint32_t mask;
        if (!strcmp(argv[2], "control")) mask = 1u;
        else if (!strcmp(argv[2], "active")) mask = UINT32_MAX;
        else if (!strcmp(argv[2], "inactive")) mask = UINT32_MAX - 1u;
        else if (!strcmp(argv[2], "empty")) mask = 0;
        else { usage(argv[0]); return 1; }
        int rc = gzla_engine_trap_canary(argc == 4 ? argv[3] : "build/kernels", mask);
        printf("[%s] trap-canary %s\n", rc ? "FAIL" : "PASS", argv[2]);
        return rc != 0;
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
        return rc == 0 && !eng.kfd.faulted ? 0 : 1;
    }

    usage(argv[0]);
    return 1;
}
