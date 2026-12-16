/*
 * DeepSeek-V4.1-Flash-1214 decode engine on gfx1151 via bare-metal /dev/kfd.
 *
 * Every weight is uploaded once, in its native GGML blocks, as a compact copy
 * of this rank's slice (TP plan in ds41_model.c). Per token the host writes
 * the embedding, the Engram rows (rank 0 gathers them from the host-mmap'd
 * per_layer_token_embd and broadcasts them), and three RoPE tables; all math
 * runs in kernels/ds41_ops.cl. With TP=2 each layer ends its attention and
 * its FFN with one 5120-float allreduce over the E810 RoCEv2 link.
 */
#define _GNU_SOURCE
#include "ds41.h"

#include <errno.h>
#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "../kernels/ds41_abi.h"
#include "../kernels/ds41_math.h"

#define DS41_TIMEOUT_US 60000000ull

const char *const ds41_kernel_names[DS41_K_COUNT] = {
    "gemv_f32", "gemv_bf16", "gemv_q8_0", "gemv_q2_k", "gemv_q5_k", "gemv_q6_k", "gemv_iq2_xxs",
    "gemv_iq2_xs", "gemv_iq2_s", "gemv_iq3_xxs", "gemv_iq1_s",
    "rmsnorm", "hc_mix_dot", "hc_finish", "hc_pre_norm", "hc_post", "hc_init", "engram_apply", "rope",
    "attn_decode", "comp_reduce", "idx_score", "cand_blocks", "topk_select", "router_topk", "swiglu",
    "sum_slots", "argmax", "check_finite",
};

#define G sizeof(ds41_gemv_t)
const uint32_t ds41_kernel_args[DS41_K_COUNT] = {
    G, G, G, G, G, G, G, G, G, G, G,
    sizeof(ds41_norm_t), sizeof(ds41_hcmix_t), sizeof(ds41_hcfin_t), sizeof(ds41_hcpre_t),
    sizeof(ds41_hcpost_t), sizeof(ds41_hcinit_t), sizeof(ds41_engram_t), sizeof(ds41_rope_t),
    sizeof(ds41_attn_t), sizeof(ds41_comp_t), sizeof(ds41_idx_t), sizeof(ds41_cand_t), sizeof(ds41_topk_t),
    sizeof(ds41_router_t), sizeof(ds41_swiglu_t), sizeof(ds41_sum_t), sizeof(ds41_argmax_t),
    sizeof(ds41_check_t),
};
#undef G

_Static_assert(sizeof(ds41_gemv_t) % 8 == 0 && sizeof(ds41_attn_t) % 8 == 0 && sizeof(ds41_idx_t) % 8 == 0 &&
               sizeof(ds41_router_t) % 8 == 0 && sizeof(ds41_rope_t) % 8 == 0, "kernarg blocks are 8-byte sized");

int ds41_gemv_kernel(uint32_t type) {
    switch (type) {
        case GQ_F32: return DS41_K_GEMV_F32;
        case GQ_BF16: return DS41_K_GEMV_BF16;
        case GQ_Q8_0: return DS41_K_GEMV_Q8_0;
        case GQ_Q2_K: return DS41_K_GEMV_Q2_K;
        case GQ_Q5_K: return DS41_K_GEMV_Q5_K;
        case GQ_Q6_K: return DS41_K_GEMV_Q6_K;
        case GQ_IQ2_XXS: return DS41_K_GEMV_IQ2_XXS;
        case GQ_IQ2_XS: return DS41_K_GEMV_IQ2_XS;
        case GQ_IQ2_S: return DS41_K_GEMV_IQ2_S;
        case GQ_IQ3_XXS: return DS41_K_GEMV_IQ3_XXS;
        case GQ_IQ1_S: return DS41_K_GEMV_IQ1_S;
        default: return -1;
    }
}

#define LAYER_TENSORS(X) X(attn_norm) X(sinks) X(q_a) X(q_a_norm) X(q_b) X(kv) X(kv_norm) X(o_a) X(o_b) \
    X(hc_attn_fn) X(hc_attn_base) X(hc_attn_scale) X(hc_ffn_fn) X(hc_ffn_base) X(hc_ffn_scale)              \
    X(comp_kv) X(comp_gate) X(comp_norm) X(idx_k) X(idx_k_norm) X(idx_q_b) X(idx_proj)                       \
    X(engram_kv) X(engram_gate) X(ffn_norm) X(gate_inp) X(exp_bias) X(gate_exps) X(up_exps) X(down_exps)    \
    X(gate_sh) X(up_sh) X(down_sh)

static size_t align256(size_t n) { return (n + 255) & ~(size_t)255; }

static size_t wv_bytes(const ds41_wv_t *w) {
    return w->data ? (size_t)w->n_mat * w->M * gq_row_bytes(w->type, w->K) : 0;
}

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + ts.tv_nsec * 1e-9;
}

/* Compact copy of a host view at dst (GPU address va). */
static void upload(ds41_gw_t *g, const ds41_wv_t *w, uint8_t *dst, uint64_t va) {
    memset(g, 0, sizeof(*g));
    if (!w->data) return;
    const size_t lrb = gq_row_bytes(w->type, w->K);
    g->va = va;
    g->type = w->type;
    g->K = w->K;
    g->M = w->M;
    g->n_mat = w->n_mat;
    g->row_bytes = lrb;
    g->mat_bytes = lrb * w->M;
    for (uint32_t e = 0; e < w->n_mat; ++e) {
        const uint8_t *src = w->data + (uint64_t)e * w->mat_bytes;
        uint8_t *d = dst + (uint64_t)e * g->mat_bytes;
        if (lrb == w->row_bytes) memcpy(d, src, g->mat_bytes);
        else
            for (uint32_t r = 0; r < w->M; ++r) memcpy(d + (uint64_t)r * lrb, src + (uint64_t)r * w->row_bytes, lrb);
    }
}

/* ---- dispatch helpers ------------------------------------------------------ */

static int launch(ds41_t *m, int kid, uint32_t groups_x, uint32_t groups_y, const void *args, size_t size, bool sync) {
    if (!groups_x || !groups_y) return 0;
    if (sync)
        return gzla_kfd_dispatch_sync(&m->kfd, &m->k[kid], groups_x * DS41_WG, groups_y, 1, DS41_WG, 1, 1, args, size,
                                      DS41_TIMEOUT_US);
    return gzla_kfd_dispatch_async(&m->kfd, &m->k[kid], groups_x * DS41_WG, groups_y, 1, DS41_WG, 1, 1, args, size,
                                   NULL);
}

#define RUN(kid, gx, gy, a, sync) do { if ((rc = launch(m, kid, gx, gy, &(a), sizeof(a), sync))) return rc; } while (0)
#define CEIL(n, d) (((n) + (d) - 1) / (d))

typedef struct {
    uint64_t ids, scale;
    uint32_t slots, x_stride, y_stride, grp_rows, grp_stride, M;
    bool sync;
} gv_t;

static int gemv(ds41_t *m, const ds41_gw_t *w, uint64_t x, uint64_t y, gv_t o) {
    int kid = ds41_gemv_kernel(w->type);
    if (kid < 0 || !w->va) return -EINVAL;
    const uint32_t M = o.M ? o.M : w->M;
    ds41_gemv_t a = {
        .w = w->va, .x = x, .y = y, .tab = m->tab.gpu_va, .ids = o.ids, .scale = o.scale,
        .mat_bytes = w->mat_bytes, .row_bytes = w->row_bytes, .M = M, .K = w->K,
        .x_stride = o.x_stride, .y_stride = o.y_stride, .x_group_rows = o.grp_rows, .x_group_stride = o.grp_stride,
        .e0 = m->sh.e0, .n_e = m->sh.n_e,
    };
    return launch(m, kid, CEIL(M, 8u), o.slots ? o.slots : 1, &a, sizeof(a), o.sync);
}
#define GEMV(w, x, y, ...) do { if ((rc = gemv(m, w, x, y, (gv_t){ __VA_ARGS__ }))) return rc; } while (0)

static int norm(ds41_t *m, uint64_t x, uint64_t w, uint64_t y, uint32_t n) {
    ds41_norm_t a = { .x = x, .w = w, .y = y, .n = n, .eps = m->hp.rms_eps };
    return launch(m, DS41_K_RMSNORM, 1, 1, &a, sizeof(a), false);
}

static int rope(ds41_t *m, uint64_t x, uint64_t cs, uint32_t heads, uint32_t stride, uint32_t offset, bool inverse) {
    const uint32_t pairs = m->hp.n_rot / 2;
    ds41_rope_t a = { .x = x, .cs = cs, .n_heads = heads, .head_stride = stride, .offset = offset,
                      .n_pairs = pairs, .inverse = inverse };
    return launch(m, DS41_K_ROPE, CEIL(heads * pairs, DS41_WG), 1, &a, sizeof(a), false);
}

static uint64_t io_va(const ds41_t *m, size_t off) { return m->io.gpu_va + off; }
static void *io_ptr(const ds41_t *m, size_t off) { return (uint8_t *)m->io.ptr + off; }

/* Sum this rank's partial (already drained by a synchronous dispatch). */
static int tp_reduce(ds41_t *m) {
    if (!m->tp) return 0;
    float *p = io_ptr(m, m->o_partial);
    gzla_kfd_flush_cpu_cache(p, m->hp.n_embd * sizeof(float));
    int rc = gzla_tp_allreduce_f32(m->tp, p, m->hp.n_embd);
    gzla_kfd_flush_cpu_cache(p, m->hp.n_embd * sizeof(float));
    gzla_kfd_mark_cpu_write(&m->kfd);
    return rc;
}

/* ---- loading ------------------------------------------------------------------ */

static int check_limits(const ds41_hparams_t *hp) {
    if (hp->n_swa + hp->idx_topk > DS41_ATTN_MAX_KEYS || hp->idx_heads * hp->idx_dim > DS41_IDX_MAX_Q ||
        hp->idx_heads > DS41_IDX_MAX_HEADS || hp->n_expert > DS41_ROUTER_MAX_E ||
        hp->n_expert_used > DS41_MAX_TOPK_DEV) {
        fprintf(stderr, "[ds41] geometry exceeds kernel limits (keys %u, indexer %u x %u, experts %u/%u)\n",
                hp->n_swa + hp->idx_topk, hp->idx_heads, hp->idx_dim, hp->n_expert_used, hp->n_expert);
        return -EINVAL;
    }
    return 0;
}

static size_t layer_state_floats(const ds41_hparams_t *hp, uint32_t il, uint32_t max_ctx) {
    size_t n = align256((size_t)hp->n_swa * hp->head_dim * 4) / 4;
    if (hp->ratio[il] && hp->kv_src[il] == (int32_t)il) {
        const uint32_t r = hp->ratio[il];
        n += 2 * align256((size_t)r * hp->head_dim * 4) / 4;
        n += align256((size_t)(max_ctx / r + 1) * (hp->head_dim + hp->idx_dim) * 4) / 4;
    }
    if (hp->ratio[il] && hp->topk_src[il] == (int32_t)il) n += align256((size_t)hp->idx_topk * 4) / 4;
    return n;
}

static size_t layer_weight_bytes(const ds41_layer_wv_t *w) {
    size_t n = 0;
#define SUM(f) n += align256(wv_bytes(&w->f));
    LAYER_TENSORS(SUM)
#undef SUM
    return n;
}

int ds41_dry_run(const char *path, uint32_t max_ctx, int world) {
    gzla_gguf_t g;
    ds41_hparams_t hp;
    int rc = -EINVAL;
    if (gzla_gguf_open_ex(path, &g, world == 2)) return -EINVAL;
    if ((rc = ds41_hparams_load(&hp, &g, true))) goto out_g;
    if ((rc = check_limits(&hp))) goto out_h;
    for (int rank = 0; rank < world; ++rank) {
        ds41_shard_t sh;
        ds41_weights_t *w = calloc(1, sizeof(*w));
        if (!w) { rc = -ENOMEM; goto out_h; }
        if ((rc = ds41_shard_plan(&sh, &hp, &g, rank, world)) ||
            (rank == 0 && g.n_missing && hp.n_engram && !gzla_gguf_find(&g, "per_layer_token_embd.weight"))) {
            fprintf(stderr, "[ds41] rank %d: shard plan failed\n", rank);
            free(w);
            rc = rc ? rc : -ENOENT;
            goto out_h;
        }
        if ((rc = ds41_weights_bind(w, &hp, &sh, &g))) { free(w); goto out_h; }
        size_t weights = 0, state = 0;
        for (uint32_t il = 0; il < hp.n_layer; ++il) {
            weights += layer_weight_bytes(&w->l[il]);
            state += layer_state_floats(&hp, il, max_ctx) * 4;
        }
        weights += align256(wv_bytes(&w->output)) + align256(wv_bytes(&w->out_norm));
        printf("rank %d/%d: heads [%u,%u) groups [%u,%u) experts [%u,%u) shexp [%u,%u) | GTT weights %.2f GiB, "
               "KV state %.2f MiB (ctx %u)%s\n", rank, world, sh.head0, sh.head0 + sh.n_head, sh.group0,
               sh.group0 + sh.n_group, sh.e0, sh.e0 + sh.n_e, sh.sh0[0], sh.sh1[0], weights / 1073741824.0,
               state / 1048576.0, max_ctx, rank == 0 && hp.n_engram ? " | Engram table: host mmap" : "");
        free(w);
    }
    rc = 0;
out_h:
    ds41_hparams_free(&hp);
out_g:
    gzla_gguf_close(&g);
    return rc;
}

void ds41_free(ds41_t *m) {
    if (!m) return;
    if (m->kfd_open) {
        gzla_kfd_destroy_queue(&m->kfd);
        for (uint32_t il = 0; il < DS41_MAX_LAYERS; ++il)
            if (m->L[il].arena.ptr) gzla_kfd_free(&m->kfd, &m->L[il].arena);
        if (m->glob.ptr) gzla_kfd_free(&m->kfd, &m->glob);
        if (m->state.ptr) gzla_kfd_free(&m->kfd, &m->state);
        if (m->act.ptr) gzla_kfd_free(&m->kfd, &m->act);
        if (m->io.ptr) gzla_kfd_free(&m->kfd, &m->io);
        if (m->tab.ptr) gzla_kfd_free(&m->kfd, &m->tab);
        gzla_hsaco_unload(&m->kfd, &m->mod);
        gzla_kfd_close(&m->kfd);
    }
    free(m->hist);
    free(m->engram);
    if (m->hp_loaded) ds41_hparams_free(&m->hp);
    if (m->gguf_open) gzla_gguf_close(&m->gguf);
    memset(m, 0, sizeof(*m));
}

static int load_kernels(gzla_kfd_t *kfd, const char *kernel_dir, gzla_hsaco_t *mod, gzla_kernel_t *k) {
    char path[1024];
    snprintf(path, sizeof(path), "%s/ds41_ops.hsaco", kernel_dir);
    if (gzla_hsaco_load(kfd, path, mod)) {
        fprintf(stderr, "[ds41] cannot load %s (run make kernels)\n", path);
        return -ENOENT;
    }
    for (int i = 0; i < DS41_K_COUNT; ++i) {
        if (gzla_hsaco_get_kernel(mod, ds41_kernel_names[i], &k[i]) || k[i].kernarg_size != ds41_kernel_args[i] ||
            k[i].private_segment_size) {
            fprintf(stderr, "[ds41] kernel %s missing or ABI mismatch (kernarg %u, host %u)\n", ds41_kernel_names[i],
                    k[i].kernarg_size, ds41_kernel_args[i]);
            return -EINVAL;
        }
    }
    return 0;
}

static int upload_tables(gzla_kfd_t *kfd, gzla_kfd_buf_t *tab) {
    if (gzla_kfd_alloc(kfd, align256(GQ_TAB_BYTES), false, false, tab)) return -ENOMEM;
    memcpy(tab->ptr, gq_tables(), GQ_TAB_BYTES);
    gzla_kfd_flush_cpu_cache(tab->ptr, GQ_TAB_BYTES);
    return 0;
}

int ds41_load(ds41_t *m, const char *path, const char *kernel_dir, uint32_t max_ctx, gzla_tp_t *tp) {
    memset(m, 0, sizeof(*m));
    int rc;
    const int rank = gzla_tp_rank(tp), world = tp ? 2 : 1;
    const double t0 = now_s();
    m->tp = tp;
    m->max_ctx = max_ctx;
    if (!max_ctx) return -EINVAL;
    if (gzla_gguf_open_ex(path, &m->gguf, rank == 1)) return -EINVAL;
    m->gguf_open = true;
    if ((rc = ds41_hparams_load(&m->hp, &m->gguf, rank == 0))) goto fail;
    m->hp_loaded = true;
    const ds41_hparams_t *hp = &m->hp;
    if ((rc = check_limits(hp)) || (rc = ds41_shard_plan(&m->sh, hp, &m->gguf, rank, world)) ||
        (rc = ds41_weights_bind(&m->wv, hp, &m->sh, &m->gguf)))
        goto fail;
    if (tp && (rc = gzla_tp_agree(tp, ds41_geometry_tag(hp, &m->gguf, max_ctx)))) {
        fprintf(stderr, "[ds41] TP peers disagree on model geometry or context (%d)\n", rc);
        goto fail;
    }
    if (!(m->hist = calloc(max_ctx, sizeof(int32_t)))) { rc = -ENOMEM; goto fail; }
    if (gzla_kfd_open(&m->kfd)) { rc = -ENODEV; goto fail; }
    m->kfd_open = true;
    if ((rc = load_kernels(&m->kfd, kernel_dir, &m->mod, m->k)) || (rc = upload_tables(&m->kfd, &m->tab))) goto fail;

    /* weights: one arena per layer */
    size_t total = 0;
    for (uint32_t il = 0; il < hp->n_layer; ++il) {
        const ds41_layer_wv_t *w = &m->wv.l[il];
        ds41_glayer_t *L = &m->L[il];
        const size_t bytes = layer_weight_bytes(w);
        if (gzla_kfd_alloc(&m->kfd, bytes, false, false, &L->arena)) { rc = -ENOMEM; goto fail; }
        size_t off = 0;
#define UP(f) upload(&L->f, &w->f, (uint8_t *)L->arena.ptr + off, L->arena.gpu_va + off); off += align256(wv_bytes(&w->f));
        LAYER_TENSORS(UP)
#undef UP
        gzla_kfd_flush_cpu_cache(L->arena.ptr, bytes);
        total += bytes;
        if (rank == 0 || hp->n_layer <= 8)
            fprintf(stderr, "\r[ds41] rank %d: uploaded layer %u/%u (%.2f GiB, %.0f s)", rank, il + 1, hp->n_layer,
                    total / 1073741824.0, now_s() - t0);
    }
    fprintf(stderr, "\n");
    if (rank == 0) {
        const size_t on = align256(wv_bytes(&m->wv.out_norm)), ob = wv_bytes(&m->wv.output);
        if (gzla_kfd_alloc(&m->kfd, on + align256(ob), false, false, &m->glob)) { rc = -ENOMEM; goto fail; }
        upload(&m->out_norm, &m->wv.out_norm, m->glob.ptr, m->glob.gpu_va);
        upload(&m->output, &m->wv.output, (uint8_t *)m->glob.ptr + on, m->glob.gpu_va + on);
        gzla_kfd_flush_cpu_cache(m->glob.ptr, on + ob);
    }

    /* KV state */
    size_t sfloats = 0;
    for (uint32_t il = 0; il < hp->n_layer; ++il) sfloats += layer_state_floats(hp, il, max_ctx);
    if (gzla_kfd_alloc(&m->kfd, sfloats * 4, false, false, &m->state)) { rc = -ENOMEM; goto fail; }
    memset(m->state.ptr, 0, sfloats * 4);
    gzla_kfd_flush_cpu_cache(m->state.ptr, sfloats * 4);
    uint64_t va = m->state.gpu_va;
    const uint32_t HD = hp->head_dim, RW = HD + hp->idx_dim;
    for (uint32_t il = 0; il < hp->n_layer; ++il) {
        ds41_glayer_t *L = &m->L[il];
        L->raw = va;
        va += align256((size_t)hp->n_swa * HD * 4);
        if (hp->ratio[il] && hp->kv_src[il] == (int32_t)il) {
            const uint32_t r = hp->ratio[il];
            L->ring_kv = va;
            va += align256((size_t)r * HD * 4);
            L->ring_sc = va;
            va += align256((size_t)r * HD * 4);
            L->rows = va;
            va += align256((size_t)(max_ctx / r + 1) * RW * 4);
        }
        if (hp->ratio[il] && hp->topk_src[il] == (int32_t)il) {
            L->sel = va;
            va += align256((size_t)hp->idx_topk * 4);
        }
    }

    /* activations */
    const uint32_t D = hp->n_embd, K = hp->n_expert_used, F = hp->n_ff_exp;
    const uint32_t n_blk = hp->cand_src >= 0 ? max_ctx / hp->cand_bs + 2 : 1;
    size_t aoff = 0;
#define ACT(field, bytes) do { m->field = aoff; aoff += align256(bytes); } while (0)
    ACT(a_xhc, 4ull * D * 4);
    ACT(a_cur, D * 4ull);
    ACT(a_qr, hp->q_lora * 4ull);
    ACT(a_q, (size_t)m->sh.n_head * HD * 4);
    ACT(a_att, (size_t)m->sh.n_head * HD * 4);
    ACT(a_oa, (size_t)m->sh.n_group * hp->o_lora * 4);
    ACT(a_mix, DS41_HC_MIX * 4);
    ACT(a_coef_a, DS41_HC_MIX * 4);
    ACT(a_coef_f, DS41_HC_MIX * 4);
    ACT(a_iq, (size_t)hp->idx_heads * hp->idx_dim * 4 + 4);
    ACT(a_iw, hp->idx_heads * 4ull + 4);
    ACT(a_score, (size_t)(max_ctx + 1) * 4);
    ACT(a_bmax, (size_t)n_blk * 4);
    ACT(a_cflag, (size_t)n_blk * 4);
    ACT(a_cand, (size_t)n_blk * 4);
    ACT(a_lg, hp->n_expert * 4ull);
    ACT(a_ids, K * 4ull);
    ACT(a_w, K * 4ull);
    ACT(a_g, (size_t)(K + 1) * F * 4);
    ACT(a_u, (size_t)(K + 1) * F * 4);
    ACT(a_down, (size_t)(K + 1) * D * 4);
    ACT(a_ekv, (size_t)(DS41_HC + 1) * D * 4);
    ACT(a_logits, rank == 0 ? hp->n_vocab * 4ull : 4);
#undef ACT
    if (gzla_kfd_alloc(&m->kfd, aoff, false, false, &m->act)) { rc = -ENOMEM; goto fail; }
    memset(m->act.ptr, 0, aoff);
    gzla_kfd_flush_cpu_cache(m->act.ptr, aoff);
    uint64_t *fields[] = { &m->a_xhc, &m->a_cur, &m->a_qr, &m->a_q, &m->a_att, &m->a_oa, &m->a_mix, &m->a_coef_a,
                           &m->a_coef_f, &m->a_iq, &m->a_iw, &m->a_score, &m->a_bmax, &m->a_cflag, &m->a_cand,
                           &m->a_lg, &m->a_ids, &m->a_w, &m->a_g, &m->a_u, &m->a_down, &m->a_ekv, &m->a_logits };
    for (size_t i = 0; i < sizeof(fields) / sizeof(*fields); ++i) *fields[i] += m->act.gpu_va;

    /* host exchange (uncached) */
    size_t ioff = 0;
#define IO(field, bytes) do { m->field = ioff; ioff += align256(bytes); } while (0)
    IO(o_emb, D * 4ull);
    IO(o_rows, (size_t)ds41_engram_floats(hp) * 4 + 4);
    IO(o_cs_raw, hp->n_rot * 4ull);
    IO(o_cs_comp, hp->n_rot * 4ull);
    IO(o_cs_prev, hp->n_rot * 4ull);
    IO(o_partial, D * 4ull);
    IO(o_argmax, 64);
#undef IO
    if (gzla_kfd_alloc(&m->kfd, ioff, false, true, &m->io)) { rc = -ENOMEM; goto fail; }
    memset(m->io.ptr, 0, ioff);
    gzla_kfd_mark_cpu_write(&m->kfd);
    fprintf(stderr, "[ds41] rank %d/%d ready: %.2f GiB weights, %.1f MiB KV state, ctx %u, %.1f s\n", rank, world,
            total / 1073741824.0, sfloats * 4 / 1048576.0, max_ctx, now_s() - t0);
    return 0;
fail:
    ds41_free(m);
    return rc ? rc : -EINVAL;
}

/* ---- one token on this rank ------------------------------------------------------- */

static void reset_local(ds41_t *m) {
    m->pos = 0;
    m->cand_active = false;
    for (uint32_t il = 0; il < m->hp.n_layer; ++il) m->L[il].n_sel = 0;
}

static int attention(ds41_t *m, uint32_t il) {
    const ds41_hparams_t *hp = &m->hp;
    const ds41_glayer_t *L = &m->L[il];
    const uint32_t HD = hp->head_dim, nope = HD - hp->n_rot, pos = m->pos, ratio = hp->ratio[il];
    const uint32_t nh = m->sh.n_head, RW = HD + hp->idx_dim;
    const uint64_t cs = io_va(m, ratio ? m->o_cs_comp : m->o_cs_raw);
    int rc;

    GEMV(&L->q_a, m->a_cur, m->a_qr, 0);
    if ((rc = norm(m, m->a_qr, L->q_a_norm.va, m->a_qr, hp->q_lora))) return rc;
    GEMV(&L->q_b, m->a_qr, m->a_q, 0);
    if ((rc = rope(m, m->a_q, cs, nh, HD, nope, false))) return rc;
    const uint64_t kv = L->raw + (uint64_t)(pos % hp->n_swa) * HD * 4;
    GEMV(&L->kv, m->a_cur, kv, 0);
    if ((rc = norm(m, kv, L->kv_norm.va, kv, HD)) || (rc = rope(m, kv, cs, 1, HD, nope, false))) return rc;

    uint64_t rows = 0, sel = 0;
    uint32_t n_sel = 0;
    if (ratio) {
        const int32_t src = hp->kv_src[il], tsrc = hp->topk_src[il];
        if (src == (int32_t)il) {
            const uint32_t slot = pos % ratio;
            GEMV(&L->comp_kv, m->a_cur, L->ring_kv + (uint64_t)slot * HD * 4, 0);
            if (ratio > 1) GEMV(&L->comp_gate, m->a_cur, L->ring_sc + (uint64_t)slot * HD * 4, 0);
            if ((pos + 1) % ratio == 0) {
                const uint64_t row = L->rows + (uint64_t)(pos / ratio) * RW * 4, ik = row + (uint64_t)HD * 4;
                const uint64_t cs_row = io_va(m, ratio == 1 ? m->o_cs_comp : m->o_cs_prev);
                ds41_comp_t c = { .kv = L->ring_kv, .sc = L->ring_sc, .out = row, .r = ratio, .hd = HD };
                RUN(DS41_K_COMP_REDUCE, CEIL(HD, DS41_WG), 1, c, false);
                if ((rc = norm(m, row, L->comp_norm.va, row, HD))) return rc;
                GEMV(&L->idx_k, row, ik, 0);
                if ((rc = norm(m, ik, L->idx_k_norm.va, ik, hp->idx_dim)) ||
                    (rc = rope(m, ik, cs_row, 1, hp->idx_dim, hp->idx_dim - hp->n_rot, false)) ||
                    (rc = rope(m, row, cs_row, 1, HD, nope, false)))
                    return rc;
            }
        }
        const uint32_t n_vis = (pos + 1) / ratio;
        rows = m->L[src].rows;
        if (n_vis) {
            if (tsrc == (int32_t)il) {
                GEMV(&L->idx_q_b, m->a_qr, m->a_iq, 0);
                if ((rc = rope(m, m->a_iq, io_va(m, m->o_cs_comp), hp->idx_heads, hp->idx_dim,
                               hp->idx_dim - hp->n_rot, false)))
                    return rc;
                GEMV(&L->idx_proj, m->a_cur, m->a_iw, 0);
                const bool consumer = hp->cand_src >= 0 && hp->cand_src < (int32_t)il && m->cand_active;
                ds41_idx_t ix = { .iq = m->a_iq, .iw = m->a_iw, .rows = rows, .score = m->a_score, .flags = m->a_cflag,
                                  .n_vis = n_vis, .n_heads = hp->idx_heads, .dim = hp->idx_dim, .ik_off = HD,
                                  .rw = RW, .bs = hp->cand_bs ? hp->cand_bs : 1, .use_flags = consumer,
                                  .iw_scale = 1.0f / sqrtf((float)(hp->idx_dim * hp->idx_heads)) };
                RUN(DS41_K_IDX_SCORE, CEIL(n_vis, DS41_IDX_KEYS_PER_WG), 1, ix, false);
                if (hp->cand_src == (int32_t)il) {
                    const uint32_t n_blk = CEIL(n_vis, hp->cand_bs);
                    ds41_cand_t cb = { .score = m->a_score, .bmax = m->a_bmax, .n_vis = n_vis, .bs = hp->cand_bs };
                    RUN(DS41_K_CAND_BLOCKS, CEIL(n_blk, DS41_WG), 1, cb, false);
                    ds41_topk_t tb = { .score = m->a_bmax, .out = m->a_cand, .flags = m->a_cflag, .n = n_blk,
                                       .k = hp->cand_topk };
                    RUN(DS41_K_TOPK, 1, 1, tb, false);
                    m->cand_active = true;
                }
                ds41_topk_t tk = { .score = m->a_score, .out = L->sel, .n = n_vis, .k = hp->idx_topk };
                RUN(DS41_K_TOPK, 1, 1, tk, false);
                m->L[il].n_sel = n_vis < hp->idx_topk ? n_vis : hp->idx_topk;
            }
            sel = m->L[tsrc].sel;
            n_sel = m->L[tsrc].n_sel;
        }
    }

    const uint32_t n_raw = pos + 1 < hp->n_swa ? pos + 1 : hp->n_swa;
    ds41_attn_t at = { .q = m->a_q, .raw = L->raw, .rows = rows, .sel = sel, .out = m->a_att, .sinks = L->sinks.va,
                       .head0 = m->sh.head0, .hd = HD, .n_swa = hp->n_swa, .n_raw = n_raw, .first = pos + 1 - n_raw,
                       .n_sel = n_sel, .rw = RW, .kq_scale = 1.0f / sqrtf((float)HD) };
    RUN(DS41_K_ATTN, nh, 1, at, false);
    if ((rc = rope(m, m->a_att, cs, nh, HD, nope, true))) return rc;
    const uint32_t hpg = hp->n_head / hp->o_groups;
    GEMV(&L->o_a, m->a_att, m->a_oa, .grp_rows = hp->o_lora, .grp_stride = hpg * HD);
    GEMV(&L->o_b, m->a_oa, io_va(m, m->o_partial), .sync = m->tp != NULL);
    return tp_reduce(m);
}

static int ffn(ds41_t *m, uint32_t il) {
    const ds41_hparams_t *hp = &m->hp;
    const ds41_glayer_t *L = &m->L[il];
    const uint32_t D = hp->n_embd, K = hp->n_expert_used, F = hp->n_ff_exp, Fs = L->gate_sh.M;
    int rc;
    GEMV(&L->gate_inp, m->a_cur, m->a_lg, 0);
    ds41_router_t ro = { .logits = m->a_lg, .bias = L->exp_bias.va, .ids = m->a_ids, .w = m->a_w,
                         .n_expert = hp->n_expert, .k = K, .gating = hp->gating, .norm = hp->w_norm,
                         .scale = hp->w_scale };
    RUN(DS41_K_ROUTER, 1, 1, ro, false);
    GEMV(&L->gate_exps, m->a_cur, m->a_g, .ids = m->a_ids, .slots = K, .y_stride = F);
    GEMV(&L->up_exps, m->a_cur, m->a_u, .ids = m->a_ids, .slots = K, .y_stride = F);
    const uint64_t gs = m->a_g + (uint64_t)K * F * 4, us = m->a_u + (uint64_t)K * F * 4;
    GEMV(&L->gate_sh, m->a_cur, gs, 0);
    GEMV(&L->up_sh, m->a_cur, us, 0);
    ds41_swiglu_t se = { .g = m->a_g, .u = m->a_u, .out = m->a_g, .n = K * F, .clamp = hp->clamp_exp[il] };
    RUN(DS41_K_SWIGLU, CEIL(K * F, DS41_WG), 1, se, false);
    ds41_swiglu_t ss = { .g = gs, .u = us, .out = gs, .n = Fs, .clamp = hp->clamp_shexp[il] };
    RUN(DS41_K_SWIGLU, CEIL(Fs, DS41_WG), 1, ss, false);
    GEMV(&L->down_exps, m->a_g, m->a_down, .ids = m->a_ids, .scale = m->a_w, .slots = K, .x_stride = F, .y_stride = D);
    GEMV(&L->down_sh, gs, m->a_down + (uint64_t)K * D * 4, 0);
    ds41_sum_t su = { .y = m->a_down, .out = io_va(m, m->o_partial), .n = D, .n_slots = K + 1, .stride = D };
    RUN(DS41_K_SUM_SLOTS, CEIL(D, DS41_WG), 1, su, m->tp != NULL);
    return tp_reduce(m);
}

static int hc_mix(ds41_t *m, const ds41_gw_t *fn, const ds41_gw_t *scale, const ds41_gw_t *base, uint64_t coef) {
    int rc;
    ds41_hcmix_t a = { .xhc = m->a_xhc, .fn = fn->va, .mix = m->a_mix, .n = 4 * m->hp.n_embd, .eps = m->hp.rms_eps };
    RUN(DS41_K_HC_MIX_DOT, DS41_HC_MIX, 1, a, false);
    ds41_hcfin_t f = { .mix = m->a_mix, .scale = scale->va, .base = base->va, .coef = coef, .eps = m->hp.hc_eps,
                       .iters = m->hp.hc_iters };
    RUN(DS41_K_HC_FINISH, 1, 1, f, false);
    return 0;
}

static int hc_pre(ds41_t *m, uint64_t pre, uint64_t w) {
    int rc;
    ds41_hcpre_t a = { .xhc = m->a_xhc, .pre = pre, .w = w, .y = m->a_cur, .n = m->hp.n_embd, .eps = m->hp.rms_eps };
    RUN(DS41_K_HC_PRE_NORM, 1, 1, a, false);
    return 0;
}

static int hc_post(ds41_t *m, uint64_t coef, bool sync) {
    int rc;
    ds41_hcpost_t a = { .xhc = m->a_xhc, .out = io_va(m, m->o_partial), .coef = coef, .n = m->hp.n_embd };
    RUN(DS41_K_HC_POST, CEIL(m->hp.n_embd, DS41_WG), 1, a, sync);
    return 0;
}

/* Both ranks: one token. Rank 0 may request logits and/or the argmax. */
static int step(ds41_t *m, int32_t tok, float *logits, int32_t *next) {
    const ds41_hparams_t *hp = &m->hp;
    const uint32_t D = hp->n_embd, pos = m->pos;
    int rc;
    if (pos >= m->max_ctx) return -ENOSPC;
    if (tok < 0 || (uint32_t)tok >= hp->n_vocab) return -EINVAL;
    const bool project = m->sh.rank == 0 && (logits || next);
    m->hist[pos] = tok;
    const ds41_wv_t *emb = &m->wv.tok_embd;
    if ((rc = gq_dequant_row(emb->type, emb->data + (uint64_t)tok * emb->row_bytes, io_ptr(m, m->o_emb), D))) return rc;
    if (hp->n_engram) {
        float *rows = io_ptr(m, m->o_rows);
        if (m->sh.rank == 0) {
            int32_t prev[DS41_MAX_NGRAM];
            for (uint32_t k = 1; k < hp->ngram; ++k) prev[k - 1] = pos >= k ? m->hist[pos - k] : -1;
            if ((rc = ds41_engram_rows(hp, &m->wv.ple, tok, prev, pos, rows))) return rc;
        }
        if (m->tp && (rc = gzla_tp_bcast_f32(m->tp, rows, ds41_engram_floats(hp)))) return rc;
    }
    ds41_rope_table(hp, false, pos, io_ptr(m, m->o_cs_raw));
    ds41_rope_table(hp, true, pos, io_ptr(m, m->o_cs_comp));
    ds41_rope_table(hp, true, (int64_t)pos - 1, io_ptr(m, m->o_cs_prev));
    gzla_kfd_mark_cpu_write(&m->kfd);
    m->cand_active = false;

    ds41_hcinit_t init = { .xhc = m->a_xhc, .emb = io_va(m, m->o_emb), .n = D };
    RUN(DS41_K_HC_INIT, CEIL(D, DS41_WG), 1, init, false);
    for (uint32_t il = 0; il < hp->n_layer; ++il) {
        const ds41_glayer_t *L = &m->L[il];
        if (hp->engram_of[il] >= 0) {
            const uint64_t rows = io_va(m, m->o_rows) + (uint64_t)hp->engram_of[il] * hp->ple_cols * hp->ple_dim * 4;
            GEMV(&L->engram_kv, rows, m->a_ekv, 0);
            ds41_engram_t e = { .xhc = m->a_xhc, .ekv = m->a_ekv, .gate = L->engram_gate.va, .n = D, .eps = hp->rms_eps };
            RUN(DS41_K_ENGRAM, DS41_HC, 1, e, false);
        }
        if ((rc = hc_mix(m, &L->hc_attn_fn, &L->hc_attn_scale, &L->hc_attn_base, m->a_coef_a)) ||
            (rc = hc_pre(m, il ? m->a_coef_f : 0, L->attn_norm.va)) || (rc = attention(m, il)) ||
            (rc = hc_post(m, m->a_coef_a, false)) ||
            (rc = hc_mix(m, &L->hc_ffn_fn, &L->hc_ffn_scale, &L->hc_ffn_base, m->a_coef_f)) ||
            (rc = hc_pre(m, m->a_coef_a, L->ffn_norm.va)) || (rc = ffn(m, il)) ||
            (rc = hc_post(m, m->a_coef_f, m->tp == NULL || (!project && il + 1 == hp->n_layer))))
            return rc;
    }
    m->pos++;
    if (!project) return 0;
    if ((rc = hc_pre(m, m->a_coef_f, m->out_norm.va))) return rc;
    GEMV(&m->output, m->a_cur, m->a_logits, .sync = !next);
    if (next) {
        ds41_argmax_t am = { .x = m->a_logits, .out = io_va(m, m->o_argmax), .n = hp->n_vocab };
        RUN(DS41_K_ARGMAX, 1, 1, am, true);
        int32_t v;
        memcpy(&v, io_ptr(m, m->o_argmax), 4);
        if (v < 0 || (uint32_t)v >= hp->n_vocab) return -ERANGE;
        *next = v;
    }
    if (logits) {
        const float *src = (const float *)((uint8_t *)m->act.ptr + (m->a_logits - m->act.gpu_va));
        gzla_kfd_flush_cpu_cache(src, hp->n_vocab * sizeof(float));
        memcpy(logits, src, hp->n_vocab * sizeof(float));
    }
    return 0;
}

/* ---- public decode API (rank 0 drives rank 1) ------------------------------------- */

int ds41_reset(ds41_t *m) {
    reset_local(m);
    return m->tp ? gzla_tp_bcast_ctrl(m->tp, GZLA_TP_RESET, NULL, 0) : 0;
}

static bool valid_tokens(const ds41_t *m, const int32_t *ids, uint32_t n) {
    if (!n || n > m->max_ctx || !ids) return false;
    for (uint32_t i = 0; i < n; ++i)
        if (ids[i] < 0 || (uint32_t)ids[i] >= m->hp.n_vocab) return false;
    return true;
}

int ds41_forward(ds41_t *m, int32_t tok, float *logits, int32_t *next) {
    if (m->sh.rank != 0 || !valid_tokens(m, &tok, 1)) return -EINVAL;
    if (m->pos >= m->max_ctx) return -ENOSPC;
    int rc;
    if (m->tp && (rc = gzla_tp_bcast_ctrl(m->tp, GZLA_TP_FORWARD, &tok, 1))) return rc;
    rc = step(m, tok, logits, next);
    return rc ? gzla_tp_abort(m->tp, rc) : 0;
}

int ds41_prefill(ds41_t *m, const int32_t *toks, uint32_t n, float *logits, int32_t *next) {
    if (m->sh.rank != 0 || !valid_tokens(m, toks, n) || m->pos > m->max_ctx - n) return -EINVAL;
    int rc;
    if (m->tp && (rc = gzla_tp_bcast_ctrl(m->tp, GZLA_TP_PREFILL, toks, n))) return rc;
    for (uint32_t i = 0; i < n; ++i)
        if ((rc = step(m, toks[i], i + 1 == n ? logits : NULL, i + 1 == n ? next : NULL)))
            return gzla_tp_abort(m->tp, rc);
    return 0;
}

/* The ranks do exactly the same collectives as decode. Save normalized
 * hidden states on rank 0 so the worker never polls the next RDMA CQ
 * during a rank-0-only vocabulary projection. */
static int cpu_reference(ds41_t *m, const int32_t *toks, uint32_t n, float *hidden) {
    ds41_cpu_t c;
    const size_t D = m->hp.n_embd;
    double start = now_s();
    int rc = ds41_cpu_init(&c, &m->hp, &m->wv, &m->sh, m->tp, n);
    for (uint32_t i = 0; !rc && i < n; ++i) {
        if ((rc = ds41_cpu_forward(&c, toks[i], NULL))) break;
        if (hidden) memcpy(hidden + i * D, ds41_cpu_hidden(&c), D * sizeof(float));
        if (i < 8 || (i + 1) % 16 == 0 || i + 1 == n)
            fprintf(stderr, "[verify] rank %d CPU token %u/%u (%.3f s elapsed)\n", m->sh.rank, i + 1, n, now_s() - start);
    }
    ds41_cpu_free(&c);
    return rc ? gzla_tp_abort(m->tp, rc) : 0;
}

int ds41_worker_loop(ds41_t *m) {
    if (!m->tp || m->sh.rank != 1) return -EINVAL;
    int32_t *ids = malloc((size_t)m->max_ctx * sizeof(int32_t));
    if (!ids) return gzla_tp_abort(m->tp, -ENOMEM);
    int rc = 0;
    for (;;) {
        gzla_tp_cmd_t cmd;
        uint32_t n = 0;
        if ((rc = gzla_tp_recv_ctrl(m->tp, &cmd, ids, m->max_ctx, &n))) break;
        if (cmd == GZLA_TP_SHUTDOWN) break;
        if (cmd == GZLA_TP_RESET) reset_local(m);
        else if (cmd == GZLA_TP_VERIFY) rc = cpu_reference(m, ids, n, NULL);
        else
            for (uint32_t i = 0; !rc && i < n; ++i) rc = step(m, ids[i], NULL, NULL);
        if (rc) {
            fprintf(stderr, "[ds41] worker: command %d failed (%d)\n", (int)cmd, rc);
            break;
        }
    }
    free(ids);
    return rc ? gzla_tp_abort(m->tp, rc) : 0;
}

int ds41_verify_reference(ds41_t *m, const int32_t *toks, uint32_t n, const float *gpu,
                          double *max_abs, double *max_rel) {
    if (m->sh.rank != 0 || !valid_tokens(m, toks, n) || !gpu || !max_abs || !max_rel) return -EINVAL;
    const size_t V = m->hp.n_vocab, D = m->hp.n_embd;
    float *hidden = reallocarray(NULL, n, D * sizeof(float)), *cpu = malloc(V * sizeof(float));
    int rc = hidden && cpu ? 0 : -ENOMEM;
    if (!rc && m->tp) rc = gzla_tp_bcast_ctrl(m->tp, GZLA_TP_VERIFY, toks, n);
    if (!rc) rc = cpu_reference(m, toks, n, hidden);
    double ma = 0.0, scale = 0.0;
    uint32_t agree = 0;
    if (!rc) fprintf(stderr, "[verify] projecting %u CPU hidden states to %zu logits each\n", n, V);
    for (uint32_t i = 0; !rc && i < n; ++i) {
        ds41_cpu_project(&m->wv, hidden + i * D, cpu);
        size_t ag = 0, ac = 0;
        for (size_t v = 0; v < V; ++v) {
            const float a = gpu[i * V + v], b = cpu[v];
            if (!isfinite(a) || !isfinite(b)) {
                fprintf(stderr, "[verify] non-finite logit at token %u, id %zu (GPU %g, CPU %g)\n", i, v, a, b);
                rc = -ERANGE;
                break;
            }
            ma = fmax(ma, fabs((double)a - b));
            scale = fmax(scale, fabs((double)b));
            if (a > gpu[i * V + ag]) ag = v;
            if (b > cpu[ac]) ac = v;
        }
        agree += ag == ac;
    }
    if (!rc) {
        *max_abs = ma;
        *max_rel = scale > 0 ? ma / scale : ma;
        printf("verify: %u tokens, max |gpu-cpu| = %.3g (%.3g of max |logit|), argmax agreement %u/%u\n", n, ma,
               *max_rel, agree, n);
    }
    free(hidden);
    free(cpu);
    return rc;
}

int ds41_verify(ds41_t *m, const int32_t *toks, uint32_t n, double *max_abs, double *max_rel) {
    if (m->sh.rank != 0 || !valid_tokens(m, toks, n) || !max_abs || !max_rel) return -EINVAL;
    const size_t V = m->hp.n_vocab;
    float *gpu = reallocarray(NULL, n, V * sizeof(float));
    if (!gpu) return -ENOMEM;
    int rc = ds41_reset(m);
    for (uint32_t i = 0; !rc && i < n; ++i) rc = ds41_forward(m, toks[i], gpu + i * V, NULL);
    if (!rc) rc = ds41_verify_reference(m, toks, n, gpu, max_abs, max_rel);
    free(gpu);
    return rc;
}

/* ---- hardware self-test ------------------------------------------------------------ */

static int selftest_gemv(gzla_kfd_t *kfd, const gzla_kernel_t *k, const gzla_kfd_buf_t *tab, uint32_t type,
                         uint64_t *rng, double *err) {
    const uint32_t K = 512, M = 37, E = 3, S = 4;
    const size_t rb = gq_row_bytes(type, K), wbytes = rb * M * E;
    gzla_kfd_buf_t buf;
    const size_t xo = align256(wbytes), yo = xo + align256((size_t)S * K * 4), io = yo + align256((size_t)S * M * 4);
    if (gzla_kfd_alloc(kfd, io + 256, false, true, &buf)) return -ENOMEM;
    uint8_t *base = buf.ptr;
    gq_random_blocks(rng, type, base, (uint64_t)K * M * E, 0.05f);
    float *x = (float *)(base + xo), *y = (float *)(base + yo);
    int32_t *ids = (int32_t *)(base + io);
    float *scale = (float *)(base + io + 64);
    for (uint32_t i = 0; i < S * K; ++i) x[i] = sinf((float)i * 0.37f + (float)(*rng & 7u));
    const int32_t id_vals[] = {4, 2, 7, 3}; /* local experts [2, 5): slot 2 is remote */
    for (uint32_t s = 0; s < S; ++s) { ids[s] = id_vals[s]; scale[s] = 0.5f + 0.25f * (float)s; }
    for (uint32_t i = 0; i < S * M; ++i) y[i] = NAN;
    gzla_kfd_mark_cpu_write(kfd);
    ds41_gemv_t a = { .w = buf.gpu_va, .x = buf.gpu_va + xo, .y = buf.gpu_va + yo, .tab = tab->gpu_va,
                      .ids = buf.gpu_va + io, .scale = buf.gpu_va + io + 64, .mat_bytes = rb * M, .row_bytes = rb,
                      .M = M, .K = K, .x_stride = K, .y_stride = M, .e0 = 2, .n_e = E };
    int rc = gzla_kfd_dispatch_sync(kfd, k, CEIL(M, 8u) * DS41_WG, S, 1, DS41_WG, 1, 1, &a, sizeof(a), DS41_TIMEOUT_US);
    double worst = 0.0;
    for (uint32_t s = 0; !rc && s < S; ++s)
        for (uint32_t r = 0; r < M; ++r) {
            double ref = 0.0;
            if (ids[s] >= 2 && ids[s] < 5)
                ref = (double)scale[s] *
                      gq_dot_chunks(type, base + (uint64_t)(ids[s] - 2) * rb * M + (uint64_t)r * rb, 0, K / 32, x + s * K);
            const double d = fabs(y[s * M + r] - ref) / (1e-3 + fabs(ref));
            if (!(d <= worst)) worst = isnan(d) ? INFINITY : d;
        }
    gzla_kfd_free(kfd, &buf);
    *err = worst;
    return rc;
}

int ds41_selftest(const char *kernel_dir) {
    gzla_kfd_t kfd;
    gzla_hsaco_t mod = {0};
    gzla_kernel_t k[DS41_K_COUNT];
    gzla_kfd_buf_t tab = {0}, buf = {0};
    int rc, failures = 0;
    if (gzla_kfd_open(&kfd)) return -ENODEV;
    if ((rc = load_kernels(&kfd, kernel_dir, &mod, k)) || (rc = upload_tables(&kfd, &tab))) goto out;
    uint64_t rng = 0x51ed2701u;
    static const uint32_t types[] = {GQ_F32, GQ_BF16, GQ_Q8_0, GQ_Q2_K, GQ_Q5_K, GQ_Q6_K, GQ_IQ2_XXS, GQ_IQ2_XS,
                                     GQ_IQ2_S, GQ_IQ3_XXS, GQ_IQ1_S};
    for (size_t i = 0; i < sizeof(types) / sizeof(*types); ++i) {
        double err;
        if ((rc = selftest_gemv(&kfd, &k[ds41_gemv_kernel(types[i])], &tab, types[i], &rng, &err))) goto out;
        const bool ok = err < 1e-3;
        failures += !ok;
        printf("  [%s] gemv_%-8s experts+scale+remote-slot vs host decoder: max rel err %.2e\n", ok ? "PASS" : "FAIL",
               gq_type_name(types[i]), err);
    }
    /* top-k with ties, router and mHC finish against the host reference */
    const uint32_t N = 3000, KK = 97, E = 384;
    if (gzla_kfd_alloc(&kfd, 1 << 20, false, true, &buf)) { rc = -ENOMEM; goto out; }
    float *sc = buf.ptr;
    int32_t *out = (int32_t *)((uint8_t *)buf.ptr + 65536), ref[3000];
    for (uint32_t i = 0; i < N; ++i) sc[i] = (float)((i * 7919u) % 113u) - 50.0f;
    gzla_kfd_mark_cpu_write(&kfd);
    ds41_topk_t tk = { .score = buf.gpu_va, .out = buf.gpu_va + 65536, .n = N, .k = KK };
    if ((rc = gzla_kfd_dispatch_sync(&kfd, &k[DS41_K_TOPK], DS41_WG, 1, 1, DS41_WG, 1, 1, &tk, sizeof(tk),
                                     DS41_TIMEOUT_US)))
        goto out;
    uint32_t nr = ds41_topk(sc, N, KK, ref);
    bool ok = nr == KK && !memcmp(out, ref, KK * sizeof(int32_t));
    failures += !ok;
    printf("  [%s] topk_select (3000 keys, heavy ties) == host ds41_topk\n", ok ? "PASS" : "FAIL");

    ds41_argmax_t am = { .x = buf.gpu_va, .out = buf.gpu_va + 65536, .n = N };
    const float probes[] = {100.0f, NAN, INFINITY, -INFINITY};
    ok = true;
    for (uint32_t j = 0; j < 4; ++j) {
        sc[1] = 100.0f;
        sc[N - 1] = probes[j];
        gzla_kfd_mark_cpu_write(&kfd);
        if ((rc = gzla_kfd_dispatch_sync(&kfd, &k[DS41_K_ARGMAX], DS41_WG, 1, 1, DS41_WG, 1, 1, &am, sizeof(am),
                                         DS41_TIMEOUT_US))) goto out;
        ok = ok && out[0] == (j ? -1 : 1);
    }
    failures += !ok;
    printf("  [%s] argmax (ties and non-finite logits)\n", ok ? "PASS" : "FAIL");

    ds41_hparams_t hp = { .n_expert = E, .n_expert_used = 6, .gating = DS41_GATING_SQRT_SOFTPLUS, .w_norm = true,
                          .w_scale = 1.5f };
    float *lg = (float *)((uint8_t *)buf.ptr + 131072), *bias = lg + E, *w = bias + E;
    int32_t *ids = (int32_t *)(w + 16), rid[16];
    float rw[16];
    for (uint32_t e = 0; e < E; ++e) {
        lg[e] = sinf((float)e * 1.37f) * 3.0f;
        bias[e] = cosf((float)e * 0.71f) * 0.2f;
    }
    gzla_kfd_mark_cpu_write(&kfd);
    const uint64_t lva = buf.gpu_va + 131072;
    ds41_router_t ro = { .logits = lva, .bias = lva + E * 4, .ids = lva + 2 * E * 4 + 64, .w = lva + 2 * E * 4,
                         .n_expert = E, .k = 6, .gating = hp.gating, .norm = 1, .scale = 1.5f };
    if ((rc = gzla_kfd_dispatch_sync(&kfd, &k[DS41_K_ROUTER], DS41_WG, 1, 1, DS41_WG, 1, 1, &ro, sizeof(ro),
                                     DS41_TIMEOUT_US)))
        goto out;
    ds41_route(&hp, lg, bias, rid, rw);
    ok = true;
    for (int j = 0; j < 6; ++j) ok = ok && ids[j] == rid[j] && fabsf(w[j] - rw[j]) < 1e-5f;
    failures += !ok;
    printf("  [%s] router_topk (sqrt-softplus, bias selection, norm x1.5) == host ds41_route\n", ok ? "PASS" : "FAIL");

    /* A naive log(1+exp(x)) collapses all these scores to zero in fp32. */
    for (uint32_t e = 0; e < E; ++e) {
        lg[e] = e < E - 6 ? -50.0f : -24.0f - (float)(E - 1 - e);
        bias[e] = 0.0f;
    }
    gzla_kfd_mark_cpu_write(&kfd);
    if ((rc = gzla_kfd_dispatch_sync(&kfd, &k[DS41_K_ROUTER], DS41_WG, 1, 1, DS41_WG, 1, 1, &ro, sizeof(ro),
                                     DS41_TIMEOUT_US))) goto out;
    ds41_route(&hp, lg, bias, rid, rw);
    float total = 0;
    ok = true;
    for (int j = 0; j < 6; ++j) {
        total += w[j];
        ok = ok && ids[j] == (int32_t)E - 1 - j && fabsf(w[j] - rw[j]) < 1e-5f;
    }
    ok = ok && fabsf(total - hp.w_scale) < 1e-5f;
    failures += !ok;
    printf("  [%s] router_topk (negative tail, normalized mass)\n", ok ? "PASS" : "FAIL");

    float *mix = (float *)((uint8_t *)buf.ptr + 196608), *scale = mix + 32, *base = scale + 32, *coef = base + 32,
          rcoef[24];
    for (int i = 0; i < 24; ++i) { mix[i] = sinf(i * 0.9f); base[i] = cosf(i * 0.4f) * 0.5f; }
    for (int i = 0; i < 3; ++i) scale[i] = 0.5f + 0.3f * i;
    gzla_kfd_mark_cpu_write(&kfd);
    const uint64_t mva = buf.gpu_va + 196608;
    ds41_hcfin_t hf = { .mix = mva, .scale = mva + 128, .base = mva + 256, .coef = mva + 384, .eps = 1e-6f, .iters = 20 };
    if ((rc = gzla_kfd_dispatch_sync(&kfd, &k[DS41_K_HC_FINISH], DS41_WG, 1, 1, DS41_WG, 1, 1, &hf, sizeof(hf),
                                     DS41_TIMEOUT_US)))
        goto out;
    ds41_hc_finish(mix, scale, base, 1e-6f, 20, rcoef);
    ok = true;
    for (int i = 0; i < 24; ++i) ok = ok && fabsf(coef[i] - rcoef[i]) < 1e-5f;
    failures += !ok;
    printf("  [%s] hc_finish (Sinkhorn-20) == host ds41_hc_finish\n", ok ? "PASS" : "FAIL");

    /* NORMAL RoPE forward + inverse (rope_ext_back) against host ds41_rope_normal */
    ds41_hparams_t rhp = { .n_rot = 64, .rope_base = 10000.0f, .comp_rope_base = 160000.0f,
                           .yarn_factor = 16.0f, .yarn_orig_ctx = 65536, .yarn_beta_fast = 32.0f,
                           .yarn_beta_slow = 1.0f, .yarn_ext = 1.0f };
    float *rx = (float *)((uint8_t *)buf.ptr + 262144), *rcs = rx + 2 * 512, ref_rx[2 * 512];
    for (int i = 0; i < 2 * 512; ++i) rx[i] = ref_rx[i] = sinf((float)i * 0.23f + 0.5f);
    ds41_rope_table(&rhp, true, 17, rcs);
    gzla_kfd_mark_cpu_write(&kfd);
    const uint64_t rva = buf.gpu_va + 262144;
    ds41_rope_t rp = { .x = rva, .cs = rva + 2 * 512 * 4, .n_heads = 2, .head_stride = 512, .offset = 448,
                       .n_pairs = 32, .inverse = 0 };
    if ((rc = gzla_kfd_dispatch_sync(&kfd, &k[DS41_K_ROPE], DS41_WG, 1, 1, DS41_WG, 1, 1, &rp, sizeof(rp),
                                     DS41_TIMEOUT_US)))
        goto out;
    ds41_rope_normal(ref_rx + 448, rcs, 64, 0);
    ds41_rope_normal(ref_rx + 512 + 448, rcs, 64, 0);
    ok = true;
    for (int i = 0; i < 2 * 512; ++i) ok = ok && fabsf(rx[i] - ref_rx[i]) < 1e-5f;
    rp.inverse = 1;
    if ((rc = gzla_kfd_dispatch_sync(&kfd, &k[DS41_K_ROPE], DS41_WG, 1, 1, DS41_WG, 1, 1, &rp, sizeof(rp),
                                     DS41_TIMEOUT_US)))
        goto out;
    ds41_rope_normal(ref_rx + 448, rcs, 64, 1);
    ds41_rope_normal(ref_rx + 512 + 448, rcs, 64, 1);
    for (int i = 0; i < 2 * 512; ++i) ok = ok && fabsf(rx[i] - ref_rx[i]) < 1e-5f;
    failures += !ok;
    printf("  [%s] rope (NORMAL forward+inverse) == host ds41_rope_normal\n", ok ? "PASS" : "FAIL");
    rc = failures ? -EIO : 0;
out:
    if (buf.ptr) gzla_kfd_free(&kfd, &buf);
    if (tab.ptr) gzla_kfd_free(&kfd, &tab);
    gzla_kfd_destroy_queue(&kfd);
    gzla_hsaco_unload(&kfd, &mod);
    gzla_kfd_close(&kfd);
    return rc;
}

/* ---- trap canary ---------------------------------------------------------------------- */

int ds41_trap_canary(const char *kernel_dir, uint32_t mask) {
    gzla_kfd_t kfd;
    gzla_hsaco_t mod = {0};
    gzla_kernel_t k;
    gzla_kfd_buf_t dst = {0};
    char path[1024];
    int result = -1;
    if (gzla_kfd_open(&kfd)) return -1;
    snprintf(path, sizeof(path), "%s/trap_canary.hsaco", kernel_dir);
    if (gzla_hsaco_load(&kfd, path, &mod) || gzla_hsaco_get_kernel(&mod, "trap_canary", &k) ||
        gzla_kfd_alloc(&kfd, 4096, false, true, &dst))
        goto done;
    const uint32_t stale = 0x11223344u;
    struct { uint64_t out; uint32_t magic, mask; } args = { dst.gpu_va, 0xc0ffee42u, mask };
    uint32_t *out = dst.ptr;
    if (__atomic_load_n(kfd.fault_flag, __ATOMIC_ACQUIRE)) goto done;
    __atomic_store_n(out, stale, __ATOMIC_RELEASE);
    gzla_kfd_mark_cpu_write(&kfd);
    int rc = gzla_kfd_dispatch_sync(&kfd, &k, 32, 1, 1, 32, 1, 1, &args, sizeof(args), 5000000);
    uint32_t flags = __atomic_load_n(kfd.fault_flag, __ATOMIC_ACQUIRE);
    uint32_t value = __atomic_load_n(out, __ATOMIC_ACQUIRE);
    if (mask == 1u) {
        if (!rc && !flags && value == args.magic) result = 0;
    } else if (rc == -EIO && flags == 2u && kfd.trap_fault && !kfd.hw_exception && value == stale &&
               kfd.write_idx == 1) {
        int retry = gzla_kfd_dispatch_async(&kfd, &k, 32, 1, 1, 32, 1, 1, &args, sizeof(args), kfd.signal);
        if (retry == -EIO && kfd.write_idx == 1) result = 0;
    }
    fprintf(stderr, "[canary] EXEC=%08x wait=%d flags=%u sentinel=%08x\n", mask, rc, flags, value);
done:
    if (gzla_kfd_destroy_queue(&kfd)) return -1;
    if (dst.ptr) gzla_kfd_free(&kfd, &dst);
    gzla_hsaco_unload(&kfd, &mod);
    gzla_kfd_close(&kfd);
    return result;
}
