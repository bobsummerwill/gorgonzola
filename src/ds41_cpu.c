/*
 * CPU reference forward pass of DeepSeek-V4.1-Flash-1214 (one token at a
 * time), sharded exactly like the gfx1151 engine: local attention heads /
 * output groups, local routed experts and the local shared-expert slice,
 * with the two per-layer partial sums combined over the TP link.
 *
 * It mirrors llama.cpp deepseek41 graph semantics (single-pass mHC, Engram,
 * MLA with compressed KV + lightning indexer + candidate blocks, MoE with
 * shared expert) and serves as the oracle for unit tests and `verify`.
 */
#define _GNU_SOURCE
#include "ds41.h"

#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#include "../kernels/ds41_math.h"

/* ---- primitives ---------------------------------------------------------- */

static void gemv(const ds41_wv_t *w, uint32_t mat, const float *x, float *y) {
    const uint8_t *base = w->data + (uint64_t)mat * w->mat_bytes;
    const uint32_t nc = w->K / 32;
#ifdef _OPENMP
    /* Independent rows preserve the reference's accumulation order. */
    int threads = omp_get_max_threads();
    if (threads > 16) threads = 16;
#pragma omp parallel for schedule(static) num_threads(threads) if ((uint64_t)w->K * w->M >= (1u << 20))
#endif
    for (uint32_t r = 0; r < w->M; ++r) y[r] = gq_dot_chunks(w->type, base + (uint64_t)r * w->row_bytes, 0, nc, x);
}

/* ggml_rms_norm (sum in double) optionally followed by an F32 weight. */
static void rmsnorm(const float *x, float *out, uint32_t n, float eps, const float *weight) {
    double sum = 0.0;
    for (uint32_t i = 0; i < n; ++i) sum += (double)x[i] * x[i];
    const float scale = 1.0f / sqrtf((float)(sum / n) + eps);
    for (uint32_t i = 0; i < n; ++i) out[i] = x[i] * scale * (weight ? weight[i] : 1.0f);
}

static void rope(float *x, const float *cs, uint32_t n_rot, uint32_t inverse) {
    ds41_rope_normal(x, cs, n_rot, inverse);
}

static float dot(const float *a, const float *b, uint32_t n) {
    float s = 0.0f;
    for (uint32_t i = 0; i < n; ++i) s += a[i] * b[i];
    return s;
}

/* ---- scratch layout ------------------------------------------------------ */

typedef struct {
    float *cur, *res, *qr, *q, *kv, *att, *oa, *out, *iq, *iw, *score, *ks, *comp, *ik, *ekv, *lg, *g, *u, *y,
          *flat, *bmax, *cs_raw, *cs_comp, *cs_row, *blkf;
    int32_t *blk;
} scr_t;

static size_t scr_layout(const ds41_hparams_t *hp, const ds41_shard_t *sh, uint32_t max_ctx, float *base, scr_t *s) {
    const size_t D = hp->n_embd, HD = hp->head_dim, F = hp->n_ff_exp;
    size_t off = 0;
#define TAKE(field, n) do { if (base) s->field = base + off; off += ((size_t)(n) + 15) & ~(size_t)15; } while (0)
    TAKE(cur, D);
    TAKE(res, 4 * D);
    TAKE(qr, hp->q_lora);
    TAKE(q, (size_t)sh->n_head * HD);
    TAKE(kv, HD);
    TAKE(att, (size_t)sh->n_head * HD);
    TAKE(oa, (size_t)sh->n_group * hp->o_lora);
    TAKE(out, D);
    TAKE(iq, (size_t)hp->idx_heads * hp->idx_dim + 1);
    TAKE(iw, hp->idx_heads + 1);
    TAKE(score, max_ctx + 1);
    TAKE(ks, hp->n_swa + hp->idx_topk + 1);
    TAKE(comp, HD);
    TAKE(ik, hp->idx_dim + 1);
    TAKE(ekv, (DS41_HC + 1) * D);
    TAKE(lg, hp->n_expert);
    TAKE(g, F);
    TAKE(u, F);
    TAKE(y, D);
    TAKE(flat, 4 * D);
    TAKE(bmax, max_ctx + 1);
    TAKE(cs_raw, hp->n_rot);
    TAKE(cs_comp, hp->n_rot);
    TAKE(cs_row, hp->n_rot);
    TAKE(blkf, max_ctx + 1); /* int32 storage, same size */
#undef TAKE
    if (base) s->blk = (int32_t *)(void *)s->blkf;
    return off;
}

/* ---- lifecycle --------------------------------------------------------------- */

void ds41_cpu_free(ds41_cpu_t *c) {
    if (!c) return;
    free(c->hist);
    free(c->x_hc);
    free(c->cand_flag);
    free(c->engram);
    free(c->hidden);
    free(c->scratch);
    for (uint32_t i = 0; i < DS41_MAX_LAYERS; ++i) {
        free(c->raw[i]);
        free(c->ring_kv[i]);
        free(c->ring_sc[i]);
        free(c->rows[i]);
        free(c->sel[i]);
    }
    memset(c, 0, sizeof(*c));
}

void ds41_cpu_reset(ds41_cpu_t *c) {
    c->pos = 0;
    c->cand_active = false;
    for (uint32_t i = 0; i < c->hp->n_layer; ++i) c->n_sel[i] = 0;
}

int ds41_cpu_init(ds41_cpu_t *c, const ds41_hparams_t *hp, const ds41_weights_t *w, const ds41_shard_t *sh,
                  gzla_tp_t *tp, uint32_t max_ctx) {
    memset(c, 0, sizeof(*c));
    if (!max_ctx || (sh->world == 2 && !tp)) return -EINVAL;
    c->hp = hp;
    c->w = w;
    c->sh = *sh;
    c->tp = sh->world == 2 ? tp : NULL;
    c->max_ctx = max_ctx;
    const size_t D = hp->n_embd, HD = hp->head_dim, RW = HD + hp->idx_dim;
    bool ok = (c->hist = calloc(max_ctx, sizeof(int32_t))) && (c->x_hc = calloc(4 * D, sizeof(float))) &&
              (c->hidden = calloc(D, sizeof(float))) && (c->cand_flag = calloc(max_ctx + 1, 1));
    if (ok && hp->n_engram) ok = (c->engram = calloc(ds41_engram_floats(hp), sizeof(float))) != NULL;
    for (uint32_t il = 0; ok && il < hp->n_layer; ++il) {
        ok = (c->raw[il] = calloc((size_t)hp->n_swa * HD, sizeof(float))) != NULL;
        if (ok && hp->ratio[il] && hp->kv_src[il] == (int32_t)il) {
            const uint32_t r = hp->ratio[il];
            ok = (c->ring_kv[il] = calloc((size_t)r * HD, sizeof(float))) &&
                 (c->ring_sc[il] = calloc((size_t)r * HD, sizeof(float))) &&
                 (c->rows[il] = calloc((size_t)(max_ctx / r + 1) * RW, sizeof(float)));
        }
        if (ok && hp->ratio[il] && hp->topk_src[il] == (int32_t)il)
            ok = (c->sel[il] = calloc(hp->idx_topk, sizeof(int32_t))) != NULL;
    }
    size_t n = scr_layout(hp, sh, max_ctx, NULL, NULL);
    if (ok) ok = (c->scratch = calloc(n, sizeof(float))) != NULL;
    if (!ok) {
        ds41_cpu_free(c);
        return -ENOMEM;
    }
    ds41_cpu_reset(c);
    return 0;
}

const float *ds41_cpu_hidden(const ds41_cpu_t *c) { return c->hidden; }

/* ---- blocks ---------------------------------------------------------------------- */

static void hc_mix(const ds41_cpu_t *c, const ds41_wv_t *fn, const ds41_wv_t *scale, const ds41_wv_t *base,
                   float *flat, float coef[DS41_HC_MIX]) {
    const ds41_hparams_t *hp = c->hp;
    float mix[DS41_HC_MIX];
    rmsnorm(c->x_hc, flat, 4 * hp->n_embd, hp->rms_eps, NULL);
    gemv(fn, 0, flat, mix);
    ds41_hc_finish(mix, ds41_wv_f32(scale), ds41_wv_f32(base), hp->hc_eps, hp->hc_iters, coef);
}

void ds41_hc_pre(const float *x_hc, const float *pre, uint32_t D, float *out) {
    for (uint32_t i = 0; i < D; ++i) {
        float acc = x_hc[i] * pre[0];
        for (uint32_t h = 1; h < DS41_HC; ++h) acc += x_hc[h * D + i] * pre[h];
        out[i] = acc;
    }
}

void ds41_hc_post(float *x_hc, const float *x, const float *res, const float *coef, uint32_t D) {
    const float *post = coef + 4, *comb = coef + 8;
    for (uint32_t dst = 0; dst < DS41_HC; ++dst)
        for (uint32_t i = 0; i < D; ++i) {
            float acc = x[i] * post[dst];
            for (uint32_t src = 0; src < DS41_HC; ++src) acc += res[src * D + i] * comb[dst + 4 * src];
            x_hc[dst * D + i] = acc;
        }
}

static void engram_apply(ds41_cpu_t *c, const ds41_layer_wv_t *L, const float *rows, scr_t *s) {
    const ds41_hparams_t *hp = c->hp;
    const uint32_t D = hp->n_embd;
    const float *egate = ds41_wv_f32(&L->engram_gate), *value = s->ekv + (size_t)DS41_HC * D;
    gemv(&L->engram_kv, 0, rows, s->ekv);
    for (uint32_t h = 0; h < DS41_HC; ++h) {
        float *x = c->x_hc + (size_t)h * D;
        rmsnorm(x, s->flat, D, hp->rms_eps, NULL);
        rmsnorm(s->ekv + (size_t)h * D, s->flat + D, D, hp->rms_eps, NULL);
        float d = 0.0f;
        for (uint32_t i = 0; i < D; ++i) d += s->flat[i] * s->flat[D + i] * egate[(size_t)h * D + i];
        const float gate = ds41_engram_gate(d * (1.0f / sqrtf((float)D)));
        for (uint32_t i = 0; i < D; ++i) x[i] += value[i] * gate;
    }
}

static void compress(ds41_cpu_t *c, uint32_t il, const float *cur, scr_t *s) {
    const ds41_hparams_t *hp = c->hp;
    const ds41_layer_wv_t *L = &c->w->l[il];
    const uint32_t r = hp->ratio[il], HD = hp->head_dim, pos = c->pos, slot = pos % r, nope = HD - hp->n_rot;
    gemv(&L->comp_kv, 0, cur, c->ring_kv[il] + (size_t)slot * HD);
    if (r > 1) gemv(&L->comp_gate, 0, cur, c->ring_sc[il] + (size_t)slot * HD);
    else memset(c->ring_sc[il], 0, (size_t)HD * sizeof(float));
    if ((pos + 1) % r) return;
    for (uint32_t ch = 0; ch < HD; ++ch) {
        float m = -INFINITY, sum = 0.0f, e[2], acc = 0.0f;
        for (uint32_t j = 0; j < r; ++j) m = fmaxf(m, c->ring_sc[il][j * HD + ch]);
        for (uint32_t j = 0; j < r; ++j) sum += (e[j] = expf(c->ring_sc[il][j * HD + ch] - m));
        const float inv = 1.0f / sum;
        for (uint32_t j = 0; j < r; ++j) acc += c->ring_kv[il][j * HD + ch] * (e[j] * inv);
        s->comp[ch] = acc;
    }
    rmsnorm(s->comp, s->comp, HD, hp->rms_eps, ds41_wv_f32(&L->comp_norm));
    gemv(&L->idx_k, 0, s->comp, s->ik);
    rmsnorm(s->ik, s->ik, hp->idx_dim, hp->rms_eps, ds41_wv_f32(&L->idx_k_norm));
    ds41_rope_table(hp, true, (int64_t)pos + 1 - r, s->cs_row);
    rope(s->ik + hp->idx_dim - hp->n_rot, s->cs_row, hp->n_rot, 0);
    rope(s->comp + nope, s->cs_row, hp->n_rot, 0);
    float *row = c->rows[il] + (size_t)(pos / r) * (HD + hp->idx_dim);
    memcpy(row, s->comp, HD * sizeof(float));
    memcpy(row + HD, s->ik, hp->idx_dim * sizeof(float));
}

static void indexer(ds41_cpu_t *c, uint32_t il, const float *rows, uint32_t n_vis, scr_t *s) {
    const ds41_hparams_t *hp = c->hp;
    const ds41_layer_wv_t *L = &c->w->l[il];
    const uint32_t nh = hp->idx_heads, id = hp->idx_dim, RW = hp->head_dim + id;
    gemv(&L->idx_q_b, 0, s->qr, s->iq);
    for (uint32_t h = 0; h < nh; ++h) rope(s->iq + (size_t)h * id + id - hp->n_rot, s->cs_comp, hp->n_rot, 0);
    gemv(&L->idx_proj, 0, s->cur, s->iw);
    const float iw_scale = 1.0f / sqrtf((float)(id * nh));
    for (uint32_t h = 0; h < nh; ++h) s->iw[h] *= iw_scale;
    for (uint32_t j = 0; j < n_vis; ++j) {
        const float *ik = rows + (size_t)j * RW + hp->head_dim;
        float acc = 0.0f;
        for (uint32_t h = 0; h < nh; ++h) {
            float d = dot(s->iq + (size_t)h * id, ik, id);
            acc += (d > 0.0f ? d : 0.0f) * s->iw[h];
        }
        s->score[j] = acc;
    }
    if (hp->cand_src == (int32_t)il) {
        const uint32_t bs = hp->cand_bs, n_blk = (n_vis + bs - 1) / bs;
        for (uint32_t b = 0; b < n_blk; ++b) {
            float m = -INFINITY;
            for (uint32_t j = b * bs; j < (b + 1) * bs && j < n_vis; ++j) m = fmaxf(m, s->score[j]);
            s->bmax[b] = m;
        }
        s->bmax[(n_vis - 1) / bs] += 1e30f;
        uint32_t nb = ds41_topk(s->bmax, n_blk, hp->cand_topk, s->blk);
        memset(c->cand_flag, 0, n_blk);
        for (uint32_t i = 0; i < nb; ++i) c->cand_flag[s->blk[i]] = 1;
        c->cand_active = true;
    } else if (hp->cand_src >= 0 && hp->cand_src < (int32_t)il && c->cand_active) {
        for (uint32_t j = 0; j < n_vis; ++j)
            if (!c->cand_flag[j / hp->cand_bs]) s->score[j] = -INFINITY;
    }
    c->n_sel[il] = ds41_topk(s->score, n_vis, hp->idx_topk, c->sel[il]);
}

static void attention(ds41_cpu_t *c, uint32_t il, scr_t *s) {
    const ds41_hparams_t *hp = c->hp;
    const ds41_layer_wv_t *L = &c->w->l[il];
    const ds41_shard_t *sh = &c->sh;
    const uint32_t HD = hp->head_dim, nope = HD - hp->n_rot, pos = c->pos, ratio = hp->ratio[il];
    const float *cs = ratio ? s->cs_comp : s->cs_raw;

    gemv(&L->q_a, 0, s->cur, s->qr);
    rmsnorm(s->qr, s->qr, hp->q_lora, hp->rms_eps, ds41_wv_f32(&L->q_a_norm));
    gemv(&L->q_b, 0, s->qr, s->q);
    for (uint32_t h = 0; h < sh->n_head; ++h) rope(s->q + (size_t)h * HD + nope, cs, hp->n_rot, 0);
    gemv(&L->kv, 0, s->cur, s->kv);
    rmsnorm(s->kv, s->kv, HD, hp->rms_eps, ds41_wv_f32(&L->kv_norm));
    rope(s->kv + nope, cs, hp->n_rot, 0);
    memcpy(c->raw[il] + (size_t)(pos % hp->n_swa) * HD, s->kv, HD * sizeof(float));

    const float *rows = NULL;
    const int32_t *sel = NULL;
    uint32_t n_sel = 0;
    if (ratio) {
        const int32_t src = hp->kv_src[il], tsrc = hp->topk_src[il];
        if (src == (int32_t)il) compress(c, il, s->cur, s);
        const uint32_t n_vis = (pos + 1) / ratio;
        rows = c->rows[src];
        if (n_vis) {
            if (tsrc == (int32_t)il) indexer(c, il, rows, n_vis, s);
            sel = c->sel[tsrc];
            n_sel = c->n_sel[tsrc];
        }
    }

    const uint32_t n_raw = pos + 1 < hp->n_swa ? pos + 1 : hp->n_swa, first = pos + 1 - n_raw;
    const uint32_t RW = HD + hp->idx_dim;
    const float kq_scale = 1.0f / sqrtf((float)HD), *sinks = ds41_wv_f32(&L->sinks);
    for (uint32_t h = 0; h < sh->n_head; ++h) {
        const float *qh = s->q + (size_t)h * HD;
        float *oh = s->att + (size_t)h * HD;
        const float sink = sinks[sh->head0 + h];
        float m = sink;
        for (uint32_t j = 0; j < n_raw; ++j) {
            s->ks[j] = dot(qh, c->raw[il] + (size_t)((first + j) % hp->n_swa) * HD, HD) * kq_scale;
            m = fmaxf(m, s->ks[j]);
        }
        for (uint32_t j = 0; j < n_sel; ++j) {
            s->ks[n_raw + j] = dot(qh, rows + (size_t)sel[j] * RW, HD) * kq_scale;
            m = fmaxf(m, s->ks[n_raw + j]);
        }
        float sum = 0.0f;
        for (uint32_t j = 0; j < n_raw + n_sel; ++j) sum += (s->ks[j] = expf(s->ks[j] - m));
        sum += expf(sink - m);
        const float inv = 1.0f / sum;
        memset(oh, 0, HD * sizeof(float));
        for (uint32_t j = 0; j < n_raw + n_sel; ++j) {
            const float p = s->ks[j] * inv;
            const float *k = j < n_raw ? c->raw[il] + (size_t)((first + j) % hp->n_swa) * HD
                                       : rows + (size_t)sel[j - n_raw] * RW;
            for (uint32_t d = 0; d < HD; ++d) oh[d] += p * k[d];
        }
        rope(oh + nope, cs, hp->n_rot, 1);
    }

    const uint32_t hpg = hp->n_head / hp->o_groups;
    for (uint32_t gi = 0; gi < sh->n_group; ++gi) {
        ds41_wv_t sub = L->o_a;
        sub.data += (uint64_t)gi * hp->o_lora * sub.row_bytes;
        sub.M = hp->o_lora;
        gemv(&sub, 0, s->att + (size_t)gi * hpg * HD, s->oa + (size_t)gi * hp->o_lora);
    }
    gemv(&L->o_b, 0, s->oa, s->out);
}

static void ffn(ds41_cpu_t *c, uint32_t il, scr_t *s) {
    const ds41_hparams_t *hp = c->hp;
    const ds41_layer_wv_t *L = &c->w->l[il];
    const ds41_shard_t *sh = &c->sh;
    const uint32_t D = hp->n_embd, F = hp->n_ff_exp;
    int32_t ids[DS41_MAX_TOPK];
    float wts[DS41_MAX_TOPK];
    gemv(&L->gate_inp, 0, s->cur, s->lg);
    ds41_route(hp, s->lg, ds41_wv_f32(&L->exp_bias), ids, wts);
    memset(s->out, 0, D * sizeof(float));
    for (uint32_t j = 0; j < hp->n_expert_used; ++j) {
        const uint32_t e = (uint32_t)ids[j];
        if (e < sh->e0 || e >= sh->e0 + sh->n_e) continue;
        gemv(&L->gate_exps, e - sh->e0, s->cur, s->g);
        gemv(&L->up_exps, e - sh->e0, s->cur, s->u);
        for (uint32_t f = 0; f < F; ++f) s->g[f] = ds41_swiglu(s->g[f], s->u[f], hp->clamp_exp[il]);
        gemv(&L->down_exps, e - sh->e0, s->g, s->y);
        for (uint32_t i = 0; i < D; ++i) s->out[i] += s->y[i] * wts[j];
    }
    gemv(&L->gate_sh, 0, s->cur, s->g);
    gemv(&L->up_sh, 0, s->cur, s->u);
    for (uint32_t f = 0; f < L->gate_sh.M; ++f) s->g[f] = ds41_swiglu(s->g[f], s->u[f], hp->clamp_shexp[il]);
    gemv(&L->down_sh, 0, s->g, s->y);
    for (uint32_t i = 0; i < D; ++i) s->out[i] += s->y[i];
}

/* ---- forward ------------------------------------------------------------------------ */

void ds41_cpu_project(const ds41_weights_t *w, const float *hidden, float *logits) {
    gemv(&w->output, 0, hidden, logits);
}

int ds41_cpu_forward(ds41_cpu_t *c, int32_t tok, float *logits) {
    const ds41_hparams_t *hp = c->hp;
    const ds41_weights_t *w = c->w;
    const uint32_t D = hp->n_embd, pos = c->pos;
    if (pos >= c->max_ctx) return -ENOSPC;
    if (tok < 0 || (uint32_t)tok >= hp->n_vocab) return -EINVAL;
    scr_t s = {0};
    scr_layout(hp, &c->sh, c->max_ctx, c->scratch, &s);
    int rc;
    c->hist[pos] = tok;

    if ((rc = gq_dequant_row(w->tok_embd.type, w->tok_embd.data + (uint64_t)tok * w->tok_embd.row_bytes, s.cur, D)))
        return rc;
    for (uint32_t h = 0; h < DS41_HC; ++h) memcpy(c->x_hc + (size_t)h * D, s.cur, D * sizeof(float));

    if (hp->n_engram) {
        if (c->sh.rank == 0) {
            int32_t prev[DS41_MAX_NGRAM];
            for (uint32_t k = 1; k < hp->ngram; ++k) prev[k - 1] = pos >= k ? c->hist[pos - k] : -1;
            if ((rc = ds41_engram_rows(hp, &w->ple, tok, prev, pos, c->engram))) return rc;
        }
        if (c->tp && (rc = gzla_tp_bcast_f32(c->tp, c->engram, ds41_engram_floats(hp)))) return rc;
    }

    ds41_rope_table(hp, false, pos, s.cs_raw);
    ds41_rope_table(hp, true, pos, s.cs_comp);
    c->cand_active = false;
    float pre_prev[DS41_HC], coef_a[DS41_HC_MIX], coef_f[DS41_HC_MIX];
    bool have_pre = false;

    for (uint32_t il = 0; il < hp->n_layer; ++il) {
        const ds41_layer_wv_t *L = &w->l[il];
        if (hp->engram_of[il] >= 0)
            engram_apply(c, L, c->engram + (size_t)hp->engram_of[il] * hp->ple_cols * hp->ple_dim, &s);

        memcpy(s.res, c->x_hc, 4 * (size_t)D * sizeof(float));
        hc_mix(c, &L->hc_attn_fn, &L->hc_attn_scale, &L->hc_attn_base, s.flat, coef_a);
        if (have_pre) ds41_hc_pre(c->x_hc, pre_prev, hp->n_embd, s.cur);
        else memcpy(s.cur, c->x_hc, D * sizeof(float));
        rmsnorm(s.cur, s.cur, D, hp->rms_eps, ds41_wv_f32(&L->attn_norm));
        attention(c, il, &s);
        if (c->tp && (rc = gzla_tp_allreduce_f32(c->tp, s.out, D))) return rc;
        ds41_hc_post(c->x_hc, s.out, s.res, coef_a, hp->n_embd);

        memcpy(s.res, c->x_hc, 4 * (size_t)D * sizeof(float));
        hc_mix(c, &L->hc_ffn_fn, &L->hc_ffn_scale, &L->hc_ffn_base, s.flat, coef_f);
        memcpy(pre_prev, coef_f, sizeof(pre_prev));
        have_pre = true;
        ds41_hc_pre(c->x_hc, coef_a, hp->n_embd, s.cur);
        rmsnorm(s.cur, s.cur, D, hp->rms_eps, ds41_wv_f32(&L->ffn_norm));
        ffn(c, il, &s);
        if (c->tp && (rc = gzla_tp_allreduce_f32(c->tp, s.out, D))) return rc;
        ds41_hc_post(c->x_hc, s.out, s.res, coef_f, hp->n_embd);
    }

    if (c->sh.rank == 0) {
        ds41_hc_pre(c->x_hc, pre_prev, hp->n_embd, s.cur);
        rmsnorm(s.cur, c->hidden, D, hp->rms_eps, ds41_wv_f32(&w->out_norm));
        if (logits) ds41_cpu_project(w, c->hidden, logits);
    }
    c->pos++;
    return 0;
}
