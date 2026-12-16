/*
 * DeepSeek-V4.1-Flash-1214: hyper-parameters, TP=2 shard plan, zero-copy
 * weight views, RoPE/YaRN tables, Engram n-gram hash and the MoE router.
 * Ground truth: llama.cpp deepseek4 / deepseek41 (load_arch_hparams,
 * load_arch_tensors, engram_hash, build_moe_ffn, ggml rope_yarn).
 */
#define _GNU_SOURCE
#include "ds41.h"
#include "abi_hash.h"

#include <errno.h>
#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../kernels/ds41_math.h"

#define LOGV(...) do { if (verbose) fprintf(stderr, "[ds41] " __VA_ARGS__); } while (0)

/* ---- metadata helpers ------------------------------------------------------ */

#define KEY(name) "deepseek41." name
#define READ_U32(field, name) do { \
    uint64_t v_; \
    if (!gzla_gguf_get_u64(g, KEY(name), &v_) || !v_ || v_ > UINT32_MAX) FAIL("bad or missing " name "\n"); \
    hp->field = (uint32_t)v_; \
} while (0)
#define READ_F32(field, name) do { \
    if (!gzla_gguf_get_f32(g, KEY(name), &hp->field) || !isfinite(hp->field)) FAIL("bad or missing " name "\n"); \
} while (0)

static bool layer_floats(const gzla_gguf_t *g, const char *key, float *out, uint32_t n) {
    gzla_gguf_array_t a;
    if (gzla_gguf_get_arr(g, key, &a)) {
        if (a.count < n) return false;
        for (uint32_t i = 0; i < n; ++i)
            if (!gzla_gguf_arr_f32(&a, i, &out[i]) || !isfinite(out[i])) return false;
    } else {
        float f;
        if (!gzla_gguf_get_f32(g, key, &f) || !isfinite(f)) return false;
        for (uint32_t i = 0; i < n; ++i) out[i] = f;
    }
    return true;
}

static const gzla_gguf_tensor_t *lt(const gzla_gguf_t *g, uint32_t il, const char *name) {
    char buf[160];
    snprintf(buf, sizeof(buf), "blk.%u.%s", il, name);
    return gzla_gguf_find(g, buf);
}

static bool sources(const gzla_gguf_t *g, const char *key, uint32_t n, bool *present) {
    gzla_gguf_array_t a;
    if (!gzla_gguf_get_arr(g, key, &a)) return false;
    for (uint64_t i = 0; i < a.count; ++i) {
        int64_t layer;
        if (!gzla_gguf_arr_i64(&a, i, &layer) || layer < 0 || layer >= n) return false;
        present[layer] = true;
    }
    return true;
}

/* ---- hparams ------------------------------------------------------------------ */

void ds41_hparams_free(ds41_hparams_t *hp) {
    if (!hp) return;
    free(hp->token_map);
    hp->token_map = NULL;
    hp->n_token_map = 0;
}

#define FAIL(...) do { fprintf(stderr, "[ds41] " __VA_ARGS__); rc = -EINVAL; goto out; } while (0)

static int load_engram(ds41_hparams_t *hp, const gzla_gguf_t *g, bool verbose) {
    int rc = 0;
    gzla_gguf_array_t mult, offs, primes, map;
    READ_U32(ngram, "ple.ngram_size");
    READ_U32(heads_per_ngram, "ple.heads_per_ngram");
    if (hp->ngram < 2 || hp->ngram > DS41_MAX_NGRAM || hp->heads_per_ngram > DS41_MAX_PLE_COLS)
        FAIL("engram n-gram metadata missing or out of range (ngram %u, heads %u)\n", hp->ngram, hp->heads_per_ngram);
    hp->ple_cols = (hp->ngram - 1) * hp->heads_per_ngram;
    if (hp->ple_cols > DS41_MAX_PLE_COLS) FAIL("engram has %u columns (max %u)\n", hp->ple_cols, DS41_MAX_PLE_COLS);

    const gzla_gguf_tensor_t *ekv = lt(g, (uint32_t)hp->engram_layer[0], "engram_kv.weight");
    READ_U32(ple_dim, "embedding_length_per_layer_input");
    if ((uint64_t)hp->ple_dim * hp->ple_cols != ekv->ne[0] || ekv->ne[0] % 32 ||
        ekv->ne[0] * hp->n_engram > UINT32_MAX)
        FAIL("engram_kv K %" PRIu64 " != %u columns x %u\n", ekv->ne[0], hp->ple_cols, hp->ple_dim);

    const uint32_t ne = hp->n_engram, ng = hp->ngram, nc = hp->ple_cols;
    if (!gzla_gguf_get_arr(g, KEY("ple.layer_multipliers"), &mult) ||
        !gzla_gguf_get_arr(g, KEY("ple.head_offsets"), &offs) ||
        !gzla_gguf_get_arr(g, KEY("ple.head_vocab_sizes"), &primes) ||
        !gzla_gguf_get_arr(g, KEY("engram.token_map"), &map))
        FAIL("engram hash metadata missing\n");
    if (mult.count != (uint64_t)ne * ng || offs.count != (uint64_t)ne * nc || primes.count != (uint64_t)ne * nc ||
        !map.count || map.count > INT32_MAX)
        FAIL("engram metadata inconsistent (mult %" PRIu64 ", offsets %" PRIu64 ", primes %" PRIu64 ")\n",
             mult.count, offs.count, primes.count);
    uint64_t rows = 0;
    for (uint32_t i = 0; i < ne * ng; ++i) {
        int64_t x;
        if (mult.elem_type == GGUF_TYPE_UINT64) memcpy(&hp->ple_mult[i], mult.data + 8 * (size_t)i, 8);
        else if (gzla_gguf_arr_i64(&mult, i, &x)) hp->ple_mult[i] = (uint64_t)x;
        else FAIL("bad engram multiplier\n");
    }
    for (uint32_t c = 0; c < ne * nc; ++c) {
        int64_t o, p;
        if (!gzla_gguf_arr_i64(&offs, c, &o) || !gzla_gguf_arr_i64(&primes, c, &p) || p < 2 || o < 0 ||
            (uint64_t)o + (uint64_t)p > INT32_MAX)
            FAIL("engram head %u: bucket range out of range\n", c);
        hp->ple_off[c] = (uint32_t)o;
        hp->ple_prime[c] = (uint32_t)p;
        if ((uint64_t)o + (uint64_t)p > rows) rows = (uint64_t)o + (uint64_t)p;
    }
    hp->ple_rows = rows;
    hp->token_map = malloc(map.count * sizeof(int64_t));
    if (!hp->token_map) { rc = -ENOMEM; goto out; }
    hp->n_token_map = (uint32_t)map.count;
    for (uint64_t i = 0; i < map.count; ++i)
        if (!gzla_gguf_arr_i64(&map, i, &hp->token_map[i])) FAIL("bad engram token map\n");
    uint64_t pad;
    if (!gzla_gguf_get_u64(g, KEY("engram.pad_token_id"), &pad) || pad >= hp->n_token_map)
        FAIL("engram pad token id missing or out of range\n");
    hp->engram_pad = hp->token_map[(uint32_t)pad];
    LOGV("engram: %u modules, ngram %u x %u heads, %u x %u rows/token, table rows >= %" PRIu64 "\n",
         ne, ng, hp->heads_per_ngram, nc, hp->ple_dim, rows);
out:
    return rc;
}

int ds41_hparams_load(ds41_hparams_t *hp, const gzla_gguf_t *g, bool verbose) {
    int rc = 0;
    memset(hp, 0, sizeof(*hp));
    if (strcmp(g->arch, "deepseek41") != 0) {
        fprintf(stderr, "[ds41] general.architecture is '%s', expected 'deepseek41'\n", g->arch);
        return -EINVAL;
    }
    /* Read the architecture's own keys. In particular, dspark.expert_count
     * and dspark.expert_used_count are for a different graph. */
    READ_U32(n_layer, "block_count");
    READ_U32(n_embd, "embedding_length");
    READ_U32(n_head, "attention.head_count");
    READ_U32(head_dim, "attention.key_length");
    READ_U32(q_lora, "attention.q_lora_rank");
    READ_U32(o_groups, "attention.output_group_count");
    READ_U32(o_lora, "attention.output_lora_rank");
    READ_U32(hc, "hyper_connection.count");
    READ_U32(hc_iters, "hyper_connection.sinkhorn_iterations");
    READ_U32(n_expert, "expert_count");
    READ_U32(n_expert_shared, "expert_shared_count");
    READ_U32(n_expert_used, "expert_used_count");
    READ_U32(gating, "expert_gating_func");
    READ_U32(n_rot, "rope.dimension_count");
    READ_U32(n_swa, "attention.sliding_window");
    READ_U32(idx_heads, "attention.indexer.head_count");
    READ_U32(idx_dim, "attention.indexer.key_length");
    READ_U32(idx_topk, "attention.indexer.top_k");
    READ_F32(rms_eps, "attention.layer_norm_rms_epsilon");
    READ_F32(hc_eps, "hyper_connection.epsilon");
    READ_F32(w_scale, "expert_weights_scale");
    if (!gzla_gguf_get_bool(g, KEY("expert_weights_norm"), &hp->w_norm)) FAIL("missing expert_weights_norm\n");
    uint64_t value;
    if (!gzla_gguf_get_u64(g, KEY("attention.head_count_kv"), &value) || value != 1 ||
        !gzla_gguf_get_u64(g, KEY("attention.value_length"), &value) || value != hp->head_dim ||
        !gzla_gguf_get_u64(g, KEY("hash_layer_count"), &value) || value != 0)
        FAIL("expected a single shared K=V head and no hash-routed experts\n");
    if (hp->n_layer > DS41_MAX_LAYERS || lt(g, hp->n_layer, "attn_norm.weight"))
        FAIL("invalid block_count\n");
    if (hp->hc != DS41_HC || hp->rms_eps <= 0 || hp->hc_eps <= 0 || hp->idx_dim < hp->n_rot ||
        (uint64_t)hp->n_embd * (DS41_HC + 1) > UINT32_MAX ||
        (uint64_t)hp->n_head * hp->head_dim > UINT32_MAX ||
        (uint64_t)hp->o_groups * hp->o_lora > UINT32_MAX ||
        (uint64_t)hp->idx_heads * hp->idx_dim > UINT32_MAX ||
        (uint64_t)hp->idx_topk + hp->n_swa >= UINT32_MAX)
        FAIL("invalid attention or hyper-connection geometry\n");
    const gzla_gguf_tensor_t *emb = gzla_gguf_find(g, "token_embd.weight");
    hp->n_vocab = g->n_vocab;
    if (!g->bpe) FAIL("missing DS4.1 tokenizer merges\n");
    if (!emb || !hp->n_vocab || emb->ne[0] != hp->n_embd || emb->ne[1] != hp->n_vocab ||
        emb->ne[2] != 1 || emb->ne[3] != 1) FAIL("token embedding disagrees with vocabulary or embedding length\n");

    gzla_gguf_array_t widths;
    if (gzla_gguf_get_arr(g, KEY("expert_feed_forward_length"), &widths)) {
        if (widths.count < hp->n_layer) FAIL("missing expert layer width\n");
        for (uint32_t i = 0; i < hp->n_layer; ++i) {
            int64_t width;
            if (!gzla_gguf_arr_i64(&widths, i, &width) || width <= 0 || width > UINT32_MAX ||
                (i && width != hp->n_ff_exp)) FAIL("expected uniform expert widths\n");
            hp->n_ff_exp = (uint32_t)width;
        }
    } else {
        READ_U32(n_ff_exp, "expert_feed_forward_length");
    }
    if (!layer_floats(g, KEY("swiglu_clamp_exp"), hp->clamp_exp, hp->n_layer)) FAIL("bad expert clamp\n");
    if (!gzla_gguf_has_key(g, KEY("swiglu_clamp_shexp")))
        memcpy(hp->clamp_shexp, hp->clamp_exp, sizeof(hp->clamp_exp));
    else if (!layer_floats(g, KEY("swiglu_clamp_shexp"), hp->clamp_shexp, hp->n_layer))
        FAIL("bad shared expert clamp\n");

    const char *scaling;
    size_t len;
    if (!gzla_gguf_get_str(g, KEY("rope.scaling.type"), &scaling, &len) || len != 4 || memcmp(scaling, "yarn", 4))
        FAIL("expected YaRN scaling\n");
    READ_F32(rope_base, "rope.freq_base");
    READ_F32(comp_rope_base, "attention.compress_rope_freq_base");
    READ_F32(yarn_factor, "rope.scaling.factor");
    READ_U32(yarn_orig_ctx, "rope.scaling.original_context_length");
    READ_F32(yarn_beta_fast, "rope.scaling.yarn_beta_fast");
    READ_F32(yarn_beta_slow, "rope.scaling.yarn_beta_slow");
    hp->yarn_ext = 1.0f;
    if (hp->rope_base <= 1 || hp->comp_rope_base <= 1 || hp->yarn_factor <= 0 ||
        hp->yarn_beta_fast <= 0 || hp->yarn_beta_slow <= 0) FAIL("invalid RoPE parameters\n");

    /* Compression ratios may include unused draft layers beyond block_count. */
    gzla_gguf_array_t ratios;
    bool kv_source[DS41_MAX_LAYERS] = {0}, idx_source[DS41_MAX_LAYERS] = {0};
    if (!gzla_gguf_get_arr(g, KEY("attention.compress_ratios"), &ratios) || ratios.count < hp->n_layer ||
        !sources(g, KEY("attention.kv_source_layers"), hp->n_layer, kv_source) ||
        !sources(g, KEY("attention.indexer.source_layers"), hp->n_layer, idx_source))
        FAIL("missing compression metadata or invalid source layer\n");
    int32_t last_kv = -1, last_idx = -1;
    for (uint32_t il = 0; il < hp->n_layer; ++il) {
        int64_t ratio;
        if (!gzla_gguf_arr_i64(&ratios, il, &ratio) || ratio < 0 || ratio > 2) FAIL("bad ratio at layer %u\n", il);
        hp->ratio[il] = (uint32_t)ratio;
        bool is_kv = kv_source[il], is_idx = idx_source[il];
        if (!lt(g, il, "attn_norm.weight") || is_kv != (lt(g, il, "attn_compressor_kv.weight") != NULL) ||
            is_idx != (lt(g, il, "indexer.attn_q_b.weight") != NULL))
            FAIL("layer %u: source-layer metadata disagrees with tensors\n", il);
        if ((is_kv || is_idx) && hp->ratio[il] == 0) FAIL("source layer %u has compress ratio 0\n", il);
        if (is_kv) last_kv = (int32_t)il;
        if (is_idx) last_idx = (int32_t)il;
        hp->kv_src[il] = hp->topk_src[il] = -1;
        if (!hp->ratio[il]) continue;
        if (last_kv < 0 || last_idx < last_kv || hp->ratio[last_kv] != hp->ratio[il] ||
            hp->ratio[last_idx] != hp->ratio[il])
            FAIL("layer %u: ratio %u without a matching kv/index source\n", il, hp->ratio[il]);
        hp->kv_src[il] = last_kv;
        hp->topk_src[il] = last_idx;
        if (is_kv && (!lt(g, il, "attn_compressor_norm.weight") || !lt(g, il, "indexer.attn_k.weight") ||
                      !lt(g, il, "indexer.k_norm.weight") ||
                      (hp->ratio[il] > 1) != (lt(g, il, "attn_compressor_gate.weight") != NULL)))
            FAIL("layer %u: compressor tensors incomplete\n", il);
    }

    hp->cand_src = -1;
    if (gzla_gguf_has_key(g, KEY("attention.indexer.candidate_source_layer"))) {
        int64_t cs;
        if (!gzla_gguf_get_i64(g, KEY("attention.indexer.candidate_source_layer"), &cs) ||
            cs < -1 || cs >= hp->n_layer) FAIL("invalid candidate source layer\n");
        hp->cand_src = (int32_t)cs;
    }
    if (hp->cand_src >= 0) {
        READ_U32(cand_bs, "attention.indexer.candidate_block_size");
        READ_U32(cand_topk, "attention.indexer.candidate_top_k_blocks");
        if (hp->cand_bs > INT32_MAX) FAIL("candidate block size too large\n");
        int32_t cs = hp->cand_src;
        if ((uint32_t)cs >= hp->n_layer || hp->topk_src[cs] != cs || !hp->cand_bs || !hp->cand_topk)
            FAIL("invalid candidate selection\n");
        for (uint32_t il = (uint32_t)cs + 1; il < hp->n_layer; ++il)
            if (hp->topk_src[il] == (int32_t)il && hp->ratio[il] != hp->ratio[cs])
                FAIL("candidate consumers must share the source's compress ratio\n");
    }

    /* Engram */
    for (uint32_t il = 0; il < hp->n_layer; ++il) {
        hp->engram_of[il] = -1;
        if (!lt(g, il, "engram_kv.weight")) continue;
        if (hp->n_engram >= DS41_MAX_ENGRAM) FAIL("too many engram layers\n");
        if (!lt(g, il, "engram_gate.weight")) FAIL("layer %u: engram_gate missing\n", il);
        hp->engram_of[il] = (int32_t)hp->n_engram;
        hp->engram_layer[hp->n_engram++] = (int32_t)il;
    }
    gzla_gguf_array_t ple;
    if (hp->n_engram || gzla_gguf_has_key(g, KEY("ple.layers"))) {
        if (!gzla_gguf_get_arr(g, KEY("ple.layers"), &ple) || ple.count != hp->n_engram)
            FAIL("Engram layer count disagrees with tensors\n");
        for (uint32_t i = 0; i < hp->n_engram; ++i) {
            int64_t layer;
            if (!gzla_gguf_arr_i64(&ple, i, &layer) || layer != hp->engram_layer[i])
                FAIL("Engram layers must match the tensor order\n");
        }
        if (hp->n_engram && (rc = load_engram(hp, g, verbose))) goto out;
    }

    hp->bos = g->bos_token_id;
    hp->eos = g->eos_token_id;

    /* geometry checks the kernels rely on */
    if (hp->n_embd % 256 || hp->head_dim % 32 || hp->n_rot % 2 || hp->n_rot > 2 * DS41_ROPE_MAX ||
        hp->n_rot > hp->head_dim || hp->q_lora % 32 || hp->o_lora % 32 || hp->n_head % hp->o_groups ||
        hp->n_ff_exp % 32 || !hp->n_expert_used || hp->n_expert_used > DS41_MAX_TOPK ||
        hp->n_expert_used > hp->n_expert || !hp->n_swa || hp->n_expert_shared != 1 ||
        hp->gating != DS41_GATING_SQRT_SOFTPLUS)
        FAIL("unsupported geometry (D %u, head %u, rot %u, experts %u/%u, gating %u)\n", hp->n_embd,
             hp->head_dim, hp->n_rot, hp->n_expert_used, hp->n_expert, hp->gating);
    LOGV("L=%u D=%u vocab=%u H=%u hd=%u rot=%u q_lora=%u groups=%u x %u swa=%u E=%u/%u F=%u "
         "idx %u x %u top %u cand %d\n", hp->n_layer, hp->n_embd, hp->n_vocab, hp->n_head, hp->head_dim,
         hp->n_rot, hp->q_lora, hp->o_groups, hp->o_lora, hp->n_swa, hp->n_expert_used, hp->n_expert,
         hp->n_ff_exp, hp->idx_heads, hp->idx_dim, hp->idx_topk, hp->cand_src);
out:
    if (rc) ds41_hparams_free(hp);
    return rc;
}

/* ---- shard plan ----------------------------------------------------------------- */

int ds41_shard_plan(ds41_shard_t *sh, const ds41_hparams_t *hp, const gzla_gguf_t *g, int rank, int world) {
    if ((world != 1 && world != 2) || rank < 0 || rank >= world) return -EINVAL;
    memset(sh, 0, sizeof(*sh));
    sh->rank = rank;
    sh->world = world;
    if (hp->o_groups % (uint32_t)world || hp->n_expert % (uint32_t)world) return -EINVAL;
    sh->n_group = hp->o_groups / (uint32_t)world;
    sh->group0 = sh->n_group * (uint32_t)rank;
    sh->n_head = hp->n_head / (uint32_t)world;
    sh->head0 = sh->n_head * (uint32_t)rank;
    sh->n_e = hp->n_expert / (uint32_t)world;
    sh->e0 = sh->n_e * (uint32_t)rank;
    const uint32_t F = hp->n_ff_exp * hp->n_expert_shared;
    for (uint32_t il = 0; il < hp->n_layer; ++il) {
        if (world == 1) { sh->sh0[il] = 0; sh->sh1[il] = F; continue; }
        const gzla_gguf_tensor_t *d = lt(g, il, "ffn_down_shexp.weight");
        uint32_t blk = d ? gq_block_elems(d->type) : 0;
        if (!blk) return -EINVAL;
        uint32_t split = F / 2 / blk * blk;
        if (!split) return -EINVAL;
        sh->sh0[il] = rank ? split : 0;
        sh->sh1[il] = rank ? F : split;
    }
    /* o_b column slices must be block aligned in every layer */
    for (uint32_t il = 0; il < hp->n_layer; ++il) {
        const gzla_gguf_tensor_t *ob = lt(g, il, "attn_output_b.weight");
        uint32_t blk = ob ? gq_block_elems(ob->type) : 0;
        if (!blk || (sh->group0 * hp->o_lora) % blk || (sh->n_group * hp->o_lora) % blk) return -EINVAL;
    }
    return 0;
}

/* ---- weight views ---------------------------------------------------------------- */

/* Rows [r0, r0+nr), columns [k0, k0+nk), matrices [m0, m0+nm) of tensor t. */
static int view(ds41_wv_t *w, const gzla_gguf_tensor_t *t, uint64_t r0, uint64_t nr, uint64_t k0, uint64_t nk,
                uint64_t m0, uint64_t nm) {
    memset(w, 0, sizeof(*w));
    if (!t) return -ENOENT;
    uint32_t blk = t->type == GQ_F32 || t->type == GQ_BF16 ? 1 : gq_block_elems(t->type);
    if (!gq_type_supported(t->type) || r0 + nr > t->ne[1] || k0 + nk > t->ne[0] || m0 + nm > t->ne[2] || k0 % blk || nk % blk || !nk)
        return -EINVAL;
    w->type = t->type;
    w->K = (uint32_t)nk;
    w->M = (uint32_t)nr;
    w->n_mat = (uint32_t)nm;
    w->row_bytes = gq_row_bytes(t->type, t->ne[0]);
    w->mat_bytes = w->row_bytes * t->ne[1];
    w->data = (const uint8_t *)t->data + m0 * w->mat_bytes + r0 * w->row_bytes + gq_row_bytes(t->type, k0);
    return 0;
}

static int full(ds41_wv_t *w, const gzla_gguf_tensor_t *t) {
    return t ? view(w, t, 0, t->ne[1], 0, t->ne[0], 0, t->ne[2]) : -ENOENT;
}

static int expect(const gzla_gguf_tensor_t *t, uint64_t k, uint64_t m, uint64_t e, const char *name, uint32_t il) {
    if (!t) {
        fprintf(stderr, "[ds41] blk.%u.%s missing\n", il, name);
        return -ENOENT;
    }
    if (t->ne[0] != k || t->ne[1] != m || t->ne[2] != e || t->ne[3] != 1) {
        fprintf(stderr, "[ds41] %s has shape [%" PRIu64 ", %" PRIu64 ", %" PRIu64 ", %" PRIu64 "], expected "
                "[%" PRIu64 ", %" PRIu64 ", %" PRIu64 ", 1]\n", t->name, t->ne[0], t->ne[1], t->ne[2], t->ne[3], k, m, e);
        return -EINVAL;
    }
    return 0;
}

int ds41_weights_bind(ds41_weights_t *w, const ds41_hparams_t *hp, const ds41_shard_t *sh, const gzla_gguf_t *g) {
    memset(w, 0, sizeof(*w));
    const uint64_t D = hp->n_embd, HD = hp->head_dim, F = hp->n_ff_exp, E = hp->n_expert;
    int rc;
#define T(name) lt(g, il, name)
#define CHECK(name, k, m, e) do { if ((rc = expect(T(name), k, m, e, name, il))) return rc; } while (0)
#define BIND(dst, expr) do { if ((rc = (expr))) { \
        fprintf(stderr, "[ds41] blk.%u: cannot bind %s (%d)\n", il, #dst, rc); return rc; } } while (0)
    for (uint32_t il = 0; il < hp->n_layer; ++il) {
        ds41_layer_wv_t *L = &w->l[il];
        CHECK("attn_norm.weight", D, 1, 1);
        CHECK("attn_sinks.weight", hp->n_head, 1, 1);
        CHECK("attn_q_a.weight", D, hp->q_lora, 1);
        CHECK("attn_q_a_norm.weight", hp->q_lora, 1, 1);
        CHECK("attn_q_b.weight", hp->q_lora, hp->n_head * HD, 1);
        CHECK("attn_kv.weight", D, HD, 1);
        CHECK("attn_kv_a_norm.weight", HD, 1, 1);
        CHECK("attn_output_a.weight", hp->n_head * HD / hp->o_groups, (uint64_t)hp->o_groups * hp->o_lora, 1);
        CHECK("attn_output_b.weight", (uint64_t)hp->o_groups * hp->o_lora, D, 1);
        CHECK("hc_attn_fn.weight", 4 * D, DS41_HC_MIX, 1);
        CHECK("hc_attn_base.weight", DS41_HC_MIX, 1, 1);
        CHECK("hc_attn_scale.weight", 3, 1, 1);
        CHECK("hc_ffn_fn.weight", 4 * D, DS41_HC_MIX, 1);
        CHECK("hc_ffn_base.weight", DS41_HC_MIX, 1, 1);
        CHECK("hc_ffn_scale.weight", 3, 1, 1);
        CHECK("ffn_norm.weight", D, 1, 1);
        CHECK("ffn_gate_inp.weight", D, E, 1);
        CHECK("exp_probs_b.bias", E, 1, 1);
        CHECK("ffn_gate_exps.weight", D, F, E);
        CHECK("ffn_up_exps.weight", D, F, E);
        CHECK("ffn_down_exps.weight", F, D, E);
        CHECK("ffn_gate_shexp.weight", D, F, 1);
        CHECK("ffn_up_shexp.weight", D, F, 1);
        CHECK("ffn_down_shexp.weight", F, D, 1);
        if (T("attn_norm.weight")->type != GQ_F32 || T("attn_sinks.weight")->type != GQ_F32 ||
            T("attn_q_a_norm.weight")->type != GQ_F32 || T("attn_kv_a_norm.weight")->type != GQ_F32 ||
            T("hc_attn_fn.weight")->type != GQ_F32 || T("hc_ffn_fn.weight")->type != GQ_F32 ||
            T("hc_attn_base.weight")->type != GQ_F32 || T("hc_attn_scale.weight")->type != GQ_F32 ||
            T("hc_ffn_base.weight")->type != GQ_F32 || T("hc_ffn_scale.weight")->type != GQ_F32 ||
            T("ffn_norm.weight")->type != GQ_F32 || T("ffn_gate_inp.weight")->type != GQ_F32 ||
            T("exp_probs_b.bias")->type != GQ_F32) {
            fprintf(stderr, "[ds41] blk.%u: norms, mHC and router tensors must be F32\n", il);
            return -EINVAL;
        }
        BIND(attn_norm, full(&L->attn_norm, T("attn_norm.weight")));
        BIND(sinks, full(&L->sinks, T("attn_sinks.weight")));
        BIND(q_a, full(&L->q_a, T("attn_q_a.weight")));
        BIND(q_a_norm, full(&L->q_a_norm, T("attn_q_a_norm.weight")));
        BIND(q_b, view(&L->q_b, T("attn_q_b.weight"), sh->head0 * HD, sh->n_head * HD, 0, hp->q_lora, 0, 1));
        BIND(kv, full(&L->kv, T("attn_kv.weight")));
        BIND(kv_norm, full(&L->kv_norm, T("attn_kv_a_norm.weight")));
        BIND(o_a, view(&L->o_a, T("attn_output_a.weight"), (uint64_t)sh->group0 * hp->o_lora,
                       (uint64_t)sh->n_group * hp->o_lora, 0, hp->n_head * HD / hp->o_groups, 0, 1));
        BIND(o_b, view(&L->o_b, T("attn_output_b.weight"), 0, D, (uint64_t)sh->group0 * hp->o_lora,
                       (uint64_t)sh->n_group * hp->o_lora, 0, 1));
        BIND(hc_attn_fn, full(&L->hc_attn_fn, T("hc_attn_fn.weight")));
        BIND(hc_attn_base, full(&L->hc_attn_base, T("hc_attn_base.weight")));
        BIND(hc_attn_scale, full(&L->hc_attn_scale, T("hc_attn_scale.weight")));
        BIND(hc_ffn_fn, full(&L->hc_ffn_fn, T("hc_ffn_fn.weight")));
        BIND(hc_ffn_base, full(&L->hc_ffn_base, T("hc_ffn_base.weight")));
        BIND(hc_ffn_scale, full(&L->hc_ffn_scale, T("hc_ffn_scale.weight")));
        if (hp->kv_src[il] == (int32_t)il) {
            CHECK("attn_compressor_kv.weight", D, HD, 1);
            CHECK("attn_compressor_norm.weight", HD, 1, 1);
            CHECK("indexer.attn_k.weight", HD, hp->idx_dim, 1);
            CHECK("indexer.k_norm.weight", hp->idx_dim, 1, 1);
            if (T("attn_compressor_norm.weight")->type != GQ_F32 ||
                T("indexer.k_norm.weight")->type != GQ_F32) {
                fprintf(stderr, "[ds41] blk.%u: compressor and indexer norms must be F32\n", il);
                return -EINVAL;
            }
            BIND(comp_kv, full(&L->comp_kv, T("attn_compressor_kv.weight")));
            BIND(comp_norm, full(&L->comp_norm, T("attn_compressor_norm.weight")));
            BIND(idx_k, full(&L->idx_k, T("indexer.attn_k.weight")));
            BIND(idx_k_norm, full(&L->idx_k_norm, T("indexer.k_norm.weight")));
            if (hp->ratio[il] > 1) {
                CHECK("attn_compressor_gate.weight", D, HD, 1);
                BIND(comp_gate, full(&L->comp_gate, T("attn_compressor_gate.weight")));
            }
        }
        if (hp->ratio[il] && hp->topk_src[il] == (int32_t)il) {
            CHECK("indexer.attn_q_b.weight", hp->q_lora, (uint64_t)hp->idx_heads * hp->idx_dim, 1);
            CHECK("indexer.proj.weight", D, hp->idx_heads, 1);
            BIND(idx_q_b, full(&L->idx_q_b, T("indexer.attn_q_b.weight")));
            BIND(idx_proj, full(&L->idx_proj, T("indexer.proj.weight")));
        }
        if (hp->engram_of[il] >= 0) {
            CHECK("engram_kv.weight", (uint64_t)hp->ple_cols * hp->ple_dim, D * (DS41_HC + 1), 1);
            CHECK("engram_gate.weight", D, DS41_HC, 1);
            if (T("engram_gate.weight")->type != GQ_F32) return -EINVAL;
            BIND(engram_kv, full(&L->engram_kv, T("engram_kv.weight")));
            BIND(engram_gate, full(&L->engram_gate, T("engram_gate.weight")));
        }
        BIND(ffn_norm, full(&L->ffn_norm, T("ffn_norm.weight")));
        BIND(gate_inp, full(&L->gate_inp, T("ffn_gate_inp.weight")));
        BIND(exp_bias, full(&L->exp_bias, T("exp_probs_b.bias")));
        BIND(gate_exps, view(&L->gate_exps, T("ffn_gate_exps.weight"), 0, F, 0, D, sh->e0, sh->n_e));
        BIND(up_exps, view(&L->up_exps, T("ffn_up_exps.weight"), 0, F, 0, D, sh->e0, sh->n_e));
        BIND(down_exps, view(&L->down_exps, T("ffn_down_exps.weight"), 0, D, 0, F, sh->e0, sh->n_e));
        BIND(gate_sh, view(&L->gate_sh, T("ffn_gate_shexp.weight"), sh->sh0[il], sh->sh1[il] - sh->sh0[il], 0, D, 0, 1));
        BIND(up_sh, view(&L->up_sh, T("ffn_up_shexp.weight"), sh->sh0[il], sh->sh1[il] - sh->sh0[il], 0, D, 0, 1));
        BIND(down_sh, view(&L->down_sh, T("ffn_down_shexp.weight"), 0, D, sh->sh0[il], sh->sh1[il] - sh->sh0[il], 0, 1));
    }
#undef T
#undef CHECK
#undef BIND
    if ((rc = full(&w->tok_embd, gzla_gguf_find(g, "token_embd.weight")))) return rc;
    if (sh->rank == 0) {
        const gzla_gguf_tensor_t *on = gzla_gguf_find(g, "output_norm.weight"), *o = gzla_gguf_find(g, "output.weight");
        if (!on || on->type != GQ_F32 || expect(on, D, 1, 1, "output_norm", 0) ||
            expect(o, D, hp->n_vocab, 1, "output", 0)) {
            fprintf(stderr, "[ds41] output / output_norm missing or misshapen\n");
            return -EINVAL;
        }
        if ((rc = full(&w->out_norm, on)) || (rc = full(&w->output, o))) return rc;
        if (hp->n_engram) {
            const gzla_gguf_tensor_t *p = gzla_gguf_find(g, "per_layer_token_embd.weight");
            if (!p || p->ne[0] != hp->ple_dim || p->ne[1] < hp->ple_rows || p->ne[2] != 1 || p->ne[3] != 1) {
                fprintf(stderr, "[ds41] rank 0 needs per_layer_token_embd.weight (%u x >= %" PRIu64 " rows)\n",
                        hp->ple_dim, hp->ple_rows);
                return -ENOENT;
            }
            if ((rc = full(&w->ple, p))) return rc;
        }
    }
    return 0;
}

uint64_t ds41_geometry_tag(const ds41_hparams_t *hp, const gzla_gguf_t *g, uint32_t max_ctx) {
    uint64_t h = 1469598103934665603ull;
#define MIX(v) do { uint64_t v_ = (uint64_t)(v); for (int b_ = 0; b_ < 8; ++b_) { \
        h ^= (v_ >> (8 * b_)) & 0xffu; h *= 1099511628211ull; } } while (0)
    /* Equal shapes can still run different math. Hash effective parameters
     * explicitly, excluding pointers and C structure padding. */
#define MIXF(v) do { uint32_t bits_; memcpy(&bits_, &(v), sizeof(bits_)); MIX(bits_); } while (0)
    MIX(GZLA_ABI_HASH); MIX(max_ctx);
    MIX(hp->n_layer); MIX(hp->n_embd); MIX(hp->n_vocab); MIX(hp->n_head); MIX(hp->head_dim);
    MIX(hp->n_expert); MIX(hp->n_expert_used); MIX(hp->n_ff_exp); MIX(hp->n_engram); MIX(hp->ple_cols);
    MIX(hp->ple_dim); MIX(hp->idx_topk); MIX(hp->cand_src); MIX(hp->n_swa);
    MIX(hp->hc); MIX(hp->hc_iters); MIXF(hp->hc_eps); MIXF(hp->rms_eps);
    MIX(hp->n_rot); MIX(hp->q_lora); MIX(hp->o_groups); MIX(hp->o_lora);
    MIX(hp->idx_heads); MIX(hp->idx_dim); MIX(hp->cand_bs); MIX(hp->cand_topk);
    MIXF(hp->rope_base); MIXF(hp->comp_rope_base); MIX(hp->yarn_orig_ctx);
    MIXF(hp->yarn_factor); MIXF(hp->yarn_ext); MIXF(hp->yarn_beta_fast); MIXF(hp->yarn_beta_slow);
    MIX(hp->n_expert_shared); MIX(hp->gating); MIX(hp->w_norm); MIXF(hp->w_scale);
    for (uint32_t i = 0; i < hp->n_layer; ++i) {
        MIX(hp->ratio[i]); MIX(hp->kv_src[i]); MIX(hp->topk_src[i]); MIX(hp->engram_of[i]);
        MIXF(hp->clamp_exp[i]); MIXF(hp->clamp_shexp[i]);
    }
    MIX(hp->ngram); MIX(hp->heads_per_ngram); MIX(hp->engram_pad); MIX(hp->n_token_map);
    for (uint32_t i = 0; i < hp->n_token_map; ++i) MIX(hp->token_map[i]);
    for (uint32_t i = 0; i < hp->n_engram * hp->ngram; ++i) MIX(hp->ple_mult[i]);
    for (uint32_t i = 0; i < hp->n_engram * hp->ple_cols; ++i) {
        MIX(hp->ple_prime[i]); MIX(hp->ple_off[i]);
    }
    for (uint32_t i = 0; i < g->n_tensors; ++i) {
        const gzla_gguf_tensor_t *t = &g->tensors[i];
        if (!strcmp(t->name, "per_layer_token_embd.weight")) continue;
        for (const char *c = t->name; *c; ++c) MIX((unsigned char)*c);
        MIX(t->type); MIX(t->ne[0]); MIX(t->ne[1]); MIX(t->ne[2]);
    }
#undef MIXF
#undef MIX
    return h;
}

/* ---- RoPE (ggml rope_yarn, GGML_ROPE_TYPE_NORMAL adjacent pairs) -------------------------------- */

static float yarn_corr_dim(uint32_t n_dims, uint32_t n_ctx_orig, float n_rot, float base) {
    return (float)n_dims * logf((float)n_ctx_orig / (n_rot * 2.0f * (float)M_PI)) / (2.0f * logf(base));
}

void ds41_rope_table(const ds41_hparams_t *hp, bool comp, int64_t pos, float *cs) {
    const uint32_t n = hp->n_rot, half = n / 2;
    const float base = comp ? hp->comp_rope_base : hp->rope_base;
    const float fscale = comp ? 1.0f / hp->yarn_factor : 1.0f;
    const float ext = comp ? hp->yarn_ext : 0.0f;
    float corr0 = 0.0f, corr1 = 0.0f, mscale = 1.0f;
    if (ext != 0.0f) {
        float lo = floorf(yarn_corr_dim(n, hp->yarn_orig_ctx, hp->yarn_beta_fast, base));
        float hi = ceilf(yarn_corr_dim(n, hp->yarn_orig_ctx, hp->yarn_beta_slow, base));
        corr0 = lo > 0.0f ? lo : 0.0f;
        corr1 = hi < (float)(n - 1) ? hi : (float)(n - 1);
        /* dsv4_rope_attn_factor cancels the YaRN magnitude correction */
        float attn_factor = 1.0f / (1.0f + 0.1f * logf(1.0f / fscale));
        mscale = attn_factor * (1.0f + 0.1f * logf(1.0f / fscale));
    }
    const float theta_scale = powf(base, -2.0f / (float)n);
    float theta = (float)pos;
    for (uint32_t i = 0; i < half; ++i) {
        float extrap = theta, interp = fscale * theta, t = interp;
        if (ext != 0.0f) {
            float y = ((float)i - corr0) / fmaxf(0.001f, corr1 - corr0);
            float ramp = (1.0f - fminf(1.0f, fmaxf(0.0f, y))) * ext;
            t = interp * (1.0f - ramp) + extrap * ramp;
        }
        cs[i] = cosf(t) * mscale;
        cs[half + i] = sinf(t) * mscale;
        theta *= theta_scale;
    }
}

void ds41_rope_normal(float *x, const float *cs, uint32_t n_rot, uint32_t inverse) {
    const uint32_t half = n_rot / 2;
    for (uint32_t i = 0; i < half; ++i) ds41_rope_pair(&x[2 * i], &x[2 * i + 1], cs[i], cs[half + i], inverse);
}

/* ---- Engram ------------------------------------------------------------------------ */

#define ENGRAM_DEAD (-1)

static int64_t engram_cid(const ds41_hparams_t *hp, int32_t t) {
    return t < 0 || (uint32_t)t >= hp->n_token_map ? ENGRAM_DEAD : hp->token_map[t];
}

void ds41_engram_hash(const ds41_hparams_t *hp, uint32_t e, int32_t tok, const int32_t *prev, int64_t pos,
                      int32_t *out) {
    const uint32_t ng = hp->ngram, nh = hp->heads_per_ngram, nc = hp->ple_cols;
    const uint64_t *mult = hp->ple_mult + (size_t)e * ng;
    const uint32_t *primes = hp->ple_prime + (size_t)e * nc, *offs = hp->ple_off + (size_t)e * nc;
    const uint64_t pad = (uint64_t)hp->engram_pad;
    uint64_t toks[DS41_MAX_NGRAM];
    int64_t c = engram_cid(hp, tok);
    bool blocked = c == ENGRAM_DEAD;
    toks[0] = blocked ? pad : (uint64_t)c;
    for (uint32_t s = 1; s < ng; ++s) {
        c = pos - (int64_t)s < 0 ? ENGRAM_DEAD : engram_cid(hp, prev[s - 1]);
        blocked = blocked || c == ENGRAM_DEAD;
        toks[s] = blocked ? pad : (uint64_t)c;
    }
    uint64_t rolling = toks[0] * mult[0];
    for (uint32_t o = 1; o < ng; ++o) {
        rolling ^= toks[o] * mult[o];
        for (uint32_t h = 0; h < nh; ++h) {
            const uint32_t col = (o - 1) * nh + h;
            out[col] = (int32_t)(rolling % primes[col] + offs[col]);
        }
    }
}

int ds41_engram_rows(const ds41_hparams_t *hp, const ds41_wv_t *ple, int32_t tok, const int32_t *prev, int64_t pos,
                     float *rows) {
    if (!ple->data) return -ENOENT;
    int32_t ids[DS41_MAX_PLE_COLS];
    for (uint32_t e = 0; e < hp->n_engram; ++e) {
        ds41_engram_hash(hp, e, tok, prev, pos, ids);
        for (uint32_t c = 0; c < hp->ple_cols; ++c) {
            if ((uint32_t)ids[c] >= ple->M) return -ERANGE;
            int rc = gq_dequant_row(ple->type, ple->data + (uint64_t)ids[c] * ple->row_bytes,
                                    rows + ((size_t)e * hp->ple_cols + c) * hp->ple_dim, hp->ple_dim);
            if (rc) return rc;
        }
    }
    return 0;
}

/* ---- router / top-k ------------------------------------------------------------------ */

void ds41_route(const ds41_hparams_t *hp, const float *logits, const float *bias, int32_t *ids, float *weights) {
    const uint32_t E = hp->n_expert, k = hp->n_expert_used;
    float best[DS41_MAX_TOPK];
    for (uint32_t j = 0; j < k; ++j) { best[j] = -INFINITY; ids[j] = -1; }
    for (uint32_t e = 0; e < E; ++e) {
        float s = ds41_gate_score(logits[e], hp->gating) + bias[e];
        if (ids[k - 1] >= 0 && !(s > best[k - 1])) continue;
        uint32_t j = k - 1;
        while (j > 0 && (ids[j - 1] < 0 || s > best[j - 1])) {
            best[j] = best[j - 1];
            ids[j] = ids[j - 1];
            --j;
        }
        best[j] = s;
        ids[j] = (int32_t)e;
    }
    float sum = 0.0f;
    for (uint32_t j = 0; j < k; ++j) {
        weights[j] = ds41_gate_score(logits[ids[j]], hp->gating);
        sum += weights[j];
    }
    for (uint32_t j = 0; j < k; ++j)
        weights[j] = ds41_route_weight(weights[j], sum, hp->w_norm, k, hp->w_scale);
}

uint32_t ds41_topk(const float *score, uint32_t n, uint32_t k, int32_t *out) {
    if (k > n) k = n;
    if (!k) return 0;
    /* threshold = k-th largest key; take all above it, then ties in index order */
    uint32_t lo = 0, hi = UINT32_MAX;
    while (lo < hi) { /* largest t with count(key >= t) >= k */
        uint32_t mid = lo + (uint32_t)(((uint64_t)hi - lo + 1) / 2), cnt = 0;
        for (uint32_t i = 0; i < n; ++i) cnt += ds41_fkey(score[i]) >= mid;
        if (cnt >= k) lo = mid; else hi = mid - 1;
    }
    uint32_t above = 0;
    for (uint32_t i = 0; i < n; ++i) above += ds41_fkey(score[i]) > lo;
    uint32_t ties = k - above, m = 0;
    for (uint32_t i = 0; i < n; ++i) {
        uint32_t key = ds41_fkey(score[i]);
        if (key > lo || (key == lo && ties && ties--)) out[m++] = (int32_t)i;
    }
    return m;
}
