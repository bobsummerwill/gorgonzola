#define _GNU_SOURCE
#include "qwen4.h"
#include "abi_hash.h"

#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct gzla_qwen4_tp {
    gzla_tp_t *link;
    uint32_t first, count;
    gzla_hsaco_t mod;
    gzla_kernel_t k_tp_gu_q4, k_tp_gu_q8, k_tp_gu_q4k, k_tp_gu_q5k;
    gzla_kernel_t k_tp_dn_q4, k_tp_dn_q4a, k_tp_dn_q8, k_tp_dn_q5;
    gzla_kernel_t k_tp_combine;
} qwen_tp_t;

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static int dequant_tensor_to_f32_buf(const gzla_gguf_tensor_t *t, float *dst) {
    uint32_t K = (uint32_t)t->ne[0];
    uint64_t n_rows = 1;
    for (uint32_t d = 1; d < t->ndims; d++) n_rows *= t->ne[d];
    size_t rb = gzla_gguf_row_bytes(t->type, K);
    if (rb == 0) return -1;
    const uint8_t *sp = (const uint8_t *)t->data;
    for (uint64_t r = 0; r < n_rows; r++) {
        if (gzla_dequant_row(t->type, sp + r * rb, dst + r * (size_t)K, K) != 0) return -1;
    }
    return 0;
}

/* Only these layouts have both a decode and a prefill consumer. */
static bool dense_layout(uint32_t type, uint32_t K) {
    if (!K || K % 64u) return false; /* WMMA K tiles */
    switch (type) {
        case GGML_TYPE_F32: case GGML_TYPE_Q8_0: return true;
        case GGML_TYPE_Q4_0: return gzla_repack_q4_0_bytes(1, K) != 0;
        case GGML_TYPE_Q4_1: return K != 256 && gzla_repack_q4_1_bytes(1, K) != 0;
        default: return false;
    }
}

static bool expert_layout(const gzla_qwen4_hparams_t *h, uint32_t gate, uint32_t up, uint32_t down) {
    uint32_t D = h->n_embd, F = h->n_ff_exp, tk = h->n_expert_used;
    if (gate != up || !D || !F || D % 64 || F % 64 || !tk || tk > h->n_expert || h->n_expert > 512)
        return false;
    switch (gate) {
        case GGML_TYPE_Q4_0: if (D % 1024) return false; break;
        case GGML_TYPE_Q4_K: case GGML_TYPE_Q5_K: if (D % 256) return false; break;
        case GGML_TYPE_Q8_0: break;
        default: return false;
    }
    switch (down) {
        case GGML_TYPE_Q4_0: return F == 512 && !(tk & 1);
        case GGML_TYPE_Q4_1: return F == 512;
        case GGML_TYPE_Q5_1: case GGML_TYPE_Q8_0: return true;
        default: return false;
    }
}

static const gzla_gguf_tensor_t *lookup(const gzla_gguf_t *g, const char *prefix, const char *suffix) {
    char name[192];
    snprintf(name, sizeof(name), "%s%s", prefix, suffix);
    return gzla_gguf_find(g, name);
}

/* Validate the full triplet again at the allocation boundary. Both base
 * and draft GGUFs carry D, F, E and top-k (checked by MTP compatibility). */
static const char *expert_error(const gzla_gguf_t *g, const gzla_gguf_tensor_t *t) {
    const char *suffix = strstr(t->name, "ffn_");
    if (!suffix) return "unknown expert tensor";
    char prefix[sizeof(t->name)];
    size_t n = (size_t)(suffix - t->name);
    memcpy(prefix, t->name, n);
    prefix[n] = 0;
    const gzla_gguf_tensor_t *gate = lookup(g, prefix, "ffn_gate_exps.weight");
    const gzla_gguf_tensor_t *up   = lookup(g, prefix, "ffn_up_exps.weight");
    const gzla_gguf_tensor_t *down = lookup(g, prefix, "ffn_down_exps.weight");
    const gzla_qwen4_hparams_t *h = &g->hp;
    if (!gate || !up || !down || (t != gate && t != up && t != down))
        return "missing or unknown expert gate/up/down tensor";
    if (gate->ndims != 3 || up->ndims != 3 || down->ndims != 3 ||
        gate->ne[0] != h->n_embd || gate->ne[1] != h->n_ff_exp || gate->ne[2] != h->n_expert ||
        memcmp(gate->ne, up->ne, sizeof(gate->ne)) || down->ne[0] != h->n_ff_exp ||
        down->ne[1] != h->n_embd || down->ne[2] != h->n_expert)
        return "incompatible expert dimensions";
    if (!expert_layout(h, gate->type, up->type, down->type))
        return "unsupported expert gate/up/down types, dimensions or top-k";
    return NULL;
}

/* Shared by the actual loader and the offline inventory. */
static const char *plan_weight(const gzla_gguf_t *g, const gzla_gguf_tensor_t *t,
                               uint32_t *type, size_t *bytes) {
    const char *name = t->name;
    uint32_t K = t->ne[0];
    size_t row = gzla_gguf_row_bytes(t->type, K);
    if (!row || !t->nbytes || t->nbytes % row) return "invalid row or block size";
    size_t rows = t->nbytes / row;
    bool expert = strstr(name, "_exps.weight") != NULL;
    if (expert) {
        const char *error = expert_error(g, t);
        if (error) return error;
    }
    /* Float-pointer consumers, CPU embedding gathers and concatenated pairs. */
    bool direct = t->ndims == 1 || strstr(name, "norm") || strstr(name, "conv1d") ||
                  strstr(name, "ffn_gate_inp_shexp") || strstr(name, "token_embd.weight") ||
                  strstr(name, "ssm_beta.weight") || strstr(name, "ssm_alpha.weight") ||
                  strstr(name, "hc_attn_down.weight") || strstr(name, "hc_ffn_down.weight") ||
                  strstr(name, "hc_attn_inject.weight") || strstr(name, "hc_ffn_inject.weight");
    /* Short Q4 GEMVs cannot apply the 1/HC scale on HC down projections. */
    bool scaled_short = (K == 256 || K == 512) && strstr(name, "hc_") && strstr(name, "down") &&
                        (t->type == GGML_TYPE_Q4_0 || t->type == GGML_TYPE_Q4_1);
    bool native = expert || (!direct && !scaled_short && dense_layout(t->type, K)) ||
                  (!strcmp(name, "output.weight") && t->type == GGML_TYPE_Q6_K);
    *type = native ? t->type : GGML_TYPE_F32;
    *bytes = t->nbytes;
    if (*type == GGML_TYPE_Q4_0) *bytes = gzla_repack_q4_0_bytes(rows, K);
    if (*type == GGML_TYPE_Q4_1) *bytes = gzla_repack_q4_1_bytes(rows, K);
    if (!native && __builtin_mul_overflow(rows, (size_t)K * sizeof(float), bytes))
        return "F32 size overflow";
    return *bytes ? NULL : "unsupported repack size";
}

static int upload_weight(gzla_kfd_t *kfd, const gzla_gguf_t *g, const char *name,
                         gzla_gpu_weight_t *out, const qwen_tp_t *shard) {
    const gzla_gguf_tensor_t *t = gzla_gguf_find(g, name);
    if (!t) return -EINVAL;
    size_t bytes;
    const char *error = plan_weight(g, t, &out->type, &bytes);
    if (error) {
        fprintf(stderr, "[qwen4] refused %s: %s\n", name, error);
        return -EINVAL;
    }
    uint32_t K = t->ne[0];
    size_t rows = t->nbytes / gzla_gguf_row_bytes(t->type, K);
    const uint8_t *src = t->data;
    if (shard) {
        /* The GGUF and every supported native/repacked layout are contiguous
         * in the outer expert axis. Slice before touching or repacking rows. */
        if (t->ndims != 3 || t->ne[2] != 2u * shard->count || out->type != t->type) return -EINVAL;
        src += (t->nbytes / t->ne[2]) * shard->first;
        rows /= 2;
        bytes /= 2;
    }
    if (gzla_kfd_alloc(kfd, bytes, false, false, &out->buf)) return -1;
    if (out->type == GGML_TYPE_Q4_0) gzla_repack_q4_0_to_g32(src, out->buf.ptr, rows, K);
    else if (out->type == GGML_TYPE_Q4_1) gzla_repack_q4_1_to_g32a(src, out->buf.ptr, rows, K);
    else if (out->type == t->type) memcpy(out->buf.ptr, src, bytes);
    else if (dequant_tensor_to_f32_buf(t, out->buf.ptr)) return -EINVAL;
    gzla_kfd_flush_cpu_cache(out->buf.ptr, bytes);
    gzla_kfd_mark_cpu_write(kfd);
    return 0;
}

static int load_weight_tensor(gzla_kfd_t *kfd, const gzla_gguf_t *g,
                              const char *name, gzla_gpu_weight_t *out) {
    return upload_weight(kfd, g, name, out, NULL);
}

static int load_experts(gzla_qwen4_t *m, uint32_t il, const char *suffix, gzla_gpu_weight_t *out) {
    char name[128];
    snprintf(name, sizeof(name), "blk.%u.ffn_%s_exps.weight", il, suffix);
    return upload_weight(&m->kfd, &m->gguf, name, out, m->tp);
}

static int load_concat_pair_f32(gzla_kfd_t *kfd, const gzla_gguf_t *g,
                                const char *n_a, const char *n_b, gzla_gpu_weight_t *out) {
    const gzla_gguf_tensor_t *ta = gzla_gguf_find(g, n_a);
    const gzla_gguf_tensor_t *tb = gzla_gguf_find(g, n_b);
    if (!ta || !tb || ta->ndims != 2 || tb->ndims != 2 || ta->ne[0] != tb->ne[0]) {
        fprintf(stderr, "[qwen4] missing tensor pair: %s + %s\n", n_a, n_b);
        return -1;
    }
    uint64_t K  = ta->ne[0];
    uint64_t ma = (ta->ndims > 1) ? ta->ne[1] : 1;
    uint64_t mb = (tb->ndims > 1) ? tb->ne[1] : 1;
    if (ma + mb > SIZE_MAX / sizeof(float) / K) return -EINVAL;
    size_t nb = (size_t)(ma + mb) * (size_t)K * sizeof(float);
    if (gzla_kfd_alloc(kfd, nb, false, false, &out->buf) != 0) return -1;
    float *dst = (float *)out->buf.ptr;
    if (dequant_tensor_to_f32_buf(ta, dst) != 0 ||
        dequant_tensor_to_f32_buf(tb, dst + (size_t)ma * (size_t)K) != 0) {
        gzla_kfd_free(kfd, &out->buf);
        return -1;
    }
    gzla_kfd_flush_cpu_cache(out->buf.ptr, nb);
    gzla_kfd_mark_cpu_write(kfd);
    out->type = GGML_TYPE_F32;
    return 0;
}

static int load_hc_down_inject_prefixed(gzla_kfd_t *kfd, const gzla_gguf_t *g,
                                        const char *prefix, const char *kind, gzla_gpu_weight_t *out) {
    char n_fused[192], n_down[192], n_inj[192];
    snprintf(n_fused, sizeof(n_fused), "%shc_%s_down_inject.weight", prefix, kind);
    if (gzla_gguf_find(g, n_fused)) return load_weight_tensor(kfd, g, n_fused, out);
    snprintf(n_down, sizeof(n_down), "%shc_%s_down.weight", prefix, kind);
    snprintf(n_inj,  sizeof(n_inj),  "%shc_%s_inject.weight", prefix, kind);
    return load_concat_pair_f32(kfd, g, n_down, n_inj, out);
}

static int load_layer_tensor(gzla_kfd_t *kfd, const gzla_gguf_t *g,
                             int il, const char *suffix, gzla_gpu_weight_t *out) {
    char name[128];
    snprintf(name, sizeof(name), "blk.%d.%s", il, suffix);
    return load_weight_tensor(kfd, g, name, out);
}

static int get_kern(const gzla_hsaco_t *mod, const char *sym, gzla_kernel_t *out) {
    if (gzla_hsaco_get_kernel(mod, sym, out) != 0) {
        fprintf(stderr, "[qwen4] missing kernel %s\n", sym);
        return -1;
    }
    return 0;
}

static bool hc_norm_shape(const gzla_gguf_tensor_t *t, uint32_t D, uint32_t hc) {
    return t && ((t->ndims == 1 && t->ne[0] == (uint64_t)D * hc) ||
                 (t->ndims == 2 && t->ne[0] == D && t->ne[1] == hc));
}

/* Zero trailing dimensions denote absent axes, never wildcards. */
static bool shape(const gzla_gguf_t *g, const char *prefix, const char *suffix,
                  uint32_t k, uint32_t rows, uint32_t experts) {
    const gzla_gguf_tensor_t *t = lookup(g, prefix, suffix);
    if (t && t->ndims == (experts ? 3u : rows ? 2u : 1u) &&
        t->ne[0] == k && t->ne[1] == rows && t->ne[2] == experts) return true;
    fprintf(stderr, "[qwen4] missing or incompatible %s%s (expected [%u,%u,%u])\n",
            prefix, suffix, k, rows, experts);
    return false;
}

static bool norm_shape(const gzla_gguf_t *g, const char *prefix, const char *suffix,
                       uint32_t D, uint32_t hc) {
    const gzla_gguf_tensor_t *t = lookup(g, prefix, suffix);
    if (hc_norm_shape(t, D, hc)) return true;
    fprintf(stderr, "[qwen4] invalid %s%s (expected %u x %u)\n", prefix, suffix, D, hc);
    return false;
}

static bool validate_layer(const gzla_gguf_t *g, const gzla_qwen4_hparams_t *h,
                           const char *p, bool linear, bool ple, bool hc) {
    uint32_t D = h->n_embd, C = 4 * D, R = h->hc_lowrank, F = h->n_ff_exp, E = h->n_expert;
    uint32_t q = h->n_head * h->head_dim, kv = h->n_head_kv * h->head_dim;
    uint32_t v = h->ssm_dt_rank, inner = v * 128, conv = inner + h->ssm_group_count * 256;
#define MATRIX(name, k, rows) shape(g, p, name, k, rows, 0)
#define NORM(name) norm_shape(g, p, name, D, 4)
#define HC_PAIR(kind) (lookup(g, p, "hc_" kind "_down_inject.weight") ? \
    MATRIX("hc_" kind "_down_inject.weight", C, R + 4) : \
    (MATRIX("hc_" kind "_down.weight", C, R) && MATRIX("hc_" kind "_inject.weight", C, 4)))
    if (hc && !(NORM("hc_attn_norm.weight") && HC_PAIR("attn") && MATRIX("hc_attn_up.weight", R, C) &&
                NORM("hc_ffn_norm.weight") && HC_PAIR("ffn") && MATRIX("hc_ffn_up.weight", R, C))) return false;
    if (ple && !(MATRIX("ple_key.weight", D, C) && MATRIX("ple_value.weight", D, D) &&
                 NORM("ple_norm_key.weight") && NORM("ple_norm_query.weight") &&
                 NORM("ple_norm_conv.weight") && MATRIX("ple_conv1d.weight", 4, C))) return false;
    if (linear) {
        if (lookup(g, p, "attn_qkv_gate.weight")) {
            if (!MATRIX("attn_qkv_gate.weight", D, conv + inner)) return false;
        } else if (!MATRIX("attn_qkv.weight", D, conv) || !MATRIX("attn_gate.weight", D, inner)) return false;
        if (lookup(g, p, "ssm_beta_alpha.weight")) {
            if (!MATRIX("ssm_beta_alpha.weight", D, 2 * v)) return false;
        } else if (!MATRIX("ssm_beta.weight", D, v) || !MATRIX("ssm_alpha.weight", D, v)) return false;
        if (!MATRIX("ssm_conv1d.weight", 4, conv) || !MATRIX("ssm_dt.bias", v, 0) ||
            !MATRIX("ssm_a", v, 0) || !MATRIX("ssm_norm.weight", 128, 0) ||
            !MATRIX("ssm_out.weight", inner, D)) return false;
    } else if (!MATRIX("attn_q.weight", D, 2 * q) || !MATRIX("attn_k.weight", D, kv) ||
               !MATRIX("attn_v.weight", D, kv) || !MATRIX("attn_output.weight", q, D) ||
               !MATRIX("attn_q_norm.weight", h->head_dim, 0) ||
               !MATRIX("attn_k_norm.weight", h->head_dim, 0)) return false;
    if (!MATRIX("ffn_gate_inp.weight", D, E) || !norm_shape(g, p, "ffn_gate_inp_shexp.weight", D, 1) ||
        !MATRIX("ffn_gate_shexp.weight", D, F) || !MATRIX("ffn_up_shexp.weight", D, F) ||
        !MATRIX("ffn_down_shexp.weight", F, D) || !shape(g, p, "ffn_gate_exps.weight", D, F, E) ||
        !shape(g, p, "ffn_up_exps.weight", D, F, E) || !shape(g, p, "ffn_down_exps.weight", F, D, E))
        return false;
#undef MATRIX
#undef NORM
#undef HC_PAIR
    uint32_t gate = lookup(g, p, "ffn_gate_exps.weight")->type;
    uint32_t up = lookup(g, p, "ffn_up_exps.weight")->type;
    uint32_t down = lookup(g, p, "ffn_down_exps.weight")->type;
    if (expert_layout(h, gate, up, down)) return true;
    fprintf(stderr, "[qwen4] unsupported %sMoE gate/up/down types %u/%u/%u D=%u F=%u topK=%u\n",
            p, gate, up, down, D, F, h->n_expert_used);
    return false;
}

/* Only canonical decimal block names participate in layer lookup. */
static const char *block_suffix(const char *name, uint32_t *index) {
    if (strncmp(name, "blk.", 4)) return NULL;
    const char *digits = name + 4;
    if (*digits < '0' || *digits > '9' || (*digits == '0' && digits[1] != '.')) return NULL;
    char *end;
    unsigned long n = strtoul(digits, &end, 10);
    if (n > INT32_MAX || *end != '.' || !end[1]) return NULL;
    *index = (uint32_t)n;
    return end + 1;
}

/* Both base and draft use dense attention. Validate optional Flash-Next
 * indexer weights in the inventory, but leave them in the GGUF mapping. */
static bool valid_indexer(const gzla_gguf_tensor_t *t, const char *suffix, uint32_t D) {
    if (!strcmp(suffix, "indexer.k_norm.weight") || !strcmp(suffix, "indexer.q_norm.weight"))
        return t->type == GGML_TYPE_F32 && t->ndims == 1 && t->ne[0] == 128;
    if (t->type != GGML_TYPE_BF16 || t->ndims != 2 || t->ne[0] != D) return false;
    return (!strcmp(suffix, "indexer.k_proj.weight") && t->ne[1] == 128) ||
           (!strcmp(suffix, "indexer.q_proj.weight") && t->ne[1] == 512);
}

static bool base_inventory(const gzla_gguf_t *g) {
    /* Draft blocks are supported in a separate file only. validate_layer
     * below requires all indices [0,L) and this pass excludes extras. */
    for (uint32_t i = 0; i < g->n_tensors; ++i) {
        const char *name = g->tensors[i].name;
        if (strncmp(name, "blk.", 4)) {
            if (!strncmp(name, "mtp.", 4) || strstr(name, ".ple_")) return false;
            continue;
        }
        uint32_t index;
        const char *suffix = block_suffix(name, &index);
        if (!suffix || index >= g->hp.n_layer || !strncmp(suffix, "nextn.", 6)) return false;
        if (!strncmp(suffix, "indexer.", 8) &&
            !valid_indexer(&g->tensors[i], suffix, g->hp.n_embd)) return false;
        if (strstr(name, ".ple_") &&
            ((int32_t)index != g->hp.ple_layer ||
             (strcmp(suffix, "ple_key.weight") && strcmp(suffix, "ple_value.weight") &&
              strcmp(suffix, "ple_norm_key.weight") && strcmp(suffix, "ple_norm_query.weight") &&
              strcmp(suffix, "ple_norm_conv.weight") && strcmp(suffix, "ple_conv1d.weight")))) return false;
    }
    return true;
}

static bool validate_model_hyperparams(const gzla_qwen4_t *m, bool tp) {
    const gzla_qwen4_hparams_t *h = &m->hp;
    const gzla_gguf_t *g = &m->gguf;
    uint32_t D = h->n_embd, R = h->hc_lowrank, F = h->n_ff_exp;
    if (tp && (h->n_expert & 1u)) {
        fprintf(stderr, "[tp] TP=2 requires an even expert count (got %u)\n", h->n_expert);
        return false;
    }
    /* Keep grid rounding, batch strides and checkpoint indices in uint32_t. */
    if ((strcmp(h->arch, "qwen4exp") && !(tp && !strcmp(h->arch, "qwen4"))) ||
        !base_inventory(g) || !h->n_layer || h->n_layer > Q4_MAX_LAYERS ||
        !h->full_attn_interval || h->hc_count != 4 || h->head_dim != 256 ||
        !h->n_head_kv || !h->n_head || h->n_head > 1024 || h->n_head % h->n_head_kv ||
        !h->n_expert_used || h->n_expert_used > h->n_expert || h->n_expert > 512 ||
        !D || !R || !F || D > 65536 || R > 65536 || F > 65536 || h->n_ff_shexp != F ||
        (D | R | F) % 64 || !h->vocab_size || h->vocab_size > INT32_MAX / 32 ||
        !h->n_rot || (h->n_rot & 1) || h->n_rot > 64 || h->ple_ngram_size > 8 ||
        !isfinite(h->rope_freq_base) || h->rope_freq_base <= 0 ||
        !isfinite(h->rms_norm_eps) || h->rms_norm_eps <= 0 ||
        h->ssm_state_size != 128 || h->ssm_conv_kernel != 4 || !h->ssm_group_count ||
        !h->ssm_dt_rank || h->ssm_dt_rank > 1024 || h->ssm_dt_rank % h->ssm_group_count ||
        (h->ssm_inner_size && h->ssm_inner_size != h->ssm_dt_rank * 128) ||
        !m->max_ctx || m->max_ctx >= INT32_MAX ||
        m->max_ctx > (SIZE_MAX - 4095) / h->n_head_kv / h->head_dim / sizeof(uint16_t) ||
        (uint64_t)Q4_BATCH_MAX * h->n_expert_used * (D > F ? D : F) > UINT32_MAX) return false;
    if (h->ple_layer >= 0) {
        const gzla_gguf_tensor_t *t = m->t_ple_embd;
        if ((uint32_t)h->ple_layer >= h->n_layer || h->ple_ngram_size < 2 || !h->ple_heads_per_ngram ||
            h->ple_conv_kernel != 4 || !h->ple_head_dim || !h->ple_n_heads || h->ple_n_heads > 32 ||
            (uint64_t)(h->ple_ngram_size - 1) * h->ple_heads_per_ngram != h->ple_n_heads ||
            h->ple_head_dim > D / h->ple_n_heads || !t || t->ndims != 2 ||
            t->ne[0] != h->ple_head_dim) return false;
        for (uint32_t i = 0; i < h->ple_n_heads; ++i)
            if (!h->ple_head_vocab_sizes[i] || h->ple_head_offsets[i] >= t->ne[1] ||
                h->ple_head_vocab_sizes[i] > t->ne[1] - h->ple_head_offsets[i]) return false;
    } else if (m->t_ple_embd) return false;
    if (!shape(g, "", "token_embd.weight", D, h->vocab_size, 0) ||
        !shape(g, "", "output.weight", D, h->vocab_size, 0) ||
        !norm_shape(g, "", "output_hc_norm.weight", D, 4) ||
        !shape(g, "", "output_hc_down.weight", D * 4, R, 0) ||
        !shape(g, "", "output_hc_up.weight", R, D * 4, 0)) return false;
    for (uint32_t i = 0; i < h->n_layer; ++i) {
        char prefix[32];
        snprintf(prefix, sizeof(prefix), "blk.%u.", i);
        if (!validate_layer(g, h, prefix, (i + 1) % h->full_attn_interval, (int)i == h->ple_layer, true))
            return false;
    }
    return true;
}

static int open_base(gzla_qwen4_t *m, const char *gguf_path, uint32_t max_ctx) {
    memset(m, 0, sizeof(*m));
    m->kfd.kfd_fd = m->kfd.drm_fd = m->mtp.gguf.fd = -1;
    m->max_ctx = max_ctx ? max_ctx : 2048;

    if (gzla_gguf_open(gguf_path, &m->gguf) != 0) return -1;
    m->hp = m->gguf.hp;
    printf("[qwen4] GGUF opened: arch=%s L=%u D=%u H=%u KVH=%u HD=%u n_rot=%u E=%u topK=%u F=%u HC=%u PLE_L=%d vocab=%u\n",
           m->hp.arch, m->hp.n_layer, m->hp.n_embd, m->hp.n_head, m->hp.n_head_kv,
           m->hp.head_dim, m->hp.n_rot, m->hp.n_expert, m->hp.n_expert_used,
           m->hp.n_ff_exp, m->hp.hc_count, m->hp.ple_layer, m->hp.vocab_size);

    m->t_tok_embd = gzla_gguf_find(&m->gguf, "token_embd.weight");
    m->t_ple_embd = gzla_gguf_find(&m->gguf, "per_layer_token_embd.weight");
    return 0;
}

int gzla_qwen4_load(gzla_qwen4_t *m, const char *gguf_path, const char *kernel_dir, uint32_t max_ctx) {
    return gzla_qwen4_load_pair(m, gguf_path, kernel_dir, max_ctx, NULL, 0);
}

static int open_draft(gzla_qwen4_t *m, const char *path);
static int upload_draft(gzla_qwen4_t *m, const char *path, uint32_t n_draft);

int gzla_qwen4_load_pair(gzla_qwen4_t *m, const char *gguf_path, const char *kernel_dir,
                         uint32_t max_ctx, const char *draft, uint32_t n_draft) {
    return gzla_qwen4_load_tp(m, gguf_path, kernel_dir, max_ctx, draft, n_draft, NULL);
}

static int load_tp_kernels(gzla_qwen4_t *m, const char *dir, gzla_tp_t *link) {
    qwen_tp_t *tp = m->tp = calloc(1, sizeof(*tp));
    if (!tp) return -ENOMEM;
    tp->link = link;
    tp->count = m->hp.n_expert / 2;
    tp->first = gzla_tp_rank(link) * tp->count;
    fprintf(stderr, "[tp] rank=%d experts=[%u,%u) shared=%s\n", gzla_tp_rank(link),
            tp->first, tp->first + tp->count, tp->first ? "no" : "yes");
    char path[512];
    snprintf(path, sizeof(path), "%s/qwen4_tp.hsaco", dir);
    if (gzla_hsaco_load(&m->kfd, path, &tp->mod) ||
        get_kern(&tp->mod, "tp_moe_gate_up_swiglu_q4", &tp->k_tp_gu_q4) ||
        get_kern(&tp->mod, "tp_moe_gate_up_swiglu_q8_0", &tp->k_tp_gu_q8) ||
        get_kern(&tp->mod, "tp_moe_gate_up_swiglu_q4k", &tp->k_tp_gu_q4k) ||
        get_kern(&tp->mod, "tp_moe_gate_up_swiglu_q5k", &tp->k_tp_gu_q5k) ||
        get_kern(&tp->mod, "tp_moe_down_reduce_q4", &tp->k_tp_dn_q4) ||
        get_kern(&tp->mod, "tp_moe_down_reduce_q4a", &tp->k_tp_dn_q4a) ||
        get_kern(&tp->mod, "tp_moe_down_reduce_q8_0", &tp->k_tp_dn_q8) ||
        get_kern(&tp->mod, "tp_moe_down_reduce_q5_1", &tp->k_tp_dn_q5) ||
        get_kern(&tp->mod, "tp_moe_combine_batch", &tp->k_tp_combine)) return -EINVAL;
    return 0;
}

/* Check context, kernel identity and GGUF metadata (including split tensor
 * layouts) without paging in the other rank's expert data. */
static uint64_t model_tag(const gzla_qwen4_t *m) {
    const gzla_gguf_t *g = &m->gguf;
    uint64_t hash = GZLA_ABI_HASH ^ m->max_ctx;
    const uint8_t *p = g->map_base;
    for (size_t i = 0; i < g->data_start; ++i) hash = (hash ^ p[i]) * 1099511628211ULL;
    for (uint32_t i = 0; i < g->n_tensors; ++i) {
        p = (const uint8_t *)&g->tensors[i];
        for (size_t j = 0; j < offsetof(gzla_gguf_tensor_t, data); ++j)
            hash = (hash ^ p[j]) * 1099511628211ULL;
    }
    return hash;
}

int gzla_qwen4_load_tp(gzla_qwen4_t *m, const char *gguf_path, const char *kernel_dir,
                       uint32_t max_ctx, const char *draft, uint32_t n_draft, gzla_tp_t *tp) {
    double t0 = now_sec();
    if (tp && draft && *draft) {
        fprintf(stderr, "[tp] MTP is not supported with TP=2\n");
        return -ENOTSUP;
    }
    if (open_base(m, gguf_path, max_ctx)) return -1;
    if (!validate_model_hyperparams(m, tp != NULL)) {
        fprintf(stderr, "[qwen4] incompatible hyperparameters or tensor schema\n");
        gzla_gguf_close(&m->gguf);
        return -EINVAL;
    }
    if (draft && *draft && open_draft(m, draft)) {
        gzla_gguf_close(&m->gguf);
        return -EINVAL;
    }
    if (tp && gzla_tp_agree(tp, model_tag(m))) {
        fprintf(stderr, "[tp] peer disconnected or GGUF metadata, context or kernel ABI differs\n");
        gzla_gguf_close(&m->gguf);
        return -EPROTO;
    }
    if (gzla_kfd_open(&m->kfd) != 0) {
        gzla_gguf_close(&m->mtp.gguf);
        gzla_gguf_close(&m->gguf);
        return -1;
    }

    char p1[512], p2[512], p3[512];
    snprintf(p1, sizeof(p1), "%s/qwen4_ops.hsaco", kernel_dir);
    snprintf(p2, sizeof(p2), "%s/swiglu_f32.hsaco", kernel_dir);
    snprintf(p3, sizeof(p3), "%s/qwen4_prefill.hsaco", kernel_dir);
    if ((tp && load_tp_kernels(m, kernel_dir, tp)) ||
        gzla_hsaco_load(&m->kfd, p1, &m->mod_qwen4) != 0 ||
        gzla_hsaco_load(&m->kfd, p2, &m->mod_swiglu) != 0 ||
        gzla_hsaco_load(&m->kfd, p3, &m->mod_prefill) != 0) {
        gzla_qwen4_free(m); return -1;
    }
    if (get_kern(&m->mod_prefill, "gemm_q4_batch",                &m->k_pf_gemm_q4)   != 0 ||
        get_kern(&m->mod_prefill, "gemm_q4a_batch",               &m->k_pf_gemm_q4a)  != 0 ||
        get_kern(&m->mod_prefill, "gemm_f32_batch",               &m->k_pf_gemm_f32)  != 0 ||
        get_kern(&m->mod_prefill, "gemm_q8_0_batch",              &m->k_pf_gemm_q8_0) != 0 ||
        get_kern(&m->mod_prefill, "hc_rmsnorm_4_batch",           &m->k_pf_hc_norm)   != 0 ||
        get_kern(&m->mod_prefill, "silu_extract_batch",           &m->k_pf_silu_ext)  != 0 ||
        get_kern(&m->mod_prefill, "hc_pre_gate_mean_batch",       &m->k_pf_hc_pre)    != 0 ||
        get_kern(&m->mod_prefill, "hc_post_combine_batch",        &m->k_pf_hc_post)   != 0 ||
        get_kern(&m->mod_prefill, "ple_gate_norm_batch",          &m->k_pf_ple_gate)  != 0 ||
        get_kern(&m->mod_prefill, "ple_dilated_conv_add_batch",   &m->k_pf_ple_conv)  != 0 ||
        get_kern(&m->mod_prefill, "gdn_conv_silu_l2_batch",       &m->k_pf_gdn_conv)  != 0 ||
        get_kern(&m->mod_prefill, "gdn_recurrence_batch",         &m->k_pf_gdn_rec)   != 0 ||
        get_kern(&m->mod_prefill, "gdn_gated_rmsnorm_batch",      &m->k_pf_gdn_norm)  != 0 ||
        get_kern(&m->mod_prefill, "qsa_qk_norm_rope_kv_batch",    &m->k_pf_qsa_rope)  != 0 ||
        get_kern(&m->mod_prefill, "qsa_gqa_attn_gated_batch",     &m->k_pf_qsa_attn)  != 0 ||
        get_kern(&m->mod_prefill, "moe_topk_softmax_shexp_batch", &m->k_pf_moe_topk)  != 0 ||
        get_kern(&m->mod_prefill, "moe_group_experts",            &m->k_pf_moe_group) != 0 ||
        get_kern(&m->mod_prefill, "moe_gate_up_grouped_q4",       &m->k_pf_moe_gu)      != 0 ||
        get_kern(&m->mod_prefill, "moe_gate_up_grouped_q8_0",     &m->k_pf_moe_gu_q8_0) != 0 ||
        get_kern(&m->mod_prefill, "moe_gate_up_grouped_q4k",      &m->k_pf_moe_gu_q4k)  != 0 ||
        get_kern(&m->mod_prefill, "moe_gate_up_grouped_q5k",      &m->k_pf_moe_gu_q5k)  != 0 ||
        get_kern(&m->mod_prefill, "moe_down_grouped_q4",          &m->k_pf_moe_dn_q4)   != 0 ||
        get_kern(&m->mod_prefill, "moe_down_grouped_q4a",         &m->k_pf_moe_dn_q4a)  != 0 ||
        get_kern(&m->mod_prefill, "moe_down_grouped_q8_0",        &m->k_pf_moe_dn_q8_0) != 0 ||
        get_kern(&m->mod_prefill, "moe_down_grouped_q5_1",        &m->k_pf_moe_dn_q5_1) != 0 ||
        get_kern(&m->mod_prefill, "swiglu_batch",                 &m->k_pf_swiglu)    != 0 ||
        get_kern(&m->mod_prefill, "moe_combine_batch",            &m->k_pf_moe_comb)  != 0 ||
        get_kern(&m->mod_prefill, "ple_dilated_conv_add_batch_ckpt", &m->k_pf_ple_conv_ckpt) != 0 ||
        get_kern(&m->mod_prefill, "gdn_conv_silu_l2_batch_ckpt",     &m->k_pf_gdn_conv_ckpt) != 0 ||
        get_kern(&m->mod_prefill, "gdn_recurrence_batch_ckpt",       &m->k_pf_gdn_rec_ckpt)  != 0) {
        gzla_qwen4_free(m); return -1;
    }

    if (get_kern(&m->mod_qwen4, "gemv_q4_scaled",      &m->k_gemv_q4_scaled)  != 0 ||
        get_kern(&m->mod_qwen4, "gemv_q4_smallm",      &m->k_gemv_q4_smallm)  != 0 ||
        get_kern(&m->mod_qwen4, "gemv_q4_k256",        &m->k_gemv_q4_k256)    != 0 ||
        get_kern(&m->mod_qwen4, "gemv_q4_k512",        &m->k_gemv_q4_k512)    != 0 ||
        get_kern(&m->mod_qwen4, "gemv_q4a_scaled",     &m->k_gemv_q4a_scaled) != 0 ||
        get_kern(&m->mod_qwen4, "gemv_q4a_smallm",     &m->k_gemv_q4a_smallm) != 0 ||
        get_kern(&m->mod_qwen4, "gemv_q4a_k512",       &m->k_gemv_q4a_k512)   != 0 ||
        get_kern(&m->mod_qwen4, "gemv_f32",            &m->k_gemv_f32)        != 0 ||
        get_kern(&m->mod_qwen4, "gemv_q8_0",           &m->k_gemv_q8_0)       != 0 ||
        get_kern(&m->mod_qwen4, "gemv_q6k",            &m->k_gemv_q6k)        != 0 ||
        get_kern(&m->mod_qwen4, "check_finite",        &m->k_check_finite)    != 0 ||
        get_kern(&m->mod_qwen4, "argmax_stage1",       &m->k_argmax1)         != 0 ||
        get_kern(&m->mod_qwen4, "argmax_stage2",       &m->k_argmax2)         != 0 ||
        get_kern(&m->mod_qwen4, "moe_topk_softmax_shexp", &m->k_moe_topk_shexp)  != 0 ||
        get_kern(&m->mod_qwen4, "sh_gate_up_swiglu_q4",   &m->k_sh_gate_up)      != 0 ||
        get_kern(&m->mod_qwen4, "moe_gate_up_swiglu_q4",  &m->k_moe_gate_up)     != 0 ||
        get_kern(&m->mod_qwen4, "moe_down_reduce_q4a",    &m->k_moe_down_red)    != 0 ||
        get_kern(&m->mod_qwen4, "moe_down_reduce_q4",     &m->k_moe_down_red_q4) != 0 ||
        get_kern(&m->mod_qwen4, "hc_rmsnorm_4",           &m->k_hc_norm)         != 0 ||
        get_kern(&m->mod_qwen4, "silu_inplace",           &m->k_silu)            != 0 ||
        get_kern(&m->mod_qwen4, "hc_pre_gate_mean",       &m->k_hc_pre_mix)      != 0 ||
        get_kern(&m->mod_qwen4, "hc_up_gate_mean_q4_k256",&m->k_hc_up_gate_mean) != 0 ||
        get_kern(&m->mod_qwen4, "hc_post_combine",        &m->k_hc_post)         != 0 ||
        get_kern(&m->mod_qwen4, "hc_post_combine_rmsnorm_4", &m->k_hc_post_norm) != 0 ||
        get_kern(&m->mod_qwen4, "gdn_conv_silu_l2",       &m->k_gdn_conv_l2)     != 0 ||
        get_kern(&m->mod_qwen4, "gdn_recurrence_fused",   &m->k_gdn_rec_fused)   != 0 ||
        get_kern(&m->mod_qwen4, "gdn_gated_rmsnorm",   &m->k_gdn_norm)        != 0 ||
        get_kern(&m->mod_qwen4, "qsa_qk_norm_rope_kv", &m->k_qsa_rope)        != 0 ||
        get_kern(&m->mod_qwen4, "qsa_gqa_attn_gated",  &m->k_qsa_attn)        != 0 ||
        get_kern(&m->mod_qwen4, "ple_gate_norm",       &m->k_ple_gate)        != 0 ||
        get_kern(&m->mod_qwen4, "ple_dilated_conv_add", &m->k_ple_conv)       != 0 ||
        get_kern(&m->mod_qwen4, "moe_gate_up_swiglu_q8_0", &m->k_moe_gate_up_q8_0) != 0 ||
        get_kern(&m->mod_qwen4, "moe_gate_up_swiglu_q4k",  &m->k_moe_gate_up_q4k)  != 0 ||
        get_kern(&m->mod_qwen4, "moe_gate_up_swiglu_q5k",  &m->k_moe_gate_up_q5k)  != 0 ||
        get_kern(&m->mod_qwen4, "moe_down_reduce_q8_0",    &m->k_moe_down_red_q8_0)!= 0 ||
        get_kern(&m->mod_qwen4, "moe_down_reduce_q5_1",    &m->k_moe_down_red_q5_1)!= 0 ||
        get_kern(&m->mod_qwen4, "mtp_concat_eh",        &m->k_mtp_concat_eh)     != 0 ||
        get_kern(&m->mod_qwen4, "mtp_broadcast_hc",     &m->k_mtp_broadcast_hc)  != 0 ||
        get_kern(&m->mod_qwen4, "vec_add_inplace_f32",  &m->k_vec_add_inplace)   != 0 ||
        get_kern(&m->mod_qwen4, "buf_copy_f32",         &m->k_buf_copy)          != 0 ||
        get_kern(&m->mod_swiglu, "swiglu_f32",         &m->k_swiglu)          != 0) {
        gzla_qwen4_free(m); return -1;
    }

    /* Only the coordinator computes logits and owns the shared expert. */
    bool coordinator = gzla_tp_rank(tp) == 0;
    if (coordinator &&
        (load_weight_tensor(&m->kfd, &m->gguf, "output_hc_norm.weight", &m->output_hc_norm) ||
         load_weight_tensor(&m->kfd, &m->gguf, "output_hc_down.weight", &m->output_hc_down) ||
         load_weight_tensor(&m->kfd, &m->gguf, "output_hc_up.weight",   &m->output_hc_up) ||
         load_weight_tensor(&m->kfd, &m->gguf, "output.weight",         &m->output_lm_head))) {
        gzla_qwen4_free(m); return -1;
    }

    uint32_t D         = m->hp.n_embd;
    uint32_t HC_D      = m->hp.hc_count * D;
    uint32_t F         = m->hp.n_ff_exp;
    uint32_t H         = m->hp.n_head;
    uint32_t KVH       = m->hp.n_head_kv;
    uint32_t HD        = m->hp.head_dim;
    uint32_t n_kh      = m->hp.ssm_group_count;
    uint32_t n_vh      = m->hp.ssm_dt_rank;
    uint32_t gdn_hd    = m->hp.ssm_state_size;
    uint32_t gdn_inner = n_vh * gdn_hd;
    uint32_t gdn_conv_c = (2u * n_kh + n_vh) * gdn_hd;
    uint32_t gdn_qkvz_c = gdn_conv_c + gdn_inner;
    uint32_t gdn_ba_c   = 2u * n_vh;
    uint32_t hc_lr      = m->hp.hc_lowrank;
    uint32_t down_inj   = hc_lr + m->hp.hc_count;
    uint32_t E          = m->hp.n_expert;
    uint32_t TK         = m->hp.n_expert_used;

    for (uint32_t il = 0; il < m->hp.n_layer; il++) {
        gzla_qwen4_layer_t *L = &m->layers[il];
        L->is_linear = ((il + 1) % m->hp.full_attn_interval != 0);
        L->is_ple    = ((int32_t)il == m->hp.ple_layer);
        char pfx[32];
        snprintf(pfx, sizeof(pfx), "blk.%u.", il);

        if (load_layer_tensor(&m->kfd, &m->gguf, il, "hc_attn_norm.weight", &L->hc_attn_norm) != 0 ||
            load_hc_down_inject_prefixed(&m->kfd, &m->gguf, pfx, "attn", &L->hc_attn_down_inject) != 0 ||
            load_layer_tensor(&m->kfd, &m->gguf, il, "hc_attn_up.weight",   &L->hc_attn_up)   != 0 ||
            load_layer_tensor(&m->kfd, &m->gguf, il, "hc_ffn_norm.weight",  &L->hc_ffn_norm)  != 0 ||
            load_hc_down_inject_prefixed(&m->kfd, &m->gguf, pfx, "ffn",  &L->hc_ffn_down_inject)  != 0 ||
            load_layer_tensor(&m->kfd, &m->gguf, il, "hc_ffn_up.weight",    &L->hc_ffn_up)    != 0) {
            gzla_qwen4_free(m); return -1;
        }

        if (L->is_ple) {
            if (load_layer_tensor(&m->kfd, &m->gguf, il, "ple_key.weight",        &L->ple_key)        != 0 ||
                load_layer_tensor(&m->kfd, &m->gguf, il, "ple_value.weight",      &L->ple_value)      != 0 ||
                load_layer_tensor(&m->kfd, &m->gguf, il, "ple_norm_key.weight",   &L->ple_norm_key)   != 0 ||
                load_layer_tensor(&m->kfd, &m->gguf, il, "ple_norm_query.weight", &L->ple_norm_query) != 0 ||
                load_layer_tensor(&m->kfd, &m->gguf, il, "ple_norm_conv.weight",  &L->ple_norm_conv)  != 0 ||
                load_layer_tensor(&m->kfd, &m->gguf, il, "ple_conv1d.weight",     &L->ple_conv1d)     != 0 ||
                gzla_kfd_alloc(&m->kfd, (size_t)HC_D * 9u * 4u, false, false, &L->ple_conv_state) != 0) {
                gzla_qwen4_free(m); return -1;
            }
        }

        if (L->is_linear) {
            char n_fused_qkv[128], n_fused_ba[128], n_beta[128], n_alpha[128];
            snprintf(n_fused_qkv, sizeof(n_fused_qkv), "blk.%u.attn_qkv_gate.weight", il);
            if (gzla_gguf_find(&m->gguf, n_fused_qkv)) {
                L->has_split_qkv_gate = false;
                if (load_weight_tensor(&m->kfd, &m->gguf, n_fused_qkv, &L->attn_qkv_gate) != 0) {
                    gzla_qwen4_free(m); return -1;
                }
            } else {
                L->has_split_qkv_gate = true;
                if (load_layer_tensor(&m->kfd, &m->gguf, il, "attn_qkv.weight",  &L->attn_qkv_gate) != 0 ||
                    load_layer_tensor(&m->kfd, &m->gguf, il, "attn_gate.weight", &L->attn_gate)     != 0) {
                    gzla_qwen4_free(m); return -1;
                }
            }
            snprintf(n_fused_ba, sizeof(n_fused_ba), "blk.%u.ssm_beta_alpha.weight", il);
            if (gzla_gguf_find(&m->gguf, n_fused_ba)) {
                if (load_weight_tensor(&m->kfd, &m->gguf, n_fused_ba, &L->ssm_beta_alpha) != 0) {
                    gzla_qwen4_free(m); return -1;
                }
            } else {
                snprintf(n_beta,  sizeof(n_beta),  "blk.%u.ssm_beta.weight",  il);
                snprintf(n_alpha, sizeof(n_alpha), "blk.%u.ssm_alpha.weight", il);
                if (load_concat_pair_f32(&m->kfd, &m->gguf, n_beta, n_alpha, &L->ssm_beta_alpha) != 0) {
                    gzla_qwen4_free(m); return -1;
                }
            }
            if (load_layer_tensor(&m->kfd, &m->gguf, il, "ssm_conv1d.weight", &L->ssm_conv1d) != 0 ||
                load_layer_tensor(&m->kfd, &m->gguf, il, "ssm_dt.bias",       &L->ssm_dt)     != 0 ||
                load_layer_tensor(&m->kfd, &m->gguf, il, "ssm_a",             &L->ssm_a)      != 0 ||
                load_layer_tensor(&m->kfd, &m->gguf, il, "ssm_norm.weight",   &L->ssm_norm)   != 0 ||
                load_layer_tensor(&m->kfd, &m->gguf, il, "ssm_out.weight",    &L->ssm_out)    != 0 ||
                gzla_kfd_alloc(&m->kfd, (size_t)gdn_conv_c * 3u * 4u, false, false, &L->gdn_conv_state) != 0 ||
                gzla_kfd_alloc(&m->kfd, (size_t)n_vh * gdn_hd * gdn_hd * 4u, false, false, &L->gdn_ssm_state) != 0) {
                gzla_qwen4_free(m); return -1;
            }
        } else {
            size_t kv_bytes = (size_t)m->max_ctx * m->hp.n_head_kv * m->hp.head_dim * sizeof(uint16_t);
            if (load_layer_tensor(&m->kfd, &m->gguf, il, "attn_q.weight",      &L->attn_q)      != 0 ||
                load_layer_tensor(&m->kfd, &m->gguf, il, "attn_k.weight",      &L->attn_k)      != 0 ||
                load_layer_tensor(&m->kfd, &m->gguf, il, "attn_v.weight",      &L->attn_v)      != 0 ||
                load_layer_tensor(&m->kfd, &m->gguf, il, "attn_q_norm.weight", &L->attn_q_norm) != 0 ||
                load_layer_tensor(&m->kfd, &m->gguf, il, "attn_k_norm.weight", &L->attn_k_norm) != 0 ||
                load_layer_tensor(&m->kfd, &m->gguf, il, "attn_output.weight", &L->attn_output) != 0 ||
                gzla_kfd_alloc(&m->kfd, kv_bytes, false, false, &L->k_cache) != 0 ||
                gzla_kfd_alloc(&m->kfd, kv_bytes, false, false, &L->v_cache) != 0) {
                gzla_qwen4_free(m); return -1;
            }
        }

        if (load_layer_tensor(&m->kfd, &m->gguf, il, "ffn_gate_inp.weight",       &L->ffn_gate_inp)       != 0 ||
            load_experts(m, il, "gate", &L->ffn_gate_exps) ||
            load_experts(m, il, "up", &L->ffn_up_exps) ||
            load_experts(m, il, "down", &L->ffn_down_exps) ||
            load_layer_tensor(&m->kfd, &m->gguf, il, "ffn_gate_inp_shexp.weight", &L->ffn_gate_inp_shexp) != 0 ||
            (coordinator &&
             (load_layer_tensor(&m->kfd, &m->gguf, il, "ffn_gate_shexp.weight", &L->ffn_gate_shexp) ||
              load_layer_tensor(&m->kfd, &m->gguf, il, "ffn_up_shexp.weight", &L->ffn_up_shexp) ||
              load_layer_tensor(&m->kfd, &m->gguf, il, "ffn_down_shexp.weight", &L->ffn_down_shexp)))) {
            gzla_qwen4_free(m); return -1;
        }
        if ((il + 1) % 10 == 0 || il == m->hp.n_layer - 1) {
            printf("[qwen4] loaded %u/%u layers (%.1fs)\n", il + 1, m->hp.n_layer, now_sec() - t0);
            fflush(stdout);
        }
    }

    /* Allocate reusable scratch buffers (parameterized for any qwen4exp model) */
    #define PAGE_MIN(sz) (((size_t)(sz) > 4096u) ? (size_t)(sz) : 4096u)
    uint32_t half_rot = m->hp.n_rot / 2u;
    if (gzla_kfd_alloc(&m->kfd, PAGE_MIN((size_t)HC_D * 4u),        false, false, &m->b_res_hc)     != 0 ||
        gzla_kfd_alloc(&m->kfd, PAGE_MIN((size_t)HC_D * 4u),        false, false, &m->b_xn)         != 0 ||
        gzla_kfd_alloc(&m->kfd, PAGE_MIN((size_t)down_inj * 4u),    false, false, &m->b_lo_inj)     != 0 ||
        gzla_kfd_alloc(&m->kfd, PAGE_MIN((size_t)HC_D * 4u),        false, false, &m->b_hc_gate)    != 0 ||
        gzla_kfd_alloc(&m->kfd, PAGE_MIN((size_t)D * 4u),           false, false, &m->b_cur)        != 0 ||
        gzla_kfd_alloc(&m->kfd, PAGE_MIN((size_t)D * 4u),           false, false, &m->b_block_out)  != 0 ||
        gzla_kfd_alloc(&m->kfd, PAGE_MIN((size_t)D * 4u),           false, false, &m->b_ple_emb)    != 0 ||
        gzla_kfd_alloc(&m->kfd, PAGE_MIN((size_t)HC_D * 4u),        false, false, &m->b_ple_key)    != 0 ||
        gzla_kfd_alloc(&m->kfd, PAGE_MIN((size_t)D * 4u),           false, false, &m->b_ple_val)    != 0 ||
        gzla_kfd_alloc(&m->kfd, PAGE_MIN((size_t)HC_D * 4u),        false, false, &m->b_ple_gated)  != 0 ||
        gzla_kfd_alloc(&m->kfd, PAGE_MIN((size_t)HC_D * 4u),        false, false, &m->b_ple_normed) != 0 ||
        gzla_kfd_alloc(&m->kfd, PAGE_MIN((size_t)gdn_qkvz_c * 4u),  false, false, &m->b_qkvz)       != 0 ||
        gzla_kfd_alloc(&m->kfd, PAGE_MIN((size_t)gdn_conv_c * 4u),  false, false, &m->b_conv_out)   != 0 ||
        gzla_kfd_alloc(&m->kfd, PAGE_MIN((size_t)gdn_ba_c * 4u),    false, false, &m->b_ba)         != 0 ||
        gzla_kfd_alloc(&m->kfd, PAGE_MIN((size_t)n_vh * 4u),        false, false, &m->b_beta)       != 0 ||
        gzla_kfd_alloc(&m->kfd, PAGE_MIN((size_t)n_vh * 4u),        false, false, &m->b_g)          != 0 ||
        gzla_kfd_alloc(&m->kfd, PAGE_MIN((size_t)gdn_inner * 4u),   false, false, &m->b_gdn_out)    != 0 ||
        gzla_kfd_alloc(&m->kfd, PAGE_MIN((size_t)gdn_inner * 4u),   false, false, &m->b_gdn_norm)   != 0 ||
        gzla_kfd_alloc(&m->kfd, PAGE_MIN((size_t)H * HD * 2u * 4u), false, false, &m->b_q_full)     != 0 ||
        gzla_kfd_alloc(&m->kfd, PAGE_MIN((size_t)KVH * HD * 4u),    false, false, &m->b_k_cur)      != 0 ||
        gzla_kfd_alloc(&m->kfd, PAGE_MIN((size_t)KVH * HD * 4u),    false, false, &m->b_v_cur)      != 0 ||
        gzla_kfd_alloc(&m->kfd, PAGE_MIN((size_t)H * HD * 4u),      false, false, &m->b_q_rot)      != 0 ||
        gzla_kfd_alloc(&m->kfd, PAGE_MIN((size_t)H * HD * 4u),      false, false, &m->b_q_gate)     != 0 ||
        gzla_kfd_alloc(&m->kfd, PAGE_MIN((size_t)H * HD * 4u),      false, false, &m->b_attn_out)   != 0 ||
        gzla_kfd_alloc(&m->kfd, PAGE_MIN((size_t)half_rot * 4u),    false, false, &m->b_cos)        != 0 ||
        gzla_kfd_alloc(&m->kfd, PAGE_MIN((size_t)half_rot * 4u),    false, false, &m->b_sin)        != 0 ||
        gzla_kfd_alloc(&m->kfd, PAGE_MIN((size_t)E * 4u),           false, false, &m->b_router)     != 0 ||
        gzla_kfd_alloc(&m->kfd, 4096u,                              false, false, &m->b_sh_logit)   != 0 ||
        gzla_kfd_alloc(&m->kfd, 4096u,                              false, false, &m->b_sh_gate)    != 0 ||
        gzla_kfd_alloc(&m->kfd, PAGE_MIN((size_t)TK * 4u),          false, false, &m->b_exp_ids)    != 0 ||
        gzla_kfd_alloc(&m->kfd, PAGE_MIN((size_t)TK * 4u),          false, false, &m->b_exp_w)      != 0 ||
        gzla_kfd_alloc(&m->kfd, PAGE_MIN((size_t)TK * F * 4u),      false, false, &m->b_exp_act)    != 0 ||
        gzla_kfd_alloc(&m->kfd, PAGE_MIN((size_t)F * 4u),           false, false, &m->b_sh_gate_v)  != 0 ||
        gzla_kfd_alloc(&m->kfd, PAGE_MIN((size_t)F * 4u),           false, false, &m->b_sh_up_v)    != 0 ||
        gzla_kfd_alloc(&m->kfd, PAGE_MIN((size_t)F * 4u),           false, false, &m->b_sh_act)     != 0 ||
        gzla_kfd_alloc(&m->kfd, PAGE_MIN((size_t)D * 4u),           false, false, &m->b_sh_down)    != 0 ||
        gzla_kfd_alloc(&m->kfd, (size_t)m->hp.vocab_size * 4u,      false, false, &m->b_logits)     != 0 ||
        gzla_kfd_alloc(&m->kfd, 4096u,                              false, false, &m->b_arg_val)    != 0 ||
        gzla_kfd_alloc(&m->kfd, 4096u,                              false, false, &m->b_arg_idx)    != 0 ||
        gzla_kfd_alloc(&m->kfd, 4096u,                              false, true,  &m->b_arg_out)    != 0) {
        gzla_qwen4_free(m); return -1;
    }
    uint32_t B = Q4_BATCH_MAX;
    if (gzla_kfd_alloc(&m->kfd, (size_t)B * HC_D * 4u,              false, false, &m->pb_res_hc)    != 0 ||
        gzla_kfd_alloc(&m->kfd, (size_t)B * HC_D * 4u,              false, false, &m->pb_xn)        != 0 ||
        gzla_kfd_alloc(&m->kfd, (size_t)B * down_inj * 4u,          false, false, &m->pb_lo_inj)    != 0 ||
        gzla_kfd_alloc(&m->kfd, (size_t)B * hc_lr * 4u,             false, false, &m->pb_lo_silu)   != 0 ||
        gzla_kfd_alloc(&m->kfd, (size_t)B * HC_D * 4u,              false, false, &m->pb_hc_gate)   != 0 ||
        gzla_kfd_alloc(&m->kfd, (size_t)B * D * 4u,                 false, false, &m->pb_cur)       != 0 ||
        gzla_kfd_alloc(&m->kfd, (size_t)B * D * 4u,                 false, false, &m->pb_block_out) != 0 ||
        gzla_kfd_alloc(&m->kfd, (size_t)B * D * 4u,                 false, false, &m->pb_ple_emb)   != 0 ||
        gzla_kfd_alloc(&m->kfd, (size_t)B * HC_D * 4u,              false, false, &m->pb_ple_key)   != 0 ||
        gzla_kfd_alloc(&m->kfd, (size_t)B * D * 4u,                 false, false, &m->pb_ple_val)   != 0 ||
        gzla_kfd_alloc(&m->kfd, (size_t)B * HC_D * 4u,              false, false, &m->pb_ple_gated) != 0 ||
        gzla_kfd_alloc(&m->kfd, (size_t)B * HC_D * 4u,              false, false, &m->pb_ple_norm)  != 0 ||
        gzla_kfd_alloc(&m->kfd, (size_t)B * gdn_qkvz_c * 4u,        false, false, &m->pb_qkvz)      != 0 ||
        gzla_kfd_alloc(&m->kfd, (size_t)B * gdn_inner * 4u,         false, false, &m->pb_gdn_z)     != 0 ||
        gzla_kfd_alloc(&m->kfd, (size_t)B * gdn_conv_c * 4u,        false, false, &m->pb_conv_out)  != 0 ||
        gzla_kfd_alloc(&m->kfd, (size_t)B * gdn_ba_c * 4u,          false, false, &m->pb_ba)        != 0 ||
        gzla_kfd_alloc(&m->kfd, (size_t)B * gdn_inner * 4u,         false, false, &m->pb_gdn_out)   != 0 ||
        gzla_kfd_alloc(&m->kfd, (size_t)B * gdn_inner * 4u,         false, false, &m->pb_gdn_norm)  != 0 ||
        gzla_kfd_alloc(&m->kfd, (size_t)B * H * HD * 2u * 4u,       false, false, &m->pb_q_full)    != 0 ||
        gzla_kfd_alloc(&m->kfd, (size_t)B * KVH * HD * 4u,          false, false, &m->pb_k_cur)     != 0 ||
        gzla_kfd_alloc(&m->kfd, (size_t)B * KVH * HD * 4u,          false, false, &m->pb_v_cur)     != 0 ||
        gzla_kfd_alloc(&m->kfd, (size_t)B * H * HD * 4u,            false, false, &m->pb_q_rot)     != 0 ||
        gzla_kfd_alloc(&m->kfd, (size_t)B * H * HD * 4u,            false, false, &m->pb_q_gate)    != 0 ||
        gzla_kfd_alloc(&m->kfd, (size_t)B * H * HD * 4u,            false, false, &m->pb_attn_out)  != 0 ||
        gzla_kfd_alloc(&m->kfd, (size_t)B * half_rot * 4u,          false, false, &m->pb_cos)       != 0 ||
        gzla_kfd_alloc(&m->kfd, (size_t)B * half_rot * 4u,          false, false, &m->pb_sin)       != 0 ||
        gzla_kfd_alloc(&m->kfd, (size_t)B * E * 4u,                 false, false, &m->pb_router)    != 0 ||
        gzla_kfd_alloc(&m->kfd, PAGE_MIN((size_t)B * 4u),           false, false, &m->pb_sh_gate)   != 0 ||
        gzla_kfd_alloc(&m->kfd, (size_t)B * TK * 4u,                false, false, &m->pb_exp_ids)   != 0 ||
        gzla_kfd_alloc(&m->kfd, (size_t)B * TK * 4u,                false, false, &m->pb_exp_w)     != 0 ||
        gzla_kfd_alloc(&m->kfd, PAGE_MIN((size_t)(E + 1u) * 4u),    false, false, &m->pb_exp_off)   != 0 ||
        gzla_kfd_alloc(&m->kfd, (size_t)B * TK * 4u,                false, false, &m->pb_sorted)    != 0 ||
        gzla_kfd_alloc(&m->kfd, (size_t)B * TK * F * 4u,            false, false, &m->pb_exp_act)   != 0 ||
        gzla_kfd_alloc(&m->kfd, (size_t)B * TK * D * 4u,            false, false, &m->pb_exp_down)  != 0 ||
        gzla_kfd_alloc(&m->kfd, (size_t)B * F * 4u,                 false, false, &m->pb_sh_gv)     != 0 ||
        gzla_kfd_alloc(&m->kfd, (size_t)B * F * 4u,                 false, false, &m->pb_sh_uv)     != 0 ||
        gzla_kfd_alloc(&m->kfd, (size_t)B * F * 4u,                 false, false, &m->pb_sh_act)    != 0 ||
        gzla_kfd_alloc(&m->kfd, (size_t)B * D * 4u,                 false, false, &m->pb_sh_down)   != 0) {
        gzla_qwen4_free(m); return -1;
    }
    #undef PAGE_MIN

    m->tok_hist = (int32_t *)calloc(m->max_ctx, sizeof(int32_t));
    if (!m->tok_hist) { gzla_qwen4_free(m); return -ENOMEM; }
    if (tp && gzla_tp_agree(tp, GZLA_ABI_HASH)) {
        fprintf(stderr, "[tp] peer failed to load\n");
        gzla_qwen4_free(m);
        return -EIO;
    }
    /* The worker consumes the initial RESET from the control stream. */
    if (coordinator) gzla_qwen4_reset(m);
    if (m->kfd.faulted) { gzla_qwen4_free(m); return -EIO; }
    if (draft && *draft && upload_draft(m, draft, n_draft)) {
        gzla_qwen4_free(m);
        return -1;
    }
    printf("[qwen4] READY on /dev/kfd in %.2fs (shards=%u, PLE zero-copy mmap)\n", now_sec() - t0, m->gguf.n_shards);
    return 0;
}

void gzla_qwen4_reset(gzla_qwen4_t *m) {
    if (m->kfd.faulted) return;
    if (m->tp && !m->tp->first) {
        int rc = gzla_tp_bcast_ctrl(m->tp->link, GZLA_TP_RESET, NULL, 0);
        if (rc) { gzla_kfd_fault(&m->kfd, rc); return; }
    }
    gzla_kfd_mark_cpu_write(&m->kfd);
    m->tok_pos = 0;
    for (uint32_t il = 0; il < m->hp.n_layer; il++) {
        gzla_qwen4_layer_t *L = &m->layers[il];
        if (L->gdn_conv_state.ptr) {
            memset(L->gdn_conv_state.ptr, 0, L->gdn_conv_state.size);
            gzla_kfd_flush_cpu_cache(L->gdn_conv_state.ptr, L->gdn_conv_state.size);
        }
        if (L->gdn_ssm_state.ptr) {
            memset(L->gdn_ssm_state.ptr, 0, L->gdn_ssm_state.size);
            gzla_kfd_flush_cpu_cache(L->gdn_ssm_state.ptr, L->gdn_ssm_state.size);
        }
        if (L->ple_conv_state.ptr) {
            memset(L->ple_conv_state.ptr, 0, L->ple_conv_state.size);
            gzla_kfd_flush_cpu_cache(L->ple_conv_state.ptr, L->ple_conv_state.size);
        }
        /* k_cache/v_cache are only read up to tok_pos and always overwritten before read */
    }
    gzla_qwen4_mtp_reset(m);
}

static void free_w(gzla_kfd_t *kfd, gzla_gpu_weight_t *w) {
    gzla_kfd_free(kfd, &w->buf);
}

void gzla_qwen4_free(gzla_qwen4_t *m) {
    if (!m || gzla_kfd_destroy_queue(&m->kfd)) return;
    gzla_qwen4_mtp_free(m);
    free(m->tok_hist);
    m->tok_hist = NULL;
    for (uint32_t il = 0; il < Q4_MAX_LAYERS; il++) {
        gzla_qwen4_layer_t *L = &m->layers[il];
        free_w(&m->kfd, &L->hc_attn_norm); free_w(&m->kfd, &L->hc_attn_down_inject); free_w(&m->kfd, &L->hc_attn_up);
        free_w(&m->kfd, &L->hc_ffn_norm);  free_w(&m->kfd, &L->hc_ffn_down_inject);  free_w(&m->kfd, &L->hc_ffn_up);
        free_w(&m->kfd, &L->ple_key); free_w(&m->kfd, &L->ple_value); free_w(&m->kfd, &L->ple_norm_key);
        free_w(&m->kfd, &L->ple_norm_query); free_w(&m->kfd, &L->ple_norm_conv); free_w(&m->kfd, &L->ple_conv1d);
        free_w(&m->kfd, &L->attn_qkv_gate); free_w(&m->kfd, &L->attn_gate); free_w(&m->kfd, &L->ssm_beta_alpha); free_w(&m->kfd, &L->ssm_conv1d);
        free_w(&m->kfd, &L->ssm_dt); free_w(&m->kfd, &L->ssm_a); free_w(&m->kfd, &L->ssm_norm); free_w(&m->kfd, &L->ssm_out);
        free_w(&m->kfd, &L->attn_q); free_w(&m->kfd, &L->attn_k); free_w(&m->kfd, &L->attn_v);
        free_w(&m->kfd, &L->attn_q_norm); free_w(&m->kfd, &L->attn_k_norm); free_w(&m->kfd, &L->attn_output);
        free_w(&m->kfd, &L->ffn_gate_inp); free_w(&m->kfd, &L->ffn_gate_exps); free_w(&m->kfd, &L->ffn_up_exps);
        free_w(&m->kfd, &L->ffn_down_exps); free_w(&m->kfd, &L->ffn_gate_inp_shexp); free_w(&m->kfd, &L->ffn_gate_shexp);
        free_w(&m->kfd, &L->ffn_up_shexp); free_w(&m->kfd, &L->ffn_down_shexp);
        gzla_kfd_free(&m->kfd, &L->gdn_conv_state); gzla_kfd_free(&m->kfd, &L->gdn_ssm_state);
        gzla_kfd_free(&m->kfd, &L->ple_conv_state); gzla_kfd_free(&m->kfd, &L->k_cache); gzla_kfd_free(&m->kfd, &L->v_cache);
    }
    free_w(&m->kfd, &m->output_hc_norm); free_w(&m->kfd, &m->output_hc_down);
    free_w(&m->kfd, &m->output_hc_up);   free_w(&m->kfd, &m->output_lm_head);
    gzla_kfd_free(&m->kfd, &m->b_res_hc); gzla_kfd_free(&m->kfd, &m->b_xn); gzla_kfd_free(&m->kfd, &m->b_lo_inj);
    gzla_kfd_free(&m->kfd, &m->b_hc_gate); gzla_kfd_free(&m->kfd, &m->b_cur); gzla_kfd_free(&m->kfd, &m->b_block_out);
    gzla_kfd_free(&m->kfd, &m->b_ple_emb); gzla_kfd_free(&m->kfd, &m->b_ple_key); gzla_kfd_free(&m->kfd, &m->b_ple_val);
    gzla_kfd_free(&m->kfd, &m->b_ple_gated); gzla_kfd_free(&m->kfd, &m->b_ple_normed);
    gzla_kfd_free(&m->kfd, &m->b_qkvz); gzla_kfd_free(&m->kfd, &m->b_conv_out); gzla_kfd_free(&m->kfd, &m->b_ba);
    gzla_kfd_free(&m->kfd, &m->b_beta); gzla_kfd_free(&m->kfd, &m->b_g); gzla_kfd_free(&m->kfd, &m->b_gdn_out);
    gzla_kfd_free(&m->kfd, &m->b_gdn_norm); gzla_kfd_free(&m->kfd, &m->b_q_full); gzla_kfd_free(&m->kfd, &m->b_k_cur);
    gzla_kfd_free(&m->kfd, &m->b_v_cur); gzla_kfd_free(&m->kfd, &m->b_q_rot); gzla_kfd_free(&m->kfd, &m->b_q_gate);
    gzla_kfd_free(&m->kfd, &m->b_attn_out); gzla_kfd_free(&m->kfd, &m->b_cos); gzla_kfd_free(&m->kfd, &m->b_sin);
    gzla_kfd_free(&m->kfd, &m->b_router); gzla_kfd_free(&m->kfd, &m->b_sh_logit); gzla_kfd_free(&m->kfd, &m->b_sh_gate);
    gzla_kfd_free(&m->kfd, &m->b_exp_ids); gzla_kfd_free(&m->kfd, &m->b_exp_w); gzla_kfd_free(&m->kfd, &m->b_exp_act);
    gzla_kfd_free(&m->kfd, &m->b_sh_gate_v); gzla_kfd_free(&m->kfd, &m->b_sh_up_v); gzla_kfd_free(&m->kfd, &m->b_sh_act);
    gzla_kfd_free(&m->kfd, &m->b_sh_down); gzla_kfd_free(&m->kfd, &m->b_logits);
    gzla_kfd_free(&m->kfd, &m->b_arg_val); gzla_kfd_free(&m->kfd, &m->b_arg_idx); gzla_kfd_free(&m->kfd, &m->b_arg_out);
    gzla_kfd_free(&m->kfd, &m->pb_res_hc); gzla_kfd_free(&m->kfd, &m->pb_xn); gzla_kfd_free(&m->kfd, &m->pb_lo_inj);
    gzla_kfd_free(&m->kfd, &m->pb_lo_silu); gzla_kfd_free(&m->kfd, &m->pb_hc_gate); gzla_kfd_free(&m->kfd, &m->pb_cur);
    gzla_kfd_free(&m->kfd, &m->pb_block_out); gzla_kfd_free(&m->kfd, &m->pb_ple_emb); gzla_kfd_free(&m->kfd, &m->pb_ple_key);
    gzla_kfd_free(&m->kfd, &m->pb_ple_val); gzla_kfd_free(&m->kfd, &m->pb_ple_gated); gzla_kfd_free(&m->kfd, &m->pb_ple_norm);
    gzla_kfd_free(&m->kfd, &m->pb_qkvz); gzla_kfd_free(&m->kfd, &m->pb_gdn_z); gzla_kfd_free(&m->kfd, &m->pb_conv_out); gzla_kfd_free(&m->kfd, &m->pb_ba);
    gzla_kfd_free(&m->kfd, &m->pb_gdn_out); gzla_kfd_free(&m->kfd, &m->pb_gdn_norm); gzla_kfd_free(&m->kfd, &m->pb_q_full);
    gzla_kfd_free(&m->kfd, &m->pb_k_cur); gzla_kfd_free(&m->kfd, &m->pb_v_cur); gzla_kfd_free(&m->kfd, &m->pb_q_rot);
    gzla_kfd_free(&m->kfd, &m->pb_q_gate); gzla_kfd_free(&m->kfd, &m->pb_attn_out); gzla_kfd_free(&m->kfd, &m->pb_cos);
    gzla_kfd_free(&m->kfd, &m->pb_sin); gzla_kfd_free(&m->kfd, &m->pb_router); gzla_kfd_free(&m->kfd, &m->pb_sh_gate);
    gzla_kfd_free(&m->kfd, &m->pb_exp_ids); gzla_kfd_free(&m->kfd, &m->pb_exp_w); gzla_kfd_free(&m->kfd, &m->pb_exp_off);
    gzla_kfd_free(&m->kfd, &m->pb_sorted); gzla_kfd_free(&m->kfd, &m->pb_exp_act); gzla_kfd_free(&m->kfd, &m->pb_exp_down);
    gzla_kfd_free(&m->kfd, &m->pb_sh_gv); gzla_kfd_free(&m->kfd, &m->pb_sh_uv); gzla_kfd_free(&m->kfd, &m->pb_sh_act);
    gzla_kfd_free(&m->kfd, &m->pb_sh_down);
    if (m->tp) {
        gzla_hsaco_unload(&m->kfd, &m->tp->mod);
        free(m->tp);
        m->tp = NULL;
    }
    gzla_hsaco_unload(&m->kfd, &m->mod_prefill);
    gzla_hsaco_unload(&m->kfd, &m->mod_swiglu);
    gzla_hsaco_unload(&m->kfd, &m->mod_qwen4);
    gzla_kfd_close(&m->kfd);
    gzla_gguf_close(&m->gguf);
}

#define GPU_TRY(call) do { int gpu_rc_ = (call); if (gpu_rc_ < 0) return gpu_rc_; } while (0)

enum { DECODE_BASE_US = 30000000, PREFILL_BASE_US = 120000000 };

/* The last packet carries both the finite check and the SYSTEM release.
 * Argmax checks its own input because verify reuses logits for every token. */
static int drain(gzla_qwen4_t *m, uint64_t hidden, uint32_t count, bool check_logits) {
    uint32_t vocab = check_logits ? m->hp.vocab_size : 0;
    uint32_t n = count > vocab ? count : vocab;
    struct { uint64_t hidden, logits, fault; uint32_t count, vocab; } args = {
        hidden, m->b_logits.gpu_va, (uintptr_t)m->kfd.fault_flag, count, vocab
    };
    return gzla_kfd_dispatch_sync(&m->kfd, &m->k_check_finite,
                                  ((n + 255u) / 256u) * 256u, 1, 1, 256, 1, 1,
                                  &args, sizeof(args), m->kfd.window_timeout_us);
}

static void adapt_prefill(gzla_qwen4_t *m, uint32_t T) {
    /* Halve once for this chunk, even when several layer windows are slow. */
    if (T > 1 && m->kfd.window_elapsed_us > m->kfd.window_timeout_us / 4 &&
        (!m->prefill_limit || m->prefill_limit > T / 2)) {
        m->prefill_limit = T / 2;
        fprintf(stderr, "[qwen4] reducing prefill to %u tokens per chunk\n", m->prefill_limit);
    }
}

static int tp_reduce(gzla_qwen4_t *m, const gzla_kfd_buf_t *out, uint32_t n) {
    /* drain issues a barrier + SYSTEM-release dispatch_sync and checks KFD
     * faults. Evict any stale CPU lines before reading non-coherent GTT. */
    m->kfd.internal_sync = true;
    int rc = drain(m, out->gpu_va, n, false);
    m->kfd.internal_sync = false;
    if (rc) return rc;
    adapt_prefill(m, m->kfd.window_tokens);
    gzla_kfd_flush_cpu_cache(out->ptr, (size_t)n * sizeof(float));
    rc = gzla_tp_allreduce_f32(m->tp->link, out->ptr, n);
    if (rc) {
        fprintf(stderr, "[tp] MoE AllReduce failed: %s\n", strerror(-rc));
        return gzla_kfd_fault(&m->kfd, rc);
    }
    gzla_kfd_flush_cpu_cache(out->ptr, (size_t)n * sizeof(float));
    gzla_kfd_mark_cpu_write(&m->kfd);
    return 0;
}

static int prefill_drain(gzla_qwen4_t *m, uint32_t T, bool check_logits) {
    GPU_TRY(drain(m, m->pb_res_hc.gpu_va, T * m->hp.hc_count * m->hp.n_embd, check_logits));
    adapt_prefill(m, T);
    return 0;
}

static int dispatch_argmax(gzla_qwen4_t *m, uint64_t out) {
    struct { uint64_t in, val, idx; uint32_t n, pad; uint64_t fault; } a = {
        m->b_logits.gpu_va, m->b_arg_val.gpu_va, m->b_arg_idx.gpu_va, m->hp.vocab_size,
        0, (uintptr_t)m->kfd.fault_flag
    };
    GPU_TRY(gzla_kfd_dispatch_async(&m->kfd, &m->k_argmax1,
                                    128u * 256u, 1, 1, 256, 1, 1, &a, sizeof(a), NULL));
    struct { uint64_t val, idx, out; uint32_t n, pad; uint64_t fault; } b = {
        a.val, a.idx, out, 128u, 0, a.fault
    };
    return gzla_kfd_dispatch_async(&m->kfd, &m->k_argmax2,
                                   32, 1, 1, 32, 1, 1, &b, sizeof(b), NULL);
}

static int dispatch_gemv_ex(gzla_qwen4_t *m, const gzla_gpu_weight_t *w,
                            uint64_t x_va, uint64_t y_va, uint32_t M, uint32_t K,
                            float scale_out, bool barrier) {
    if (!dense_layout(w->type, K)) return gzla_kfd_fault(&m->kfd, -EINVAL);
    const gzla_kernel_t *k;
    uint32_t rows = 4, wg = 128;
    if (w->type == GGML_TYPE_F32) {
        k = &m->k_gemv_f32;
        rows = 8;
    } else if (w->type == GGML_TYPE_Q8_0) {
        k = &m->k_gemv_q8_0;
    } else {
        bool affine = w->type == GGML_TYPE_Q4_1;
        if ((K == 256u || K == 512u) && scale_out == 1.0f) {
            k = K == 256 ? &m->k_gemv_q4_k256 : affine ? &m->k_gemv_q4a_k512 : &m->k_gemv_q4_k512;
            rows = K == 256 ? 16 : 8;
            struct { uint64_t w, x, y; uint32_t M, pad; } ka = { w->buf.gpu_va, x_va, y_va, M, 0 };
            return gzla_kfd_dispatch_ex(&m->kfd, k,
                                        ((M + rows - 1) / rows) * wg, 1, 1, wg, 1, 1,
                                        &ka, sizeof(ka), barrier, false, NULL);
        }
        if (K % 1024) return gzla_kfd_fault(&m->kfd, -EINVAL);
        if (M <= 512) k = affine ? &m->k_gemv_q4a_smallm : &m->k_gemv_q4_smallm;
        else {
            k = affine ? &m->k_gemv_q4a_scaled : &m->k_gemv_q4_scaled;
            rows = 16;
            wg = 256;
        }
    }
    struct { uint64_t w, x, y; uint32_t M, K; float s; uint32_t pad; } ka = {
        w->buf.gpu_va, x_va, y_va, M, K, scale_out, 0
    };
    return gzla_kfd_dispatch_ex(&m->kfd, k,
                                ((M + rows - 1) / rows) * wg, 1, 1, wg, 1, 1,
                                &ka, sizeof(ka), barrier, false, NULL);
}

static int dispatch_gemv(gzla_qwen4_t *m, const gzla_gpu_weight_t *w,
                          uint64_t x_va, uint64_t y_va,
                          uint32_t M, uint32_t K, float scale_out) {
    GPU_TRY(dispatch_gemv_ex(m, w, x_va, y_va, M, K, scale_out, true));
    return 0;
}

static int dispatch_lm_head(gzla_qwen4_t *m, uint64_t x_va, uint64_t y_va) {
    uint32_t V = m->hp.vocab_size, D = m->hp.n_embd;
    if (m->output_lm_head.type == GGML_TYPE_Q6_K) {
        if (!D || D % 256u) return gzla_kfd_fault(&m->kfd, -EINVAL);
        struct __attribute__((packed)) { uint64_t w, x, y; uint32_t M, K; } ka_lm = {
            m->output_lm_head.buf.gpu_va, x_va, y_va, V, D
        };
        GPU_TRY(gzla_kfd_dispatch_async(&m->kfd, &m->k_gemv_q6k,
                                ((V + 3u) / 4u) * 128u, 1, 1, 128, 1, 1, &ka_lm, sizeof(ka_lm), NULL));
    } else {
        GPU_TRY(dispatch_gemv(m, &m->output_lm_head, x_va, y_va, V, D, 1.0f));
    }
    return 0;
}

/* Decode and batched routing share the same argument layout, including
 * the aligned fault pointer after three 32-bit dimensions. */
static int dispatch_router(gzla_qwen4_t *m, const gzla_qwen4_layer_t *L, bool batch, uint32_t T) {
    const gzla_kernel_t *k = batch ? &m->k_pf_moe_topk : &m->k_moe_topk_shexp;
    struct {
        uint64_t logits, weights, x, ids, probs, shared;
        uint32_t experts, top_k, K, pad;
        uint64_t fault;
    } args = {
        batch ? m->pb_router.gpu_va : m->b_router.gpu_va,
        L->ffn_gate_inp_shexp.buf.gpu_va,
        batch ? m->pb_cur.gpu_va : m->b_cur.gpu_va,
        batch ? m->pb_exp_ids.gpu_va : m->b_exp_ids.gpu_va,
        batch ? m->pb_exp_w.gpu_va : m->b_exp_w.gpu_va,
        batch ? m->pb_sh_gate.gpu_va : m->b_sh_gate.gpu_va,
        m->hp.n_expert, m->hp.n_expert_used, m->hp.n_embd, 0, (uintptr_t)m->kfd.fault_flag
    };
    return gzla_kfd_dispatch_async(&m->kfd, k, 32, T, 1, 32, 1, 1, &args, sizeof(args), NULL);
}

static int dispatch_tp_gate_up(gzla_qwen4_t *m, const gzla_qwen4_layer_t *L) {
    const qwen_tp_t *tp = m->tp;
    const gzla_kernel_t *k;
    uint32_t rows = 4;
    switch (L->ffn_gate_exps.type) {
        case GGML_TYPE_Q4_0: k = &tp->k_tp_gu_q4; rows = 8; break;
        case GGML_TYPE_Q4_K: k = &tp->k_tp_gu_q4k; break;
        case GGML_TYPE_Q5_K: k = &tp->k_tp_gu_q5k; break;
        case GGML_TYPE_Q8_0: k = &tp->k_tp_gu_q8; break;
        default: return gzla_kfd_fault(&m->kfd, -EINVAL);
    }
    struct { uint64_t wg, wu, x, ids, act; uint32_t F, D, first, count; } args = {
        L->ffn_gate_exps.buf.gpu_va, L->ffn_up_exps.buf.gpu_va, m->b_cur.gpu_va,
        m->b_exp_ids.gpu_va, m->b_exp_act.gpu_va, m->hp.n_ff_exp, m->hp.n_embd, tp->first, tp->count
    };
    return gzla_kfd_dispatch_async(&m->kfd, k, (args.F / rows) * 128u, m->hp.n_expert_used, 1,
                                   128, 1, 1, &args, sizeof(args), NULL);
}

static int dispatch_tp_down(gzla_qwen4_t *m, const gzla_qwen4_layer_t *L) {
    const qwen_tp_t *tp = m->tp;
    const gzla_kernel_t *k;
    uint32_t rows = 4;
    switch (L->ffn_down_exps.type) {
        case GGML_TYPE_Q4_0: k = &tp->k_tp_dn_q4; rows = 8; break;
        case GGML_TYPE_Q4_1: k = &tp->k_tp_dn_q4a; rows = 8; break;
        case GGML_TYPE_Q5_1: k = &tp->k_tp_dn_q5; break;
        case GGML_TYPE_Q8_0: k = &tp->k_tp_dn_q8; break;
        default: return gzla_kfd_fault(&m->kfd, -EINVAL);
    }
    struct { uint64_t wd, act, ids, ew, shd, shg, out; uint32_t D, F, tk, first, count, pad; } args = {
        L->ffn_down_exps.buf.gpu_va, m->b_exp_act.gpu_va, m->b_exp_ids.gpu_va, m->b_exp_w.gpu_va,
        m->b_sh_down.gpu_va, m->b_sh_gate.gpu_va, m->b_block_out.gpu_va,
        m->hp.n_embd, m->hp.n_ff_exp, m->hp.n_expert_used, tp->first, tp->count, 0
    };
    GPU_TRY(gzla_kfd_dispatch_async(&m->kfd, k, (args.D / rows) * 128u, 1, 1,
                                    128, 1, 1, &args, sizeof(args), NULL));
    return tp_reduce(m, &m->b_block_out, args.D);
}

static int dispatch_moe_gate_up_decode(gzla_qwen4_t *m, const gzla_qwen4_layer_t *L) {
    if (!expert_layout(&m->hp, L->ffn_gate_exps.type, L->ffn_up_exps.type, L->ffn_down_exps.type))
        return gzla_kfd_fault(&m->kfd, -EINVAL);
    if (m->tp) return dispatch_tp_gate_up(m, L);
    uint32_t D = m->hp.n_embd, F = m->hp.n_ff_exp;
    struct __attribute__((packed)) {
        uint64_t wg, wu, x, eids, act; uint32_t F, K;
    } ka_mgu = {
        L->ffn_gate_exps.buf.gpu_va, L->ffn_up_exps.buf.gpu_va, m->b_cur.gpu_va,
        m->b_exp_ids.gpu_va, m->b_exp_act.gpu_va, F, D
    };
    const gzla_kernel_t *k;
    uint32_t rows_per_wg = 8u;
    if (L->ffn_gate_exps.type == GGML_TYPE_Q4_0) {
        k = &m->k_moe_gate_up; rows_per_wg = 8u;
    } else if (L->ffn_gate_exps.type == GGML_TYPE_Q8_0) {
        k = &m->k_moe_gate_up_q8_0; rows_per_wg = 4u;
    } else if (L->ffn_gate_exps.type == GGML_TYPE_Q4_K) {
        k = &m->k_moe_gate_up_q4k; rows_per_wg = 4u;
    } else if (L->ffn_gate_exps.type == GGML_TYPE_Q5_K) {
        k = &m->k_moe_gate_up_q5k; rows_per_wg = 4u;
    } else return gzla_kfd_fault(&m->kfd, -EINVAL);
    GPU_TRY(gzla_kfd_dispatch_async(&m->kfd, k,
                            ((F + rows_per_wg - 1u) / rows_per_wg) * 128u, m->hp.n_expert_used, 1, 128, 1, 1,
                            &ka_mgu, sizeof(ka_mgu), NULL));
    return 0;
}

static int dispatch_moe_down_decode(gzla_qwen4_t *m, const gzla_qwen4_layer_t *L) {
    if (!expert_layout(&m->hp, L->ffn_gate_exps.type, L->ffn_up_exps.type, L->ffn_down_exps.type))
        return gzla_kfd_fault(&m->kfd, -EINVAL);
    if (m->tp) return dispatch_tp_down(m, L);
    uint32_t D = m->hp.n_embd, F = m->hp.n_ff_exp;
    struct __attribute__((packed)) {
        uint64_t wd, act, eids, ew, shd, shg, out; uint32_t D, F, tk, pad;
    } ka_md = {
        L->ffn_down_exps.buf.gpu_va, m->b_exp_act.gpu_va, m->b_exp_ids.gpu_va,
        m->b_exp_w.gpu_va, m->b_sh_down.gpu_va, m->b_sh_gate.gpu_va,
        m->b_block_out.gpu_va, D, F, m->hp.n_expert_used, 0
    };
    const gzla_kernel_t *k;
    uint32_t rows_per_wg = 8u;
    if (L->ffn_down_exps.type == GGML_TYPE_Q4_0) {
        k = &m->k_moe_down_red_q4; rows_per_wg = 8u;
    } else if (L->ffn_down_exps.type == GGML_TYPE_Q4_1) {
        k = &m->k_moe_down_red; rows_per_wg = 8u;
    } else if (L->ffn_down_exps.type == GGML_TYPE_Q8_0) {
        k = &m->k_moe_down_red_q8_0; rows_per_wg = 4u;
    } else if (L->ffn_down_exps.type == GGML_TYPE_Q5_1) {
        k = &m->k_moe_down_red_q5_1; rows_per_wg = 4u;
    } else return gzla_kfd_fault(&m->kfd, -EINVAL);
    GPU_TRY(gzla_kfd_dispatch_async(&m->kfd, k,
                            ((D + rows_per_wg - 1u) / rows_per_wg) * 128u, 1, 1, 128, 1, 1,
                            &ka_md, sizeof(ka_md), NULL));
    return 0;
}

static int dispatch_hc_mix_prenormed(gzla_qwen4_t *m,
                                      const gzla_gpu_weight_t *w_down,
                                      const gzla_gpu_weight_t *w_up,
                                      uint32_t down_rows) {
    uint32_t D = m->hp.n_embd;
    uint32_t HC_D = m->hp.hc_count * D;
    float inv_hc = 1.0f / (float)m->hp.hc_count;

    GPU_TRY(dispatch_gemv(m, w_down, m->b_xn.gpu_va, m->b_lo_inj.gpu_va, down_rows, HC_D, inv_hc));

    if (w_up->type == GGML_TYPE_Q4_0 && m->hp.hc_lowrank == 256u && m->hp.hc_count == 4u) {
        /* Fused SiLU(lo[0..255]) + Up GEMV (4 streams) + Sigmoid Gate + Mean -> b_cur */
        struct __attribute__((packed)) { uint64_t w_up, lo, xn, out; uint32_t D; uint32_t pad; } ka_u = {
            w_up->buf.gpu_va, m->b_lo_inj.gpu_va, m->b_xn.gpu_va, m->b_cur.gpu_va, D, 0
        };
        GPU_TRY(gzla_kfd_dispatch_async(&m->kfd, &m->k_hc_up_gate_mean,
                                ((D + 31u) / 32u) * 256u, 1, 1, 256, 1, 1, &ka_u, sizeof(ka_u), NULL));
    } else {
        struct __attribute__((packed)) { uint64_t x; uint32_t N; uint32_t pad; } ka_s = {
            m->b_lo_inj.gpu_va, m->hp.hc_lowrank, 0
        };
        GPU_TRY(gzla_kfd_dispatch_async(&m->kfd, &m->k_silu,
                                ((m->hp.hc_lowrank + 255u) / 256u) * 256u, 1, 1, 256, 1, 1, &ka_s, sizeof(ka_s), NULL));
        GPU_TRY(dispatch_gemv(m, w_up, m->b_lo_inj.gpu_va, m->b_hc_gate.gpu_va, HC_D, m->hp.hc_lowrank, 1.0f));
        struct __attribute__((packed)) { uint64_t xn, g, out; uint32_t D; uint32_t pad; } ka_p = {
            m->b_xn.gpu_va, m->b_hc_gate.gpu_va, m->b_cur.gpu_va, D, 0
        };
        GPU_TRY(gzla_kfd_dispatch_async(&m->kfd, &m->k_hc_pre_mix,
                                ((D + 255u) / 256u) * 256u, 1, 1, 256, 1, 1, &ka_p, sizeof(ka_p), NULL));
    }
    return 0;
}

static int dispatch_hc_mix(gzla_qwen4_t *m,
                            const gzla_gpu_weight_t *w_norm,
                            const gzla_gpu_weight_t *w_down,
                            const gzla_gpu_weight_t *w_up,
                            uint32_t down_rows) {
    uint32_t D = m->hp.n_embd;
    struct __attribute__((packed)) { uint64_t x, w, out; uint32_t D; float eps; } ka_n = {
        m->b_res_hc.gpu_va, w_norm->buf.gpu_va, m->b_xn.gpu_va, D, m->hp.rms_norm_eps
    };
    GPU_TRY(gzla_kfd_dispatch_async(&m->kfd, &m->k_hc_norm,
                            m->hp.hc_count * 256u, 1, 1, 256, 1, 1, &ka_n, sizeof(ka_n), NULL));
    GPU_TRY(dispatch_hc_mix_prenormed(m, w_down, w_up, down_rows));
    return 0;
}

static int dispatch_hc_combine(gzla_qwen4_t *m) {
    uint32_t D = m->hp.n_embd;
    uint32_t HC_D = m->hp.hc_count * D;
    uint64_t inj_va = m->b_lo_inj.gpu_va + (uint64_t)m->hp.hc_lowrank * 4u;
    struct __attribute__((packed)) { uint64_t res, blk, inj; uint32_t D; uint32_t pad; } ka = {
        m->b_res_hc.gpu_va, m->b_block_out.gpu_va, inj_va, D, 0
    };
    GPU_TRY(gzla_kfd_dispatch_async(&m->kfd, &m->k_hc_post,
                            ((HC_D + 255u) / 256u) * 256u, 1, 1, 256, 1, 1, &ka, sizeof(ka), NULL));
    return 0;
}

static int dispatch_hc_combine_and_norm(gzla_qwen4_t *m, const gzla_gpu_weight_t *next_norm) {
    uint32_t D = m->hp.n_embd;
    uint64_t inj_va = m->b_lo_inj.gpu_va + (uint64_t)m->hp.hc_lowrank * 4u;
    struct __attribute__((packed)) { uint64_t res, blk, inj, nw, xn; uint32_t D; float eps; } ka = {
        m->b_res_hc.gpu_va, m->b_block_out.gpu_va, inj_va,
        next_norm->buf.gpu_va, m->b_xn.gpu_va, D, m->hp.rms_norm_eps
    };
    GPU_TRY(gzla_kfd_dispatch_async(&m->kfd, &m->k_hc_post_norm,
                            m->hp.hc_count * 256u, 1, 1, 256, 1, 1, &ka, sizeof(ka), NULL));
    return 0;
}

static int dispatch_buf_copy(gzla_qwen4_t *m, uint64_t dst_va, uint64_t src_va, uint32_t n_floats, bool barrier) {
    struct __attribute__((packed)) { uint64_t dst, src; uint32_t N; uint32_t pad; } ka = { dst_va, src_va, n_floats, 0 };
    GPU_TRY(gzla_kfd_dispatch_ex(&m->kfd, &m->k_buf_copy,
                         ((n_floats + 255u) / 256u) * 256u, 1, 1, 256, 1, 1,
                         &ka, sizeof(ka), barrier, false, NULL));
    return 0;
}

static int capture_hidden(gzla_qwen4_t *m, uint64_t hc, uint64_t cur) {
    uint32_t D = m->hp.n_embd;
    GPU_TRY(dispatch_buf_copy(m, m->mtp.b_hidden_hc.gpu_va, hc, D * m->hp.hc_count, true));
    return dispatch_buf_copy(m, m->mtp.b_hidden_in.gpu_va, cur, D, true);
}

static bool valid_token(const gzla_qwen4_t *m, int32_t tok) {
    return tok >= 0 && (uint32_t)tok < m->hp.vocab_size;
}

static int gather_inputs(gzla_qwen4_t *m, const int32_t *tokens, uint32_t T, bool batch) {
    if (m->kfd.faulted) return m->kfd.last_error;
    uint32_t pos0 = m->tok_pos, D = m->hp.n_embd, HC_D = m->hp.hc_count * D;
    if (!tokens || !T || T > (batch ? Q4_BATCH_MAX : 1u) || pos0 > m->max_ctx ||
        T > m->max_ctx - pos0 || !m->t_tok_embd || !m->tok_hist) return -EINVAL;
    for (uint32_t t = 0; t < T; ++t) if (!valid_token(m, tokens[t])) return -EINVAL;
    /* 1. Host gather T embeddings + T PLE rows + T RoPE cos/sin tables */
    float *res_hc = (float *)(batch ? m->pb_res_hc.ptr : m->b_res_hc.ptr);
    size_t tok_row_bytes = gzla_gguf_row_bytes(m->t_tok_embd->type, D);
    float *ple_out = (float *)(batch ? m->pb_ple_emb.ptr : m->b_ple_emb.ptr);
    size_t ple_row_bytes = m->t_ple_embd ? gzla_gguf_row_bytes(m->t_ple_embd->type, m->hp.ple_head_dim) : 0;
    uint32_t half_rot = m->hp.n_rot / 2u;
    double inv_freq[32]; /* n_rot <= 64, checked before loading weights */
    for (uint32_t i = 0; i < half_rot; i++) {
        inv_freq[i] = pow((double)m->hp.rope_freq_base, -2.0 * (double)i / (double)m->hp.n_rot);
    }
    float *cp = (float *)(batch ? m->pb_cos.ptr : m->b_cos.ptr);
    float *sp = (float *)(batch ? m->pb_sin.ptr : m->b_sin.ptr);

    for (uint32_t t = 0; t < T; t++) {
        uint32_t pos = pos0 + t;
        int32_t tok = tokens[t];
        m->tok_hist[pos] = tok;
        float *rh_t = res_hc + (size_t)t * HC_D;
        if (gzla_dequant_row(m->t_tok_embd->type,
                         (const uint8_t *)m->t_tok_embd->data + (size_t)tok * tok_row_bytes, rh_t, D)) return -EINVAL;
        for (uint32_t c = 1; c < m->hp.hc_count; c++) {
            memcpy(rh_t + (size_t)c * D, rh_t, D * sizeof(float));
        }
        if (m->hp.ple_layer >= 0 && m->t_ple_embd) {
            int64_t ctx[8];
            int64_t eos = m->hp.ple_eos_token_id;
            ctx[0] = tok;
            bool cut = false;
            for (uint32_t s = 1; s < m->hp.ple_ngram_size; s++) {
                int32_t prev = (cut || pos < s) ? -1 : m->tok_hist[pos - s];
                cut = cut || (prev < 0) || (prev == eos);
                ctx[s] = cut ? eos : prev;
            }
            float *pe_t = ple_out + (size_t)t * D;
            memset(pe_t, 0, (size_t)D * sizeof(float));
            for (uint32_t n = 2; n <= m->hp.ple_ngram_size; n++) {
                uint64_t mixed = (uint64_t)ctx[0] * m->hp.ple_multipliers[0];
                for (uint32_t j = 1; j < n; j++) mixed ^= (uint64_t)ctx[j] * m->hp.ple_multipliers[j];
                uint32_t base = (n - 2u) * m->hp.ple_heads_per_ngram;
                for (uint32_t g = 0; g < m->hp.ple_heads_per_ngram; g++) {
                    uint32_t hi = base + g;
                    uint64_t row = (mixed % m->hp.ple_head_vocab_sizes[hi]) + m->hp.ple_head_offsets[hi];
                    if (gzla_dequant_row(m->t_ple_embd->type,
                                     (const uint8_t *)m->t_ple_embd->data + row * ple_row_bytes,
                                     pe_t + (size_t)hi * m->hp.ple_head_dim, m->hp.ple_head_dim)) return -EINVAL;
                }
            }
        }
        for (uint32_t i = 0; i < half_rot; i++) {
            double ang  = (double)pos * inv_freq[i];
            cp[(size_t)t * half_rot + i] = (float)cos(ang);
            sp[(size_t)t * half_rot + i] = (float)sin(ang);
        }
    }
    gzla_kfd_mark_cpu_write(&m->kfd);
    gzla_kfd_flush_cpu_cache(res_hc, (size_t)T * HC_D * sizeof(float));
    if (m->hp.ple_layer >= 0 && m->t_ple_embd) gzla_kfd_flush_cpu_cache(ple_out, (size_t)T * D * sizeof(float));
    gzla_kfd_flush_cpu_cache(cp, (size_t)T * half_rot * sizeof(float));
    gzla_kfd_flush_cpu_cache(sp, (size_t)T * half_rot * sizeof(float));
    /* This is the common boundary for argmax, sampled decode and each real
     * prefill chunk (including a one-token tail using the decode kernels). */
    if (m->tp && !m->tp->first) {
        int rc = gzla_tp_bcast_ctrl(m->tp->link, batch ? GZLA_TP_PREFILL : GZLA_TP_FORWARD, tokens, T);
        if (rc) return gzla_kfd_fault(&m->kfd, rc);
    }
    return 0;
}

static int qwen4_forward_impl(gzla_qwen4_t *m, int32_t token_id, bool compute_logits, bool gpu_argmax,
                              const float **logits_out) {
    *logits_out = NULL;
    uint32_t pos = m->tok_pos;
    GPU_TRY(gather_inputs(m, &token_id, 1, false));
    gzla_kfd_set_window(&m->kfd, DECODE_BASE_US, 1, pos + 1);
    uint32_t D = m->hp.n_embd, F = m->hp.n_ff_exp;

    /* 4. Queue transformer layers in bounded batches. */
    uint32_t HC_D = m->hp.hc_count * D;
    uint32_t down_inj_rows = m->hp.hc_lowrank + m->hp.hc_count; /* 260 */
    bool dbg  = (getenv("GZLA_DEBUG") != NULL && pos == 0);
    bool prof = (getenv("GZLA_PROFILE") != NULL && compute_logits && pos == 10);
    double p_hc = 0, p_ple = 0, p_gdn = 0, p_qsa = 0, p_moe_r = 0, p_moe_gu = 0, p_sh = 0, p_moe_d = 0, p_lm = 0;
    double pt0 = 0;
    #define PROF_SYNC() do { if (prof) GPU_TRY(drain(m, m->b_res_hc.gpu_va, HC_D, false)); } while (0)

    bool xn_ready = false;
    bool shared = !m->tp || !m->tp->first;
    for (uint32_t il = 0; il < m->hp.n_layer; il++) {
        gzla_qwen4_layer_t *L = &m->layers[il];

        /* 4a. PLE n-gram injection (layer 1) */
        if (L->is_ple) {
            if (prof) { PROF_SYNC(); pt0 = now_sec(); }
            GPU_TRY(dispatch_gemv_ex(m, &L->ple_key,   m->b_ple_emb.gpu_va, m->b_ple_key.gpu_va, HC_D, D, 1.0f, true));
            GPU_TRY(dispatch_gemv_ex(m, &L->ple_value, m->b_ple_emb.gpu_va, m->b_ple_val.gpu_va, D, D, 1.0f, false));
            struct __attribute__((packed)) {
                uint64_t k, v, r, nk, nq, nc, go, no; uint32_t D; float eps;
            } ka_pg = {
                m->b_ple_key.gpu_va, m->b_ple_val.gpu_va, m->b_res_hc.gpu_va,
                L->ple_norm_key.buf.gpu_va, L->ple_norm_query.buf.gpu_va, L->ple_norm_conv.buf.gpu_va,
                m->b_ple_gated.gpu_va, m->b_ple_normed.gpu_va, D, m->hp.rms_norm_eps
            };
            GPU_TRY(gzla_kfd_dispatch_async(&m->kfd, &m->k_ple_gate,
                                    m->hp.hc_count * 32u, 1, 1, 32, 1, 1, &ka_pg, sizeof(ka_pg), NULL));
            struct __attribute__((packed)) {
                uint64_t n, g, st, w, r; uint32_t C; uint32_t pad;
            } ka_pc = {
                m->b_ple_normed.gpu_va, m->b_ple_gated.gpu_va, L->ple_conv_state.gpu_va,
                L->ple_conv1d.buf.gpu_va, m->b_res_hc.gpu_va, HC_D, 0
            };
            GPU_TRY(gzla_kfd_dispatch_async(&m->kfd, &m->k_ple_conv,
                                    ((HC_D + 255u) / 256u) * 256u, 1, 1, 256, 1, 1, &ka_pc, sizeof(ka_pc), NULL));
            xn_ready = false;
        }

        if (prof && L->is_ple) { PROF_SYNC(); p_ple += now_sec() - pt0; }

        /* 4b. HC pre-mix before token mixer */
        if (prof) { PROF_SYNC(); pt0 = now_sec(); }
        if (xn_ready) GPU_TRY(dispatch_hc_mix_prenormed(m, &L->hc_attn_down_inject, &L->hc_attn_up, down_inj_rows));
        else          GPU_TRY(dispatch_hc_mix(m, &L->hc_attn_norm, &L->hc_attn_down_inject, &L->hc_attn_up, down_inj_rows));
        xn_ready = false;
        if (prof) { PROF_SYNC(); p_hc += now_sec() - pt0; pt0 = now_sec(); }

        /* 4c. Token mixer: Linear Attention (Gated DeltaNet) or Full Attention (QSA) */
        if (L->is_linear) {
            uint32_t n_kh      = m->hp.ssm_group_count;
            uint32_t n_vh      = m->hp.ssm_dt_rank;
            uint32_t hd        = m->hp.ssm_state_size;
            uint32_t gdn_inner = n_vh * hd;
            uint32_t conv_c    = (2u * n_kh + n_vh) * hd;
            uint32_t qkvz_c    = conv_c + gdn_inner;
            uint32_t ba_c      = 2u * n_vh;

            if (!L->has_split_qkv_gate) {
                GPU_TRY(dispatch_gemv_ex(m, &L->attn_qkv_gate, m->b_cur.gpu_va, m->b_qkvz.gpu_va, qkvz_c, D, 1.0f, true));
            } else {
                GPU_TRY(dispatch_gemv_ex(m, &L->attn_qkv_gate, m->b_cur.gpu_va, m->b_qkvz.gpu_va, conv_c, D, 1.0f, true));
                GPU_TRY(dispatch_gemv_ex(m, &L->attn_gate,     m->b_cur.gpu_va, m->b_qkvz.gpu_va + (uint64_t)conv_c * 4u, gdn_inner, D, 1.0f, false));
            }
            GPU_TRY(dispatch_gemv_ex(m, &L->ssm_beta_alpha, m->b_cur.gpu_va, m->b_ba.gpu_va, ba_c, D, 1.0f, false));

            /* FUSED causal conv1d + SiLU + Q/K L2-norm (64 heads of 128ch = 8192ch) */
            struct __attribute__((packed)) { uint64_t in, st, w, out; uint32_t nqk; float eps; } ka_cl = {
                m->b_qkvz.gpu_va, L->gdn_conv_state.gpu_va, L->ssm_conv1d.buf.gpu_va, m->b_conv_out.gpu_va,
                n_kh * 2u, m->hp.rms_norm_eps
            };
            GPU_TRY(gzla_kfd_dispatch_async(&m->kfd, &m->k_gdn_conv_l2,
                                    (conv_c / hd) * 32u, 1, 1, 32, 1, 1, &ka_cl, sizeof(ka_cl), NULL));

            uint64_t q_va = m->b_conv_out.gpu_va;
            uint64_t k_va = m->b_conv_out.gpu_va + (uint64_t)(n_kh * hd) * 4u;
            uint64_t v_va = m->b_conv_out.gpu_va + (uint64_t)(2u * n_kh * hd) * 4u;
            struct __attribute__((packed)) { uint64_t q, k, v, ba, dt, a, st, out; uint32_t nkh, nvh; } ka_r = {
                q_va, k_va, v_va, m->b_ba.gpu_va, L->ssm_dt.buf.gpu_va, L->ssm_a.buf.gpu_va,
                L->gdn_ssm_state.gpu_va, m->b_gdn_out.gpu_va, n_kh, n_vh
            };
            GPU_TRY(gzla_kfd_dispatch_async(&m->kfd, &m->k_gdn_rec_fused,
                                    ((n_vh * hd + 3u) / 4u) * 128u, 1, 1, 128, 1, 1, &ka_r, sizeof(ka_r), NULL));

            uint64_t z_va = m->b_qkvz.gpu_va + (uint64_t)conv_c * 4u;
            struct __attribute__((packed)) { uint64_t ao, z, sn, fo; uint32_t hd; float eps; } ka_gn = {
                m->b_gdn_out.gpu_va, z_va, L->ssm_norm.buf.gpu_va, m->b_gdn_norm.gpu_va, hd, m->hp.rms_norm_eps
            };
            GPU_TRY(gzla_kfd_dispatch_async(&m->kfd, &m->k_gdn_norm,
                                    n_vh * 32u, 1, 1, 32, 1, 1, &ka_gn, sizeof(ka_gn), NULL));

            GPU_TRY(dispatch_gemv(m, &L->ssm_out, m->b_gdn_norm.gpu_va, m->b_block_out.gpu_va, D, n_vh * hd, 1.0f));
        } else {
            uint32_t H = m->hp.n_head, KVH = m->hp.n_head_kv, HD = m->hp.head_dim;
            GPU_TRY(dispatch_gemv_ex(m, &L->attn_q, m->b_cur.gpu_va, m->b_q_full.gpu_va, H * HD * 2u, D, 1.0f, true));
            GPU_TRY(dispatch_gemv_ex(m, &L->attn_k, m->b_cur.gpu_va, m->b_k_cur.gpu_va,  KVH * HD,    D, 1.0f, false));
            GPU_TRY(dispatch_gemv_ex(m, &L->attn_v, m->b_cur.gpu_va, m->b_v_cur.gpu_va,  KVH * HD,    D, 1.0f, false));

            struct __attribute__((packed)) {
                uint64_t qf, ki, vi, qn, kn, ct, st, qo, go, kc, vc;
                uint32_t nh, nkvh, hd, nrot, pos; float eps; uint64_t fault;
            } ka_rp = {
                m->b_q_full.gpu_va, m->b_k_cur.gpu_va, m->b_v_cur.gpu_va,
                L->attn_q_norm.buf.gpu_va, L->attn_k_norm.buf.gpu_va,
                m->b_cos.gpu_va, m->b_sin.gpu_va,
                m->b_q_rot.gpu_va, m->b_q_gate.gpu_va,
                L->k_cache.gpu_va, L->v_cache.gpu_va,
                H, KVH, HD, m->hp.n_rot, pos, m->hp.rms_norm_eps, (uintptr_t)m->kfd.fault_flag
            };
            GPU_TRY(gzla_kfd_dispatch_async(&m->kfd, &m->k_qsa_rope,
                                    (H + KVH) * 32u, 1, 1, 32, 1, 1, &ka_rp, sizeof(ka_rp), NULL));

            struct __attribute__((packed)) {
                uint64_t q, g, kc, vc, out; uint32_t nh, nkvh, hd, sl; float inv_sd; uint32_t pad; uint64_t fault;
            } ka_at = {
                m->b_q_rot.gpu_va, m->b_q_gate.gpu_va, L->k_cache.gpu_va, L->v_cache.gpu_va,
                m->b_attn_out.gpu_va, H, KVH, HD, pos + 1u, 1.0f / sqrtf((float)HD), 0, (uintptr_t)m->kfd.fault_flag
            };
            GPU_TRY(gzla_kfd_dispatch_async(&m->kfd, &m->k_qsa_attn,
                                    H * 256u, 1, 1, 256, 1, 1, &ka_at, sizeof(ka_at), NULL));

            GPU_TRY(dispatch_gemv(m, &L->attn_output, m->b_attn_out.gpu_va, m->b_block_out.gpu_va, D, H * HD, 1.0f));
        }

        if (prof) { PROF_SYNC(); double dt = now_sec() - pt0; if (L->is_linear) p_gdn += dt; else p_qsa += dt; pt0 = now_sec(); }

        /* 4d+4e. FUSED HC combine after token mixer + grouped RMSNorm for MoE FFN */
        GPU_TRY(dispatch_hc_combine_and_norm(m, &L->hc_ffn_norm));
        GPU_TRY(dispatch_hc_mix_prenormed(m, &L->hc_ffn_down_inject, &L->hc_ffn_up, down_inj_rows));
        if (prof) { PROF_SYNC(); p_hc += now_sec() - pt0; pt0 = now_sec(); }

        /* 4f. MoE Router + Overlapped Shared-Expert Gate+Up+SwiGLU + Fused Top-K Softmax */
        GPU_TRY(dispatch_gemv_ex(m, &L->ffn_gate_inp, m->b_cur.gpu_va, m->b_router.gpu_va, m->hp.n_expert, D, 1.0f, true));
        if (shared && L->ffn_gate_shexp.type == GGML_TYPE_Q4_0 && L->ffn_up_shexp.type == GGML_TYPE_Q4_0 && (D % 1024u) == 0) {
            struct __attribute__((packed)) { uint64_t wg, wu, x, act; uint32_t F, K; } ka_sgu = {
                L->ffn_gate_shexp.buf.gpu_va, L->ffn_up_shexp.buf.gpu_va, m->b_cur.gpu_va, m->b_sh_act.gpu_va, F, D
            };
            GPU_TRY(gzla_kfd_dispatch_ex(&m->kfd, &m->k_sh_gate_up,
                                 ((F + 7u) / 8u) * 256u, 1, 1, 256, 1, 1, &ka_sgu, sizeof(ka_sgu), false, false, NULL));
        } else if (shared) {
            GPU_TRY(dispatch_gemv_ex(m, &L->ffn_gate_shexp, m->b_cur.gpu_va, m->b_sh_gate_v.gpu_va, F, D, 1.0f, false));
            GPU_TRY(dispatch_gemv_ex(m, &L->ffn_up_shexp,   m->b_cur.gpu_va, m->b_sh_up_v.gpu_va,   F, D, 1.0f, false));
            struct __attribute__((packed)) { uint64_t g, u, o; uint32_t N, pad; } ka_sw = {
                m->b_sh_gate_v.gpu_va, m->b_sh_up_v.gpu_va, m->b_sh_act.gpu_va, F, 0
            };
            GPU_TRY(gzla_kfd_dispatch_async(&m->kfd, &m->k_swiglu,
                                    ((F + 255u) / 256u) * 256u, 1, 1, 256, 1, 1, &ka_sw, sizeof(ka_sw), NULL));
        }
        GPU_TRY(dispatch_router(m, L, false, 1));

        if (prof) { PROF_SYNC(); p_moe_r += now_sec() - pt0; pt0 = now_sec(); }
        /* 4g. Fused top-K expert Gate + Up + SwiGLU overlapped with Shared Expert Down */
        GPU_TRY(dispatch_moe_gate_up_decode(m, L));
        if (shared) GPU_TRY(dispatch_gemv_ex(m, &L->ffn_down_shexp, m->b_sh_act.gpu_va, m->b_sh_down.gpu_va, D, F, 1.0f, false));

        if (prof) { PROF_SYNC(); p_moe_gu += now_sec() - pt0; pt0 = now_sec(); }
        if (prof) { p_sh += 0.0; }
        /* 4i. Fused top-K expert Down + Weighted Sum + Shared Expert Add */
        GPU_TRY(dispatch_moe_down_decode(m, L));

        if (prof) { PROF_SYNC(); p_moe_d += now_sec() - pt0; pt0 = now_sec(); }
        /* 4j. FUSED HC combine after MoE FFN + next layer's (or head's) grouped RMSNorm */
        if (il + 1u < m->hp.n_layer && !m->layers[il + 1u].is_ple) {
            GPU_TRY(dispatch_hc_combine_and_norm(m, &m->layers[il + 1u].hc_attn_norm));
            xn_ready = true;
        } else if (il + 1u == m->hp.n_layer && compute_logits) {
            GPU_TRY(dispatch_hc_combine_and_norm(m, &m->output_hc_norm));
            xn_ready = true;
        } else {
            GPU_TRY(dispatch_hc_combine(m));
            xn_ready = false;
        }
        if (prof) { PROF_SYNC(); p_hc += now_sec() - pt0; }

        /* TP already drains at every MoE boundary. */
        if (!m->tp && (il + 1) % 16 == 0 && il + 1 < m->hp.n_layer)
            GPU_TRY(drain(m, m->b_res_hc.gpu_va, HC_D, false));
        if (dbg && (il <= 6 || il == m->hp.n_layer - 1u)) {
            GPU_TRY(drain(m, m->b_res_hc.gpu_va, HC_D, false));
            gzla_kfd_flush_cpu_cache(m->b_res_hc.ptr, (size_t)HC_D * sizeof(float));
            const float *rh = (const float *)m->b_res_hc.ptr;
            int nans = 0; double ss = 0.0; float mx = 0.0f;
            for (uint32_t i = 0; i < HC_D; i++) {
                if (isnan(rh[i]) || isinf(rh[i])) nans++;
                else { ss += (double)rh[i] * rh[i]; float a = fabsf(rh[i]); if (a > mx) mx = a; }
            }
            printf("[dbg] L%u (%s%s): res_hc rms=%.4g max=%.4g nans=%d\n",
                   il, L->is_linear ? "GDN" : "QSA", L->is_ple ? "+PLE" : "",
                   sqrt(ss / HC_D), mx, nans);
        }
    }

    /* 5. Final Head HC mix + Q6_K LM head (or quick sync if prefill non-last token) */
    if (compute_logits) {
        if (prof) { PROF_SYNC(); pt0 = now_sec(); }
        if (xn_ready) GPU_TRY(dispatch_hc_mix_prenormed(m, &m->output_hc_down, &m->output_hc_up, m->hp.hc_lowrank));
        else          GPU_TRY(dispatch_hc_mix(m, &m->output_hc_norm, &m->output_hc_down, &m->output_hc_up, m->hp.hc_lowrank));
        if (prof) { PROF_SYNC(); p_hc += now_sec() - pt0; pt0 = now_sec(); }
        if (m->mtp.loaded) GPU_TRY(capture_hidden(m, m->b_res_hc.gpu_va, m->b_cur.gpu_va));
        GPU_TRY(dispatch_lm_head(m, m->b_cur.gpu_va, m->b_logits.gpu_va));
        if (gpu_argmax) GPU_TRY(dispatch_argmax(m, m->b_arg_out.gpu_va));
    }
    GPU_TRY(drain(m, m->b_res_hc.gpu_va, HC_D, compute_logits && !gpu_argmax));
    /* The argmax caller commits the position after validating the token. */
    if (!gpu_argmax) m->tok_pos = pos + 1;
    if (compute_logits && !gpu_argmax) {
        gzla_kfd_flush_cpu_cache(m->b_logits.ptr, (size_t)m->hp.vocab_size * sizeof(float));
        *logits_out = m->b_logits.ptr;
    }
    if (prof) {
        p_lm = now_sec() - pt0;
        double tot = p_ple + p_hc + p_gdn + p_qsa + p_moe_r + p_moe_gu + p_sh + p_moe_d + p_lm;
        printf("\n[prof pos=%u] total=%.2fms | HC=%.2f GDN=%.2f QSA=%.2f Router=%.2f MoE_GU=%.2f ShExp=%.2f MoE_Down=%.2f PLE=%.2f LM_Q6K=%.2f\n",
               pos, tot*1e3, p_hc*1e3, p_gdn*1e3, p_qsa*1e3, p_moe_r*1e3, p_moe_gu*1e3, p_sh*1e3, p_moe_d*1e3, p_ple*1e3, p_lm*1e3);
    }
    #undef PROF_SYNC
    return 0;
}

const float *gzla_qwen4_forward(gzla_qwen4_t *m, int32_t token_id, bool compute_logits) {
    const float *logits;
    return qwen4_forward_impl(m, token_id, compute_logits, false, &logits) ? NULL : logits;
}

int32_t gzla_qwen4_forward_argmax(gzla_qwen4_t *m, int32_t token_id) {
    const float *unused;
    GPU_TRY(qwen4_forward_impl(m, token_id, true, true, &unused));
    int32_t tok = *(const volatile int32_t *)m->b_arg_out.ptr;
    if (!valid_token(m, tok)) return gzla_kfd_fault(&m->kfd, -EIO);
    ++m->tok_pos;
    return tok;
}

static int dispatch_gemm_ex(gzla_qwen4_t *m, const gzla_gpu_weight_t *w,
                            uint64_t x_va, uint64_t y_va,
                            uint32_t M, uint32_t K, uint32_t T, float scale_out, bool barrier) {
    if (!dense_layout(w->type, K)) return gzla_kfd_fault(&m->kfd, -EINVAL);
    const gzla_kernel_t *k;
    switch (w->type) {
        case GGML_TYPE_Q4_0: k = &m->k_pf_gemm_q4; break;
        case GGML_TYPE_Q4_1: k = &m->k_pf_gemm_q4a; break;
        case GGML_TYPE_Q8_0: k = &m->k_pf_gemm_q8_0; break;
        case GGML_TYPE_F32:  k = &m->k_pf_gemm_f32; break;
        default: return gzla_kfd_fault(&m->kfd, -EINVAL);
    }
    struct { uint64_t w, x, y; uint32_t M, K, T; float s; } ka = {
        w->buf.gpu_va, x_va, y_va, M, K, T, scale_out
    };
    return gzla_kfd_dispatch_ex(&m->kfd, k,
                                ((M + 63u) / 64u) * 128u, (T + 63u) / 64u, 1, 128, 1, 1,
                                &ka, sizeof(ka), barrier, false, NULL);
}

/* Group all global winners once. A slice of the prefix sums indexes the
 * local weights starting at expert zero, retaining absolute sorted slots. */
static uint64_t expert_offsets(const gzla_qwen4_t *m) {
    return m->pb_exp_off.gpu_va + (m->tp ? m->tp->first * sizeof(uint32_t) : 0);
}

static int dispatch_moe_gate_up_prefill(gzla_qwen4_t *m, const gzla_qwen4_layer_t *L) {
    if (!expert_layout(&m->hp, L->ffn_gate_exps.type, L->ffn_up_exps.type, L->ffn_down_exps.type))
        return gzla_kfd_fault(&m->kfd, -EINVAL);
    uint32_t D = m->hp.n_embd, F = m->hp.n_ff_exp;
    struct __attribute__((packed)) {
        uint64_t wg, wu, x, eoff, sorted, act; uint32_t F, K, tk, pad;
    } ka_mgu = {
        L->ffn_gate_exps.buf.gpu_va, L->ffn_up_exps.buf.gpu_va, m->pb_cur.gpu_va,
        expert_offsets(m), m->pb_sorted.gpu_va, m->pb_exp_act.gpu_va, F, D, m->hp.n_expert_used, 0
    };
    const gzla_kernel_t *k;
    if (L->ffn_gate_exps.type == GGML_TYPE_Q4_0) k = &m->k_pf_moe_gu;
    else if (L->ffn_gate_exps.type == GGML_TYPE_Q8_0)      k = &m->k_pf_moe_gu_q8_0;
    else if (L->ffn_gate_exps.type == GGML_TYPE_Q4_K) k = &m->k_pf_moe_gu_q4k;
    else if (L->ffn_gate_exps.type == GGML_TYPE_Q5_K) k = &m->k_pf_moe_gu_q5k;
    else return gzla_kfd_fault(&m->kfd, -EINVAL);
    GPU_TRY(gzla_kfd_dispatch_async(&m->kfd, k,
                            ((F + 63u) / 64u) * 128u, m->tp ? m->tp->count : m->hp.n_expert,
                            1, 128, 1, 1, &ka_mgu, sizeof(ka_mgu), NULL));
    return 0;
}

static int dispatch_moe_down_prefill(gzla_qwen4_t *m, const gzla_qwen4_layer_t *L) {
    if (!expert_layout(&m->hp, L->ffn_gate_exps.type, L->ffn_up_exps.type, L->ffn_down_exps.type))
        return gzla_kfd_fault(&m->kfd, -EINVAL);
    uint32_t D = m->hp.n_embd, F = m->hp.n_ff_exp;
    struct __attribute__((packed)) { uint64_t wd, act, eoff, sorted, dout; uint32_t D, F; } ka_md = {
        L->ffn_down_exps.buf.gpu_va, m->pb_exp_act.gpu_va, expert_offsets(m),
        m->pb_sorted.gpu_va, m->pb_exp_down.gpu_va, D, F
    };
    const gzla_kernel_t *k;
    if (L->ffn_down_exps.type == GGML_TYPE_Q4_1) k = &m->k_pf_moe_dn_q4a;
    else if (L->ffn_down_exps.type == GGML_TYPE_Q4_0)      k = &m->k_pf_moe_dn_q4;
    else if (L->ffn_down_exps.type == GGML_TYPE_Q8_0) k = &m->k_pf_moe_dn_q8_0;
    else if (L->ffn_down_exps.type == GGML_TYPE_Q5_1) k = &m->k_pf_moe_dn_q5_1;
    else return gzla_kfd_fault(&m->kfd, -EINVAL);
    GPU_TRY(gzla_kfd_dispatch_async(&m->kfd, k,
                            ((D + 63u) / 64u) * 128u, m->tp ? m->tp->count : m->hp.n_expert,
                            1, 128, 1, 1, &ka_md, sizeof(ka_md), NULL));
    return 0;
}

static int dispatch_tp_combine(gzla_qwen4_t *m, uint32_t T) {
    const qwen_tp_t *tp = m->tp;
    struct { uint64_t down, ids, ew, shd, shg, out; uint32_t D, tk, first, count; } args = {
        m->pb_exp_down.gpu_va, m->pb_exp_ids.gpu_va, m->pb_exp_w.gpu_va, m->pb_sh_down.gpu_va,
        m->pb_sh_gate.gpu_va, m->pb_block_out.gpu_va, m->hp.n_embd, m->hp.n_expert_used, tp->first, tp->count
    };
    GPU_TRY(gzla_kfd_dispatch_async(&m->kfd, &tp->k_tp_combine, ((args.D + 255) / 256) * 256,
                                    T, 1, 256, 1, 1, &args, sizeof(args), NULL));
    return tp_reduce(m, &m->pb_block_out, T * args.D);
}

static int dispatch_hc_mix_batch(gzla_qwen4_t *m,
                                  const gzla_gpu_weight_t *w_norm,
                                  const gzla_gpu_weight_t *w_down,
                                  const gzla_gpu_weight_t *w_up,
                                  uint32_t down_rows, uint32_t T) {
    uint32_t D = m->hp.n_embd;
    uint32_t HC_D = m->hp.hc_count * D;
    float inv_hc = 1.0f / (float)m->hp.hc_count;
    struct __attribute__((packed)) { uint64_t x, w, out; uint32_t D; float eps; } ka_n = {
        m->pb_res_hc.gpu_va, w_norm->buf.gpu_va, m->pb_xn.gpu_va, D, m->hp.rms_norm_eps
    };
    GPU_TRY(gzla_kfd_dispatch_async(&m->kfd, &m->k_pf_hc_norm,
                            m->hp.hc_count * 256u, T, 1, 256, 1, 1, &ka_n, sizeof(ka_n), NULL));
    GPU_TRY(dispatch_gemm_ex(m, w_down, m->pb_xn.gpu_va, m->pb_lo_inj.gpu_va, down_rows, HC_D, T, inv_hc, true));
    struct __attribute__((packed)) { uint64_t s, d; uint32_t st, N; } ka_se = {
        m->pb_lo_inj.gpu_va, m->pb_lo_silu.gpu_va, down_rows, m->hp.hc_lowrank
    };
    GPU_TRY(gzla_kfd_dispatch_async(&m->kfd, &m->k_pf_silu_ext,
                            ((m->hp.hc_lowrank + 255u) / 256u) * 256u, T, 1, 256, 1, 1, &ka_se, sizeof(ka_se), NULL));
    GPU_TRY(dispatch_gemm_ex(m, w_up, m->pb_lo_silu.gpu_va, m->pb_hc_gate.gpu_va, HC_D, m->hp.hc_lowrank, T, 1.0f, true));
    struct __attribute__((packed)) { uint64_t xn, g, out; uint32_t D, pad; } ka_p = {
        m->pb_xn.gpu_va, m->pb_hc_gate.gpu_va, m->pb_cur.gpu_va, D, 0
    };
    GPU_TRY(gzla_kfd_dispatch_async(&m->kfd, &m->k_pf_hc_pre,
                            ((D + 255u) / 256u) * 256u, T, 1, 256, 1, 1, &ka_p, sizeof(ka_p), NULL));
    return 0;
}

static int dispatch_hc_combine_batch(gzla_qwen4_t *m, uint32_t down_rows, uint32_t T) {
    uint32_t D = m->hp.n_embd;
    uint32_t HC_D = m->hp.hc_count * D;
    struct __attribute__((packed)) { uint64_t r, b, li; uint32_t D, io, is, pad; } ka = {
        m->pb_res_hc.gpu_va, m->pb_block_out.gpu_va, m->pb_lo_inj.gpu_va,
        D, m->hp.hc_lowrank, down_rows, 0
    };
    GPU_TRY(gzla_kfd_dispatch_async(&m->kfd, &m->k_pf_hc_post,
                            ((HC_D + 255u) / 256u) * 256u, T, 1, 256, 1, 1, &ka, sizeof(ka), NULL));
    return 0;
}

static int qwen4_prefill_chunk(gzla_qwen4_t *m, const int32_t *tokens, uint32_t T, bool compute_logits,
                               const float **logits_out) {
    *logits_out = NULL;
    uint32_t pos0 = m->tok_pos;
    GPU_TRY(gather_inputs(m, tokens, T, true));
    gzla_kfd_set_window(&m->kfd, PREFILL_BASE_US, T, pos0 + T);
    uint32_t D = m->hp.n_embd;
    uint32_t F = m->hp.n_ff_exp;
    uint32_t HC_D = m->hp.hc_count * D;
    uint32_t down_inj_rows = m->hp.hc_lowrank + m->hp.hc_count;

    /* 2. Queue transformer layers in bounded batches. */
    bool shared = !m->tp || !m->tp->first;
    for (uint32_t il = 0; il < m->hp.n_layer; il++) {
        gzla_qwen4_layer_t *L = &m->layers[il];
        if (L->is_ple) {
            GPU_TRY(dispatch_gemm_ex(m, &L->ple_key,   m->pb_ple_emb.gpu_va, m->pb_ple_key.gpu_va, HC_D, D, T, 1.0f, true));
            GPU_TRY(dispatch_gemm_ex(m, &L->ple_value, m->pb_ple_emb.gpu_va, m->pb_ple_val.gpu_va, D,    D, T, 1.0f, false));
            struct __attribute__((packed)) {
                uint64_t k, v, r, nk, nq, nc, go, no; uint32_t D; float eps;
            } ka_pg = {
                m->pb_ple_key.gpu_va, m->pb_ple_val.gpu_va, m->pb_res_hc.gpu_va,
                L->ple_norm_key.buf.gpu_va, L->ple_norm_query.buf.gpu_va, L->ple_norm_conv.buf.gpu_va,
                m->pb_ple_gated.gpu_va, m->pb_ple_norm.gpu_va, D, m->hp.rms_norm_eps
            };
            GPU_TRY(gzla_kfd_dispatch_async(&m->kfd, &m->k_pf_ple_gate,
                                    m->hp.hc_count * 32u, T, 1, 32, 1, 1, &ka_pg, sizeof(ka_pg), NULL));
            struct __attribute__((packed)) { uint64_t n, g, st, w, r; uint32_t C, T; } ka_pc = {
                m->pb_ple_norm.gpu_va, m->pb_ple_gated.gpu_va, L->ple_conv_state.gpu_va,
                L->ple_conv1d.buf.gpu_va, m->pb_res_hc.gpu_va, HC_D, T
            };
            GPU_TRY(gzla_kfd_dispatch_async(&m->kfd, &m->k_pf_ple_conv,
                                    ((HC_D + 255u) / 256u) * 256u, 1, 1, 256, 1, 1, &ka_pc, sizeof(ka_pc), NULL));
        }

        GPU_TRY(dispatch_hc_mix_batch(m, &L->hc_attn_norm, &L->hc_attn_down_inject, &L->hc_attn_up, down_inj_rows, T));

        if (L->is_linear) {
            uint32_t n_kh      = m->hp.ssm_group_count;
            uint32_t n_vh      = m->hp.ssm_dt_rank;
            uint32_t hd        = m->hp.ssm_state_size;
            uint32_t gdn_inner = n_vh * hd;
            uint32_t conv_c    = (2u * n_kh + n_vh) * hd;
            uint32_t qkvz_c    = conv_c + gdn_inner;
            uint32_t ba_c      = 2u * n_vh;
            uint32_t in_stride = L->has_split_qkv_gate ? conv_c : qkvz_c;
            uint64_t z_va      = L->has_split_qkv_gate ? m->pb_gdn_z.gpu_va : m->pb_qkvz.gpu_va;
            uint32_t z_stride  = L->has_split_qkv_gate ? gdn_inner : qkvz_c;
            uint32_t z_off     = L->has_split_qkv_gate ? 0u : conv_c;
            if (!L->has_split_qkv_gate) {
                GPU_TRY(dispatch_gemm_ex(m, &L->attn_qkv_gate, m->pb_cur.gpu_va, m->pb_qkvz.gpu_va, qkvz_c, D, T, 1.0f, true));
            } else {
                GPU_TRY(dispatch_gemm_ex(m, &L->attn_qkv_gate, m->pb_cur.gpu_va, m->pb_qkvz.gpu_va,  conv_c,    D, T, 1.0f, true));
                GPU_TRY(dispatch_gemm_ex(m, &L->attn_gate,     m->pb_cur.gpu_va, m->pb_gdn_z.gpu_va, gdn_inner, D, T, 1.0f, false));
            }
            GPU_TRY(dispatch_gemm_ex(m, &L->ssm_beta_alpha, m->pb_cur.gpu_va, m->pb_ba.gpu_va, ba_c, D, T, 1.0f, false));
            struct __attribute__((packed)) {
                uint64_t in, st, w, out; uint32_t nqk; float eps; uint32_t T, in_s, cc, pad;
            } ka_cl = {
                m->pb_qkvz.gpu_va, L->gdn_conv_state.gpu_va, L->ssm_conv1d.buf.gpu_va, m->pb_conv_out.gpu_va,
                n_kh * 2u, m->hp.rms_norm_eps, T, in_stride, conv_c, 0
            };
            GPU_TRY(gzla_kfd_dispatch_async(&m->kfd, &m->k_pf_gdn_conv,
                                    (conv_c / hd) * 32u, 1, 1, 32, 1, 1, &ka_cl, sizeof(ka_cl), NULL));
            struct __attribute__((packed)) { uint64_t co, ba, dt, a, st, out; uint32_t nkh, nvh, T, pad; } ka_r = {
                m->pb_conv_out.gpu_va, m->pb_ba.gpu_va, L->ssm_dt.buf.gpu_va, L->ssm_a.buf.gpu_va,
                L->gdn_ssm_state.gpu_va, m->pb_gdn_out.gpu_va, n_kh, n_vh, T, 0
            };
            GPU_TRY(gzla_kfd_dispatch_async(&m->kfd, &m->k_pf_gdn_rec,
                                    ((n_vh * hd + 3u) / 4u) * 128u, 1, 1, 128, 1, 1, &ka_r, sizeof(ka_r), NULL));
            struct __attribute__((packed)) {
                uint64_t ao, qkvz, sn, fo; uint32_t hd; float eps; uint32_t nvh, zs, zo, pad;
            } ka_gn = {
                m->pb_gdn_out.gpu_va, z_va, L->ssm_norm.buf.gpu_va, m->pb_gdn_norm.gpu_va,
                hd, m->hp.rms_norm_eps, n_vh, z_stride, z_off, 0
            };
            GPU_TRY(gzla_kfd_dispatch_async(&m->kfd, &m->k_pf_gdn_norm,
                                    n_vh * 32u, T, 1, 32, 1, 1, &ka_gn, sizeof(ka_gn), NULL));
            GPU_TRY(dispatch_gemm_ex(m, &L->ssm_out, m->pb_gdn_norm.gpu_va, m->pb_block_out.gpu_va, D, gdn_inner, T, 1.0f, true));
        } else {
            uint32_t H = m->hp.n_head, KVH = m->hp.n_head_kv, HD = m->hp.head_dim;
            uint32_t n_qgrp = ((H / KVH) + 7u) >> 3;
            GPU_TRY(dispatch_gemm_ex(m, &L->attn_q, m->pb_cur.gpu_va, m->pb_q_full.gpu_va, H * HD * 2u, D, T, 1.0f, true));
            GPU_TRY(dispatch_gemm_ex(m, &L->attn_k, m->pb_cur.gpu_va, m->pb_k_cur.gpu_va,  KVH * HD,    D, T, 1.0f, false));
            GPU_TRY(dispatch_gemm_ex(m, &L->attn_v, m->pb_cur.gpu_va, m->pb_v_cur.gpu_va,  KVH * HD,    D, T, 1.0f, false));
            struct __attribute__((packed)) {
                uint64_t qf, ki, vi, qn, kn, ct, st, qo, go, kc, vc;
                uint32_t nh, nkvh, hd, nrot, pos0; float eps; uint64_t fault;
            } ka_rp = {
                m->pb_q_full.gpu_va, m->pb_k_cur.gpu_va, m->pb_v_cur.gpu_va,
                L->attn_q_norm.buf.gpu_va, L->attn_k_norm.buf.gpu_va,
                m->pb_cos.gpu_va, m->pb_sin.gpu_va,
                m->pb_q_rot.gpu_va, m->pb_q_gate.gpu_va,
                L->k_cache.gpu_va, L->v_cache.gpu_va,
                H, KVH, HD, m->hp.n_rot, pos0, m->hp.rms_norm_eps, (uintptr_t)m->kfd.fault_flag
            };
            GPU_TRY(gzla_kfd_dispatch_async(&m->kfd, &m->k_pf_qsa_rope,
                                    (H + KVH) * 32u, T, 1, 32, 1, 1, &ka_rp, sizeof(ka_rp), NULL));
            struct __attribute__((packed)) {
                uint64_t q, g, kc, vc, out; uint32_t nh, nkvh, hd, pos0, T; float inv_sd; uint64_t fault;
            } ka_at = {
                m->pb_q_rot.gpu_va, m->pb_q_gate.gpu_va, L->k_cache.gpu_va, L->v_cache.gpu_va,
                m->pb_attn_out.gpu_va, H, KVH, HD, pos0, T, 1.0f / sqrtf((float)HD), (uintptr_t)m->kfd.fault_flag
            };
            GPU_TRY(gzla_kfd_dispatch_async(&m->kfd, &m->k_pf_qsa_attn,
                                    KVH * n_qgrp * 512u, (T + 15u) / 16u, 1, 512, 1, 1, &ka_at, sizeof(ka_at), NULL));
            GPU_TRY(dispatch_gemm_ex(m, &L->attn_output, m->pb_attn_out.gpu_va, m->pb_block_out.gpu_va, D, H * HD, T, 1.0f, true));
        }

        GPU_TRY(dispatch_hc_combine_batch(m, down_inj_rows, T));
        GPU_TRY(dispatch_hc_mix_batch(m, &L->hc_ffn_norm, &L->hc_ffn_down_inject, &L->hc_ffn_up, down_inj_rows, T));

        /* MoE Router + Shared Expert Gate & Up (concurrent!) */
        GPU_TRY(dispatch_gemm_ex(m, &L->ffn_gate_inp,   m->pb_cur.gpu_va, m->pb_router.gpu_va, m->hp.n_expert, D, T, 1.0f, true));
        if (shared) {
            GPU_TRY(dispatch_gemm_ex(m, &L->ffn_gate_shexp, m->pb_cur.gpu_va, m->pb_sh_gv.gpu_va, F, D, T, 1.0f, false));
            GPU_TRY(dispatch_gemm_ex(m, &L->ffn_up_shexp, m->pb_cur.gpu_va, m->pb_sh_uv.gpu_va, F, D, T, 1.0f, false));
        }
        GPU_TRY(dispatch_router(m, L, true, T));
        if (shared) {
            struct __attribute__((packed)) { uint64_t g, u, o; uint32_t N, pad; } ka_sw = {
                m->pb_sh_gv.gpu_va, m->pb_sh_uv.gpu_va, m->pb_sh_act.gpu_va, T * F, 0
            };
            GPU_TRY(gzla_kfd_dispatch_ex(&m->kfd, &m->k_pf_swiglu,
                                 ((T * F + 255u) / 256u) * 256u, 1, 1, 256, 1, 1, &ka_sw, sizeof(ka_sw), false, false, NULL));
        }

        struct __attribute__((packed)) { uint64_t eids, eoff, sorted; uint32_t ns, ne; } ka_gr = {
            m->pb_exp_ids.gpu_va, m->pb_exp_off.gpu_va, m->pb_sorted.gpu_va, T * m->hp.n_expert_used, m->hp.n_expert
        };
        GPU_TRY(gzla_kfd_dispatch_async(&m->kfd, &m->k_pf_moe_group,
                                256u, 1, 1, 256, 1, 1, &ka_gr, sizeof(ka_gr), NULL));
        if (shared) GPU_TRY(dispatch_gemm_ex(m, &L->ffn_down_shexp, m->pb_sh_act.gpu_va, m->pb_sh_down.gpu_va, D, F, T, 1.0f, false));

        GPU_TRY(dispatch_moe_gate_up_prefill(m, L));
        GPU_TRY(dispatch_moe_down_prefill(m, L));

        if (m->tp) {
            GPU_TRY(dispatch_tp_combine(m, T));
        } else {
            struct __attribute__((packed)) { uint64_t dout, ew, shd, shg, bout; uint32_t D, tk; } ka_mc = {
                m->pb_exp_down.gpu_va, m->pb_exp_w.gpu_va, m->pb_sh_down.gpu_va,
                m->pb_sh_gate.gpu_va, m->pb_block_out.gpu_va, D, m->hp.n_expert_used
            };
            GPU_TRY(gzla_kfd_dispatch_async(&m->kfd, &m->k_pf_moe_comb,
                                    ((D + 255u) / 256u) * 256u, T, 1, 256, 1, 1, &ka_mc, sizeof(ka_mc), NULL));
        }

        GPU_TRY(dispatch_hc_combine_batch(m, down_inj_rows, T));
        if (!m->tp && (il + 1) % 16 == 0 && il + 1 < m->hp.n_layer)
            GPU_TRY(prefill_drain(m, T, false));
    }

    /* 3. Final head on last token only if compute_logits */
    if (compute_logits) {
        uint64_t last_res_va = m->pb_res_hc.gpu_va + (uint64_t)(T - 1u) * HC_D * 4u;
        struct __attribute__((packed)) { uint64_t x, w, out; uint32_t D; float eps; } ka_n = {
            last_res_va, m->output_hc_norm.buf.gpu_va, m->b_xn.gpu_va, D, m->hp.rms_norm_eps
        };
        GPU_TRY(gzla_kfd_dispatch_async(&m->kfd, &m->k_hc_norm,
                                m->hp.hc_count * 256u, 1, 1, 256, 1, 1, &ka_n, sizeof(ka_n), NULL));
        GPU_TRY(dispatch_hc_mix_prenormed(m, &m->output_hc_down, &m->output_hc_up, m->hp.hc_lowrank));
        if (m->mtp.loaded) GPU_TRY(capture_hidden(m, last_res_va, m->b_cur.gpu_va));
        GPU_TRY(dispatch_lm_head(m, m->b_cur.gpu_va, m->b_logits.gpu_va));
    }
    GPU_TRY(prefill_drain(m, T, compute_logits));
    m->tok_pos = pos0 + T;
    if (compute_logits) {
        gzla_kfd_flush_cpu_cache(m->b_logits.ptr, (size_t)m->hp.vocab_size * sizeof(float));
        *logits_out = m->b_logits.ptr;
    }
    return 0;
}

int gzla_qwen4_prefill(gzla_qwen4_t *m, const int32_t *tokens, uint32_t n_tokens,
                       bool compute_logits, const float **logits_out) {
    if (!logits_out) return -EINVAL;
    *logits_out = NULL;
    if (m->kfd.faulted) return m->kfd.last_error;
    if (!tokens || !n_tokens || m->tok_pos > m->max_ctx ||
        n_tokens > m->max_ctx - m->tok_pos) return -EINVAL;
    for (uint32_t i = 0; i < n_tokens; ++i) if (!valid_token(m, tokens[i])) return -EINVAL;
    for (uint32_t done = 0; done < n_tokens;) {
        uint32_t rem = n_tokens - done;
        uint32_t limit = m->prefill_limit ? m->prefill_limit : Q4_BATCH_MAX;
        uint32_t chunk = rem > limit ? limit : rem;
        bool last = chunk == rem && compute_logits;
        if (chunk == 1) GPU_TRY(qwen4_forward_impl(m, tokens[done], last, false, logits_out));
        else GPU_TRY(qwen4_prefill_chunk(m, tokens + done, chunk, last, logits_out));
        done += chunk;
    }
    return 0;
}

int gzla_qwen4_worker_loop(gzla_qwen4_t *m) {
    if (!m || !m->tp || !m->tp->first) return -EINVAL;
    int32_t ids[Q4_BATCH_MAX];
    gzla_tp_t *link = m->tp->link;
    while (!m->kfd.faulted) {
        gzla_tp_cmd_t cmd;
        uint32_t n;
        const float *unused;
        GPU_TRY(gzla_tp_recv_ctrl(link, &cmd, ids, Q4_BATCH_MAX, &n));
        switch (cmd) {
            case GZLA_TP_RESET: gzla_qwen4_reset(m); break;
            case GZLA_TP_PREFILL:
                /* Rank 0 alone chooses chunk boundaries, including any
                 * adaptive backoff. Never re-split them on the worker. */
                GPU_TRY(qwen4_prefill_chunk(m, ids, n, false, &unused));
                break;
            case GZLA_TP_FORWARD:
                GPU_TRY(qwen4_forward_impl(m, ids[0], false, false, &unused));
                break;
            case GZLA_TP_SHUTDOWN: return 0;
            default: return -EPROTO;
        }
    }
    return m->kfd.last_error;
}

/* ======================================================================
 * Native MTP (Multi-Token Prediction) Inspector & Speculative Verifiers
 * ====================================================================== */

static const char *ggml_type_name(uint32_t type) {
    switch (type) {
        case GGML_TYPE_F32:  return "F32";
        case GGML_TYPE_F16:  return "F16";
        case GGML_TYPE_BF16: return "BF16";
        case GGML_TYPE_Q4_0: return "Q4_0";
        case GGML_TYPE_Q4_1: return "Q4_1";
        case GGML_TYPE_Q5_0: return "Q5_0";
        case GGML_TYPE_Q5_1: return "Q5_1";
        case GGML_TYPE_Q8_0: return "Q8_0";
        case GGML_TYPE_Q4_K: return "Q4_K";
        case GGML_TYPE_Q5_K: return "Q5_K";
        case GGML_TYPE_Q6_K:   return "Q6_K";
        case GGML_TYPE_IQ4_NL: return "IQ4_NL";
        default:               return "OTHER";
    }
}

static bool draft_prefix(const gzla_gguf_t *g, gzla_mtp_info_t *info) {
    for (uint32_t i = 0; i < g->n_tensors; ++i) {
        const char *name = g->tensors[i].name;
        bool prefixed = !strncmp(name, "mtp.", 4);
        const char *blk = name + (prefixed ? 4 : 0);
        if (strncmp(blk, "blk.", 4)) continue;
        uint32_t index;
        const char *suffix = block_suffix(blk, &index);
        if (!suffix || (prefixed && index)) return false;
        /* Determine the topology before checking keys in arbitrary file order. */
        if (!strncmp(suffix, "hc_", 3)) info->has_hc = true;
        size_t n = (size_t)(suffix - name);
        if (info->blk_prefix[0]) {
            if (strlen(info->blk_prefix) != n || memcmp(info->blk_prefix, name, n)) return false;
        } else {
            if (n >= sizeof(info->blk_prefix)) return false;
            memcpy(info->blk_prefix, name, n);
            info->blk_idx = (int32_t)index;
            info->schema = prefixed ? GZLA_MTP_SCHEMA_PREFIXED :
                           index ? GZLA_MTP_SCHEMA_BLK_NEXT : GZLA_MTP_SCHEMA_BLK0;
        }
    }
    return info->blk_prefix[0] != 0;
}

static bool draft_tensor(const gzla_gguf_tensor_t *t, gzla_mtp_info_t *info, bool flat, uint32_t D) {
    const char *name = t->name;
    if (!strcmp(name, "token_embd.weight") || !strcmp(name, "output.weight")) return true;
    size_t n = strlen(info->blk_prefix);
    bool in_block = !strncmp(name, info->blk_prefix, n);
    bool prefixed = info->schema == GZLA_MTP_SCHEMA_PREFIXED;
    const char *s = in_block ? name + n : name;
    if (!in_block && !prefixed) return false;
    if (!strcmp(s, prefixed ? "mtp.fc.weight" : flat ? "eh_proj.weight" : "nextn.eh_proj.weight")) {
        info->has_eh_proj = true;
        strcpy(info->eh_proj_name, name);
    } else if (!strcmp(s, prefixed ? "mtp.pre_fc_norm_embedding.weight" : flat ? "enorm.weight" : "nextn.enorm.weight")) {
        info->has_enorm = true;
        strcpy(info->enorm_name, name);
    } else if (!strcmp(s, prefixed ? "mtp.pre_fc_norm_hidden.weight" : flat ? "hnorm.weight" : "nextn.hnorm.weight")) {
        info->has_hnorm = true;
        strcpy(info->hnorm_name, name);
    } else if (!strcmp(s, prefixed ? "mtp.output_norm.weight" : flat ? "output_norm.weight" : "nextn.output_norm.weight")) {
        info->has_final_norm = true;
        strcpy(info->final_norm_name, name);
    } else {
        if (!in_block) return false;
        if (!strncmp(s, "indexer.", 8)) return valid_indexer(t, s, D);
        if (!strcmp(s, "attn_norm.weight") || !strcmp(s, "ffn_norm.weight")) return !info->has_hc;
        static const char *const allowed[] = {
            "attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight",
            "attn_q_norm.weight", "attn_k_norm.weight",
            "ffn_gate_inp.weight", "ffn_gate_inp_shexp.weight", "ffn_gate_shexp.weight",
            "ffn_up_shexp.weight", "ffn_down_shexp.weight", "ffn_gate_exps.weight",
            "ffn_up_exps.weight", "ffn_down_exps.weight",
            "hc_attn_norm.weight", "hc_attn_down_inject.weight", "hc_attn_down.weight",
            "hc_attn_inject.weight", "hc_attn_up.weight", "hc_ffn_norm.weight",
            "hc_ffn_down_inject.weight", "hc_ffn_down.weight", "hc_ffn_inject.weight",
            "hc_ffn_up.weight", "nextn.hc_head_norm.weight", "nextn.hc_head_down.weight",
            "nextn.hc_head_up.weight"
        };
        size_t j = 0;
        while (j < sizeof(allowed) / sizeof(*allowed) && strcmp(s, allowed[j])) ++j;
        if (j == sizeof(allowed) / sizeof(*allowed)) return false;
        if (!strncmp(s, "nextn.hc_head_", 14)) {
            if (!info->has_hc) return false;
            info->has_hc_head = true;
        }
        if (!strcmp(s, "attn_q.weight")) info->has_attn = true;
        if (!strcmp(s, "ffn_gate_exps.weight")) info->has_moe = true;
        return true;
    }
    /* Standalone mtp.* inputs are global, nextn.* inputs are block-local. */
    return in_block != prefixed;
}

static int inspect_draft(const gzla_gguf_t *g, const char *mtp_gguf_path,
                         gzla_mtp_info_t *info, bool verbose) {
    memset(info, 0, sizeof(*info));
    info->n_tensors = g->n_tensors;
    if (strcmp(g->hp.arch, "qwen4exp") || !draft_prefix(g, info) ||
        !isfinite(g->hp.rms_norm_eps) || g->hp.rms_norm_eps <= 0 ||
        !isfinite(g->hp.rope_freq_base) || g->hp.rope_freq_base <= 0) return -EINVAL;

    bool flat = info->schema == GZLA_MTP_SCHEMA_BLK0 && lookup(g, info->blk_prefix, "eh_proj.weight");
    if (verbose) {
        printf("[mtp] GGUF=%s arch=%s n_tensors=%u D=%u H=%u KVH=%u HD=%u E=%u\n",
               mtp_gguf_path, g->hp.arch, g->n_tensors, g->hp.n_embd,
               g->hp.n_head, g->hp.n_head_kv, g->hp.head_dim, g->hp.n_expert);
    }

    for (uint32_t i = 0; i < g->n_tensors; i++) {
        const gzla_gguf_tensor_t *t = &g->tensors[i];
        info->total_bytes += t->nbytes;
        if (t->type == GGML_TYPE_Q8_0) info->n_q8_0++;
        else if (t->type == GGML_TYPE_Q4_0) info->n_q4_0++;
        else if (t->type == GGML_TYPE_F32) info->n_f32++;
        else if (t->type == GGML_TYPE_F16 || t->type == GGML_TYPE_BF16) info->n_f16_bf16++;
        else info->n_other++;

        const char *nm = t->name;
        if (!draft_tensor(t, info, flat, g->hp.n_embd)) {
            fprintf(stderr, "[mtp] unexpected draft tensor %s\n", nm);
            return -EINVAL;
        }
        if (info->has_hnorm && !strcmp(nm, info->hnorm_name))
            info->hnorm_is_hc = hc_norm_shape(t, g->hp.n_embd, g->hp.hc_count ? g->hp.hc_count : 4u);
        if (verbose) {
            printf("  [%3u] %-48s %-5s [", i, nm, ggml_type_name(t->type));
            for (uint32_t d = 0; d < t->ndims; d++) {
                printf("%s%llu", d ? " x " : "", (unsigned long long)t->ne[d]);
            }
            printf("] (%zu B)\n", t->nbytes);
        }
    }

    if (verbose) {
        printf("[mtp] summary: schema=%d total=%.2f MiB (Q8_0=%u Q4_0=%u F32=%u F16/BF16=%u other=%u)\n",
               (int)info->schema, (double)info->total_bytes / (1024.0 * 1024.0),
               info->n_q8_0, info->n_q4_0, info->n_f32, info->n_f16_bf16, info->n_other);
        printf("[mtp] detected: eh_proj=%d(%s) enorm=%d(%s) hnorm=%d(%s) final_norm=%d(%s) attn=%d moe=%d hc=%d\n",
               info->has_eh_proj, info->eh_proj_name,
               info->has_enorm, info->enorm_name,
               info->has_hnorm, info->hnorm_name,
               info->has_final_norm, info->final_norm_name,
               info->has_attn, info->has_moe, info->has_hc);
    }

    return 0;
}

int gzla_mtp_inspect_gguf(const char *path, gzla_mtp_info_t *info, bool verbose) {
    gzla_gguf_t g;
    if (!path || !info || gzla_gguf_open_draft(path, &g)) return -1;
    int rc = inspect_draft(&g, path, info, verbose);
    gzla_gguf_close(&g);
    return rc;
}

int gzla_mtp_verify_greedy(const int32_t *draft_toks, const int32_t *target_argmax,
                           int n_draft, int32_t *out_toks, int *n_accepted_out) {
    if (!target_argmax || !out_toks || n_draft < 0) return 0;
    int acc = 0;
    for (int i = 0; i < n_draft; i++) {
        if (target_argmax[i] == draft_toks[i]) {
            out_toks[acc++] = draft_toks[i];
        } else {
            /* First mismatch: emit target correction token and stop */
            out_toks[acc] = target_argmax[i];
            if (n_accepted_out) *n_accepted_out = acc;
            return acc + 1;
        }
    }
    /* All n_draft tokens accepted: emit bonus token from position n_draft */
    out_toks[acc] = target_argmax[n_draft];
    if (n_accepted_out) *n_accepted_out = acc;
    return acc + 1;
}

int gzla_mtp_verify_rejection(const int32_t *draft_toks,
                              const float *const *draft_probs,
                              const float *const *target_probs,
                              uint32_t vocab_size,
                              int n_draft,
                              const float *u_rand,
                              float u_bonus,
                              int32_t *out_toks,
                              int *n_accepted_out) {
    if (!draft_toks || !draft_probs || !target_probs || !u_rand || !out_toks ||
        vocab_size == 0 || n_draft < 0) return 0;
    /* Reject invalid distributions before the residual argmax fallback,
     * including non-finite entries outside the proposed token positions. */
    for (int i = 0; i < n_draft; ++i) {
        if (!target_probs[i] || !draft_probs[i]) return -EINVAL;
        for (uint32_t v = 0; v < vocab_size; ++v)
            if (!isfinite(target_probs[i][v]) || !isfinite(draft_probs[i][v])) return -EIO;
    }
    if (!target_probs[n_draft]) return -EINVAL;
    for (uint32_t v = 0; v < vocab_size; ++v)
        if (!isfinite(target_probs[n_draft][v])) return -EIO;
    int acc = 0;
    for (int i = 0; i < n_draft; i++) {
        int32_t d = draft_toks[i];
        if (d < 0 || (uint32_t)d >= vocab_size) break;
        float p_t = target_probs[i][d];
        float p_d = draft_probs[i][d];
        float ratio = (p_d > 0.0f) ? (p_t / p_d) : ((p_t > 0.0f) ? 1.0f : 0.0f);
        if (ratio >= 1.0f || u_rand[i] < ratio) {
            out_toks[acc++] = d;
        } else {
            /* Sample exact residual token from norm(max(0, p_target - p_draft)) */
            double rsum = 0.0;
            for (uint32_t v = 0; v < vocab_size; v++) {
                float diff = target_probs[i][v] - draft_probs[i][v];
                if (diff > 0.0f) rsum += (double)diff;
            }
            int32_t pick = 0;
            if (rsum > 0.0) {
                double target_u = (double)u_bonus * rsum;
                double cum = 0.0;
                for (uint32_t v = 0; v < vocab_size; v++) {
                    float diff = target_probs[i][v] - draft_probs[i][v];
                    if (diff > 0.0f) {
                        cum += (double)diff;
                        pick = (int32_t)v;
                        if (cum >= target_u) break;
                    }
                }
            } else {
                /* Degenerate fallback: argmax of target_probs[i] */
                float bv = -1.0f;
                for (uint32_t v = 0; v < vocab_size; v++) {
                    if (target_probs[i][v] > bv) { bv = target_probs[i][v]; pick = (int32_t)v; }
                }
            }
            out_toks[acc] = pick;
            if (n_accepted_out) *n_accepted_out = acc;
            return acc + 1;
        }
    }
    /* All n_draft accepted: sample bonus token from target_probs[n_draft] */
    double cum = 0.0;
    int32_t bonus = 0;
    for (uint32_t v = 0; v < vocab_size; v++) {
        cum += (double)target_probs[n_draft][v];
        bonus = (int32_t)v;
        if (cum >= (double)u_bonus) break;
    }
    out_toks[acc] = bonus;
    if (n_accepted_out) *n_accepted_out = acc;
    return acc + 1;
}

/* ======================================================================
 * Native MTP Speculative Decoding Runtime (Load, Draft, Verify, Rollback)
 * ====================================================================== */

int gzla_mtp_validate_compat(const gzla_qwen4_hparams_t *base_hp, const gzla_qwen4_hparams_t *mtp_hp,
                             const gzla_mtp_info_t *info, char *err_buf, size_t err_cap) {
    if (!base_hp || !mtp_hp || !info) {
        if (err_buf && err_cap) snprintf(err_buf, err_cap, "null arguments");
        return -1;
    }
    if (strcmp(base_hp->arch, "qwen4exp") || strcmp(mtp_hp->arch, base_hp->arch)) {
        if (err_buf && err_cap) snprintf(err_buf, err_cap, "unsupported draft architecture");
        return -1;
    }
    if (!mtp_hp->n_embd || mtp_hp->n_embd != base_hp->n_embd) {
        if (err_buf && err_cap) snprintf(err_buf, err_cap, "embedding_length mismatch: mtp=%u != base=%u",
                                         mtp_hp->n_embd, base_hp->n_embd);
        return -1;
    }
    if (!mtp_hp->n_head || mtp_hp->n_head != base_hp->n_head) {
        if (err_buf && err_cap) snprintf(err_buf, err_cap, "head_count mismatch: mtp=%u != base=%u",
                                         mtp_hp->n_head, base_hp->n_head);
        return -1;
    }
    if (!mtp_hp->n_head_kv || mtp_hp->n_head_kv != base_hp->n_head_kv) {
        if (err_buf && err_cap) snprintf(err_buf, err_cap, "head_count_kv mismatch: mtp=%u != base=%u",
                                         mtp_hp->n_head_kv, base_hp->n_head_kv);
        return -1;
    }
    if (!mtp_hp->head_dim || mtp_hp->head_dim != base_hp->head_dim) {
        if (err_buf && err_cap) snprintf(err_buf, err_cap, "head_dim mismatch: mtp=%u != base=%u",
                                         mtp_hp->head_dim, base_hp->head_dim);
        return -1;
    }
    if (!mtp_hp->n_expert || mtp_hp->n_expert != base_hp->n_expert) {
        if (err_buf && err_cap) snprintf(err_buf, err_cap, "expert_count mismatch: mtp=%u != base=%u",
                                         mtp_hp->n_expert, base_hp->n_expert);
        return -1;
    }
    if (!mtp_hp->n_expert_used || mtp_hp->n_expert_used != base_hp->n_expert_used) {
        if (err_buf && err_cap) snprintf(err_buf, err_cap, "expert_used_count mismatch: mtp=%u != base=%u",
                                         mtp_hp->n_expert_used, base_hp->n_expert_used);
        return -1;
    }
    if (!mtp_hp->n_ff_exp || mtp_hp->n_ff_exp != base_hp->n_ff_exp) {
        if (err_buf && err_cap) snprintf(err_buf, err_cap, "expert_ffn mismatch: mtp=%u != base=%u",
                                         mtp_hp->n_ff_exp, base_hp->n_ff_exp);
        return -1;
    }
    if (!info->has_eh_proj || !info->has_enorm || !info->has_hnorm || !info->has_attn || !info->has_moe) {
        if (err_buf && err_cap) snprintf(err_buf, err_cap,
            "incomplete MTP GGUF: eh_proj=%d enorm=%d hnorm=%d attn=%d moe=%d",
            info->has_eh_proj, info->has_enorm, info->has_hnorm, info->has_attn, info->has_moe);
        return -1;
    }
    return 0;
}

void gzla_mtp_ckpt_capture_host(const gzla_mtp_state_view_t *v, uint32_t step) {
    if (!v || step >= v->max_steps) return;
    if (v->ple_conv && v->ple_conv_ckpt && v->ple_conv_bytes > 0) {
        memcpy((uint8_t *)v->ple_conv_ckpt + (size_t)step * v->ple_conv_bytes,
               v->ple_conv, v->ple_conv_bytes);
    }
    uint32_t nl = (v->n_layer < Q4_MAX_LAYERS) ? v->n_layer : Q4_MAX_LAYERS;
    for (uint32_t il = 0; il < nl; il++) {
        if (v->gdn_conv[il] && v->gdn_conv_ckpt[il] && v->gdn_conv_bytes > 0) {
            memcpy((uint8_t *)v->gdn_conv_ckpt[il] + (size_t)step * v->gdn_conv_bytes,
                   v->gdn_conv[il], v->gdn_conv_bytes);
        }
        if (v->gdn_ssm[il] && v->gdn_ssm_ckpt[il] && v->gdn_ssm_bytes > 0) {
            memcpy((uint8_t *)v->gdn_ssm_ckpt[il] + (size_t)step * v->gdn_ssm_bytes,
                   v->gdn_ssm[il], v->gdn_ssm_bytes);
        }
    }
}

int gzla_mtp_ckpt_restore_host(const gzla_mtp_state_view_t *v, uint32_t step) {
    if (!v || step >= v->max_steps) return -1;
    if (v->ple_conv && v->ple_conv_ckpt && v->ple_conv_bytes > 0) {
        memcpy(v->ple_conv,
               (const uint8_t *)v->ple_conv_ckpt + (size_t)step * v->ple_conv_bytes,
               v->ple_conv_bytes);
    }
    uint32_t nl = (v->n_layer < Q4_MAX_LAYERS) ? v->n_layer : Q4_MAX_LAYERS;
    for (uint32_t il = 0; il < nl; il++) {
        if (v->gdn_conv[il] && v->gdn_conv_ckpt[il] && v->gdn_conv_bytes > 0) {
            memcpy(v->gdn_conv[il],
                   (const uint8_t *)v->gdn_conv_ckpt[il] + (size_t)step * v->gdn_conv_bytes,
                   v->gdn_conv_bytes);
        }
        if (v->gdn_ssm[il] && v->gdn_ssm_ckpt[il] && v->gdn_ssm_bytes > 0) {
            memcpy(v->gdn_ssm[il],
                   (const uint8_t *)v->gdn_ssm_ckpt[il] + (size_t)step * v->gdn_ssm_bytes,
                   v->gdn_ssm_bytes);
        }
    }
    return 0;
}

static int load_mtp_prefixed(gzla_kfd_t *kfd, const gzla_gguf_t *g,
                             const char *prefix, const char *suffix, gzla_gpu_weight_t *out) {
    char name[192];
    snprintf(name, sizeof(name), "%s%s", prefix, suffix);
    return load_weight_tensor(kfd, g, name, out);
}

void gzla_qwen4_mtp_reset(gzla_qwen4_t *m) {
    if (!m || !m->mtp.loaded || m->kfd.faulted) return;
    gzla_kfd_mark_cpu_write(&m->kfd);
    m->mtp.kv_pos = 0;
    if (m->mtp.b_hidden_in.ptr) {
        memset(m->mtp.b_hidden_in.ptr, 0, m->mtp.b_hidden_in.size);
        gzla_kfd_flush_cpu_cache(m->mtp.b_hidden_in.ptr, m->mtp.b_hidden_in.size);
    }
    if (m->mtp.b_hidden_hc.ptr) {
        memset(m->mtp.b_hidden_hc.ptr, 0, m->mtp.b_hidden_hc.size);
        gzla_kfd_flush_cpu_cache(m->mtp.b_hidden_hc.ptr, m->mtp.b_hidden_hc.size);
    }
    memset(&m->mtp.stats, 0, sizeof(m->mtp.stats));
}

void gzla_mtp_print_stats(const gzla_mtp_stats_t *st) {
    double acc_pct = st->total_drafted ? 100.0 * st->total_accepted / st->total_drafted : 0.0;
    double avg_tok = st->total_steps ? (double)st->total_emitted / st->total_steps : 0.0;
    printf("[mtp] stats: steps=%llu drafted=%llu accepted=%llu (%.1f%%) avg_tok/step=%.2f rollbacks=%llu\n",
           (unsigned long long)st->total_steps, (unsigned long long)st->total_drafted,
           (unsigned long long)st->total_accepted, acc_pct, avg_tok,
           (unsigned long long)st->total_rollbacks);
}

void gzla_qwen4_mtp_free(gzla_qwen4_t *m) {
    if (!m) return;
    gzla_mtp_t *mtp = &m->mtp;
    free_w(&m->kfd, &mtp->enorm);
    free_w(&m->kfd, &mtp->hnorm);
    free_w(&m->kfd, &mtp->eh_proj);
    free_w(&m->kfd, &mtp->final_norm);
    free_w(&m->kfd, &mtp->hc_head_norm);
    free_w(&m->kfd, &mtp->hc_head_down);
    free_w(&m->kfd, &mtp->hc_head_up);
    free_w(&m->kfd, &mtp->attn_norm);
    free_w(&m->kfd, &mtp->ffn_norm);

    gzla_qwen4_layer_t *L = &mtp->layer;
    free_w(&m->kfd, &L->hc_attn_norm); free_w(&m->kfd, &L->hc_attn_down_inject); free_w(&m->kfd, &L->hc_attn_up);
    free_w(&m->kfd, &L->hc_ffn_norm);  free_w(&m->kfd, &L->hc_ffn_down_inject);  free_w(&m->kfd, &L->hc_ffn_up);
    free_w(&m->kfd, &L->attn_q); free_w(&m->kfd, &L->attn_k); free_w(&m->kfd, &L->attn_v);
    free_w(&m->kfd, &L->attn_q_norm); free_w(&m->kfd, &L->attn_k_norm); free_w(&m->kfd, &L->attn_output);
    free_w(&m->kfd, &L->ffn_gate_inp); free_w(&m->kfd, &L->ffn_gate_exps); free_w(&m->kfd, &L->ffn_up_exps);
    free_w(&m->kfd, &L->ffn_down_exps); free_w(&m->kfd, &L->ffn_gate_inp_shexp); free_w(&m->kfd, &L->ffn_gate_shexp);
    free_w(&m->kfd, &L->ffn_up_shexp); free_w(&m->kfd, &L->ffn_down_shexp);
    gzla_kfd_free(&m->kfd, &L->k_cache); gzla_kfd_free(&m->kfd, &L->v_cache);

    gzla_kfd_free(&m->kfd, &mtp->b_hidden_in);
    gzla_kfd_free(&m->kfd, &mtp->b_hidden_hc);
    gzla_kfd_free(&m->kfd, &mtp->b_tok_emb);
    gzla_kfd_free(&m->kfd, &mtp->b_e_norm);
    gzla_kfd_free(&m->kfd, &mtp->b_h_norm);
    gzla_kfd_free(&m->kfd, &mtp->b_concat_eh);
    gzla_kfd_free(&m->kfd, &mtp->b_verify_argmax);
    gzla_kfd_free(&m->kfd, &mtp->ple_conv_ckpt);
    for (uint32_t il = 0; il < Q4_MAX_LAYERS; il++) {
        gzla_kfd_free(&m->kfd, &mtp->gdn_conv_ckpt[il]);
        gzla_kfd_free(&m->kfd, &mtp->gdn_ssm_ckpt[il]);
    }
    gzla_gguf_close(&mtp->gguf);
    memset(mtp, 0, sizeof(*mtp));
    mtp->gguf.fd = -1;
}

static int validate_draft(gzla_qwen4_t *m, const char *mtp_gguf_path) {
    gzla_mtp_t *mtp = &m->mtp;
    char err[256] = {0};
    if (gzla_mtp_validate_compat(&m->hp, &mtp->gguf.hp, &mtp->info, err, sizeof(err)) != 0) {
        fprintf(stderr, "[mtp] incompatible draft GGUF %s: %s\n", mtp_gguf_path, err);
        return -1;
    }

    const char *pfx = mtp->info.blk_prefix;
    uint32_t D = m->hp.n_embd;
    uint32_t HC_D = m->hp.hc_count * D;
    const gzla_gguf_t *g = &mtp->gguf;
    const gzla_mtp_info_t *info = &mtp->info;
    const gzla_gguf_tensor_t *thn = gzla_gguf_find(g, info->hnorm_name);
    mtp->hnorm_is_hc = hc_norm_shape(thn, D, m->hp.hc_count);
    if (info->has_hc &&
        ((lookup(g, pfx, "hc_attn_down_inject.weight") &&
          (lookup(g, pfx, "hc_attn_down.weight") || lookup(g, pfx, "hc_attn_inject.weight"))) ||
         (lookup(g, pfx, "hc_ffn_down_inject.weight") &&
          (lookup(g, pfx, "hc_ffn_down.weight") || lookup(g, pfx, "hc_ffn_inject.weight"))))) return -EINVAL;
    if (!gzla_gguf_valid_ids(g, m->gguf.n_vocab) ||
        (g->n_vocab && g->n_vocab != m->gguf.n_vocab)) return -EINVAL;
    for (uint32_t i = 0; i < g->n_vocab; ++i)
        if (g->vocab_lens[i] != m->gguf.vocab_lens[i] ||
            memcmp(g->vocab_tokens[i], m->gguf.vocab_tokens[i], g->vocab_lens[i])) return -EINVAL;
#define MISMATCH(key, field) (gzla_gguf_has_key(g, "qwen4exp." key) && g->hp.field != m->hp.field)
    if ((info->blk_idx && (uint32_t)info->blk_idx != m->hp.n_layer) ||
        MISMATCH("hyper_connection.count", hc_count) || MISMATCH("hyper_connection.low_rank", hc_lowrank) ||
        MISMATCH("rope.dimension_count", n_rot) || MISMATCH("rope.freq_base", rope_freq_base) ||
        MISMATCH("attention.layer_norm_rms_epsilon", rms_norm_eps) ||
        MISMATCH("expert_shared_feed_forward_length", n_ff_shexp) ||
        (mtp->hnorm_is_hc && !info->has_hc) || (info->has_hc && info->has_final_norm) ||
        !norm_shape(g, "", info->enorm_name, D, 1) ||
        !norm_shape(g, "", info->hnorm_name, D, mtp->hnorm_is_hc ? m->hp.hc_count : 1) ||
        !shape(g, "", info->eh_proj_name, 2 * D, D, 0) ||
        !validate_layer(g, &m->hp, pfx, false, false, info->has_hc) ||
        (info->has_hc_head &&
         (!norm_shape(g, pfx, "nextn.hc_head_norm.weight", D, 4) ||
          !shape(g, pfx, "nextn.hc_head_down.weight", HC_D, m->hp.hc_lowrank, 0) ||
          !shape(g, pfx, "nextn.hc_head_up.weight", m->hp.hc_lowrank, HC_D, 0))) ||
        (!info->has_hc_head && info->has_final_norm && !norm_shape(g, "", info->final_norm_name, D, 1)) ||
        (!info->has_hc && (!norm_shape(g, pfx, "attn_norm.weight", D, 1) ||
                           !norm_shape(g, pfx, "ffn_norm.weight", D, 1)))) {
        fprintf(stderr, "[mtp] incompatible draft tensor schema\n");
        return -EINVAL;
    }

#undef MISMATCH
    return 0;
}

static int open_draft(gzla_qwen4_t *m, const char *path) {
    gzla_gguf_t *g = &m->mtp.gguf;
    if (gzla_gguf_open_draft(path, g)) {
        fprintf(stderr, "[mtp] cannot parse draft %s\n", path);
        return -EINVAL;
    }
    if (inspect_draft(g, path, &m->mtp.info, false) || validate_draft(m, path)) {
        fprintf(stderr, "[mtp] invalid draft metadata or schema in %s\n", path);
        gzla_gguf_close(g);
        return -EINVAL;
    }
    return 0;
}

static bool report_weights(const gzla_gguf_t *g, const char *path) {
    bool ok = true;
    printf("[dry-run] %s (%u tensors)\n", path, g->n_tensors);
    for (uint32_t i = 0; i < g->n_tensors; ++i) {
        const gzla_gguf_tensor_t *t = &g->tensors[i];
        uint32_t type;
        size_t bytes;
        const char *error = plan_weight(g, t, &type, &bytes);
        printf("  %s %s [%llu,%llu,%llu] ", t->name, ggml_type_name(t->type),
               (unsigned long long)t->ne[0], (unsigned long long)t->ne[1],
               (unsigned long long)t->ne[2]);
        if (error) {
            printf("refused (%s)\n", error);
            ok = false;
        } else if (strstr(t->name, ".indexer.")) {
            printf("unused (dense attention)\n");
        } else {
            printf("%s%s\n", type == t->type ? "native" : "F32-dequant",
                   strstr(t->name, "token_embd.weight") ? " (CPU rows)" : "");
        }
    }
    return ok;
}

static int dry_run(const char *path, const char *draft, uint32_t max_ctx, bool tp) {
    gzla_qwen4_t m;
    if (open_base(&m, path, max_ctx)) {
        fprintf(stderr, "[dry-run] refused %s (cannot parse GGUF)\n", path);
        return -EINVAL;
    }
    bool ok = validate_model_hyperparams(&m, tp);
    if (!ok) fprintf(stderr, "[dry-run] refused base hyperparameters or tensor schema\n");
    if (ok && tp) printf("[dry-run] TP=2: %u routed experts per rank, shared expert on rank 0\n",
                         m.hp.n_expert / 2);
    if (!report_weights(&m.gguf, path)) ok = false;
    if (draft && *draft) {
        if (open_draft(&m, draft)) {
            fprintf(stderr, "[dry-run] refused draft %s\n", draft);
            ok = false;
        } else {
            if (!report_weights(&m.mtp.gguf, draft)) ok = false;
            gzla_gguf_close(&m.mtp.gguf);
        }
    }
    gzla_gguf_close(&m.gguf);
    printf("[dry-run] %s\n", ok ? "compatible" : "refused");
    return ok ? 0 : -EINVAL;
}

int gzla_qwen4_dry_run(const char *path, const char *draft, uint32_t max_ctx) {
    return dry_run(path, draft, max_ctx, false);
}

int gzla_qwen4_dry_run_tp(const char *path, uint32_t max_ctx) {
    return dry_run(path, NULL, max_ctx, true);
}

int gzla_qwen4_mtp_load(gzla_qwen4_t *m, const char *mtp_gguf_path, uint32_t n_draft) {
    if (!m || !mtp_gguf_path || m->kfd.faulted) return -1;
    if (m->tp) {
        fprintf(stderr, "[tp] MTP is not supported with TP=2\n");
        return -ENOTSUP;
    }
    if (m->mtp.loaded) gzla_qwen4_mtp_free(m);
    if (open_draft(m, mtp_gguf_path)) return -EINVAL;
    return upload_draft(m, mtp_gguf_path, n_draft);
}

static int upload_draft(gzla_qwen4_t *m, const char *mtp_gguf_path, uint32_t n_draft) {
    if (n_draft == 0) n_draft = 3u;
    if (n_draft > Q4_MTP_MAX_DRAFT) n_draft = Q4_MTP_MAX_DRAFT;

    double t0 = now_sec();
    gzla_mtp_t *mtp = &m->mtp;
    const char *pfx = mtp->info.blk_prefix;
    uint32_t D = m->hp.n_embd, HC_D = m->hp.hc_count * D;
    if (load_weight_tensor(&m->kfd, &mtp->gguf, mtp->info.enorm_name,   &mtp->enorm)   != 0 ||
        load_weight_tensor(&m->kfd, &mtp->gguf, mtp->info.hnorm_name,   &mtp->hnorm)   != 0 ||
        load_weight_tensor(&m->kfd, &mtp->gguf, mtp->info.eh_proj_name, &mtp->eh_proj) != 0) {
        gzla_qwen4_mtp_free(m); return -1;
    }

    if (mtp->info.has_hc_head) {
        char n_hn[192], n_hd[192], n_hu[192];
        snprintf(n_hn, sizeof(n_hn), "%snextn.hc_head_norm.weight", pfx);
        snprintf(n_hd, sizeof(n_hd), "%snextn.hc_head_down.weight", pfx);
        snprintf(n_hu, sizeof(n_hu), "%snextn.hc_head_up.weight",   pfx);
        if (load_weight_tensor(&m->kfd, &mtp->gguf, n_hn, &mtp->hc_head_norm) == 0 &&
            load_weight_tensor(&m->kfd, &mtp->gguf, n_hd, &mtp->hc_head_down) == 0 &&
            load_weight_tensor(&m->kfd, &mtp->gguf, n_hu, &mtp->hc_head_up)   == 0) {
            mtp->has_hc_head = true;
        } else { gzla_qwen4_mtp_free(m); return -1; }
    }
    if (!mtp->has_hc_head && mtp->info.has_final_norm) {
        if (load_weight_tensor(&m->kfd, &mtp->gguf, mtp->info.final_norm_name, &mtp->final_norm) != 0) {
            gzla_qwen4_mtp_free(m); return -1;
        }
    }

    gzla_qwen4_layer_t *L = &mtp->layer;
    L->is_linear = false;
    L->is_ple    = false;
    if (mtp->info.has_hc) {
        if (load_mtp_prefixed(&m->kfd, &mtp->gguf, pfx, "hc_attn_norm.weight", &L->hc_attn_norm) != 0 ||
            load_hc_down_inject_prefixed(&m->kfd, &mtp->gguf, pfx, "attn", &L->hc_attn_down_inject) != 0 ||
            load_mtp_prefixed(&m->kfd, &mtp->gguf, pfx, "hc_attn_up.weight",   &L->hc_attn_up)   != 0 ||
            load_mtp_prefixed(&m->kfd, &mtp->gguf, pfx, "hc_ffn_norm.weight",  &L->hc_ffn_norm)  != 0 ||
            load_hc_down_inject_prefixed(&m->kfd, &mtp->gguf, pfx, "ffn",  &L->hc_ffn_down_inject) != 0 ||
            load_mtp_prefixed(&m->kfd, &mtp->gguf, pfx, "hc_ffn_up.weight",    &L->hc_ffn_up)    != 0) {
            gzla_qwen4_mtp_free(m); return -1;
        }
    } else {
        char an[192], fn[192];
        snprintf(an, sizeof(an), "%sattn_norm.weight", pfx);
        snprintf(fn, sizeof(fn), "%sffn_norm.weight", pfx);
        if (load_weight_tensor(&m->kfd, &mtp->gguf, an, &mtp->attn_norm) ||
            load_weight_tensor(&m->kfd, &mtp->gguf, fn, &mtp->ffn_norm)) {
            gzla_qwen4_mtp_free(m); return -1;
        }
        mtp->has_attn_norm = mtp->has_ffn_norm = true;
    }

    size_t kv_bytes = (size_t)m->max_ctx * m->hp.n_head_kv * m->hp.head_dim * sizeof(uint16_t);
    if (load_mtp_prefixed(&m->kfd, &mtp->gguf, pfx, "attn_q.weight",      &L->attn_q)      != 0 ||
        load_mtp_prefixed(&m->kfd, &mtp->gguf, pfx, "attn_k.weight",      &L->attn_k)      != 0 ||
        load_mtp_prefixed(&m->kfd, &mtp->gguf, pfx, "attn_v.weight",      &L->attn_v)      != 0 ||
        load_mtp_prefixed(&m->kfd, &mtp->gguf, pfx, "attn_q_norm.weight", &L->attn_q_norm) != 0 ||
        load_mtp_prefixed(&m->kfd, &mtp->gguf, pfx, "attn_k_norm.weight", &L->attn_k_norm) != 0 ||
        load_mtp_prefixed(&m->kfd, &mtp->gguf, pfx, "attn_output.weight", &L->attn_output) != 0 ||
        load_mtp_prefixed(&m->kfd, &mtp->gguf, pfx, "ffn_gate_inp.weight",       &L->ffn_gate_inp)       != 0 ||
        load_mtp_prefixed(&m->kfd, &mtp->gguf, pfx, "ffn_gate_exps.weight",      &L->ffn_gate_exps)      != 0 ||
        load_mtp_prefixed(&m->kfd, &mtp->gguf, pfx, "ffn_up_exps.weight",        &L->ffn_up_exps)        != 0 ||
        load_mtp_prefixed(&m->kfd, &mtp->gguf, pfx, "ffn_down_exps.weight",      &L->ffn_down_exps)      != 0 ||
        load_mtp_prefixed(&m->kfd, &mtp->gguf, pfx, "ffn_gate_inp_shexp.weight", &L->ffn_gate_inp_shexp) != 0 ||
        load_mtp_prefixed(&m->kfd, &mtp->gguf, pfx, "ffn_gate_shexp.weight",     &L->ffn_gate_shexp)     != 0 ||
        load_mtp_prefixed(&m->kfd, &mtp->gguf, pfx, "ffn_up_shexp.weight",       &L->ffn_up_shexp)       != 0 ||
        load_mtp_prefixed(&m->kfd, &mtp->gguf, pfx, "ffn_down_shexp.weight",     &L->ffn_down_shexp)     != 0 ||
        gzla_kfd_alloc(&m->kfd, kv_bytes, false, false, &L->k_cache) != 0 ||
        gzla_kfd_alloc(&m->kfd, kv_bytes, false, false, &L->v_cache) != 0) {
        gzla_qwen4_mtp_free(m); return -1;
    }

    /* Allocate MTP scratch + per-step GDN/PLE checkpoint buffers for rollback */
    uint32_t max_steps = n_draft + 1u;
    if (gzla_kfd_alloc(&m->kfd, D * 4u,       false, false, &mtp->b_hidden_in)     != 0 ||
        gzla_kfd_alloc(&m->kfd, HC_D * 4u,    false, false, &mtp->b_hidden_hc)     != 0 ||
        gzla_kfd_alloc(&m->kfd, D * 4u,       false, false, &mtp->b_tok_emb)       != 0 ||
        gzla_kfd_alloc(&m->kfd, D * 4u,       false, false, &mtp->b_e_norm)        != 0 ||
        gzla_kfd_alloc(&m->kfd, HC_D * 4u,    false, false, &mtp->b_h_norm)        != 0 ||
        gzla_kfd_alloc(&m->kfd, 2u * D * 4u,  false, false, &mtp->b_concat_eh)     != 0 ||
        gzla_kfd_alloc(&m->kfd, 4096u,        false, true,  &mtp->b_verify_argmax) != 0) {
        gzla_qwen4_mtp_free(m); return -1;
    }
    uint32_t gdn_hd     = m->hp.ssm_state_size;
    uint32_t n_kh       = m->hp.ssm_group_count;
    uint32_t n_vh       = m->hp.ssm_dt_rank;
    uint32_t gdn_conv_c = (2u * n_kh + n_vh) * gdn_hd;
    for (uint32_t il = 0; il < m->hp.n_layer; il++) {
        if (m->layers[il].is_ple) {
            if (gzla_kfd_alloc(&m->kfd, (size_t)max_steps * HC_D * 9u * 4u, false, false, &mtp->ple_conv_ckpt) != 0) {
                gzla_qwen4_mtp_free(m); return -1;
            }
        }
        if (m->layers[il].is_linear) {
            if (gzla_kfd_alloc(&m->kfd, (size_t)max_steps * gdn_conv_c * 3u * 4u, false, false, &mtp->gdn_conv_ckpt[il]) != 0 ||
                gzla_kfd_alloc(&m->kfd, (size_t)max_steps * n_vh * gdn_hd * gdn_hd * 4u, false, false, &mtp->gdn_ssm_ckpt[il]) != 0) {
                gzla_qwen4_mtp_free(m); return -1;
            }
        }
    }

    mtp->n_draft = n_draft;
    mtp->loaded  = true;
    gzla_qwen4_mtp_reset(m);
    printf("[mtp] READY: %s (K=%u prefix=%s hc=%d hc_head=%d hnorm_hc=%d) in %.2fs\n",
           mtp_gguf_path, mtp->n_draft, pfx, mtp->info.has_hc,
           mtp->has_hc_head, mtp->hnorm_is_hc, now_sec() - t0);
    return 0;
}

static int32_t qwen4_mtp_draft_one(gzla_qwen4_t *m, int32_t token_id, uint32_t rope_pos, bool kv_only) {
    gzla_mtp_t *mtp = &m->mtp;
    uint32_t kv_pos = mtp->kv_pos;
    if (m->kfd.faulted) return m->kfd.last_error;
    if (kv_pos >= m->max_ctx || !valid_token(m, token_id)) return -EINVAL;
    gzla_kfd_set_window(&m->kfd, DECODE_BASE_US, 1, rope_pos + 1);
    gzla_kfd_mark_cpu_write(&m->kfd);

    uint32_t D    = m->hp.n_embd;
    uint32_t F    = m->hp.n_ff_exp;
    uint32_t HC_D = m->hp.hc_count * D;
    uint32_t H    = m->hp.n_head, KVH = m->hp.n_head_kv, HD = m->hp.head_dim;
    uint32_t down_inj_rows = m->hp.hc_lowrank + m->hp.hc_count;

    /* 1. Gather token embedding from shared base table + compute RoPE for rope_pos */
    size_t tok_row_bytes = gzla_gguf_row_bytes(m->t_tok_embd->type, D);
    if (gzla_dequant_row(m->t_tok_embd->type,
                     (const uint8_t *)m->t_tok_embd->data + (size_t)token_id * tok_row_bytes,
                     (float *)mtp->b_tok_emb.ptr, D)) return -EINVAL;
    gzla_kfd_flush_cpu_cache(mtp->b_tok_emb.ptr, (size_t)D * sizeof(float));
    {
        uint32_t half_rot = m->hp.n_rot / 2u;
        float *cp = (float *)m->b_cos.ptr;
        float *sp = (float *)m->b_sin.ptr;
        for (uint32_t i = 0; i < half_rot; i++) {
            double freq = pow((double)m->hp.rope_freq_base, -2.0 * (double)i / (double)m->hp.n_rot);
            double ang  = (double)rope_pos * freq;
            cp[i] = (float)cos(ang);
            sp[i] = (float)sin(ang);
        }
        gzla_kfd_flush_cpu_cache(cp, half_rot * sizeof(float));
        gzla_kfd_flush_cpu_cache(sp, half_rot * sizeof(float));
    }

    /* 2. [RMSNorm(e), RMSNorm(h)] -> concat -> eh_proj -> b_cur */
    struct __attribute__((packed)) { uint64_t x, w, out; uint32_t D; float eps; } ka_en = {
        mtp->b_tok_emb.gpu_va, mtp->enorm.buf.gpu_va, mtp->b_e_norm.gpu_va, D, m->hp.rms_norm_eps
    };
    GPU_TRY(gzla_kfd_dispatch_async(&m->kfd, &m->k_hc_norm,
                            256u, 1, 1, 256, 1, 1, &ka_en, sizeof(ka_en), NULL));
    struct __attribute__((packed)) { uint64_t x, w, out; uint32_t D; float eps; } ka_hn = {
        mtp->hnorm_is_hc ? mtp->b_hidden_hc.gpu_va : mtp->b_hidden_in.gpu_va,
        mtp->hnorm.buf.gpu_va, mtp->b_h_norm.gpu_va, D, m->hp.rms_norm_eps
    };
    GPU_TRY(gzla_kfd_dispatch_ex(&m->kfd, &m->k_hc_norm,
                         (mtp->hnorm_is_hc ? m->hp.hc_count : 1u) * 256u, 1, 1, 256, 1, 1,
                         &ka_hn, sizeof(ka_hn), false, false, NULL));
    struct __attribute__((packed)) { uint64_t e, h, o; uint32_t D, h_is_hc; } ka_cat = {
        mtp->b_e_norm.gpu_va, mtp->b_h_norm.gpu_va, mtp->b_concat_eh.gpu_va,
        D, mtp->hnorm_is_hc ? 1u : 0u
    };
    GPU_TRY(gzla_kfd_dispatch_async(&m->kfd, &m->k_mtp_concat_eh,
                            ((D + 255u) / 256u) * 256u, 1, 1, 256, 1, 1, &ka_cat, sizeof(ka_cat), NULL));
    GPU_TRY(dispatch_gemv(m, &mtp->eh_proj, mtp->b_concat_eh.gpu_va, m->b_cur.gpu_va, D, 2u * D, 1.0f));

    /* 3. MTP 1-layer QSA Full Attention + MoE FFN */
    gzla_qwen4_layer_t *L = &mtp->layer;
    if (mtp->info.has_hc) {
        struct __attribute__((packed)) { uint64_t s, d; uint32_t D, hc; } ka_bc = {
            m->b_cur.gpu_va, m->b_res_hc.gpu_va, D, m->hp.hc_count
        };
        GPU_TRY(gzla_kfd_dispatch_async(&m->kfd, &m->k_mtp_broadcast_hc,
                                ((HC_D + 255u) / 256u) * 256u, 1, 1, 256, 1, 1, &ka_bc, sizeof(ka_bc), NULL));
        GPU_TRY(dispatch_hc_mix(m, &L->hc_attn_norm, &L->hc_attn_down_inject, &L->hc_attn_up, down_inj_rows));
    } else {
        GPU_TRY(dispatch_buf_copy(m, mtp->b_hidden_in.gpu_va, m->b_cur.gpu_va, D, true));
        if (mtp->has_attn_norm) {
            struct __attribute__((packed)) { uint64_t x, w, out; uint32_t D; float eps; } ka_an = {
                mtp->b_hidden_in.gpu_va, mtp->attn_norm.buf.gpu_va, m->b_cur.gpu_va, D, m->hp.rms_norm_eps
            };
            GPU_TRY(gzla_kfd_dispatch_async(&m->kfd, &m->k_hc_norm,
                                    256u, 1, 1, 256, 1, 1, &ka_an, sizeof(ka_an), NULL));
        }
    }

    /* QSA Attention */
    GPU_TRY(dispatch_gemv_ex(m, &L->attn_q, m->b_cur.gpu_va, m->b_q_full.gpu_va, H * HD * 2u, D, 1.0f, true));
    GPU_TRY(dispatch_gemv_ex(m, &L->attn_k, m->b_cur.gpu_va, m->b_k_cur.gpu_va,  KVH * HD,    D, 1.0f, false));
    GPU_TRY(dispatch_gemv_ex(m, &L->attn_v, m->b_cur.gpu_va, m->b_v_cur.gpu_va,  KVH * HD,    D, 1.0f, false));
    struct __attribute__((packed)) {
        uint64_t qf, ki, vi, qn, kn, ct, st, qo, go, kc, vc;
        uint32_t nh, nkvh, hd, nrot, pos; float eps; uint64_t fault;
    } ka_rp = {
        m->b_q_full.gpu_va, m->b_k_cur.gpu_va, m->b_v_cur.gpu_va,
        L->attn_q_norm.buf.gpu_va, L->attn_k_norm.buf.gpu_va,
        m->b_cos.gpu_va, m->b_sin.gpu_va,
        m->b_q_rot.gpu_va, m->b_q_gate.gpu_va,
        L->k_cache.gpu_va, L->v_cache.gpu_va,
        H, KVH, HD, m->hp.n_rot, kv_pos, m->hp.rms_norm_eps, (uintptr_t)m->kfd.fault_flag
    };
    GPU_TRY(gzla_kfd_dispatch_async(&m->kfd, &m->k_qsa_rope,
                            (H + KVH) * 32u, 1, 1, 32, 1, 1, &ka_rp, sizeof(ka_rp), NULL));
    if (kv_only) {
        GPU_TRY(drain(m, m->b_q_rot.gpu_va, H * HD, false));
        mtp->kv_pos = kv_pos + 1u;
        return 0;
    }
    struct __attribute__((packed)) {
        uint64_t q, g, kc, vc, out; uint32_t nh, nkvh, hd, sl; float inv_sd; uint32_t pad; uint64_t fault;
    } ka_at = {
        m->b_q_rot.gpu_va, m->b_q_gate.gpu_va, L->k_cache.gpu_va, L->v_cache.gpu_va,
        m->b_attn_out.gpu_va, H, KVH, HD, kv_pos + 1u, 1.0f / sqrtf((float)HD), 0, (uintptr_t)m->kfd.fault_flag
    };
    GPU_TRY(gzla_kfd_dispatch_async(&m->kfd, &m->k_qsa_attn,
                            H * 256u, 1, 1, 256, 1, 1, &ka_at, sizeof(ka_at), NULL));
    GPU_TRY(dispatch_gemv(m, &L->attn_output, m->b_attn_out.gpu_va, m->b_block_out.gpu_va, D, H * HD, 1.0f));

    if (mtp->info.has_hc) {
        GPU_TRY(dispatch_hc_combine(m));
        GPU_TRY(dispatch_hc_mix(m, &L->hc_ffn_norm, &L->hc_ffn_down_inject, &L->hc_ffn_up, down_inj_rows));
    } else {
        struct __attribute__((packed)) { uint64_t d, s; uint32_t N, pad; } ka_add = {
            mtp->b_hidden_in.gpu_va, m->b_block_out.gpu_va, D, 0
        };
        GPU_TRY(gzla_kfd_dispatch_async(&m->kfd, &m->k_vec_add_inplace,
                                ((D + 255u) / 256u) * 256u, 1, 1, 256, 1, 1, &ka_add, sizeof(ka_add), NULL));
        if (mtp->has_ffn_norm) {
            struct __attribute__((packed)) { uint64_t x, w, out; uint32_t D; float eps; } ka_fn = {
                mtp->b_hidden_in.gpu_va, mtp->ffn_norm.buf.gpu_va, m->b_cur.gpu_va, D, m->hp.rms_norm_eps
            };
            GPU_TRY(gzla_kfd_dispatch_async(&m->kfd, &m->k_hc_norm,
                                    256u, 1, 1, 256, 1, 1, &ka_fn, sizeof(ka_fn), NULL));
        } else {
            GPU_TRY(dispatch_buf_copy(m, m->b_cur.gpu_va, mtp->b_hidden_in.gpu_va, D, true));
        }
    }

    /* MoE Router + Shared Expert + Top-K Routed Experts (supports Q4_0, Q4_1, and F32/Q8_0) */
    GPU_TRY(dispatch_gemv_ex(m, &L->ffn_gate_inp, m->b_cur.gpu_va, m->b_router.gpu_va, m->hp.n_expert, D, 1.0f, true));
    if (L->ffn_gate_shexp.type == GGML_TYPE_Q4_0 && L->ffn_up_shexp.type == GGML_TYPE_Q4_0 && (D % 1024u) == 0) {
        struct __attribute__((packed)) { uint64_t wg, wu, x, act; uint32_t F, K; } ka_sgu = {
            L->ffn_gate_shexp.buf.gpu_va, L->ffn_up_shexp.buf.gpu_va, m->b_cur.gpu_va, m->b_sh_act.gpu_va, F, D
        };
        GPU_TRY(gzla_kfd_dispatch_ex(&m->kfd, &m->k_sh_gate_up,
                             ((F + 7u) / 8u) * 256u, 1, 1, 256, 1, 1, &ka_sgu, sizeof(ka_sgu), false, false, NULL));
    } else {
        GPU_TRY(dispatch_gemv_ex(m, &L->ffn_gate_shexp, m->b_cur.gpu_va, m->b_sh_gate_v.gpu_va, F, D, 1.0f, false));
        GPU_TRY(dispatch_gemv_ex(m, &L->ffn_up_shexp,   m->b_cur.gpu_va, m->b_sh_up_v.gpu_va,   F, D, 1.0f, false));
        struct __attribute__((packed)) { uint64_t g, u, o; uint32_t N, pad; } ka_sw = {
            m->b_sh_gate_v.gpu_va, m->b_sh_up_v.gpu_va, m->b_sh_act.gpu_va, F, 0
        };
        GPU_TRY(gzla_kfd_dispatch_async(&m->kfd, &m->k_swiglu,
                                ((F + 255u) / 256u) * 256u, 1, 1, 256, 1, 1, &ka_sw, sizeof(ka_sw), NULL));
    }
    GPU_TRY(dispatch_router(m, L, false, 1));

    GPU_TRY(dispatch_moe_gate_up_decode(m, L));
    GPU_TRY(dispatch_gemv_ex(m, &L->ffn_down_shexp, m->b_sh_act.gpu_va, m->b_sh_down.gpu_va, D, F, 1.0f, false));
    GPU_TRY(dispatch_moe_down_decode(m, L));

    /* 4. Final MTP head norm -> shared base Q6_K LM head -> GPU argmax */
    if (mtp->info.has_hc) {
        GPU_TRY(dispatch_hc_combine(m));
        GPU_TRY(dispatch_buf_copy(m, mtp->b_hidden_hc.gpu_va, m->b_res_hc.gpu_va, HC_D, true));
        if (mtp->has_hc_head) {
            GPU_TRY(dispatch_hc_mix(m, &mtp->hc_head_norm, &mtp->hc_head_down, &mtp->hc_head_up, m->hp.hc_lowrank));
        } else {
            GPU_TRY(dispatch_hc_mix(m, &m->output_hc_norm, &m->output_hc_down, &m->output_hc_up, m->hp.hc_lowrank));
        }
        GPU_TRY(dispatch_buf_copy(m, mtp->b_hidden_in.gpu_va, m->b_cur.gpu_va, D, true));
    } else {
        struct __attribute__((packed)) { uint64_t d, s; uint32_t N, pad; } ka_add = {
            mtp->b_hidden_in.gpu_va, m->b_block_out.gpu_va, D, 0
        };
        GPU_TRY(gzla_kfd_dispatch_async(&m->kfd, &m->k_vec_add_inplace,
                                ((D + 255u) / 256u) * 256u, 1, 1, 256, 1, 1, &ka_add, sizeof(ka_add), NULL));
        if (mtp->final_norm.buf.ptr) {
            struct __attribute__((packed)) { uint64_t x, w, out; uint32_t D; float eps; } ka_fn = {
                mtp->b_hidden_in.gpu_va, mtp->final_norm.buf.gpu_va, m->b_cur.gpu_va, D, m->hp.rms_norm_eps
            };
            GPU_TRY(gzla_kfd_dispatch_async(&m->kfd, &m->k_hc_norm,
                                    256u, 1, 1, 256, 1, 1, &ka_fn, sizeof(ka_fn), NULL));
        } else {
            GPU_TRY(dispatch_buf_copy(m, m->b_cur.gpu_va, mtp->b_hidden_in.gpu_va, D, true));
        }
    }

    GPU_TRY(dispatch_lm_head(m, m->b_cur.gpu_va, m->b_logits.gpu_va));
    GPU_TRY(dispatch_argmax(m, m->b_arg_out.gpu_va));
    GPU_TRY(drain(m, m->b_cur.gpu_va, D, false));
    int32_t tok = *(volatile int32_t *)m->b_arg_out.ptr;
    if (!valid_token(m, tok)) return gzla_kfd_fault(&m->kfd, -EIO);
    mtp->kv_pos = kv_pos + 1u;
    return tok;
}

static int qwen4_verify_chunk(gzla_qwen4_t *m, const int32_t *tokens, uint32_t T, int32_t *target_argmax_out) {
    uint32_t pos0 = m->tok_pos;
    if (T == 0 || T > m->mtp.n_draft + 1u || T > Q4_MTP_MAX_DRAFT + 1u) return -1;

    uint32_t D = m->hp.n_embd;
    uint32_t F = m->hp.n_ff_exp;
    uint32_t HC_D = m->hp.hc_count * D;
    uint32_t down_inj_rows = m->hp.hc_lowrank + m->hp.hc_count;

    GPU_TRY(gather_inputs(m, tokens, T, true));
    gzla_kfd_set_window(&m->kfd, DECODE_BASE_US, T, pos0 + T);

    /* 2. Batched layers with per-step GDN/PLE checkpoint writes */
    for (uint32_t il = 0; il < m->hp.n_layer; il++) {
        gzla_qwen4_layer_t *L = &m->layers[il];
        if (L->is_ple) {
            GPU_TRY(dispatch_gemm_ex(m, &L->ple_key,   m->pb_ple_emb.gpu_va, m->pb_ple_key.gpu_va, HC_D, D, T, 1.0f, true));
            GPU_TRY(dispatch_gemm_ex(m, &L->ple_value, m->pb_ple_emb.gpu_va, m->pb_ple_val.gpu_va, D,    D, T, 1.0f, false));
            struct __attribute__((packed)) {
                uint64_t k, v, r, nk, nq, nc, go, no; uint32_t D; float eps;
            } ka_pg = {
                m->pb_ple_key.gpu_va, m->pb_ple_val.gpu_va, m->pb_res_hc.gpu_va,
                L->ple_norm_key.buf.gpu_va, L->ple_norm_query.buf.gpu_va, L->ple_norm_conv.buf.gpu_va,
                m->pb_ple_gated.gpu_va, m->pb_ple_norm.gpu_va, D, m->hp.rms_norm_eps
            };
            GPU_TRY(gzla_kfd_dispatch_async(&m->kfd, &m->k_pf_ple_gate,
                                    m->hp.hc_count * 32u, T, 1, 32, 1, 1, &ka_pg, sizeof(ka_pg), NULL));
            struct __attribute__((packed)) { uint64_t n, g, st, w, r, ck; uint32_t C, T; } ka_pc = {
                m->pb_ple_norm.gpu_va, m->pb_ple_gated.gpu_va, L->ple_conv_state.gpu_va,
                L->ple_conv1d.buf.gpu_va, m->pb_res_hc.gpu_va, m->mtp.ple_conv_ckpt.gpu_va, HC_D, T
            };
            GPU_TRY(gzla_kfd_dispatch_async(&m->kfd, &m->k_pf_ple_conv_ckpt,
                                    ((HC_D + 255u) / 256u) * 256u, 1, 1, 256, 1, 1, &ka_pc, sizeof(ka_pc), NULL));
        }

        GPU_TRY(dispatch_hc_mix_batch(m, &L->hc_attn_norm, &L->hc_attn_down_inject, &L->hc_attn_up, down_inj_rows, T));

        if (L->is_linear) {
            uint32_t n_kh      = m->hp.ssm_group_count;
            uint32_t n_vh      = m->hp.ssm_dt_rank;
            uint32_t hd        = m->hp.ssm_state_size;
            uint32_t gdn_inner = n_vh * hd;
            uint32_t conv_c    = (2u * n_kh + n_vh) * hd;
            uint32_t qkvz_c    = conv_c + gdn_inner;
            uint32_t ba_c      = 2u * n_vh;
            uint32_t in_stride = L->has_split_qkv_gate ? conv_c : qkvz_c;
            uint64_t z_va      = L->has_split_qkv_gate ? m->pb_gdn_z.gpu_va : m->pb_qkvz.gpu_va;
            uint32_t z_stride  = L->has_split_qkv_gate ? gdn_inner : qkvz_c;
            uint32_t z_off     = L->has_split_qkv_gate ? 0u : conv_c;
            if (!L->has_split_qkv_gate) {
                GPU_TRY(dispatch_gemm_ex(m, &L->attn_qkv_gate, m->pb_cur.gpu_va, m->pb_qkvz.gpu_va, qkvz_c, D, T, 1.0f, true));
            } else {
                GPU_TRY(dispatch_gemm_ex(m, &L->attn_qkv_gate, m->pb_cur.gpu_va, m->pb_qkvz.gpu_va,  conv_c,    D, T, 1.0f, true));
                GPU_TRY(dispatch_gemm_ex(m, &L->attn_gate,     m->pb_cur.gpu_va, m->pb_gdn_z.gpu_va, gdn_inner, D, T, 1.0f, false));
            }
            GPU_TRY(dispatch_gemm_ex(m, &L->ssm_beta_alpha, m->pb_cur.gpu_va, m->pb_ba.gpu_va, ba_c, D, T, 1.0f, false));
            struct __attribute__((packed)) {
                uint64_t in, st, w, out, ck; uint32_t nqk; float eps; uint32_t T, in_s, cc, pad;
            } ka_cl = {
                m->pb_qkvz.gpu_va, L->gdn_conv_state.gpu_va, L->ssm_conv1d.buf.gpu_va, m->pb_conv_out.gpu_va,
                m->mtp.gdn_conv_ckpt[il].gpu_va, n_kh * 2u, m->hp.rms_norm_eps, T, in_stride, conv_c, 0
            };
            GPU_TRY(gzla_kfd_dispatch_async(&m->kfd, &m->k_pf_gdn_conv_ckpt,
                                    (conv_c / hd) * 32u, 1, 1, 32, 1, 1, &ka_cl, sizeof(ka_cl), NULL));
            struct __attribute__((packed)) { uint64_t co, ba, dt, a, st, out, ck; uint32_t nkh, nvh, T, pad; } ka_r = {
                m->pb_conv_out.gpu_va, m->pb_ba.gpu_va, L->ssm_dt.buf.gpu_va, L->ssm_a.buf.gpu_va,
                L->gdn_ssm_state.gpu_va, m->pb_gdn_out.gpu_va, m->mtp.gdn_ssm_ckpt[il].gpu_va, n_kh, n_vh, T, 0
            };
            GPU_TRY(gzla_kfd_dispatch_async(&m->kfd, &m->k_pf_gdn_rec_ckpt,
                                    ((n_vh * hd + 3u) / 4u) * 128u, 1, 1, 128, 1, 1, &ka_r, sizeof(ka_r), NULL));
            struct __attribute__((packed)) {
                uint64_t ao, qkvz, sn, fo; uint32_t hd; float eps; uint32_t nvh, zs, zo, pad;
            } ka_gn = {
                m->pb_gdn_out.gpu_va, z_va, L->ssm_norm.buf.gpu_va, m->pb_gdn_norm.gpu_va,
                hd, m->hp.rms_norm_eps, n_vh, z_stride, z_off, 0
            };
            GPU_TRY(gzla_kfd_dispatch_async(&m->kfd, &m->k_pf_gdn_norm,
                                    n_vh * 32u, T, 1, 32, 1, 1, &ka_gn, sizeof(ka_gn), NULL));
            GPU_TRY(dispatch_gemm_ex(m, &L->ssm_out, m->pb_gdn_norm.gpu_va, m->pb_block_out.gpu_va, D, gdn_inner, T, 1.0f, true));
        } else {
            uint32_t H = m->hp.n_head, KVH = m->hp.n_head_kv, HD = m->hp.head_dim;
            uint32_t n_qgrp = ((H / KVH) + 7u) >> 3;
            GPU_TRY(dispatch_gemm_ex(m, &L->attn_q, m->pb_cur.gpu_va, m->pb_q_full.gpu_va, H * HD * 2u, D, T, 1.0f, true));
            GPU_TRY(dispatch_gemm_ex(m, &L->attn_k, m->pb_cur.gpu_va, m->pb_k_cur.gpu_va,  KVH * HD,    D, T, 1.0f, false));
            GPU_TRY(dispatch_gemm_ex(m, &L->attn_v, m->pb_cur.gpu_va, m->pb_v_cur.gpu_va,  KVH * HD,    D, T, 1.0f, false));
            struct __attribute__((packed)) {
                uint64_t qf, ki, vi, qn, kn, ct, st, qo, go, kc, vc;
                uint32_t nh, nkvh, hd, nrot, pos0; float eps; uint64_t fault;
            } ka_rp = {
                m->pb_q_full.gpu_va, m->pb_k_cur.gpu_va, m->pb_v_cur.gpu_va,
                L->attn_q_norm.buf.gpu_va, L->attn_k_norm.buf.gpu_va,
                m->pb_cos.gpu_va, m->pb_sin.gpu_va,
                m->pb_q_rot.gpu_va, m->pb_q_gate.gpu_va,
                L->k_cache.gpu_va, L->v_cache.gpu_va,
                H, KVH, HD, m->hp.n_rot, pos0, m->hp.rms_norm_eps, (uintptr_t)m->kfd.fault_flag
            };
            GPU_TRY(gzla_kfd_dispatch_async(&m->kfd, &m->k_pf_qsa_rope,
                                    (H + KVH) * 32u, T, 1, 32, 1, 1, &ka_rp, sizeof(ka_rp), NULL));
            struct __attribute__((packed)) {
                uint64_t q, g, kc, vc, out; uint32_t nh, nkvh, hd, pos0, T; float inv_sd; uint64_t fault;
            } ka_at = {
                m->pb_q_rot.gpu_va, m->pb_q_gate.gpu_va, L->k_cache.gpu_va, L->v_cache.gpu_va,
                m->pb_attn_out.gpu_va, H, KVH, HD, pos0, T, 1.0f / sqrtf((float)HD), (uintptr_t)m->kfd.fault_flag
            };
            GPU_TRY(gzla_kfd_dispatch_async(&m->kfd, &m->k_pf_qsa_attn,
                                    KVH * n_qgrp * 512u, (T + 15u) / 16u, 1, 512, 1, 1, &ka_at, sizeof(ka_at), NULL));
            GPU_TRY(dispatch_gemm_ex(m, &L->attn_output, m->pb_attn_out.gpu_va, m->pb_block_out.gpu_va, D, H * HD, T, 1.0f, true));
        }

        GPU_TRY(dispatch_hc_combine_batch(m, down_inj_rows, T));
        GPU_TRY(dispatch_hc_mix_batch(m, &L->hc_ffn_norm, &L->hc_ffn_down_inject, &L->hc_ffn_up, down_inj_rows, T));

        GPU_TRY(dispatch_gemm_ex(m, &L->ffn_gate_inp,   m->pb_cur.gpu_va, m->pb_router.gpu_va, m->hp.n_expert, D, T, 1.0f, true));
        GPU_TRY(dispatch_gemm_ex(m, &L->ffn_gate_shexp, m->pb_cur.gpu_va, m->pb_sh_gv.gpu_va,  F,              D, T, 1.0f, false));
        GPU_TRY(dispatch_gemm_ex(m, &L->ffn_up_shexp,   m->pb_cur.gpu_va, m->pb_sh_uv.gpu_va,  F,              D, T, 1.0f, false));
        GPU_TRY(dispatch_router(m, L, true, T));
        struct __attribute__((packed)) { uint64_t g, u, o; uint32_t N, pad; } ka_sw = {
            m->pb_sh_gv.gpu_va, m->pb_sh_uv.gpu_va, m->pb_sh_act.gpu_va, T * F, 0
        };
        GPU_TRY(gzla_kfd_dispatch_ex(&m->kfd, &m->k_pf_swiglu,
                             ((T * F + 255u) / 256u) * 256u, 1, 1, 256, 1, 1, &ka_sw, sizeof(ka_sw), false, false, NULL));
        struct __attribute__((packed)) { uint64_t eids, eoff, sorted; uint32_t ns, ne; } ka_gr = {
            m->pb_exp_ids.gpu_va, m->pb_exp_off.gpu_va, m->pb_sorted.gpu_va, T * m->hp.n_expert_used, m->hp.n_expert
        };
        GPU_TRY(gzla_kfd_dispatch_async(&m->kfd, &m->k_pf_moe_group,
                                256u, 1, 1, 256, 1, 1, &ka_gr, sizeof(ka_gr), NULL));
        GPU_TRY(dispatch_gemm_ex(m, &L->ffn_down_shexp, m->pb_sh_act.gpu_va, m->pb_sh_down.gpu_va, D, F, T, 1.0f, false));
        GPU_TRY(dispatch_moe_gate_up_prefill(m, L));
        GPU_TRY(dispatch_moe_down_prefill(m, L));
        struct __attribute__((packed)) { uint64_t dout, ew, shd, shg, bout; uint32_t D, tk; } ka_mc = {
            m->pb_exp_down.gpu_va, m->pb_exp_w.gpu_va, m->pb_sh_down.gpu_va,
            m->pb_sh_gate.gpu_va, m->pb_block_out.gpu_va, D, m->hp.n_expert_used
        };
        GPU_TRY(gzla_kfd_dispatch_async(&m->kfd, &m->k_pf_moe_comb,
                                ((D + 255u) / 256u) * 256u, T, 1, 256, 1, 1, &ka_mc, sizeof(ka_mc), NULL));
        GPU_TRY(dispatch_hc_combine_batch(m, down_inj_rows, T));

        if ((il + 1) % 16 == 0 && il + 1 < m->hp.n_layer) GPU_TRY(drain(m, m->pb_res_hc.gpu_va, T * HC_D, false));
    }

    /* 3. Final head HC mix for all T positions -> T x (Q6_K LM head + GPU argmax) */
    GPU_TRY(dispatch_hc_mix_batch(m, &m->output_hc_norm, &m->output_hc_down, &m->output_hc_up, m->hp.hc_lowrank, T));
    GPU_TRY(drain(m, m->pb_res_hc.gpu_va, T * HC_D, false));
    for (uint32_t t = 0; t < T; t++) {
        GPU_TRY(dispatch_lm_head(m, m->pb_cur.gpu_va + (uint64_t)t * D * 4u, m->b_logits.gpu_va));
        GPU_TRY(dispatch_argmax(m, m->mtp.b_verify_argmax.gpu_va + (uint64_t)t * 4u));
    }
    GPU_TRY(drain(m, m->pb_cur.gpu_va, T * D, false));
    const volatile int32_t *va = m->mtp.b_verify_argmax.ptr;
    for (uint32_t t = 0; t < T; t++) {
        target_argmax_out[t] = va[t];
        if (!valid_token(m, target_argmax_out[t])) return gzla_kfd_fault(&m->kfd, -EIO);
    }
    return 0;
}

static int qwen4_mtp_rollback_gpu(gzla_qwen4_t *m, uint32_t accept_step) {
    if (accept_step > m->mtp.n_draft) return gzla_kfd_fault(&m->kfd, -EINVAL);
    uint32_t HC_D       = m->hp.hc_count * m->hp.n_embd;
    uint32_t n_kh       = m->hp.ssm_group_count;
    uint32_t n_vh       = m->hp.ssm_dt_rank;
    uint32_t gdn_hd     = m->hp.ssm_state_size;
    uint32_t gdn_conv_c = (2u * n_kh + n_vh) * gdn_hd;
    bool first = true;
    for (uint32_t il = 0; il < m->hp.n_layer; il++) {
        gzla_qwen4_layer_t *L = &m->layers[il];
        if (L->is_ple) {
            uint32_t n_fl = HC_D * 9u;
            uint64_t src_va = m->mtp.ple_conv_ckpt.gpu_va + (uint64_t)accept_step * n_fl * 4u;
            GPU_TRY(dispatch_buf_copy(m, L->ple_conv_state.gpu_va, src_va, n_fl, first));
            first = false;
        }
        if (L->is_linear) {
            uint32_t n_conv = gdn_conv_c * 3u;
            uint32_t n_ssm  = n_vh * gdn_hd * gdn_hd;
            uint64_t src_c = m->mtp.gdn_conv_ckpt[il].gpu_va + (uint64_t)accept_step * n_conv * 4u;
            uint64_t src_s = m->mtp.gdn_ssm_ckpt[il].gpu_va  + (uint64_t)accept_step * n_ssm  * 4u;
            GPU_TRY(dispatch_buf_copy(m, L->gdn_conv_state.gpu_va, src_c, n_conv, first));
            first = false;
            GPU_TRY(dispatch_buf_copy(m, L->gdn_ssm_state.gpu_va,  src_s, n_ssm,  false));
        }
    }
    return 0; /* caller drains after the two hidden-state copies */
}

int gzla_qwen4_mtp_step(gzla_qwen4_t *m, int32_t cur_tok, int32_t *out_toks, int *n_accepted_out) {
    if (!m || !m->mtp.loaded || !out_toks) return -1;
    if (m->kfd.faulted) return m->kfd.last_error;
    if (!valid_token(m, cur_tok) || !m->mtp.n_draft || m->mtp.n_draft > Q4_MTP_MAX_DRAFT) return -EINVAL;
    uint32_t K = m->mtp.n_draft;
    uint32_t avail = (m->max_ctx > m->tok_pos) ? (m->max_ctx - m->tok_pos) : 0u;
    if (avail == 0u) return -1;
    if (avail == 1u) {
        int32_t nt = gzla_qwen4_forward_argmax(m, cur_tok);
        if (nt < 0) return -1;
        out_toks[0] = nt;
        if (n_accepted_out) *n_accepted_out = 0;
        return 1;
    }
    if (K + 1u > avail) K = avail - 1u;

    uint32_t saved_pos     = m->tok_pos;
    uint32_t saved_mtp_pos = m->mtp.kv_pos;

    /* 1. Autoregressively draft K tokens via MTP */
    int32_t draft_toks[Q4_MTP_MAX_DRAFT];
    int32_t draft_in = cur_tok;
    int actual_k = 0;
    for (uint32_t k = 0; k < K; k++) {
        uint32_t rope_pos = (saved_pos > 0u) ? (saved_pos - 1u + k) : k;
        int32_t dt = qwen4_mtp_draft_one(m, draft_in, rope_pos, false);
        if (dt < 0) return gzla_kfd_fault(&m->kfd, dt);
        draft_toks[actual_k++] = dt;
        draft_in = dt;
        if (dt == m->hp.eos_token_id) break;
    }

    /* 2. Batched base verify on T = actual_k + 1 tokens with GDN/PLE checkpoints */
    int32_t verify_toks[Q4_MTP_MAX_DRAFT + 1];
    int32_t target_argmax[Q4_MTP_MAX_DRAFT + 1];
    verify_toks[0] = cur_tok;
    for (int k = 0; k < actual_k; k++) verify_toks[k + 1] = draft_toks[k];

    uint32_t T = (uint32_t)actual_k + 1u;
    int rc = qwen4_verify_chunk(m, verify_toks, T, target_argmax);
    if (rc < 0) return gzla_kfd_fault(&m->kfd, rc);

    /* 3. Exact greedy verification */
    int n_acc = 0;
    int32_t committed[Q4_MTP_MAX_DRAFT + 1];
    int n_emit = gzla_mtp_verify_greedy(draft_toks, target_argmax, actual_k, committed, &n_acc);

    /* Restore the committed prefix or complete its final draft KV write. */
    uint32_t D = m->hp.n_embd, HC_D = m->hp.hc_count * D;
    if (n_acc < actual_k) {
        GPU_TRY(qwen4_mtp_rollback_gpu(m, (uint32_t)n_acc));
    } else {
        /* The last accepted token was predicted but never consumed. Pair it
         * with the preceding target hidden row, at that row's RoPE position.
         * The draft uses separate scratch, preserving both verification rows. */
        uint32_t row = (uint32_t)n_acc - 1;
        GPU_TRY(capture_hidden(m, m->pb_res_hc.gpu_va + (uint64_t)row * HC_D * 4u,
                               m->pb_cur.gpu_va + (uint64_t)row * D * 4u));
        GPU_TRY(drain(m, m->mtp.b_hidden_in.gpu_va, D, false));
        rc = qwen4_mtp_draft_one(m, draft_toks[row], saved_pos + row, true);
        if (rc < 0) return gzla_kfd_fault(&m->kfd, rc);
    }
    GPU_TRY(capture_hidden(m, m->pb_res_hc.gpu_va + (uint64_t)n_acc * HC_D * 4u,
                           m->pb_cur.gpu_va + (uint64_t)n_acc * D * 4u));
    GPU_TRY(drain(m, m->mtp.b_hidden_in.gpu_va, D, false));
    m->tok_pos = saved_pos + (uint32_t)n_acc + 1u;
    if (n_acc < actual_k) {
        m->mtp.kv_pos = saved_mtp_pos + (uint32_t)n_acc + 1u;
        m->mtp.stats.total_rollbacks++;
    }

    memcpy(out_toks, committed, (size_t)n_emit * sizeof(*out_toks));
    m->mtp.stats.total_steps++;
    m->mtp.stats.total_drafted  += (uint64_t)actual_k;
    m->mtp.stats.total_accepted += (uint64_t)n_acc;
    m->mtp.stats.total_emitted  += (uint64_t)n_emit;
    if (n_accepted_out) *n_accepted_out = n_acc;
    return n_emit;
}
