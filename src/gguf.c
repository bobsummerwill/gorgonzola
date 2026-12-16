#define _GNU_SOURCE
#include "gguf.h"

#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#define GGUF_MAGIC 0x46554747u /* "GGUF" */

enum {
    GGUF_TYPE_UINT8   = 0,
    GGUF_TYPE_INT8    = 1,
    GGUF_TYPE_UINT16  = 2,
    GGUF_TYPE_INT16   = 3,
    GGUF_TYPE_UINT32  = 4,
    GGUF_TYPE_INT32   = 5,
    GGUF_TYPE_FLOAT32 = 6,
    GGUF_TYPE_BOOL    = 7,
    GGUF_TYPE_STRING  = 8,
    GGUF_TYPE_ARRAY   = 9,
    GGUF_TYPE_UINT64  = 10,
    GGUF_TYPE_INT64   = 11,
    GGUF_TYPE_FLOAT64 = 12,
};

typedef struct {
    const uint8_t *base;
    size_t         size;
    size_t         pos;
} cursor_t;

static bool rd_bytes(cursor_t *c, void *dst, size_t n) {
    if (n > c->size - c->pos) return false;
    memcpy(dst, c->base + c->pos, n);
    c->pos += n;
    return true;
}
static bool rd_u32(cursor_t *c, uint32_t *v) { return rd_bytes(c, v, 4); }
static bool rd_i32(cursor_t *c, int32_t  *v) { return rd_bytes(c, v, 4); }
static bool rd_u64(cursor_t *c, uint64_t *v) { return rd_bytes(c, v, 8); }
static bool rd_f32(cursor_t *c, float    *v) { return rd_bytes(c, v, 4); }

static bool rd_str_view(cursor_t *c, const char **ptr, uint64_t *len) {
    uint64_t n = 0;
    if (!rd_u64(c, &n) || n > c->size - c->pos) return false;
    *ptr = (const char *)(c->base + c->pos);
    *len = n;
    c->pos += (size_t)n;
    return true;
}

static size_t scalar_size(uint32_t t) {
    switch (t) {
        case GGUF_TYPE_UINT8:  case GGUF_TYPE_INT8:  case GGUF_TYPE_BOOL:    return 1;
        case GGUF_TYPE_UINT16: case GGUF_TYPE_INT16:                          return 2;
        case GGUF_TYPE_UINT32: case GGUF_TYPE_INT32: case GGUF_TYPE_FLOAT32: return 4;
        case GGUF_TYPE_UINT64: case GGUF_TYPE_INT64: case GGUF_TYPE_FLOAT64: return 8;
        default: return 0;
    }
}

static bool skip_val(cursor_t *c, uint32_t t) {
    if (t == GGUF_TYPE_STRING) {
        const char *p; uint64_t l;
        return rd_str_view(c, &p, &l);
    }
    if (t == GGUF_TYPE_ARRAY) {
        uint32_t at = 0; uint64_t an = 0;
        if (!rd_u32(c, &at) || !rd_u64(c, &an)) return false;
        if (at == GGUF_TYPE_ARRAY) return false; /* no recursive arrays */
        if (at == GGUF_TYPE_STRING) {
            for (uint64_t i = 0; i < an; i++) {
                if (!skip_val(c, at)) return false;
            }
            return true;
        }
        size_t sz = scalar_size(at);
        if (sz == 0 || an > (c->size - c->pos) / sz) return false;
        c->pos += (size_t)(an * sz);
        return true;
    }
    size_t sz = scalar_size(t);
    if (sz == 0 || sz > c->size - c->pos) return false;
    c->pos += sz;
    return true;
}

static bool rd_int_any(cursor_t *c, uint32_t t, uint64_t *out) {
    uint8_t u8; int8_t i8; uint16_t u16; int16_t i16;
    uint32_t u32; int32_t i32; uint64_t u64; int64_t i64;
    switch (t) {
        case GGUF_TYPE_UINT8:  if (!rd_bytes(c, &u8, 1))  return false; *out = u8;  return true;
        case GGUF_TYPE_INT8:   if (!rd_bytes(c, &i8, 1))  return false; *out = (uint64_t)(int64_t)i8;  return true;
        case GGUF_TYPE_UINT16: if (!rd_bytes(c, &u16, 2)) return false; *out = u16; return true;
        case GGUF_TYPE_INT16:  if (!rd_bytes(c, &i16, 2)) return false; *out = (uint64_t)(int64_t)i16; return true;
        case GGUF_TYPE_UINT32: if (!rd_u32(c, &u32))      return false; *out = u32; return true;
        case GGUF_TYPE_INT32:  if (!rd_i32(c, &i32))      return false; *out = (uint64_t)(int64_t)i32; return true;
        case GGUF_TYPE_UINT64: if (!rd_u64(c, &u64))      return false; *out = u64; return true;
        case GGUF_TYPE_INT64:  if (!rd_bytes(c, &i64, 8)) return false; *out = (uint64_t)i64; return true;
        default: return false;
    }
}

static size_t ggml_type_nbytes(uint32_t type, uint64_t n_elems) {
    switch (type) {
        case GGML_TYPE_F32:    return (size_t)n_elems * 4;
        case GGML_TYPE_F16:    return (size_t)n_elems * 2;
        case GGML_TYPE_BF16:   return (size_t)n_elems * 2;
        case GGML_TYPE_Q4_0:   return (size_t)(n_elems / 32) * 18;
        case GGML_TYPE_Q4_1:   return (size_t)(n_elems / 32) * 20;
        case GGML_TYPE_Q5_0:   return (size_t)(n_elems / 32) * 22;
        case GGML_TYPE_Q5_1:   return (size_t)(n_elems / 32) * 24;
        case GGML_TYPE_Q8_0:   return (size_t)(n_elems / 32) * 34;
        case GGML_TYPE_Q4_K:   return (size_t)(n_elems / 256) * 144;
        case GGML_TYPE_Q5_K:   return (size_t)(n_elems / 256) * 176;
        case GGML_TYPE_Q6_K:   return (size_t)(n_elems / 256) * 210;
        case GGML_TYPE_IQ4_NL: return (size_t)(n_elems / 32) * 18;
        default: return 0;
    }
}

size_t gzla_gguf_row_bytes(uint32_t type, uint32_t K) {
    uint32_t block = (type == GGML_TYPE_F32 || type == GGML_TYPE_F16 || type == GGML_TYPE_BF16) ? 1u :
                     (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K || type == GGML_TYPE_Q6_K) ? 256u : 32u;
    return K % block ? 0 : ggml_type_nbytes(type, K);
}

static bool key_eq(const char *k, uint64_t kl, const char *lit) {
    size_t ll = strlen(lit);
    return kl == ll && memcmp(k, lit, ll) == 0;
}

typedef struct { uint64_t start, end; } tensor_interval_t;

static int compare_offsets(const void *lhs, const void *rhs) {
    const tensor_interval_t *a = lhs, *b = rhs;
    return (a->start > b->start) - (a->start < b->start);
}

static int read_tensors(gzla_gguf_t *g, cursor_t *c, uint64_t count) {
    uint32_t align = g->alignment;
    if (align < 4 || (align & (align - 1)) || count > UINT32_MAX - g->n_tensors ||
        count > (c->size - c->pos) / 33u) return -1;
    if (!count) {
        /* A split GGUF can have a metadata-only first shard. Include its
         * header in the TP agreement even when it has no tensor table. */
        if (c->base == g->map_base) g->data_start = c->pos;
        return 0;
    }
    uint32_t first = g->n_tensors, end = first + (uint32_t)count;
    gzla_gguf_tensor_t *all = reallocarray(g->tensors, end, sizeof(*all));
    if (!all) return -1;
    g->tensors = all;
    for (uint32_t i = first; i < end; ++i) {
        gzla_gguf_tensor_t *t = &all[i];
        memset(t, 0, sizeof(*t));
        const char *name;
        uint64_t len;
        if (!rd_str_view(c, &name, &len) || !len || len >= sizeof(t->name) || memchr(name, 0, len) ||
            !rd_u32(c, &t->ndims) || !t->ndims || t->ndims > 4) return -1;
        memcpy(t->name, name, len);
        if (gzla_gguf_find(g, t->name)) {
            fprintf(stderr, "[gguf] duplicate tensor %s\n", t->name);
            return -1;
        }
        size_t elements = 1;
        for (uint32_t d = 0; d < t->ndims; ++d) {
            if (!rd_u64(c, &t->ne[d]) || !t->ne[d] || t->ne[d] > UINT32_MAX ||
                __builtin_mul_overflow(elements, t->ne[d], &elements)) return -1;
        }
        if (!rd_u32(c, &t->type) || !rd_u64(c, &t->offset) || t->offset % align) return -1;
        size_t row = gzla_gguf_row_bytes(t->type, t->ne[0]);
        if (!row || __builtin_mul_overflow(row, elements / t->ne[0], &t->nbytes)) {
            fprintf(stderr, "[gguf] unsupported type or block size: %s type=%u%s\n",
                    t->name, t->type, t->type == 23 ? " (IQ4_XS)" : "");
            return -1;
        }
        g->n_tensors++;
    }
    if (c->pos > SIZE_MAX - (align - 1u)) return -1;
    size_t start = (c->pos + align - 1u) & ~((size_t)align - 1u);
    if (start > c->size) return -1;
    if (c->base == g->map_base) g->data_start = start;
    for (uint32_t i = first; i < end; ++i) {
        gzla_gguf_tensor_t *t = &all[i];
        if (t->offset > c->size - start || t->nbytes > c->size - start - t->offset) return -1;
        t->data = c->base + start + t->offset;
    }
    /* Offsets are shard-relative. Preserve the file order of g->tensors. */
    tensor_interval_t *iv = calloc(count, sizeof(*iv));
    if (!iv) return -1;
    for (uint32_t i = first; i < end; ++i) {
        const gzla_gguf_tensor_t *t = &all[i];
        iv[i - first] = (tensor_interval_t){t->offset, t->offset + t->nbytes};
    }
    qsort(iv, count, sizeof(*iv), compare_offsets);
    for (uint64_t i = 1; i < count; ++i) {
        if (iv[i].start < iv[i - 1].end) {
            fprintf(stderr, "[gguf] overlapping tensor data intervals\n");
            free(iv);
            return -1;
        }
    }
    free(iv);
    return 0;
}

static bool rd_ple_array(cursor_t *c, uint32_t vt, uint64_t *dst, size_t cap, uint64_t *count) {
    uint32_t at;
    if (*count || vt != GGUF_TYPE_ARRAY || !rd_u32(c, &at) || !rd_u64(c, count) ||
        !*count || *count > cap) return false;
    for (uint64_t j = 0; j < *count; ++j)
        if (!rd_int_any(c, at, &dst[j])) return false;
    return true;
}

/* A non-null key marks presence, independently of defaults and zero values.
 * Keep views into the mapping, including the type and exact array encoding. */
typedef struct gzla_metadata {
    const char *key;
    const uint8_t *value;
    size_t key_len, value_len;
} metadata_t;

static metadata_t *metadata_slot(const gzla_gguf_t *g, const char *k, size_t len) {
    if (!g->metadata_cap) return NULL;
    size_t h = 2166136261u;
    for (size_t i = 0; i < len; ++i) h = (h ^ (uint8_t)k[i]) * 16777619u;
    for (;;) {
        metadata_t *m = &g->metadata[h % g->metadata_cap];
        if (!m->key || (m->key_len == len && !memcmp(m->key, k, len))) return m;
        ++h;
    }
}

bool gzla_gguf_has_key(const gzla_gguf_t *g, const char *key) {
    const metadata_t *m = metadata_slot(g, key, strlen(key));
    if (m && !m->key && !strcmp(g->hp.arch, "qwen4") && !strncmp(key, "qwen4exp.", 9)) {
        char alias[128];
        int n = snprintf(alias, sizeof(alias), "qwen4.%s", key + 9);
        if (n > 0 && (size_t)n < sizeof(alias)) m = metadata_slot(g, alias, n);
    }
    return m && m->key;
}

bool gzla_gguf_valid_ids(const gzla_gguf_t *g, uint32_t vocab_size) {
    const gzla_qwen4_hparams_t *hp = &g->hp;
    return (hp->bos_token_id < 0 || (uint32_t)hp->bos_token_id < vocab_size) &&
           (hp->eos_token_id < 0 || (uint32_t)hp->eos_token_id < vocab_size) &&
           (!gzla_gguf_has_key(g, "qwen4exp.ple.eos_token_id") ||
            (uint32_t)hp->ple_eos_token_id < vocab_size);
}

/* Only a declared qwen4 export may use the short architecture prefix.
 * GGUF does not require general.architecture to precede model keys. */
static bool is_qwen4(const gzla_gguf_t *g, cursor_t c, uint64_t n_kv) {
    if (*g->hp.arch) return !strcmp(g->hp.arch, "qwen4");
    for (uint64_t i = 0; i < n_kv; ++i) {
        const char *k;
        uint64_t len;
        uint32_t vt;
        if (!rd_str_view(&c, &k, &len) || !rd_u32(&c, &vt)) return false;
        if (key_eq(k, len, "general.architecture"))
            return vt == GGUF_TYPE_STRING && rd_str_view(&c, &k, &len) && key_eq(k, len, "qwen4");
        if (!skip_val(&c, vt)) return false;
    }
    return false;
}

static int read_metadata(gzla_gguf_t *g, cursor_t *input, uint64_t n_kv,
                         const gzla_gguf_t *primary, bool draft) {
    if (n_kv > (input->size - input->pos) / 13) return -1;
    if (n_kv) {
        g->metadata_cap = 2 * n_kv;
        g->metadata = calloc(g->metadata_cap, sizeof(metadata_t));
        if (!g->metadata) return -1;
    }
    cursor_t c = *input;
    g->hp.ple_layer = -1;
    g->hp.bos_token_id = -1;
    g->hp.eos_token_id = -1;
    g->hp.rms_norm_eps = 1e-6f;
    g->hp.rope_freq_base = 10000000.0f;

    unsigned split_fields = 0;
    bool qwen4_keys = false, exp_keys = false;
    int short_prefix = -1;
    uint64_t ple_offsets = 0, ple_sizes = 0, ple_multipliers = 0;
    gzla_qwen4_hparams_t *hp = &g->hp;
    for (uint64_t i = 0; i < n_kv; i++) {
        const char *k = NULL; uint64_t kl = 0; uint32_t vt = 0;
        if (!rd_str_view(&c, &k, &kl) || !rd_u32(&c, &vt)) { return -1; }

        metadata_t *entry = metadata_slot(g, k, kl);
        if (!kl || memchr(k, 0, kl) || entry->key) return -1;
        *entry = (metadata_t){ .key = k, .key_len = kl, .value = c.base + c.pos - 4 };
        bool short_key = kl >= 6 && !memcmp(k, "qwen4.", 6);
        if (short_key && short_prefix < 0)
            short_prefix = is_qwen4(primary ? primary : g, *input, n_kv);
        short_key = short_key && short_prefix;
        bool exp_key = kl >= 9 && !memcmp(k, "qwen4exp.", 9);
        qwen4_keys |= short_key;
        exp_keys |= exp_key;
        if (qwen4_keys && exp_keys) return -1;
        /* Canonicalize for decoding only. Keep raw keys for duplicate and
         * inter-shard checks; oversized unknown keys remain unknown. */
        char alias[128];
        if (!primary && short_key && kl <= sizeof(alias) - 3) {
            memcpy(alias, "qwen4exp.", 9);
            memcpy(alias + 9, k + 6, kl - 6);
            k = alias;
            kl += 3;
        }
        uint64_t iv = 0;
        if (primary && (key_eq(k, kl, "general.architecture") ||
                        short_key || exp_key ||
                        (kl >= 10 && !memcmp(k, "tokenizer.", 10)))) {
            /* Subsets are allowed. A repeated field must exist in the primary
             * with identical type and bytes, including all token lengths. */
            const metadata_t *ref = metadata_slot(primary, k, kl);
            if (!ref || !ref->key || !skip_val(&c, vt) ||
                ref->value_len != (size_t)(c.base + c.pos - entry->value) ||
                memcmp(entry->value, ref->value, ref->value_len)) return -1;
        } else if (key_eq(k, kl, "general.architecture")) {
            const char *s; uint64_t sl;
            if (vt != GGUF_TYPE_STRING || !rd_str_view(&c, &s, &sl) ||
                !sl || sl >= sizeof(hp->arch) || memchr(s, 0, sl)) return -1;
            memcpy(hp->arch, s, sl);
        } else if (key_eq(k, kl, "general.alignment")) {
            if (!rd_int_any(&c, vt, &iv) || iv > UINT32_MAX) return -1;
            g->alignment = (uint32_t)iv;
        } else if (key_eq(k, kl, "split.no")) {
            if (!rd_int_any(&c, vt, &iv) || iv > UINT32_MAX) { return -1; }
            split_fields |= 1;
            g->split_no = (uint32_t)iv;
        } else if (key_eq(k, kl, "split.count")) {
            if (!rd_int_any(&c, vt, &iv) || iv > UINT32_MAX) { return -1; }
            split_fields |= 2;
            g->split_count = (uint32_t)iv;
        } else if (key_eq(k, kl, "split.tensors.count")) {
            if (!rd_int_any(&c, vt, &iv) || iv > UINT32_MAX) { return -1; }
            split_fields |= 4;
            g->split_tensors_count = iv;
        } else if (key_eq(k, kl, "qwen4exp.block_count")) {
            if (!rd_int_any(&c, vt, &iv) || iv > UINT32_MAX) return -1;
            hp->n_layer = (uint32_t)iv;
        } else if (key_eq(k, kl, "qwen4exp.embedding_length")) {
            if (!rd_int_any(&c, vt, &iv) || iv > UINT32_MAX) return -1;
            hp->n_embd = (uint32_t)iv;
        } else if (key_eq(k, kl, "qwen4exp.attention.head_count")) {
            if (!rd_int_any(&c, vt, &iv) || iv > UINT32_MAX) return -1;
            hp->n_head = (uint32_t)iv;
        } else if (key_eq(k, kl, "qwen4exp.attention.head_count_kv")) {
            if (!rd_int_any(&c, vt, &iv) || iv > UINT32_MAX) return -1;
            hp->n_head_kv = (uint32_t)iv;
        } else if (key_eq(k, kl, "qwen4exp.attention.key_length")) {
            if (!rd_int_any(&c, vt, &iv) || iv > UINT32_MAX) return -1;
            hp->head_dim = (uint32_t)iv;
        } else if (key_eq(k, kl, "qwen4exp.rope.dimension_count")) {
            if (!rd_int_any(&c, vt, &iv) || iv > UINT32_MAX) return -1;
            hp->n_rot = (uint32_t)iv;
        } else if (key_eq(k, kl, "qwen4exp.rope.freq_base")) {
            if (vt != GGUF_TYPE_FLOAT32 || !rd_f32(&c, &hp->rope_freq_base)) return -1;
        } else if (key_eq(k, kl, "qwen4exp.attention.layer_norm_rms_epsilon")) {
            if (vt != GGUF_TYPE_FLOAT32 || !rd_f32(&c, &hp->rms_norm_eps)) return -1;
        } else if (key_eq(k, kl, "qwen4exp.expert_count")) {
            if (!rd_int_any(&c, vt, &iv) || iv > UINT32_MAX) return -1;
            hp->n_expert = (uint32_t)iv;
        } else if (key_eq(k, kl, "qwen4exp.expert_used_count")) {
            if (!rd_int_any(&c, vt, &iv) || iv > UINT32_MAX) return -1;
            hp->n_expert_used = (uint32_t)iv;
        } else if (key_eq(k, kl, "qwen4exp.expert_feed_forward_length")) {
            if (!rd_int_any(&c, vt, &iv) || iv > UINT32_MAX) return -1;
            hp->n_ff_exp = (uint32_t)iv;
        } else if (key_eq(k, kl, "qwen4exp.expert_shared_feed_forward_length")) {
            if (!rd_int_any(&c, vt, &iv) || iv > UINT32_MAX) return -1;
            hp->n_ff_shexp = (uint32_t)iv;
        } else if (key_eq(k, kl, "qwen4exp.full_attention_interval")) {
            if (!rd_int_any(&c, vt, &iv) || iv > UINT32_MAX) return -1;
            hp->full_attn_interval = (uint32_t)iv;
        } else if (key_eq(k, kl, "qwen4exp.hyper_connection.count")) {
            if (!rd_int_any(&c, vt, &iv) || iv > UINT32_MAX) return -1;
            hp->hc_count = (uint32_t)iv;
        } else if (key_eq(k, kl, "qwen4exp.hyper_connection.low_rank")) {
            if (!rd_int_any(&c, vt, &iv) || iv > UINT32_MAX) return -1;
            hp->hc_lowrank = (uint32_t)iv;
        } else if (key_eq(k, kl, "qwen4exp.ssm.conv_kernel")) {
            if (!rd_int_any(&c, vt, &iv) || iv > UINT32_MAX) return -1;
            hp->ssm_conv_kernel = (uint32_t)iv;
        } else if (key_eq(k, kl, "qwen4exp.ssm.state_size")) {
            if (!rd_int_any(&c, vt, &iv) || iv > UINT32_MAX) return -1;
            hp->ssm_state_size = (uint32_t)iv;
        } else if (key_eq(k, kl, "qwen4exp.ssm.group_count")) {
            if (!rd_int_any(&c, vt, &iv) || iv > UINT32_MAX) return -1;
            hp->ssm_group_count = (uint32_t)iv;
        } else if (key_eq(k, kl, "qwen4exp.ssm.time_step_rank")) {
            if (!rd_int_any(&c, vt, &iv) || iv > UINT32_MAX) return -1;
            hp->ssm_dt_rank = (uint32_t)iv;
        } else if (key_eq(k, kl, "qwen4exp.ssm.inner_size")) {
            if (!rd_int_any(&c, vt, &iv) || iv > UINT32_MAX) return -1;
            hp->ssm_inner_size = (uint32_t)iv;
        } else if (key_eq(k, kl, "qwen4exp.ple.ngram_size")) {
            if (!rd_int_any(&c, vt, &iv) || iv > UINT32_MAX) return -1;
            hp->ple_ngram_size = (uint32_t)iv;
        } else if (key_eq(k, kl, "qwen4exp.ple.heads_per_ngram")) {
            if (!rd_int_any(&c, vt, &iv) || iv > UINT32_MAX) return -1;
            hp->ple_heads_per_ngram = (uint32_t)iv;
        } else if (key_eq(k, kl, "qwen4exp.ple.conv_kernel")) {
            if (!rd_int_any(&c, vt, &iv) || iv > UINT32_MAX) return -1;
            hp->ple_conv_kernel = (uint32_t)iv;
        } else if (key_eq(k, kl, "qwen4exp.ple.eos_token_id")) {
            if (!rd_int_any(&c, vt, &iv) || iv > INT32_MAX) return -1;
            hp->ple_eos_token_id = (int32_t)iv;
        } else if (key_eq(k, kl, "qwen4exp.embedding_length_per_layer_input")) {
            if (!rd_int_any(&c, vt, &iv) || iv > UINT32_MAX) return -1;
            hp->ple_head_dim = (uint32_t)iv;
        } else if (key_eq(k, kl, "tokenizer.ggml.bos_token_id")) {
            if (!rd_int_any(&c, vt, &iv) || iv > INT32_MAX) return -1;
            hp->bos_token_id = (int32_t)iv;
        } else if (key_eq(k, kl, "tokenizer.ggml.eos_token_id")) {
            if (!rd_int_any(&c, vt, &iv) || iv > INT32_MAX) return -1;
            hp->eos_token_id = (int32_t)iv;
        } else if (key_eq(k, kl, "qwen4exp.ple.layers")) {
            uint32_t at; uint64_t an;
            if (vt != GGUF_TYPE_ARRAY || !rd_u32(&c, &at) ||
                !rd_u64(&c, &an) || an != 1 || !rd_int_any(&c, at, &iv) || iv > INT32_MAX) return -1;
            hp->ple_layer = (int32_t)iv;
        } else if (key_eq(k, kl, "qwen4exp.ple.layer_multipliers")) {
            if (!rd_ple_array(&c, vt, hp->ple_multipliers, 8, &ple_multipliers)) return -1;
        } else if (key_eq(k, kl, "qwen4exp.ple.head_offsets")) {
            if (!rd_ple_array(&c, vt, hp->ple_head_offsets, 32, &ple_offsets)) return -1;
        } else if (key_eq(k, kl, "qwen4exp.ple.head_vocab_sizes")) {
            if (!rd_ple_array(&c, vt, hp->ple_head_vocab_sizes, 32, &ple_sizes)) return -1;
        } else if (key_eq(k, kl, "tokenizer.ggml.tokens")) {
            uint32_t at; uint64_t an;
            if (vt != GGUF_TYPE_ARRAY || !rd_u32(&c, &at) || !rd_u64(&c, &an) ||
                at != GGUF_TYPE_STRING) return -1;
            if (!an || an > (1u << 24) || an > (c.size - c.pos) / 8) return -1;
            g->n_vocab = (uint32_t)an;
            hp->vocab_size = (uint32_t)an;
            g->vocab_tokens = (char **)calloc(an, sizeof(char *));
            g->vocab_lens   = (uint32_t *)calloc(an, sizeof(uint32_t));
            if (!g->vocab_tokens || !g->vocab_lens) return -1;
            for (uint64_t j = 0; j < an; j++) {
                const char *s; uint64_t sl;
                if (!rd_str_view(&c, &s, &sl) || sl > INT32_MAX) return -1;
                g->vocab_tokens[j] = (char *)s;
                g->vocab_lens[j]   = (uint32_t)sl;
            }
        } else {
            if (!skip_val(&c, vt)) { return -1; }
        }
        entry->value_len = (size_t)(c.base + c.pos - entry->value);
    }

    if (split_fields && (split_fields != 7 || !g->split_count ||
        g->split_count > GZLA_GGUF_MAX_SHARDS || g->split_tensors_count > UINT32_MAX)) return -1;
    *input = c;
    if (primary) return 0; /* Repetitions are already matched against validated primary values. */

    /* Only shared drafts can postpone special ID bounds until pairing. */
    if ((!draft || g->n_vocab) && !gzla_gguf_valid_ids(g, g->n_vocab)) return -1;
    if (hp->ple_ngram_size > 8 || hp->ple_heads_per_ngram > 32) return -1;
    if (hp->ple_layer < 0) {
        if (ple_offsets || ple_sizes || ple_multipliers ||
            gzla_gguf_has_key(g, "qwen4exp.ple.ngram_size") ||
            gzla_gguf_has_key(g, "qwen4exp.ple.heads_per_ngram") ||
            gzla_gguf_has_key(g, "qwen4exp.ple.conv_kernel") ||
            gzla_gguf_has_key(g, "qwen4exp.embedding_length_per_layer_input")) return -1;
    } else {
        if (hp->ple_ngram_size < 2 || !hp->ple_heads_per_ngram) return -1;
        hp->ple_n_heads = (hp->ple_ngram_size - 1) * hp->ple_heads_per_ngram;
        if (hp->ple_n_heads > 32 || ple_offsets != hp->ple_n_heads || ple_sizes != hp->ple_n_heads ||
            ple_multipliers != hp->ple_ngram_size) return -1;
    }
    return 0;
}

static int load_extra_shard(gzla_gguf_t *g, const char *shard_path) {
    if (g->n_shards >= GZLA_GGUF_MAX_SHARDS) {
        fprintf(stderr, "[gguf] too many shards (>%d)\n", GZLA_GGUF_MAX_SHARDS);
        return -1;
    }
    int fd = open(shard_path, O_RDONLY);
    if (fd < 0) { perror("open gguf shard"); return -1; }
    struct stat st;
    if (fstat(fd, &st) < 0) { perror("fstat gguf shard"); close(fd); return -1; }
    size_t msz = (size_t)st.st_size;
    void *mbase = mmap(NULL, msz, PROT_READ, MAP_PRIVATE, fd, 0);
    if (mbase == MAP_FAILED) { perror("mmap gguf shard"); close(fd); return -1; }

    uint32_t si = g->n_shards++;
    g->shard_fds[si]   = fd;
    g->shard_bases[si] = mbase;
    g->shard_sizes[si] = msz;

    cursor_t c = { (const uint8_t *)mbase, msz, 0 };
    uint32_t magic = 0, ver = 0;
    uint64_t n_tensors = 0, n_kv = 0;
    if (!rd_u32(&c, &magic) || magic != GGUF_MAGIC ||
        !rd_u32(&c, &ver) || ver < 2 || ver > 3 ||
        !rd_u64(&c, &n_tensors) || !rd_u64(&c, &n_kv)) {
        fprintf(stderr, "[gguf] invalid shard header: %s\n", shard_path);
        return -1;
    }
    if (ver != ((const uint32_t *)g->map_base)[1]) return -1;

    /* Validate repeated metadata without letting a later shard replace
     * the primary model settings. Most shards carry only split fields. */
    gzla_gguf_t meta = { .fd = -1, .alignment = g->alignment };
    int rc = read_metadata(&meta, &c, n_kv, g, false);
    bool valid = !rc && meta.split_no == si && meta.split_count == g->split_count &&
                 meta.split_tensors_count == g->split_tensors_count && meta.alignment == g->alignment;
    gzla_gguf_close(&meta);
    if (!valid || n_tensors > g->split_tensors_count - g->n_tensors) return -1;
    return read_tensors(g, &c, n_tensors);
}

static int gguf_open_impl(const char *path, gzla_gguf_t *g, bool draft) {
    memset(g, 0, sizeof(*g));
    g->fd = -1;
    for (int i = 0; i < GZLA_GGUF_MAX_SHARDS; i++) g->shard_fds[i] = -1;
    g->alignment = 32;

    g->fd = open(path, O_RDONLY);
    if (g->fd < 0) { perror("open gguf"); return -1; }
    struct stat st;
    if (fstat(g->fd, &st) < 0) { perror("fstat gguf"); gzla_gguf_close(g); return -1; }
    g->map_size = (size_t)st.st_size;
    g->map_base = mmap(NULL, g->map_size, PROT_READ, MAP_PRIVATE, g->fd, 0);
    if (g->map_base == MAP_FAILED) {
        perror("mmap gguf");
        g->map_base = NULL;
        gzla_gguf_close(g);
        return -1;
    }
    g->n_shards = 1;
    g->shard_fds[0] = g->fd;
    g->shard_bases[0] = g->map_base;
    g->shard_sizes[0] = g->map_size;

    cursor_t c = { (const uint8_t *)g->map_base, g->map_size, 0 };
    uint32_t magic = 0, ver = 0;
    uint64_t n_tensors = 0, n_kv = 0;
    if (!rd_u32(&c, &magic) || magic != GGUF_MAGIC ||
        !rd_u32(&c, &ver) || ver < 2 || ver > 3 ||
        !rd_u64(&c, &n_tensors) || !rd_u64(&c, &n_kv)) {
        fprintf(stderr, "[gguf] invalid header\n");
        gzla_gguf_close(g);
        return -1;
    }

    if (read_metadata(g, &c, n_kv, NULL, draft) || g->split_no ||
        (g->split_count && n_tensors > g->split_tensors_count)) return -1;
    if (read_tensors(g, &c, n_tensors)) return -1;
    if (g->split_count > 1) {
        char suffix[32];
        snprintf(suffix, sizeof(suffix), "-00001-of-%05u.gguf", g->split_count);
        size_t len = strlen(path);
        if (len < strlen(suffix) || len >= 1024 || strcmp(path + len - strlen(suffix), suffix)) return -1;
        size_t prefix_len = len - strlen(suffix) + 1;
        for (uint32_t s = 2u; s <= g->split_count; s++) {
            char spath[1024];
            int nw = snprintf(spath, sizeof(spath), "%.*s%05u-of-%05u.gguf",
                              (int)prefix_len, path, s, g->split_count);
            if (nw <= 0 || (size_t)nw >= sizeof(spath) || load_extra_shard(g, spath) != 0) {
                return -1;
            }
        }
    }
    if (g->split_count && g->n_tensors != g->split_tensors_count) return -1;
    /* Build O(1) open-addressed FNV-1a hash table over vocab tokens */
    if (g->n_vocab > 0) {
        uint32_t cap = 1024u;
        while (cap < g->n_vocab * 2u) cap <<= 1;
        g->tok_ht_ids = (int32_t *)malloc((size_t)cap * sizeof(int32_t));
        if (!g->tok_ht_ids) return -1;
        {
            g->tok_ht_mask = cap - 1u;
            memset(g->tok_ht_ids, 0xFF, (size_t)cap * sizeof(int32_t)); /* -1 */
            uint32_t max_l = 0;
            for (uint32_t id = 0; id < g->n_vocab; id++) {
                uint32_t vl = g->vocab_lens[id];
                if (vl == 0) continue;
                if (vl > max_l) max_l = vl;
                const uint8_t *s = (const uint8_t *)g->vocab_tokens[id];
                uint64_t h = 14695981039346656037ULL;
                for (uint32_t k = 0; k < vl; k++) { h ^= s[k]; h *= 1099511628211ULL; }
                uint32_t slot = (uint32_t)h & g->tok_ht_mask;
                while (g->tok_ht_ids[slot] >= 0) {
                    int32_t eid = g->tok_ht_ids[slot];
                    if (g->vocab_lens[eid] == vl && memcmp(g->vocab_tokens[eid], s, vl) == 0) break;
                    slot = (slot + 1u) & g->tok_ht_mask;
                }
                if (g->tok_ht_ids[slot] < 0) g->tok_ht_ids[slot] = (int32_t)id;
            }
            g->max_tok_len = max_l;
        }
    }
    return 0;
}

int gzla_gguf_open(const char *path, gzla_gguf_t *g) {
    int rc = gguf_open_impl(path, g, false);
    if (rc) gzla_gguf_close(g);
    return rc;
}

int gzla_gguf_open_draft(const char *path, gzla_gguf_t *g) {
    int rc = gguf_open_impl(path, g, true);
    if (rc) gzla_gguf_close(g);
    return rc;
}

void gzla_gguf_close(gzla_gguf_t *g) {
    if (!g) return;
    free(g->metadata);
    free(g->tensors);
    free(g->vocab_tokens);
    free(g->vocab_lens);
    free(g->tok_ht_ids);
    if (g->n_shards > 0) {
        for (uint32_t i = 0; i < g->n_shards && i < GZLA_GGUF_MAX_SHARDS; i++) {
            if (g->shard_bases[i]) munmap(g->shard_bases[i], g->shard_sizes[i]);
            if (g->shard_fds[i] >= 0) close(g->shard_fds[i]);
        }
    } else {
        if (g->map_base) munmap(g->map_base, g->map_size);
        if (g->fd >= 0) close(g->fd);
    }
    memset(g, 0, sizeof(*g));
    g->fd = -1;
    for (int i = 0; i < GZLA_GGUF_MAX_SHARDS; i++) g->shard_fds[i] = -1;
}

const gzla_gguf_tensor_t *gzla_gguf_find(const gzla_gguf_t *g, const char *name) {
    for (uint32_t i = 0; i < g->n_tensors; i++) {
        if (strcmp(g->tensors[i].name, name) == 0) return &g->tensors[i];
    }
    return NULL;
}

float gzla_fp16_to_f32(uint16_t h) {
    uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            exp = 127 - 14;
            while ((mant & 0x0400u) == 0) { mant <<= 1; exp--; }
            mant &= 0x03FFu;
            bits = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f;
    memcpy(&f, &bits, 4);
    return f;
}

float gzla_bf16_to_f32(uint16_t b) {
    uint32_t bits = ((uint32_t)b) << 16;
    float f;
    memcpy(&f, &bits, 4);
    return f;
}

void gzla_dequant_f16(const uint16_t *src, float *dst, size_t n) {
    for (size_t i = 0; i < n; i++) dst[i] = gzla_fp16_to_f32(src[i]);
}

void gzla_dequant_bf16(const uint16_t *src, float *dst, size_t n) {
    for (size_t i = 0; i < n; i++) dst[i] = gzla_bf16_to_f32(src[i]);
}

void gzla_dequant_q4_0_row(const void *src, float *dst, uint32_t K) {
    const uint8_t *p = (const uint8_t *)src;
    uint32_t nb = K / 32;
    for (uint32_t b = 0; b < nb; b++) {
        uint16_t dh; memcpy(&dh, p, 2);
        float d = gzla_fp16_to_f32(dh);
        const uint8_t *qs = p + 2;
        float *out = dst + b * 32;
        for (int i = 0; i < 16; i++) {
            int q0 = (int)(qs[i] & 0x0Fu) - 8;
            int q1 = (int)(qs[i] >> 4) - 8;
            out[i]      = (float)q0 * d;
            out[i + 16] = (float)q1 * d;
        }
        p += 18;
    }
}

void gzla_dequant_q4_1_row(const void *src, float *dst, uint32_t K) {
    const uint8_t *p = (const uint8_t *)src;
    uint32_t nb = K / 32;
    for (uint32_t b = 0; b < nb; b++) {
        uint16_t dh, mh;
        memcpy(&dh, p, 2); memcpy(&mh, p + 2, 2);
        float d = gzla_fp16_to_f32(dh);
        float m = gzla_fp16_to_f32(mh);
        const uint8_t *qs = p + 4;
        float *out = dst + b * 32;
        for (int i = 0; i < 16; i++) {
            out[i]      = (float)(qs[i] & 0x0Fu) * d + m;
            out[i + 16] = (float)(qs[i] >> 4)    * d + m;
        }
        p += 20;
    }
}

void gzla_dequant_q8_0_row(const void *src, float *dst, uint32_t K) {
    const uint8_t *p = (const uint8_t *)src;
    uint32_t nb = K / 32;
    for (uint32_t b = 0; b < nb; b++) {
        uint16_t dh;
        memcpy(&dh, p, 2);
        float d = gzla_fp16_to_f32(dh);
        const int8_t *qs = (const int8_t *)(p + 2);
        float *out = dst + b * 32;
        for (int i = 0; i < 32; i++) {
            out[i] = (float)qs[i] * d;
        }
        p += 34;
    }
}

/* Q5_0: FP16 scale, one high bit per value, then paired low nibbles.
 * The 22-byte stride does not guarantee alignment for the high-bit word. */
static void dequant_q5_0_row(const uint8_t *p, float *dst, uint32_t K) {
    for (uint32_t b = 0; b < K / 32; ++b, p += 22, dst += 32) {
        uint16_t scale;
        uint32_t high;
        memcpy(&scale, p, 2);
        memcpy(&high, p + 2, 4);
        float d = gzla_fp16_to_f32(scale);
        for (unsigned i = 0; i < 32; ++i) {
            int lo = (p[6 + i % 16] >> (4 * (i / 16))) & 15;
            int hi = (high >> i) & 1;
            dst[i] = (lo + 16 * hi - 16) * d;
        }
    }
}

void gzla_dequant_q5_1_row(const void *src, float *dst, uint32_t K) {
    const uint8_t *p = (const uint8_t *)src;
    uint32_t nb = K / 32;
    for (uint32_t b = 0; b < nb; b++) {
        uint16_t dh, mh; uint32_t qh;
        memcpy(&dh, p, 2); memcpy(&mh, p + 2, 2); memcpy(&qh, p + 4, 4);
        float d = gzla_fp16_to_f32(dh);
        float m = gzla_fp16_to_f32(mh);
        const uint8_t *qs = p + 8;
        float *out = dst + b * 32;
        for (int i = 0; i < 16; i++) {
            uint32_t xh0 = ((qh >> i) & 1u) << 4;
            uint32_t xh1 = ((qh >> (i + 16)) & 1u) << 4;
            out[i]      = (float)((qs[i] & 0x0Fu) | xh0) * d + m;
            out[i + 16] = (float)((qs[i] >> 4)    | xh1) * d + m;
        }
        p += 24;
    }
}

static inline void get_scale_min_k4(int j, const uint8_t *q, uint8_t *d, uint8_t *m) {
    if (j < 4) {
        *d = q[j] & 63u;
        *m = q[j + 4] & 63u;
    } else {
        *d = (uint8_t)((q[j + 4] & 0x0Fu) | ((q[j - 4] >> 6) << 4));
        *m = (uint8_t)((q[j + 4] >> 4)    | ((q[j]     >> 6) << 4));
    }
}

void gzla_dequant_q4_k_row(const void *src, float *dst, uint32_t K) {
    const uint8_t *p = (const uint8_t *)src;
    uint32_t nb = K / 256;
    for (uint32_t b = 0; b < nb; b++) {
        uint16_t dh, dmh;
        memcpy(&dh, p, 2); memcpy(&dmh, p + 2, 2);
        float d = gzla_fp16_to_f32(dh);
        float dmin = gzla_fp16_to_f32(dmh);
        const uint8_t *scales = p + 4;
        const uint8_t *qs = p + 16;
        float *out = dst + b * 256;
        int is = 0;
        for (int g = 0; g < 4; g++) {
            uint8_t sc1, m1, sc2, m2;
            get_scale_min_k4(is + 0, scales, &sc1, &m1);
            get_scale_min_k4(is + 1, scales, &sc2, &m2);
            float d1 = d * (float)sc1, min1 = dmin * (float)m1;
            float d2 = d * (float)sc2, min2 = dmin * (float)m2;
            const uint8_t *q = qs + g * 32;
            float *og = out + g * 64;
            for (int l = 0; l < 32; l++) {
                og[l]      = d1 * (float)(q[l] & 0x0Fu) - min1;
                og[l + 32] = d2 * (float)(q[l] >> 4)    - min2;
            }
            is += 2;
        }
        p += 144;
    }
}

void gzla_dequant_q5_k_row(const void *src, float *dst, uint32_t K) {
    const uint8_t *p = (const uint8_t *)src;
    uint32_t nb = K / 256;
    for (uint32_t b = 0; b < nb; b++) {
        uint16_t dh, dmh;
        memcpy(&dh, p, 2); memcpy(&dmh, p + 2, 2);
        float d = gzla_fp16_to_f32(dh);
        float dmin = gzla_fp16_to_f32(dmh);
        const uint8_t *scales = p + 4;
        const uint8_t *qh = p + 16;
        const uint8_t *qs = p + 48;
        float *out = dst + b * 256;
        int is = 0;
        uint8_t u1 = 1u, u2 = 2u;
        for (int g = 0; g < 4; g++) {
            uint8_t sc1, m1, sc2, m2;
            get_scale_min_k4(is + 0, scales, &sc1, &m1);
            get_scale_min_k4(is + 1, scales, &sc2, &m2);
            float d1 = d * (float)sc1, min1 = dmin * (float)m1;
            float d2 = d * (float)sc2, min2 = dmin * (float)m2;
            const uint8_t *q = qs + g * 32;
            float *og = out + g * 64;
            for (int l = 0; l < 32; l++) {
                int v1 = (q[l] & 0x0Fu) + ((qh[l] & u1) ? 16 : 0);
                int v2 = (q[l] >> 4)    + ((qh[l] & u2) ? 16 : 0);
                og[l]      = d1 * (float)v1 - min1;
                og[l + 32] = d2 * (float)v2 - min2;
            }
            is += 2;
            u1 <<= 2;
            u2 <<= 2;
        }
        p += 176;
    }
}

void gzla_dequant_q6_k_row(const void *src, float *dst, uint32_t K) {
    const uint8_t *p = (const uint8_t *)src;
    uint32_t nb = K / 256;
    for (uint32_t b = 0; b < nb; b++) {
        const uint8_t *ql = p;
        const uint8_t *qh = p + 128;
        const int8_t  *sc = (const int8_t *)(p + 192);
        uint16_t dh; memcpy(&dh, p + 208, 2);
        float d = gzla_fp16_to_f32(dh);
        float *out = dst + b * 256;
        for (int n = 0; n < 2; n++) {
            const uint8_t *qlp = ql + n * 64;
            const uint8_t *qhp = qh + n * 32;
            const int8_t  *scp = sc + n * 8;
            float *y = out + n * 128;
            for (int l = 0; l < 32; l++) {
                int is = l / 16;
                int q1 = (int)((qlp[l]      & 0xFu) | (((qhp[l] >> 0) & 3u) << 4)) - 32;
                int q2 = (int)((qlp[l + 32] & 0xFu) | (((qhp[l] >> 2) & 3u) << 4)) - 32;
                int q3 = (int)((qlp[l]      >> 4)   | (((qhp[l] >> 4) & 3u) << 4)) - 32;
                int q4 = (int)((qlp[l + 32] >> 4)   | (((qhp[l] >> 6) & 3u) << 4)) - 32;
                y[l +  0] = d * (float)scp[is + 0] * (float)q1;
                y[l + 32] = d * (float)scp[is + 2] * (float)q2;
                y[l + 64] = d * (float)scp[is + 4] * (float)q3;
                y[l + 96] = d * (float)scp[is + 6] * (float)q4;
            }
        }
        p += 210;
    }
}

static const int8_t kvalues_iq4nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

void gzla_dequant_iq4_nl_row(const void *src, float *dst, uint32_t K) {
    const uint8_t *p = (const uint8_t *)src;
    uint32_t nb = K / 32;
    for (uint32_t b = 0; b < nb; b++) {
        uint16_t dh; memcpy(&dh, p, 2);
        float d = gzla_fp16_to_f32(dh);
        const uint8_t *qs = p + 2;
        float *out = dst + b * 32;
        for (int i = 0; i < 16; i++) {
            out[i]      = d * (float)kvalues_iq4nl[qs[i] & 0x0Fu];
            out[i + 16] = d * (float)kvalues_iq4nl[qs[i] >> 4];
        }
        p += 18;
    }
}

int gzla_dequant_row(uint32_t type, const void *src, float *dst, uint32_t K) {
    if (!src || !dst || !gzla_gguf_row_bytes(type, K)) return -1;
    switch (type) {
        case GGML_TYPE_F32:    memcpy(dst, src, (size_t)K * sizeof(float)); return 0;
        case GGML_TYPE_F16:    gzla_dequant_f16((const uint16_t *)src, dst, K); return 0;
        case GGML_TYPE_BF16:   gzla_dequant_bf16((const uint16_t *)src, dst, K); return 0;
        case GGML_TYPE_Q4_0:   gzla_dequant_q4_0_row(src, dst, K); return 0;
        case GGML_TYPE_Q4_1:   gzla_dequant_q4_1_row(src, dst, K); return 0;
        case GGML_TYPE_Q5_0:   dequant_q5_0_row(src, dst, K); return 0;
        case GGML_TYPE_Q5_1:   gzla_dequant_q5_1_row(src, dst, K); return 0;
        case GGML_TYPE_Q8_0:   gzla_dequant_q8_0_row(src, dst, K); return 0;
        case GGML_TYPE_Q4_K:   gzla_dequant_q4_k_row(src, dst, K); return 0;
        case GGML_TYPE_Q5_K:   gzla_dequant_q5_k_row(src, dst, K); return 0;
        case GGML_TYPE_Q6_K:   gzla_dequant_q6_k_row(src, dst, K); return 0;
        case GGML_TYPE_IQ4_NL: gzla_dequant_iq4_nl_row(src, dst, K); return 0;
        default: return -1;
    }
}

static uint32_t lanes_for_k(uint32_t K) {
    if (K && K % 1024 == 0) return 32;
    if (K == 512)  return 16;
    if (K == 256)  return 8;
    return 0;
}

size_t gzla_repack_q4_0_bytes(uint64_t n_rows, uint32_t K) {
    /* 20 bytes per 32 weights = 4B float scale + 16B packed nibbles */
    size_t stride = (size_t)(K / 32) * 20u;
    return lanes_for_k(K) && n_rows <= SIZE_MAX / stride ? n_rows * stride : 0;
}

typedef struct {
    const uint8_t *sbase;
    uint8_t       *dst;
    uint64_t       r0, r1;
    uint32_t       L, n_sb;
    size_t         src_row_bytes, sb_bytes, dst_row_bytes;
} repack_job_t;

static void *repack_q4_0_worker(void *arg) {
    const repack_job_t *j = (const repack_job_t *)arg;
    for (uint64_t r = j->r0; r < j->r1; r++) {
        const uint8_t *srow = j->sbase + r * j->src_row_bytes;
        uint8_t *drow = j->dst + r * j->dst_row_bytes;
        for (uint32_t sb = 0; sb < j->n_sb; sb++) {
            float   *scales = (float *)(drow + (size_t)sb * j->sb_bytes);
            uint8_t *quants = (uint8_t *)(scales + j->L);
            for (uint32_t l = 0; l < j->L; l++) {
                const uint8_t *blk = srow + (size_t)(sb * j->L + l) * 18u;
                uint16_t dh; memcpy(&dh, blk, 2);
                scales[l] = gzla_fp16_to_f32(dh);
                const uint8_t *qs = blk + 2;
                int8_t vals[32];
                for (int i = 0; i < 16; i++) {
                    vals[i]      = (int8_t)((int)(qs[i] & 0x0Fu) - 8);
                    vals[i + 16] = (int8_t)((int)(qs[i] >> 4)    - 8);
                }
                uint8_t *ql = quants + (size_t)l * 16u;
                for (int p = 0; p < 16; p++) {
                    ql[p] = (uint8_t)((vals[2 * p] & 0x0Fu) | ((vals[2 * p + 1] & 0x0Fu) << 4));
                }
            }
        }
    }
    return NULL;
}

void gzla_repack_q4_0_to_g32(const void *src, uint8_t *dst, uint64_t n_rows, uint32_t K) {
    uint32_t L = lanes_for_k(K);
    if (!gzla_repack_q4_0_bytes(n_rows, K)) return;
    uint32_t n_sb = K / (L * 32u);
    size_t src_row_bytes = (size_t)(K / 32u) * 18u;
    size_t sb_bytes = (size_t)L * 20u;
    size_t dst_row_bytes = (size_t)n_sb * sb_bytes;
    int nt = (n_rows >= 4096) ? 16 : 1;
    if (nt == 1) {
        repack_job_t j = { (const uint8_t *)src, dst, 0, n_rows, L, n_sb, src_row_bytes, sb_bytes, dst_row_bytes };
        repack_q4_0_worker(&j);
        return;
    }
    pthread_t th[16];
    bool started[16];
    repack_job_t jobs[16];
    for (int t = 0; t < nt; t++) {
        jobs[t] = (repack_job_t){
            (const uint8_t *)src, dst,
            (n_rows * (uint64_t)t) / (uint64_t)nt,
            (n_rows * (uint64_t)(t + 1)) / (uint64_t)nt,
            L, n_sb, src_row_bytes, sb_bytes, dst_row_bytes
        };
        started[t] = pthread_create(&th[t], NULL, repack_q4_0_worker, &jobs[t]) == 0;
        if (!started[t]) repack_q4_0_worker(&jobs[t]);
    }
    for (int t = 0; t < nt; t++) {
        /* Unjoined workers may still reference the stack and mapped weights. */
        if (started[t] && pthread_join(th[t], NULL)) abort();
    }
}

size_t gzla_repack_q4_1_bytes(uint64_t n_rows, uint32_t K) {
    /* 24 bytes per 32 weights = 4B float scale + 4B float min + 16B packed unsigned nibbles */
    size_t stride = (size_t)(K / 32) * 24u;
    return lanes_for_k(K) && n_rows <= SIZE_MAX / stride ? n_rows * stride : 0;
}

static void *repack_q4_1_worker(void *arg) {
    const repack_job_t *j = (const repack_job_t *)arg;
    for (uint64_t r = j->r0; r < j->r1; r++) {
        const uint8_t *srow = j->sbase + r * j->src_row_bytes;
        uint8_t *drow = j->dst + r * j->dst_row_bytes;
        for (uint32_t sb = 0; sb < j->n_sb; sb++) {
            float   *scales = (float *)(drow + (size_t)sb * j->sb_bytes);
            float   *mins   = scales + j->L;
            uint8_t *quants = (uint8_t *)(mins + j->L);
            for (uint32_t l = 0; l < j->L; l++) {
                const uint8_t *blk = srow + (size_t)(sb * j->L + l) * 20u;
                uint16_t dh, mh;
                memcpy(&dh, blk, 2); memcpy(&mh, blk + 2, 2);
                scales[l] = gzla_fp16_to_f32(dh);
                mins[l]   = gzla_fp16_to_f32(mh);
                const uint8_t *qs = blk + 4;
                uint8_t vals[32];
                for (int i = 0; i < 16; i++) {
                    vals[i]      = (uint8_t)(qs[i] & 0x0Fu);
                    vals[i + 16] = (uint8_t)(qs[i] >> 4);
                }
                uint8_t *ql = quants + (size_t)l * 16u;
                for (int p = 0; p < 16; p++) {
                    ql[p] = (uint8_t)((vals[2 * p] & 0x0Fu) | ((vals[2 * p + 1] & 0x0Fu) << 4));
                }
            }
        }
    }
    return NULL;
}

void gzla_repack_q4_1_to_g32a(const void *src, uint8_t *dst, uint64_t n_rows, uint32_t K) {
    uint32_t L = lanes_for_k(K);
    if (!gzla_repack_q4_1_bytes(n_rows, K)) return;
    uint32_t n_sb = K / (L * 32u);
    size_t src_row_bytes = (size_t)(K / 32u) * 20u;
    size_t sb_bytes = (size_t)L * 24u;
    size_t dst_row_bytes = (size_t)n_sb * sb_bytes;
    int nt = (n_rows >= 4096) ? 16 : 1;
    if (nt == 1) {
        repack_job_t j = { (const uint8_t *)src, dst, 0, n_rows, L, n_sb, src_row_bytes, sb_bytes, dst_row_bytes };
        repack_q4_1_worker(&j);
        return;
    }
    pthread_t th[16];
    bool started[16];
    repack_job_t jobs[16];
    for (int t = 0; t < nt; t++) {
        jobs[t] = (repack_job_t){
            (const uint8_t *)src, dst,
            (n_rows * (uint64_t)t) / (uint64_t)nt,
            (n_rows * (uint64_t)(t + 1)) / (uint64_t)nt,
            L, n_sb, src_row_bytes, sb_bytes, dst_row_bytes
        };
        started[t] = pthread_create(&th[t], NULL, repack_q4_1_worker, &jobs[t]) == 0;
        if (!started[t]) repack_q4_1_worker(&jobs[t]);
    }
    for (int t = 0; t < nt; t++) {
        /* Unjoined workers may still reference the stack and mapped weights. */
        if (started[t] && pthread_join(th[t], NULL)) abort();
    }
}

/* GPT-2 byte-level BPE unicode -> raw byte table */
static int gpt2_cp_to_byte(uint32_t cp) {
    if ((cp >= 33 && cp <= 126) || (cp >= 161 && cp <= 172) || (cp >= 174 && cp <= 255)) {
        return (int)cp;
    }
    /* Bytes 0..32, 127..160, 173 map sequentially to U+0100..U+0143 */
    if (cp >= 256 && cp <= 323) {
        int idx = (int)(cp - 256);
        int cur = 0;
        for (int b = 0; b < 256; b++) {
            bool direct = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174);
            if (!direct) {
                if (cur == idx) return b;
                cur++;
            }
        }
    }
    return -1;
}

size_t gzla_gguf_decode_token(const gzla_gguf_t *g, int32_t tok, char *out, size_t cap) {
    if (tok < 0 || (uint32_t)tok >= g->n_vocab || !out || cap <= g->vocab_lens[tok])
        return SIZE_MAX;
    const uint8_t *s = (const uint8_t *)g->vocab_tokens[tok];
    uint32_t len = g->vocab_lens[tok];
    size_t oi = 0;
    for (uint32_t i = 0; i < len; ) {
        uint32_t cp = 0;
        uint32_t adv = 1;
        if (s[i] < 0x80) {
            cp = s[i]; adv = 1;
        } else if ((s[i] & 0xE0) == 0xC0 && i + 1 < len) {
            cp = ((uint32_t)(s[i] & 0x1F) << 6) | (s[i + 1] & 0x3F); adv = 2;
        } else if ((s[i] & 0xF0) == 0xE0 && i + 2 < len) {
            cp = ((uint32_t)(s[i] & 0x0F) << 12) | ((uint32_t)(s[i + 1] & 0x3F) << 6) | (s[i + 2] & 0x3F); adv = 3;
        } else if ((s[i] & 0xF8) == 0xF0 && i + 3 < len) {
            cp = ((uint32_t)(s[i] & 0x07) << 18) | ((uint32_t)(s[i + 1] & 0x3F) << 12) |
                 ((uint32_t)(s[i + 2] & 0x3F) << 6) | (s[i + 3] & 0x3F); adv = 4;
        } else {
            out[oi++] = (char)s[i++]; continue;
        }
        int b = gpt2_cp_to_byte(cp);
        if (b >= 0) {
            out[oi++] = (char)(uint8_t)b;
        } else {
            for (uint32_t k = 0; k < adv; k++) out[oi++] = (char)s[i + k];
        }
        i += adv;
    }
    out[oi] = '\0';
    return oi;
}

static void byte_to_gpt2_utf8(uint8_t b, char *buf, size_t *len) {
    uint32_t cp;
    bool direct = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174);
    if (direct) {
        cp = b;
    } else {
        uint32_t idx = 0;
        for (int x = 0; x < b; x++) {
            bool d = (x >= 33 && x <= 126) || (x >= 161 && x <= 172) || (x >= 174 && x <= 255);
            if (!d) idx++;
        }
        cp = 256u + idx;
    }
    if (cp < 0x80) {
        buf[0] = (char)cp; *len = 1;
    } else {
        buf[0] = (char)(0xC0u | (cp >> 6));
        buf[1] = (char)(0x80u | (cp & 0x3Fu));
        *len = 2;
    }
}

static int32_t tok_ht_lookup(const gzla_gguf_t *g, const char *s, uint32_t len, uint64_t h) {
    uint32_t slot = (uint32_t)h & g->tok_ht_mask;
    while (g->tok_ht_ids[slot] >= 0) {
        int32_t id = g->tok_ht_ids[slot];
        if (g->vocab_lens[id] == len && memcmp(g->vocab_tokens[id], s, len) == 0) return id;
        slot = (slot + 1u) & g->tok_ht_mask;
    }
    return -1;
}

/* Qwen control strings are ASCII in both raw and GPT-2 byte-encoded text.
 * Locate them BEFORE longest-match: e.g. the ordinary ".<" token would eat
 * the start of "<|im_end|>" after a sentence. Only reserve known vocab IDs. */
static int32_t next_control(const gzla_gguf_t *g, const char *enc, size_t len, size_t *pos) {
    static const char *const controls[] = {
        "<|im_start|>", "<|im_end|>", "<|endoftext|>", "<think>", "</think>"
    };
    for (const char *p = strchr(enc + *pos, '<'); p; p = strchr(p + 1, '<')) {
        for (size_t i = 0; i < sizeof(controls) / sizeof(controls[0]); i++) {
            if (strncmp(p, controls[i], strlen(controls[i])) != 0) continue;
            int32_t id = gzla_gguf_find_token(g, controls[i]);
            if (id < 0) continue;
            *pos = (size_t)(p - enc);
            return id;
        }
    }
    *pos = len;
    return -1;
}

int gzla_gguf_encode_simple(const gzla_gguf_t *g, const char *text, int32_t *out, int max_toks) {
    /* Convert input text to GPT-2 byte-encoded UTF-8 string, then O(N) hash-table longest-match */
    if (!*text) return 0;
    if (max_toks <= 0) return -ENOSPC;
    size_t tlen = strlen(text);
    if (tlen > (SIZE_MAX - 4) / 2) return 0;
    char *enc = (char *)malloc(tlen * 2 + 4);
    if (!enc) return 0;
    size_t elen = 0;
    for (size_t i = 0; i < tlen; i++) {
        size_t n = 0;
        byte_to_gpt2_utf8((uint8_t)text[i], enc + elen, &n);
        elen += n;
    }
    enc[elen] = '\0';
    int ntok = 0;
    size_t pos = 0;
    size_t boundary = 0;
    int32_t control = next_control(g, enc, elen, &boundary);
    uint32_t max_l = g->max_tok_len ? g->max_tok_len : 128u;
    while (pos < elen && ntok < max_toks) {
        if (pos == boundary) {
            out[ntok++] = control;
            pos += g->vocab_lens[control];
            boundary = pos;
            control = next_control(g, enc, elen, &boundary);
            continue;
        }
        int32_t best_id = -1;
        uint32_t best_len = 0;
        if (g->tok_ht_ids) {
            uint32_t lim = (boundary - pos < max_l) ? (uint32_t)(boundary - pos) : max_l;
            uint64_t h = 14695981039346656037ULL;
            for (uint32_t l = 1; l <= lim; l++) {
                h ^= (uint8_t)enc[pos + l - 1];
                h *= 1099511628211ULL;
                int32_t id = tok_ht_lookup(g, enc + pos, l, h);
                if (id >= 0) { best_id = id; best_len = l; }
            }
        } else {
            for (uint32_t id = 0; id < g->n_vocab; id++) {
                uint32_t vl = g->vocab_lens[id];
                if (vl > best_len && pos + vl <= boundary &&
                    memcmp(enc + pos, g->vocab_tokens[id], vl) == 0) {
                    best_len = vl;
                    best_id = (int32_t)id;
                }
            }
        }
        if (best_id < 0) { free(enc); return 0; }
        out[ntok++] = best_id;
        pos += best_len;
    }
    free(enc);
    return pos == elen ? ntok : -ENOSPC;
}

int32_t gzla_gguf_find_token(const gzla_gguf_t *g, const char *piece) {
    size_t len = strlen(piece);
    if (g->tok_ht_ids && len > 0) {
        uint64_t h = 14695981039346656037ULL;
        for (size_t i = 0; i < len; i++) { h ^= (uint8_t)piece[i]; h *= 1099511628211ULL; }
        return tok_ht_lookup(g, piece, (uint32_t)len, h);
    }
    for (uint32_t id = 0; id < g->n_vocab; id++) {
        if (g->vocab_lens[id] == len && memcmp(g->vocab_tokens[id], piece, len) == 0) {
            return (int32_t)id;
        }
    }
    return -1;
}
