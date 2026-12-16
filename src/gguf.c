#define _GNU_SOURCE
#include "gguf.h"

#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#define PCRE2_CODE_UNIT_WIDTH 8
#include <pcre2.h>

#define GGUF_MAGIC 0x46554747u /* "GGUF" */

typedef struct {
    const uint8_t *base;
    size_t         size;
    size_t         pos;
} cursor_t;

/* A metadata entry: raw key bytes and a view of [type][value]. */
typedef struct gzla_metadata {
    const char    *key;
    size_t         key_len;
    uint32_t       type;
    const uint8_t *value;
    size_t         value_len;
} metadata_t;

static bool rd_bytes(cursor_t *c, void *dst, size_t n) {
    if (n > c->size - c->pos) return false;
    memcpy(dst, c->base + c->pos, n);
    c->pos += n;
    return true;
}
static bool rd_u32(cursor_t *c, uint32_t *v) { return rd_bytes(c, v, 4); }
static bool rd_u64(cursor_t *c, uint64_t *v) { return rd_bytes(c, v, 8); }

static bool rd_str_view(cursor_t *c, const char **ptr, uint64_t *len) {
    if (!rd_u64(c, len) || *len > c->size - c->pos) return false;
    *ptr = (const char *)(c->base + c->pos);
    c->pos += *len;
    return true;
}

static size_t scalar_size(uint32_t t) {
    switch (t) {
        case GGUF_TYPE_UINT8: case GGUF_TYPE_INT8: case GGUF_TYPE_BOOL: return 1;
        case GGUF_TYPE_UINT16: case GGUF_TYPE_INT16: return 2;
        case GGUF_TYPE_UINT32: case GGUF_TYPE_INT32: case GGUF_TYPE_FLOAT32: return 4;
        case GGUF_TYPE_UINT64: case GGUF_TYPE_INT64: case GGUF_TYPE_FLOAT64: return 8;
        default: return 0;
    }
}

static bool skip_val(cursor_t *c, uint32_t t) {
    if (t == GGUF_TYPE_STRING) {
        const char *s;
        uint64_t l;
        return rd_str_view(c, &s, &l);
    }
    if (t == GGUF_TYPE_ARRAY) {
        uint32_t at;
        uint64_t n;
        if (!rd_u32(c, &at) || !rd_u64(c, &n)) return false;
        if (at == GGUF_TYPE_STRING) {
            for (uint64_t i = 0; i < n; i++) if (!skip_val(c, at)) return false;
            return true;
        }
        size_t sz = scalar_size(at);
        if (!sz || n > (c->size - c->pos) / sz) return false;
        c->pos += (size_t)n * sz;
        return true;
    }
    size_t sz = scalar_size(t);
    if (!sz || sz > c->size - c->pos) return false;
    c->pos += sz;
    return true;
}

/* Decode one scalar integer of GGUF type t at p. */
static bool int_at(uint32_t t, const uint8_t *p, int64_t *out) {
    switch (t) {
        case GGUF_TYPE_UINT8:  *out = p[0]; return true;
        case GGUF_TYPE_INT8:   *out = (int8_t)p[0]; return true;
        case GGUF_TYPE_BOOL:   *out = p[0] != 0; return true;
        case GGUF_TYPE_UINT16: { uint16_t v; memcpy(&v, p, 2); *out = v; return true; }
        case GGUF_TYPE_INT16:  { int16_t v; memcpy(&v, p, 2); *out = v; return true; }
        case GGUF_TYPE_UINT32: { uint32_t v; memcpy(&v, p, 4); *out = v; return true; }
        case GGUF_TYPE_INT32:  { int32_t v; memcpy(&v, p, 4); *out = v; return true; }
        case GGUF_TYPE_UINT64: { uint64_t v; memcpy(&v, p, 8); if (v > INT64_MAX) return false; *out = (int64_t)v; return true; }
        case GGUF_TYPE_INT64:  { int64_t v; memcpy(&v, p, 8); *out = v; return true; }
        default: return false;
    }
}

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

static const metadata_t *lookup(const gzla_gguf_t *g, const char *key) {
    const metadata_t *m = key ? metadata_slot(g, key, strlen(key)) : NULL;
    return m && m->key ? m : NULL;
}

bool gzla_gguf_has_key(const gzla_gguf_t *g, const char *key) { return lookup(g, key) != NULL; }

bool gzla_gguf_get_i64(const gzla_gguf_t *g, const char *key, int64_t *out) {
    const metadata_t *m = lookup(g, key);
    return m && m->type != GGUF_TYPE_BOOL && int_at(m->type, m->value, out);
}

bool gzla_gguf_get_u64(const gzla_gguf_t *g, const char *key, uint64_t *out) {
    int64_t v;
    if (!gzla_gguf_get_i64(g, key, &v) || v < 0) return false;
    *out = (uint64_t)v;
    return true;
}

bool gzla_gguf_get_bool(const gzla_gguf_t *g, const char *key, bool *out) {
    const metadata_t *m = lookup(g, key);
    if (!m) return false;
    int64_t v;
    if (!int_at(m->type, m->value, &v)) return false;
    *out = v != 0;
    return true;
}

bool gzla_gguf_get_f32(const gzla_gguf_t *g, const char *key, float *out) {
    const metadata_t *m = lookup(g, key);
    if (!m) return false;
    if (m->type == GGUF_TYPE_FLOAT32) { memcpy(out, m->value, 4); return true; }
    if (m->type == GGUF_TYPE_FLOAT64) { double d; memcpy(&d, m->value, 8); *out = (float)d; return true; }
    int64_t v;
    if (m->type == GGUF_TYPE_BOOL || !int_at(m->type, m->value, &v)) return false;
    *out = (float)v;
    return true;
}

bool gzla_gguf_get_str(const gzla_gguf_t *g, const char *key, const char **s, size_t *len) {
    const metadata_t *m = lookup(g, key);
    if (!m || m->type != GGUF_TYPE_STRING) return false;
    uint64_t l;
    memcpy(&l, m->value, 8);
    *s = (const char *)m->value + 8;
    *len = (size_t)l;
    return true;
}

bool gzla_gguf_get_arr(const gzla_gguf_t *g, const char *key, gzla_gguf_array_t *arr) {
    const metadata_t *m = lookup(g, key);
    if (!m || m->type != GGUF_TYPE_ARRAY) return false;
    memcpy(&arr->elem_type, m->value, 4);
    memcpy(&arr->count, m->value + 4, 8);
    arr->data = m->value + 12;
    arr->bytes = m->value_len - 12;
    return true;
}

bool gzla_gguf_arr_i64(const gzla_gguf_array_t *arr, uint64_t i, int64_t *out) {
    size_t sz = scalar_size(arr->elem_type);
    if (!sz || arr->elem_type == GGUF_TYPE_FLOAT32 || arr->elem_type == GGUF_TYPE_FLOAT64 ||
        i >= arr->count) return false;
    return int_at(arr->elem_type, arr->data + (size_t)i * sz, out);
}

bool gzla_gguf_arr_f32(const gzla_gguf_array_t *arr, uint64_t i, float *out) {
    if (i >= arr->count) return false;
    if (arr->elem_type == GGUF_TYPE_FLOAT32) { memcpy(out, arr->data + 4 * i, 4); return true; }
    if (arr->elem_type == GGUF_TYPE_FLOAT64) { double d; memcpy(&d, arr->data + 8 * i, 8); *out = (float)d; return true; }
    int64_t v;
    if (!gzla_gguf_arr_i64(arr, i, &v)) return false;
    *out = (float)v;
    return true;
}

const char *gzla_gguf_find_key(const gzla_gguf_t *g, const char *name, char *buf, size_t cap) {
    int n = snprintf(buf, cap, "%s.%s", g->arch, name);
    if (n > 0 && (size_t)n < cap && lookup(g, buf)) return buf;
    size_t nl = strlen(name);
    for (size_t i = 0; i < g->metadata_cap; ++i) {
        const metadata_t *m = &g->metadata[i];
        if (!m->key || m->key_len <= nl + 1 || m->key_len >= cap) continue;
        if (m->key[m->key_len - nl - 1] == '.' && !memcmp(m->key + m->key_len - nl, name, nl)) {
            memcpy(buf, m->key, m->key_len);
            buf[m->key_len] = 0;
            return buf;
        }
    }
    return NULL;
}

/* ---------------------------------------------------------------------- */

static uint64_t fnv1a(const void *p, size_t n) {
    const uint8_t *s = p;
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < n; ++i) { h ^= s[i]; h *= 1099511628211ULL; }
    return h;
}

typedef struct { uint64_t start, end; } interval_t;

static int compare_intervals(const void *lhs, const void *rhs) {
    const interval_t *a = lhs, *b = rhs;
    return (a->start > b->start) - (a->start < b->start);
}

static int read_tensors(gzla_gguf_t *g, cursor_t *c, uint64_t count, uint32_t shard) {
    uint32_t align = g->alignment;
    if (align < 4 || (align & (align - 1)) || count > UINT32_MAX - g->n_tensors ||
        count > (c->size - c->pos) / 33u) return -1;
    if (!count) {
        if (!shard) g->data_start = c->pos;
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
        size_t elements = 1;
        for (uint32_t d = 0; d < t->ndims; ++d) {
            if (!rd_u64(c, &t->ne[d]) || !t->ne[d] || t->ne[d] > UINT32_MAX ||
                __builtin_mul_overflow(elements, t->ne[d], &elements)) return -1;
        }
        for (uint32_t d = t->ndims; d < 4; ++d) t->ne[d] = 1;
        if (!rd_u32(c, &t->type) || !rd_u64(c, &t->offset) || t->offset % align) return -1;
        size_t row = gq_row_bytes(t->type, t->ne[0]);
        if (!row || __builtin_mul_overflow(row, elements / t->ne[0], &t->nbytes)) {
            fprintf(stderr, "[gguf] unsupported type or block size: %s type=%u (%s)\n",
                    t->name, t->type, gq_type_name(t->type));
            return -1;
        }
        t->shard = shard;
        g->n_tensors++;
    }
    if (c->pos > SIZE_MAX - (align - 1u)) return -1;
    size_t start = (c->pos + align - 1u) & ~((size_t)align - 1u);
    if (start > c->size) return -1;
    if (!shard) g->data_start = start;
    interval_t *iv = calloc(count, sizeof(*iv));
    if (!iv) return -1;
    for (uint32_t i = first; i < end; ++i) {
        gzla_gguf_tensor_t *t = &all[i];
        if (t->offset > c->size - start || t->nbytes > c->size - start - t->offset) { free(iv); return -1; }
        t->data = c->base + start + t->offset;
        iv[i - first] = (interval_t){ t->offset, t->offset + t->nbytes };
    }
    qsort(iv, count, sizeof(*iv), compare_intervals);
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

static int build_tensor_index(gzla_gguf_t *g) {
    uint32_t cap = 64;
    while (cap < 2u * g->n_tensors) cap <<= 1;
    g->tensor_ht = malloc((size_t)cap * sizeof(*g->tensor_ht));
    if (!g->tensor_ht) return -1;
    memset(g->tensor_ht, 0xff, (size_t)cap * sizeof(*g->tensor_ht));
    g->tensor_ht_mask = cap - 1;
    for (uint32_t i = 0; i < g->n_tensors; ++i) {
        const char *name = g->tensors[i].name;
        uint32_t slot = (uint32_t)fnv1a(name, strlen(name)) & g->tensor_ht_mask;
        while (g->tensor_ht[slot] != UINT32_MAX) {
            if (!strcmp(g->tensors[g->tensor_ht[slot]].name, name)) {
                fprintf(stderr, "[gguf] duplicate tensor %s\n", name);
                return -1;
            }
            slot = (slot + 1) & g->tensor_ht_mask;
        }
        g->tensor_ht[slot] = i;
    }
    return 0;
}

const gzla_gguf_tensor_t *gzla_gguf_find(const gzla_gguf_t *g, const char *name) {
    if (!g->tensor_ht) {
        for (uint32_t i = 0; i < g->n_tensors; i++)
            if (!strcmp(g->tensors[i].name, name)) return &g->tensors[i];
        return NULL;
    }
    uint32_t slot = (uint32_t)fnv1a(name, strlen(name)) & g->tensor_ht_mask;
    while (g->tensor_ht[slot] != UINT32_MAX) {
        const gzla_gguf_tensor_t *t = &g->tensors[g->tensor_ht[slot]];
        if (!strcmp(t->name, name)) return t;
        slot = (slot + 1) & g->tensor_ht_mask;
    }
    return NULL;
}

static bool key_eq(const char *k, uint64_t kl, const char *lit) {
    size_t ll = strlen(lit);
    return kl == ll && memcmp(k, lit, ll) == 0;
}

/* Split fields of a shard header (all shards), full metadata for the primary. */
typedef struct { uint32_t split_no, split_count, fields; uint64_t tensors_count; uint32_t alignment; } split_info_t;

static int read_metadata(gzla_gguf_t *g, cursor_t *c, uint64_t n_kv, split_info_t *si, bool primary) {
    if (n_kv > (c->size - c->pos) / 13) return -1;
    if (primary && n_kv) {
        g->metadata_cap = 2 * n_kv + 1;
        g->metadata = calloc(g->metadata_cap, sizeof(metadata_t));
        if (!g->metadata) return -1;
    }
    for (uint64_t i = 0; i < n_kv; i++) {
        const char *k;
        uint64_t kl;
        uint32_t vt;
        if (!rd_str_view(c, &k, &kl) || !kl || memchr(k, 0, kl) || !rd_u32(c, &vt)) return -1;
        const uint8_t *value = c->base + c->pos;
        if (!skip_val(c, vt)) return -1;
        int64_t iv = -1;
        bool is_int = int_at(vt, value, &iv);
        if (key_eq(k, kl, "split.no")) {
            if (!is_int || iv < 0 || iv > UINT16_MAX) return -1;
            si->split_no = (uint32_t)iv;
            si->fields |= 1;
        } else if (key_eq(k, kl, "split.count")) {
            if (!is_int || iv < 0 || iv > UINT16_MAX) return -1;
            si->split_count = (uint32_t)iv;
            si->fields |= 2;
        } else if (key_eq(k, kl, "split.tensors.count")) {
            if (!is_int || iv < 0 || iv > UINT32_MAX) return -1;
            si->tensors_count = (uint64_t)iv;
            si->fields |= 4;
        } else if (key_eq(k, kl, "general.alignment")) {
            if (!is_int || iv < 1 || iv > UINT32_MAX) return -1;
            si->alignment = (uint32_t)iv;
        }
        if (!primary) continue;
        metadata_t *m = metadata_slot(g, k, kl);
        if (m->key) return -1; /* duplicate key */
        *m = (metadata_t){ .key = k, .key_len = kl, .type = vt, .value = value,
                           .value_len = (size_t)(c->base + c->pos - value) };
        g->n_metadata++;
    }
    if (si->fields && (si->fields != 7 || !si->split_count || si->split_count > GZLA_GGUF_MAX_SHARDS))
        return -1;
    return 0;
}

static int map_file(const char *path, int *fd_out, void **base, size_t *size) {
    int fd = open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) return -errno;
    struct stat st;
    if (fstat(fd, &st) < 0 || st.st_size < 24) { close(fd); return -EINVAL; }
    void *p = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (p == MAP_FAILED) { int e = -errno; close(fd); return e; }
    *fd_out = fd;
    *base = p;
    *size = (size_t)st.st_size;
    return 0;
}

static int read_header(cursor_t *c, uint32_t *ver, uint64_t *n_tensors, uint64_t *n_kv) {
    uint32_t magic;
    if (!rd_u32(c, &magic) || magic != GGUF_MAGIC || !rd_u32(c, ver) || *ver < 2 || *ver > 3 ||
        !rd_u64(c, n_tensors) || !rd_u64(c, n_kv)) return -1;
    return 0;
}

static int load_shard(gzla_gguf_t *g, uint32_t si, const char *path, uint32_t version, bool allow_missing) {
    int rc = map_file(path, &g->shard_fds[si], &g->shard_bases[si], &g->shard_sizes[si]);
    if (rc == -ENOENT && allow_missing) {
        g->shard_missing[si] = true;
        g->n_missing++;
        fprintf(stderr, "[gguf] shard %u not present (%s): its tensors are unavailable on this node\n",
                si + 1, path);
        return 0;
    }
    if (rc) {
        fprintf(stderr, "[gguf] cannot map %s: %s\n", path, strerror(-rc));
        return -1;
    }
    cursor_t c = { g->shard_bases[si], g->shard_sizes[si], 0 };
    uint32_t ver;
    uint64_t n_tensors, n_kv;
    split_info_t info = { .alignment = 32 };
    if (read_header(&c, &ver, &n_tensors, &n_kv) || ver != version ||
        read_metadata(g, &c, n_kv, &info, false) || info.split_no != si ||
        info.split_count != g->split_count || info.tensors_count != g->split_tensors_count ||
        info.alignment != g->alignment || n_tensors > g->split_tensors_count - g->n_tensors) {
        fprintf(stderr, "[gguf] invalid or inconsistent shard header: %s\n", path);
        return -1;
    }
    return read_tensors(g, &c, n_tensors, si);
}

static int load_bpe(gzla_gguf_t *g);
static void free_bpe(struct gzla_bpe *bpe);

static int load_vocab(gzla_gguf_t *g) {
    int64_t v;
    g->bos_token_id = gzla_gguf_get_i64(g, "tokenizer.ggml.bos_token_id", &v) && v >= 0 && v <= INT32_MAX ? (int32_t)v : -1;
    g->eos_token_id = gzla_gguf_get_i64(g, "tokenizer.ggml.eos_token_id", &v) && v >= 0 && v <= INT32_MAX ? (int32_t)v : -1;
    gzla_gguf_array_t arr;
    if (!gzla_gguf_get_arr(g, "tokenizer.ggml.tokens", &arr)) return 0;
    if (arr.elem_type != GGUF_TYPE_STRING || !arr.count || arr.count > (1u << 24)) return -1;
    g->n_vocab = (uint32_t)arr.count;
    g->vocab_tokens = calloc(arr.count, sizeof(*g->vocab_tokens));
    g->vocab_lens = calloc(arr.count, sizeof(*g->vocab_lens));
    g->vocab_types = calloc(arr.count, sizeof(*g->vocab_types));
    if (!g->vocab_tokens || !g->vocab_lens || !g->vocab_types) return -1;
    cursor_t c = { arr.data, arr.bytes, 0 };
    for (uint32_t j = 0; j < g->n_vocab; j++) {
        const char *s;
        uint64_t sl;
        if (!rd_str_view(&c, &s, &sl) || sl > INT32_MAX) return -1;
        g->vocab_tokens[j] = s;
        g->vocab_lens[j] = (uint32_t)sl;
        g->vocab_types[j] = 1;
    }
    gzla_gguf_array_t types;
    if (gzla_gguf_get_arr(g, "tokenizer.ggml.token_type", &types)) {
        if (types.count != g->n_vocab) return -1;
        for (uint32_t j = 0; j < g->n_vocab; j++) {
            int64_t t;
            if (!gzla_gguf_arr_i64(&types, j, &t)) return -1;
            g->vocab_types[j] = (int32_t)t;
        }
    }
    if ((g->bos_token_id >= 0 && (uint32_t)g->bos_token_id >= g->n_vocab) ||
        (g->eos_token_id >= 0 && (uint32_t)g->eos_token_id >= g->n_vocab)) return -1;

    uint32_t cap = 1024u;
    while (cap < g->n_vocab * 2u) cap <<= 1;
    g->tok_ht_ids = malloc((size_t)cap * sizeof(int32_t));
    if (!g->tok_ht_ids) return -1;
    g->tok_ht_mask = cap - 1u;
    memset(g->tok_ht_ids, 0xFF, (size_t)cap * sizeof(int32_t));
    for (uint32_t id = 0; id < g->n_vocab; id++) {
        uint32_t vl = g->vocab_lens[id];
        if (!vl) continue;
        if (vl > g->max_tok_len) g->max_tok_len = vl;
        uint32_t slot = (uint32_t)fnv1a(g->vocab_tokens[id], vl) & g->tok_ht_mask;
        while (g->tok_ht_ids[slot] >= 0) {
            int32_t eid = g->tok_ht_ids[slot];
            if (g->vocab_lens[eid] == vl && !memcmp(g->vocab_tokens[eid], g->vocab_tokens[id], vl)) break;
            slot = (slot + 1u) & g->tok_ht_mask;
        }
        if (g->tok_ht_ids[slot] < 0) g->tok_ht_ids[slot] = (int32_t)id;
    }
    /* Control (3) and user-defined (4) tokens, longest first, for verbatim matching. */
    for (uint32_t id = 0; id < g->n_vocab; id++)
        if ((g->vocab_types[id] == 3 || g->vocab_types[id] == 4) && g->vocab_lens[id]) g->n_specials++;
    if (g->n_specials) {
        g->specials = malloc(g->n_specials * sizeof(*g->specials));
        if (!g->specials) return -1;
        uint32_t n = 0;
        for (uint32_t id = 0; id < g->n_vocab; id++)
            if (gzla_gguf_is_special(g, id) && g->vocab_lens[id]) {
                g->specials[n++] = (int32_t)id;
                g->special_prefix[(uint8_t)g->vocab_tokens[id][0]] = true;
            }
        for (uint32_t i = 1; i < n; i++) { /* insertion sort by length desc, id asc */
            int32_t x = g->specials[i];
            uint32_t j = i;
            while (j > 0 && g->vocab_lens[g->specials[j - 1]] < g->vocab_lens[x]) {
                g->specials[j] = g->specials[j - 1];
                --j;
            }
            g->specials[j] = x;
        }
    }
    return load_bpe(g);
}

int gzla_gguf_open_ex(const char *path, gzla_gguf_t *g, bool allow_missing) {
    memset(g, 0, sizeof(*g));
    for (int i = 0; i < GZLA_GGUF_MAX_SHARDS; i++) g->shard_fds[i] = -1;
    g->alignment = 32;
    int rc = map_file(path, &g->shard_fds[0], &g->shard_bases[0], &g->shard_sizes[0]);
    if (rc) {
        fprintf(stderr, "[gguf] cannot open %s: %s\n", path, strerror(-rc));
        return -1;
    }
    g->n_shards = 1;
    cursor_t c = { g->shard_bases[0], g->shard_sizes[0], 0 };
    uint32_t ver;
    uint64_t n_tensors, n_kv;
    split_info_t info = { .alignment = 32 };
    if (read_header(&c, &ver, &n_tensors, &n_kv) || read_metadata(g, &c, n_kv, &info, true) ||
        info.split_no) {
        fprintf(stderr, "[gguf] invalid header or metadata: %s\n", path);
        goto fail;
    }
    g->alignment = info.alignment;
    g->split_count = info.fields ? info.split_count : 0;
    g->split_tensors_count = info.tensors_count;
    if (g->split_count && n_tensors > g->split_tensors_count) goto fail;
    const char *arch;
    size_t arch_len;
    if (gzla_gguf_get_str(g, "general.architecture", &arch, &arch_len)) {
        if (!arch_len || arch_len >= sizeof(g->arch) || memchr(arch, 0, arch_len)) goto fail;
        memcpy(g->arch, arch, arch_len);
    }
    if (read_tensors(g, &c, n_tensors, 0)) goto fail;
    if (g->split_count > 1) {
        char suffix[32];
        snprintf(suffix, sizeof(suffix), "-00001-of-%05u.gguf", g->split_count);
        size_t len = strlen(path), sl = strlen(suffix);
        if (len < sl || len >= 1024 || strcmp(path + len - sl, suffix)) {
            fprintf(stderr, "[gguf] split GGUF path must end with %s\n", suffix);
            goto fail;
        }
        for (uint32_t s = 1; s < g->split_count; s++) {
            char spath[1100];
            snprintf(spath, sizeof(spath), "%.*s-%05u-of-%05u.gguf", (int)(len - sl), path, s + 1, g->split_count);
            g->n_shards = s + 1;
            if (load_shard(g, s, spath, ver, allow_missing)) goto fail;
        }
    }
    if (g->split_count && !g->n_missing && g->n_tensors != g->split_tensors_count) goto fail;
    if (build_tensor_index(g) || load_vocab(g)) goto fail;
    return 0;
fail:
    gzla_gguf_close(g);
    return -1;
}

int gzla_gguf_open(const char *path, gzla_gguf_t *g) { return gzla_gguf_open_ex(path, g, false); }

void gzla_gguf_close(gzla_gguf_t *g) {
    if (!g) return;
    free(g->metadata);
    free(g->tensors);
    free(g->tensor_ht);
    free(g->vocab_tokens);
    free(g->vocab_lens);
    free(g->vocab_types);
    free(g->tok_ht_ids);
    free(g->specials);
    free_bpe(g->bpe);
    for (uint32_t i = 0; i < GZLA_GGUF_MAX_SHARDS; i++) {
        if (g->shard_bases[i]) munmap(g->shard_bases[i], g->shard_sizes[i]);
        if (g->shard_fds[i] >= 0) close(g->shard_fds[i]);
    }
    memset(g, 0, sizeof(*g));
    for (int i = 0; i < GZLA_GGUF_MAX_SHARDS; i++) g->shard_fds[i] = -1;
}

/* ---------------------------------------------------------------------- */
/* GPT-2 byte-level BPE tokenizer helpers                                  */

static bool gpt2_direct(uint32_t b) { return (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255); }

static int gpt2_cp_to_byte(uint32_t cp) {
    if (cp < 256 && gpt2_direct(cp)) return (int)cp;
    if (cp >= 256 && cp <= 323) {
        uint32_t idx = cp - 256, cur = 0;
        for (uint32_t b = 0; b < 256; b++) {
            if (gpt2_direct(b)) continue;
            if (cur++ == idx) return (int)b;
        }
    }
    return -1;
}

bool gzla_gguf_is_special(const gzla_gguf_t *g, int32_t tok) {
    return tok >= 0 && (uint32_t)tok < g->n_vocab && g->vocab_types &&
           (g->vocab_types[tok] == 3 || g->vocab_types[tok] == 4);
}

size_t gzla_gguf_decode_token(const gzla_gguf_t *g, int32_t tok, char *out, size_t cap) {
    if (tok < 0 || (uint32_t)tok >= g->n_vocab || !out || cap <= g->vocab_lens[tok]) return SIZE_MAX;
    const uint8_t *s = (const uint8_t *)g->vocab_tokens[tok];
    uint32_t len = g->vocab_lens[tok];
    if (gzla_gguf_is_special(g, tok)) { /* stored verbatim */
        memcpy(out, s, len);
        out[len] = 0;
        return len;
    }
    size_t oi = 0;
    for (uint32_t i = 0; i < len;) {
        uint32_t cp, adv;
        if (s[i] < 0x80) { cp = s[i]; adv = 1; }
        else if ((s[i] & 0xE0) == 0xC0 && i + 1 < len) { cp = ((uint32_t)(s[i] & 0x1F) << 6) | (s[i + 1] & 0x3F); adv = 2; }
        else if ((s[i] & 0xF0) == 0xE0 && i + 2 < len) {
            cp = ((uint32_t)(s[i] & 0x0F) << 12) | ((uint32_t)(s[i + 1] & 0x3F) << 6) | (s[i + 2] & 0x3F); adv = 3;
        } else if ((s[i] & 0xF8) == 0xF0 && i + 3 < len) {
            cp = ((uint32_t)(s[i] & 0x07) << 18) | ((uint32_t)(s[i + 1] & 0x3F) << 12) |
                 ((uint32_t)(s[i + 2] & 0x3F) << 6) | (s[i + 3] & 0x3F); adv = 4;
        } else { out[oi++] = (char)s[i++]; continue; }
        int b = gpt2_cp_to_byte(cp);
        if (b >= 0) out[oi++] = (char)(uint8_t)b;
        else for (uint32_t k = 0; k < adv; k++) out[oi++] = (char)s[i + k];
        i += adv;
    }
    out[oi] = 0;
    return oi;
}

static size_t byte_to_gpt2_utf8(uint8_t b, char *buf) {
    uint32_t cp = b;
    if (!gpt2_direct(b)) {
        uint32_t idx = 0;
        for (uint32_t x = 0; x < b; x++) idx += !gpt2_direct(x);
        cp = 256u + idx;
    }
    if (cp < 0x80) { buf[0] = (char)cp; return 1; }
    buf[0] = (char)(0xC0u | (cp >> 6));
    buf[1] = (char)(0x80u | (cp & 0x3Fu));
    return 2;
}

static int32_t tok_lookup(const gzla_gguf_t *g, const char *s, uint32_t len) {
    if (!g->tok_ht_ids || !len) return -1;
    uint32_t slot = (uint32_t)fnv1a(s, len) & g->tok_ht_mask;
    while (g->tok_ht_ids[slot] >= 0) {
        int32_t id = g->tok_ht_ids[slot];
        if (g->vocab_lens[id] == len && !memcmp(g->vocab_tokens[id], s, len)) return id;
        slot = (slot + 1u) & g->tok_ht_mask;
    }
    return -1;
}

int32_t gzla_gguf_find_token(const gzla_gguf_t *g, const char *piece) {
    return tok_lookup(g, piece, (uint32_t)strlen(piece));
}

int gzla_gguf_prompt_tokens(const gzla_gguf_t *g, const char *arg, int32_t *out, int cap) {
    if (!arg || !out) return -EINVAL;
    if (!strncmp(arg, "@file:", 6)) {
        FILE *fp = fopen(arg + 6, "rb");
        if (!fp) return -errno;
        long len;
        if (fseek(fp, 0, SEEK_END) || (len = ftell(fp)) < 0 || fseek(fp, 0, SEEK_SET)) {
            fclose(fp);
            return -EIO;
        }
        char *text = malloc((size_t)len + 1);
        if (!text) { fclose(fp); return -ENOMEM; }
        size_t got = fread(text, 1, (size_t)len, fp);
        fclose(fp);
        text[got] = 0;
        int rc;
        if (got != (size_t)len) rc = -EIO;
        else if (memchr(text, 0, got)) rc = -EINVAL;
        else rc = gzla_gguf_encode(g, text, out, cap);
        free(text);
        return rc;
    }
    if (*arg != '@') return gzla_gguf_encode(g, arg, out, cap);
    const char *ids = arg + 1;
    int n = 0;
    for (;;) {
        if (n >= cap) return -ENOSPC;
        char *end;
        long v = strtol(ids, &end, 10);
        if (end == ids || v < 0 || v >= (long)g->n_vocab || (*end && *end != ',')) return -EINVAL;
        out[n++] = (int32_t)v;
        if (!*end) return n;
        ids = end + 1;
    }
}

/* joyai-llm pre-tokenization, in order. Each regex isolates both matches
 * and intervening text before the next pass (llama-vocab.cpp). */
static const char *const pre_patterns[] = {
    "\\p{N}{1,3}",
    "[一-龥぀-ゟ゠-ヿ]+",
    "[!\"#$%&'()*+,\\-./:;<=>?@\\[\\\\\\]^_`{|}~][A-Za-z]+|[^\r\n\\p{L}\\p{P}\\p{S}]?[\\p{L}\\p{M}]+| ?[\\p{P}\\p{S}]+[\r\n]*|\\s*[\r\n]+|\\s+(?!\\S)|\\s+",
};
enum { PRE_STEPS = sizeof(pre_patterns) / sizeof(*pre_patterns) };

typedef struct {
    int32_t left, right, merged;
    uint32_t rank;
} merge_t;

struct gzla_bpe {
    int32_t byte[256];
    pcre2_code *pre[PRE_STEPS];
    merge_t *pairs;
    uint32_t mask;
};

static void free_bpe(struct gzla_bpe *bpe) {
    if (!bpe) return;
    for (unsigned i = 0; i < PRE_STEPS; ++i) pcre2_code_free(bpe->pre[i]);
    free(bpe->pairs);
    free(bpe);
}

static merge_t *merge_slot(const struct gzla_bpe *b, int32_t left, int32_t right) {
    uint32_t pos = ((uint32_t)left * 2654435761u ^ (uint32_t)right * 2246822519u) & b->mask;
    while (b->pairs[pos].rank && (b->pairs[pos].left != left || b->pairs[pos].right != right))
        pos = (pos + 1) & b->mask;
    return &b->pairs[pos];
}

static int load_bpe(gzla_gguf_t *g) {
    gzla_gguf_array_t arr;
    if (!gzla_gguf_has_key(g, "tokenizer.ggml.merges")) return 0;
    if (!gzla_gguf_get_arr(g, "tokenizer.ggml.merges", &arr) || arr.elem_type != GGUF_TYPE_STRING ||
        !arr.count || arr.count > (1u << 24)) return -1;
    const char *pre;
    size_t len;
    if (gzla_gguf_get_str(g, "tokenizer.ggml.pre", &pre, &len) &&
        !key_eq(pre, len, "joyai-llm") && !key_eq(pre, len, "deepseek-v3")) return -1;
    struct gzla_bpe *b = g->bpe = calloc(1, sizeof(*b));
    if (!b) return -1;
    for (unsigned i = 0; i < PRE_STEPS; ++i) {
        int err;
        size_t off;
        b->pre[i] = pcre2_compile((PCRE2_SPTR)pre_patterns[i], PCRE2_ZERO_TERMINATED,
                                  PCRE2_UTF | PCRE2_UCP, &err, &off, NULL);
        if (!b->pre[i]) return -1;
    }
    for (unsigned i = 0; i < 256; ++i) {
        char s[2];
        uint32_t n = (uint32_t)byte_to_gpt2_utf8((uint8_t)i, s);
        b->byte[i] = tok_lookup(g, s, n);
    }
    uint32_t cap = 2;
    while (cap < 2 * arr.count) cap *= 2;
    b->mask = cap - 1;
    b->pairs = calloc(cap, sizeof(*b->pairs));
    if (!b->pairs) return -1;
    cursor_t c = {arr.data, arr.bytes, 0};
    char *joined = malloc(g->max_tok_len);
    if (!joined) return -1;
    for (uint32_t rank = 1; rank <= arr.count; ++rank) {
        const char *s;
        uint64_t n;
        if (!rd_str_view(&c, &s, &n) || n < 3 || n - 1 > g->max_tok_len) goto bad;
        const char *sep = memchr(s, ' ', n);
        if (!sep) goto bad;
        uint32_t l = (uint32_t)(sep - s), r = (uint32_t)n - 1 - l;
        int32_t left = tok_lookup(g, s, l), right = tok_lookup(g, sep + 1, r);
        memcpy(joined, s, l);
        memcpy(joined + l, sep + 1, r);
        int32_t id = tok_lookup(g, joined, l + r);
        if (left < 0 || right < 0 || id < 0 || gzla_gguf_is_special(g, id)) goto bad;
        merge_t *m = merge_slot(b, left, right);
        if (!m->rank) *m = (merge_t){left, right, id, rank};
    }
    free(joined);
    return 0;
bad:
    free(joined);
    return -1;
}

/* Linked symbols and a min-heap ordered by merge rank, then byte position.
 * Each merge adds at most two candidates. Stale pairs are discarded on pop. */
typedef struct { int32_t id, prev, next; } symbol_t;

static void offer(const struct gzla_bpe *b, const symbol_t *s, int32_t i, uint64_t *heap, size_t *n) {
    if (i < 0 || s[i].next < 0) return;
    uint32_t rank = merge_slot(b, s[i].id, s[s[i].next].id)->rank;
    if (!rank) return;
    uint64_t key = (uint64_t)rank << 32 | (uint32_t)i;
    size_t j = ++*n;
    while (j > 1 && heap[j / 2] > key) {
        heap[j] = heap[j / 2];
        j /= 2;
    }
    heap[j] = key;
}

static int bpe_piece(const struct gzla_bpe *b, const uint8_t *text, size_t len, int32_t *out, int cap) {
    symbol_t local[64], *s = len <= 64 ? local : malloc(len * sizeof(*s));
    uint64_t small[3 * 64], *heap = len <= 64 ? small : malloc(3 * len * sizeof(*heap));
    int rc = -ENOMEM;
    if (!s || !heap) goto done;
    size_t n = 0;
    rc = -EINVAL;
    for (int32_t i = 0; i < (int32_t)len; ++i) {
        int32_t id = b->byte[text[i]];
        if (id < 0) goto done;
        s[i] = (symbol_t){id, i - 1, i + 1 < (int32_t)len ? i + 1 : -1};
        offer(b, s, i - 1, heap, &n);
    }
    while (n) {
        uint64_t key = heap[1], tail = heap[n--];
        size_t j = 1;
        while (2 * j <= n) {
            size_t k = 2 * j;
            if (k < n && heap[k + 1] < heap[k]) ++k;
            if (heap[k] >= tail) break;
            heap[j] = heap[k];
            j = k;
        }
        heap[j] = tail;
        int32_t i = (int32_t)key, r = s[i].next;
        if (r < 0) continue;
        const merge_t *m = merge_slot(b, s[i].id, s[r].id);
        if (m->rank != key >> 32) continue;
        s[i].id = m->merged;
        s[i].next = s[r].next;
        if (s[i].next >= 0) s[s[i].next].prev = i;
        s[r].next = -1;
        offer(b, s, s[i].prev, heap, &n);
        offer(b, s, i, heap, &n);
    }
    rc = 0;
    for (int32_t i = 0; i >= 0; i = s[i].next) {
        if (rc >= cap) { rc = -ENOSPC; break; }
        out[rc++] = s[i].id;
    }
done:
    if (s != local) free(s);
    if (heap != small) free(heap);
    return rc;
}

static int bpe_split(const struct gzla_bpe *b, pcre2_match_data *md, unsigned step,
                     const uint8_t *p, size_t len, int32_t *out, int cap) {
    if (step == PRE_STEPS) return bpe_piece(b, p, len, out, cap);
    int count = 0;
    for (size_t pos = 0; pos < len;) {
        int rc = pcre2_match(b->pre[step], p, len, pos, step || pos ? PCRE2_NO_UTF_CHECK : 0, md, NULL);
        if (rc < 0 && rc != PCRE2_ERROR_NOMATCH) return -EINVAL;
        const size_t *match = pcre2_get_ovector_pointer(md);
        size_t end[] = {rc < 0 ? len : match[0], rc < 0 ? len : match[1]};
        for (int i = 0; i < 2; ++i) {
            if (end[i] == pos) continue;
            int n = bpe_split(b, md, step + 1, p + pos, end[i] - pos, out + count, cap - count);
            if (n < 0) return n;
            count += n;
            pos = end[i];
        }
    }
    return count;
}

/* Longest special token matching text at p, or -1. */
static int32_t match_special(const gzla_gguf_t *g, const char *p, size_t avail) {
    for (uint32_t i = 0; i < g->n_specials; i++) {
        int32_t id = g->specials[i];
        uint32_t l = g->vocab_lens[id];
        if (l <= avail && !memcmp(p, g->vocab_tokens[id], l)) return id;
    }
    return -1;
}

int gzla_gguf_encode_text(const gzla_gguf_t *g, const char *text, size_t tlen, int32_t *out, int max_toks) {
    if (!tlen) return 0;
    if (max_toks <= 0) return -ENOSPC;
    if (!text || !out || tlen > INT32_MAX) return -EINVAL;
    if (g->bpe) {
        pcre2_match_data *md = pcre2_match_data_create(1, NULL);
        if (!md) return -ENOMEM;
        int rc = bpe_split(g->bpe, md, 0, (const uint8_t *)text, tlen, out, max_toks);
        pcre2_match_data_free(md);
        return rc;
    }
    /* Small vocabulary-only fixtures have no BPE metadata. */
    int ntok = 0;
    char *enc = malloc(tlen * 2 + 4);
    if (!enc) return -ENOMEM;
    size_t elen = 0;
    for (size_t i = 0; i < tlen; i++) elen += byte_to_gpt2_utf8((uint8_t)text[i], enc + elen);
    uint32_t max_l = g->max_tok_len ? g->max_tok_len : 128u;
    size_t pos = 0;
    while (pos < elen) {
        if (ntok >= max_toks) { free(enc); return -ENOSPC; }
        int32_t best = -1;
        uint32_t best_len = 0, lim = elen - pos < max_l ? (uint32_t)(elen - pos) : max_l;
        for (uint32_t l = 1; l <= lim; l++) {
            int32_t id = tok_lookup(g, enc + pos, l);
            if (id >= 0 && !gzla_gguf_is_special(g, id)) { best = id; best_len = l; }
        }
        if (best < 0) { free(enc); return -EINVAL; }
        out[ntok++] = best;
        pos += best_len;
    }
    free(enc);
    return ntok;
}

int gzla_gguf_encode(const gzla_gguf_t *g, const char *text, int32_t *out, int max_toks) {
    if (!text || !*text || !g->n_vocab || !out) return 0;
    if (max_toks <= 0) return -ENOSPC;
    size_t len = strlen(text), seg = 0, i = 0;
    int ntok = 0;
    while (i < len) {
        int32_t sp = g->special_prefix[(uint8_t)text[i]] ? match_special(g, text + i, len - i) : -1;
        if (sp < 0) { ++i; continue; }
        int n = gzla_gguf_encode_text(g, text + seg, i - seg, out + ntok, max_toks - ntok);
        if (n < 0) return n == -ENOSPC ? -ENOSPC : 0;
        ntok += n;
        if (ntok >= max_toks) return -ENOSPC;
        out[ntok++] = sp;
        i += g->vocab_lens[sp];
        seg = i;
    }
    int n = gzla_gguf_encode_text(g, text + seg, len - seg, out + ntok, max_toks - ntok);
    return n < 0 ? (n == -ENOSPC ? -ENOSPC : 0) : ntok + n;
}
