#define _GNU_SOURCE
#include "ds41_fixture.h"

#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "gguf.h"
#include "quant.h"

/* ---- byte buffer ------------------------------------------------------------ */

typedef struct { uint8_t *p; size_t n, cap; } buf_t;

static void put(buf_t *b, const void *d, size_t n) {
    if (b->n + n > b->cap) {
        size_t cap = b->cap ? b->cap : 256;
        while (cap < b->n + n) cap *= 2;
        uint8_t *p = realloc(b->p, cap);
        if (!p) abort();
        b->p = p;
        b->cap = cap;
    }
    if (n) memcpy(b->p + b->n, d, n);
    b->n += n;
}
static void put_u32(buf_t *b, uint32_t v) { put(b, &v, 4); }
static void put_u64(buf_t *b, uint64_t v) { put(b, &v, 8); }
static void put_str(buf_t *b, const char *s) { put_u64(b, strlen(s)); put(b, s, strlen(s)); }

typedef struct {
    char name[128];
    uint32_t type, shard;
    uint64_t ne[3];
    uint8_t *data;
    size_t bytes;
} fx_tensor_t;

struct fx_gguf {
    buf_t kv;
    uint64_t n_kv;
    fx_tensor_t *t;
    size_t n_t, cap_t;
};

fx_gguf_t *fx_new(void) { return calloc(1, sizeof(fx_gguf_t)); }

void fx_free(fx_gguf_t *b) {
    if (!b) return;
    for (size_t i = 0; i < b->n_t; ++i) free(b->t[i].data);
    free(b->t);
    free(b->kv.p);
    free(b);
}

static void kv_head(fx_gguf_t *b, const char *k, uint32_t type) {
    put_str(&b->kv, k);
    put_u32(&b->kv, type);
    b->n_kv++;
}
void fx_kv_str(fx_gguf_t *b, const char *k, const char *v) { kv_head(b, k, GGUF_TYPE_STRING); put_str(&b->kv, v); }
void fx_kv_u32(fx_gguf_t *b, const char *k, uint32_t v) { kv_head(b, k, GGUF_TYPE_UINT32); put_u32(&b->kv, v); }
void fx_kv_i32(fx_gguf_t *b, const char *k, int32_t v) { kv_head(b, k, GGUF_TYPE_INT32); put(&b->kv, &v, 4); }
void fx_kv_f32(fx_gguf_t *b, const char *k, float v) { kv_head(b, k, GGUF_TYPE_FLOAT32); put(&b->kv, &v, 4); }
void fx_kv_bool(fx_gguf_t *b, const char *k, int v) {
    uint8_t x = v != 0;
    kv_head(b, k, GGUF_TYPE_BOOL);
    put(&b->kv, &x, 1);
}
static void arr_head(fx_gguf_t *b, const char *k, uint32_t et, size_t n) {
    kv_head(b, k, GGUF_TYPE_ARRAY);
    put_u32(&b->kv, et);
    put_u64(&b->kv, n);
}
void fx_kv_arr_u32(fx_gguf_t *b, const char *k, const uint32_t *v, size_t n) {
    arr_head(b, k, GGUF_TYPE_UINT32, n);
    put(&b->kv, v, 4 * n);
}
void fx_kv_arr_i32(fx_gguf_t *b, const char *k, const int32_t *v, size_t n) {
    arr_head(b, k, GGUF_TYPE_INT32, n);
    put(&b->kv, v, 4 * n);
}
void fx_kv_arr_u64(fx_gguf_t *b, const char *k, const uint64_t *v, size_t n) {
    arr_head(b, k, GGUF_TYPE_UINT64, n);
    put(&b->kv, v, 8 * n);
}
void fx_kv_arr_f32(fx_gguf_t *b, const char *k, const float *v, size_t n) {
    arr_head(b, k, GGUF_TYPE_FLOAT32, n);
    put(&b->kv, v, 4 * n);
}
void fx_kv_arr_str(fx_gguf_t *b, const char *k, const char *const *v, size_t n) {
    arr_head(b, k, GGUF_TYPE_STRING, n);
    for (size_t i = 0; i < n; ++i) put_str(&b->kv, v[i]);
}

void fx_tensor(fx_gguf_t *b, const char *name, uint32_t type, uint64_t ne0, uint64_t ne1, uint64_t ne2,
               const void *data, size_t bytes, uint32_t shard) {
    if (b->n_t == b->cap_t) {
        b->cap_t = b->cap_t ? 2 * b->cap_t : 64;
        b->t = realloc(b->t, b->cap_t * sizeof(*b->t));
        if (!b->t) abort();
    }
    fx_tensor_t *t = &b->t[b->n_t++];
    memset(t, 0, sizeof(*t));
    snprintf(t->name, sizeof(t->name), "%s", name);
    t->type = type;
    t->shard = shard;
    t->ne[0] = ne0;
    t->ne[1] = ne1;
    t->ne[2] = ne2;
    t->bytes = bytes;
    t->data = malloc(bytes ? bytes : 1);
    if (!t->data) abort();
    memcpy(t->data, data, bytes);
}

int fx_write(const fx_gguf_t *b, const char *stem, uint32_t n_shards) {
    for (uint32_t s = 0; s < n_shards; ++s) {
        char path[1152];
        int pn = n_shards == 1
            ? snprintf(path, sizeof(path), "%s.gguf", stem)
            : snprintf(path, sizeof(path), "%s-%05u-of-%05u.gguf", stem, s + 1, n_shards);
        if (pn < 0 || (size_t)pn >= sizeof(path)) return -ENAMETOOLONG;
        buf_t out = {0}, kv = {0};
        uint64_t n_kv = 0, n_t = 0;
        if (s == 0) {
            put(&kv, b->kv.p, b->kv.n);
            n_kv = b->n_kv;
        }
        if (n_shards > 1) {
            uint16_t no = (uint16_t)s, cnt = (uint16_t)n_shards;
            int32_t total = (int32_t)b->n_t;
            put_str(&kv, "split.no"); put_u32(&kv, GGUF_TYPE_UINT16); put(&kv, &no, 2);
            put_str(&kv, "split.count"); put_u32(&kv, GGUF_TYPE_UINT16); put(&kv, &cnt, 2);
            put_str(&kv, "split.tensors.count"); put_u32(&kv, GGUF_TYPE_INT32); put(&kv, &total, 4);
            n_kv += 3;
        }
        for (size_t i = 0; i < b->n_t; ++i) n_t += b->t[i].shard == s;
        put_u32(&out, 0x46554747u);
        put_u32(&out, 3);
        put_u64(&out, n_t);
        put_u64(&out, n_kv);
        put(&out, kv.p, kv.n);
        uint64_t off = 0;
        for (size_t i = 0; i < b->n_t; ++i) {
            const fx_tensor_t *t = &b->t[i];
            if (t->shard != s) continue;
            uint32_t nd = t->ne[2] > 1 ? 3 : t->ne[1] > 1 ? 2 : 1;
            put_str(&out, t->name);
            put_u32(&out, nd);
            for (uint32_t d = 0; d < nd; ++d) put_u64(&out, t->ne[d]);
            put_u32(&out, t->type);
            put_u64(&out, off);
            off += (t->bytes + 31) & ~(uint64_t)31;
        }
        static const uint8_t zero[32];
        put(&out, zero, (32 - out.n % 32) % 32);
        for (size_t i = 0; i < b->n_t; ++i) {
            const fx_tensor_t *t = &b->t[i];
            if (t->shard != s) continue;
            put(&out, t->data, t->bytes);
            put(&out, zero, (32 - t->bytes % 32) % 32);
        }
        FILE *fp = fopen(path, "wb");
        int ok = fp && fwrite(out.p, 1, out.n, fp) == out.n;
        if (fp && fclose(fp)) ok = 0;
        free(out.p);
        free(kv.p);
        if (!ok) return -EIO;
    }
    return 0;
}

/* ---- random weights ---------------------------------------------------------- */

uint64_t fx_rand(uint64_t *s) {
    uint64_t x = *s;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    return *s = x;
}

float fx_uniform(uint64_t *s, float lo, float hi) {
    return lo + (hi - lo) * (float)((fx_rand(s) >> 40) * (1.0 / 16777216.0));
}

void fx_random_blocks(uint64_t *s, uint32_t type, void *dst, uint64_t n_elems, float scale) {
    gq_random_blocks(s, type, dst, n_elems, scale);
}

/* ---- tiny DeepSeek-V4.1 -------------------------------------------------------- */

static void add_w(fx_gguf_t *b, uint64_t *rng, const char *name, uint32_t type, uint64_t k, uint64_t m, uint64_t e,
                  float scale, uint32_t shard) {
    size_t bytes = gq_row_bytes(type, k) * m * e;
    void *d = malloc(bytes);
    if (!d) abort();
    fx_random_blocks(rng, type, d, k * m * e, scale);
    fx_tensor(b, name, type, k, m, e, d, bytes, shard);
    free(d);
}

static void add_f32(fx_gguf_t *b, uint64_t *rng, const char *name, uint64_t k, uint64_t m, float lo, float hi,
                    uint32_t shard) {
    float *d = malloc(k * m * sizeof(float));
    if (!d) abort();
    for (uint64_t i = 0; i < k * m; ++i) d[i] = fx_uniform(rng, lo, hi);
    fx_tensor(b, name, GQ_F32, k, m, 1, d, k * m * sizeof(float), shard);
    free(d);
}

int fx_write_ds41(const char *dir, uint64_t seed, char *path, size_t cap) {
    uint64_t rng = seed * 0x9E3779B97F4A7C15ull + 1;
    fx_gguf_t *b = fx_new();
    if (!b) return -ENOMEM;
    const char *A = "deepseek41";
    char k[160];
#define KEY(name) (snprintf(k, sizeof(k), "%s.%s", A, name), k)
    fx_kv_str(b, "general.architecture", A);
    fx_kv_str(b, "general.name", "tiny-deepseek41");
    fx_kv_u32(b, "general.alignment", 32);
    fx_kv_u32(b, KEY("block_count"), FX_L);
    fx_kv_u32(b, KEY("embedding_length"), FX_D);
    fx_kv_u32(b, KEY("context_length"), 512);
    fx_kv_u32(b, KEY("attention.head_count"), FX_H);
    fx_kv_u32(b, KEY("attention.head_count_kv"), 1);
    fx_kv_u32(b, KEY("attention.key_length"), FX_HD);
    fx_kv_u32(b, KEY("attention.value_length"), FX_HD);
    fx_kv_u32(b, KEY("attention.q_lora_rank"), FX_QLORA);
    fx_kv_u32(b, KEY("attention.output_group_count"), FX_OG);
    fx_kv_u32(b, KEY("attention.output_lora_rank"), FX_OLORA);
    fx_kv_u32(b, KEY("expert_feed_forward_length"), FX_F);
    fx_kv_u32(b, KEY("expert_count"), FX_E);
    fx_kv_u32(b, KEY("expert_shared_count"), 1);
    fx_kv_u32(b, KEY("hyper_connection.count"), 4);
    fx_kv_u32(b, KEY("hash_layer_count"), 0);
    fx_kv_str(b, KEY("rope.scaling.type"), "yarn");
    fx_kv_f32(b, KEY("attention.layer_norm_rms_epsilon"), 1e-6f);
    fx_kv_u32(b, KEY("rope.dimension_count"), FX_ROT);
    fx_kv_u32(b, KEY("attention.sliding_window"), FX_SWA);
    const uint32_t ratios[FX_L] = {0, 0, 2, 2, 1, 1}, kv_src[] = {2, 4}, idx_src[] = {2, 4, 5};
    fx_kv_arr_u32(b, KEY("attention.compress_ratios"), ratios, FX_L);
    fx_kv_arr_u32(b, KEY("attention.kv_source_layers"), kv_src, 2);
    fx_kv_arr_u32(b, KEY("attention.indexer.source_layers"), idx_src, 3);
    fx_kv_u32(b, KEY("attention.indexer.head_count"), FX_IDX_H);
    fx_kv_u32(b, KEY("attention.indexer.key_length"), FX_IDX_D);
    fx_kv_u32(b, KEY("attention.indexer.top_k"), FX_IDX_TOPK);
    fx_kv_i32(b, KEY("attention.indexer.candidate_source_layer"), 4);
    fx_kv_u32(b, KEY("attention.indexer.candidate_block_size"), 2);
    fx_kv_u32(b, KEY("attention.indexer.candidate_top_k_blocks"), 2);
    fx_kv_u32(b, KEY("expert_used_count"), FX_TOPK);
    fx_kv_u32(b, KEY("expert_gating_func"), 4);
    fx_kv_bool(b, KEY("expert_weights_norm"), 1);
    fx_kv_f32(b, KEY("expert_weights_scale"), 1.5f);
    fx_kv_f32(b, KEY("swiglu_clamp_exp"), 10.0f);
    fx_kv_u32(b, KEY("hyper_connection.sinkhorn_iterations"), 20);
    fx_kv_f32(b, KEY("hyper_connection.epsilon"), 1e-6f);
    fx_kv_f32(b, KEY("rope.freq_base"), 10000.0f);
    fx_kv_f32(b, KEY("attention.compress_rope_freq_base"), 160000.0f);
    fx_kv_f32(b, KEY("rope.scaling.factor"), 16.0f);
    fx_kv_u32(b, KEY("rope.scaling.original_context_length"), 64);
    fx_kv_f32(b, KEY("rope.scaling.yarn_beta_fast"), 32.0f);
    fx_kv_f32(b, KEY("rope.scaling.yarn_beta_slow"), 1.0f);
    /* Engram */
    const uint32_t e_layers[] = {1, 3};
    fx_kv_arr_u32(b, KEY("ple.layers"), e_layers, 2);
    fx_kv_u32(b, KEY("ple.ngram_size"), FX_NGRAM);
    fx_kv_u32(b, KEY("ple.heads_per_ngram"), FX_NGRAM_HEADS);
    fx_kv_u32(b, KEY("embedding_length_per_layer_input"), FX_PLE_DIM);
    enum { NC = (FX_NGRAM - 1) * FX_NGRAM_HEADS };
    uint64_t mult[2 * FX_NGRAM];
    for (int i = 0; i < 2 * FX_NGRAM; ++i) mult[i] = fx_rand(&rng) | 1u;
    const uint32_t primes[2 * NC] = {31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79};
    uint64_t offs[2 * NC], sizes[2 * NC], rows = 0;
    for (int i = 0; i < 2 * NC; ++i) { offs[i] = rows; rows += primes[i]; }
    fx_kv_arr_u64(b, KEY("ple.layer_multipliers"), mult, 2 * FX_NGRAM);
    for (int i = 0; i < 2 * NC; ++i) sizes[i] = primes[i];
    fx_kv_arr_u64(b, KEY("ple.head_offsets"), offs, 2 * NC);
    fx_kv_arr_u64(b, KEY("ple.head_vocab_sizes"), sizes, 2 * NC);
    int32_t map[FX_VOCAB];
    for (int t = 0; t < FX_VOCAB; ++t) map[t] = t == FX_VOCAB - 1 ? -1 : (t * 7 + 3) % 50;
    fx_kv_arr_i32(b, KEY("engram.token_map"), map, FX_VOCAB);
    fx_kv_u32(b, KEY("engram.pad_token_id"), 0);
    /* tokenizer: DeepSeek specials, letters, digits and a few merges (GPT-2 byte level) */
    const char *tok[FX_VOCAB];
    int32_t ttype[FX_VOCAB];
    static const char *specials[] = {"<｜begin▁of▁sentence｜>", "<｜end▁of▁sentence｜>", "<｜User｜>",
                                     "<｜Assistant｜>", "<think>", "</think>"};
    static char singles[64][4];
    int n = 0;
    for (int i = 0; i < 6; ++i) { tok[n] = specials[i]; ttype[n++] = i < 4 ? 3 : 4; }
    for (char ch = 'a'; ch <= 'z'; ++ch) { singles[n][0] = ch; tok[n] = singles[n]; ttype[n++] = 1; }
    for (char ch = '0'; ch <= '9'; ++ch) { singles[n][0] = ch; tok[n] = singles[n]; ttype[n++] = 1; }
    static const char *rest[] = {"Ġ", "Ċ", ".", ",", "!", "?", ":", "Ġthe", "th", "he", "Ġa", "in", "er", "an",
                                 "on", "Ġh", "Ġw", "lo", "ll", "or", "Ġi", "is"};
    for (size_t i = 0; n < FX_VOCAB && i < sizeof(rest) / sizeof(*rest); ++i) { tok[n] = rest[i]; ttype[n++] = 1; }
    while (n < FX_VOCAB) { snprintf(singles[n], 4, "Z%c", 'A' + n % 26); tok[n] = singles[n]; ttype[n++] = 1; }
    fx_kv_str(b, "tokenizer.ggml.model", "gpt2");
    fx_kv_str(b, "tokenizer.ggml.pre", "joyai-llm");
    const char *merges[] = {"t h", "h e", "Ġ a", "i n", "e r", "a n", "o n", "Ġ h", "Ġ w", "l o", "l l", "o r", "Ġ i", "i s"};
    fx_kv_arr_str(b, "tokenizer.ggml.merges", merges, sizeof(merges) / sizeof(*merges));
    fx_kv_arr_str(b, "tokenizer.ggml.tokens", tok, FX_VOCAB);
    fx_kv_arr_i32(b, "tokenizer.ggml.token_type", ttype, FX_VOCAB);
    fx_kv_u32(b, "tokenizer.ggml.bos_token_id", 0);
    fx_kv_u32(b, "tokenizer.ggml.eos_token_id", 1);
#undef KEY

    /* global tensors in shard 0 */
    add_w(b, &rng, "token_embd.weight", GQ_Q8_0, FX_D, FX_VOCAB, 1, 1.0f, 0);
    add_f32(b, &rng, "output_norm.weight", FX_D, 1, 0.8f, 1.2f, 0);
    add_w(b, &rng, "output.weight", GQ_Q6_K, FX_D, FX_VOCAB, 1, 1.0f / 16, 0);
    add_w(b, &rng, "per_layer_token_embd.weight", GQ_Q5_K, FX_PLE_DIM, rows + 5, 1, 1.0f, 2);

    static const uint32_t gate_t[] = {GQ_IQ1_S, GQ_IQ2_XXS, GQ_IQ2_S};
    static const uint32_t down_t[] = {GQ_Q2_K, GQ_IQ3_XXS, GQ_IQ2_XS, GQ_IQ2_XXS, GQ_IQ2_S, GQ_IQ3_XXS};
    const float sD = 1.0f / 16.0f; /* 1/sqrt(256) */
    for (uint32_t il = 0; il < FX_L; ++il) {
        char name[160];
#define N(s) (snprintf(name, sizeof(name), "blk.%u.%s", il, s), name)
        const uint32_t att_t = il & 1 ? GQ_Q6_K : GQ_Q8_0, sh_t = il & 1 ? GQ_Q5_K : GQ_Q8_0;
        add_f32(b, &rng, N("attn_norm.weight"), FX_D, 1, 0.8f, 1.2f, 1);
        add_f32(b, &rng, N("attn_sinks.weight"), FX_H, 1, -1.0f, 1.0f, 1);
        add_w(b, &rng, N("attn_q_a.weight"), att_t, FX_D, FX_QLORA, 1, sD, 1);
        add_f32(b, &rng, N("attn_q_a_norm.weight"), FX_QLORA, 1, 0.8f, 1.2f, 1);
        add_w(b, &rng, N("attn_q_b.weight"), GQ_Q8_0, FX_QLORA, FX_H * FX_HD, 1, 0.125f, 1);
        add_w(b, &rng, N("attn_kv.weight"), il & 1 ? GQ_Q5_K : GQ_Q6_K, FX_D, FX_HD, 1, sD, 1);
        add_f32(b, &rng, N("attn_kv_a_norm.weight"), FX_HD, 1, 0.8f, 1.2f, 1);
        add_w(b, &rng, N("attn_output_a.weight"), il & 1 ? GQ_BF16 : GQ_Q8_0, FX_H * FX_HD / FX_OG,
              FX_OG * FX_OLORA, 1, 0.088f, 1);
        add_w(b, &rng, N("attn_output_b.weight"), GQ_Q8_0, FX_OG * FX_OLORA, FX_D, 1, 0.125f, 1);
        add_f32(b, &rng, N("hc_attn_fn.weight"), 4 * FX_D, 24, -0.03f, 0.03f, 1);
        add_f32(b, &rng, N("hc_attn_base.weight"), 24, 1, -0.5f, 0.5f, 1);
        add_f32(b, &rng, N("hc_attn_scale.weight"), 3, 1, 0.5f, 1.5f, 1);
        add_f32(b, &rng, N("hc_ffn_fn.weight"), 4 * FX_D, 24, -0.03f, 0.03f, 1);
        add_f32(b, &rng, N("hc_ffn_base.weight"), 24, 1, -0.5f, 0.5f, 1);
        add_f32(b, &rng, N("hc_ffn_scale.weight"), 3, 1, 0.5f, 1.5f, 1);
        if (il == 2 || il == 4) {
            add_w(b, &rng, N("attn_compressor_kv.weight"), GQ_BF16, FX_D, FX_HD, 1, sD, 1);
            if (il == 2) add_w(b, &rng, N("attn_compressor_gate.weight"), GQ_BF16, FX_D, FX_HD, 1, sD * 4, 1);
            add_f32(b, &rng, N("attn_compressor_norm.weight"), FX_HD, 1, 0.8f, 1.2f, 1);
            add_w(b, &rng, N("indexer.attn_k.weight"), GQ_BF16, FX_HD, FX_IDX_D, 1, 0.125f, 1);
            add_f32(b, &rng, N("indexer.k_norm.weight"), FX_IDX_D, 1, 0.8f, 1.2f, 1);
        }
        if (il == 2 || il == 4 || il == 5) {
            add_w(b, &rng, N("indexer.attn_q_b.weight"), GQ_BF16, FX_QLORA, FX_IDX_H * FX_IDX_D, 1, 0.125f, 1);
            add_w(b, &rng, N("indexer.proj.weight"), GQ_BF16, FX_D, FX_IDX_H, 1, sD, 1);
        }
        if (il == 1 || il == 3) {
            add_w(b, &rng, N("engram_kv.weight"), GQ_Q6_K, NC * FX_PLE_DIM, FX_D * 5, 1, 1.0f / 39, 1);
            add_f32(b, &rng, N("engram_gate.weight"), FX_D, 4, -1.0f, 1.0f, 1);
        }
        add_f32(b, &rng, N("ffn_norm.weight"), FX_D, 1, 0.8f, 1.2f, 1);
        add_f32(b, &rng, N("ffn_gate_inp.weight"), FX_D, FX_E, -sD, sD, 1);
        add_f32(b, &rng, N("exp_probs_b.bias"), FX_E, 1, -0.1f, 0.1f, 1);
        add_w(b, &rng, N("ffn_gate_exps.weight"), gate_t[il % 3], FX_D, FX_F, FX_E, sD, 1);
        add_w(b, &rng, N("ffn_up_exps.weight"), gate_t[(il + 1) % 3], FX_D, FX_F, FX_E, sD, 1);
        add_w(b, &rng, N("ffn_down_exps.weight"), down_t[il], FX_F, FX_D, FX_E, 0.044f, 1);
        add_w(b, &rng, N("ffn_gate_shexp.weight"), sh_t, FX_D, FX_F, 1, sD, 1);
        add_w(b, &rng, N("ffn_up_shexp.weight"), sh_t, FX_D, FX_F, 1, sD, 1);
        add_w(b, &rng, N("ffn_down_shexp.weight"), sh_t, FX_F, FX_D, 1, 0.044f, 1);
#undef N
    }
    char stem[960];
    int sn = snprintf(stem, sizeof(stem), "%s/tiny-ds41", dir);
    if (sn < 0 || (size_t)sn >= sizeof(stem)) { fx_free(b); return -ENAMETOOLONG; }
    int rc = fx_write(b, stem, 3);
    fx_free(b);
    if (!rc && path) {
        int pn = snprintf(path, cap, "%s-00001-of-00003.gguf", stem);
        if (pn < 0 || (size_t)pn >= cap) return -ENAMETOOLONG;
    }
    return rc;
}
