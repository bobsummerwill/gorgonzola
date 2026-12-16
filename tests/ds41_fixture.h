#ifndef GORGONZOLA_DS41_FIXTURE_H
#define GORGONZOLA_DS41_FIXTURE_H

/*
 * Synthetic split GGUF writer for host tests: a tiny but structurally
 * complete DeepSeek-V4.1 (deepseek41) model that exercises every weight type,
 * raw/CSA/HCA attention, the lightning indexer with candidate blocks, Engram
 * and the MoE with shared expert. Shard 3 holds only per_layer_token_embd so
 * a rank-1 copy can drop it.
 */

#include <stddef.h>
#include <stdint.h>

/* GGUF builder */
typedef struct fx_gguf fx_gguf_t;
fx_gguf_t *fx_new(void);
void fx_free(fx_gguf_t *b);
void fx_kv_str(fx_gguf_t *b, const char *k, const char *v);
void fx_kv_u32(fx_gguf_t *b, const char *k, uint32_t v);
void fx_kv_i32(fx_gguf_t *b, const char *k, int32_t v);
void fx_kv_f32(fx_gguf_t *b, const char *k, float v);
void fx_kv_bool(fx_gguf_t *b, const char *k, int v);
void fx_kv_arr_u32(fx_gguf_t *b, const char *k, const uint32_t *v, size_t n);
void fx_kv_arr_i32(fx_gguf_t *b, const char *k, const int32_t *v, size_t n);
void fx_kv_arr_u64(fx_gguf_t *b, const char *k, const uint64_t *v, size_t n);
void fx_kv_arr_f32(fx_gguf_t *b, const char *k, const float *v, size_t n);
void fx_kv_arr_str(fx_gguf_t *b, const char *k, const char *const *v, size_t n);
/* data is copied; shard is 0-based */
void fx_tensor(fx_gguf_t *b, const char *name, uint32_t type, uint64_t ne0, uint64_t ne1, uint64_t ne2,
               const void *data, size_t bytes, uint32_t shard);
/* Writes <stem>-0000i-of-0000n.gguf (or <stem>.gguf when n_shards == 1). */
int fx_write(const fx_gguf_t *b, const char *stem, uint32_t n_shards);

/* Deterministic RNG */
uint64_t fx_rand(uint64_t *s);
float    fx_uniform(uint64_t *s, float lo, float hi);
/* Random blocks of a GGML type with finite, modest scales. */
void     fx_random_blocks(uint64_t *s, uint32_t type, void *dst, uint64_t n_elems, float scale);

/* Tiny DeepSeek-V4.1 geometry */
enum {
    FX_D = 256, FX_L = 6, FX_H = 4, FX_HD = 64, FX_ROT = 16, FX_QLORA = 64, FX_OG = 2, FX_OLORA = 32,
    FX_SWA = 8, FX_E = 8, FX_TOPK = 2, FX_F = 512, FX_VOCAB = 64, FX_IDX_H = 2, FX_IDX_D = 32,
    FX_IDX_TOPK = 3, FX_NGRAM = 4, FX_NGRAM_HEADS = 2, FX_PLE_DIM = 256
};

/* Writes the model under dir; path receives the shard-1 file name. */
int fx_write_ds41(const char *dir, uint64_t seed, char *path, size_t cap);

#endif
