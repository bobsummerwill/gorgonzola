#ifndef GORGONZOLA_GGUF_H
#define GORGONZOLA_GGUF_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "quant.h"

/*
 * Zero-copy GGUF v2/v3 reader (single file or split -0000N-of-0000M.gguf).
 * Every shard is mmap'd read-only; tensors point straight into the mapping.
 * Metadata is kept as typed views so model code reads what it needs.
 */

#define GZLA_GGUF_MAX_SHARDS 16

enum {
    GGUF_TYPE_UINT8 = 0, GGUF_TYPE_INT8 = 1, GGUF_TYPE_UINT16 = 2, GGUF_TYPE_INT16 = 3,
    GGUF_TYPE_UINT32 = 4, GGUF_TYPE_INT32 = 5, GGUF_TYPE_FLOAT32 = 6, GGUF_TYPE_BOOL = 7,
    GGUF_TYPE_STRING = 8, GGUF_TYPE_ARRAY = 9, GGUF_TYPE_UINT64 = 10, GGUF_TYPE_INT64 = 11,
    GGUF_TYPE_FLOAT64 = 12,
};

typedef struct {
    char        name[128];
    uint32_t    ndims;
    uint64_t    ne[4];        /* ne[0] = row length (K), ne[1] = rows, ne[2] = experts */
    uint32_t    type;         /* GQ_* (ggml type id) */
    uint32_t    shard;
    uint64_t    offset;       /* relative to the shard data section */
    const void *data;         /* direct pointer into the mmap'd shard */
    size_t      nbytes;
} gzla_gguf_tensor_t;

/* Array view: count elements of elem_type starting at data (strings: GGUF encoded). */
typedef struct {
    uint32_t       elem_type;
    uint64_t       count;
    const uint8_t *data;
    size_t         bytes;
} gzla_gguf_array_t;

typedef struct gzla_gguf {
    uint32_t              split_count;     /* 0 for a single file */
    uint32_t              n_shards;        /* shards described (opened or missing) */
    uint32_t              n_missing;
    int                   shard_fds[GZLA_GGUF_MAX_SHARDS];
    void                 *shard_bases[GZLA_GGUF_MAX_SHARDS];
    size_t                shard_sizes[GZLA_GGUF_MAX_SHARDS];
    bool                  shard_missing[GZLA_GGUF_MAX_SHARDS];
    uint64_t              data_start;      /* primary shard */
    uint32_t              alignment;
    uint64_t              split_tensors_count;

    uint32_t              n_tensors;
    gzla_gguf_tensor_t   *tensors;
    uint32_t             *tensor_ht;       /* open addressing over tensor names */
    uint32_t              tensor_ht_mask;

    struct gzla_metadata *metadata;
    size_t                metadata_cap;
    size_t                n_metadata;
    char                  arch[64];

    /* Tokenizer (views into the mapping) */
    uint32_t              n_vocab;
    const char          **vocab_tokens;
    uint32_t             *vocab_lens;
    int32_t              *vocab_types;     /* tokenizer.ggml.token_type, 1 if absent */
    int32_t              *tok_ht_ids;
    uint32_t              tok_ht_mask;
    uint32_t              max_tok_len;
    int32_t              *specials;        /* control / user-defined ids, longest first */
    uint32_t              n_specials;
    bool                  special_prefix[256];
    struct gzla_bpe      *bpe;
    int32_t               bos_token_id;
    int32_t               eos_token_id;
} gzla_gguf_t;

/* Open all shards; fail if any is missing. */
int  gzla_gguf_open(const char *path, gzla_gguf_t *g);
/* As above, but shards whose files do not exist are skipped (their tensors are
 * absent). Used by TP rank 1, which never reads per_layer_token_embd. */
int  gzla_gguf_open_ex(const char *path, gzla_gguf_t *g, bool allow_missing_shards);
void gzla_gguf_close(gzla_gguf_t *g);
const gzla_gguf_tensor_t *gzla_gguf_find(const gzla_gguf_t *g, const char *name);

/* Typed metadata access (primary shard). Integers accept any GGUF int type. */
bool gzla_gguf_has_key(const gzla_gguf_t *g, const char *key);
bool gzla_gguf_get_u64(const gzla_gguf_t *g, const char *key, uint64_t *out);
bool gzla_gguf_get_i64(const gzla_gguf_t *g, const char *key, int64_t *out);
bool gzla_gguf_get_f32(const gzla_gguf_t *g, const char *key, float *out);
bool gzla_gguf_get_bool(const gzla_gguf_t *g, const char *key, bool *out);
bool gzla_gguf_get_str(const gzla_gguf_t *g, const char *key, const char **s, size_t *len);
bool gzla_gguf_get_arr(const gzla_gguf_t *g, const char *key, gzla_gguf_array_t *arr);
/* Integer element i of a numeric array (signed values are sign-extended). */
bool gzla_gguf_arr_i64(const gzla_gguf_array_t *arr, uint64_t i, int64_t *out);
bool gzla_gguf_arr_f32(const gzla_gguf_array_t *arr, uint64_t i, float *out);
/* First metadata key equal to "<arch>.<name>", else any key ending in ".<name>". */
const char *gzla_gguf_find_key(const gzla_gguf_t *g, const char *name, char *buf, size_t cap);

/* Tokenizer helpers (GPT-2 byte-level BPE vocabularies). */
/* Reserve vocab_lens[tok]+1 bytes. Returns decoded byte count or SIZE_MAX. */
size_t  gzla_gguf_decode_token(const gzla_gguf_t *g, int32_t tok, char *out, size_t cap);
/* Special tokens (control/user-defined) are matched verbatim first; other text
 * uses the GGUF merge ranks. Returns the count, 0 for
 * empty/unencodable input, or -ENOSPC if max_toks is too small. */
int     gzla_gguf_encode(const gzla_gguf_t *g, const char *text, int32_t *out, int max_toks);
/* Literal text, including quoted control markers. Negative errno on failure. */
int     gzla_gguf_encode_text(const gzla_gguf_t *g, const char *text, size_t len, int32_t *out, int max_toks);
/* CLI prompt, @file:path, or @id,id,... without implicit truncation. */
int     gzla_gguf_prompt_tokens(const gzla_gguf_t *g, const char *arg, int32_t *out, int cap);
int32_t gzla_gguf_find_token(const gzla_gguf_t *g, const char *piece);
bool    gzla_gguf_is_special(const gzla_gguf_t *g, int32_t tok);

#endif /* GORGONZOLA_GGUF_H */
