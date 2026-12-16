#ifndef GORGONZOLA_DS41_H
#define GORGONZOLA_DS41_H

/*
 * DeepSeek-V4.1-Flash-1214 (general.architecture = deepseek41, UD-IQ2_XXS)
 * on AMD Strix Halo gfx1151 via bare-metal /dev/kfd, tensor-parallel over two
 * nodes (Intel E810 RoCEv2, see rdma.h).
 *
 *   ds41_model.c  hparams, TP shard plan, weight views, RoPE/YaRN, Engram hash
 *   ds41_cpu.c    CPU reference forward pass (oracle for tests and `verify`)
 *   ds41.c        gfx1151 engine: native-quant upload, AQL decode, TP worker
 */

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "gguf.h"
#include "hsaco.h"
#include "kfd.h"
#include "rdma.h"

#define DS41_MAX_LAYERS   64
#define DS41_MAX_ENGRAM   4
#define DS41_MAX_NGRAM    8
#define DS41_MAX_PLE_COLS 32   /* columns (hash heads) per Engram module */
#define DS41_MAX_TOPK     16   /* routed experts per token */

typedef struct {
    uint32_t n_layer, n_embd, n_vocab;
    uint32_t hc, hc_iters;
    float    hc_eps, rms_eps;

    /* attention: MLA (KVH = 1, K = V), grouped low-rank output */
    uint32_t n_head, head_dim, n_rot, q_lora, o_groups, o_lora, n_swa;
    uint32_t ratio[DS41_MAX_LAYERS];     /* 0 raw window only, 1 HCA, 2 CSA */
    int32_t  kv_src[DS41_MAX_LAYERS];    /* layer whose compressed KV this layer reads */
    int32_t  topk_src[DS41_MAX_LAYERS];  /* layer whose indexer top-k this layer uses */
    uint32_t idx_heads, idx_dim, idx_topk;
    int32_t  cand_src;                   /* candidate-block source layer, -1 none */
    uint32_t cand_bs, cand_topk;

    /* RoPE: raw layers plain, compressed layers YaRN */
    float    rope_base, comp_rope_base;
    float    yarn_factor, yarn_beta_fast, yarn_beta_slow, yarn_ext;
    uint32_t yarn_orig_ctx;

    /* MoE */
    uint32_t n_expert, n_expert_used, n_ff_exp, n_expert_shared, gating;
    bool     w_norm;
    float    w_scale;
    float    clamp_exp[DS41_MAX_LAYERS], clamp_shexp[DS41_MAX_LAYERS];

    /* Engram (per-layer n-gram embeddings) */
    uint32_t n_engram;
    int32_t  engram_layer[DS41_MAX_ENGRAM];
    int32_t  engram_of[DS41_MAX_LAYERS]; /* module index or -1 */
    uint32_t ngram, heads_per_ngram, ple_dim, ple_cols;
    uint64_t ple_mult[DS41_MAX_ENGRAM * DS41_MAX_NGRAM];
    uint32_t ple_off[DS41_MAX_ENGRAM * DS41_MAX_PLE_COLS];
    uint32_t ple_prime[DS41_MAX_ENGRAM * DS41_MAX_PLE_COLS];
    uint64_t ple_rows;
    int64_t *token_map;                  /* owned; engram compressed token ids */
    uint32_t n_token_map;
    int64_t  engram_pad;                 /* token_map[pad_token_id] */

    int32_t  bos, eos;
} ds41_hparams_t;

/* Read DS4.1 metadata and validate the topology against the inventory. */
int  ds41_hparams_load(ds41_hparams_t *hp, const gzla_gguf_t *g, bool verbose);
void ds41_hparams_free(ds41_hparams_t *hp);
/* Elements of the Engram row vector of one token (all modules). */
static inline uint32_t ds41_engram_floats(const ds41_hparams_t *hp) {
    return hp->n_engram * hp->ple_cols * hp->ple_dim;
}

/* ---- Tensor parallel plan ------------------------------------------------ */

typedef struct {
    int      rank, world;
    uint32_t head0, n_head;              /* local attention heads */
    uint32_t group0, n_group;            /* local output groups (wo_a / wo_b) */
    uint32_t e0, n_e;                    /* local routed experts */
    uint32_t sh0[DS41_MAX_LAYERS], sh1[DS41_MAX_LAYERS]; /* shared-expert FF slice */
} ds41_shard_t;

/* world 1 or 2. Shared-expert split = F/2 rounded down to the down_shexp block. */
int ds41_shard_plan(ds41_shard_t *sh, const ds41_hparams_t *hp, const gzla_gguf_t *g, int rank, int world);

/* ---- Host weight views (zero-copy into the GGUF mapping) ----------------- */

typedef struct {
    const uint8_t *data;    /* first local column of the first local row/matrix; NULL = absent */
    uint32_t type;
    uint32_t K;             /* local row length (elements, block aligned) */
    uint32_t M;             /* local rows per matrix */
    uint32_t n_mat;         /* local matrices (experts), 1 for dense */
    uint64_t row_bytes;     /* storage row stride */
    uint64_t mat_bytes;     /* storage matrix stride */
} ds41_wv_t;

static inline const float *ds41_wv_f32(const ds41_wv_t *w) { return (const float *)w->data; }

typedef struct {
    ds41_wv_t attn_norm, sinks, q_a, q_a_norm, q_b, kv, kv_norm, o_a, o_b;
    ds41_wv_t hc_attn_fn, hc_attn_base, hc_attn_scale, hc_ffn_fn, hc_ffn_base, hc_ffn_scale;
    ds41_wv_t comp_kv, comp_gate, comp_norm, idx_k, idx_k_norm, idx_q_b, idx_proj;
    ds41_wv_t engram_kv, engram_gate;
    ds41_wv_t ffn_norm, gate_inp, exp_bias, gate_exps, up_exps, down_exps, gate_sh, up_sh, down_sh;
} ds41_layer_wv_t;

typedef struct {
    ds41_layer_wv_t l[DS41_MAX_LAYERS];
    ds41_wv_t tok_embd, out_norm, output;
    ds41_wv_t ple;          /* per_layer_token_embd: rank 0 only, never uploaded */
} ds41_weights_t;

/* Bind this rank's slices. Rank 0 requires per_layer_token_embd and output. */
int ds41_weights_bind(ds41_weights_t *w, const ds41_hparams_t *hp, const ds41_shard_t *sh,
                      const gzla_gguf_t *g);
/* Geometry tag both TP ranks must agree on (excludes rank-local tensors). */
uint64_t ds41_geometry_tag(const ds41_hparams_t *hp, const gzla_gguf_t *g, uint32_t max_ctx);

/* ---- Shared host helpers ------------------------------------------------- */

/* cos[n_rot/2] followed by sin[n_rot/2] for position pos. comp selects YaRN. */
void ds41_rope_table(const ds41_hparams_t *hp, bool comp, int64_t pos, float *cs);
/* GGML_ROPE_TYPE_NORMAL adjacent rotation on x[0..n_rot-1]: pairs (x[2*i], x[2*i+1]). */
void ds41_rope_normal(float *x, const float *cs, uint32_t n_rot, uint32_t inverse);
/* Engram row ids of module e for token tok at position pos. prev[s-1] is the
 * token at pos - s (s = 1 .. ngram-1). out has ple_cols entries. */
void ds41_engram_hash(const ds41_hparams_t *hp, uint32_t e, int32_t tok, const int32_t *prev,
                      int64_t pos, int32_t *out);
/* Hash + gather + dequantize all modules from the host-mmap'd table. */
int  ds41_engram_rows(const ds41_hparams_t *hp, const ds41_wv_t *ple, int32_t tok,
                      const int32_t *prev, int64_t pos, float *rows);
/* Router: scores -> top-k ids (ties: lower id) and normalised, scaled weights. */
void ds41_route(const ds41_hparams_t *hp, const float *logits, const float *bias,
                int32_t *ids, float *weights);
/* Deterministic top-k: indices of the k largest scores, ascending index order.
 * Ties at the threshold resolve to lower indices. Returns the count selected. */
uint32_t ds41_topk(const float *score, uint32_t n, uint32_t k, int32_t *out);
/* mHC collapse: out[i] = sum_h x_hc[h][i] * pre[h] (4 copies of D floats). */
void ds41_hc_pre(const float *x_hc, const float *pre, uint32_t D, float *out);
/* mHC expand: x_hc[dst][i] = x[i] * post[dst] + sum_src res[src][i] * comb[dst + 4 src],
 * with post = coef + 4 and comb = coef + 8 (ds41_hc_finish layout). */
void ds41_hc_post(float *x_hc, const float *x, const float *res, const float *coef, uint32_t D);

/* ---- CPU reference forward ---------------------------------------------- */

typedef struct ds41_cpu {
    const ds41_hparams_t *hp;
    const ds41_weights_t *w;
    ds41_shard_t          sh;
    gzla_tp_t            *tp;
    uint32_t              max_ctx, pos;
    int32_t              *hist;                       /* tokens by position */
    float                *x_hc;                       /* [hc][n_embd] residual stream */
    float                *raw[DS41_MAX_LAYERS];       /* [n_swa][head_dim] window ring */
    float                *ring_kv[DS41_MAX_LAYERS];   /* [ratio][head_dim] compressor state */
    float                *ring_sc[DS41_MAX_LAYERS];
    float                *rows[DS41_MAX_LAYERS];      /* [max_ctx/ratio][head_dim + idx_dim] */
    int32_t              *sel[DS41_MAX_LAYERS];       /* indexer top-k (ascending) */
    uint32_t              n_sel[DS41_MAX_LAYERS];
    uint8_t              *cand_flag;                  /* candidate blocks of this token */
    bool                  cand_active;
    float                *engram;                     /* rows of the current token */
    float                *hidden;                     /* final normalised hidden state */
    float                *scratch;
} ds41_cpu_t;

int  ds41_cpu_init(ds41_cpu_t *c, const ds41_hparams_t *hp, const ds41_weights_t *w,
                   const ds41_shard_t *sh, gzla_tp_t *tp, uint32_t max_ctx);
void ds41_cpu_free(ds41_cpu_t *c);
void ds41_cpu_reset(ds41_cpu_t *c);
/* One token. Rank 0 writes n_vocab logits when logits != NULL and
 * broadcasts the Engram rows it gathers from w->ple. */
int  ds41_cpu_forward(ds41_cpu_t *c, int32_t tok, float *logits);
void ds41_cpu_project(const ds41_weights_t *w, const float *hidden, float *logits);
/* Final normalised hidden state (n_embd) of the last token, for comparisons. */
const float *ds41_cpu_hidden(const ds41_cpu_t *c);

/* ---- gfx1151 engine ------------------------------------------------------ */

typedef struct {
    uint64_t va;                         /* GPU address of the compact local copy; 0 = absent */
    uint32_t type, K, M, n_mat;          /* K = local row length */
    uint64_t row_bytes, mat_bytes;       /* compact strides */
} ds41_gw_t;

typedef struct {
    ds41_gw_t attn_norm, sinks, q_a, q_a_norm, q_b, kv, kv_norm, o_a, o_b;
    ds41_gw_t hc_attn_fn, hc_attn_base, hc_attn_scale, hc_ffn_fn, hc_ffn_base, hc_ffn_scale;
    ds41_gw_t comp_kv, comp_gate, comp_norm, idx_k, idx_k_norm, idx_q_b, idx_proj;
    ds41_gw_t engram_kv, engram_gate;
    ds41_gw_t ffn_norm, gate_inp, exp_bias, gate_exps, up_exps, down_exps, gate_sh, up_sh, down_sh;
    gzla_kfd_buf_t arena;                /* this layer's weights */
    uint64_t raw, ring_kv, ring_sc, rows, sel; /* KV state (GPU addresses) */
    uint32_t n_sel;
} ds41_glayer_t;

enum {
    DS41_K_GEMV_F32, DS41_K_GEMV_BF16, DS41_K_GEMV_Q8_0, DS41_K_GEMV_Q2_K, DS41_K_GEMV_Q5_K,
    DS41_K_GEMV_Q6_K, DS41_K_GEMV_IQ2_XXS, DS41_K_GEMV_IQ2_XS, DS41_K_GEMV_IQ2_S,
    DS41_K_GEMV_IQ3_XXS, DS41_K_GEMV_IQ1_S,
    DS41_K_RMSNORM, DS41_K_HC_MIX_DOT, DS41_K_HC_FINISH, DS41_K_HC_PRE_NORM, DS41_K_HC_POST,
    DS41_K_HC_INIT, DS41_K_ENGRAM, DS41_K_ROPE, DS41_K_ATTN, DS41_K_COMP_REDUCE, DS41_K_IDX_SCORE,
    DS41_K_CAND_BLOCKS, DS41_K_TOPK, DS41_K_ROUTER, DS41_K_SWIGLU, DS41_K_SUM_SLOTS, DS41_K_ARGMAX,
    DS41_K_CHECK_FINITE, DS41_K_COUNT
};
extern const char *const ds41_kernel_names[DS41_K_COUNT];
extern const uint32_t ds41_kernel_args[DS41_K_COUNT];
/* Kernel id of gemv_<type>, or -1. */
int ds41_gemv_kernel(uint32_t type);

typedef struct ds41 {
    gzla_kfd_t      kfd;
    gzla_gguf_t     gguf;
    ds41_hparams_t  hp;
    ds41_shard_t    sh;
    ds41_weights_t  wv;
    gzla_tp_t      *tp;
    uint32_t        max_ctx, pos;
    int32_t        *hist;
    bool            kfd_open, gguf_open, hp_loaded;

    gzla_hsaco_t    mod;
    gzla_kernel_t   k[DS41_K_COUNT];
    gzla_kfd_buf_t  tab;                 /* IQ grids */

    ds41_glayer_t   L[DS41_MAX_LAYERS];
    gzla_kfd_buf_t  glob;                /* output head + norm (rank 0) */
    ds41_gw_t       out_norm, output;
    gzla_kfd_buf_t  state, act, io;      /* KV caches, activations, host exchange (uncached) */

    uint64_t a_xhc, a_cur, a_qr, a_q, a_att, a_oa, a_mix, a_coef_a, a_coef_f, a_iq, a_iw, a_score,
             a_bmax, a_cflag, a_cand, a_lg, a_ids, a_w, a_g, a_u, a_down, a_ekv, a_logits;
    size_t   o_emb, o_rows, o_cs_raw, o_cs_comp, o_cs_prev, o_partial, o_argmax; /* io byte offsets */
    bool     cand_active;
    float   *engram;                     /* host rows of the current token */
} ds41_t;

/* Parse, validate and plan without a GPU (both ranks' shard plans). */
int  ds41_dry_run(const char *path, uint32_t max_ctx, int world);
/* The caller owns tp (NULL for one node) and keeps it open until ds41_free. */
int  ds41_load(ds41_t *m, const char *path, const char *kernel_dir, uint32_t max_ctx, gzla_tp_t *tp);
void ds41_free(ds41_t *m);
/* Rank 0 tells rank 1 to reset as well. */
int  ds41_reset(ds41_t *m);
/* Rank 0: one token. logits (n_vocab floats, may be NULL) and/or the GPU
 * argmax (may be NULL). Rank 1 must be in ds41_worker_loop. */
int  ds41_forward(ds41_t *m, int32_t tok, float *logits, int32_t *next);
/* Rank 0: feed a prompt; the last token's logits/argmax as in ds41_forward. */
int  ds41_prefill(ds41_t *m, const int32_t *toks, uint32_t n, float *logits, int32_t *next);
/* Rank 1: serve coordinator commands until SHUTDOWN. */
int  ds41_worker_loop(ds41_t *m);
/* Rank 0: GPU vs CPU-reference logits over toks (rank 1 runs its CPU shard). */
int  ds41_verify(ds41_t *m, const int32_t *toks, uint32_t n, double *max_abs, double *max_rel);
/* CPU phase of verify. Rank 0 supplies n rows of previously captured logits. */
int  ds41_verify_reference(ds41_t *m, const int32_t *toks, uint32_t n, const float *gpu,
                           double *max_abs, double *max_rel);
/* Hardware self-test of every kernel against the host reference math. */
int  ds41_selftest(const char *kernel_dir);
int  ds41_trap_canary(const char *kernel_dir, uint32_t mask);

#endif /* GORGONZOLA_DS41_H */
