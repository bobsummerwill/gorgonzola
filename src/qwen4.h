#ifndef GORGONZOLA_QWEN4_H
#define GORGONZOLA_QWEN4_H

#include "gguf.h"
#include "hsaco.h"
#include "kfd.h"
#include "rdma.h"

#define Q4_MAX_LAYERS  64
#define Q4_BATCH_MAX   640
#define Q4_MTP_MAX_DRAFT 8

typedef struct {
    gzla_kfd_buf_t buf;
    uint32_t       type; /* Device layout after native copy, Q4 repack or F32 conversion */
} gzla_gpu_weight_t;

typedef struct {
    bool is_linear;
    bool is_ple;

    /* Hyper-connections (attn & ffn) */
    gzla_gpu_weight_t hc_attn_norm;
    gzla_gpu_weight_t hc_attn_down_inject;
    gzla_gpu_weight_t hc_attn_up;
    gzla_gpu_weight_t hc_ffn_norm;
    gzla_gpu_weight_t hc_ffn_down_inject;
    gzla_gpu_weight_t hc_ffn_up;

    /* PLE (only on ple_layer) */
    gzla_gpu_weight_t ple_key;
    gzla_gpu_weight_t ple_value;
    gzla_gpu_weight_t ple_norm_key;
    gzla_gpu_weight_t ple_norm_query;
    gzla_gpu_weight_t ple_norm_conv;
    gzla_gpu_weight_t ple_conv1d;

    /* Linear attention (Gated DeltaNet) */
    bool              has_split_qkv_gate;
    gzla_gpu_weight_t attn_qkv_gate;
    gzla_gpu_weight_t attn_gate;
    gzla_gpu_weight_t ssm_beta_alpha;
    gzla_gpu_weight_t ssm_conv1d;
    gzla_gpu_weight_t ssm_dt;
    gzla_gpu_weight_t ssm_a;
    gzla_gpu_weight_t ssm_norm;
    gzla_gpu_weight_t ssm_out;

    /* Full attention (QSA) */
    gzla_gpu_weight_t attn_q;
    gzla_gpu_weight_t attn_k;
    gzla_gpu_weight_t attn_v;
    gzla_gpu_weight_t attn_q_norm;
    gzla_gpu_weight_t attn_k_norm;
    gzla_gpu_weight_t attn_output;

    /* MoE + Shared Expert FFN */
    gzla_gpu_weight_t ffn_gate_inp;
    gzla_gpu_weight_t ffn_gate_exps;
    gzla_gpu_weight_t ffn_up_exps;
    gzla_gpu_weight_t ffn_down_exps;
    gzla_gpu_weight_t ffn_gate_inp_shexp;
    gzla_gpu_weight_t ffn_gate_shexp;
    gzla_gpu_weight_t ffn_up_shexp;
    gzla_gpu_weight_t ffn_down_shexp;

    /* Recurrent / KV state buffers */
    gzla_kfd_buf_t gdn_conv_state;  /* [8192 * 3] F32 */
    gzla_kfd_buf_t gdn_ssm_state;   /* [32 * 128 * 128] F32 */
    gzla_kfd_buf_t ple_conv_state;  /* [8192 * 9] F32 (only if is_ple) */
    gzla_kfd_buf_t k_cache;         /* [max_ctx * 2 * 256] F16 (only if !is_linear) */
    gzla_kfd_buf_t v_cache;         /* [max_ctx * 2 * 256] F16 (only if !is_linear) */
} gzla_qwen4_layer_t;

/* ======================================================================
 * Native MTP (Multi-Token Prediction) Speculative Decoding Structures
 * ====================================================================== */

typedef enum {
    GZLA_MTP_SCHEMA_UNKNOWN = 0,
    GZLA_MTP_SCHEMA_PREFIXED,    /* mtp.* / mtp.blk.0.* (Qwen3.5/Qwen4 standalone MTP GGUF) */
    GZLA_MTP_SCHEMA_BLK_NEXT,    /* blk.<N_LAYER>.* (merged or standalone qwen4exp MTP GGUF) */
    GZLA_MTP_SCHEMA_BLK0,        /* blk.0.* (standalone 1-layer MTP GGUF) */
} gzla_mtp_schema_t;

typedef struct {
    gzla_mtp_schema_t schema;
    int32_t  blk_idx;            /* -1 if none, else block index (e.g. 0, 40, 48) */
    uint32_t n_tensors;
    uint32_t n_q8_0;
    uint32_t n_q4_0;
    uint32_t n_f32;
    uint32_t n_f16_bf16;
    uint32_t n_other;
    size_t   total_bytes;
    bool     has_eh_proj;        /* fusion projection [2*D, D] */
    bool     has_enorm;          /* token embedding pre-FC RMSNorm */
    bool     has_hnorm;          /* hidden state pre-FC RMSNorm */
    bool     hnorm_is_hc;        /* true if hnorm has 4*D elements (HC streams) */
    bool     has_final_norm;     /* post-layer RMSNorm before shared LM head */
    bool     has_hc_head;        /* nextn.hc_head_{norm,down,up} present */
    bool     has_attn;           /* QSA full attention weights */
    bool     has_moe;            /* MoE router + experts weights */
    bool     has_hc;             /* hyper-connection weights (if present) */
    char     blk_prefix[64];     /* e.g. "blk.40.", "blk.48.", "mtp.blk.0.", "blk.0." */
    char     eh_proj_name[128];
    char     enorm_name[128];
    char     hnorm_name[128];
    char     final_norm_name[128];
} gzla_mtp_info_t;

typedef struct {
    uint64_t total_steps;
    uint64_t total_drafted;
    uint64_t total_accepted;
    uint64_t total_emitted;      /* total_accepted + total_steps (bonus token per step) */
    uint64_t total_rollbacks;    /* steps with n_acc < actual_k requiring GDN/PLE restore */
} gzla_mtp_stats_t;

typedef struct {
    bool               loaded;
    uint32_t           n_draft;         /* K draft tokens per speculative step (default 3) */
    uint32_t           kv_pos;          /* MTP QSA KV cache write position */
    bool               hnorm_is_hc;     /* true if hnorm operates on 4*D HC hidden state */
    bool               has_hc_head;     /* true if nextn.hc_head_{norm,down,up} loaded */
    bool               has_attn_norm;   /* non-HC pre-attn RMSNorm */
    bool               has_ffn_norm;    /* non-HC pre-ffn RMSNorm */
    gzla_gguf_t        gguf;
    gzla_mtp_info_t    info;
    gzla_gpu_weight_t  enorm;
    gzla_gpu_weight_t  hnorm;
    gzla_gpu_weight_t  eh_proj;         /* [2*D -> D] */
    gzla_gpu_weight_t  final_norm;
    gzla_gpu_weight_t  hc_head_norm;
    gzla_gpu_weight_t  hc_head_down;
    gzla_gpu_weight_t  hc_head_up;
    gzla_gpu_weight_t  attn_norm;
    gzla_gpu_weight_t  ffn_norm;
    gzla_qwen4_layer_t layer;           /* 1 full-attention + MoE draft layer + KV cache */
    gzla_kfd_buf_t     b_hidden_in;     /* [D] base pre-LM-head hidden state */
    gzla_kfd_buf_t     b_hidden_hc;     /* [4*D] base 4-stream HC hidden state */
    gzla_kfd_buf_t     b_tok_emb;       /* [D] MTP draft token embedding */
    gzla_kfd_buf_t     b_e_norm;        /* [D] */
    gzla_kfd_buf_t     b_h_norm;        /* [4*D] */
    gzla_kfd_buf_t     b_concat_eh;     /* [2*D] [RMSNorm(e), RMSNorm(h)] */
    gzla_kfd_buf_t     b_verify_argmax; /* [Q4_MTP_MAX_DRAFT + 1] int32 (host-visible uncached) */
    gzla_kfd_buf_t     gdn_conv_ckpt[Q4_MAX_LAYERS]; /* [(K+1) * 8192 * 3] F32 */
    gzla_kfd_buf_t     gdn_ssm_ckpt[Q4_MAX_LAYERS];  /* [(K+1) * 32 * 128 * 128] F32 */
    gzla_kfd_buf_t     ple_conv_ckpt;                /* [(K+1) * 8192 * 9] F32 */
    gzla_mtp_stats_t   stats;
} gzla_mtp_t;

/* Host-testable view for GDN + PLE checkpoint capture & rollback */
typedef struct {
    void    *gdn_conv[Q4_MAX_LAYERS];
    void    *gdn_ssm[Q4_MAX_LAYERS];
    void    *ple_conv;
    void    *gdn_conv_ckpt[Q4_MAX_LAYERS];
    void    *gdn_ssm_ckpt[Q4_MAX_LAYERS];
    void    *ple_conv_ckpt;
    size_t   gdn_conv_bytes;
    size_t   gdn_ssm_bytes;
    size_t   ple_conv_bytes;
    uint32_t n_layer;
    uint32_t max_steps;
} gzla_mtp_state_view_t;

typedef struct {
    gzla_kfd_t           kfd;
    gzla_gguf_t          gguf;
    gzla_qwen4_hparams_t hp;
    uint32_t             max_ctx;

    /* Loaded HSACO modules & kernels */
    gzla_hsaco_t  mod_qwen4;
    gzla_hsaco_t  mod_prefill;
    gzla_hsaco_t  mod_swiglu;
    gzla_kernel_t k_pf_gemm_q4;
    gzla_kernel_t k_pf_gemm_q4a;
    gzla_kernel_t k_pf_gemm_f32;
    gzla_kernel_t k_pf_gemm_q8_0;
    gzla_kernel_t k_pf_hc_norm;
    gzla_kernel_t k_pf_silu_ext;
    gzla_kernel_t k_pf_hc_pre;
    gzla_kernel_t k_pf_hc_post;
    gzla_kernel_t k_pf_ple_gate;
    gzla_kernel_t k_pf_ple_conv;
    gzla_kernel_t k_pf_gdn_conv;
    gzla_kernel_t k_pf_gdn_rec;
    gzla_kernel_t k_pf_gdn_norm;
    gzla_kernel_t k_pf_qsa_rope;
    gzla_kernel_t k_pf_qsa_attn;
    gzla_kernel_t k_pf_moe_topk;
    gzla_kernel_t k_pf_moe_group;
    gzla_kernel_t k_pf_moe_gu;
    gzla_kernel_t k_pf_moe_gu_q8_0;
    gzla_kernel_t k_pf_moe_gu_q4k;
    gzla_kernel_t k_pf_moe_gu_q5k;
    gzla_kernel_t k_pf_moe_dn_q4;
    gzla_kernel_t k_pf_moe_dn_q4a;
    gzla_kernel_t k_pf_moe_dn_q8_0;
    gzla_kernel_t k_pf_moe_dn_q5_1;
    gzla_kernel_t k_pf_swiglu;
    gzla_kernel_t k_pf_moe_comb;
    gzla_kernel_t k_pf_ple_conv_ckpt;
    gzla_kernel_t k_pf_gdn_conv_ckpt;
    gzla_kernel_t k_pf_gdn_rec_ckpt;
    gzla_kernel_t k_gemv_q4_scaled;
    gzla_kernel_t k_gemv_q4_smallm;
    gzla_kernel_t k_gemv_q4_k256;
    gzla_kernel_t k_gemv_q4_k512;
    gzla_kernel_t k_gemv_q4a_scaled;
    gzla_kernel_t k_gemv_q4a_smallm;
    gzla_kernel_t k_gemv_q4a_k512;
    gzla_kernel_t k_gemv_f32;
    gzla_kernel_t k_gemv_q8_0;
    gzla_kernel_t k_gemv_q6k;
    gzla_kernel_t k_check_finite;
    gzla_kernel_t k_argmax1;
    gzla_kernel_t k_argmax2;
    gzla_kernel_t k_moe_topk_shexp;
    gzla_kernel_t k_sh_gate_up;
    gzla_kernel_t k_moe_gate_up;
    gzla_kernel_t k_moe_down_red;
    gzla_kernel_t k_moe_down_red_q4;
    gzla_kernel_t k_hc_norm;
    gzla_kernel_t k_silu;
    gzla_kernel_t k_hc_pre_mix;
    gzla_kernel_t k_hc_up_gate_mean;
    gzla_kernel_t k_hc_post;
    gzla_kernel_t k_hc_post_norm;
    gzla_kernel_t k_gdn_conv_l2;
    gzla_kernel_t k_gdn_rec_fused;
    gzla_kernel_t k_gdn_norm;
    gzla_kernel_t k_qsa_rope;
    gzla_kernel_t k_qsa_attn;
    gzla_kernel_t k_ple_gate;
    gzla_kernel_t k_ple_conv;
    gzla_kernel_t k_swiglu;
    gzla_kernel_t k_moe_gate_up_q8_0;
    gzla_kernel_t k_moe_gate_up_q4k;
    gzla_kernel_t k_moe_gate_up_q5k;
    gzla_kernel_t k_moe_down_red_q8_0;
    gzla_kernel_t k_moe_down_red_q5_1;
    gzla_kernel_t k_mtp_concat_eh;
    gzla_kernel_t k_mtp_broadcast_hc;
    gzla_kernel_t k_vec_add_inplace;
    gzla_kernel_t k_buf_copy;

    /* Host-mmap'd embedding tables (zero GPU copy) */
    const gzla_gguf_tensor_t *t_tok_embd;
    const gzla_gguf_tensor_t *t_ple_embd;

    /* Output head weights on GPU */
    gzla_gpu_weight_t output_hc_norm;
    gzla_gpu_weight_t output_hc_down;
    gzla_gpu_weight_t output_hc_up;
    gzla_gpu_weight_t output_lm_head;

    gzla_qwen4_layer_t layers[Q4_MAX_LAYERS];

    /* Reusable activation scratch buffers on GPU */
    gzla_kfd_buf_t b_res_hc;     /* [4 * 2048] */
    gzla_kfd_buf_t b_xn;         /* [4 * 2048] */
    gzla_kfd_buf_t b_lo_inj;     /* [260] */
    gzla_kfd_buf_t b_hc_gate;    /* [4 * 2048] */
    gzla_kfd_buf_t b_cur;        /* [2048] */
    gzla_kfd_buf_t b_block_out;  /* [2048] */
    gzla_kfd_buf_t b_ple_emb;    /* [2048] */
    gzla_kfd_buf_t b_ple_key;    /* [8192] */
    gzla_kfd_buf_t b_ple_val;    /* [2048] */
    gzla_kfd_buf_t b_ple_gated;  /* [8192] */
    gzla_kfd_buf_t b_ple_normed; /* [8192] */
    gzla_kfd_buf_t b_qkvz;       /* [12288] */
    gzla_kfd_buf_t b_conv_out;   /* [8192] */
    gzla_kfd_buf_t b_ba;         /* [64] */
    gzla_kfd_buf_t b_beta;       /* [32] */
    gzla_kfd_buf_t b_g;          /* [32] */
    gzla_kfd_buf_t b_gdn_out;    /* [4096] */
    gzla_kfd_buf_t b_gdn_norm;   /* [4096] */
    gzla_kfd_buf_t b_q_full;     /* [8192] */
    gzla_kfd_buf_t b_k_cur;      /* [512] */
    gzla_kfd_buf_t b_v_cur;      /* [512] */
    gzla_kfd_buf_t b_q_rot;      /* [4096] */
    gzla_kfd_buf_t b_q_gate;     /* [4096] */
    gzla_kfd_buf_t b_attn_out;   /* [4096] */
    gzla_kfd_buf_t b_cos;        /* [32] */
    gzla_kfd_buf_t b_sin;        /* [32] */
    gzla_kfd_buf_t b_router;     /* [256] */
    gzla_kfd_buf_t b_sh_logit;   /* [1] */
    gzla_kfd_buf_t b_sh_gate;    /* [1] */
    gzla_kfd_buf_t b_exp_ids;    /* [8] u32 */
    gzla_kfd_buf_t b_exp_w;      /* [8] f32 */
    gzla_kfd_buf_t b_exp_act;    /* [8 * 512] */
    gzla_kfd_buf_t b_sh_gate_v;  /* [512] */
    gzla_kfd_buf_t b_sh_up_v;    /* [512] */
    gzla_kfd_buf_t b_sh_act;     /* [512] */
    gzla_kfd_buf_t b_sh_down;    /* [2048] */
    gzla_kfd_buf_t b_logits;     /* [vocab_size] */
    gzla_kfd_buf_t b_arg_val;    /* [128] */
    gzla_kfd_buf_t b_arg_idx;    /* [128] */
    gzla_kfd_buf_t b_arg_out;    /* [1] int32 */

    /* Batched WMMA prefill scratch buffers (Q4_BATCH_MAX = 640: 10x64 GEMM tiles, 80=2x40 CU attn WGs) */
    gzla_kfd_buf_t pb_res_hc;    /* [B, 8192] */
    gzla_kfd_buf_t pb_xn;        /* [B, 8192] */
    gzla_kfd_buf_t pb_lo_inj;    /* [B, 260] */
    gzla_kfd_buf_t pb_lo_silu;   /* [B, 256] */
    gzla_kfd_buf_t pb_hc_gate;   /* [B, 8192] */
    gzla_kfd_buf_t pb_cur;       /* [B, 2048] */
    gzla_kfd_buf_t pb_block_out; /* [B, 2048] */
    gzla_kfd_buf_t pb_ple_emb;   /* [B, 2048] */
    gzla_kfd_buf_t pb_ple_key;   /* [B, 8192] */
    gzla_kfd_buf_t pb_ple_val;   /* [B, 2048] */
    gzla_kfd_buf_t pb_ple_gated; /* [B, 8192] */
    gzla_kfd_buf_t pb_ple_norm;  /* [B, 8192] */
    gzla_kfd_buf_t pb_qkvz;      /* [B, gdn_qkvz_c] */
    gzla_kfd_buf_t pb_gdn_z;     /* [B, gdn_inner] (split attn_gate) */
    gzla_kfd_buf_t pb_conv_out;  /* [B, gdn_conv_c] */
    gzla_kfd_buf_t pb_ba;        /* [B, 64] */
    gzla_kfd_buf_t pb_gdn_out;   /* [B, 4096] */
    gzla_kfd_buf_t pb_gdn_norm;  /* [B, 4096] */
    gzla_kfd_buf_t pb_q_full;    /* [B, 8192] */
    gzla_kfd_buf_t pb_k_cur;     /* [B, 512] */
    gzla_kfd_buf_t pb_v_cur;     /* [B, 512] */
    gzla_kfd_buf_t pb_q_rot;     /* [B, 4096] */
    gzla_kfd_buf_t pb_q_gate;    /* [B, 4096] */
    gzla_kfd_buf_t pb_attn_out;  /* [B, 4096] */
    gzla_kfd_buf_t pb_cos;       /* [B, 32] */
    gzla_kfd_buf_t pb_sin;       /* [B, 32] */
    gzla_kfd_buf_t pb_router;    /* [B, 256] */
    gzla_kfd_buf_t pb_sh_gate;   /* [B] */
    gzla_kfd_buf_t pb_exp_ids;   /* [B, 8] u32 */
    gzla_kfd_buf_t pb_exp_w;     /* [B, 8] f32 */
    gzla_kfd_buf_t pb_exp_off;   /* [257] u32 */
    gzla_kfd_buf_t pb_sorted;    /* [B * 8] u32 */
    gzla_kfd_buf_t pb_exp_act;   /* [B * 8, 512] */
    gzla_kfd_buf_t pb_exp_down;  /* [B * 8, 2048] */
    gzla_kfd_buf_t pb_sh_gv;     /* [B, 512] */
    gzla_kfd_buf_t pb_sh_uv;     /* [B, 512] */
    gzla_kfd_buf_t pb_sh_act;    /* [B, 512] */
    gzla_kfd_buf_t pb_sh_down;   /* [B, 2048] */

    /* Token history for PLE n-gram hashing */
    int32_t *tok_hist;
    uint32_t tok_pos;
    uint32_t prefill_limit; /* zero selects Q4_BATCH_MAX */

    /* Optional native MTP speculative decoding state */
    gzla_mtp_t mtp;
    struct gzla_qwen4_tp *tp;
} gzla_qwen4_t;

int  gzla_qwen4_dry_run(const char *path, const char *draft, uint32_t max_ctx);
int  gzla_qwen4_dry_run_tp(const char *path, uint32_t max_ctx);
int  gzla_qwen4_load_pair(gzla_qwen4_t *m, const char *gguf_path, const char *kernel_dir,
                          uint32_t max_ctx, const char *draft, uint32_t n_draft);
/* The caller owns the transport and keeps it open through model teardown. */
int  gzla_qwen4_load_tp(gzla_qwen4_t *m, const char *gguf_path, const char *kernel_dir,
                        uint32_t max_ctx, const char *draft, uint32_t n_draft, gzla_tp_t *tp);
int  gzla_qwen4_worker_loop(gzla_qwen4_t *m);
int  gzla_qwen4_load(gzla_qwen4_t *m, const char *gguf_path, const char *kernel_dir, uint32_t max_ctx);
void gzla_qwen4_free(gzla_qwen4_t *m);
void gzla_qwen4_reset(gzla_qwen4_t *m);

/* Native MTP speculative decoding lifecycle & execution */
int  gzla_qwen4_mtp_load(gzla_qwen4_t *m, const char *mtp_gguf_path, uint32_t n_draft);
void gzla_qwen4_mtp_free(gzla_qwen4_t *m);
void gzla_qwen4_mtp_reset(gzla_qwen4_t *m);
void gzla_mtp_print_stats(const gzla_mtp_stats_t *st);

/* Run one full speculative step (K autoregressive MTP drafts + batched K+1 verify + GDN/PLE rollback).
 * cur_tok: last emitted token (not yet fed to base model).
 * out_toks[0..n_draft]: receives accepted draft tokens + 1 bonus/correction token.
 * Returns n_emit in [1 .. n_draft+1], or -1 on error. */
int  gzla_qwen4_mtp_step(gzla_qwen4_t *m, int32_t cur_tok, int32_t *out_toks, int *n_accepted_out);

/* Pure host helpers for MTP compatibility validation & GDN/PLE checkpoint/rollback (unit-testable) */
int  gzla_mtp_validate_compat(const gzla_qwen4_hparams_t *base_hp, const gzla_qwen4_hparams_t *mtp_hp,
                              const gzla_mtp_info_t *info, char *err_buf, size_t err_cap);
void gzla_mtp_ckpt_capture_host(const gzla_mtp_state_view_t *v, uint32_t step);
int  gzla_mtp_ckpt_restore_host(const gzla_mtp_state_view_t *v, uint32_t step);

/* Inspect an MTP GGUF file without requiring /dev/kfd (prints tensor inventory if verbose). */
int gzla_mtp_inspect_gguf(const char *mtp_gguf_path, gzla_mtp_info_t *info, bool verbose);

/* Exact greedy speculative verifier:
 *   draft_toks[0..n_draft-1]: K proposed tokens from MTP
 *   target_argmax[0..n_draft]: K+1 argmax tokens from base verify pass (pos 0..K)
 *   out_toks[0..n_draft]: receives accepted prefix + 1 bonus/correction token
 * Returns number of emitted tokens in [1 .. n_draft+1] and sets *n_accepted_out in [0..n_draft]. */
int gzla_mtp_verify_greedy(const int32_t *draft_toks, const int32_t *target_argmax,
                           int n_draft, int32_t *out_toks, int *n_accepted_out);

/* Leviathan-et-al. stochastic rejection-sampling verifier (negative on invalid distributions):
 *   draft_toks[0..n_draft-1]: K proposed tokens
 *   draft_probs[0..n_draft-1]: pointer to draft probability distribution [vocab_size] at each step
 *   target_probs[0..n_draft]: pointer to target probability distribution [vocab_size] at each step
 *   u_rand[0..n_draft]: uniform random values in [0, 1) for acceptance checks + residual/bonus draw
 *   out_toks[0..n_draft]: receives accepted prefix + 1 exact corrected/bonus token
 * Returns number of emitted tokens in [1 .. n_draft+1] and sets *n_accepted_out in [0..n_draft]. */
int gzla_mtp_verify_rejection(const int32_t *draft_toks,
                              const float *const *draft_probs,
                              const float *const *target_probs,
                              uint32_t vocab_size,
                              int n_draft,
                              const float *u_rand,
                              float u_bonus,
                              int32_t *out_toks,
                              int *n_accepted_out);

/* Run 1 token through all 40 layers + LM head; returns logits pointer (vocab_size floats) */
const float *gzla_qwen4_forward(gzla_qwen4_t *m, int32_t token_id, bool compute_logits);
/* Run 1 token through all 40 layers + LM head + GPU argmax; returns next token_id (-1 on err) */
int32_t gzla_qwen4_forward_argmax(gzla_qwen4_t *m, int32_t token_id);
/* Zero on success, negative errno on failure. Only a successful final
 * chunk with compute_logits set returns a non-NULL logits pointer. */
int gzla_qwen4_prefill(gzla_qwen4_t *m, const int32_t *tokens, uint32_t n_tokens,
                       bool compute_logits, const float **logits_out);

#endif /* GORGONZOLA_QWEN4_H */
