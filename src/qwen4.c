#define _GNU_SOURCE
#include "qwen4.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static int load_weight_tensor(gzla_kfd_t *kfd, const gzla_gguf_t *g,
                              const char *name, gzla_gpu_weight_t *out) {
    const gzla_gguf_tensor_t *t = gzla_gguf_find(g, name);
    if (!t) {
        fprintf(stderr, "[qwen4] missing tensor: %s\n", name);
        return -1;
    }
    out->type = t->type;
    uint32_t K = (uint32_t)t->ne[0];
    uint64_t n_rows = 1;
    for (uint32_t d = 1; d < t->ndims; d++) n_rows *= t->ne[d];

    if (t->type == GGML_TYPE_Q4_0) {
        size_t nb = gzla_repack_q4_0_bytes(n_rows, K);
        if (gzla_kfd_alloc(kfd, nb, false, false, &out->buf) != 0) return -1;
        gzla_repack_q4_0_to_g32(t->data, (uint8_t *)out->buf.ptr, n_rows, K);
        gzla_kfd_flush_cpu_cache(out->buf.ptr, nb);
    } else if (t->type == GGML_TYPE_Q4_1) {
        size_t nb = gzla_repack_q4_1_bytes(n_rows, K);
        if (gzla_kfd_alloc(kfd, nb, false, false, &out->buf) != 0) return -1;
        gzla_repack_q4_1_to_g32a(t->data, (uint8_t *)out->buf.ptr, n_rows, K);
        gzla_kfd_flush_cpu_cache(out->buf.ptr, nb);
    } else if (t->type == GGML_TYPE_F32) {
        size_t nb = t->nbytes;
        if (gzla_kfd_alloc(kfd, nb, false, false, &out->buf) != 0) return -1;
        memcpy(out->buf.ptr, t->data, nb);
        gzla_kfd_flush_cpu_cache(out->buf.ptr, nb);
    } else if (t->type == GGML_TYPE_F16) {
        size_t n_elems = (size_t)K * (size_t)n_rows;
        size_t nb = n_elems * sizeof(float);
        if (gzla_kfd_alloc(kfd, nb, false, false, &out->buf) != 0) return -1;
        gzla_dequant_f16((const uint16_t *)t->data, (float *)out->buf.ptr, n_elems);
        gzla_kfd_flush_cpu_cache(out->buf.ptr, nb);
        out->type = GGML_TYPE_F32;
    } else if (t->type == GGML_TYPE_BF16) {
        size_t n_elems = (size_t)K * (size_t)n_rows;
        size_t nb = n_elems * sizeof(float);
        if (gzla_kfd_alloc(kfd, nb, false, false, &out->buf) != 0) return -1;
        gzla_dequant_bf16((const uint16_t *)t->data, (float *)out->buf.ptr, n_elems);
        gzla_kfd_flush_cpu_cache(out->buf.ptr, nb);
        out->type = GGML_TYPE_F32;
    } else if (t->type == GGML_TYPE_Q8_0 || t->type == GGML_TYPE_Q5_1 ||
               t->type == GGML_TYPE_Q4_K || t->type == GGML_TYPE_Q5_K ||
               t->type == GGML_TYPE_Q6_K) {
        /* Keep compact native GGUF bytes on GPU (4x-6x smaller than F32 for Flash-Next & MTP) */
        size_t nb = t->nbytes;
        if (gzla_kfd_alloc(kfd, nb, false, false, &out->buf) != 0) return -1;
        memcpy(out->buf.ptr, t->data, nb);
        gzla_kfd_flush_cpu_cache(out->buf.ptr, nb);
    } else {
        fprintf(stderr, "[qwen4] unsupported dtype %u for %s\n", t->type, name);
        return -1;
    }
    return 0;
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

static int load_concat_pair_f32(gzla_kfd_t *kfd, const gzla_gguf_t *g,
                                const char *n_a, const char *n_b, gzla_gpu_weight_t *out) {
    const gzla_gguf_tensor_t *ta = gzla_gguf_find(g, n_a);
    const gzla_gguf_tensor_t *tb = gzla_gguf_find(g, n_b);
    if (!ta || !tb || ta->ne[0] != tb->ne[0]) {
        fprintf(stderr, "[qwen4] missing tensor pair: %s + %s\n", n_a, n_b);
        return -1;
    }
    uint64_t K  = ta->ne[0];
    uint64_t ma = (ta->ndims > 1) ? ta->ne[1] : 1;
    uint64_t mb = (tb->ndims > 1) ? tb->ne[1] : 1;
    size_t nb = (size_t)(ma + mb) * (size_t)K * sizeof(float);
    if (gzla_kfd_alloc(kfd, nb, false, false, &out->buf) != 0) return -1;
    float *dst = (float *)out->buf.ptr;
    if (dequant_tensor_to_f32_buf(ta, dst) != 0 ||
        dequant_tensor_to_f32_buf(tb, dst + (size_t)ma * (size_t)K) != 0) {
        gzla_kfd_free(kfd, &out->buf);
        return -1;
    }
    gzla_kfd_flush_cpu_cache(out->buf.ptr, nb);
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

int gzla_qwen4_load(gzla_qwen4_t *m, const char *gguf_path, const char *kernel_dir, uint32_t max_ctx) {
    memset(m, 0, sizeof(*m));
    m->max_ctx = max_ctx ? max_ctx : 2048;
    double t0 = now_sec();

    if (gzla_gguf_open(gguf_path, &m->gguf) != 0) return -1;
    m->hp = m->gguf.hp;
    printf("[qwen4] GGUF opened: arch=%s L=%u D=%u H=%u KVH=%u HD=%u n_rot=%u E=%u topK=%u F=%u HC=%u PLE_L=%d vocab=%u\n",
           m->hp.arch, m->hp.n_layer, m->hp.n_embd, m->hp.n_head, m->hp.n_head_kv,
           m->hp.head_dim, m->hp.n_rot, m->hp.n_expert, m->hp.n_expert_used,
           m->hp.n_ff_exp, m->hp.hc_count, m->hp.ple_layer, m->hp.vocab_size);

    if (gzla_kfd_open(&m->kfd) != 0) { gzla_gguf_close(&m->gguf); return -1; }

    char p1[512], p2[512], p3[512];
    snprintf(p1, sizeof(p1), "%s/qwen4_ops.hsaco", kernel_dir);
    snprintf(p2, sizeof(p2), "%s/swiglu_f32.hsaco", kernel_dir);
    snprintf(p3, sizeof(p3), "%s/qwen4_prefill.hsaco", kernel_dir);
    if (gzla_hsaco_load(&m->kfd, p1, &m->mod_qwen4) != 0 ||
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
        get_kern(&m->mod_qwen4, "argmax_stage1",       &m->k_argmax1)         != 0 ||
        get_kern(&m->mod_qwen4, "argmax_stage2",       &m->k_argmax2)         != 0 ||
        get_kern(&m->mod_qwen4, "moe_topk_softmax",       &m->k_moe_topk)        != 0 ||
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
        get_kern(&m->mod_qwen4, "gdn_conv_silu",          &m->k_gdn_conv)        != 0 ||
        get_kern(&m->mod_qwen4, "gdn_l2_norm",            &m->k_gdn_l2)          != 0 ||
        get_kern(&m->mod_qwen4, "gdn_conv_silu_l2",       &m->k_gdn_conv_l2)     != 0 ||
        get_kern(&m->mod_qwen4, "gdn_beta_gate",          &m->k_gdn_bg)          != 0 ||
        get_kern(&m->mod_qwen4, "gdn_recurrence",         &m->k_gdn_rec)         != 0 ||
        get_kern(&m->mod_qwen4, "gdn_recurrence_fused",   &m->k_gdn_rec_fused)   != 0 ||
        get_kern(&m->mod_qwen4, "gdn_gated_rmsnorm",   &m->k_gdn_norm)        != 0 ||
        get_kern(&m->mod_qwen4, "qsa_qk_norm_rope_kv", &m->k_qsa_rope)        != 0 ||
        get_kern(&m->mod_qwen4, "qsa_gqa_attn_gated",  &m->k_qsa_attn)        != 0 ||
        get_kern(&m->mod_qwen4, "ple_gate_norm",       &m->k_ple_gate)        != 0 ||
        get_kern(&m->mod_qwen4, "ple_dilated_conv_add", &m->k_ple_conv)       != 0 ||
        get_kern(&m->mod_qwen4, "moe_gate_up_swiglu_f32",  &m->k_moe_gate_up_f32)  != 0 ||
        get_kern(&m->mod_qwen4, "moe_down_reduce_f32",     &m->k_moe_down_red_f32) != 0 ||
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

    m->t_tok_embd = gzla_gguf_find(&m->gguf, "token_embd.weight");
    m->t_ple_embd = gzla_gguf_find(&m->gguf, "per_layer_token_embd.weight");
    if (!m->t_tok_embd) { fprintf(stderr, "[qwen4] missing token_embd.weight\n"); gzla_qwen4_free(m); return -1; }

    if (load_weight_tensor(&m->kfd, &m->gguf, "output_hc_norm.weight", &m->output_hc_norm) != 0 ||
        load_weight_tensor(&m->kfd, &m->gguf, "output_hc_down.weight", &m->output_hc_down) != 0 ||
        load_weight_tensor(&m->kfd, &m->gguf, "output_hc_up.weight",   &m->output_hc_up)   != 0 ||
        load_weight_tensor(&m->kfd, &m->gguf, "output.weight",         &m->output_lm_head) != 0) {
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
            load_layer_tensor(&m->kfd, &m->gguf, il, "ffn_gate_exps.weight",      &L->ffn_gate_exps)      != 0 ||
            load_layer_tensor(&m->kfd, &m->gguf, il, "ffn_up_exps.weight",        &L->ffn_up_exps)        != 0 ||
            load_layer_tensor(&m->kfd, &m->gguf, il, "ffn_down_exps.weight",      &L->ffn_down_exps)      != 0 ||
            load_layer_tensor(&m->kfd, &m->gguf, il, "ffn_gate_inp_shexp.weight", &L->ffn_gate_inp_shexp) != 0 ||
            load_layer_tensor(&m->kfd, &m->gguf, il, "ffn_gate_shexp.weight",     &L->ffn_gate_shexp)     != 0 ||
            load_layer_tensor(&m->kfd, &m->gguf, il, "ffn_up_shexp.weight",       &L->ffn_up_shexp)       != 0 ||
            load_layer_tensor(&m->kfd, &m->gguf, il, "ffn_down_shexp.weight",     &L->ffn_down_shexp)     != 0) {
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
    gzla_qwen4_reset(m);
    printf("[qwen4] READY on /dev/kfd in %.2fs (shards=%u, PLE zero-copy mmap)\n", now_sec() - t0, m->gguf.n_shards);
    return 0;
}

void gzla_qwen4_reset(gzla_qwen4_t *m) {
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
    if (!m) return;
    gzla_qwen4_mtp_free(m);
    free(m->tok_hist);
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
    gzla_hsaco_unload(&m->kfd, &m->mod_prefill);
    gzla_hsaco_unload(&m->kfd, &m->mod_swiglu);
    gzla_hsaco_unload(&m->kfd, &m->mod_qwen4);
    gzla_kfd_close(&m->kfd);
    gzla_gguf_close(&m->gguf);
}

static void dispatch_gemv_ex(gzla_qwen4_t *m, const gzla_gpu_weight_t *w,
                             uint64_t x_va, uint64_t y_va,
                             uint32_t M, uint32_t K, float scale_out, bool barrier) {
    if (w->type == GGML_TYPE_Q4_0) {
        if (K == 256u) {
            struct __attribute__((packed)) { uint64_t w, x, y; uint32_t M; uint32_t pad; } ka = { w->buf.gpu_va, x_va, y_va, M, 0 };
            gzla_kfd_dispatch_ex(&m->kfd, m->k_gemv_q4_k256.kernel_object,
                                 m->k_gemv_q4_k256.group_segment_size, m->k_gemv_q4_k256.private_segment_size,
                                 ((M + 15u) / 16u) * 128u, 1, 1, 128, 1, 1, &ka, sizeof(ka), barrier, false, NULL);
        } else if (K == 512u) {
            struct __attribute__((packed)) { uint64_t w, x, y; uint32_t M; uint32_t pad; } ka = { w->buf.gpu_va, x_va, y_va, M, 0 };
            gzla_kfd_dispatch_ex(&m->kfd, m->k_gemv_q4_k512.kernel_object,
                                 m->k_gemv_q4_k512.group_segment_size, m->k_gemv_q4_k512.private_segment_size,
                                 ((M + 7u) / 8u) * 128u, 1, 1, 128, 1, 1, &ka, sizeof(ka), barrier, false, NULL);
        } else if (M <= 512u) {
            struct __attribute__((packed)) { uint64_t w, x, y; uint32_t M, K; float s; uint32_t pad; } ka = { w->buf.gpu_va, x_va, y_va, M, K, scale_out, 0 };
            gzla_kfd_dispatch_ex(&m->kfd, m->k_gemv_q4_smallm.kernel_object,
                                 m->k_gemv_q4_smallm.group_segment_size, m->k_gemv_q4_smallm.private_segment_size,
                                 ((M + 3u) / 4u) * 128u, 1, 1, 128, 1, 1, &ka, sizeof(ka), barrier, false, NULL);
        } else {
            struct __attribute__((packed)) { uint64_t w, x, y; uint32_t M, K; float s; uint32_t pad; } ka = { w->buf.gpu_va, x_va, y_va, M, K, scale_out, 0 };
            gzla_kfd_dispatch_ex(&m->kfd, m->k_gemv_q4_scaled.kernel_object,
                                 m->k_gemv_q4_scaled.group_segment_size, m->k_gemv_q4_scaled.private_segment_size,
                                 ((M + 15u) / 16u) * 256u, 1, 1, 256, 1, 1, &ka, sizeof(ka), barrier, false, NULL);
        }
    } else if (w->type == GGML_TYPE_Q4_1) {
        if (K == 512u) {
            struct __attribute__((packed)) { uint64_t w, x, y; uint32_t M; uint32_t pad; } ka = { w->buf.gpu_va, x_va, y_va, M, 0 };
            gzla_kfd_dispatch_ex(&m->kfd, m->k_gemv_q4a_k512.kernel_object,
                                 m->k_gemv_q4a_k512.group_segment_size, m->k_gemv_q4a_k512.private_segment_size,
                                 ((M + 7u) / 8u) * 128u, 1, 1, 128, 1, 1, &ka, sizeof(ka), barrier, false, NULL);
        } else if (M <= 512u) {
            struct __attribute__((packed)) { uint64_t w, x, y; uint32_t M, K; float s; uint32_t pad; } ka = { w->buf.gpu_va, x_va, y_va, M, K, scale_out, 0 };
            gzla_kfd_dispatch_ex(&m->kfd, m->k_gemv_q4a_smallm.kernel_object,
                                 m->k_gemv_q4a_smallm.group_segment_size, m->k_gemv_q4a_smallm.private_segment_size,
                                 ((M + 3u) / 4u) * 128u, 1, 1, 128, 1, 1, &ka, sizeof(ka), barrier, false, NULL);
        } else {
            struct __attribute__((packed)) { uint64_t w, x, y; uint32_t M, K; float s; uint32_t pad; } ka = { w->buf.gpu_va, x_va, y_va, M, K, scale_out, 0 };
            gzla_kfd_dispatch_ex(&m->kfd, m->k_gemv_q4a_scaled.kernel_object,
                                 m->k_gemv_q4a_scaled.group_segment_size, m->k_gemv_q4a_scaled.private_segment_size,
                                 ((M + 15u) / 16u) * 256u, 1, 1, 256, 1, 1, &ka, sizeof(ka), barrier, false, NULL);
        }
    } else if (w->type == GGML_TYPE_Q8_0) {
        struct __attribute__((packed)) { uint64_t w, x, y; uint32_t M, K; float s; uint32_t pad; } ka = {
            w->buf.gpu_va, x_va, y_va, M, K, scale_out, 0
        };
        gzla_kfd_dispatch_ex(&m->kfd, m->k_gemv_q8_0.kernel_object,
                             m->k_gemv_q8_0.group_segment_size, m->k_gemv_q8_0.private_segment_size,
                             ((M + 3u) / 4u) * 128u, 1, 1, 128, 1, 1, &ka, sizeof(ka), barrier, false, NULL);
    } else if (w->type == GGML_TYPE_F32) {
        struct __attribute__((packed)) { uint64_t w, x, y; uint32_t M, K; float s; uint32_t pad; } ka = {
            w->buf.gpu_va, x_va, y_va, M, K, scale_out, 0
        };
        gzla_kfd_dispatch_ex(&m->kfd, m->k_gemv_f32.kernel_object,
                             m->k_gemv_f32.group_segment_size, m->k_gemv_f32.private_segment_size,
                             ((M + 7u) / 8u) * 128u, 1, 1, 128, 1, 1, &ka, sizeof(ka), barrier, false, NULL);
    } else {
        static bool warned = false;
        if (!warned) {
            fprintf(stderr, "[qwen4] WARNING: dispatch_gemv_ex unsupported weight type=%u (M=%u K=%u)\n",
                    w->type, M, K);
            warned = true;
        }
    }
}

static void dispatch_gemv(gzla_qwen4_t *m, const gzla_gpu_weight_t *w,
                          uint64_t x_va, uint64_t y_va,
                          uint32_t M, uint32_t K, float scale_out) {
    dispatch_gemv_ex(m, w, x_va, y_va, M, K, scale_out, true);
}

static void dispatch_lm_head(gzla_qwen4_t *m, uint64_t x_va, uint64_t y_va, gzla_amd_signal_t *sig) {
    uint32_t V = m->hp.vocab_size, D = m->hp.n_embd;
    if (m->output_lm_head.type == GGML_TYPE_Q6_K) {
        struct __attribute__((packed)) { uint64_t w, x, y; uint32_t M, K; } ka_lm = {
            m->output_lm_head.buf.gpu_va, x_va, y_va, V, D
        };
        gzla_kfd_dispatch_async(&m->kfd, m->k_gemv_q6k.kernel_object,
                                m->k_gemv_q6k.group_segment_size, m->k_gemv_q6k.private_segment_size,
                                ((V + 3u) / 4u) * 128u, 1, 1, 128, 1, 1, &ka_lm, sizeof(ka_lm), sig);
    } else if (m->output_lm_head.type == GGML_TYPE_Q8_0) {
        struct __attribute__((packed)) { uint64_t w, x, y; uint32_t M, K; float s; uint32_t pad; } ka_lm = {
            m->output_lm_head.buf.gpu_va, x_va, y_va, V, D, 1.0f, 0
        };
        gzla_kfd_dispatch_async(&m->kfd, m->k_gemv_q8_0.kernel_object,
                                m->k_gemv_q8_0.group_segment_size, m->k_gemv_q8_0.private_segment_size,
                                ((V + 3u) / 4u) * 128u, 1, 1, 128, 1, 1, &ka_lm, sizeof(ka_lm), sig);
    } else {
        dispatch_gemv(m, &m->output_lm_head, x_va, y_va, V, D, 1.0f);
        if (sig) {
            struct __attribute__((packed)) { uint64_t x; uint32_t N, pad; } ka_sync = { x_va, 0, 0 };
            gzla_kfd_dispatch_async(&m->kfd, m->k_silu.kernel_object,
                                    m->k_silu.group_segment_size, m->k_silu.private_segment_size,
                                    32u, 1, 1, 32, 1, 1, &ka_sync, sizeof(ka_sync), sig);
        }
    }
}

static void dispatch_moe_gate_up_decode(gzla_qwen4_t *m, const gzla_qwen4_layer_t *L) {
    uint32_t D = m->hp.n_embd, F = m->hp.n_ff_exp;
    struct __attribute__((packed)) {
        uint64_t wg, wu, x, eids, act; uint32_t F, K;
    } ka_mgu = {
        L->ffn_gate_exps.buf.gpu_va, L->ffn_up_exps.buf.gpu_va, m->b_cur.gpu_va,
        m->b_exp_ids.gpu_va, m->b_exp_act.gpu_va, F, D
    };
    const gzla_kernel_t *k = &m->k_moe_gate_up;
    uint32_t rows_per_wg = 8u;
    if (L->ffn_gate_exps.type == GGML_TYPE_F32) {
        k = &m->k_moe_gate_up_f32; rows_per_wg = 8u;
    } else if (L->ffn_gate_exps.type == GGML_TYPE_Q8_0) {
        k = &m->k_moe_gate_up_q8_0; rows_per_wg = 4u;
    } else if (L->ffn_gate_exps.type == GGML_TYPE_Q4_K) {
        k = &m->k_moe_gate_up_q4k; rows_per_wg = 4u;
    } else if (L->ffn_gate_exps.type == GGML_TYPE_Q5_K) {
        k = &m->k_moe_gate_up_q5k; rows_per_wg = 4u;
    }
    gzla_kfd_dispatch_async(&m->kfd, k->kernel_object, k->group_segment_size, k->private_segment_size,
                            ((F + rows_per_wg - 1u) / rows_per_wg) * 128u, m->hp.n_expert_used, 1, 128, 1, 1,
                            &ka_mgu, sizeof(ka_mgu), NULL);
}

static void dispatch_moe_down_decode(gzla_qwen4_t *m, const gzla_qwen4_layer_t *L) {
    uint32_t D = m->hp.n_embd, F = m->hp.n_ff_exp;
    struct __attribute__((packed)) {
        uint64_t wd, act, eids, ew, shd, shg, out; uint32_t D, F, tk, pad;
    } ka_md = {
        L->ffn_down_exps.buf.gpu_va, m->b_exp_act.gpu_va, m->b_exp_ids.gpu_va,
        m->b_exp_w.gpu_va, m->b_sh_down.gpu_va, m->b_sh_gate.gpu_va,
        m->b_block_out.gpu_va, D, F, m->hp.n_expert_used, 0
    };
    const gzla_kernel_t *k = &m->k_moe_down_red;
    uint32_t rows_per_wg = 8u;
    if (L->ffn_down_exps.type == GGML_TYPE_Q4_0) {
        k = &m->k_moe_down_red_q4; rows_per_wg = 8u;
    } else if (L->ffn_down_exps.type == GGML_TYPE_F32) {
        k = &m->k_moe_down_red_f32; rows_per_wg = 4u;
    } else if (L->ffn_down_exps.type == GGML_TYPE_Q8_0) {
        k = &m->k_moe_down_red_q8_0; rows_per_wg = 4u;
    } else if (L->ffn_down_exps.type == GGML_TYPE_Q5_1) {
        k = &m->k_moe_down_red_q5_1; rows_per_wg = 4u;
    }
    gzla_kfd_dispatch_async(&m->kfd, k->kernel_object, k->group_segment_size, k->private_segment_size,
                            ((D + rows_per_wg - 1u) / rows_per_wg) * 128u, 1, 1, 128, 1, 1,
                            &ka_md, sizeof(ka_md), NULL);
}

static void dispatch_hc_mix_prenormed(gzla_qwen4_t *m,
                                      const gzla_gpu_weight_t *w_down,
                                      const gzla_gpu_weight_t *w_up,
                                      uint32_t down_rows) {
    uint32_t D = m->hp.n_embd;
    uint32_t HC_D = m->hp.hc_count * D;
    float inv_hc = 1.0f / (float)m->hp.hc_count;

    dispatch_gemv(m, w_down, m->b_xn.gpu_va, m->b_lo_inj.gpu_va, down_rows, HC_D, inv_hc);

    if (w_up->type == GGML_TYPE_Q4_0 && m->hp.hc_lowrank == 256u) {
        /* Fused SiLU(lo[0..255]) + Up GEMV (4 streams) + Sigmoid Gate + Mean -> b_cur */
        struct __attribute__((packed)) { uint64_t w_up, lo, xn, out; uint32_t D; uint32_t pad; } ka_u = {
            w_up->buf.gpu_va, m->b_lo_inj.gpu_va, m->b_xn.gpu_va, m->b_cur.gpu_va, D, 0
        };
        gzla_kfd_dispatch_async(&m->kfd, m->k_hc_up_gate_mean.kernel_object,
                                m->k_hc_up_gate_mean.group_segment_size, m->k_hc_up_gate_mean.private_segment_size,
                                ((D + 31u) / 32u) * 256u, 1, 1, 256, 1, 1, &ka_u, sizeof(ka_u), NULL);
    } else {
        struct __attribute__((packed)) { uint64_t x; uint32_t N; uint32_t pad; } ka_s = {
            m->b_lo_inj.gpu_va, m->hp.hc_lowrank, 0
        };
        gzla_kfd_dispatch_async(&m->kfd, m->k_silu.kernel_object,
                                m->k_silu.group_segment_size, m->k_silu.private_segment_size,
                                ((m->hp.hc_lowrank + 255u) / 256u) * 256u, 1, 1, 256, 1, 1, &ka_s, sizeof(ka_s), NULL);
        dispatch_gemv(m, w_up, m->b_lo_inj.gpu_va, m->b_hc_gate.gpu_va, HC_D, m->hp.hc_lowrank, 1.0f);
        struct __attribute__((packed)) { uint64_t xn, g, out; uint32_t D; uint32_t pad; } ka_p = {
            m->b_xn.gpu_va, m->b_hc_gate.gpu_va, m->b_cur.gpu_va, D, 0
        };
        gzla_kfd_dispatch_async(&m->kfd, m->k_hc_pre_mix.kernel_object,
                                m->k_hc_pre_mix.group_segment_size, m->k_hc_pre_mix.private_segment_size,
                                ((D + 255u) / 256u) * 256u, 1, 1, 256, 1, 1, &ka_p, sizeof(ka_p), NULL);
    }
}

static void dispatch_hc_mix(gzla_qwen4_t *m,
                            const gzla_gpu_weight_t *w_norm,
                            const gzla_gpu_weight_t *w_down,
                            const gzla_gpu_weight_t *w_up,
                            uint32_t down_rows) {
    uint32_t D = m->hp.n_embd;
    struct __attribute__((packed)) { uint64_t x, w, out; uint32_t D; float eps; } ka_n = {
        m->b_res_hc.gpu_va, w_norm->buf.gpu_va, m->b_xn.gpu_va, D, m->hp.rms_norm_eps
    };
    gzla_kfd_dispatch_async(&m->kfd, m->k_hc_norm.kernel_object,
                            m->k_hc_norm.group_segment_size, m->k_hc_norm.private_segment_size,
                            m->hp.hc_count * 256u, 1, 1, 256, 1, 1, &ka_n, sizeof(ka_n), NULL);
    dispatch_hc_mix_prenormed(m, w_down, w_up, down_rows);
}

static void dispatch_hc_combine(gzla_qwen4_t *m) {
    uint32_t D = m->hp.n_embd;
    uint32_t HC_D = m->hp.hc_count * D;
    uint64_t inj_va = m->b_lo_inj.gpu_va + (uint64_t)m->hp.hc_lowrank * 4u;
    struct __attribute__((packed)) { uint64_t res, blk, inj; uint32_t D; uint32_t pad; } ka = {
        m->b_res_hc.gpu_va, m->b_block_out.gpu_va, inj_va, D, 0
    };
    gzla_kfd_dispatch_async(&m->kfd, m->k_hc_post.kernel_object,
                            m->k_hc_post.group_segment_size, m->k_hc_post.private_segment_size,
                            ((HC_D + 255u) / 256u) * 256u, 1, 1, 256, 1, 1, &ka, sizeof(ka), NULL);
}

static void dispatch_hc_combine_and_norm(gzla_qwen4_t *m, const gzla_gpu_weight_t *next_norm) {
    uint32_t D = m->hp.n_embd;
    uint64_t inj_va = m->b_lo_inj.gpu_va + (uint64_t)m->hp.hc_lowrank * 4u;
    struct __attribute__((packed)) { uint64_t res, blk, inj, nw, xn; uint32_t D; float eps; } ka = {
        m->b_res_hc.gpu_va, m->b_block_out.gpu_va, inj_va,
        next_norm->buf.gpu_va, m->b_xn.gpu_va, D, m->hp.rms_norm_eps
    };
    gzla_kfd_dispatch_async(&m->kfd, m->k_hc_post_norm.kernel_object,
                            m->k_hc_post_norm.group_segment_size, m->k_hc_post_norm.private_segment_size,
                            m->hp.hc_count * 256u, 1, 1, 256, 1, 1, &ka, sizeof(ka), NULL);
}

static const float *qwen4_forward_impl(gzla_qwen4_t *m, int32_t token_id, bool compute_logits, bool gpu_argmax) {
    uint32_t pos = m->tok_pos;
    if (pos >= m->max_ctx) {
        fprintf(stderr, "[qwen4] context limit %u exceeded\n", m->max_ctx);
        return NULL;
    }
    m->tok_hist[pos] = token_id;
    m->tok_pos = pos + 1;

    uint32_t D = m->hp.n_embd;
    uint32_t F = m->hp.n_ff_exp;

    /* 1. Gather token embedding row from mmap'd GGUF -> broadcast to HC streams */
    float *res_hc = (float *)m->b_res_hc.ptr;
    size_t tok_row_bytes = gzla_gguf_row_bytes(m->t_tok_embd->type, D);
    gzla_dequant_row(m->t_tok_embd->type,
                     (const uint8_t *)m->t_tok_embd->data + (size_t)token_id * tok_row_bytes, res_hc, D);
    for (uint32_t c = 1; c < m->hp.hc_count; c++) {
        memcpy(res_hc + (size_t)c * D, res_hc, D * sizeof(float));
    }
    gzla_kfd_flush_cpu_cache(res_hc, (size_t)m->hp.hc_count * D * sizeof(float));

    /* 2. Gather PLE n-gram rows from mmap'd table (zero GPU copy) */
    if (m->hp.ple_layer >= 0 && m->t_ple_embd) {
        int64_t ctx[8];
        int64_t eos = m->hp.ple_eos_token_id;
        ctx[0] = token_id;
        bool cut = false;
        for (uint32_t s = 1; s < m->hp.ple_ngram_size; s++) {
            int32_t t = (cut || pos < s) ? -1 : m->tok_hist[pos - s];
            cut = cut || (t < 0) || (t == eos);
            ctx[s] = cut ? eos : t;
        }
        float *ple_out = (float *)m->b_ple_emb.ptr;
        size_t ple_row_bytes = gzla_gguf_row_bytes(m->t_ple_embd->type, m->hp.ple_head_dim);
        for (uint32_t n = 2; n <= m->hp.ple_ngram_size; n++) {
            uint64_t mixed = (uint64_t)ctx[0] * m->hp.ple_multipliers[0];
            for (uint32_t j = 1; j < n; j++) {
                mixed ^= (uint64_t)ctx[j] * m->hp.ple_multipliers[j];
            }
            uint32_t base = (n - 2u) * m->hp.ple_heads_per_ngram;
            for (uint32_t g = 0; g < m->hp.ple_heads_per_ngram; g++) {
                uint32_t hi = base + g;
                uint64_t row = (mixed % m->hp.ple_head_vocab_sizes[hi]) + m->hp.ple_head_offsets[hi];
                gzla_dequant_row(m->t_ple_embd->type,
                                 (const uint8_t *)m->t_ple_embd->data + row * ple_row_bytes,
                                 ple_out + (size_t)hi * m->hp.ple_head_dim, m->hp.ple_head_dim);
            }
        }
        gzla_kfd_flush_cpu_cache(ple_out, D * sizeof(float));
    }

    /* 3. Compute RoPE cos/sin for this position (n_rot = 64 -> 32 pairs) */
    {
        uint32_t half_rot = m->hp.n_rot / 2u;
        float *cp = (float *)m->b_cos.ptr;
        float *sp = (float *)m->b_sin.ptr;
        for (uint32_t i = 0; i < half_rot; i++) {
            double freq = pow((double)m->hp.rope_freq_base, -2.0 * (double)i / (double)m->hp.n_rot);
            double ang  = (double)pos * freq;
            cp[i] = (float)cos(ang);
            sp[i] = (float)sin(ang);
        }
        gzla_kfd_flush_cpu_cache(cp, half_rot * sizeof(float));
        gzla_kfd_flush_cpu_cache(sp, half_rot * sizeof(float));
    }

    /* 4. Queue all 40 transformer layers asynchronously on /dev/kfd AQL ring */
    uint32_t HC_D = m->hp.hc_count * D;
    uint32_t down_inj_rows = m->hp.hc_lowrank + m->hp.hc_count; /* 260 */
    bool dbg  = (getenv("GZLA_DEBUG") != NULL && pos == 0);
    bool prof = (getenv("GZLA_PROFILE") != NULL && compute_logits && pos >= 10 && pos == 10);
    double p_hc = 0, p_ple = 0, p_gdn = 0, p_qsa = 0, p_moe_r = 0, p_moe_gu = 0, p_sh = 0, p_moe_d = 0, p_lm = 0;
    double pt0 = 0;
    #define PROF_SYNC() do { if (prof) { \
        struct __attribute__((packed)) { uint64_t x; uint32_t N; uint32_t pad; } _ks = { m->b_cur.gpu_va, 0, 0 }; \
        gzla_kfd_dispatch_async(&m->kfd, m->k_silu.kernel_object, m->k_silu.group_segment_size, m->k_silu.private_segment_size, 32u, 1, 1, 32, 1, 1, &_ks, sizeof(_ks), m->kfd.signal); \
        gzla_kfd_wait_signal(m->kfd.signal, 5000000); } } while (0)

    bool xn_ready = false;
    for (uint32_t il = 0; il < m->hp.n_layer; il++) {
        gzla_qwen4_layer_t *L = &m->layers[il];

        /* 4a. PLE n-gram injection (layer 1) */
        if (L->is_ple) { if (prof) { PROF_SYNC(); pt0 = now_sec(); }
            dispatch_gemv_ex(m, &L->ple_key,   m->b_ple_emb.gpu_va, m->b_ple_key.gpu_va, HC_D, D, 1.0f, true);
            dispatch_gemv_ex(m, &L->ple_value, m->b_ple_emb.gpu_va, m->b_ple_val.gpu_va, D, D, 1.0f, false);
            struct __attribute__((packed)) {
                uint64_t k, v, r, nk, nq, nc, go, no; uint32_t D; float eps;
            } ka_pg = {
                m->b_ple_key.gpu_va, m->b_ple_val.gpu_va, m->b_res_hc.gpu_va,
                L->ple_norm_key.buf.gpu_va, L->ple_norm_query.buf.gpu_va, L->ple_norm_conv.buf.gpu_va,
                m->b_ple_gated.gpu_va, m->b_ple_normed.gpu_va, D, m->hp.rms_norm_eps
            };
            gzla_kfd_dispatch_async(&m->kfd, m->k_ple_gate.kernel_object,
                                    m->k_ple_gate.group_segment_size, m->k_ple_gate.private_segment_size,
                                    m->hp.hc_count * 32u, 1, 1, 32, 1, 1, &ka_pg, sizeof(ka_pg), NULL);
            struct __attribute__((packed)) {
                uint64_t n, g, st, w, r; uint32_t C; uint32_t pad;
            } ka_pc = {
                m->b_ple_normed.gpu_va, m->b_ple_gated.gpu_va, L->ple_conv_state.gpu_va,
                L->ple_conv1d.buf.gpu_va, m->b_res_hc.gpu_va, HC_D, 0
            };
            gzla_kfd_dispatch_async(&m->kfd, m->k_ple_conv.kernel_object,
                                    m->k_ple_conv.group_segment_size, m->k_ple_conv.private_segment_size,
                                    ((HC_D + 255u) / 256u) * 256u, 1, 1, 256, 1, 1, &ka_pc, sizeof(ka_pc), NULL);
            xn_ready = false;
        }

        if (prof && L->is_ple) { PROF_SYNC(); p_ple += now_sec() - pt0; }

        /* 4b. HC pre-mix before token mixer */
        if (prof) { PROF_SYNC(); pt0 = now_sec(); }
        if (xn_ready) dispatch_hc_mix_prenormed(m, &L->hc_attn_down_inject, &L->hc_attn_up, down_inj_rows);
        else          dispatch_hc_mix(m, &L->hc_attn_norm, &L->hc_attn_down_inject, &L->hc_attn_up, down_inj_rows);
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
                dispatch_gemv_ex(m, &L->attn_qkv_gate, m->b_cur.gpu_va, m->b_qkvz.gpu_va, qkvz_c, D, 1.0f, true);
            } else {
                dispatch_gemv_ex(m, &L->attn_qkv_gate, m->b_cur.gpu_va, m->b_qkvz.gpu_va, conv_c, D, 1.0f, true);
                dispatch_gemv_ex(m, &L->attn_gate,     m->b_cur.gpu_va, m->b_qkvz.gpu_va + (uint64_t)conv_c * 4u, gdn_inner, D, 1.0f, false);
            }
            dispatch_gemv_ex(m, &L->ssm_beta_alpha, m->b_cur.gpu_va, m->b_ba.gpu_va, ba_c, D, 1.0f, false);

            /* FUSED causal conv1d + SiLU + Q/K L2-norm (64 heads of 128ch = 8192ch) */
            struct __attribute__((packed)) { uint64_t in, st, w, out; uint32_t nqk; float eps; } ka_cl = {
                m->b_qkvz.gpu_va, L->gdn_conv_state.gpu_va, L->ssm_conv1d.buf.gpu_va, m->b_conv_out.gpu_va,
                n_kh * 2u, m->hp.rms_norm_eps
            };
            gzla_kfd_dispatch_async(&m->kfd, m->k_gdn_conv_l2.kernel_object,
                                    m->k_gdn_conv_l2.group_segment_size, m->k_gdn_conv_l2.private_segment_size,
                                    (conv_c / hd) * 32u, 1, 1, 32, 1, 1, &ka_cl, sizeof(ka_cl), NULL);

            uint64_t q_va = m->b_conv_out.gpu_va;
            uint64_t k_va = m->b_conv_out.gpu_va + (uint64_t)(n_kh * hd) * 4u;
            uint64_t v_va = m->b_conv_out.gpu_va + (uint64_t)(2u * n_kh * hd) * 4u;
            struct __attribute__((packed)) { uint64_t q, k, v, ba, dt, a, st, out; uint32_t nkh, nvh; } ka_r = {
                q_va, k_va, v_va, m->b_ba.gpu_va, L->ssm_dt.buf.gpu_va, L->ssm_a.buf.gpu_va,
                L->gdn_ssm_state.gpu_va, m->b_gdn_out.gpu_va, n_kh, n_vh
            };
            gzla_kfd_dispatch_async(&m->kfd, m->k_gdn_rec_fused.kernel_object,
                                    m->k_gdn_rec_fused.group_segment_size, m->k_gdn_rec_fused.private_segment_size,
                                    ((n_vh * hd + 3u) / 4u) * 128u, 1, 1, 128, 1, 1, &ka_r, sizeof(ka_r), NULL);

            uint64_t z_va = m->b_qkvz.gpu_va + (uint64_t)conv_c * 4u;
            struct __attribute__((packed)) { uint64_t ao, z, sn, fo; uint32_t hd; float eps; } ka_gn = {
                m->b_gdn_out.gpu_va, z_va, L->ssm_norm.buf.gpu_va, m->b_gdn_norm.gpu_va, hd, m->hp.rms_norm_eps
            };
            gzla_kfd_dispatch_async(&m->kfd, m->k_gdn_norm.kernel_object,
                                    m->k_gdn_norm.group_segment_size, m->k_gdn_norm.private_segment_size,
                                    n_vh * 32u, 1, 1, 32, 1, 1, &ka_gn, sizeof(ka_gn), NULL);

            dispatch_gemv(m, &L->ssm_out, m->b_gdn_norm.gpu_va, m->b_block_out.gpu_va, D, n_vh * hd, 1.0f);
        } else {
            uint32_t H = m->hp.n_head, KVH = m->hp.n_head_kv, HD = m->hp.head_dim;
            dispatch_gemv_ex(m, &L->attn_q, m->b_cur.gpu_va, m->b_q_full.gpu_va, H * HD * 2u, D, 1.0f, true);
            dispatch_gemv_ex(m, &L->attn_k, m->b_cur.gpu_va, m->b_k_cur.gpu_va,  KVH * HD,    D, 1.0f, false);
            dispatch_gemv_ex(m, &L->attn_v, m->b_cur.gpu_va, m->b_v_cur.gpu_va,  KVH * HD,    D, 1.0f, false);

            struct __attribute__((packed)) {
                uint64_t qf, ki, vi, qn, kn, ct, st, qo, go, kc, vc;
                uint32_t nh, nkvh, hd, nrot, pos;
            } ka_rp = {
                m->b_q_full.gpu_va, m->b_k_cur.gpu_va, m->b_v_cur.gpu_va,
                L->attn_q_norm.buf.gpu_va, L->attn_k_norm.buf.gpu_va,
                m->b_cos.gpu_va, m->b_sin.gpu_va,
                m->b_q_rot.gpu_va, m->b_q_gate.gpu_va,
                L->k_cache.gpu_va, L->v_cache.gpu_va,
                H, KVH, HD, m->hp.n_rot, pos
            };
            gzla_kfd_dispatch_async(&m->kfd, m->k_qsa_rope.kernel_object,
                                    m->k_qsa_rope.group_segment_size, m->k_qsa_rope.private_segment_size,
                                    (H + KVH) * 32u, 1, 1, 32, 1, 1, &ka_rp, sizeof(ka_rp), NULL);

            struct __attribute__((packed)) {
                uint64_t q, g, kc, vc, out; uint32_t nh, nkvh, hd, sl; float inv_sd; uint32_t pad;
            } ka_at = {
                m->b_q_rot.gpu_va, m->b_q_gate.gpu_va, L->k_cache.gpu_va, L->v_cache.gpu_va,
                m->b_attn_out.gpu_va, H, KVH, HD, pos + 1u, 1.0f / sqrtf((float)HD), 0
            };
            gzla_kfd_dispatch_async(&m->kfd, m->k_qsa_attn.kernel_object,
                                    m->k_qsa_attn.group_segment_size, m->k_qsa_attn.private_segment_size,
                                    H * 256u, 1, 1, 256, 1, 1, &ka_at, sizeof(ka_at), NULL);

            dispatch_gemv(m, &L->attn_output, m->b_attn_out.gpu_va, m->b_block_out.gpu_va, D, H * HD, 1.0f);
        }

        if (prof) { PROF_SYNC(); double dt = now_sec() - pt0; if (L->is_linear) p_gdn += dt; else p_qsa += dt; pt0 = now_sec(); }

        /* 4d+4e. FUSED HC combine after token mixer + grouped RMSNorm for MoE FFN */
        dispatch_hc_combine_and_norm(m, &L->hc_ffn_norm);
        dispatch_hc_mix_prenormed(m, &L->hc_ffn_down_inject, &L->hc_ffn_up, down_inj_rows);
        if (prof) { PROF_SYNC(); p_hc += now_sec() - pt0; pt0 = now_sec(); }

        /* 4f. MoE Router + Overlapped Shared-Expert Gate+Up+SwiGLU + Fused Top-K Softmax */
        dispatch_gemv_ex(m, &L->ffn_gate_inp, m->b_cur.gpu_va, m->b_router.gpu_va, m->hp.n_expert, D, 1.0f, true);
        if (L->ffn_gate_shexp.type == GGML_TYPE_Q4_0 && L->ffn_up_shexp.type == GGML_TYPE_Q4_0 && (D % 1024u) == 0) {
            struct __attribute__((packed)) { uint64_t wg, wu, x, act; uint32_t F, K; } ka_sgu = {
                L->ffn_gate_shexp.buf.gpu_va, L->ffn_up_shexp.buf.gpu_va, m->b_cur.gpu_va, m->b_sh_act.gpu_va, F, D
            };
            gzla_kfd_dispatch_ex(&m->kfd, m->k_sh_gate_up.kernel_object,
                                 m->k_sh_gate_up.group_segment_size, m->k_sh_gate_up.private_segment_size,
                                 ((F + 7u) / 8u) * 256u, 1, 1, 256, 1, 1, &ka_sgu, sizeof(ka_sgu), false, false, NULL);
        } else {
            dispatch_gemv_ex(m, &L->ffn_gate_shexp, m->b_cur.gpu_va, m->b_sh_gate_v.gpu_va, F, D, 1.0f, false);
            dispatch_gemv_ex(m, &L->ffn_up_shexp,   m->b_cur.gpu_va, m->b_sh_up_v.gpu_va,   F, D, 1.0f, false);
            struct __attribute__((packed)) { uint64_t g, u, o; uint32_t N, pad; } ka_sw = {
                m->b_sh_gate_v.gpu_va, m->b_sh_up_v.gpu_va, m->b_sh_act.gpu_va, F, 0
            };
            gzla_kfd_dispatch_async(&m->kfd, m->k_swiglu.kernel_object,
                                    m->k_swiglu.group_segment_size, m->k_swiglu.private_segment_size,
                                    ((F + 255u) / 256u) * 256u, 1, 1, 256, 1, 1, &ka_sw, sizeof(ka_sw), NULL);
        }
        struct __attribute__((packed)) {
            uint64_t rl, wsh, x, eids, ew, shg; uint32_t ne, tk, K, pad;
        } ka_tk = {
            m->b_router.gpu_va, L->ffn_gate_inp_shexp.buf.gpu_va, m->b_cur.gpu_va,
            m->b_exp_ids.gpu_va, m->b_exp_w.gpu_va, m->b_sh_gate.gpu_va,
            m->hp.n_expert, m->hp.n_expert_used, D, 0
        };
        gzla_kfd_dispatch_async(&m->kfd, m->k_moe_topk_shexp.kernel_object,
                                m->k_moe_topk_shexp.group_segment_size, m->k_moe_topk_shexp.private_segment_size,
                                32u, 1, 1, 32, 1, 1, &ka_tk, sizeof(ka_tk), NULL);

        if (prof) { PROF_SYNC(); p_moe_r += now_sec() - pt0; pt0 = now_sec(); }
        /* 4g. Fused top-K expert Gate + Up + SwiGLU overlapped with Shared Expert Down */
        dispatch_moe_gate_up_decode(m, L);
        dispatch_gemv_ex(m, &L->ffn_down_shexp, m->b_sh_act.gpu_va, m->b_sh_down.gpu_va, D, F, 1.0f, false);

        if (prof) { PROF_SYNC(); p_moe_gu += now_sec() - pt0; pt0 = now_sec(); }
        if (prof) { p_sh += 0.0; }
        /* 4i. Fused top-K expert Down + Weighted Sum + Shared Expert Add */
        dispatch_moe_down_decode(m, L);

        if (prof) { PROF_SYNC(); p_moe_d += now_sec() - pt0; pt0 = now_sec(); }
        /* 4j. FUSED HC combine after MoE FFN + next layer's (or head's) grouped RMSNorm */
        if (il + 1u < m->hp.n_layer && !m->layers[il + 1u].is_ple) {
            dispatch_hc_combine_and_norm(m, &m->layers[il + 1u].hc_attn_norm);
            xn_ready = true;
        } else if (il + 1u == m->hp.n_layer && compute_logits) {
            dispatch_hc_combine_and_norm(m, &m->output_hc_norm);
            xn_ready = true;
        } else {
            dispatch_hc_combine(m);
            xn_ready = false;
        }
        if (prof) { PROF_SYNC(); p_hc += now_sec() - pt0; }

        if (dbg && (il <= 6 || il == m->hp.n_layer - 1u)) {
            struct __attribute__((packed)) { uint64_t x; uint32_t N; uint32_t pad; } ka_s = { m->b_cur.gpu_va, 0, 0 };
            gzla_kfd_dispatch_async(&m->kfd, m->k_silu.kernel_object, m->k_silu.group_segment_size, m->k_silu.private_segment_size, 32u, 1, 1, 32, 1, 1, &ka_s, sizeof(ka_s), m->kfd.signal);
            gzla_kfd_wait_signal(m->kfd.signal, 5000000);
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
        if (xn_ready) dispatch_hc_mix_prenormed(m, &m->output_hc_down, &m->output_hc_up, m->hp.hc_lowrank);
        else          dispatch_hc_mix(m, &m->output_hc_norm, &m->output_hc_down, &m->output_hc_up, m->hp.hc_lowrank);
        if (prof) { PROF_SYNC(); p_hc += now_sec() - pt0; pt0 = now_sec(); }
        dispatch_lm_head(m, m->b_cur.gpu_va, m->b_logits.gpu_va, gpu_argmax ? NULL : m->kfd.signal);
        if (gpu_argmax) {
            struct __attribute__((packed)) { uint64_t l, pv, pi; uint32_t N; uint32_t pad; } ka_a1 = {
                m->b_logits.gpu_va, m->b_arg_val.gpu_va, m->b_arg_idx.gpu_va, m->hp.vocab_size, 0
            };
            gzla_kfd_dispatch_async(&m->kfd, m->k_argmax1.kernel_object,
                                    m->k_argmax1.group_segment_size, m->k_argmax1.private_segment_size,
                                    128u * 256u, 1, 1, 256, 1, 1, &ka_a1, sizeof(ka_a1), NULL);
            struct __attribute__((packed)) { uint64_t pv, pi, out; uint32_t M; uint32_t pad; } ka_a2 = {
                m->b_arg_val.gpu_va, m->b_arg_idx.gpu_va, m->b_arg_out.gpu_va, 128u, 0
            };
            gzla_kfd_dispatch_async(&m->kfd, m->k_argmax2.kernel_object,
                                    m->k_argmax2.group_segment_size, m->k_argmax2.private_segment_size,
                                    32u, 1, 1, 32, 1, 1, &ka_a2, sizeof(ka_a2), m->kfd.signal);
        }
    } else {
        /* Signal completion on last op with a lightweight silu(N=0) barrier */
        struct __attribute__((packed)) { uint64_t x; uint32_t N; uint32_t pad; } ka_sync = { m->b_cur.gpu_va, 0, 0 };
        gzla_kfd_dispatch_async(&m->kfd, m->k_silu.kernel_object,
                                m->k_silu.group_segment_size, m->k_silu.private_segment_size,
                                32u, 1, 1, 32, 1, 1, &ka_sync, sizeof(ka_sync), m->kfd.signal);
    }

    if (gzla_kfd_wait_signal(m->kfd.signal, 30000000) != 0) {
        fprintf(stderr, "[qwen4] GPU forward pass timed out at pos=%u!\n", pos);
        return NULL;
    }
    if (m->mtp.loaded && compute_logits) {
        if (m->mtp.b_hidden_hc.ptr && m->b_res_hc.ptr) {
            gzla_kfd_flush_cpu_cache(m->b_res_hc.ptr, (size_t)HC_D * sizeof(float));
            memcpy(m->mtp.b_hidden_hc.ptr, m->b_res_hc.ptr, (size_t)HC_D * sizeof(float));
            gzla_kfd_flush_cpu_cache(m->mtp.b_hidden_hc.ptr, (size_t)HC_D * sizeof(float));
        }
        if (m->mtp.b_hidden_in.ptr && m->b_cur.ptr) {
            gzla_kfd_flush_cpu_cache(m->b_cur.ptr, (size_t)D * sizeof(float));
            memcpy(m->mtp.b_hidden_in.ptr, m->b_cur.ptr, (size_t)D * sizeof(float));
            gzla_kfd_flush_cpu_cache(m->mtp.b_hidden_in.ptr, (size_t)D * sizeof(float));
        }
    }
    if (prof) {
        p_lm = now_sec() - pt0;
        double tot = p_ple + p_hc + p_gdn + p_qsa + p_moe_r + p_moe_gu + p_sh + p_moe_d + p_lm;
        printf("\n[prof pos=%u] total=%.2fms | HC=%.2f GDN=%.2f QSA=%.2f Router=%.2f MoE_GU=%.2f ShExp=%.2f MoE_Down=%.2f PLE=%.2f LM_Q6K=%.2f\n",
               pos, tot*1e3, p_hc*1e3, p_gdn*1e3, p_qsa*1e3, p_moe_r*1e3, p_moe_gu*1e3, p_sh*1e3, p_moe_d*1e3, p_ple*1e3, p_lm*1e3);
    }
    #undef PROF_SYNC
    return compute_logits ? (const float *)m->b_logits.ptr : NULL;
}

const float *gzla_qwen4_forward(gzla_qwen4_t *m, int32_t token_id, bool compute_logits) {
    return qwen4_forward_impl(m, token_id, compute_logits, false);
}

int32_t gzla_qwen4_forward_argmax(gzla_qwen4_t *m, int32_t token_id) {
    if (!qwen4_forward_impl(m, token_id, true, true)) return -1;
    return *((const volatile int32_t *)m->b_arg_out.ptr);
}

static void dispatch_gemm_ex(gzla_qwen4_t *m, const gzla_gpu_weight_t *w,
                             uint64_t x_va, uint64_t y_va,
                             uint32_t M, uint32_t K, uint32_t T, float scale_out, bool barrier) {
    uint32_t gx = ((M + 63u) / 64u) * 128u;
    uint32_t gy = (T + 63u) / 64u;
    if (w->type == GGML_TYPE_Q4_0) {
        struct __attribute__((packed)) { uint64_t w, x, y; uint32_t M, K, T; float s; } ka = {
            w->buf.gpu_va, x_va, y_va, M, K, T, scale_out
        };
        gzla_kfd_dispatch_ex(&m->kfd, m->k_pf_gemm_q4.kernel_object,
                             m->k_pf_gemm_q4.group_segment_size, m->k_pf_gemm_q4.private_segment_size,
                             gx, gy, 1, 128, 1, 1, &ka, sizeof(ka), barrier, false, NULL);
    } else if (w->type == GGML_TYPE_Q4_1) {
        struct __attribute__((packed)) { uint64_t w, x, y; uint32_t M, K, T; float s; } ka = {
            w->buf.gpu_va, x_va, y_va, M, K, T, scale_out
        };
        gzla_kfd_dispatch_ex(&m->kfd, m->k_pf_gemm_q4a.kernel_object,
                             m->k_pf_gemm_q4a.group_segment_size, m->k_pf_gemm_q4a.private_segment_size,
                             gx, gy, 1, 128, 1, 1, &ka, sizeof(ka), barrier, false, NULL);
    } else if (w->type == GGML_TYPE_Q8_0) {
        struct __attribute__((packed)) { uint64_t w, x, y; uint32_t M, K, T; float s; } ka = {
            w->buf.gpu_va, x_va, y_va, M, K, T, scale_out
        };
        gzla_kfd_dispatch_ex(&m->kfd, m->k_pf_gemm_q8_0.kernel_object,
                             m->k_pf_gemm_q8_0.group_segment_size, m->k_pf_gemm_q8_0.private_segment_size,
                             gx, gy, 1, 128, 1, 1, &ka, sizeof(ka), barrier, false, NULL);
    } else if (w->type == GGML_TYPE_F32) {
        struct __attribute__((packed)) { uint64_t w, x, y; uint32_t M, K, T; float s; } ka = {
            w->buf.gpu_va, x_va, y_va, M, K, T, scale_out
        };
        gzla_kfd_dispatch_ex(&m->kfd, m->k_pf_gemm_f32.kernel_object,
                             m->k_pf_gemm_f32.group_segment_size, m->k_pf_gemm_f32.private_segment_size,
                             gx, gy, 1, 128, 1, 1, &ka, sizeof(ka), barrier, false, NULL);
    } else {
        static bool warned = false;
        if (!warned) {
            fprintf(stderr, "[qwen4] WARNING: dispatch_gemm_ex unsupported weight type=%u (M=%u K=%u T=%u)\n",
                    w->type, M, K, T);
            warned = true;
        }
    }
}

static void dispatch_moe_gate_up_prefill(gzla_qwen4_t *m, const gzla_qwen4_layer_t *L) {
    uint32_t D = m->hp.n_embd, F = m->hp.n_ff_exp;
    struct __attribute__((packed)) {
        uint64_t wg, wu, x, eoff, sorted, act; uint32_t F, K, tk, pad;
    } ka_mgu = {
        L->ffn_gate_exps.buf.gpu_va, L->ffn_up_exps.buf.gpu_va, m->pb_cur.gpu_va,
        m->pb_exp_off.gpu_va, m->pb_sorted.gpu_va, m->pb_exp_act.gpu_va, F, D, m->hp.n_expert_used, 0
    };
    const gzla_kernel_t *k = &m->k_pf_moe_gu;
    if (L->ffn_gate_exps.type == GGML_TYPE_Q8_0)      k = &m->k_pf_moe_gu_q8_0;
    else if (L->ffn_gate_exps.type == GGML_TYPE_Q4_K) k = &m->k_pf_moe_gu_q4k;
    else if (L->ffn_gate_exps.type == GGML_TYPE_Q5_K) k = &m->k_pf_moe_gu_q5k;
    gzla_kfd_dispatch_async(&m->kfd, k->kernel_object, k->group_segment_size, k->private_segment_size,
                            ((F + 63u) / 64u) * 128u, m->hp.n_expert, 1, 128, 1, 1, &ka_mgu, sizeof(ka_mgu), NULL);
}

static void dispatch_moe_down_prefill(gzla_qwen4_t *m, const gzla_qwen4_layer_t *L) {
    uint32_t D = m->hp.n_embd, F = m->hp.n_ff_exp;
    struct __attribute__((packed)) { uint64_t wd, act, eoff, sorted, dout; uint32_t D, F; } ka_md = {
        L->ffn_down_exps.buf.gpu_va, m->pb_exp_act.gpu_va, m->pb_exp_off.gpu_va,
        m->pb_sorted.gpu_va, m->pb_exp_down.gpu_va, D, F
    };
    const gzla_kernel_t *k = &m->k_pf_moe_dn_q4a;
    if (L->ffn_down_exps.type == GGML_TYPE_Q4_0)      k = &m->k_pf_moe_dn_q4;
    else if (L->ffn_down_exps.type == GGML_TYPE_Q8_0) k = &m->k_pf_moe_dn_q8_0;
    else if (L->ffn_down_exps.type == GGML_TYPE_Q5_1) k = &m->k_pf_moe_dn_q5_1;
    gzla_kfd_dispatch_async(&m->kfd, k->kernel_object, k->group_segment_size, k->private_segment_size,
                            ((D + 63u) / 64u) * 128u, m->hp.n_expert, 1, 128, 1, 1, &ka_md, sizeof(ka_md), NULL);
}

static void dispatch_hc_mix_batch(gzla_qwen4_t *m,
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
    gzla_kfd_dispatch_async(&m->kfd, m->k_pf_hc_norm.kernel_object,
                            m->k_pf_hc_norm.group_segment_size, m->k_pf_hc_norm.private_segment_size,
                            m->hp.hc_count * 256u, T, 1, 256, 1, 1, &ka_n, sizeof(ka_n), NULL);
    dispatch_gemm_ex(m, w_down, m->pb_xn.gpu_va, m->pb_lo_inj.gpu_va, down_rows, HC_D, T, inv_hc, true);
    struct __attribute__((packed)) { uint64_t s, d; uint32_t st, N; } ka_se = {
        m->pb_lo_inj.gpu_va, m->pb_lo_silu.gpu_va, down_rows, m->hp.hc_lowrank
    };
    gzla_kfd_dispatch_async(&m->kfd, m->k_pf_silu_ext.kernel_object,
                            m->k_pf_silu_ext.group_segment_size, m->k_pf_silu_ext.private_segment_size,
                            ((m->hp.hc_lowrank + 255u) / 256u) * 256u, T, 1, 256, 1, 1, &ka_se, sizeof(ka_se), NULL);
    dispatch_gemm_ex(m, w_up, m->pb_lo_silu.gpu_va, m->pb_hc_gate.gpu_va, HC_D, m->hp.hc_lowrank, T, 1.0f, true);
    struct __attribute__((packed)) { uint64_t xn, g, out; uint32_t D, pad; } ka_p = {
        m->pb_xn.gpu_va, m->pb_hc_gate.gpu_va, m->pb_cur.gpu_va, D, 0
    };
    gzla_kfd_dispatch_async(&m->kfd, m->k_pf_hc_pre.kernel_object,
                            m->k_pf_hc_pre.group_segment_size, m->k_pf_hc_pre.private_segment_size,
                            ((D + 255u) / 256u) * 256u, T, 1, 256, 1, 1, &ka_p, sizeof(ka_p), NULL);
}

static void dispatch_hc_combine_batch(gzla_qwen4_t *m, uint32_t down_rows, uint32_t T) {
    uint32_t D = m->hp.n_embd;
    uint32_t HC_D = m->hp.hc_count * D;
    struct __attribute__((packed)) { uint64_t r, b, li; uint32_t D, io, is, pad; } ka = {
        m->pb_res_hc.gpu_va, m->pb_block_out.gpu_va, m->pb_lo_inj.gpu_va,
        D, m->hp.hc_lowrank, down_rows, 0
    };
    gzla_kfd_dispatch_async(&m->kfd, m->k_pf_hc_post.kernel_object,
                            m->k_pf_hc_post.group_segment_size, m->k_pf_hc_post.private_segment_size,
                            ((HC_D + 255u) / 256u) * 256u, T, 1, 256, 1, 1, &ka, sizeof(ka), NULL);
}

static const float *qwen4_prefill_chunk(gzla_qwen4_t *m, const int32_t *tokens, uint32_t T, bool compute_logits) {
    uint32_t pos0 = m->tok_pos;
    if (pos0 + T > m->max_ctx) {
        fprintf(stderr, "[qwen4] context limit %u exceeded\n", m->max_ctx);
        return NULL;
    }
    uint32_t D = m->hp.n_embd;
    uint32_t F = m->hp.n_ff_exp;
    uint32_t HC_D = m->hp.hc_count * D;
    uint32_t down_inj_rows = m->hp.hc_lowrank + m->hp.hc_count;

    /* 1. Host gather T embeddings + T PLE rows + T RoPE cos/sin tables */
    float *res_hc = (float *)m->pb_res_hc.ptr;
    size_t tok_row_bytes = gzla_gguf_row_bytes(m->t_tok_embd->type, D);
    float *ple_out = (float *)m->pb_ple_emb.ptr;
    size_t ple_row_bytes = m->t_ple_embd ? gzla_gguf_row_bytes(m->t_ple_embd->type, m->hp.ple_head_dim) : 0;
    uint32_t half_rot = m->hp.n_rot / 2u;
    double inv_freq[64];
    for (uint32_t i = 0; i < half_rot && i < 64u; i++) {
        inv_freq[i] = pow((double)m->hp.rope_freq_base, -2.0 * (double)i / (double)m->hp.n_rot);
    }
    float *cp = (float *)m->pb_cos.ptr;
    float *sp = (float *)m->pb_sin.ptr;

    for (uint32_t t = 0; t < T; t++) {
        uint32_t pos = pos0 + t;
        int32_t tok = tokens[t];
        m->tok_hist[pos] = tok;
        float *rh_t = res_hc + (size_t)t * HC_D;
        gzla_dequant_row(m->t_tok_embd->type,
                         (const uint8_t *)m->t_tok_embd->data + (size_t)tok * tok_row_bytes, rh_t, D);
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
            for (uint32_t n = 2; n <= m->hp.ple_ngram_size; n++) {
                uint64_t mixed = (uint64_t)ctx[0] * m->hp.ple_multipliers[0];
                for (uint32_t j = 1; j < n; j++) mixed ^= (uint64_t)ctx[j] * m->hp.ple_multipliers[j];
                uint32_t base = (n - 2u) * m->hp.ple_heads_per_ngram;
                for (uint32_t g = 0; g < m->hp.ple_heads_per_ngram; g++) {
                    uint32_t hi = base + g;
                    uint64_t row = (mixed % m->hp.ple_head_vocab_sizes[hi]) + m->hp.ple_head_offsets[hi];
                    gzla_dequant_row(m->t_ple_embd->type,
                                     (const uint8_t *)m->t_ple_embd->data + row * ple_row_bytes,
                                     pe_t + (size_t)hi * m->hp.ple_head_dim, m->hp.ple_head_dim);
                }
            }
        }
        for (uint32_t i = 0; i < half_rot; i++) {
            double ang  = (double)pos * inv_freq[i];
            cp[(size_t)t * half_rot + i] = (float)cos(ang);
            sp[(size_t)t * half_rot + i] = (float)sin(ang);
        }
    }
    m->tok_pos = pos0 + T;
    gzla_kfd_flush_cpu_cache(res_hc, (size_t)T * HC_D * sizeof(float));
    if (m->hp.ple_layer >= 0 && m->t_ple_embd) gzla_kfd_flush_cpu_cache(ple_out, (size_t)T * D * sizeof(float));
    gzla_kfd_flush_cpu_cache(cp, (size_t)T * half_rot * sizeof(float));
    gzla_kfd_flush_cpu_cache(sp, (size_t)T * half_rot * sizeof(float));

    /* 2. Queue all 40 layers asynchronously on /dev/kfd AQL ring */
    for (uint32_t il = 0; il < m->hp.n_layer; il++) {
        gzla_qwen4_layer_t *L = &m->layers[il];
        if (L->is_ple) {
            dispatch_gemm_ex(m, &L->ple_key,   m->pb_ple_emb.gpu_va, m->pb_ple_key.gpu_va, HC_D, D, T, 1.0f, true);
            dispatch_gemm_ex(m, &L->ple_value, m->pb_ple_emb.gpu_va, m->pb_ple_val.gpu_va, D,    D, T, 1.0f, false);
            struct __attribute__((packed)) {
                uint64_t k, v, r, nk, nq, nc, go, no; uint32_t D; float eps;
            } ka_pg = {
                m->pb_ple_key.gpu_va, m->pb_ple_val.gpu_va, m->pb_res_hc.gpu_va,
                L->ple_norm_key.buf.gpu_va, L->ple_norm_query.buf.gpu_va, L->ple_norm_conv.buf.gpu_va,
                m->pb_ple_gated.gpu_va, m->pb_ple_norm.gpu_va, D, m->hp.rms_norm_eps
            };
            gzla_kfd_dispatch_async(&m->kfd, m->k_pf_ple_gate.kernel_object,
                                    m->k_pf_ple_gate.group_segment_size, m->k_pf_ple_gate.private_segment_size,
                                    m->hp.hc_count * 32u, T, 1, 32, 1, 1, &ka_pg, sizeof(ka_pg), NULL);
            struct __attribute__((packed)) { uint64_t n, g, st, w, r; uint32_t C, T; } ka_pc = {
                m->pb_ple_norm.gpu_va, m->pb_ple_gated.gpu_va, L->ple_conv_state.gpu_va,
                L->ple_conv1d.buf.gpu_va, m->pb_res_hc.gpu_va, HC_D, T
            };
            gzla_kfd_dispatch_async(&m->kfd, m->k_pf_ple_conv.kernel_object,
                                    m->k_pf_ple_conv.group_segment_size, m->k_pf_ple_conv.private_segment_size,
                                    ((HC_D + 255u) / 256u) * 256u, 1, 1, 256, 1, 1, &ka_pc, sizeof(ka_pc), NULL);
        }

        dispatch_hc_mix_batch(m, &L->hc_attn_norm, &L->hc_attn_down_inject, &L->hc_attn_up, down_inj_rows, T);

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
                dispatch_gemm_ex(m, &L->attn_qkv_gate, m->pb_cur.gpu_va, m->pb_qkvz.gpu_va, qkvz_c, D, T, 1.0f, true);
            } else {
                dispatch_gemm_ex(m, &L->attn_qkv_gate, m->pb_cur.gpu_va, m->pb_qkvz.gpu_va,  conv_c,    D, T, 1.0f, true);
                dispatch_gemm_ex(m, &L->attn_gate,     m->pb_cur.gpu_va, m->pb_gdn_z.gpu_va, gdn_inner, D, T, 1.0f, false);
            }
            dispatch_gemm_ex(m, &L->ssm_beta_alpha, m->pb_cur.gpu_va, m->pb_ba.gpu_va, ba_c, D, T, 1.0f, false);
            struct __attribute__((packed)) {
                uint64_t in, st, w, out; uint32_t nqk; float eps; uint32_t T, in_s, cc, pad;
            } ka_cl = {
                m->pb_qkvz.gpu_va, L->gdn_conv_state.gpu_va, L->ssm_conv1d.buf.gpu_va, m->pb_conv_out.gpu_va,
                n_kh * 2u, m->hp.rms_norm_eps, T, in_stride, conv_c, 0
            };
            gzla_kfd_dispatch_async(&m->kfd, m->k_pf_gdn_conv.kernel_object,
                                    m->k_pf_gdn_conv.group_segment_size, m->k_pf_gdn_conv.private_segment_size,
                                    (conv_c / hd) * 32u, 1, 1, 32, 1, 1, &ka_cl, sizeof(ka_cl), NULL);
            struct __attribute__((packed)) { uint64_t co, ba, dt, a, st, out; uint32_t nkh, nvh, T, pad; } ka_r = {
                m->pb_conv_out.gpu_va, m->pb_ba.gpu_va, L->ssm_dt.buf.gpu_va, L->ssm_a.buf.gpu_va,
                L->gdn_ssm_state.gpu_va, m->pb_gdn_out.gpu_va, n_kh, n_vh, T, 0
            };
            gzla_kfd_dispatch_async(&m->kfd, m->k_pf_gdn_rec.kernel_object,
                                    m->k_pf_gdn_rec.group_segment_size, m->k_pf_gdn_rec.private_segment_size,
                                    ((n_vh * hd + 3u) / 4u) * 128u, 1, 1, 128, 1, 1, &ka_r, sizeof(ka_r), NULL);
            struct __attribute__((packed)) {
                uint64_t ao, qkvz, sn, fo; uint32_t hd; float eps; uint32_t nvh, zs, zo, pad;
            } ka_gn = {
                m->pb_gdn_out.gpu_va, z_va, L->ssm_norm.buf.gpu_va, m->pb_gdn_norm.gpu_va,
                hd, m->hp.rms_norm_eps, n_vh, z_stride, z_off, 0
            };
            gzla_kfd_dispatch_async(&m->kfd, m->k_pf_gdn_norm.kernel_object,
                                    m->k_pf_gdn_norm.group_segment_size, m->k_pf_gdn_norm.private_segment_size,
                                    n_vh * 32u, T, 1, 32, 1, 1, &ka_gn, sizeof(ka_gn), NULL);
            dispatch_gemm_ex(m, &L->ssm_out, m->pb_gdn_norm.gpu_va, m->pb_block_out.gpu_va, D, gdn_inner, T, 1.0f, true);
        } else {
            uint32_t H = m->hp.n_head, KVH = m->hp.n_head_kv, HD = m->hp.head_dim;
            uint32_t n_qgrp = ((H / KVH) + 7u) >> 3;
            dispatch_gemm_ex(m, &L->attn_q, m->pb_cur.gpu_va, m->pb_q_full.gpu_va, H * HD * 2u, D, T, 1.0f, true);
            dispatch_gemm_ex(m, &L->attn_k, m->pb_cur.gpu_va, m->pb_k_cur.gpu_va,  KVH * HD,    D, T, 1.0f, false);
            dispatch_gemm_ex(m, &L->attn_v, m->pb_cur.gpu_va, m->pb_v_cur.gpu_va,  KVH * HD,    D, T, 1.0f, false);
            struct __attribute__((packed)) {
                uint64_t qf, ki, vi, qn, kn, ct, st, qo, go, kc, vc;
                uint32_t nh, nkvh, hd, nrot, pos0, pad;
            } ka_rp = {
                m->pb_q_full.gpu_va, m->pb_k_cur.gpu_va, m->pb_v_cur.gpu_va,
                L->attn_q_norm.buf.gpu_va, L->attn_k_norm.buf.gpu_va,
                m->pb_cos.gpu_va, m->pb_sin.gpu_va,
                m->pb_q_rot.gpu_va, m->pb_q_gate.gpu_va,
                L->k_cache.gpu_va, L->v_cache.gpu_va,
                H, KVH, HD, m->hp.n_rot, pos0, 0
            };
            gzla_kfd_dispatch_async(&m->kfd, m->k_pf_qsa_rope.kernel_object,
                                    m->k_pf_qsa_rope.group_segment_size, m->k_pf_qsa_rope.private_segment_size,
                                    (H + KVH) * 32u, T, 1, 32, 1, 1, &ka_rp, sizeof(ka_rp), NULL);
            struct __attribute__((packed)) {
                uint64_t q, g, kc, vc, out; uint32_t nh, nkvh, hd, pos0, T; float inv_sd;
            } ka_at = {
                m->pb_q_rot.gpu_va, m->pb_q_gate.gpu_va, L->k_cache.gpu_va, L->v_cache.gpu_va,
                m->pb_attn_out.gpu_va, H, KVH, HD, pos0, T, 1.0f / sqrtf((float)HD)
            };
            gzla_kfd_dispatch_async(&m->kfd, m->k_pf_qsa_attn.kernel_object,
                                    m->k_pf_qsa_attn.group_segment_size, m->k_pf_qsa_attn.private_segment_size,
                                    KVH * n_qgrp * 512u, (T + 15u) / 16u, 1, 512, 1, 1, &ka_at, sizeof(ka_at), NULL);
            dispatch_gemm_ex(m, &L->attn_output, m->pb_attn_out.gpu_va, m->pb_block_out.gpu_va, D, H * HD, T, 1.0f, true);
        }

        dispatch_hc_combine_batch(m, down_inj_rows, T);
        dispatch_hc_mix_batch(m, &L->hc_ffn_norm, &L->hc_ffn_down_inject, &L->hc_ffn_up, down_inj_rows, T);

        /* MoE Router + Shared Expert Gate & Up (concurrent!) */
        dispatch_gemm_ex(m, &L->ffn_gate_inp,   m->pb_cur.gpu_va, m->pb_router.gpu_va, m->hp.n_expert, D, T, 1.0f, true);
        dispatch_gemm_ex(m, &L->ffn_gate_shexp, m->pb_cur.gpu_va, m->pb_sh_gv.gpu_va,  F,              D, T, 1.0f, false);
        dispatch_gemm_ex(m, &L->ffn_up_shexp,   m->pb_cur.gpu_va, m->pb_sh_uv.gpu_va,  F,              D, T, 1.0f, false);

        struct __attribute__((packed)) {
            uint64_t rl, wsh, x, eids, ew, shg; uint32_t ne, tk, K, pad;
        } ka_tk = {
            m->pb_router.gpu_va, L->ffn_gate_inp_shexp.buf.gpu_va, m->pb_cur.gpu_va,
            m->pb_exp_ids.gpu_va, m->pb_exp_w.gpu_va, m->pb_sh_gate.gpu_va,
            m->hp.n_expert, m->hp.n_expert_used, D, 0
        };
        gzla_kfd_dispatch_async(&m->kfd, m->k_pf_moe_topk.kernel_object,
                                m->k_pf_moe_topk.group_segment_size, m->k_pf_moe_topk.private_segment_size,
                                32u, T, 1, 32, 1, 1, &ka_tk, sizeof(ka_tk), NULL);
        struct __attribute__((packed)) { uint64_t g, u, o; uint32_t N, pad; } ka_sw = {
            m->pb_sh_gv.gpu_va, m->pb_sh_uv.gpu_va, m->pb_sh_act.gpu_va, T * F, 0
        };
        gzla_kfd_dispatch_ex(&m->kfd, m->k_pf_swiglu.kernel_object,
                             m->k_pf_swiglu.group_segment_size, m->k_pf_swiglu.private_segment_size,
                             ((T * F + 255u) / 256u) * 256u, 1, 1, 256, 1, 1, &ka_sw, sizeof(ka_sw), false, false, NULL);

        struct __attribute__((packed)) { uint64_t eids, eoff, sorted; uint32_t ns, ne; } ka_gr = {
            m->pb_exp_ids.gpu_va, m->pb_exp_off.gpu_va, m->pb_sorted.gpu_va, T * m->hp.n_expert_used, m->hp.n_expert
        };
        gzla_kfd_dispatch_async(&m->kfd, m->k_pf_moe_group.kernel_object,
                                m->k_pf_moe_group.group_segment_size, m->k_pf_moe_group.private_segment_size,
                                256u, 1, 1, 256, 1, 1, &ka_gr, sizeof(ka_gr), NULL);
        dispatch_gemm_ex(m, &L->ffn_down_shexp, m->pb_sh_act.gpu_va, m->pb_sh_down.gpu_va, D, F, T, 1.0f, false);

        dispatch_moe_gate_up_prefill(m, L);
        dispatch_moe_down_prefill(m, L);

        struct __attribute__((packed)) { uint64_t dout, ew, shd, shg, bout; uint32_t D, tk; } ka_mc = {
            m->pb_exp_down.gpu_va, m->pb_exp_w.gpu_va, m->pb_sh_down.gpu_va,
            m->pb_sh_gate.gpu_va, m->pb_block_out.gpu_va, D, m->hp.n_expert_used
        };
        gzla_kfd_dispatch_async(&m->kfd, m->k_pf_moe_comb.kernel_object,
                                m->k_pf_moe_comb.group_segment_size, m->k_pf_moe_comb.private_segment_size,
                                ((D + 255u) / 256u) * 256u, T, 1, 256, 1, 1, &ka_mc, sizeof(ka_mc), NULL);

        dispatch_hc_combine_batch(m, down_inj_rows, T);
    }

    /* 3. Final head on last token only if compute_logits */
    if (compute_logits) {
        uint64_t last_res_va = m->pb_res_hc.gpu_va + (uint64_t)(T - 1u) * HC_D * 4u;
        struct __attribute__((packed)) { uint64_t x, w, out; uint32_t D; float eps; } ka_n = {
            last_res_va, m->output_hc_norm.buf.gpu_va, m->b_xn.gpu_va, D, m->hp.rms_norm_eps
        };
        gzla_kfd_dispatch_async(&m->kfd, m->k_hc_norm.kernel_object,
                                m->k_hc_norm.group_segment_size, m->k_hc_norm.private_segment_size,
                                m->hp.hc_count * 256u, 1, 1, 256, 1, 1, &ka_n, sizeof(ka_n), NULL);
        dispatch_hc_mix_prenormed(m, &m->output_hc_down, &m->output_hc_up, m->hp.hc_lowrank);
        dispatch_lm_head(m, m->b_cur.gpu_va, m->b_logits.gpu_va, m->kfd.signal);
    } else {
        struct __attribute__((packed)) { uint64_t x; uint32_t N, pad; } ka_sync = { m->b_cur.gpu_va, 0, 0 };
        gzla_kfd_dispatch_async(&m->kfd, m->k_silu.kernel_object,
                                m->k_silu.group_segment_size, m->k_silu.private_segment_size,
                                32u, 1, 1, 32, 1, 1, &ka_sync, sizeof(ka_sync), m->kfd.signal);
    }
    if (gzla_kfd_wait_signal(m->kfd.signal, 120000000) != 0) {
        fprintf(stderr, "[qwen4] GPU prefill chunk timed out at pos0=%u T=%u!\n", pos0, T);
        return NULL;
    }
    if (m->mtp.loaded && compute_logits) {
        if (m->mtp.b_hidden_hc.ptr && m->pb_res_hc.ptr) {
            const float *last_hc = (const float *)m->pb_res_hc.ptr + (size_t)(T - 1u) * HC_D;
            gzla_kfd_flush_cpu_cache(last_hc, (size_t)HC_D * sizeof(float));
            memcpy(m->mtp.b_hidden_hc.ptr, last_hc, (size_t)HC_D * sizeof(float));
            gzla_kfd_flush_cpu_cache(m->mtp.b_hidden_hc.ptr, (size_t)HC_D * sizeof(float));
        }
        if (m->mtp.b_hidden_in.ptr && m->b_cur.ptr) {
            gzla_kfd_flush_cpu_cache(m->b_cur.ptr, (size_t)D * sizeof(float));
            memcpy(m->mtp.b_hidden_in.ptr, m->b_cur.ptr, (size_t)D * sizeof(float));
            gzla_kfd_flush_cpu_cache(m->mtp.b_hidden_in.ptr, (size_t)D * sizeof(float));
        }
    }
    return compute_logits ? (const float *)m->b_logits.ptr : NULL;
}

const float *gzla_qwen4_prefill(gzla_qwen4_t *m, const int32_t *tokens, uint32_t n_tokens, bool compute_logits) {
    if (n_tokens == 0) return NULL;
    if (n_tokens == 1) return gzla_qwen4_forward(m, tokens[0], compute_logits);
    const float *logits = NULL;
    uint32_t done = 0;
    while (done < n_tokens) {
        uint32_t rem = n_tokens - done;
        uint32_t chunk = (rem > Q4_BATCH_MAX) ? Q4_BATCH_MAX : rem;
        bool last = (done + chunk == n_tokens);
        if (chunk == 1) {
            logits = gzla_qwen4_forward(m, tokens[done], last && compute_logits);
        } else {
            logits = qwen4_prefill_chunk(m, tokens + done, chunk, last && compute_logits);
        }
        if (last && compute_logits && !logits) return NULL;
        done += chunk;
    }
    return logits;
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

int gzla_mtp_inspect_gguf(const char *mtp_gguf_path, gzla_mtp_info_t *info, bool verbose) {
    if (!mtp_gguf_path || !info) return -1;
    memset(info, 0, sizeof(*info));

    gzla_gguf_t g;
    if (gzla_gguf_open(mtp_gguf_path, &g) != 0) return -1;

    info->n_tensors = g.n_tensors;
    info->blk_idx = -1;
    bool saw_mtp_prefix = false;
    bool saw_blk0 = false;
    bool saw_blk_hi = false;

    if (verbose) {
        printf("[mtp] GGUF=%s arch=%s n_tensors=%u D=%u H=%u KVH=%u HD=%u E=%u\n",
               mtp_gguf_path, g.hp.arch, g.n_tensors, g.hp.n_embd,
               g.hp.n_head, g.hp.n_head_kv, g.hp.head_dim, g.hp.n_expert);
    }

    for (uint32_t i = 0; i < g.n_tensors; i++) {
        const gzla_gguf_tensor_t *t = &g.tensors[i];
        info->total_bytes += t->nbytes;
        if (t->type == GGML_TYPE_Q8_0) info->n_q8_0++;
        else if (t->type == GGML_TYPE_Q4_0) info->n_q4_0++;
        else if (t->type == GGML_TYPE_F32) info->n_f32++;
        else if (t->type == GGML_TYPE_F16 || t->type == GGML_TYPE_BF16) info->n_f16_bf16++;
        else info->n_other++;

        const char *nm = t->name;
        if (strncmp(nm, "mtp.", 4) == 0 || strstr(nm, ".mtp.") != NULL) {
            saw_mtp_prefix = true;
            if (strncmp(nm, "mtp.blk.0.", 10) == 0 && info->blk_prefix[0] == '\0') {
                info->blk_idx = 0;
                snprintf(info->blk_prefix, sizeof(info->blk_prefix), "mtp.blk.0.");
            }
        }
        if (strncmp(nm, "blk.", 4) == 0) {
            char *endp = NULL;
            long bidx = strtol(nm + 4, &endp, 10);
            if (endp && *endp == '.') {
                if (bidx == 0) saw_blk0 = true;
                else saw_blk_hi = true;
                if (info->blk_prefix[0] == '\0') {
                    info->blk_idx = (int32_t)bidx;
                    snprintf(info->blk_prefix, sizeof(info->blk_prefix), "blk.%ld.", bidx);
                }
            }
        }

        if (strstr(nm, "eh_proj") || strstr(nm, "mtp.fc") || strstr(nm, "shared_head") ||
            (strstr(nm, "fc.weight") && strstr(nm, "mtp"))) {
            info->has_eh_proj = true;
            snprintf(info->eh_proj_name, sizeof(info->eh_proj_name), "%s", nm);
        }
        if (strstr(nm, "enorm") || strstr(nm, "pre_fc_norm_embedding") || strstr(nm, "tok_norm")) {
            info->has_enorm = true;
            snprintf(info->enorm_name, sizeof(info->enorm_name), "%s", nm);
        }
        if (strstr(nm, "hnorm") || strstr(nm, "pre_fc_norm_hidden") || strstr(nm, "hidden_norm")) {
            info->has_hnorm = true;
            snprintf(info->hnorm_name, sizeof(info->hnorm_name), "%s", nm);
            if (g.hp.n_embd > 0 && t->ne[0] == (uint64_t)g.hp.n_embd * (g.hp.hc_count ? g.hp.hc_count : 4u)) {
                info->hnorm_is_hc = true;
            }
        }
        if (strstr(nm, "hc_head_norm") || strstr(nm, "hc_head_down") || strstr(nm, "hc_head_up")) {
            info->has_hc_head = true;
        }
        if (strstr(nm, "output_norm") || strstr(nm, "final_norm") ||
            (strstr(nm, "mtp") && strstr(nm, "norm.weight") && !strstr(nm, "pre_fc") && !strstr(nm, "attn") && !strstr(nm, "hc_"))) {
            info->has_final_norm = true;
            snprintf(info->final_norm_name, sizeof(info->final_norm_name), "%s", nm);
        }
        if (strstr(nm, "attn_q.") || strstr(nm, "attn_output.")) info->has_attn = true;
        if (strstr(nm, "ffn_gate_exps") || strstr(nm, "ffn_gate_inp")) info->has_moe = true;
        if (strstr(nm, "hc_attn") || strstr(nm, "hc_ffn")) info->has_hc = true;

        if (verbose) {
            printf("  [%3u] %-48s %-5s [", i, nm, ggml_type_name(t->type));
            for (uint32_t d = 0; d < t->ndims; d++) {
                printf("%s%llu", d ? " x " : "", (unsigned long long)t->ne[d]);
            }
            printf("] (%zu B)\n", t->nbytes);
        }
    }

    if (saw_mtp_prefix) info->schema = GZLA_MTP_SCHEMA_PREFIXED;
    else if (saw_blk_hi) info->schema = GZLA_MTP_SCHEMA_BLK_NEXT;
    else if (saw_blk0)   info->schema = GZLA_MTP_SCHEMA_BLK0;
    else                 info->schema = GZLA_MTP_SCHEMA_UNKNOWN;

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

    gzla_gguf_close(&g);
    return 0;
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
    if (mtp_hp->n_embd != 0 && mtp_hp->n_embd != base_hp->n_embd) {
        if (err_buf && err_cap) snprintf(err_buf, err_cap, "embedding_length mismatch: mtp=%u != base=%u",
                                         mtp_hp->n_embd, base_hp->n_embd);
        return -1;
    }
    if (mtp_hp->n_head != 0 && mtp_hp->n_head != base_hp->n_head) {
        if (err_buf && err_cap) snprintf(err_buf, err_cap, "head_count mismatch: mtp=%u != base=%u",
                                         mtp_hp->n_head, base_hp->n_head);
        return -1;
    }
    if (mtp_hp->n_head_kv != 0 && mtp_hp->n_head_kv != base_hp->n_head_kv) {
        if (err_buf && err_cap) snprintf(err_buf, err_cap, "head_count_kv mismatch: mtp=%u != base=%u",
                                         mtp_hp->n_head_kv, base_hp->n_head_kv);
        return -1;
    }
    if (mtp_hp->head_dim != 0 && mtp_hp->head_dim != base_hp->head_dim) {
        if (err_buf && err_cap) snprintf(err_buf, err_cap, "head_dim mismatch: mtp=%u != base=%u",
                                         mtp_hp->head_dim, base_hp->head_dim);
        return -1;
    }
    if (mtp_hp->n_expert != 0 && mtp_hp->n_expert != base_hp->n_expert) {
        if (err_buf && err_cap) snprintf(err_buf, err_cap, "expert_count mismatch: mtp=%u != base=%u",
                                         mtp_hp->n_expert, base_hp->n_expert);
        return -1;
    }
    if (mtp_hp->n_expert_used != 0 && mtp_hp->n_expert_used != base_hp->n_expert_used) {
        if (err_buf && err_cap) snprintf(err_buf, err_cap, "expert_used_count mismatch: mtp=%u != base=%u",
                                         mtp_hp->n_expert_used, base_hp->n_expert_used);
        return -1;
    }
    if (mtp_hp->n_ff_exp != 0 && mtp_hp->n_ff_exp != base_hp->n_ff_exp) {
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
    if (!m || !m->mtp.loaded) return;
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
}

int gzla_qwen4_mtp_load(gzla_qwen4_t *m, const char *mtp_gguf_path, uint32_t n_draft) {
    if (!m || !mtp_gguf_path) return -1;
    if (m->mtp.loaded) gzla_qwen4_mtp_free(m);
    if (n_draft == 0) n_draft = 3u;
    if (n_draft > Q4_MTP_MAX_DRAFT) n_draft = Q4_MTP_MAX_DRAFT;

    double t0 = now_sec();
    gzla_mtp_t *mtp = &m->mtp;
    if (gzla_mtp_inspect_gguf(mtp_gguf_path, &mtp->info, false) != 0) {
        fprintf(stderr, "[mtp] failed to inspect %s\n", mtp_gguf_path);
        return -1;
    }
    if (gzla_gguf_open(mtp_gguf_path, &mtp->gguf) != 0) {
        fprintf(stderr, "[mtp] failed to open %s\n", mtp_gguf_path);
        return -1;
    }
    char err[256] = {0};
    if (gzla_mtp_validate_compat(&m->hp, &mtp->gguf.hp, &mtp->info, err, sizeof(err)) != 0) {
        fprintf(stderr, "[mtp] incompatible draft GGUF %s: %s\n", mtp_gguf_path, err);
        gzla_qwen4_mtp_free(m);
        return -1;
    }

    const char *pfx = mtp->info.blk_prefix[0] ? mtp->info.blk_prefix : "blk.0.";
    uint32_t D = m->hp.n_embd;
    uint32_t HC_D = m->hp.hc_count * D;

    if (load_weight_tensor(&m->kfd, &mtp->gguf, mtp->info.enorm_name,   &mtp->enorm)   != 0 ||
        load_weight_tensor(&m->kfd, &mtp->gguf, mtp->info.hnorm_name,   &mtp->hnorm)   != 0 ||
        load_weight_tensor(&m->kfd, &mtp->gguf, mtp->info.eh_proj_name, &mtp->eh_proj) != 0) {
        gzla_qwen4_mtp_free(m); return -1;
    }
    const gzla_gguf_tensor_t *thn = gzla_gguf_find(&mtp->gguf, mtp->info.hnorm_name);
    mtp->hnorm_is_hc = (thn && thn->ne[0] == (uint64_t)HC_D);

    if (mtp->info.has_hc_head) {
        char n_hn[192], n_hd[192], n_hu[192];
        snprintf(n_hn, sizeof(n_hn), "%snextn.hc_head_norm.weight", pfx);
        snprintf(n_hd, sizeof(n_hd), "%snextn.hc_head_down.weight", pfx);
        snprintf(n_hu, sizeof(n_hu), "%snextn.hc_head_up.weight",   pfx);
        if (load_weight_tensor(&m->kfd, &mtp->gguf, n_hn, &mtp->hc_head_norm) == 0 &&
            load_weight_tensor(&m->kfd, &mtp->gguf, n_hd, &mtp->hc_head_down) == 0 &&
            load_weight_tensor(&m->kfd, &mtp->gguf, n_hu, &mtp->hc_head_up)   == 0) {
            mtp->has_hc_head = true;
        }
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
        if (gzla_gguf_find(&mtp->gguf, an) && load_weight_tensor(&m->kfd, &mtp->gguf, an, &mtp->attn_norm) == 0) {
            mtp->has_attn_norm = true;
        }
        snprintf(fn, sizeof(fn), "%sffn_norm.weight", pfx);
        if (gzla_gguf_find(&mtp->gguf, fn) && load_weight_tensor(&m->kfd, &mtp->gguf, fn, &mtp->ffn_norm) == 0) {
            mtp->has_ffn_norm = true;
        }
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

static void dispatch_hc_mix_any(gzla_qwen4_t *m,
                                const gzla_gpu_weight_t *w_norm,
                                const gzla_gpu_weight_t *w_down,
                                const gzla_gpu_weight_t *w_up,
                                uint32_t down_rows) {
    if (w_up->type == GGML_TYPE_Q4_0 && m->hp.hc_lowrank == 256u) {
        dispatch_hc_mix(m, w_norm, w_down, w_up, down_rows);
        return;
    }
    uint32_t D = m->hp.n_embd;
    uint32_t HC_D = m->hp.hc_count * D;
    float inv_hc = 1.0f / (float)m->hp.hc_count;
    struct __attribute__((packed)) { uint64_t x, w, out; uint32_t D; float eps; } ka_n = {
        m->b_res_hc.gpu_va, w_norm->buf.gpu_va, m->b_xn.gpu_va, D, m->hp.rms_norm_eps
    };
    gzla_kfd_dispatch_async(&m->kfd, m->k_hc_norm.kernel_object,
                            m->k_hc_norm.group_segment_size, m->k_hc_norm.private_segment_size,
                            m->hp.hc_count * 256u, 1, 1, 256, 1, 1, &ka_n, sizeof(ka_n), NULL);
    dispatch_gemv(m, w_down, m->b_xn.gpu_va, m->b_lo_inj.gpu_va, down_rows, HC_D, inv_hc);
    struct __attribute__((packed)) { uint64_t x; uint32_t N; uint32_t pad; } ka_s = {
        m->b_lo_inj.gpu_va, m->hp.hc_lowrank, 0
    };
    gzla_kfd_dispatch_async(&m->kfd, m->k_silu.kernel_object,
                            m->k_silu.group_segment_size, m->k_silu.private_segment_size,
                            ((m->hp.hc_lowrank + 255u) / 256u) * 256u, 1, 1, 256, 1, 1, &ka_s, sizeof(ka_s), NULL);
    dispatch_gemv(m, w_up, m->b_lo_inj.gpu_va, m->b_hc_gate.gpu_va, HC_D, m->hp.hc_lowrank, 1.0f);
    struct __attribute__((packed)) { uint64_t xn, g, out; uint32_t D; uint32_t pad; } ka_p = {
        m->b_xn.gpu_va, m->b_hc_gate.gpu_va, m->b_cur.gpu_va, D, 0
    };
    gzla_kfd_dispatch_async(&m->kfd, m->k_hc_pre_mix.kernel_object,
                            m->k_hc_pre_mix.group_segment_size, m->k_hc_pre_mix.private_segment_size,
                            ((D + 255u) / 256u) * 256u, 1, 1, 256, 1, 1, &ka_p, sizeof(ka_p), NULL);
}

static void dispatch_buf_copy(gzla_qwen4_t *m, uint64_t dst_va, uint64_t src_va, uint32_t n_floats, bool barrier) {
    struct __attribute__((packed)) { uint64_t dst, src; uint32_t N; uint32_t pad; } ka = { dst_va, src_va, n_floats, 0 };
    gzla_kfd_dispatch_ex(&m->kfd, m->k_buf_copy.kernel_object,
                         m->k_buf_copy.group_segment_size, m->k_buf_copy.private_segment_size,
                         ((n_floats + 255u) / 256u) * 256u, 1, 1, 256, 1, 1,
                         &ka, sizeof(ka), barrier, false, NULL);
}

static int32_t qwen4_mtp_draft_one(gzla_qwen4_t *m, int32_t token_id, uint32_t rope_pos) {
    gzla_mtp_t *mtp = &m->mtp;
    uint32_t kv_pos = mtp->kv_pos;
    if (kv_pos >= m->max_ctx) return -1;

    uint32_t D    = m->hp.n_embd;
    uint32_t F    = m->hp.n_ff_exp;
    uint32_t HC_D = m->hp.hc_count * D;
    uint32_t H    = m->hp.n_head, KVH = m->hp.n_head_kv, HD = m->hp.head_dim;
    uint32_t down_inj_rows = m->hp.hc_lowrank + m->hp.hc_count;

    /* 1. Gather token embedding from shared base table + compute RoPE for rope_pos */
    size_t tok_row_bytes = gzla_gguf_row_bytes(m->t_tok_embd->type, D);
    gzla_dequant_row(m->t_tok_embd->type,
                     (const uint8_t *)m->t_tok_embd->data + (size_t)token_id * tok_row_bytes,
                     (float *)mtp->b_tok_emb.ptr, D);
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
    gzla_kfd_dispatch_async(&m->kfd, m->k_hc_norm.kernel_object,
                            m->k_hc_norm.group_segment_size, m->k_hc_norm.private_segment_size,
                            256u, 1, 1, 256, 1, 1, &ka_en, sizeof(ka_en), NULL);
    struct __attribute__((packed)) { uint64_t x, w, out; uint32_t D; float eps; } ka_hn = {
        mtp->hnorm_is_hc ? mtp->b_hidden_hc.gpu_va : mtp->b_hidden_in.gpu_va,
        mtp->hnorm.buf.gpu_va, mtp->b_h_norm.gpu_va, D, m->hp.rms_norm_eps
    };
    gzla_kfd_dispatch_ex(&m->kfd, m->k_hc_norm.kernel_object,
                         m->k_hc_norm.group_segment_size, m->k_hc_norm.private_segment_size,
                         (mtp->hnorm_is_hc ? m->hp.hc_count : 1u) * 256u, 1, 1, 256, 1, 1,
                         &ka_hn, sizeof(ka_hn), false, false, NULL);
    struct __attribute__((packed)) { uint64_t e, h, o; uint32_t D, h_is_hc; } ka_cat = {
        mtp->b_e_norm.gpu_va, mtp->b_h_norm.gpu_va, mtp->b_concat_eh.gpu_va,
        D, mtp->hnorm_is_hc ? 1u : 0u
    };
    gzla_kfd_dispatch_async(&m->kfd, m->k_mtp_concat_eh.kernel_object,
                            m->k_mtp_concat_eh.group_segment_size, m->k_mtp_concat_eh.private_segment_size,
                            ((D + 255u) / 256u) * 256u, 1, 1, 256, 1, 1, &ka_cat, sizeof(ka_cat), NULL);
    dispatch_gemv(m, &mtp->eh_proj, mtp->b_concat_eh.gpu_va, m->b_cur.gpu_va, D, 2u * D, 1.0f);

    /* 3. MTP 1-layer QSA Full Attention + MoE FFN */
    gzla_qwen4_layer_t *L = &mtp->layer;
    if (mtp->info.has_hc) {
        struct __attribute__((packed)) { uint64_t s, d; uint32_t D, hc; } ka_bc = {
            m->b_cur.gpu_va, m->b_res_hc.gpu_va, D, m->hp.hc_count
        };
        gzla_kfd_dispatch_async(&m->kfd, m->k_mtp_broadcast_hc.kernel_object,
                                m->k_mtp_broadcast_hc.group_segment_size, m->k_mtp_broadcast_hc.private_segment_size,
                                ((HC_D + 255u) / 256u) * 256u, 1, 1, 256, 1, 1, &ka_bc, sizeof(ka_bc), NULL);
        dispatch_hc_mix_any(m, &L->hc_attn_norm, &L->hc_attn_down_inject, &L->hc_attn_up, down_inj_rows);
    } else {
        dispatch_buf_copy(m, mtp->b_hidden_in.gpu_va, m->b_cur.gpu_va, D, true);
        if (mtp->has_attn_norm) {
            struct __attribute__((packed)) { uint64_t x, w, out; uint32_t D; float eps; } ka_an = {
                mtp->b_hidden_in.gpu_va, mtp->attn_norm.buf.gpu_va, m->b_cur.gpu_va, D, m->hp.rms_norm_eps
            };
            gzla_kfd_dispatch_async(&m->kfd, m->k_hc_norm.kernel_object,
                                    m->k_hc_norm.group_segment_size, m->k_hc_norm.private_segment_size,
                                    256u, 1, 1, 256, 1, 1, &ka_an, sizeof(ka_an), NULL);
        }
    }

    /* QSA Attention */
    dispatch_gemv_ex(m, &L->attn_q, m->b_cur.gpu_va, m->b_q_full.gpu_va, H * HD * 2u, D, 1.0f, true);
    dispatch_gemv_ex(m, &L->attn_k, m->b_cur.gpu_va, m->b_k_cur.gpu_va,  KVH * HD,    D, 1.0f, false);
    dispatch_gemv_ex(m, &L->attn_v, m->b_cur.gpu_va, m->b_v_cur.gpu_va,  KVH * HD,    D, 1.0f, false);
    struct __attribute__((packed)) {
        uint64_t qf, ki, vi, qn, kn, ct, st, qo, go, kc, vc;
        uint32_t nh, nkvh, hd, nrot, pos;
    } ka_rp = {
        m->b_q_full.gpu_va, m->b_k_cur.gpu_va, m->b_v_cur.gpu_va,
        L->attn_q_norm.buf.gpu_va, L->attn_k_norm.buf.gpu_va,
        m->b_cos.gpu_va, m->b_sin.gpu_va,
        m->b_q_rot.gpu_va, m->b_q_gate.gpu_va,
        L->k_cache.gpu_va, L->v_cache.gpu_va,
        H, KVH, HD, m->hp.n_rot, kv_pos
    };
    gzla_kfd_dispatch_async(&m->kfd, m->k_qsa_rope.kernel_object,
                            m->k_qsa_rope.group_segment_size, m->k_qsa_rope.private_segment_size,
                            (H + KVH) * 32u, 1, 1, 32, 1, 1, &ka_rp, sizeof(ka_rp), NULL);
    struct __attribute__((packed)) {
        uint64_t q, g, kc, vc, out; uint32_t nh, nkvh, hd, sl; float inv_sd; uint32_t pad;
    } ka_at = {
        m->b_q_rot.gpu_va, m->b_q_gate.gpu_va, L->k_cache.gpu_va, L->v_cache.gpu_va,
        m->b_attn_out.gpu_va, H, KVH, HD, kv_pos + 1u, 1.0f / sqrtf((float)HD), 0
    };
    gzla_kfd_dispatch_async(&m->kfd, m->k_qsa_attn.kernel_object,
                            m->k_qsa_attn.group_segment_size, m->k_qsa_attn.private_segment_size,
                            H * 256u, 1, 1, 256, 1, 1, &ka_at, sizeof(ka_at), NULL);
    dispatch_gemv(m, &L->attn_output, m->b_attn_out.gpu_va, m->b_block_out.gpu_va, D, H * HD, 1.0f);

    if (mtp->info.has_hc) {
        dispatch_hc_combine(m);
        dispatch_hc_mix_any(m, &L->hc_ffn_norm, &L->hc_ffn_down_inject, &L->hc_ffn_up, down_inj_rows);
    } else {
        struct __attribute__((packed)) { uint64_t d, s; uint32_t N, pad; } ka_add = {
            mtp->b_hidden_in.gpu_va, m->b_block_out.gpu_va, D, 0
        };
        gzla_kfd_dispatch_async(&m->kfd, m->k_vec_add_inplace.kernel_object,
                                m->k_vec_add_inplace.group_segment_size, m->k_vec_add_inplace.private_segment_size,
                                ((D + 255u) / 256u) * 256u, 1, 1, 256, 1, 1, &ka_add, sizeof(ka_add), NULL);
        if (mtp->has_ffn_norm) {
            struct __attribute__((packed)) { uint64_t x, w, out; uint32_t D; float eps; } ka_fn = {
                mtp->b_hidden_in.gpu_va, mtp->ffn_norm.buf.gpu_va, m->b_cur.gpu_va, D, m->hp.rms_norm_eps
            };
            gzla_kfd_dispatch_async(&m->kfd, m->k_hc_norm.kernel_object,
                                    m->k_hc_norm.group_segment_size, m->k_hc_norm.private_segment_size,
                                    256u, 1, 1, 256, 1, 1, &ka_fn, sizeof(ka_fn), NULL);
        } else {
            dispatch_buf_copy(m, m->b_cur.gpu_va, mtp->b_hidden_in.gpu_va, D, true);
        }
    }

    /* MoE Router + Shared Expert + Top-K Routed Experts (supports Q4_0, Q4_1, and F32/Q8_0) */
    dispatch_gemv_ex(m, &L->ffn_gate_inp, m->b_cur.gpu_va, m->b_router.gpu_va, m->hp.n_expert, D, 1.0f, true);
    if (L->ffn_gate_shexp.type == GGML_TYPE_Q4_0 && L->ffn_up_shexp.type == GGML_TYPE_Q4_0 && (D % 1024u) == 0) {
        struct __attribute__((packed)) { uint64_t wg, wu, x, act; uint32_t F, K; } ka_sgu = {
            L->ffn_gate_shexp.buf.gpu_va, L->ffn_up_shexp.buf.gpu_va, m->b_cur.gpu_va, m->b_sh_act.gpu_va, F, D
        };
        gzla_kfd_dispatch_ex(&m->kfd, m->k_sh_gate_up.kernel_object,
                             m->k_sh_gate_up.group_segment_size, m->k_sh_gate_up.private_segment_size,
                             ((F + 7u) / 8u) * 256u, 1, 1, 256, 1, 1, &ka_sgu, sizeof(ka_sgu), false, false, NULL);
    } else {
        dispatch_gemv_ex(m, &L->ffn_gate_shexp, m->b_cur.gpu_va, m->b_sh_gate_v.gpu_va, F, D, 1.0f, false);
        dispatch_gemv_ex(m, &L->ffn_up_shexp,   m->b_cur.gpu_va, m->b_sh_up_v.gpu_va,   F, D, 1.0f, false);
        struct __attribute__((packed)) { uint64_t g, u, o; uint32_t N, pad; } ka_sw = {
            m->b_sh_gate_v.gpu_va, m->b_sh_up_v.gpu_va, m->b_sh_act.gpu_va, F, 0
        };
        gzla_kfd_dispatch_async(&m->kfd, m->k_swiglu.kernel_object,
                                m->k_swiglu.group_segment_size, m->k_swiglu.private_segment_size,
                                ((F + 255u) / 256u) * 256u, 1, 1, 256, 1, 1, &ka_sw, sizeof(ka_sw), NULL);
    }
    struct __attribute__((packed)) {
        uint64_t rl, wsh, x, eids, ew, shg; uint32_t ne, tk, K, pad;
    } ka_tk = {
        m->b_router.gpu_va, L->ffn_gate_inp_shexp.buf.gpu_va, m->b_cur.gpu_va,
        m->b_exp_ids.gpu_va, m->b_exp_w.gpu_va, m->b_sh_gate.gpu_va,
        m->hp.n_expert, m->hp.n_expert_used, D, 0
    };
    gzla_kfd_dispatch_async(&m->kfd, m->k_moe_topk_shexp.kernel_object,
                            m->k_moe_topk_shexp.group_segment_size, m->k_moe_topk_shexp.private_segment_size,
                            32u, 1, 1, 32, 1, 1, &ka_tk, sizeof(ka_tk), NULL);

    dispatch_moe_gate_up_decode(m, L);
    dispatch_gemv_ex(m, &L->ffn_down_shexp, m->b_sh_act.gpu_va, m->b_sh_down.gpu_va, D, F, 1.0f, false);
    dispatch_moe_down_decode(m, L);

    /* 4. Final MTP head norm -> shared base Q6_K LM head -> GPU argmax */
    if (mtp->info.has_hc) {
        dispatch_hc_combine(m);
        dispatch_buf_copy(m, mtp->b_hidden_hc.gpu_va, m->b_res_hc.gpu_va, HC_D, true);
        if (mtp->has_hc_head) {
            dispatch_hc_mix_any(m, &mtp->hc_head_norm, &mtp->hc_head_down, &mtp->hc_head_up, m->hp.hc_lowrank);
        } else {
            dispatch_hc_mix_any(m, &m->output_hc_norm, &m->output_hc_down, &m->output_hc_up, m->hp.hc_lowrank);
        }
        dispatch_buf_copy(m, mtp->b_hidden_in.gpu_va, m->b_cur.gpu_va, D, true);
    } else {
        struct __attribute__((packed)) { uint64_t d, s; uint32_t N, pad; } ka_add = {
            mtp->b_hidden_in.gpu_va, m->b_block_out.gpu_va, D, 0
        };
        gzla_kfd_dispatch_async(&m->kfd, m->k_vec_add_inplace.kernel_object,
                                m->k_vec_add_inplace.group_segment_size, m->k_vec_add_inplace.private_segment_size,
                                ((D + 255u) / 256u) * 256u, 1, 1, 256, 1, 1, &ka_add, sizeof(ka_add), NULL);
        if (mtp->final_norm.buf.ptr) {
            struct __attribute__((packed)) { uint64_t x, w, out; uint32_t D; float eps; } ka_fn = {
                mtp->b_hidden_in.gpu_va, mtp->final_norm.buf.gpu_va, m->b_cur.gpu_va, D, m->hp.rms_norm_eps
            };
            gzla_kfd_dispatch_async(&m->kfd, m->k_hc_norm.kernel_object,
                                    m->k_hc_norm.group_segment_size, m->k_hc_norm.private_segment_size,
                                    256u, 1, 1, 256, 1, 1, &ka_fn, sizeof(ka_fn), NULL);
        } else {
            dispatch_buf_copy(m, m->b_cur.gpu_va, mtp->b_hidden_in.gpu_va, D, true);
        }
    }

    dispatch_lm_head(m, m->b_cur.gpu_va, m->b_logits.gpu_va, NULL);
    struct __attribute__((packed)) { uint64_t l, pv, pi; uint32_t N; uint32_t pad; } ka_a1 = {
        m->b_logits.gpu_va, m->b_arg_val.gpu_va, m->b_arg_idx.gpu_va, m->hp.vocab_size, 0
    };
    gzla_kfd_dispatch_async(&m->kfd, m->k_argmax1.kernel_object,
                            m->k_argmax1.group_segment_size, m->k_argmax1.private_segment_size,
                            128u * 256u, 1, 1, 256, 1, 1, &ka_a1, sizeof(ka_a1), NULL);
    struct __attribute__((packed)) { uint64_t pv, pi, out; uint32_t M; uint32_t pad; } ka_a2 = {
        m->b_arg_val.gpu_va, m->b_arg_idx.gpu_va, m->b_arg_out.gpu_va, 128u, 0
    };
    gzla_kfd_dispatch_async(&m->kfd, m->k_argmax2.kernel_object,
                            m->k_argmax2.group_segment_size, m->k_argmax2.private_segment_size,
                            32u, 1, 1, 32, 1, 1, &ka_a2, sizeof(ka_a2), m->kfd.signal);
    if (gzla_kfd_wait_signal(m->kfd.signal, 30000000) != 0) {
        fprintf(stderr, "[mtp] GPU draft step timed out at kv_pos=%u!\n", kv_pos);
        return -1;
    }
    mtp->kv_pos = kv_pos + 1u;
    return *((const volatile int32_t *)m->b_arg_out.ptr);
}

static int qwen4_verify_chunk(gzla_qwen4_t *m, const int32_t *tokens, uint32_t T, int32_t *target_argmax_out) {
    uint32_t pos0 = m->tok_pos;
    if (T == 0 || T > Q4_MTP_MAX_DRAFT + 1u || pos0 + T > m->max_ctx) return -1;

    uint32_t D = m->hp.n_embd;
    uint32_t F = m->hp.n_ff_exp;
    uint32_t HC_D = m->hp.hc_count * D;
    uint32_t down_inj_rows = m->hp.hc_lowrank + m->hp.hc_count;

    /* 1. Host gather T embeddings + T PLE rows + T RoPE cos/sin */
    float *res_hc = (float *)m->pb_res_hc.ptr;
    size_t tok_row_bytes = gzla_gguf_row_bytes(m->t_tok_embd->type, D);
    float *ple_out = (float *)m->pb_ple_emb.ptr;
    size_t ple_row_bytes = m->t_ple_embd ? gzla_gguf_row_bytes(m->t_ple_embd->type, m->hp.ple_head_dim) : 0;
    uint32_t half_rot = m->hp.n_rot / 2u;
    double inv_freq[64];
    for (uint32_t i = 0; i < half_rot && i < 64u; i++) {
        inv_freq[i] = pow((double)m->hp.rope_freq_base, -2.0 * (double)i / (double)m->hp.n_rot);
    }
    float *cp = (float *)m->pb_cos.ptr;
    float *sp = (float *)m->pb_sin.ptr;
    for (uint32_t t = 0; t < T; t++) {
        uint32_t pos = pos0 + t;
        int32_t tok = tokens[t];
        if (tok < 0 || (uint32_t)tok >= m->hp.vocab_size) {
            fprintf(stderr, "[mtp] invalid verify token[%u]=%d (vocab=%u)\n", t, tok, m->hp.vocab_size);
            return -1;
        }
        m->tok_hist[pos] = tok;
        float *rh_t = res_hc + (size_t)t * HC_D;
        gzla_dequant_row(m->t_tok_embd->type,
                         (const uint8_t *)m->t_tok_embd->data + (size_t)tok * tok_row_bytes, rh_t, D);
        for (uint32_t c = 1; c < m->hp.hc_count; c++) memcpy(rh_t + (size_t)c * D, rh_t, D * sizeof(float));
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
            for (uint32_t n = 2; n <= m->hp.ple_ngram_size; n++) {
                uint64_t mixed = (uint64_t)ctx[0] * m->hp.ple_multipliers[0];
                for (uint32_t j = 1; j < n; j++) mixed ^= (uint64_t)ctx[j] * m->hp.ple_multipliers[j];
                uint32_t base = (n - 2u) * m->hp.ple_heads_per_ngram;
                for (uint32_t g = 0; g < m->hp.ple_heads_per_ngram; g++) {
                    uint32_t hi = base + g;
                    uint64_t row = (mixed % m->hp.ple_head_vocab_sizes[hi]) + m->hp.ple_head_offsets[hi];
                    gzla_dequant_row(m->t_ple_embd->type,
                                     (const uint8_t *)m->t_ple_embd->data + row * ple_row_bytes,
                                     pe_t + (size_t)hi * m->hp.ple_head_dim, m->hp.ple_head_dim);
                }
            }
        }
        for (uint32_t i = 0; i < half_rot; i++) {
            double ang = (double)pos * inv_freq[i];
            cp[(size_t)t * half_rot + i] = (float)cos(ang);
            sp[(size_t)t * half_rot + i] = (float)sin(ang);
        }
    }
    m->tok_pos = pos0 + T;
    gzla_kfd_flush_cpu_cache(res_hc, (size_t)T * HC_D * sizeof(float));
    if (m->hp.ple_layer >= 0 && m->t_ple_embd) gzla_kfd_flush_cpu_cache(ple_out, (size_t)T * D * sizeof(float));
    gzla_kfd_flush_cpu_cache(cp, (size_t)T * half_rot * sizeof(float));
    gzla_kfd_flush_cpu_cache(sp, (size_t)T * half_rot * sizeof(float));

    /* 2. Batched 40 layers with per-step GDN/PLE checkpoint writes */
    for (uint32_t il = 0; il < m->hp.n_layer; il++) {
        gzla_qwen4_layer_t *L = &m->layers[il];
        if (L->is_ple) {
            dispatch_gemm_ex(m, &L->ple_key,   m->pb_ple_emb.gpu_va, m->pb_ple_key.gpu_va, HC_D, D, T, 1.0f, true);
            dispatch_gemm_ex(m, &L->ple_value, m->pb_ple_emb.gpu_va, m->pb_ple_val.gpu_va, D,    D, T, 1.0f, false);
            struct __attribute__((packed)) {
                uint64_t k, v, r, nk, nq, nc, go, no; uint32_t D; float eps;
            } ka_pg = {
                m->pb_ple_key.gpu_va, m->pb_ple_val.gpu_va, m->pb_res_hc.gpu_va,
                L->ple_norm_key.buf.gpu_va, L->ple_norm_query.buf.gpu_va, L->ple_norm_conv.buf.gpu_va,
                m->pb_ple_gated.gpu_va, m->pb_ple_norm.gpu_va, D, m->hp.rms_norm_eps
            };
            gzla_kfd_dispatch_async(&m->kfd, m->k_pf_ple_gate.kernel_object,
                                    m->k_pf_ple_gate.group_segment_size, m->k_pf_ple_gate.private_segment_size,
                                    m->hp.hc_count * 32u, T, 1, 32, 1, 1, &ka_pg, sizeof(ka_pg), NULL);
            struct __attribute__((packed)) { uint64_t n, g, st, w, r, ck; uint32_t C, T; } ka_pc = {
                m->pb_ple_norm.gpu_va, m->pb_ple_gated.gpu_va, L->ple_conv_state.gpu_va,
                L->ple_conv1d.buf.gpu_va, m->pb_res_hc.gpu_va, m->mtp.ple_conv_ckpt.gpu_va, HC_D, T
            };
            gzla_kfd_dispatch_async(&m->kfd, m->k_pf_ple_conv_ckpt.kernel_object,
                                    m->k_pf_ple_conv_ckpt.group_segment_size, m->k_pf_ple_conv_ckpt.private_segment_size,
                                    ((HC_D + 255u) / 256u) * 256u, 1, 1, 256, 1, 1, &ka_pc, sizeof(ka_pc), NULL);
        }

        dispatch_hc_mix_batch(m, &L->hc_attn_norm, &L->hc_attn_down_inject, &L->hc_attn_up, down_inj_rows, T);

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
                dispatch_gemm_ex(m, &L->attn_qkv_gate, m->pb_cur.gpu_va, m->pb_qkvz.gpu_va, qkvz_c, D, T, 1.0f, true);
            } else {
                dispatch_gemm_ex(m, &L->attn_qkv_gate, m->pb_cur.gpu_va, m->pb_qkvz.gpu_va,  conv_c,    D, T, 1.0f, true);
                dispatch_gemm_ex(m, &L->attn_gate,     m->pb_cur.gpu_va, m->pb_gdn_z.gpu_va, gdn_inner, D, T, 1.0f, false);
            }
            dispatch_gemm_ex(m, &L->ssm_beta_alpha, m->pb_cur.gpu_va, m->pb_ba.gpu_va, ba_c, D, T, 1.0f, false);
            struct __attribute__((packed)) {
                uint64_t in, st, w, out, ck; uint32_t nqk; float eps; uint32_t T, in_s, cc, pad;
            } ka_cl = {
                m->pb_qkvz.gpu_va, L->gdn_conv_state.gpu_va, L->ssm_conv1d.buf.gpu_va, m->pb_conv_out.gpu_va,
                m->mtp.gdn_conv_ckpt[il].gpu_va, n_kh * 2u, m->hp.rms_norm_eps, T, in_stride, conv_c, 0
            };
            gzla_kfd_dispatch_async(&m->kfd, m->k_pf_gdn_conv_ckpt.kernel_object,
                                    m->k_pf_gdn_conv_ckpt.group_segment_size, m->k_pf_gdn_conv_ckpt.private_segment_size,
                                    (conv_c / hd) * 32u, 1, 1, 32, 1, 1, &ka_cl, sizeof(ka_cl), NULL);
            struct __attribute__((packed)) { uint64_t co, ba, dt, a, st, out, ck; uint32_t nkh, nvh, T, pad; } ka_r = {
                m->pb_conv_out.gpu_va, m->pb_ba.gpu_va, L->ssm_dt.buf.gpu_va, L->ssm_a.buf.gpu_va,
                L->gdn_ssm_state.gpu_va, m->pb_gdn_out.gpu_va, m->mtp.gdn_ssm_ckpt[il].gpu_va, n_kh, n_vh, T, 0
            };
            gzla_kfd_dispatch_async(&m->kfd, m->k_pf_gdn_rec_ckpt.kernel_object,
                                    m->k_pf_gdn_rec_ckpt.group_segment_size, m->k_pf_gdn_rec_ckpt.private_segment_size,
                                    ((n_vh * hd + 3u) / 4u) * 128u, 1, 1, 128, 1, 1, &ka_r, sizeof(ka_r), NULL);
            struct __attribute__((packed)) {
                uint64_t ao, qkvz, sn, fo; uint32_t hd; float eps; uint32_t nvh, zs, zo, pad;
            } ka_gn = {
                m->pb_gdn_out.gpu_va, z_va, L->ssm_norm.buf.gpu_va, m->pb_gdn_norm.gpu_va,
                hd, m->hp.rms_norm_eps, n_vh, z_stride, z_off, 0
            };
            gzla_kfd_dispatch_async(&m->kfd, m->k_pf_gdn_norm.kernel_object,
                                    m->k_pf_gdn_norm.group_segment_size, m->k_pf_gdn_norm.private_segment_size,
                                    n_vh * 32u, T, 1, 32, 1, 1, &ka_gn, sizeof(ka_gn), NULL);
            dispatch_gemm_ex(m, &L->ssm_out, m->pb_gdn_norm.gpu_va, m->pb_block_out.gpu_va, D, gdn_inner, T, 1.0f, true);
        } else {
            uint32_t H = m->hp.n_head, KVH = m->hp.n_head_kv, HD = m->hp.head_dim;
            uint32_t n_qgrp = ((H / KVH) + 7u) >> 3;
            dispatch_gemm_ex(m, &L->attn_q, m->pb_cur.gpu_va, m->pb_q_full.gpu_va, H * HD * 2u, D, T, 1.0f, true);
            dispatch_gemm_ex(m, &L->attn_k, m->pb_cur.gpu_va, m->pb_k_cur.gpu_va,  KVH * HD,    D, T, 1.0f, false);
            dispatch_gemm_ex(m, &L->attn_v, m->pb_cur.gpu_va, m->pb_v_cur.gpu_va,  KVH * HD,    D, T, 1.0f, false);
            struct __attribute__((packed)) {
                uint64_t qf, ki, vi, qn, kn, ct, st, qo, go, kc, vc;
                uint32_t nh, nkvh, hd, nrot, pos0, pad;
            } ka_rp = {
                m->pb_q_full.gpu_va, m->pb_k_cur.gpu_va, m->pb_v_cur.gpu_va,
                L->attn_q_norm.buf.gpu_va, L->attn_k_norm.buf.gpu_va,
                m->pb_cos.gpu_va, m->pb_sin.gpu_va,
                m->pb_q_rot.gpu_va, m->pb_q_gate.gpu_va,
                L->k_cache.gpu_va, L->v_cache.gpu_va,
                H, KVH, HD, m->hp.n_rot, pos0, 0
            };
            gzla_kfd_dispatch_async(&m->kfd, m->k_pf_qsa_rope.kernel_object,
                                    m->k_pf_qsa_rope.group_segment_size, m->k_pf_qsa_rope.private_segment_size,
                                    (H + KVH) * 32u, T, 1, 32, 1, 1, &ka_rp, sizeof(ka_rp), NULL);
            struct __attribute__((packed)) {
                uint64_t q, g, kc, vc, out; uint32_t nh, nkvh, hd, pos0, T; float inv_sd;
            } ka_at = {
                m->pb_q_rot.gpu_va, m->pb_q_gate.gpu_va, L->k_cache.gpu_va, L->v_cache.gpu_va,
                m->pb_attn_out.gpu_va, H, KVH, HD, pos0, T, 1.0f / sqrtf((float)HD)
            };
            gzla_kfd_dispatch_async(&m->kfd, m->k_pf_qsa_attn.kernel_object,
                                    m->k_pf_qsa_attn.group_segment_size, m->k_pf_qsa_attn.private_segment_size,
                                    KVH * n_qgrp * 512u, (T + 15u) / 16u, 1, 512, 1, 1, &ka_at, sizeof(ka_at), NULL);
            dispatch_gemm_ex(m, &L->attn_output, m->pb_attn_out.gpu_va, m->pb_block_out.gpu_va, D, H * HD, T, 1.0f, true);
        }

        dispatch_hc_combine_batch(m, down_inj_rows, T);
        dispatch_hc_mix_batch(m, &L->hc_ffn_norm, &L->hc_ffn_down_inject, &L->hc_ffn_up, down_inj_rows, T);

        dispatch_gemm_ex(m, &L->ffn_gate_inp,   m->pb_cur.gpu_va, m->pb_router.gpu_va, m->hp.n_expert, D, T, 1.0f, true);
        dispatch_gemm_ex(m, &L->ffn_gate_shexp, m->pb_cur.gpu_va, m->pb_sh_gv.gpu_va,  F,              D, T, 1.0f, false);
        dispatch_gemm_ex(m, &L->ffn_up_shexp,   m->pb_cur.gpu_va, m->pb_sh_uv.gpu_va,  F,              D, T, 1.0f, false);
        struct __attribute__((packed)) {
            uint64_t rl, wsh, x, eids, ew, shg; uint32_t ne, tk, K, pad;
        } ka_tk = {
            m->pb_router.gpu_va, L->ffn_gate_inp_shexp.buf.gpu_va, m->pb_cur.gpu_va,
            m->pb_exp_ids.gpu_va, m->pb_exp_w.gpu_va, m->pb_sh_gate.gpu_va,
            m->hp.n_expert, m->hp.n_expert_used, D, 0
        };
        gzla_kfd_dispatch_async(&m->kfd, m->k_pf_moe_topk.kernel_object,
                                m->k_pf_moe_topk.group_segment_size, m->k_pf_moe_topk.private_segment_size,
                                32u, T, 1, 32, 1, 1, &ka_tk, sizeof(ka_tk), NULL);
        struct __attribute__((packed)) { uint64_t g, u, o; uint32_t N, pad; } ka_sw = {
            m->pb_sh_gv.gpu_va, m->pb_sh_uv.gpu_va, m->pb_sh_act.gpu_va, T * F, 0
        };
        gzla_kfd_dispatch_ex(&m->kfd, m->k_pf_swiglu.kernel_object,
                             m->k_pf_swiglu.group_segment_size, m->k_pf_swiglu.private_segment_size,
                             ((T * F + 255u) / 256u) * 256u, 1, 1, 256, 1, 1, &ka_sw, sizeof(ka_sw), false, false, NULL);
        struct __attribute__((packed)) { uint64_t eids, eoff, sorted; uint32_t ns, ne; } ka_gr = {
            m->pb_exp_ids.gpu_va, m->pb_exp_off.gpu_va, m->pb_sorted.gpu_va, T * m->hp.n_expert_used, m->hp.n_expert
        };
        gzla_kfd_dispatch_async(&m->kfd, m->k_pf_moe_group.kernel_object,
                                m->k_pf_moe_group.group_segment_size, m->k_pf_moe_group.private_segment_size,
                                256u, 1, 1, 256, 1, 1, &ka_gr, sizeof(ka_gr), NULL);
        dispatch_gemm_ex(m, &L->ffn_down_shexp, m->pb_sh_act.gpu_va, m->pb_sh_down.gpu_va, D, F, T, 1.0f, false);
        dispatch_moe_gate_up_prefill(m, L);
        dispatch_moe_down_prefill(m, L);
        struct __attribute__((packed)) { uint64_t dout, ew, shd, shg, bout; uint32_t D, tk; } ka_mc = {
            m->pb_exp_down.gpu_va, m->pb_exp_w.gpu_va, m->pb_sh_down.gpu_va,
            m->pb_sh_gate.gpu_va, m->pb_block_out.gpu_va, D, m->hp.n_expert_used
        };
        gzla_kfd_dispatch_async(&m->kfd, m->k_pf_moe_comb.kernel_object,
                                m->k_pf_moe_comb.group_segment_size, m->k_pf_moe_comb.private_segment_size,
                                ((D + 255u) / 256u) * 256u, T, 1, 256, 1, 1, &ka_mc, sizeof(ka_mc), NULL);
        dispatch_hc_combine_batch(m, down_inj_rows, T);

        /* Drain AQL queue periodically (every 16 layers) so 48+ layer bursts never saturate MEC/ring */
        if (((il + 1u) % 16u == 0u) && (il + 1u < m->hp.n_layer)) {
            struct __attribute__((packed)) { uint64_t x; uint32_t N; uint32_t pad; } ka_sync = { m->b_cur.gpu_va, 0, 0 };
            if (gzla_kfd_dispatch_async(&m->kfd, m->k_silu.kernel_object,
                                        m->k_silu.group_segment_size, m->k_silu.private_segment_size,
                                        32u, 1, 1, 32, 1, 1, &ka_sync, sizeof(ka_sync), m->kfd.signal) != 0 ||
                gzla_kfd_wait_signal(m->kfd.signal, 30000000) != 0) {
                fprintf(stderr, "[mtp] GPU verify chunk timed out at pos0=%u T=%u after layer %u (write_idx=%llu wptr=%llu rptr=%llu sig=%lld)!\n",
                        pos0, T, il,
                        (unsigned long long)m->kfd.write_idx,
                        (unsigned long long)*m->kfd.wptr,
                        (unsigned long long)*m->kfd.rptr,
                        (long long)m->kfd.signal->value);
                m->tok_pos = pos0;
                return -1;
            }
        }
    }

    /* 3. Final head HC mix for all T positions -> T x (Q6_K LM head + GPU argmax) */
    dispatch_hc_mix_batch(m, &m->output_hc_norm, &m->output_hc_down, &m->output_hc_up, m->hp.hc_lowrank, T);
    {
        struct __attribute__((packed)) { uint64_t x; uint32_t N; uint32_t pad; } ka_sync = { m->b_cur.gpu_va, 0, 0 };
        if (gzla_kfd_dispatch_async(&m->kfd, m->k_silu.kernel_object,
                                    m->k_silu.group_segment_size, m->k_silu.private_segment_size,
                                    32u, 1, 1, 32, 1, 1, &ka_sync, sizeof(ka_sync), m->kfd.signal) != 0 ||
            gzla_kfd_wait_signal(m->kfd.signal, 30000000) != 0) {
            fprintf(stderr, "[mtp] GPU verify chunk timed out at pos0=%u T=%u before LM head (write_idx=%llu wptr=%llu rptr=%llu sig=%lld)!\n",
                    pos0, T,
                    (unsigned long long)m->kfd.write_idx,
                    (unsigned long long)*m->kfd.wptr,
                    (unsigned long long)*m->kfd.rptr,
                    (long long)m->kfd.signal->value);
            m->tok_pos = pos0;
            return -1;
        }
    }
    for (uint32_t t = 0; t < T; t++) {
        dispatch_lm_head(m, m->pb_cur.gpu_va + (uint64_t)t * D * 4u, m->b_logits.gpu_va, NULL);
        struct __attribute__((packed)) { uint64_t l, pv, pi; uint32_t N; uint32_t pad; } ka_a1 = {
            m->b_logits.gpu_va, m->b_arg_val.gpu_va, m->b_arg_idx.gpu_va, m->hp.vocab_size, 0
        };
        gzla_kfd_dispatch_async(&m->kfd, m->k_argmax1.kernel_object,
                                m->k_argmax1.group_segment_size, m->k_argmax1.private_segment_size,
                                128u * 256u, 1, 1, 256, 1, 1, &ka_a1, sizeof(ka_a1), NULL);
        struct __attribute__((packed)) { uint64_t pv, pi, out; uint32_t M; uint32_t pad; } ka_a2 = {
            m->b_arg_val.gpu_va, m->b_arg_idx.gpu_va,
            m->mtp.b_verify_argmax.gpu_va + (uint64_t)t * 4u, 128u, 0
        };
        gzla_kfd_dispatch_async(&m->kfd, m->k_argmax2.kernel_object,
                                m->k_argmax2.group_segment_size, m->k_argmax2.private_segment_size,
                                32u, 1, 1, 32, 1, 1, &ka_a2, sizeof(ka_a2),
                                (t + 1u == T) ? m->kfd.signal : NULL);
    }
    if (gzla_kfd_wait_signal(m->kfd.signal, 30000000) != 0) {
        fprintf(stderr, "[mtp] GPU verify chunk timed out at pos0=%u T=%u in LM head (write_idx=%llu wptr=%llu rptr=%llu sig=%lld)!\n",
                pos0, T,
                (unsigned long long)m->kfd.write_idx,
                (unsigned long long)*m->kfd.wptr,
                (unsigned long long)*m->kfd.rptr,
                (long long)m->kfd.signal->value);
        m->tok_pos = pos0;
        return -1;
    }
    const volatile int32_t *va = (const volatile int32_t *)m->mtp.b_verify_argmax.ptr;
    for (uint32_t t = 0; t < T; t++) target_argmax_out[t] = va[t];
    return 0;
}

static int qwen4_mtp_rollback_gpu(gzla_qwen4_t *m, uint32_t accept_step) {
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
            dispatch_buf_copy(m, L->ple_conv_state.gpu_va, src_va, n_fl, first);
            first = false;
        }
        if (L->is_linear) {
            uint32_t n_conv = gdn_conv_c * 3u;
            uint32_t n_ssm  = n_vh * gdn_hd * gdn_hd;
            uint64_t src_c = m->mtp.gdn_conv_ckpt[il].gpu_va + (uint64_t)accept_step * n_conv * 4u;
            uint64_t src_s = m->mtp.gdn_ssm_ckpt[il].gpu_va  + (uint64_t)accept_step * n_ssm  * 4u;
            dispatch_buf_copy(m, L->gdn_conv_state.gpu_va, src_c, n_conv, first);
            first = false;
            dispatch_buf_copy(m, L->gdn_ssm_state.gpu_va,  src_s, n_ssm,  false);
        }
    }
    struct __attribute__((packed)) { uint64_t x; uint32_t N; uint32_t pad; } ka_sync = { m->b_cur.gpu_va, 0, 0 };
    gzla_kfd_dispatch_async(&m->kfd, m->k_silu.kernel_object,
                            m->k_silu.group_segment_size, m->k_silu.private_segment_size,
                            32u, 1, 1, 32, 1, 1, &ka_sync, sizeof(ka_sync), m->kfd.signal);
    return gzla_kfd_wait_signal(m->kfd.signal, 30000000);
}

int gzla_qwen4_mtp_step(gzla_qwen4_t *m, int32_t cur_tok, int32_t *out_toks, int *n_accepted_out) {
    if (!m || !m->mtp.loaded || !out_toks) return -1;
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
        int32_t dt = qwen4_mtp_draft_one(m, draft_in, rope_pos);
        if (dt < 0) break;
        draft_toks[actual_k++] = dt;
        draft_in = dt;
        if (dt == m->hp.eos_token_id) break;
    }
    if (actual_k == 0) {
        int32_t nt = gzla_qwen4_forward_argmax(m, cur_tok);
        if (nt < 0) return -1;
        out_toks[0] = nt;
        if (n_accepted_out) *n_accepted_out = 0;
        return 1;
    }

    /* 2. Batched base verify on T = actual_k + 1 tokens with GDN/PLE checkpoints */
    int32_t verify_toks[Q4_MTP_MAX_DRAFT + 1];
    int32_t target_argmax[Q4_MTP_MAX_DRAFT + 1];
    verify_toks[0] = cur_tok;
    for (int k = 0; k < actual_k; k++) verify_toks[k + 1] = draft_toks[k];

    uint32_t T = (uint32_t)actual_k + 1u;
    if (qwen4_verify_chunk(m, verify_toks, T, target_argmax) != 0) {
        m->tok_pos    = saved_pos;
        m->mtp.kv_pos = saved_mtp_pos;
        return -1;
    }

    /* 3. Exact greedy verification */
    int n_acc = 0;
    int n_emit = gzla_mtp_verify_greedy(draft_toks, target_argmax, actual_k, out_toks, &n_acc);

    /* 4. Rollback GDN/PLE recurrent state + tok_pos + MTP KV pos on partial acceptance */
    if (n_acc < actual_k) {
        if (qwen4_mtp_rollback_gpu(m, (uint32_t)n_acc) != 0) {
            m->tok_pos    = saved_pos;
            m->mtp.kv_pos = saved_mtp_pos;
            return -1;
        }
        m->tok_pos    = saved_pos + (uint32_t)n_acc + 1u;
        m->mtp.kv_pos = saved_mtp_pos + (uint32_t)n_acc + 1u;
        m->mtp.stats.total_rollbacks++;
    }

    /* 5. Capture exact base hidden state at last accepted position (n_acc) for next MTP step */
    uint32_t D    = m->hp.n_embd;
    uint32_t HC_D = m->hp.hc_count * D;
    if (m->mtp.b_hidden_hc.ptr && m->pb_res_hc.ptr) {
        const float *src_hc = (const float *)m->pb_res_hc.ptr + (size_t)n_acc * HC_D;
        gzla_kfd_flush_cpu_cache(src_hc, (size_t)HC_D * sizeof(float));
        memcpy(m->mtp.b_hidden_hc.ptr, src_hc, (size_t)HC_D * sizeof(float));
        gzla_kfd_flush_cpu_cache(m->mtp.b_hidden_hc.ptr, (size_t)HC_D * sizeof(float));
    }
    if (m->mtp.b_hidden_in.ptr && m->pb_cur.ptr) {
        const float *src_in = (const float *)m->pb_cur.ptr + (size_t)n_acc * D;
        gzla_kfd_flush_cpu_cache(src_in, (size_t)D * sizeof(float));
        memcpy(m->mtp.b_hidden_in.ptr, src_in, (size_t)D * sizeof(float));
        gzla_kfd_flush_cpu_cache(m->mtp.b_hidden_in.ptr, (size_t)D * sizeof(float));
    }

    m->mtp.stats.total_steps++;
    m->mtp.stats.total_drafted  += (uint64_t)actual_k;
    m->mtp.stats.total_accepted += (uint64_t)n_acc;
    m->mtp.stats.total_emitted  += (uint64_t)n_emit;
    if (n_accepted_out) *n_accepted_out = n_acc;
    return n_emit;
}
