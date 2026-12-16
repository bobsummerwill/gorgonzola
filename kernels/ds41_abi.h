/*
 * Kernel argument blocks shared by the host (src/ds41.c) and the gfx1151
 * kernels (kernels/ds41_ops.cl). Every kernel takes exactly one of these by
 * value; device addresses are 64-bit integers, so the layout is identical on
 * both sides by construction (natural alignment, explicit padding, size a
 * multiple of 8). The loader also checks each size against the descriptor.
 */
#pragma once
#include "ds41_quant.h"

typedef gq_u64 ds41_va;

#define DS41_WG             256u   /* work-group size of every dispatch (8 x wave32) */
#define DS41_ATTN_MAX_KEYS  1024u  /* raw window + selected compressed rows per head */
#define DS41_IDX_MAX_Q      4096u  /* indexer heads x key length */
#define DS41_IDX_MAX_HEADS  64u
#define DS41_IDX_KEYS_PER_WG 64u
#define DS41_ROUTER_MAX_E   1024u
#define DS41_MAX_TOPK_DEV   16u    /* routed experts per token */

/* y[slot][row] = scale[slot] * W[mat(slot)][row] . x[slot] (+ y if accumulate).
 * ids (int32 per slot) selects expert matrices; slots whose expert lies
 * outside [e0, e0 + n_e) write 0 (or are skipped when accumulating).
 * With x_group_rows, row r reads x + (r / x_group_rows) * x_group_stride. */
typedef struct {
    ds41_va w, x, y, tab, ids, scale;
    gq_u64  mat_bytes, row_bytes;
    gq_u32  M, K, x_stride, y_stride;
    gq_u32  x_group_rows, x_group_stride, e0, n_e;
    gq_u32  accumulate, pad;
} ds41_gemv_t;

typedef struct {               /* y[row] = rmsnorm(x[row]) * (w ? w : 1) */
    ds41_va x, w, y;
    gq_u32  n, x_stride, y_stride;
    float   eps;
} ds41_norm_t;

typedef struct {               /* mix[row] = fn[row] . rmsnorm(xhc) (24 work-groups) */
    ds41_va xhc, fn, mix;
    gq_u32  n;
    float   eps;
} ds41_hcmix_t;

typedef struct {               /* coef[24] = ds41_hc_finish(mix, scale, base) */
    ds41_va mix, scale, base, coef;
    float   eps;
    gq_u32  iters;
} ds41_hcfin_t;

typedef struct {               /* y = rmsnorm(sum_h pre[h] * xhc[h]) * w; pre == 0: copy 0 */
    ds41_va xhc, pre, w, y;
    gq_u32  n;
    float   eps;
} ds41_hcpre_t;

typedef struct {               /* xhc[dst] = out * post[dst] + sum_src xhc[src] * comb[dst + 4 src] */
    ds41_va xhc, out, coef;
    gq_u32  n, pad;
} ds41_hcpost_t;

typedef struct {               /* xhc[h] = embedding (all copies) */
    ds41_va xhc, emb;
    gq_u32  n, pad;
} ds41_hcinit_t;

typedef struct {               /* GGML_ROPE_TYPE_NORMAL adjacent pairs at offset + 2*i */
    ds41_va x, cs;
    gq_u32  n_heads, head_stride, offset, n_pairs;
    gq_u32  inverse, pad;
} ds41_rope_t;

typedef struct {               /* one work-group per local head, softmax with sink */
    ds41_va q, raw, rows, sel, out, sinks;
    gq_u32  head0, hd, n_swa, n_raw;
    gq_u32  first, n_sel, rw, pad;
    float   kq_scale, pad2;
} ds41_attn_t;

typedef struct {               /* score[j] = sum_h relu(iq_h . ik_j) * iw_h * iw_scale */
    ds41_va iq, iw, rows, score, flags;
    gq_u32  n_vis, n_heads, dim, ik_off;
    gq_u32  rw, bs, use_flags, pad;
    float   iw_scale, pad2;
} ds41_idx_t;

typedef struct {               /* bmax[b] = max score of block b (+1e30 on the newest) */
    ds41_va score, bmax;
    gq_u32  n_vis, bs;
} ds41_cand_t;

typedef struct {               /* ascending indices of the k largest (ties: lower index) */
    ds41_va score, out, flags;
    gq_u32  n, k;
} ds41_topk_t;

typedef struct {               /* out[ch] = sum_j softmax_j(sc[j][ch]) * kv[j][ch] */
    ds41_va kv, sc, out;
    gq_u32  r, hd;
} ds41_comp_t;

typedef struct {               /* Engram gate per hyper-connection copy (4 work-groups) */
    ds41_va xhc, ekv, gate;
    gq_u32  n;
    float   eps;
} ds41_engram_t;

typedef struct {               /* top-k experts + normalised scaled weights */
    ds41_va logits, bias, ids, w;
    gq_u32  n_expert, k, gating, norm;
    float   scale, pad;
} ds41_router_t;

typedef struct {               /* out = silu(min(g, c)) * clamp(u, -c, c) */
    ds41_va g, u, out;
    gq_u32  n;
    float   clamp;
} ds41_swiglu_t;

typedef struct {               /* out[i] = sum_s y[s * stride + i] */
    ds41_va y, out;
    gq_u32  n, n_slots, stride, pad;
} ds41_sum_t;

typedef struct {               /* out[0] = argmax (lowest index on ties) */
    ds41_va x, out;
    gq_u32  n, pad;
} ds41_argmax_t;

typedef struct {               /* fault |= any non-finite x[i] */
    ds41_va x, fault;
    gq_u32  n, pad;
} ds41_check_t;
