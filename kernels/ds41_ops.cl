/*
 * DeepSeek-V4.1-Flash-1214 decode kernels for AMD Strix Halo gfx1151
 * (RDNA 3.5, wave32), bare-metal /dev/kfd AQL, OpenCL-C with -nogpulib.
 *
 * Every dispatch uses 256-lane work-groups (8 waves). Weights stay in their
 * native GGML blocks: gemv_<type> decodes 32-weight chunks with the very
 * decoders the host reference uses (ds41_quant.h), IQ grids come from one
 * small read-only table buffer. No kernel uses private/scratch memory.
 */
#include "ds41_math.h"
#include "ds41_abi.h"

#define LID  __builtin_amdgcn_workitem_id_x()
#define GIDX __builtin_amdgcn_workgroup_id_x()
#define GIDY __builtin_amdgcn_workgroup_id_y()
#define LANE (LID & 31u)
#define WAVE (LID >> 5)

#define F32P(a)  ((global float *)(a))
#define CF32P(a) ((const global float *)(a))

static inline void wg_barrier(void) {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
}

static inline float shfl_xor(float v, unsigned int m) {
    return as_float(__builtin_amdgcn_ds_bpermute((int)((LANE ^ m) * 4u), as_int(v)));
}
static inline unsigned int shfl_xor_u(unsigned int v, unsigned int m) {
    return (unsigned int)__builtin_amdgcn_ds_bpermute((int)((LANE ^ m) * 4u), (int)v);
}

static inline float wave_sum(float v) {
    for (unsigned int m = 16; m; m >>= 1) v += shfl_xor(v, m);
    return v;
}
static inline float wave_max(float v) {
    for (unsigned int m = 16; m; m >>= 1) v = __builtin_fmaxf(v, shfl_xor(v, m));
    return v;
}

/* Work-group reductions over 8 waves; red must hold 8 floats. */
static inline float wg_sum(float v, local float *red) {
    v = wave_sum(v);
    if (LANE == 0) red[WAVE] = v;
    wg_barrier();
    float t = LANE < 8u ? red[LANE] : 0.0f;
    t = wave_sum(t);
    wg_barrier();
    return t;
}
static inline float wg_max(float v, local float *red) {
    v = wave_max(v);
    if (LANE == 0) red[WAVE] = v;
    wg_barrier();
    float t = LANE < 8u ? red[LANE] : -INFINITY;
    t = wave_max(t);
    wg_barrier();
    return t;
}

/* ---- native-quant GEMV: one wave per output row ---------------------------- */

#define GEMV_KERNEL(name)                                                               \
GZLA_KERNEL void gemv_##name(ds41_gemv_t a) {                                           \
    const unsigned int row = GIDX * 8u + WAVE, slot = GIDY;                             \
    if (row >= a.M) return;                                                             \
    global float *y = F32P(a.y) + (ulong)slot * a.y_stride;                             \
    ulong mat = 0;                                                                      \
    if (a.ids) {                                                                        \
        const unsigned int e = (unsigned int)((const global int *)a.ids)[slot];         \
        if (e - a.e0 >= a.n_e) {                                                        \
            if (!a.accumulate && LANE == 0) y[row] = 0.0f;                              \
            return;                                                                     \
        }                                                                               \
        mat = e - a.e0;                                                                 \
    }                                                                                   \
    const global gq_u8 *w = (const global gq_u8 *)a.w + mat * a.mat_bytes + (ulong)row * a.row_bytes; \
    const global float *x = CF32P(a.x) + (ulong)slot * a.x_stride +                     \
        (a.x_group_rows ? (ulong)(row / a.x_group_rows) * a.x_group_stride : 0ul);      \
    const global gq_u32 *tab = (const global gq_u32 *)a.tab;                            \
    const unsigned int nc = a.K / 32u;                                                  \
    float acc = 0.0f;                                                                   \
    for (unsigned int c = LANE; c < nc; c += 32u) acc += gq_dot32_##name(w, c, tab, x + 32u * c); \
    acc = wave_sum(acc);                                                                \
    if (LANE == 0) {                                                                    \
        if (a.scale) acc *= CF32P(a.scale)[slot];                                       \
        y[row] = a.accumulate ? y[row] + acc : acc;                                     \
    }                                                                                   \
}

GEMV_KERNEL(f32)
GEMV_KERNEL(bf16)
GEMV_KERNEL(q8_0)
GEMV_KERNEL(q2_k)
GEMV_KERNEL(q5_k)
GEMV_KERNEL(q6_k)
GEMV_KERNEL(iq2_xxs)
GEMV_KERNEL(iq2_xs)
GEMV_KERNEL(iq2_s)
GEMV_KERNEL(iq3_xxs)
GEMV_KERNEL(iq1_s)

/* ---- norms and mHC ------------------------------------------------------------ */

GZLA_KERNEL void rmsnorm(ds41_norm_t a) {
    local float red[8];
    const global float *x = CF32P(a.x) + (ulong)GIDX * a.x_stride;
    global float *y = F32P(a.y) + (ulong)GIDX * a.y_stride;
    float ss = 0.0f;
    for (unsigned int i = LID; i < a.n; i += DS41_WG) ss += x[i] * x[i];
    ss = wg_sum(ss, &red[0]);
    const float scale = 1.0f / __builtin_sqrtf(ss / (float)a.n + a.eps);
    const global float *w = CF32P(a.w);
    for (unsigned int i = LID; i < a.n; i += DS41_WG) y[i] = x[i] * scale * (a.w ? w[i] : 1.0f);
}

GZLA_KERNEL void hc_mix_dot(ds41_hcmix_t a) {
    local float red[8];
    const global float *x = CF32P(a.xhc), *fn = CF32P(a.fn) + (ulong)GIDX * a.n;
    float ss = 0.0f, d = 0.0f;
    for (unsigned int i = LID; i < a.n; i += DS41_WG) {
        const float v = x[i];
        ss += v * v;
        d += fn[i] * v;
    }
    ss = wg_sum(ss, &red[0]);
    d = wg_sum(d, &red[0]);
    if (LID == 0) F32P(a.mix)[GIDX] = d * (1.0f / __builtin_sqrtf(ss / (float)a.n + a.eps));
}

GZLA_KERNEL void hc_finish(ds41_hcfin_t a) {
    if (LID != 0) return;
    float mix[DS41_HC_MIX], base[DS41_HC_MIX], scale[3], out[DS41_HC_MIX];
    GQ_UNROLL for (unsigned int i = 0; i < DS41_HC_MIX; ++i) {
        mix[i] = CF32P(a.mix)[i];
        base[i] = CF32P(a.base)[i];
    }
    GQ_UNROLL for (unsigned int i = 0; i < 3; ++i) scale[i] = CF32P(a.scale)[i];
    ds41_hc_finish(mix, scale, base, a.eps, a.iters, out);
    GQ_UNROLL for (unsigned int i = 0; i < DS41_HC_MIX; ++i) F32P(a.coef)[i] = out[i];
}

GZLA_KERNEL void hc_pre_norm(ds41_hcpre_t a) {
    local float red[8];
    const global float *x = CF32P(a.xhc), *pre = CF32P(a.pre), *w = CF32P(a.w);
    global float *y = F32P(a.y);
    float p0 = 1.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
    if (a.pre) { p0 = pre[0]; p1 = pre[1]; p2 = pre[2]; p3 = pre[3]; }
    float ss = 0.0f;
    for (unsigned int i = LID; i < a.n; i += DS41_WG) {
        float v = x[i] * p0;
        if (a.pre) v = v + x[a.n + i] * p1 + x[2u * a.n + i] * p2 + x[3u * a.n + i] * p3;
        y[i] = v;
        ss += v * v;
    }
    ss = wg_sum(ss, &red[0]);
    const float scale = 1.0f / __builtin_sqrtf(ss / (float)a.n + a.eps);
    for (unsigned int i = LID; i < a.n; i += DS41_WG) y[i] = y[i] * scale * w[i];
}

GZLA_KERNEL void hc_post(ds41_hcpost_t a) {
    const unsigned int i = GIDX * DS41_WG + LID;
    if (i >= a.n) return;
    global float *x = F32P(a.xhc);
    const global float *c = CF32P(a.coef);
    const float o = CF32P(a.out)[i];
    const float r0 = x[i], r1 = x[a.n + i], r2 = x[2u * a.n + i], r3 = x[3u * a.n + i];
    GQ_UNROLL for (unsigned int d = 0; d < DS41_HC; ++d)
        x[d * a.n + i] = o * c[4 + d] + r0 * c[8 + d] + r1 * c[12 + d] + r2 * c[16 + d] + r3 * c[20 + d];
}

GZLA_KERNEL void hc_init(ds41_hcinit_t a) {
    const unsigned int i = GIDX * DS41_WG + LID;
    if (i >= a.n) return;
    const float v = CF32P(a.emb)[i];
    GQ_UNROLL for (unsigned int d = 0; d < DS41_HC; ++d) F32P(a.xhc)[d * a.n + i] = v;
}

GZLA_KERNEL void engram_apply(ds41_engram_t a) {
    local float red[8];
    const unsigned int h = GIDX;
    global float *x = F32P(a.xhc) + (ulong)h * a.n;
    const global float *k = CF32P(a.ekv) + (ulong)h * a.n, *v = CF32P(a.ekv) + (ulong)DS41_HC * a.n,
                       *g = CF32P(a.gate) + (ulong)h * a.n;
    float sx = 0.0f, sk = 0.0f, sd = 0.0f;
    for (unsigned int i = LID; i < a.n; i += DS41_WG) {
        sx += x[i] * x[i];
        sk += k[i] * k[i];
        sd += x[i] * k[i] * g[i];
    }
    sx = wg_sum(sx, &red[0]);
    sk = wg_sum(sk, &red[0]);
    sd = wg_sum(sd, &red[0]);
    const float rx = 1.0f / __builtin_sqrtf(sx / (float)a.n + a.eps);
    const float rk = 1.0f / __builtin_sqrtf(sk / (float)a.n + a.eps);
    const float gate = ds41_engram_gate(sd * rx * rk * (1.0f / __builtin_sqrtf((float)a.n)));
    for (unsigned int i = LID; i < a.n; i += DS41_WG) x[i] += v[i] * gate;
}

/* ---- attention ------------------------------------------------------------------ */

GZLA_KERNEL void rope(ds41_rope_t a) {
    const unsigned int idx = GIDX * DS41_WG + LID;
    if (idx >= a.n_heads * a.n_pairs) return;
    const unsigned int h = idx / a.n_pairs, i = idx % a.n_pairs;
    global float *p = F32P(a.x) + (ulong)h * a.head_stride + a.offset + 2u * i;
    float x0 = p[0], x1 = p[1];
    ds41_rope_pair(&x0, &x1, CF32P(a.cs)[i], CF32P(a.cs)[a.n_pairs + i], a.inverse);
    p[0] = x0;
    p[1] = x1;
}

#define ATTN_KEY(j) ((j) < a.n_raw ? CF32P(a.raw) + (ulong)((a.first + (j)) % a.n_swa) * a.hd \
                     : CF32P(a.rows) + (ulong)((const global int *)a.sel)[(j) - a.n_raw] * a.rw)

GZLA_KERNEL void attn_decode(ds41_attn_t a) {
    local float sc[DS41_ATTN_MAX_KEYS];
    local float red[8];
    const unsigned int h = GIDX, nk = a.n_raw + a.n_sel;
    const global float *q = CF32P(a.q) + (ulong)h * a.hd;
    for (unsigned int j = WAVE; j < nk; j += 8u) {
        const global float *k = ATTN_KEY(j);
        float d = 0.0f;
        for (unsigned int i = LANE; i < a.hd; i += 32u) d += q[i] * k[i];
        d = wave_sum(d);
        if (LANE == 0) sc[j] = d * a.kq_scale;
    }
    wg_barrier();
    const float sink = CF32P(a.sinks)[a.head0 + h];
    float m = sink;
    for (unsigned int j = LID; j < nk; j += DS41_WG) m = __builtin_fmaxf(m, sc[j]);
    m = wg_max(m, &red[0]);
    float s = 0.0f;
    for (unsigned int j = LID; j < nk; j += DS41_WG) {
        const float e = DS41_EXP(sc[j] - m);
        sc[j] = e;
        s += e;
    }
    s = wg_sum(s, &red[0]) + DS41_EXP(sink - m);
    const float inv = 1.0f / s;
    global float *out = F32P(a.out) + (ulong)h * a.hd;
    for (unsigned int d = LID; d < a.hd; d += DS41_WG) {
        float acc = 0.0f;
        for (unsigned int j = 0; j < nk; ++j) acc += sc[j] * inv * ATTN_KEY(j)[d];
        out[d] = acc;
    }
}

/* ---- compressed KV, lightning indexer, candidate blocks ------------------------- */

GZLA_KERNEL void comp_reduce(ds41_comp_t a) {
    const unsigned int ch = GIDX * DS41_WG + LID;
    if (ch >= a.hd) return;
    const global float *kv = CF32P(a.kv), *sc = CF32P(a.sc);
    float m = -INFINITY, sum = 0.0f, acc = 0.0f;
    for (unsigned int j = 0; j < a.r; ++j) m = __builtin_fmaxf(m, sc[j * a.hd + ch]);
    for (unsigned int j = 0; j < a.r; ++j) sum += DS41_EXP(sc[j * a.hd + ch] - m);
    const float inv = 1.0f / sum;
    for (unsigned int j = 0; j < a.r; ++j) acc += kv[j * a.hd + ch] * (DS41_EXP(sc[j * a.hd + ch] - m) * inv);
    F32P(a.out)[ch] = acc;
}

GZLA_KERNEL void idx_score(ds41_idx_t a) {
    local float iq[DS41_IDX_MAX_Q];
    local float iw[DS41_IDX_MAX_HEADS];
    const unsigned int nq = a.n_heads * a.dim;
    for (unsigned int i = LID; i < nq; i += DS41_WG) iq[i] = CF32P(a.iq)[i];
    for (unsigned int i = LID; i < a.n_heads; i += DS41_WG) iw[i] = CF32P(a.iw)[i] * a.iw_scale;
    wg_barrier();
    const unsigned int base = GIDX * DS41_IDX_KEYS_PER_WG;
    for (unsigned int t = WAVE; t < DS41_IDX_KEYS_PER_WG; t += 8u) {
        const unsigned int j = base + t;
        if (j >= a.n_vis) break;
        const global float *ik = CF32P(a.rows) + (ulong)j * a.rw + a.ik_off;
        float acc = 0.0f;
        for (unsigned int h = LANE; h < a.n_heads; h += 32u) {
            float d = 0.0f;
            for (unsigned int i = 0; i < a.dim; ++i) d += iq[h * a.dim + i] * ik[i];
            acc += (d > 0.0f ? d : 0.0f) * iw[h];
        }
        acc = wave_sum(acc);
        if (LANE == 0) {
            if (a.use_flags && !((const global gq_u32 *)a.flags)[j / a.bs]) acc = -INFINITY;
            F32P(a.score)[j] = acc;
        }
    }
}

GZLA_KERNEL void cand_blocks(ds41_cand_t a) {
    const unsigned int b = GIDX * DS41_WG + LID, n_blk = (a.n_vis + a.bs - 1u) / a.bs;
    if (b >= n_blk) return;
    float m = -INFINITY;
    for (unsigned int j = b * a.bs; j < (b + 1u) * a.bs && j < a.n_vis; ++j) m = __builtin_fmaxf(m, CF32P(a.score)[j]);
    if (b == (a.n_vis - 1u) / a.bs) m += 1e30f;
    F32P(a.bmax)[b] = m;
}

/* Exact k-th largest key by 4 x 8-bit radix select, then an order-preserving
 * compaction: keys above the threshold plus the lowest-index ties. */
GZLA_KERNEL void topk_select(ds41_topk_t a) {
    local gq_u32 hist[256];
    local gq_u32 wsum[8];
    local gq_u32 state[4]; /* prefix, remaining k */
    const global float *s = CF32P(a.score);
    const unsigned int k = a.k < a.n ? a.k : a.n;
    if (LID == 0) { state[0] = 0u; state[1] = k; }
    gq_u32 mask = 0u;
    for (int shift = 24; shift >= 0; shift -= 8) {
        hist[LID] = 0u;
        wg_barrier();
        const gq_u32 prefix = state[0];
        for (unsigned int i = LID; i < a.n; i += DS41_WG) {
            const gq_u32 key = ds41_fkey(s[i]);
            if ((key & mask) == prefix) __atomic_fetch_add(&hist[(key >> shift) & 255u], 1u, __ATOMIC_RELAXED);
        }
        wg_barrier();
        if (LID == 0 && k) {
            gq_u32 need = state[1], b = 255u;
            for (;; --b) {
                if (hist[b] >= need || b == 0u) break;
                need -= hist[b];
            }
            state[0] = prefix | (b << shift);
            state[1] = need;
        }
        mask |= 255u << shift;
        wg_barrier();
    }
    const gq_u32 thr = state[0], ties_allowed = state[1];
    gq_u32 ties_taken = 0u, written = 0u;
    for (unsigned int base = 0; base < a.n; base += DS41_WG) {
        const unsigned int i = base + LID;
        const gq_u32 key = i < a.n ? ds41_fkey(s[i]) : 0u;
        const bool tie = k && i < a.n && key == thr;
        /* rank of this tie within the tile */
        const gq_u32 tb = __builtin_amdgcn_ballot_w32(tie);
        const gq_u32 trank = __builtin_amdgcn_mbcnt_lo(tb, 0u);
        if (LANE == 0) wsum[WAVE] = __builtin_popcount(tb);
        wg_barrier();
        gq_u32 tbefore = 0u, ttotal = 0u;
        for (unsigned int w = 0; w < 8u; ++w) { tbefore += w < WAVE ? wsum[w] : 0u; ttotal += wsum[w]; }
        wg_barrier();
        const bool take = k && i < a.n && (key > thr || (tie && ties_taken + tbefore + trank < ties_allowed));
        const gq_u32 sb = __builtin_amdgcn_ballot_w32(take);
        const gq_u32 srank = __builtin_amdgcn_mbcnt_lo(sb, 0u);
        if (LANE == 0) wsum[WAVE] = __builtin_popcount(sb);
        wg_barrier();
        gq_u32 sbefore = 0u, stotal = 0u;
        for (unsigned int w = 0; w < 8u; ++w) { sbefore += w < WAVE ? wsum[w] : 0u; stotal += wsum[w]; }
        wg_barrier();
        if (take) ((global int *)a.out)[written + sbefore + srank] = (int)i;
        if (a.flags && i < a.n) ((global gq_u32 *)a.flags)[i] = take ? 1u : 0u;
        ties_taken += ttotal;
        written += stotal;
    }
}

/* ---- MoE ------------------------------------------------------------------------- */

GZLA_KERNEL void router_topk(ds41_router_t a) {
    local float sel[DS41_ROUTER_MAX_E];
    local int ids[DS41_MAX_TOPK_DEV];
    local float rv[8];
    local int ri[8];
    const global float *lg = CF32P(a.logits), *bias = CF32P(a.bias);
    for (unsigned int e = LID; e < a.n_expert; e += DS41_WG) sel[e] = ds41_gate_score(lg[e], a.gating) + bias[e];
    wg_barrier();
    for (unsigned int j = 0; j < a.k; ++j) {
        float bv = -INFINITY;
        int bi = -1;
        for (unsigned int e = LID; e < a.n_expert; e += DS41_WG) {
            const float v = sel[e];
            if (v == v && (bi < 0 || v > bv)) { bv = v; bi = (int)e; }
        }
        for (unsigned int m = 16; m; m >>= 1) {
            const float ov = shfl_xor(bv, m);
            const int oi = (int)shfl_xor_u((gq_u32)bi, m);
            if (oi >= 0 && (bi < 0 || ov > bv || (ov == bv && oi < bi))) { bv = ov; bi = oi; }
        }
        if (LANE == 0) { rv[WAVE] = bv; ri[WAVE] = bi; }
        wg_barrier();
        if (LID == 0) {
            float v = rv[0];
            int best = ri[0];
            for (unsigned int w = 1; w < 8u; ++w)
                if (ri[w] >= 0 && (best < 0 || rv[w] > v || (rv[w] == v && ri[w] < best))) { v = rv[w]; best = ri[w]; }
            if (best < 0) best = 0;
            ids[j] = best;
            sel[best] = __builtin_nanf("");
        }
        wg_barrier();
    }
    if (LID == 0) {
        float w[DS41_MAX_TOPK_DEV], sum = 0.0f;
        GQ_UNROLL for (unsigned int j = 0; j < DS41_MAX_TOPK_DEV; ++j) {
            w[j] = j < a.k ? ds41_gate_score(lg[ids[j]], a.gating) : 0.0f;
            sum += w[j];
        }
        GQ_UNROLL for (unsigned int j = 0; j < DS41_MAX_TOPK_DEV; ++j)
            if (j < a.k) {
                ((global int *)a.ids)[j] = ids[j];
                F32P(a.w)[j] = ds41_route_weight(w[j], sum, a.norm, a.k, a.scale);
            }
    }
}

GZLA_KERNEL void swiglu(ds41_swiglu_t a) {
    const unsigned int i = GIDX * DS41_WG + LID;
    if (i >= a.n) return;
    F32P(a.out)[i] = ds41_swiglu(CF32P(a.g)[i], CF32P(a.u)[i], a.clamp);
}

GZLA_KERNEL void sum_slots(ds41_sum_t a) {
    const unsigned int i = GIDX * DS41_WG + LID;
    if (i >= a.n) return;
    float acc = 0.0f;
    for (unsigned int s = 0; s < a.n_slots; ++s) acc += CF32P(a.y)[(ulong)s * a.stride + i];
    F32P(a.out)[i] = acc;
}

/* ---- sampling / diagnostics ------------------------------------------------------- */

GZLA_KERNEL void argmax(ds41_argmax_t a) {
    local float rv[8];
    local int ri[8];
    float bv = -INFINITY;
    int bi = -1;
    for (unsigned int i = LID; i < a.n; i += DS41_WG) {
        const float v = CF32P(a.x)[i];
        /* Propagate any non-finite lane through the max reduction. */
        if (!__builtin_isfinite(v)) { bv = INFINITY; bi = (int)i; break; }
        if (bi < 0 || v > bv) { bv = v; bi = (int)i; }
    }
    for (unsigned int m = 16; m; m >>= 1) {
        const float ov = shfl_xor(bv, m);
        const int oi = (int)shfl_xor_u((gq_u32)bi, m);
        if (oi >= 0 && (bi < 0 || ov > bv || (ov == bv && oi < bi))) { bv = ov; bi = oi; }
    }
    if (LANE == 0) { rv[WAVE] = bv; ri[WAVE] = bi; }
    wg_barrier();
    if (LID == 0) {
        float v = rv[0];
        int best = ri[0];
        for (unsigned int w = 1; w < 8u; ++w)
            if (ri[w] >= 0 && (best < 0 || rv[w] > v || (rv[w] == v && ri[w] < best))) { v = rv[w]; best = ri[w]; }
        ((global int *)a.out)[0] = __builtin_isfinite(v) ? best : -1;
    }
}

GZLA_KERNEL void check_finite(ds41_check_t a) {
    const unsigned int i = GIDX * DS41_WG + LID;
    if (i < a.n) (void)checked_f32(CF32P(a.x)[i], (global unsigned int *)a.fault);
}
