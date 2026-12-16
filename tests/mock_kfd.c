/* Link-time test double. Use real GGUF/HSACO loaders and AQL submission,
 * then consume the ring synchronously on the CPU. No device or GPU math.
 * Zero-initialized logits and argmax buffers select fixture token zero. */
#include "qwen4.h"

#include <assert.h>
#include <stdio.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

enum { SLOTS = 4096 };
static gzla_aql_dispatch_pkt_t ring[SLOTS];
static uint8_t kernargs[SLOTS][256];
static gzla_amd_signal_t signal;
static uint64_t rptr, wptr, doorbell;
static uint32_t fault;
static unsigned max_window;

/* Test fixtures put distinct FP16 scale markers at the two expert boundaries.
 * Check both direct copies (Flash-Next) and row-repacked Q4_0. */
static void check_tp_weights(const gzla_qwen4_t *m, unsigned rank) {
    assert(m->tp && rank < 2);
    assert(!!m->output_lm_head.buf.ptr == !rank);
    for (unsigned il = 0; il < m->hp.n_layer; ++il) {
        const gzla_qwen4_layer_t *l = &m->layers[il];
        const gzla_gpu_weight_t *w[] = { &l->ffn_gate_exps, &l->ffn_up_exps, &l->ffn_down_exps };
        const char *kind[] = {"gate", "up", "down"};
        for (unsigned i = 0; i < 3; ++i) {
            char name[128];
            snprintf(name, sizeof(name), "blk.%u.ffn_%s_exps.weight", il, kind[i]);
            const gzla_gguf_tensor_t *t = gzla_gguf_find(&m->gguf, name);
            assert(t && w[i]->type == t->type);
            if (t->type == GGML_TYPE_Q4_0) {
                assert(w[i]->buf.size == gzla_repack_q4_0_bytes(t->ne[1] * t->ne[2] / 2, t->ne[0]));
                assert(*(float *)w[i]->buf.ptr == 1.0f + rank);
            } else {
                assert(w[i]->buf.size == t->nbytes / 2);
                assert(gzla_fp16_to_f32(*(uint16_t *)w[i]->buf.ptr) == 1.0f + rank);
            }
        }
        assert(!!l->ffn_gate_shexp.buf.ptr == !rank);
        assert(!!l->ffn_up_shexp.buf.ptr == !rank);
        assert(!!l->ffn_down_shexp.buf.ptr == !rank);
    }
}

/* Supply deterministic partials at the GPU release fence. At the next GPU
 * acquire, both ranks must observe the sum through the HC input pointer. */
static void check_tp_window(const gzla_qwen4_t *m, unsigned rank, const void *args) {
    static float *pending;
    static unsigned reductions;
    const gzla_kfd_t *c = &m->kfd;
    if (!rptr) check_tp_weights(m, rank);
    if (pending) {
        unsigned slot = rptr % SLOTS;
        uint64_t block;
        memcpy(&block, kernargs[slot] + 8, sizeof(block));
        assert(block == (uintptr_t)pending);
        assert(((ring[slot].header >> 9) & 3) == GZLA_HSA_FENCE_SCOPE_SYSTEM);
        for (unsigned i = 0; i < c->window_tokens * m->hp.n_embd; ++i)
            assert(pending[i] == (float)(3 + 2 * i));
        pending = NULL;
    }
    if (!c->internal_sync) {
        assert(reductions == m->hp.n_layer);
        reductions = 0;
        return;
    }
    ++reductions;
    assert(((ring[doorbell % SLOTS].header >> 11) & 3) == GZLA_HSA_FENCE_SCOPE_SYSTEM);
    if (c->window_tokens > 1) {
        /* Grouped up/down operate on the local range of the global prefix
         * sums. The two packets immediately precede combine + drain. */
        const unsigned half = m->hp.n_expert / 2;
        for (unsigned j = 0; j < 2; ++j) {
            unsigned slot = (doorbell - 3 + j) % SLOTS;
            uint64_t off;
            memcpy(&off, kernargs[slot] + (3 - j) * sizeof(off), sizeof(off));
            assert(off == m->pb_exp_off.gpu_va + rank * half * sizeof(uint32_t));
            assert(ring[slot].grid_size_y == half);
        }
    }
    uint64_t hidden;
    memcpy(&hidden, args, sizeof(hidden));
    pending = c->window_tokens == 1 ? m->b_block_out.ptr : m->pb_block_out.ptr;
    assert(hidden == (uintptr_t)pending);
    for (unsigned i = 0; i < c->window_tokens * m->hp.n_embd; ++i)
        pending[i] = (float)(1 + rank + i);
}

int __wrap_gzla_kfd_open(gzla_kfd_t *c) {
    assert(!getenv("TEST_FORBID_QUEUE"));
    *c = (gzla_kfd_t){
        .queue_created = true, .kfd_fd = -1, .drm_fd = -1,
        .ring_slots = SLOTS, .ring_buf.ptr = ring, .signal = &signal,
        .kernarg_base = kernargs, .kernarg_cap = sizeof(kernargs),
        .rptr = &rptr, .wptr = &wptr, .doorbell = &doorbell, .fault_flag = &fault
    };
    return 0;
}

int __wrap_gzla_kfd_alloc(gzla_kfd_t *c, size_t bytes, bool exec, bool uc, gzla_kfd_buf_t *b) {
    (void)c;
    (void)exec;
    (void)uc;
    void *ptr = calloc(1, bytes);
    assert(ptr);
    *b = (gzla_kfd_buf_t){ .ptr = ptr, .gpu_va = (uintptr_t)ptr, .size = bytes };
    return 0;
}

void __wrap_gzla_kfd_free(gzla_kfd_t *c, gzla_kfd_buf_t *b) {
    assert(!c->queue_created || c->write_idx == c->completed_idx);
    free(b->ptr);
    *b = (gzla_kfd_buf_t){0};
}

int __wrap_gzla_kfd_destroy_queue(gzla_kfd_t *c) {
    c->queue_created = false;
    return 0;
}

void __wrap_gzla_kfd_close(gzla_kfd_t *c) {
    assert(!c->queue_created);
    if (getenv("TEST_FORBID_SUBMIT")) assert(!c->write_idx && !wptr);
    printf("[mock] largest window %u/%u packets\n", max_window, SLOTS);
}

int __wrap_gzla_kfd_dispatch_sync(gzla_kfd_t *c, const gzla_kernel_t *k,
                                  uint32_t gx, uint32_t gy, uint32_t gz,
                                  uint16_t wx, uint16_t wy, uint16_t wz,
                                  const void *args, size_t bytes, uint64_t limit) {
    assert(!getenv("TEST_FORBID_SUBMIT"));
    int rc = gzla_kfd_dispatch_async(c, k, gx, gy, gz, wx, wy, wz, args, bytes, c->signal);
    if (rc) return rc;
    const char *canary = getenv("TEST_CANARY");
    if (canary) {
        uint64_t addr;
        uint32_t magic, mask;
        assert(gx == 32 && wx == 32 && bytes == 16 && rptr + 1 == wptr);
        memcpy(&addr, kernargs[rptr] + 0, 8);
        memcpy(&magic, kernargs[rptr] + 8, 4);
        memcpy(&mask, kernargs[rptr] + 12, 4);
        assert(mask == strtoul(canary, NULL, 0));
        if (mask == 1 || getenv("TEST_FALLTHROUGH")) *(uint32_t *)(uintptr_t)addr = magic;
        else fault = 2;
        ++rptr;
        signal.value = 0;
        return gzla_kfd_wait_signal(c, &signal, limit);
    }
    _Static_assert(offsetof(gzla_qwen4_t, kfd) == 0, "model begins with KFD context");
    const gzla_qwen4_t *m = (const gzla_qwen4_t *)c;
    assert(wptr == c->write_idx && doorbell == wptr - 1 && wptr > rptr);
    if (getenv("TEST_TP_RANK")) check_tp_window(m, (unsigned)atoi(getenv("TEST_TP_RANK")), args);
    assert(wptr - rptr < SLOTS / 2);
    if (wptr - rptr > max_window) max_window = (unsigned)(wptr - rptr);
    static int captured_row = -1;
    int verify_rows = 0;
    while (rptr < wptr) {
        unsigned slot = rptr % SLOTS;
        const gzla_aql_dispatch_pkt_t *pkt = &ring[slot];
        assert((pkt->header & 255) == GZLA_HSA_PKT_TYPE_KERNEL_DISPATCH);
        assert(pkt->kernarg_address == (uintptr_t)kernargs[slot]);
        assert(pkt->completion_signal == (rptr == doorbell ? (uintptr_t)&signal : 0));
        unsigned flag_offset = 0;
        if (pkt->kernel_object == m->k_qsa_attn.kernel_object ||
            pkt->kernel_object == m->k_pf_qsa_attn.kernel_object) flag_offset = 64;
        if (getenv("TEST_KV_TRACE") && pkt->kernel_object == m->k_buf_copy.kernel_object) {
            uint64_t dst, src;
            memcpy(&dst, kernargs[slot], 8);
            memcpy(&src, kernargs[slot] + 8, 8);
            if (dst == m->mtp.b_hidden_in.gpu_va && src >= m->pb_cur.gpu_va &&
                src < m->pb_cur.gpu_va + m->pb_cur.size)
                captured_row = (int)((src - m->pb_cur.gpu_va) / (m->hp.n_embd * 4u));
        }
        if (pkt->kernel_object == m->k_qsa_rope.kernel_object ||
            pkt->kernel_object == m->k_pf_qsa_rope.kernel_object) {
            flag_offset = 112;
            float eps;
            memcpy(&eps, kernargs[slot] + 108, 4);
            assert(eps == m->hp.rms_norm_eps);
            if (getenv("TEST_EPS")) assert(eps == 1.0f);
            uint64_t kc;
            memcpy(&kc, kernargs[slot] + 72, 8);
            if (getenv("TEST_KV_TRACE") && kc == m->mtp.layer.k_cache.gpu_va) {
                uint32_t pos;
                memcpy(&pos, kernargs[slot] + 104, 4);
                assert(pos == m->mtp.kv_pos);
                assert(*(float *)m->b_cos.ptr == (float)cos(c->window_ctx_end - 1));
                printf("[draft] slot=%u rope=%u token=%.0f row=%d\n", pos, c->window_ctx_end - 1,
                       *(float *)m->mtp.b_tok_emb.ptr, captured_row);
                captured_row = -1;
            }
        }
        if (pkt->kernel_object == m->k_moe_topk_shexp.kernel_object ||
            pkt->kernel_object == m->k_pf_moe_topk.kernel_object) flag_offset = 64;
        if (pkt->kernel_object == m->k_argmax1.kernel_object ||
            pkt->kernel_object == m->k_argmax2.kernel_object) flag_offset = 32;
        if (pkt->kernel_object == m->k_argmax2.kernel_object) {
            int32_t *out = m->b_arg_out.ptr;
            if (getenv("TEST_KV_TRACE")) {
                uint64_t dst;
                memcpy(&dst, kernargs[slot] + 16, 8);
                if (dst == m->b_arg_out.gpu_va) *out = 1;
                else {
                    assert(dst == m->mtp.b_verify_argmax.gpu_va + verify_rows * 4u);
                    *(int32_t *)(uintptr_t)dst = m->mtp.stats.total_steps < 2 ?
                        verify_rows < (int)m->mtp.n_draft : verify_rows == 0;
                    ++verify_rows;
                }
            }
            if (getenv("TEST_BAD_ARGMAX")) *out = (int32_t)m->hp.vocab_size;
            if (getenv("TEST_SEQUENCE")) *out = m->tok_hist[m->tok_pos] + 1;
        }
        if (pkt->kernel_object == m->k_check_finite.kernel_object) flag_offset = 16;
        if (flag_offset) {
            uint64_t ptr;
            memcpy(&ptr, kernargs[slot] + flag_offset, sizeof(ptr));
            assert(ptr == (uintptr_t)&fault);
        }
        ++rptr;
    }
    if (verify_rows) {
        printf("[verify] base=%u draft=%u rows=%d\n", m->tok_pos, m->mtp.kv_pos, verify_rows);
        if (getenv("TEST_BAD_VERIFY")) fault = 1;
    }
    assert(k == &m->k_check_finite);
    /* Let the loopback test close its client during an exact window. */
    const char *control = getenv("TEST_WINDOW_FD");
    if (control) {
        int fd = atoi(control);
        char ack;
        assert(write(fd, c->window_tokens == 1 ? "D" : "P", 1) == 1);
        assert(read(fd, &ack, 1) == 1);
    }
    if (getenv("TEST_SLOW_WINDOW") && c->window_ctx_end == Q4_BATCH_MAX)
        c->window_start_us -= limit / 3;
    if (getenv("TEST_FAIL_DECODE") && c->window_tokens == 1) fault = 1;
    signal.value = 0;
    return gzla_kfd_wait_signal(c, &signal, limit);
}
