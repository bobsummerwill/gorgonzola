/* Link-time test double. Use real GGUF/HSACO loaders and AQL submission,
 * then consume the ring synchronously on the CPU. No device or GPU math.
 * Zero-initialized logits and argmax buffers select fixture token zero. */
#include "qwen4.h"

#include <assert.h>
#include <stdio.h>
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
    printf("[mock] largest window %u/%u packets\n", max_window, SLOTS);
}

int __wrap_gzla_kfd_dispatch_sync(gzla_kfd_t *c, const gzla_kernel_t *k,
                                  uint32_t gx, uint32_t gy, uint32_t gz,
                                  uint16_t wx, uint16_t wy, uint16_t wz,
                                  const void *args, size_t bytes, uint64_t limit) {
    int rc = gzla_kfd_dispatch_async(c, k, gx, gy, gz, wx, wy, wz, args, bytes, c->signal);
    if (rc) return rc;
    _Static_assert(offsetof(gzla_qwen4_t, kfd) == 0, "model begins with KFD context");
    const gzla_qwen4_t *m = (const gzla_qwen4_t *)c;
    assert(wptr == c->write_idx && doorbell == wptr - 1 && wptr > rptr);
    assert(wptr - rptr < SLOTS / 2);
    if (wptr - rptr > max_window) max_window = (unsigned)(wptr - rptr);
    while (rptr < wptr) {
        unsigned slot = rptr % SLOTS;
        const gzla_aql_dispatch_pkt_t *pkt = &ring[slot];
        assert((pkt->header & 255) == GZLA_HSA_PKT_TYPE_KERNEL_DISPATCH);
        assert(pkt->kernarg_address == (uintptr_t)kernargs[slot]);
        assert(pkt->completion_signal == (rptr == doorbell ? (uintptr_t)&signal : 0));
        unsigned flag_offset = 0;
        if (pkt->kernel_object == m->k_moe_topk_shexp.kernel_object ||
            pkt->kernel_object == m->k_pf_moe_topk.kernel_object) flag_offset = 64;
        if (pkt->kernel_object == m->k_argmax1.kernel_object ||
            pkt->kernel_object == m->k_argmax2.kernel_object) flag_offset = 32;
        if (pkt->kernel_object == m->k_argmax2.kernel_object) {
            int32_t *out = m->b_arg_out.ptr;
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
