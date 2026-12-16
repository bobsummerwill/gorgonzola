#define _GNU_SOURCE
#include <arpa/inet.h>
#include <assert.h>
#include <elf.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <linux/kfd_ioctl.h>
#include <pthread.h>
#include <stdarg.h>
#include <sys/ioctl.h>
#include <unistd.h>
#include "abi_hash.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "arch.h"
#include "gguf.h"
#include "gzla.h"
#include "hsaco.h"
#include "kfd.h"
#include "qwen4.h"
#include "server.h"

#define global
#define fma fmaf
#include "../kernels/tp_moe.h"
#undef fma
#undef global

void test_wave_selection(void);
void test_attention_faults(void);

static void test_arch_profiles(void) {
    const gzla_arch_profile_t *p395 = gzla_arch_by_id(GZLA_ARCH_STRIX_395);
    const gzla_arch_profile_t *p495 = gzla_arch_by_id(GZLA_ARCH_GORGON_495);
    assert(p395->cu_count == 40 && p395->wave_size == 32 && p395->mall_mb == 32);
    assert(p495->id == GZLA_ARCH_GORGON_495 && p495->peak_bw_gb_s > p395->peak_bw_gb_s);
    assert(gzla_arch_from_gfx_version(110501)->id == GZLA_ARCH_STRIX_395);
    assert(gzla_arch_from_gfx_version(110502)->id == GZLA_ARCH_GORGON_495);
    printf("  [PASS] test_arch_profiles\n");
}

static void test_aql_packet_layout(void) {
    assert(GZLA_HSA_PKT_TYPE_INVALID == 1u);
    assert(sizeof(gzla_amd_queue_t) == 256 && _Alignof(gzla_amd_queue_t) == 64);
    assert(offsetof(gzla_amd_queue_t, queue_inactive_signal) == 0xc0);
    assert(offsetof(gzla_amd_queue_t, read_dispatch_id_field_base_byte_offset) == 0x88);
    assert(GZLA_SIGNAL_OFFSET >= sizeof(gzla_amd_queue_t) && GZLA_SIGNAL_OFFSET % 64 == 0);
    assert(sizeof(gzla_aql_dispatch_pkt_t) == 64);
    assert(sizeof(gzla_amd_signal_t) == 64);
    uint16_t h = gzla_aql_header(GZLA_HSA_PKT_TYPE_KERNEL_DISPATCH, true,
                                 GZLA_HSA_FENCE_SCOPE_SYSTEM, GZLA_HSA_FENCE_SCOPE_SYSTEM);
    assert((h & 0xFFu) == 2u);
    assert(((h >> 8) & 1u) == 1u);
    assert(((h >> 9) & 3u) == 2u);
    assert(((h >> 11) & 3u) == 2u);
    printf("  [PASS] test_aql_packet_layout\n");
}

static int submit(gzla_kfd_t *c, const void *args, size_t n, gzla_amd_signal_t *sig) {
    gzla_kernel_t k = { .kernel_object = 64, .kernarg_size = (uint32_t)n };
    return gzla_kfd_dispatch_async(c, &k, 32, 2, 1, 32, 1, 1, args, n, sig);
}

static void test_aql_faults(void) {
    gzla_aql_dispatch_pkt_t ring[4] = {0};
    gzla_amd_signal_t sig = {0};
    uint64_t read = 0, write = 0, bell = 99;
    uint8_t ka[1024] = {0}, arg = 42;
    gzla_kfd_t fresh = { .queue_created = true, .ring_slots = 4, .ring_buf.ptr = ring,
        .kernarg_base = ka, .kernarg_cap = sizeof(ka), .signal = &sig, .rptr = &read,
        .wptr = &write, .doorbell = &bell };
    gzla_kfd_t c = fresh;
    gzla_kernel_t k = { .kernel_object = 64, .kernarg_size = 2 };
    assert(gzla_kfd_dispatch_async(&c, &k, 32, 1, 1, 32, 1, 1, &arg, 1, &sig) == -EINVAL);
    assert(c.faulted && !c.write_idx && !write && bell == 99 && !ka[0] &&
           !ring[0].header_setup && !ring[0].kernel_object && !sig.value);
    uint8_t args[40] = {0};
    const size_t bad_sizes[] = {27, 29, 31, 33, 40};
    k.kernarg_size = 28;
    for (unsigned i = 0; i < sizeof(bad_sizes) / sizeof(*bad_sizes); ++i) {
        c = fresh;
        assert(gzla_kfd_dispatch_async(&c, &k, 32, 1, 1, 32, 1, 1, args, bad_sizes[i], &sig) == -EINVAL);
        assert(c.faulted && !write && bell == 99 && !sig.value);
    }
    c = fresh;
    k.kernarg_size = 8; /* Descriptor shrunk from 32 bytes. */
    assert(gzla_kfd_dispatch_async(&c, &k, 32, 1, 1, 32, 1, 1, args, 32, &sig) == -EINVAL);
    c = fresh;
    assert(submit(&c, &arg, 257, NULL) == -EINVAL && c.faulted);
    assert(submit(&c, &arg, 1, &sig) == -EINVAL);
    assert(!write && bell == 99 && !ka[0] && !sig.value);
    c = fresh;
    assert(submit(&c, NULL, 1, NULL) == -EINVAL && c.faulted);
    c = fresh;
    read = 1;
    assert(submit(&c, &arg, 1, NULL) == -EIO && c.last_error == -EIO);
    read = 0;
    assert(submit(&c, NULL, 0, NULL) == -EIO && !write);
    c = fresh;
    gzla_kfd_mark_cpu_write(&c);
    assert(!submit(&c, &arg, 1, NULL) && !submit(&c, &arg, 1, NULL));
    assert(ring[0].setup == 2 && (ring[0].header & 255) == 2);
    assert(((ring[0].header >> 9) & 3) == GZLA_HSA_FENCE_SCOPE_SYSTEM);
    assert(((ring[1].header >> 9) & 3) == GZLA_HSA_FENCE_SCOPE_AGENT);
    assert(ka[0] == arg && ka[256] == arg);
    assert(!submit(&c, NULL, 0, &sig) && sig.value == 1 && write == 3 && bell == 2);
    assert(gzla_kfd_wait_signal(&c, &sig, 1) == -ETIMEDOUT);
    sig.value = 0;
    assert(submit(&c, NULL, 0, &sig) == -ETIMEDOUT && c.faulted && write == 3 && bell == 2);
    assert(gzla_kfd_wait_signal(&c, &sig, 1) == -ETIMEDOUT);
    c = fresh;
    assert(!submit(&c, &arg, 1, &sig));
    assert(((ring[0].header >> 11) & 3u) == GZLA_HSA_FENCE_SCOPE_SYSTEM);
    sig.value = 0;
    assert(!gzla_kfd_wait_signal(&c, &sig, 100));
    assert(!submit(&c, &arg, 1, NULL));
    assert(((ring[1].header >> 9) & 3u) == GZLA_HSA_FENCE_SCOPE_SYSTEM);
    c = fresh;
    for (unsigned i = 0; i < 4; ++i) {
        assert(!submit(&c, &arg, 1, NULL));
        read = i + 1;
    }
    assert(submit(&c, NULL, 0, NULL) == -EIO); /* fetched, not completed */
    c = fresh;
    c.write_idx = c.last_read = 2;
    read = 1;
    assert(submit(&c, NULL, 0, NULL) == -EIO); /* read pointer regressed */
    c = fresh;
    c.write_idx = write = 3;
    c.window_timeout_us = 10;
    read = 0;
    assert(submit(&c, NULL, 0, NULL) == -ETIMEDOUT && write == 3 && bell == 2);
    printf("  [PASS] test_aql_faults\n");
}

/* No real ioctls in the host suite. Check the state at the ioctl boundary. */
static gzla_amd_signal_t *late_signal;
static unsigned destroys, polls, poll_result;
static unsigned expected_events = 2, empty_polls;
static int poll_error, destroy_error;
static uint32_t *trap_on_poll;

int __wrap_ioctl(int fd, unsigned long op, ...) {
    assert(fd == -1);
    if (op == AMDKFD_IOC_DESTROY_QUEUE) {
        if (late_signal) assert(!__atomic_load_n(&late_signal->value, __ATOMIC_ACQUIRE));
        ++destroys;
        if (destroy_error) { errno = destroy_error; return -1; }
        return 0;
    }
    assert(op == AMDKFD_IOC_WAIT_EVENTS);
    va_list ap;
    va_start(ap, op);
    struct kfd_ioctl_wait_events_args *wait = va_arg(ap, struct kfd_ioctl_wait_events_args *);
    va_end(ap);
    struct kfd_event_data *events = (void *)(uintptr_t)wait->events_ptr;
    assert(!wait->timeout && !wait->wait_for_all && wait->num_events == expected_events);
    assert(events[0].event_id == 17 && (expected_events == 1 || events[1].event_id == 24));
    ++polls;
    if (trap_on_poll) __atomic_fetch_or(trap_on_poll, 2u, __ATOMIC_RELEASE);
    if (poll_error) {
        errno = poll_error;
        poll_error = 0;
        return -1;
    }
    wait->wait_result = empty_polls ? KFD_IOC_WAIT_RESULT_TIMEOUT : poll_result;
    if (empty_polls) --empty_polls;
    return 0;
}

static void *complete_late(void *arg) {
    gzla_amd_signal_t *sig = arg;
    usleep(20000);
    __atomic_store_n(&sig->value, 0, __ATOMIC_RELEASE);
    return NULL;
}

static void test_late_signal(void) {
    assert(!setenv("GZLA_TIMEOUT_SCALE", "2", 1));
    assert(gzla_kfd_deadline_us(1000, 8, 200) == 5200);
    assert(!setenv("GZLA_TIMEOUT_SCALE", "nan", 1));
    assert(gzla_kfd_deadline_us(1000, 1, 0) == 1000);
    unsetenv("GZLA_TIMEOUT_SCALE");
    assert(!setenv("GZLA_QUEUE_GRACE_S", "2", 1));
    gzla_amd_signal_t sig = { .value = 1 };
    uint64_t read = 1; /* Already fetched. Still must wait for completion. */
    gzla_kfd_t c = { .kfd_fd = -1, .queue_created = true, .pending = &sig,
                     .write_idx = 1, .rptr = &read };
    assert(gzla_kfd_wait_signal(&c, &sig, 100) == -ETIMEDOUT && c.pending == &sig);
    late_signal = &sig;
    pthread_t worker;
    assert(!pthread_create(&worker, NULL, complete_late, &sig));
    assert(!gzla_kfd_destroy_queue(&c));
    assert(!pthread_join(worker, NULL));
    assert(destroys == 1 && !c.queue_created && !c.pending && c.faulted && c.completed_idx == 1);
    late_signal = NULL;
    unsetenv("GZLA_QUEUE_GRACE_S");
    printf("  [PASS] test_late_signal\n");
}

static void test_drain_faults(void) {
    gzla_amd_signal_t sig = {0};
    uint32_t flag = 0;
    gzla_kfd_t clean = { .kfd_fd = -1, .fault_flag = &flag, .pending = &sig,
                         .exception_count = 2, .exception_ids = {17, 24} };
    gzla_kfd_t c = clean;
    poll_result = KFD_IOC_WAIT_RESULT_TIMEOUT;
    assert(!gzla_kfd_wait_signal(&c, &sig, 1) && polls == 1);
    c = clean;
    flag = 1;
    assert(gzla_kfd_wait_signal(&c, &sig, 1) == -EIO && c.faulted);
    flag = 0;
    assert(gzla_kfd_wait_signal(&c, &sig, 1) == -EIO && polls == 2);
    c = clean;
    poll_result = KFD_IOC_WAIT_RESULT_COMPLETE;
    assert(gzla_kfd_wait_signal(&c, &sig, 1) == -EIO && c.faulted && c.hw_exception && polls == 3);
    c = clean;
    poll_result = KFD_IOC_WAIT_RESULT_FAIL;
    assert(gzla_kfd_wait_signal(&c, &sig, 1) == -EIO && c.faulted && c.hw_exception && polls == 4);
    c = clean;
    poll_result = KFD_IOC_WAIT_RESULT_TIMEOUT;
    flag = 2;
    assert(gzla_kfd_wait_signal(&c, &sig, 1) == -EIO && c.faulted && !c.hw_exception);

    float logits[] = {-2, 3, 3};
    assert(gzla_server_sample_logits(logits, 3, 0, 1) == 1);
    assert(gzla_server_sample_logits(logits, 3, 1, 0.01f) >= 0);
    const float bad[] = {NAN, INFINITY, -INFINITY};
    for (int i = 0; i < 3; ++i) {
        logits[2] = bad[i];
        assert(gzla_server_sample_logits(logits, 3, 0, 1) == -EIO);
        assert(gzla_server_sample_logits(logits, 3, 1, 1) == -EIO);
    }
    printf("  [PASS] test_drain_faults\n");
}

static void test_exception_teardown(void) {
    gzla_amd_signal_t sig = { .value = 1 };
    gzla_kfd_t busy = { .kfd_fd = -1, .queue_created = true, .pending = &sig, .write_idx = 1,
                        .exception_count = 1, .exception_ids = {17} };
    expected_events = 1;
    polls = destroys = 0;
    poll_error = EINTR;
    poll_result = KFD_IOC_WAIT_RESULT_COMPLETE;
    assert(!setenv("GZLA_QUEUE_GRACE_S", "1", 1));
    gzla_kfd_t c = busy;
    assert(gzla_kfd_wait_signal(&c, &sig, 1000000) == -EIO);
    assert(c.hw_exception && c.pending == &sig && polls == 2 && c.window_elapsed_us < 1000000);
    assert(!gzla_kfd_destroy_queue(&c) && !c.pending && destroys == 1 && polls == 2);
    c = busy;
    poll_error = EIO;
    assert(gzla_kfd_wait_signal(&c, &sig, 1) == -EIO && c.hw_exception);
    assert(!gzla_kfd_destroy_queue(&c) && destroys == 2 && polls == 3);
    c = busy;
    empty_polls = 1; /* An exception arrives after the grace period begins. */
    assert(!gzla_kfd_destroy_queue(&c) && c.hw_exception && destroys == 3 && polls == 5);
    c = busy;
    assert(!setenv("GZLA_QUEUE_GRACE_S", "0", 1));
    assert(!gzla_kfd_destroy_queue(&c) && !c.hw_exception && destroys == 4 && polls == 5);
    assert(sig.value == 1 && !c.completed_idx);
    unsetenv("GZLA_QUEUE_GRACE_S");
    expected_events = 2;
    printf("  [PASS] test_exception_teardown\n");
}

static void test_trap_teardown(void) {
    uint32_t flag = 2;
    gzla_amd_signal_t sig = {0};
    gzla_kfd_t busy = { .kfd_fd = -1, .queue_created = true, .pending = &sig, .write_idx = 1,
                        .fault_flag = &flag, .exception_count = 2, .exception_ids = {17, 24} };
    assert(!setenv("GZLA_QUEUE_GRACE_S", "1", 1));
    for (int pending = 0; pending <= 1; ++pending) {
        for (int event = 0; event <= 1; ++event) {
            gzla_kfd_t c = busy;
            sig.value = pending;
            flag = 2;
            polls = destroys = 0;
            poll_result = event ? KFD_IOC_WAIT_RESULT_COMPLETE : KFD_IOC_WAIT_RESULT_TIMEOUT;
            assert(gzla_kfd_wait_signal(&c, &sig, 100) == -EIO);
            assert(c.trap_fault && c.hw_exception == event && c.faulted && !!c.pending == pending);
            flag = 0; /* The host reason stays sticky. */
            assert(!gzla_kfd_destroy_queue(&c) && destroys == 1 && polls == 1);
        }
    }
    poll_result = KFD_IOC_WAIT_RESULT_TIMEOUT;
    for (int during = 0; during <= 1; ++during) {
        gzla_kfd_t c = busy;
        polls = destroys = 0;
        flag = 0;
        assert(gzla_kfd_wait_signal(&c, &sig, 100) == -ETIMEDOUT);
        if (during) trap_on_poll = &flag;
        else flag = 2;
        destroy_error = EIO;
        assert(gzla_kfd_destroy_queue(&c) < 0 && c.queue_created && c.pending == &sig);
        assert(c.trap_fault && polls == 1u + during && destroys == 1);
        trap_on_poll = NULL;
        destroy_error = 0;
        assert(!gzla_kfd_destroy_queue(&c) && destroys == 2 && polls == 1u + during);
    }
    unsetenv("GZLA_QUEUE_GRACE_S");
    printf("  [PASS] test_trap_teardown (pending, retired, combined event, late trap, failed destroy)\n");
}

static void test_q5_0_dequant(void) {
    uint8_t packed[44] = {0};
    float dst[64];
    for (unsigned b = 0; b < 2; ++b) {
        uint8_t *block = packed + 22 * b;
        block[1] = b ? 0xc0 : 0x3c; /* -2 and +1 */
        for (unsigned i = 0; i < 32; ++i) {
            unsigned q = b ? 31 - i : i;
            block[2 + i / 8] |= (q >> 4) << (i % 8);
            block[6 + i % 16] |= (q & 15) << (4 * (i / 16));
        }
    }
    assert(gzla_dequant_row(GGML_TYPE_Q5_0, packed, dst, 63) < 0);
    assert(!gzla_dequant_row(GGML_TYPE_Q5_0, packed, dst, 64));
    for (int i = 0; i < 32; ++i) {
        assert(dst[i] == i - 16);
        assert(dst[i + 32] == (15 - i) * -2);
    }
    printf("  [PASS] test_q5_0_dequant\n");
}

static void test_prefill_failure(void) {
    /* Let gather complete, then fail the first non-final chunk at submission.
     * The single-token tail must never touch its embedding or history. */
    int32_t tokens[Q4_BATCH_MAX + 1] = {0}, history[Q4_BATCH_MAX + 1];
    float embedding = 1, res[Q4_BATCH_MAX * 4], cs[Q4_BATCH_MAX], sn[Q4_BATCH_MAX];
    gzla_gguf_tensor_t table = { .type = GGML_TYPE_F32, .data = &embedding };
    gzla_qwen4_t m = {
        .hp = { .n_embd = 1, .n_layer = 1, .hc_count = 4, .vocab_size = 1, .ple_layer = -1,
                .n_rot = 2, .rope_freq_base = 10000 },
        .t_tok_embd = &table, .tok_hist = history, .max_ctx = Q4_BATCH_MAX + 1,
        .pb_res_hc.ptr = res, .pb_cos.ptr = cs, .pb_sin.ptr = sn
    };
    history[0] = history[Q4_BATCH_MAX] = -1;
    assert(gzla_qwen4_forward_argmax(&m, -1) < 0);
    tokens[Q4_BATCH_MAX] = 1;
    const float *logits = &embedding;
    assert(gzla_qwen4_prefill(&m, tokens, m.max_ctx, true, &logits) == -EINVAL && !logits);
    assert(history[0] == -1 && !m.kfd.faulted);
    tokens[Q4_BATCH_MAX] = 0;
    assert(gzla_qwen4_prefill(&m, tokens, m.max_ctx, false, &logits) == -EINVAL && !logits);
    assert(history[0] == 0 && history[Q4_BATCH_MAX] == -1 && !m.tok_pos);
    assert(m.kfd.faulted && m.kfd.last_error == -EINVAL);
    m.mtp.loaded = true;
    m.mtp.n_draft = 1;
    int32_t out[2] = {-1, -1};
    assert(gzla_qwen4_mtp_step(&m, 0, out, NULL) == -EINVAL);
    assert(out[0] == -1 && !m.mtp.kv_pos && !m.tok_pos);
    printf("  [PASS] test_prefill_failure\n");
}

static void test_bad_hsaco(void) {
    struct {
        Elf64_Ehdr e;
        Elf64_Phdr ph;
        Elf64_Shdr sh[3];
        Elf64_Sym sym[3];
        char strings[64];
        uint8_t kd[64];
        uint8_t text[260];
    } obj = {0};
    uint8_t *elf = (uint8_t *)&obj;
    Elf64_Ehdr *e = &obj.e;
    memcpy(e->e_ident, ELFMAG, SELFMAG);
    e->e_ident[EI_CLASS] = ELFCLASS64;
    e->e_ident[EI_DATA] = ELFDATA2LSB;
    e->e_ident[EI_OSABI] = 64;
    e->e_ident[EI_ABIVERSION] = 4;
    e->e_type = ET_DYN;
    e->e_machine = EM_AMDGPU;
    e->e_flags = 0x4a;
    e->e_ehsize = sizeof(*e);
    e->e_phoff = (uint8_t *)&obj.ph - elf;
    e->e_phnum = 1;
    e->e_phentsize = sizeof(obj.ph);
    e->e_shoff = (uint8_t *)obj.sh - elf;
    e->e_shnum = 3;
    e->e_shentsize = sizeof(obj.sh[0]);
    obj.ph = (Elf64_Phdr){ .p_type = PT_LOAD, .p_flags = PF_R | PF_X, .p_offset = obj.kd - elf,
                           .p_vaddr = 192, .p_memsz = 324, .p_filesz = 324 };
    obj.sh[1] = (Elf64_Shdr){ .sh_type = SHT_SYMTAB, .sh_offset = (uint8_t *)&obj.sym - elf,
                              .sh_size = sizeof(obj.sym), .sh_entsize = sizeof(obj.sym[0]), .sh_link = 2 };
    obj.sh[2] = (Elf64_Shdr){ .sh_type = SHT_STRTAB, .sh_offset = (uint8_t *)obj.strings - elf,
                              .sh_size = sizeof(obj.strings) };
    obj.sym[0] = (Elf64_Sym){ .st_value = 192, .st_name = 1, .st_shndx = 1,
                              .st_info = ELF64_ST_INFO(STB_GLOBAL, STT_OBJECT), .st_size = 64 };
    obj.sym[1] = (Elf64_Sym){ .st_value = 256, .st_name = 17, .st_shndx = 1,
                              .st_info = ELF64_ST_INFO(STB_GLOBAL, STT_FUNC), .st_size = 4 };
    obj.sym[2] = obj.sym[1];
    obj.sym[2].st_name = 30;
    obj.sym[2].st_value = 512;
    memcpy(obj.strings + 1, "check_finite.kd\0check_finite\0bar", 33);
    obj.kd[56] = 8;
    obj.kd[16] = 64;
    const uint32_t rsrc1 = 0xe0af0000u;
    memcpy(obj.kd + 48, &rsrc1, 4);
    obj.kd[44] = 0x30;
    obj.kd[52] = 0x84;
    obj.kd[8] = 32;
    obj.kd[57] = 4;
#define FIND_KD() gzla_hsaco_find_kd_offset(elf, sizeof(obj), "check_finite", NULL, NULL, NULL, NULL)
    assert(FIND_KD() == 0);
    obj.kd[17] = 1; /* Aligned, executable, but points to bar. */
    assert(FIND_KD() == -5);
    obj.kd[17] = 0;
    obj.sym[0].st_size = 63;
    assert(FIND_KD() == -5);
    obj.sym[0].st_size = 64;
    obj.sym[0].st_info = ELF64_ST_INFO(STB_GLOBAL, STT_FUNC);
    assert(FIND_KD() == -5);
    obj.sym[0].st_info = ELF64_ST_INFO(STB_GLOBAL, STT_OBJECT);
    obj.sym[1].st_shndx = e->e_shnum;
    assert(FIND_KD() == -5);
    obj.sym[1].st_shndx = 1;
    obj.sym[1].st_size = 261; /* Function extends past the executable segment. */
    assert(FIND_KD() == -5);
    obj.sym[1].st_size = 4;
    obj.kd[56] = 0;
    assert(FIND_KD() == -6);
    obj.kd[56] = 9;
    assert(FIND_KD() == -6);
    obj.kd[56] = 8;
    /* Every bit in RSRC3, RSRC1 and RSRC2 is bound, including reserved bits. */
    for (unsigned byte = 44; byte < 56; ++byte) {
        for (unsigned bit = 0; bit < 8; ++bit) {
            obj.kd[byte] ^= 1u << bit;
            assert(FIND_KD() == -6);
            obj.kd[byte] ^= 1u << bit;
        }
    }
    const uint32_t invalid[] = {0x04, 0x80, 0x88, 0x85, 0x184, 0x80000084u};
    for (size_t i = 0; i < sizeof(invalid) / sizeof(*invalid); ++i) {
        memcpy(obj.kd + 52, &invalid[i], 4);
        assert(FIND_KD() == -6);
    }
    memset(obj.kd + 52, 0, 4);
    obj.kd[52] = 0x84;
    obj.kd[1] = 1; /* 256 bytes of unexpected fixed LDS */
    assert(FIND_KD() == -6);
    obj.kd[1] = 0;
    obj.kd[8] = 28; /* previously accepted by tail rounding */
    assert(FIND_KD() == -6);
    obj.kd[8] = 32;
    gzla_hsaco_t mod = { .elf_copy = elf, .elf_size = sizeof(obj) };
    gzla_kernel_t k;
    assert(!gzla_hsaco_get_kernel(&mod, "check_finite", &k) && k.kernarg_size == 32);
    /* A valid linked ELF with either no ABI symbol or a stale one must
     * fail before any attempt to allocate a GPU mapping. */
    char path[] = "test_abi_XXXXXX";
    int fd = mkstemp(path);
    assert(fd >= 0);
    gzla_kfd_t ctx = { .kfd_fd = -1 };
    assert(write(fd, elf, sizeof(obj)) == sizeof(obj));
    assert(gzla_hsaco_load(&ctx, path, &mod) == -EINVAL && !mod.elf_copy);
    Elf64_Sym saved = obj.sym[0];
    strcpy(obj.strings + 40, "gzla_abi_hash");
    obj.sym[0] = (Elf64_Sym){ .st_value = 224, .st_name = 40, .st_shndx = 1,
                           .st_info = ELF64_ST_INFO(STB_GLOBAL, STT_OBJECT), .st_size = 8 };
    uint64_t hash = GZLA_ABI_HASH ^ 1u;
    memcpy(obj.kd + 32, &hash, 8);
    assert(pwrite(fd, elf, sizeof(obj), 0) == sizeof(obj));
    assert(gzla_hsaco_load(&ctx, path, &mod) == -EINVAL && !mod.elf_copy);
    hash ^= 1u;
    memcpy(obj.kd + 32, &hash, 8);
    assert(pwrite(fd, elf, sizeof(obj), 0) == sizeof(obj));
    assert(!gzla_hsaco_read(path, &mod));
    free(mod.elf_copy);
    close(fd);
    unlink(path);
    obj.sym[0] = saved;
    obj.kd[4] = 1;
    assert(FIND_KD() < 0);
    obj.kd[4] = 0;
    obj.ph.p_flags = PF_R;
    assert(FIND_KD() == -5);
    obj.ph.p_flags |= PF_X;
    obj.sym[0].st_value = 128;
    assert(FIND_KD() == -5);
    obj.sym[0].st_value = 192;
    obj.ph.p_filesz = 63;
    assert(FIND_KD() == -5);
    obj.ph.p_filesz = 325;
    assert(FIND_KD() < 0);
    obj.ph.p_filesz = 324;
    obj.strings[63] = 'x';
    assert(FIND_KD() < 0);
    obj.strings[63] = 0;
    e->e_phoff = UINT64_MAX - 7;
    assert(FIND_KD() < 0);
#undef FIND_KD
    printf("  [PASS] test_bad_hsaco\n");
}

static void test_bad_requests(void) {
    const char *bad[] = { "{\"messages\":[}", "{\"stop\":[}", "{\"messages\":[{\"content\":[}]}",
                          "{\"x\":]}", "{\"x\":[1,]}", "{\"x\":\"\\u0\"}", "{\"x\":1e}", "{\"x\":true" };
    char out[128];
    gzla_stop_list_t stops;
    for (unsigned i = 0; i < sizeof(bad) / sizeof(*bad); ++i) {
        assert(!gzla_server_build_chatml_prompt(bad[i], out, sizeof(out)));
        gzla_server_parse_stops(bad[i], &stops);
        assert(stops.count == 0);
        assert(!gzla_server_thinking_disabled(bad[i]));
    }
    size_t n;
#define LENGTH(s) gzla_server_body_length("POST / HTTP/1.1\r\nContent-Length: " s "\r\n\r\n", 100, &n)
    assert(LENGTH("100") == 0 && n == 100);
    assert(LENGTH("101") == 413 && LENGTH("184467440737095516160") == 413);
    assert(LENGTH("-1") == 400 && LENGTH("4x") == 400);
    assert(LENGTH("1\r\nContent-Length: 1") == 400);
#undef LENGTH
    const char *body = "{\"messages\":[{\"role\":\"u\"},{\"role\":\"v\"}]}";
    size_t prompt_len = gzla_server_build_chatml_prompt(body, out, sizeof(out));
    assert(prompt_len && strstr(out, "<|im_start|>assistant\n"));
    assert(gzla_server_build_chatml_prompt(body, out, prompt_len + 1) == prompt_len);
    assert(!gzla_server_build_chatml_prompt(body, out, prompt_len));
    assert(!gzla_server_build_chatml_prompt(body, out, 40));
    assert(!gzla_server_build_chatml_prompt(
        "{\"messages\":[{\"role\":\"u\",\"content\":\"a\\u0000b\"}]}", out, sizeof(out)));
    printf("  [PASS] test_bad_requests\n");
}

static void test_gzla_pack_unpack_gemv(void) {
    const uint32_t M = 16, K = 2048;
    float *w_fp32 = (float *)malloc((size_t)M * K * sizeof(float));
    float *w_rec  = (float *)malloc((size_t)M * K * sizeof(float));
    float *x      = (float *)malloc(K * sizeof(float));
    float *y_q4   = (float *)malloc(M * sizeof(float));
    float *y_ref  = (float *)malloc(M * sizeof(float));
    size_t q_bytes = gzla_q4_matrix_bytes(M, K);
    uint8_t *w_q4 = (uint8_t *)malloc(q_bytes);

    for (size_t i = 0; i < (size_t)M * K; i++) w_fp32[i] = sinf((float)i * 0.023f) * 1.5f;
    for (uint32_t k = 0; k < K; k++) x[k] = cosf((float)k * 0.019f);

    gzla_pack_q4_matrix(w_fp32, w_q4, M, K);
    for (uint32_t m = 0; m < M; m++) {
        gzla_unpack_q4_row(w_q4 + (size_t)m * gzla_q4_matrix_bytes(1, K), w_rec + (size_t)m * K, K);
    }
    gzla_cpu_gemv_q4(w_q4, x, y_q4, M, K);
    for (uint32_t m = 0; m < M; m++) {
        float s = 0.0f;
        for (uint32_t k = 0; k < K; k++) s += w_rec[(size_t)m * K + k] * x[k];
        y_ref[m] = s;
        assert(fabsf(y_q4[m] - y_ref[m]) <= 1e-4f * (1.0f + fabsf(y_ref[m])));
    }

    /* File header round-trip */
    gzla_header_t hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.target_arch = 395;
    hdr.dtype = GZLA_DTYPE_Q4_G32;
    hdr.d_model = K;
    hdr.d_ff = M;
    assert(gzla_write_single_tensor_file("test_gorgonzola.gzla", &hdr, "w", M, K, w_q4, q_bytes) == 0);
    gzla_header_t hdr2;
    assert(gzla_read_header("test_gorgonzola.gzla", &hdr2) == 0);
    assert(hdr2.magic == GZLA_MAGIC && hdr2.d_model == K && hdr2.d_ff == M);
    remove("test_gorgonzola.gzla");

    free(w_fp32); free(w_rec); free(x); free(y_q4); free(y_ref); free(w_q4);
    printf("  [PASS] test_gzla_pack_unpack_gemv\n");
}

static void test_server_reasoning_and_chatml(void) {
    char out[4096];

    /* Top-level reasoning_effort: "off" / "none" */
    const char *req_off = "{\"model\":\"qwen4\",\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}],\"reasoning_effort\":\"off\"}";
    assert(gzla_server_thinking_disabled(req_off) == true);
    assert(gzla_server_build_chatml_prompt(req_off, out, sizeof(out)) > 0);
    assert(strcmp(out, "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n") == 0);
    assert(gzla_server_chat_begin(out, strlen(out)) == GZLA_CHAT_START);

    const char *req_none = "{\"messages\":[{\"role\":\"user\",\"content\":\"OK\"}],\"reasoning_effort\":\"none\"}";
    assert(gzla_server_thinking_disabled(req_none) == true);

    /* Inside chat_template_kwargs */
    const char *req_ctk_re = "{\"messages\":[{\"role\":\"user\",\"content\":\"OK\"}],\"chat_template_kwargs\":{\"reasoning_effort\":\"off\"}}";
    assert(gzla_server_thinking_disabled(req_ctk_re) == true);

    const char *req_ctk_et = "{\"messages\":[{\"role\":\"user\",\"content\":\"OK\"}],\"chat_template_kwargs\":{\"enable_thinking\":false}}";
    assert(gzla_server_thinking_disabled(req_ctk_et) == true);

    /* Explicitly enabled */
    const char *req_high = "{\"messages\":[{\"role\":\"user\",\"content\":\"Solve\"}],\"reasoning_effort\":\"high\"}";
    assert(gzla_server_thinking_disabled(req_high) == false);
    assert(gzla_server_build_chatml_prompt(req_high, out, sizeof(out)) > 0);
    assert(strcmp(out, "<|im_start|>user\nSolve<|im_end|>\n<|im_start|>assistant\n") == 0);

    /* False-match defense: prompt content contains JSON-like keys */
    const char *req_tricky = "{\"messages\":[{\"role\":\"user\",\"content\":\"Check \\\"reasoning_effort\\\": \\\"off\\\" inside text!\"}],\"max_tokens\":32}";
    assert(gzla_server_thinking_disabled(req_tricky) == false);
    assert(gzla_server_build_chatml_prompt(req_tricky, out, sizeof(out)) > 0);
    assert(strstr(out, "\"reasoning_effort\": \"off\"") != NULL);
    assert(strstr(out, "</think>") == NULL);

    /* Unicode escape decoding (\u2014 em-dash, \u00e9 e-acute, surrogate pair \uD83D\uDE00) */
    const char *req_uni = "{\"messages\":[{\"role\":\"user\",\"content\":\"caf\\u00e9\\u2014\\uD83D\\uDE00\"}]}";
    assert(gzla_server_build_chatml_prompt(req_uni, out, sizeof(out)) > 0);
    assert(strstr(out, "caf\xC3\xA9\xE2\x80\x94\xF0\x9F\x98\x80") != NULL);

    /* Multimodal text parts array */
    const char *req_parts = "{\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"text\",\"text\":\"hello \"},{\"type\":\"text\",\"text\":\"world\"}]}],\"reasoning_effort\":\"none\"}";
    assert(gzla_server_build_chatml_prompt(req_parts, out, sizeof(out)) > 0);
    assert(strcmp(out, "<|im_start|>user\nhello world<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n") == 0);
    const char *escaped = "{\"mess\\u0061ges\":[{\"r\\u006fle\":\"user\",\"c\\u006fntent\":["
                          "{\"te\\u0078t\":\"hello \"},{\"text\":\"world\"}]}],"
                          "\"chat_template_\\u006bwargs\":{\"enable_\\u0074hinking\":false}}";
    assert(gzla_server_thinking_disabled(escaped));
    assert(gzla_server_build_chatml_prompt(escaped, out, sizeof(out)) > 0);
    assert(strcmp(out, "<|im_start|>user\nhello world<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n") == 0);
    assert(!gzla_server_build_chatml_prompt(
        "{\"messages\":[{\"role\":\"user\",\"content\":[{\"text\":\"x\",\"te\\u0078t\":\"y\"}]}]}",
        out, sizeof(out)));

    printf("  [PASS] test_server_reasoning_and_chatml\n");
}

/* Width zero is one JSON response; other widths exercise SSE including a
 * final flush with no new bytes. Every delta must go to the right field. */
static void check_chat_parts(gzla_chat_phase_t start, const char *raw,
                             const char *reason, const char *answer) {
    size_t n = strlen(raw);
    for (size_t width = 0; width <= n; width++) {
        gzla_chat_phase_t phase = start;
        size_t fed = 0, used = 0, nr = 0, na = 0;
        bool final;
        do {
            final = width == 0 || fed == n;
            fed = final || width > n - fed ? n : fed + width;
            gzla_chat_parts_t p;
            used += gzla_server_split_chat(&phase, raw + used, fed - used, final, &p);
            assert(used <= fed);
            assert(((unsigned char)raw[used] & 0xc0) != 0x80); /* UTF-8 boundary */
            if (p.reasoning_len) {
                assert(!na && nr + p.reasoning_len <= strlen(reason));
                assert(!memcmp(reason + nr, p.reasoning, p.reasoning_len));
                nr += p.reasoning_len;
            }
            if (p.content_len) {
                assert(na + p.content_len <= strlen(answer));
                assert(!memcmp(answer + na, p.content, p.content_len));
                na += p.content_len;
            }
        } while (!final);
        assert(used == n && nr == strlen(reason) && na == strlen(answer));
    }
}

static void test_server_chat_split(void) {
    const char *normal = "<|im_start|>user\n<think><|im_end|>\n<|im_start|>assistant\n";
    const char *prefill = "<|im_start|>assistant\n<think>\n";
    assert(gzla_server_chat_begin(normal, strlen(normal)) == GZLA_CHAT_START);
    assert(gzla_server_chat_begin(prefill, strlen(prefill)) == GZLA_CHAT_PREFILLED);

    check_chat_parts(GZLA_CHAT_START, "<think>Use `def biggest(nums):`.</think>\n\ndef biggest(nums):\n    return max(nums)",
                     "Use `def biggest(nums):`.", "def biggest(nums):\n    return max(nums)");
    check_chat_parts(GZLA_CHAT_START, " \n<think>\nDraft {\"a\":0}</think>\r\n\r\n{\"a\":1}",
                     "Draft {\"a\":0}", "{\"a\":1}");
    check_chat_parts(GZLA_CHAT_PREFILLED, "plan</think>\n\n  answer", "plan", "  answer");
    check_chat_parts(GZLA_CHAT_PREFILLED, "<think>\nplan</think>answer", "plan", "answer");
    check_chat_parts(GZLA_CHAT_START, "<think>🚢</think>⛵", "🚢", "⛵");
    check_chat_parts(GZLA_CHAT_PREFILLED, "</think>\n42", "", "42");
    check_chat_parts(GZLA_CHAT_START, "<think>\n\n</think>\n\n42", "", "42");
    check_chat_parts(GZLA_CHAT_START, "<think>no answer yet</thi", "no answer yet</thi", "");
    check_chat_parts(GZLA_CHAT_PREFILLED, "no answer yet", "no answer yet", "");
    check_chat_parts(GZLA_CHAT_START, "<think>plan</think>\n", "plan", "");
    check_chat_parts(GZLA_CHAT_START, "  answer", "", "  answer");
    check_chat_parts(GZLA_CHAT_START, "  <thing> <think>literal</think>", "", "  <thing> <think>literal</think>");
    check_chat_parts(GZLA_CHAT_START, " <thi", "", " <thi");
    check_chat_parts(GZLA_CHAT_CONTENT, "<think>raw</think>", "", "<think>raw</think>");
    printf("  [PASS] test_server_chat_split\n");
}

static void test_chatml_control_tokens(void) {
    /* Real GGUF lookup path with competing ordinary tokens at a turn boundary. */
    const char *pieces[] = { ".", ".<", "|i", "m", "_end", "|", ">", "<|im_end|>",
                             "<|im_start|>", "<think>", "</think>", "<|endoftext|>" };
    uint64_t count = sizeof(pieces) / sizeof(pieces[0]);
    char path[] = "/tmp/gorgonzola-vocab-XXXXXX";
    int fd = mkstemp(path);
    assert(fd >= 0);
    FILE *fp = fdopen(fd, "wb");
    assert(fp);
    uint32_t header[] = { 0x46554747u, 3 };
    uint64_t sizes[] = { 0, 1, strlen("tokenizer.ggml.tokens") };
    uint32_t types[] = { 9, 8 }; /* array of strings */
    fwrite(header, sizeof(header), 1, fp);
    fwrite(sizes, sizeof(sizes), 1, fp);
    fputs("tokenizer.ggml.tokens", fp);
    fwrite(types, sizeof(types), 1, fp);
    fwrite(&count, 8, 1, fp);
    for (size_t i = 0; i < count; i++) {
        uint64_t len = strlen(pieces[i]);
        fwrite(&len, 8, 1, fp);
        fputs(pieces[i], fp);
    }
    fclose(fp);
    gzla_gguf_t g;
    assert(gzla_gguf_open(path, &g) == 0);
    remove(path);
    int32_t ids[16];
    const char *text = ".<|im_end|><|im_start|>.<think></think><|endoftext|>";
    const int32_t expected[] = { 0, 7, 8, 0, 9, 10, 11 };
    assert(gzla_gguf_encode_simple(&g, text, ids, 16) == 7);
    assert(!memcmp(ids, expected, sizeof(expected)));
    assert(gzla_gguf_encode_simple(&g, ".<", ids, 16) == 1 && ids[0] == 1);
    assert(gzla_gguf_encode_simple(&g, text, ids, 2) == -ENOSPC && ids[1] == 7);
    char tag[16];
    assert(gzla_gguf_decode_token(&g, 9, tag, sizeof(tag)) == 7 && !strcmp(tag, "<think>"));
    assert(gzla_gguf_decode_token(&g, 10, tag, sizeof(tag)) == 8 && !strcmp(tag, "</think>"));
    gzla_gguf_close(&g);
    printf("  [PASS] test_chatml_control_tokens\n");
}

static void test_server_stops_and_tokenize(void) {
    gzla_stop_list_t stops;

    /* Single string stop */
    gzla_server_parse_stops("{\"stop\":\"\\n\\n\"}", &stops);
    assert(stops.count == 1 && stops.lens[0] == 2 && memcmp(stops.seqs[0], "\n\n", 2) == 0);
    assert(gzla_server_parse_stops("{\"st\\u006fp\":\"\\uD83D\\uDE00\"}", &stops));
    assert(stops.count == 1 && stops.lens[0] == 4 && !memcmp(stops.seqs[0], "\xf0\x9f\x98\x80", 4));
    assert(!gzla_server_parse_stops("{\"stop\":\"x\",\"st\\u006Fp\":null}", &stops));

    /* Array of stops + earliest match */
    gzla_server_parse_stops("{\"stop\":[\"###\",\"\\nUser:\",\"END\"]}", &stops);
    assert(stops.count == 3 && stops.max_len == 6);
    size_t pos = 999;
    assert(gzla_server_check_stop("hello END and ###", 17, &stops, &pos) == true);
    assert(pos == 6); /* END comes before ### */

    /* Streaming holdback across multi-token split stop sequence "###" */
    const char *pieces[] = { "Hi ", "there", "##", "# ignored" };
    char pending[128];
    size_t pend_len = 0;
    char emitted[128] = {0};
    size_t emit_len = 0;
    bool stopped = false;
    for (int i = 0; i < 4; i++) {
        size_t plen = strlen(pieces[i]);
        memcpy(pending + pend_len, pieces[i], plen);
        pend_len += plen;
        size_t mpos = 0;
        if (gzla_server_check_stop(pending, pend_len, &stops, &mpos)) {
            memcpy(emitted + emit_len, pending, mpos);
            emit_len += mpos;
            emitted[emit_len] = '\0';
            stopped = true;
            break;
        }
        size_t hold = gzla_server_stop_holdback(pending, pend_len, &stops);
        size_t safe = pend_len - hold;
        if (safe > 0) {
            memcpy(emitted + emit_len, pending, safe);
            emit_len += safe;
            emitted[emit_len] = '\0';
            memmove(pending, pending + safe, hold);
            pend_len = hold;
        }
    }
    assert(stopped == true);
    assert(strcmp(emitted, "Hi there") == 0);

    /* Tokenize JSON formatting */
    char *empty_json = gzla_server_format_tokens_json(NULL, 0);
    assert(empty_json != NULL && strcmp(empty_json, "{\"tokens\":[]}") == 0);
    free(empty_json);
    int32_t sample_toks[3] = { 151644, 872, 198 };
    char *tok_json = gzla_server_format_tokens_json(sample_toks, 3);
    assert(tok_json != NULL && strcmp(tok_json, "{\"tokens\":[151644,872,198]}") == 0);
    free(tok_json);

    /* Mock GGUF vocab encode_simple + format_tokens_json */
    gzla_gguf_t mock;
    memset(&mock, 0, sizeof(mock));
    char *vtoks[5] = { "Hello", "\xC4\xA0world", "!", "H", "e" };
    uint32_t vlens[5] = { 5, 7, 1, 1, 1 };
    mock.n_vocab = 5;
    mock.vocab_tokens = vtoks;
    mock.vocab_lens = vlens;
    mock.max_tok_len = 7;
    int32_t out_ids[16];
    int n = gzla_gguf_encode_simple(&mock, "Hello world!", out_ids, 16);
    assert(n == 3 && out_ids[0] == 0 && out_ids[1] == 1 && out_ids[2] == 2);

    assert(gzla_gguf_encode_simple(&mock, "Hello world!", out_ids, 3) == 3);
    out_ids[2] = 99;
    assert(gzla_gguf_encode_simple(&mock, "Hello world!", out_ids, 2) == -ENOSPC);
    assert(out_ids[2] == 99);
    assert(gzla_gguf_encode_simple(&mock, "!", out_ids, 0) == -ENOSPC);
    printf("  [PASS] test_server_stops_and_tokenize\n");
}

static uint16_t f32_to_f16_simple(float f) {
    uint32_t x;
    memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int exp = (int)((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = (x >> 13) & 0x03FFu;
    if (exp <= 0) return (uint16_t)sign;
    if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    return (uint16_t)(sign | ((uint32_t)exp << 10) | mant);
}

static void test_q8_0_dequant(void) {
    uint8_t blk[68];
    float scales[2] = { 0.125f, 0.25f };
    for (int b = 0; b < 2; b++) {
        uint16_t dh = f32_to_f16_simple(scales[b]);
        memcpy(blk + b * 34, &dh, 2);
        for (int i = 0; i < 32; i++) {
            blk[b * 34 + 2 + i] = (uint8_t)(int8_t)((i - 16) * (b + 1));
        }
    }
    float out[64];
    gzla_dequant_q8_0_row(blk, out, 64);
    for (int b = 0; b < 2; b++) {
        for (int i = 0; i < 32; i++) {
            float ref = (float)((i - 16) * (b + 1)) * scales[b];
            assert(fabsf(out[b * 32 + i] - ref) < 1e-5f);
        }
    }
    printf("  [PASS] test_q8_0_dequant\n");
}

/* CPU reference for RDNA 3.5 Split-D WMMA FlashAttention-2 (qsa_gqa_attn_gated_batch) */
static float round_f16(float x) {
    return gzla_fp16_to_f32(f32_to_f16_simple(x));
}

static void run_wmma_flash_attn_case(uint32_t pos0, uint32_t T, uint32_t H, uint32_t KVH) {
    const uint32_t GQA = H / KVH, HD = 256;
    const uint32_t total_kv = pos0 + T;
    const float inv_sqrt_d = 1.0f / sqrtf((float)HD);

    float *Q    = (float *)malloc((size_t)T * H * HD * sizeof(float));
    float *G    = (float *)malloc((size_t)T * H * HD * sizeof(float));
    float *K    = (float *)malloc((size_t)total_kv * KVH * HD * sizeof(float));
    float *V    = (float *)malloc((size_t)total_kv * KVH * HD * sizeof(float));
    float *Oref = (float *)calloc((size_t)T * H * HD, sizeof(float));
    float *Osim = (float *)calloc((size_t)T * H * HD, sizeof(float));

    for (size_t i = 0; i < (size_t)T * H * HD; i++) {
        Q[i] = sinf((float)i * 0.017f + 0.3f) * 0.8f;
        G[i] = cosf((float)i * 0.013f - 0.2f) * 1.2f;
    }
    for (size_t i = 0; i < (size_t)total_kv * KVH * HD; i++) {
        K[i] = round_f16(cosf((float)i * 0.011f + 0.1f) * 0.8f);
        V[i] = round_f16(sinf((float)i * 0.019f - 0.4f) * 0.7f);
    }

    /* FP32 causal GQA oracle */
    for (uint32_t t = 0; t < T; t++) {
        uint32_t q_pos = pos0 + t;
        for (uint32_t h = 0; h < H; h++) {
            uint32_t kvh = h / GQA;
            const float *qh = Q + ((size_t)t * H + h) * HD;
            const float *gh = G + ((size_t)t * H + h) * HD;
            float *oh = Oref + ((size_t)t * H + h) * HD;
            float m_max = -1e30f;
            float *scores = (float *)malloc((q_pos + 1) * sizeof(float));
            for (uint32_t kv = 0; kv <= q_pos; kv++) {
                const float *kh = K + ((size_t)kv * KVH + kvh) * HD;
                float d = 0.0f;
                for (uint32_t i = 0; i < HD; i++) d += qh[i] * kh[i];
                scores[kv] = d * inv_sqrt_d;
                if (scores[kv] > m_max) m_max = scores[kv];
            }
            float lsum = 0.0f;
            for (uint32_t kv = 0; kv <= q_pos; kv++) {
                scores[kv] = expf(scores[kv] - m_max);
                lsum += scores[kv];
            }
            for (uint32_t i = 0; i < HD; i++) {
                float acc = 0.0f;
                for (uint32_t kv = 0; kv <= q_pos; kv++) {
                    acc += scores[kv] * V[((size_t)kv * KVH + kvh) * HD + i];
                }
                float sig = 1.0f / (1.0f + expf(-gh[i]));
                oh[i] = (acc / lsum) * sig;
            }
            free(scores);
        }
    }

    /* Exact lane-level Split-D WMMA simulation matching qsa_gqa_attn_gated_batch (tiled GQA groups of 8) */
    const uint32_t n_qgrp = (GQA + 7u) >> 3;
    for (uint32_t wg_x = 0; wg_x < KVH * n_qgrp; wg_x++) {
        uint32_t kvh  = wg_x / n_qgrp;
        uint32_t qgrp = wg_x - kvh * n_qgrp;
        for (uint32_t qt0 = 0; qt0 < T; qt0 += 16u) {
            uint32_t q_cnt  = (qt0 + 16u <= T) ? 16u : (T - qt0);
            uint32_t max_kv = pos0 + qt0 + q_cnt;
            float s_K[16][264];
            float s_VT[16][392];
            float s_S0[8][16][17];
            float s_S1[8][16][17];

            /* Per-wave state: 16 waves (pair_id 0..7, d_half 0..1), 32 lanes */
            float q_reg[16][32][8][16];
            float acc[16][32][8][8];
            float m_max[16][32];
            float l_sum[16][32];
            memset(q_reg, 0, sizeof(q_reg));
            memset(acc, 0, sizeof(acc));

            for (uint32_t w = 0; w < 16u; w++) {
                uint32_t pair_id = w >> 1;
                uint32_t q_local = qgrp * 8u + pair_id;
                uint32_t d_half  = w & 1u;
                uint32_t h       = kvh * GQA + q_local;
                uint32_t d_base  = d_half * 128u;
                for (uint32_t lane = 0; lane < 32u; lane++) {
                    uint32_t lane16 = lane & 15u;
                    m_max[w][lane] = -1e30f;
                    l_sum[w][lane] = 0.0f;
                    if (q_local < GQA && lane16 < q_cnt) {
                        const float *qh = Q + ((size_t)(qt0 + lane16) * H + h) * HD + d_base;
                        for (uint32_t db = 0; db < 8u; db++) {
                            for (uint32_t k = 0; k < 16u; k++) {
                                q_reg[w][lane][db][k] = round_f16(qh[db * 16u + k]);
                            }
                        }
                    }
                }
            }

            for (uint32_t t0 = 0; t0 < max_kv; t0 += 16u) {
                memset(s_K, 0, sizeof(s_K));
                memset(s_VT, 0, sizeof(s_VT));
                /* Cooperative load with exact tid mapping */
                for (uint32_t tid = 0; tid < 512u; tid++) {
                    uint32_t tl = tid >> 5;
                    uint32_t dl = (tid & 31u) << 3;
                    uint32_t v_dblk = dl >> 4;
                    uint32_t v_din  = dl & 15u;
                    if (t0 + tl < max_kv) {
                        size_t kv_off = ((size_t)(t0 + tl) * KVH + kvh) * HD + dl;
                        for (uint32_t j = 0; j < 8u; j++) {
                            s_K[tl][dl + j] = K[kv_off + j];
                            s_VT[v_dblk][(v_din + j) * 24u + tl] = V[kv_off + j];
                        }
                    }
                }
                /* QK^T WMMA + write s_S0 / s_S1 */
                for (uint32_t w = 0; w < 16u; w++) {
                    uint32_t pair_id = w >> 1;
                    uint32_t d_half  = w & 1u;
                    uint32_t d_base  = d_half * 128u;
                    for (uint32_t lane = 0; lane < 32u; lane++) {
                        uint32_t lane16  = lane & 15u;
                        uint32_t lane_hi = lane >> 4;
                        for (uint32_t i = 0; i < 8u; i++) {
                            uint32_t kt = lane_hi + 2u * i;
                            float dot = 0.0f;
                            for (uint32_t db = 0; db < 8u; db++) {
                                for (uint32_t k = 0; k < 16u; k++) {
                                    dot += s_K[kt][d_base + db * 16u + k] * q_reg[w][lane][db][k];
                                }
                            }
                            if (d_half == 0u) s_S0[pair_id][lane16][kt] = dot;
                            else              s_S1[pair_id][lane16][kt] = dot;
                        }
                    }
                }
                /* Combine + branchless online softmax + P shuffle + PV WMMA */
                for (uint32_t w = 0; w < 16u; w++) {
                    uint32_t pair_id = w >> 1;
                    uint32_t d_half  = w & 1u;
                    float p_lane[32][8];
                    float m_loc_arr[32], l_loc_arr[32], s_arr[32][8];
                    for (uint32_t lane = 0; lane < 32u; lane++) {
                        uint32_t lane16  = lane & 15u;
                        uint32_t lane_hi = lane >> 4;
                        uint32_t q_pos   = pos0 + qt0 + lane16;
                        float ml = -1e30f;
                        for (uint32_t i = 0; i < 8u; i++) {
                            uint32_t kt = lane_hi + 2u * i;
                            float sv = s_S0[pair_id][lane16][kt] + s_S1[pair_id][lane16][kt];
                            if (t0 + 15u <= pos0 + qt0 || (t0 + kt <= q_pos)) {
                                sv *= inv_sqrt_d;
                                s_arr[lane][i] = sv;
                                if (sv > ml) ml = sv;
                            } else {
                                s_arr[lane][i] = -1e30f;
                            }
                        }
                        m_loc_arr[lane] = ml;
                    }
                    float alpha_arr[32];
                    for (uint32_t lane = 0; lane < 32u; lane++) {
                        float m_other = m_loc_arr[lane ^ 16u];
                        float m_tile = (m_other > m_loc_arr[lane]) ? m_other : m_loc_arr[lane];
                        bool any_valid = (m_tile > -1e29f);
                        float m_new = (any_valid && m_tile > m_max[w][lane]) ? m_tile : m_max[w][lane];
                        float alpha = (l_sum[w][lane] > 0.0f) ? (any_valid ? expf(m_max[w][lane] - m_new) : 1.0f) : 0.0f;
                        alpha_arr[lane] = alpha;
                        float ll = 0.0f;
                        for (uint32_t i = 0; i < 8u; i++) {
                            float pv = (s_arr[lane][i] > -1e29f) ? expf(s_arr[lane][i] - m_new) : 0.0f;
                            p_lane[lane][i] = round_f16(pv);
                            ll += pv;
                        }
                        l_loc_arr[lane] = ll;
                        m_max[w][lane] = m_new;
                    }
                    for (uint32_t lane = 0; lane < 32u; lane++) {
                        uint32_t lane_hi = lane >> 4;
                        l_sum[w][lane] = l_sum[w][lane] * alpha_arr[lane] + l_loc_arr[lane] + l_loc_arr[lane ^ 16u];
                        for (uint32_t db = 0; db < 8u; db++) {
                            for (uint32_t i = 0; i < 8u; i++) acc[w][lane][db][i] *= alpha_arr[lane];
                        }
                        float p_vec[16];
                        uint32_t ev_lane = (lane_hi == 0u) ? lane : (lane ^ 16u);
                        uint32_t od_lane = (lane_hi == 0u) ? (lane ^ 16u) : lane;
                        for (uint32_t i = 0; i < 8u; i++) {
                            p_vec[2u * i + 0u] = p_lane[ev_lane][i];
                            p_vec[2u * i + 1u] = p_lane[od_lane][i];
                        }
                        for (uint32_t db = 0; db < 8u; db++) {
                            uint32_t d_blk = d_half * 8u + db;
                            for (uint32_t i = 0; i < 8u; i++) {
                                uint32_t d_in = lane_hi + 2u * i;
                                float sum = 0.0f;
                                for (uint32_t kt = 0; kt < 16u; kt++) {
                                    sum += s_VT[d_blk][d_in * 24u + kt] * p_vec[kt];
                                }
                                acc[w][lane][db][i] += sum;
                            }
                        }
                    }
                }
            }
            /* Epilogue */
            for (uint32_t w = 0; w < 16u; w++) {
                uint32_t pair_id = w >> 1;
                uint32_t q_local = qgrp * 8u + pair_id;
                if (q_local >= GQA) continue;
                uint32_t d_half  = w & 1u;
                uint32_t h       = kvh * GQA + q_local;
                uint32_t d_base  = d_half * 128u;
                for (uint32_t lane = 0; lane < 32u; lane++) {
                    uint32_t lane16  = lane & 15u;
                    uint32_t lane_hi = lane >> 4;
                    if (lane16 < q_cnt) {
                        size_t qoff = ((size_t)(qt0 + lane16) * H + h) * HD + d_base;
                        float inv_l = 1.0f / l_sum[w][lane];
                        for (uint32_t db = 0; db < 8u; db++) {
                            for (uint32_t i = 0; i < 8u; i++) {
                                uint32_t idx = db * 16u + lane_hi + 2u * i;
                                float sig = 1.0f / (1.0f + expf(-G[qoff + idx]));
                                Osim[qoff + idx] = (acc[w][lane][db][i] * inv_l) * sig;
                            }
                        }
                    }
                }
            }
        }
    }

    double dot = 0.0, na = 0.0, nb = 0.0;
    float max_err = 0.0f;
    size_t total = (size_t)T * H * HD;
    for (size_t i = 0; i < total; i++) {
        float e = fabsf(Osim[i] - Oref[i]);
        if (e > max_err) max_err = e;
        dot += (double)Osim[i] * (double)Oref[i];
        na  += (double)Osim[i] * (double)Osim[i];
        nb  += (double)Oref[i] * (double)Oref[i];
    }
    double cos_sim = dot / (sqrt(na * nb) + 1e-12);
    assert(cos_sim > 0.9999);
    assert(max_err < 2e-3f);

    free(Q); free(G); free(K); free(V); free(Oref); free(Osim);
}

static void test_wmma_flash_attn_cpu_reference(void) {
    run_wmma_flash_attn_case(0, 7, 16, 2);
    run_wmma_flash_attn_case(0, 16, 16, 2);
    run_wmma_flash_attn_case(0, 33, 16, 2);
    run_wmma_flash_attn_case(25, 19, 16, 2);
    /* Qwen3.8-Flash-Next GQA=12 (H=24, KVH=2, 2 tiled Q-groups per KV head) */
    run_wmma_flash_attn_case(0, 19, 24, 2);
    run_wmma_flash_attn_case(17, 13, 24, 2);
    printf("  [PASS] test_wmma_flash_attn_cpu_reference (GQA=8 & Flash-Next GQA=12: cos > 0.9999)\n");
}

/* CPU reference for WMMA grouped MoE Q4_0 Gate+Up+SwiGLU & Q4_0/Q4_1 Down */
static void test_wmma_moe_grouped_cpu_reference(void) {
    /* Test K=512 (L=16, n_sb=1) Q4_0 and Q4_1 repacking + WMMA tile indexing across 37 tokens */
    const uint32_t D = 64, F = 512, N_TOK = 37;
    const uint32_t nb = F / 32u;
    uint8_t *raw_q4_0 = (uint8_t *)malloc((size_t)D * nb * 18u);
    uint8_t *raw_q4_1 = (uint8_t *)malloc((size_t)D * nb * 20u);
    for (uint32_t r = 0; r < D; r++) {
        for (uint32_t b = 0; b < nb; b++) {
            uint8_t *p0 = raw_q4_0 + ((size_t)r * nb + b) * 18u;
            uint16_t dh = f32_to_f16_simple(0.05f + 0.01f * (float)((r + b) % 5));
            memcpy(p0, &dh, 2);
            for (int i = 0; i < 16; i++) {
                uint8_t q0 = (uint8_t)((r + b + i * 3) & 15u);
                uint8_t q1 = (uint8_t)((r * 2 + b + i * 5) & 15u);
                p0[2 + i] = (uint8_t)(q0 | (q1 << 4));
            }
            uint8_t *p1 = raw_q4_1 + ((size_t)r * nb + b) * 20u;
            uint16_t mh = f32_to_f16_simple(-0.2f + 0.05f * (float)(b % 4));
            memcpy(p1, &dh, 2);
            memcpy(p1 + 2, &mh, 2);
            memcpy(p1 + 4, p0 + 2, 16);
        }
    }
    uint8_t *g32  = (uint8_t *)malloc(gzla_repack_q4_0_bytes(D, F));
    uint8_t *g32a = (uint8_t *)malloc(gzla_repack_q4_1_bytes(D, F));
    gzla_repack_q4_0_to_g32(raw_q4_0, g32, D, F);
    gzla_repack_q4_1_to_g32a(raw_q4_1, g32a, D, F);

    float *w0_ref = (float *)malloc((size_t)D * F * sizeof(float));
    float *w1_ref = (float *)malloc((size_t)D * F * sizeof(float));
    for (uint32_t r = 0; r < D; r++) {
        gzla_dequant_q4_0_row(raw_q4_0 + (size_t)r * nb * 18u, w0_ref + (size_t)r * F, F);
        gzla_dequant_q4_1_row(raw_q4_1 + (size_t)r * nb * 20u, w1_ref + (size_t)r * F, F);
    }
    float *act = (float *)malloc((size_t)N_TOK * F * sizeof(float));
    for (size_t i = 0; i < (size_t)N_TOK * F; i++) act[i] = sinf((float)i * 0.031f) * 0.6f;

    /* Simulate moe_down_grouped_q4 (Q4_0) and moe_down_grouped_q4a (Q4_1) 32-tok WMMA passes */
    float *y0_sim = (float *)calloc((size_t)N_TOK * D, sizeof(float));
    float *y1_sim = (float *)calloc((size_t)N_TOK * D, sizeof(float));
    for (int mode = 0; mode < 2; mode++) {
        float *ysim = (mode == 0) ? y0_sim : y1_sim;
        const uint8_t *wp = (mode == 0) ? g32 : g32a;
        uint32_t sb_bytes = (mode == 0) ? 320u : 384u;
        uint32_t m_off = 64u;
        uint32_t q_off = (mode == 0) ? 64u : 128u;
        for (uint32_t p = 0; p < N_TOK; p += 32u) {
            uint32_t n_cur = (N_TOK - p < 32u) ? (N_TOK - p) : 32u;
            float c0[4][32][8], c1[4][32][8];
            memset(c0, 0, sizeof(c0)); memset(c1, 0, sizeof(c1));
            for (uint32_t kt = 0; kt < F / 64u; kt++) {
                float X_lds[32][64], W_lds[64][64];
                memset(X_lds, 0, sizeof(X_lds)); memset(W_lds, 0, sizeof(W_lds));
                for (uint32_t tr = 0; tr < n_cur; tr++) {
                    for (uint32_t kc = 0; kc < 64u; kc++) {
                        X_lds[tr][kc] = round_f16(act[(size_t)(p + tr) * F + kt * 64u + kc]);
                    }
                }
                for (uint32_t m = 0; m < D; m++) {
                    for (uint32_t wh = 0; wh < 2u; wh++) {
                        uint32_t lg = kt * 2u + wh;
                        const uint8_t *sbp = wp + (size_t)m * sb_bytes;
                        float s; memcpy(&s, sbp + lg * 4u, 4);
                        float mn = 0.0f;
                        if (mode == 1) memcpy(&mn, sbp + m_off + lg * 4u, 4);
                        uint32_t q4[4]; memcpy(q4, sbp + q_off + lg * 16u, 16);
                        for (uint32_t w = 0; w < 4u; w++) {
                            for (uint32_t ni = 0; ni < 8u; ni++) {
                                uint32_t nib = (q4[w] >> (ni * 4u)) & 0xFu;
                                float val = (mode == 0)
                                    ? ((float)((int)(nib & 8u ? (nib | ~0xFu) : nib)) * s)
                                    : ((float)nib * s + mn);
                                W_lds[m][wh * 32u + w * 8u + ni] = round_f16(val);
                            }
                        }
                    }
                }
                for (uint32_t wave = 0; wave < 4u; wave++) {
                    for (uint32_t lane = 0; lane < 32u; lane++) {
                        uint32_t l16 = lane & 15u, lhi = lane >> 4;
                        for (uint32_t kk = 0; kk < 64u; kk += 16u) {
                            for (uint32_t i = 0; i < 8u; i++) {
                                uint32_t t0 = lhi + 2u * i;
                                float s0 = 0.0f, s1 = 0.0f;
                                for (uint32_t k = 0; k < 16u; k++) {
                                    float wb = W_lds[wave * 16u + l16][kk + k];
                                    s0 += X_lds[t0][kk + k] * wb;
                                    if (n_cur > 16u) s1 += X_lds[16u + t0][kk + k] * wb;
                                }
                                c0[wave][lane][i] += s0;
                                if (n_cur > 16u) c1[wave][lane][i] += s1;
                            }
                        }
                    }
                }
            }
            for (uint32_t wave = 0; wave < 4u; wave++) {
                for (uint32_t lane = 0; lane < 32u; lane++) {
                    uint32_t l16 = lane & 15u, lhi = lane >> 4;
                    uint32_t d_out = wave * 16u + l16;
                    for (uint32_t i = 0; i < 8u; i++) {
                        uint32_t t0 = lhi + 2u * i;
                        if (t0 < n_cur) ysim[(size_t)(p + t0) * D + d_out] = c0[wave][lane][i];
                        if (n_cur > 16u && 16u + t0 < n_cur) ysim[(size_t)(p + 16u + t0) * D + d_out] = c1[wave][lane][i];
                    }
                }
            }
        }
        const float *wref = (mode == 0) ? w0_ref : w1_ref;
        double dot = 0.0, na = 0.0, nb2 = 0.0;
        for (uint32_t t = 0; t < N_TOK; t++) {
            for (uint32_t d = 0; d < D; d++) {
                float r = 0.0f;
                for (uint32_t k = 0; k < F; k++) r += act[(size_t)t * F + k] * wref[(size_t)d * F + k];
                float s = ysim[(size_t)t * D + d];
                dot += (double)r * s; na += (double)r * r; nb2 += (double)s * s;
            }
        }
        assert(dot / (sqrt(na * nb2) + 1e-12) > 0.9999);
    }
    free(raw_q4_0); free(raw_q4_1); free(g32); free(g32a);
    free(w0_ref); free(w1_ref); free(act); free(y0_sim); free(y1_sim);
    printf("  [PASS] test_wmma_moe_grouped_cpu_reference (Q4_0 + Q4_1, 37 tokens: cos > 0.9999)\n");
}

static void test_mtp_verifiers_and_inspector(void) {
    /* 1. Greedy verifier: all accept */
    int32_t draft[3] = { 10, 20, 30 };
    int32_t tgt_all[4] = { 10, 20, 30, 40 };
    int32_t out[4];
    int n_acc = -1;
    int n_emit = gzla_mtp_verify_greedy(draft, tgt_all, 3, out, &n_acc);
    assert(n_acc == 3 && n_emit == 4);
    assert(out[0] == 10 && out[1] == 20 && out[2] == 30 && out[3] == 40);

    /* 2. Greedy verifier: mismatch at step 1 */
    int32_t tgt_mid[4] = { 10, 99, 30, 40 };
    n_emit = gzla_mtp_verify_greedy(draft, tgt_mid, 3, out, &n_acc);
    assert(n_acc == 1 && n_emit == 2 && out[0] == 10 && out[1] == 99);

    /* 3. Greedy verifier: mismatch at step 0 */
    int32_t tgt_zero[4] = { 77, 20, 30, 40 };
    n_emit = gzla_mtp_verify_greedy(draft, tgt_zero, 3, out, &n_acc);
    assert(n_acc == 0 && n_emit == 1 && out[0] == 77);

    /* 4. Stochastic rejection sampling: identical probs -> always accept */
    float p0[4] = { 0.1f, 0.2f, 0.3f, 0.4f };
    const float *dp_same[2] = { p0, p0 };
    const float *tp_same[3] = { p0, p0, p0 };
    int32_t d2[2] = { 2, 3 };
    float u2[2] = { 0.99f, 0.99f };
    n_emit = gzla_mtp_verify_rejection(d2, dp_same, tp_same, 4, 2, u2, 0.55f, out, &n_acc);
    assert(n_acc == 2 && n_emit == 3 && out[0] == 2 && out[1] == 3 && out[2] == 2);
    p0[0] = NAN;
    assert(gzla_mtp_verify_rejection(d2, dp_same, tp_same, 4, 2, u2, 0.55f, out, &n_acc) == -EIO);

    /* 5. Stochastic rejection sampling: reject at step 0 -> sample from residual max(0, p_t - p_d) */
    float pd[4] = { 0.0f, 0.0f, 0.8f, 0.2f };
    float pt[4] = { 0.5f, 0.3f, 0.1f, 0.1f };
    const float *dp_diff[1] = { pd };
    const float *tp_diff[2] = { pt, pt };
    int32_t d1[1] = { 2 }; /* ratio = 0.1 / 0.8 = 0.125 */
    float u1[1] = { 0.5f }; /* > 0.125 -> reject! residual: [0.5, 0.3, 0, 0] */
    n_emit = gzla_mtp_verify_rejection(d1, dp_diff, tp_diff, 4, 1, u1, 0.75f, out, &n_acc);
    assert(n_acc == 0 && n_emit == 1 && out[0] == 1); /* 0.75 * 0.8 = 0.60 > 0.5 -> token 1 */

    /* 6. Synthetic minimal MTP GGUF v3 file -> gzla_mtp_inspect_gguf */
    const char *path = "test_gorgonzola_mtp.gguf";
    FILE *fp = fopen(path, "wb");
    assert(fp != NULL);
    uint32_t magic = 0x46554747u, ver = 3;
    uint64_t n_tensors = 6, n_kv = 1;
    fwrite(&magic, 4, 1, fp); fwrite(&ver, 4, 1, fp);
    fwrite(&n_tensors, 8, 1, fp); fwrite(&n_kv, 8, 1, fp);
    /* 1 KV: general.architecture = "qwen4exp" */
    const char *kv_k = "general.architecture", *kv_v = "qwen4exp";
    uint64_t kl = strlen(kv_k), vl = strlen(kv_v);
    uint32_t vt = 8; /* STRING */
    fwrite(&kl, 8, 1, fp); fwrite(kv_k, 1, kl, fp); fwrite(&vt, 4, 1, fp);
    fwrite(&vl, 8, 1, fp); fwrite(kv_v, 1, vl, fp);
    const char *tnames[6] = {
        "mtp.pre_fc_norm_embedding.weight",
        "mtp.pre_fc_norm_hidden.weight",
        "mtp.fc.weight",
        "mtp.blk.0.attn_q.weight",
        "mtp.blk.0.ffn_gate_exps.weight",
        "mtp.output_norm.weight"
    };
    uint32_t ttypes[6] = { GGML_TYPE_F32, GGML_TYPE_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, GGML_TYPE_F32 };
    uint64_t off = 0;
    for (int i = 0; i < 6; i++) {
        uint64_t nl = strlen(tnames[i]);
        uint32_t nd = 1;
        uint64_t ne0 = 32;
        fwrite(&nl, 8, 1, fp); fwrite(tnames[i], 1, nl, fp);
        fwrite(&nd, 4, 1, fp); fwrite(&ne0, 8, 1, fp);
        fwrite(&ttypes[i], 4, 1, fp); fwrite(&off, 8, 1, fp);
        off += 128;
    }
    uint8_t pad[1024]; memset(pad, 0, sizeof(pad));
    fwrite(pad, 1, sizeof(pad), fp);
    fclose(fp);

    gzla_mtp_info_t info;
    assert(gzla_mtp_inspect_gguf(path, &info, false) == 0);
    assert(info.schema == GZLA_MTP_SCHEMA_PREFIXED);
    assert(info.n_tensors == 6 && info.n_q8_0 == 3 && info.n_f32 == 3);
    assert(info.has_eh_proj && info.has_enorm && info.has_hnorm && info.has_final_norm);
    assert(info.has_attn && info.has_moe);
    remove(path);

    printf("  [PASS] test_mtp_verifiers_and_inspector\n");
}

static void test_mtp_qwen4exp_schema_compat_and_rollback(void) {
    /* 1. Synthetic qwen4exp HC MTP GGUF (matching camel's blk.48.nextn.* schema) */
    const char *path = "test_gorgonzola_mtp_qwen4exp.gguf";
    FILE *fp = fopen(path, "wb");
    assert(fp != NULL);
    uint32_t magic = 0x46554747u, ver = 3;
    uint64_t n_tensors = 10, n_kv = 2;
    fwrite(&magic, 4, 1, fp); fwrite(&ver, 4, 1, fp);
    fwrite(&n_tensors, 8, 1, fp); fwrite(&n_kv, 8, 1, fp);
    /* KV 1: general.architecture = "qwen4exp" */
    {
        const char *k = "general.architecture", *v = "qwen4exp";
        uint64_t kl = strlen(k), vl = strlen(v); uint32_t vt = 8;
        fwrite(&kl, 8, 1, fp); fwrite(k, 1, kl, fp); fwrite(&vt, 4, 1, fp);
        fwrite(&vl, 8, 1, fp); fwrite(v, 1, vl, fp);
    }
    /* KV 2: qwen4exp.embedding_length = 2048 */
    {
        const char *k = "qwen4exp.embedding_length";
        uint64_t kl = strlen(k); uint32_t vt = 4, val = 2048;
        fwrite(&kl, 8, 1, fp); fwrite(k, 1, kl, fp); fwrite(&vt, 4, 1, fp);
        fwrite(&val, 4, 1, fp);
    }
    const char *tnames[10] = {
        "blk.48.nextn.enorm.weight",
        "blk.48.nextn.hnorm.weight",
        "blk.48.nextn.eh_proj.weight",
        "blk.48.nextn.hc_head_norm.weight",
        "blk.48.hc_attn_down.weight",
        "blk.48.hc_attn_inject.weight",
        "blk.48.attn_q.weight",
        "blk.48.attn_output.weight",
        "blk.48.ffn_gate_inp.weight",
        "blk.48.ffn_gate_exps.weight"
    };
    uint32_t ttypes[10] = {
        GGML_TYPE_F32, GGML_TYPE_F32, GGML_TYPE_Q8_0, GGML_TYPE_F32,
        GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0,
        GGML_TYPE_F32, GGML_TYPE_Q8_0
    };
    uint64_t ne0s[10] = { 2048, 8192, 4096, 8192, 8192, 8192, 2048, 4096, 2048, 2048 };
    uint64_t off = 0;
    for (int i = 0; i < 10; i++) {
        uint64_t nl = strlen(tnames[i]);
        uint32_t nd = 1;
        fwrite(&nl, 8, 1, fp); fwrite(tnames[i], 1, nl, fp);
        fwrite(&nd, 4, 1, fp); fwrite(&ne0s[i], 8, 1, fp);
        fwrite(&ttypes[i], 4, 1, fp); fwrite(&off, 8, 1, fp);
        off += (gzla_gguf_row_bytes(ttypes[i], ne0s[i]) + 31u) & ~(size_t)31u;
    }
    assert(fseek(fp, (long)off + 31, SEEK_CUR) == 0);
    fputc(0, fp);
    fclose(fp);

    gzla_mtp_info_t info;
    assert(gzla_mtp_inspect_gguf(path, &info, false) == 0);
    assert(info.schema == GZLA_MTP_SCHEMA_BLK_NEXT);
    assert(info.blk_idx == 48);
    assert(strcmp(info.blk_prefix, "blk.48.") == 0);
    assert(info.has_eh_proj && info.has_enorm && info.has_hnorm);
    assert(info.hnorm_is_hc && info.has_hc && info.has_hc_head);
    assert(info.has_attn && info.has_moe);
    remove(path);

    /* 2. Compatibility validator: matching base vs mismatched D=2560 vs incomplete */
    gzla_qwen4_hparams_t base_hp, mtp_hp;
    memset(&base_hp, 0, sizeof(base_hp));
    memset(&mtp_hp,  0, sizeof(mtp_hp));
    strcpy(base_hp.arch, "qwen4exp");
    base_hp.n_embd = 2048; base_hp.n_head = 16; base_hp.n_head_kv = 2;
    base_hp.head_dim = 256; base_hp.n_expert = 256; base_hp.n_expert_used = 8; base_hp.n_ff_exp = 512;
    mtp_hp = base_hp;
    char err[256] = {0};
    assert(gzla_mtp_validate_compat(&base_hp, &mtp_hp, &info, err, sizeof(err)) == 0);

    mtp_hp.n_head_kv = 0;
    assert(gzla_mtp_validate_compat(&base_hp, &mtp_hp, &info, err, sizeof(err)) != 0);
    mtp_hp = base_hp;
    mtp_hp.n_embd = 2560; /* e.g. Qwen3.8-FN MTP paired with Qwen4-35B-A3B base */
    assert(gzla_mtp_validate_compat(&base_hp, &mtp_hp, &info, err, sizeof(err)) != 0);
    assert(strstr(err, "embedding_length mismatch") != NULL);

    mtp_hp.n_embd = 2048;
    gzla_mtp_info_t bad_info = info;
    bad_info.has_moe = false;
    assert(gzla_mtp_validate_compat(&base_hp, &mtp_hp, &bad_info, err, sizeof(err)) != 0);
    assert(strstr(err, "incomplete MTP GGUF") != NULL);

    /* 3. Multi-layer GDN + PLE state checkpoint capture & partial-accept rollback flow */
    enum { NL = 4, K_DRAFT = 3, MAX_STEPS = K_DRAFT + 1, CONV_N = 16, SSM_N = 32, PLE_N = 18 };
    float live_conv[NL][CONV_N], live_ssm[NL][SSM_N], live_ple[PLE_N];
    float ckpt_conv[NL][MAX_STEPS][CONV_N], ckpt_ssm[NL][MAX_STEPS][SSM_N], ckpt_ple[MAX_STEPS][PLE_N];
    float ref_conv_step1[NL][CONV_N], ref_ssm_step1[NL][SSM_N], ref_ple_step1[PLE_N];
    float ref_conv_step0[NL][CONV_N], ref_ssm_step0[NL][SSM_N], ref_ple_step0[PLE_N];

    memset(live_conv, 0, sizeof(live_conv));
    memset(live_ssm,  0, sizeof(live_ssm));
    memset(live_ple,  0, sizeof(live_ple));

    gzla_mtp_state_view_t view;
    memset(&view, 0, sizeof(view));
    view.n_layer        = NL;
    view.max_steps      = MAX_STEPS;
    view.gdn_conv_bytes = sizeof(live_conv[0]);
    view.gdn_ssm_bytes  = sizeof(live_ssm[0]);
    view.ple_conv_bytes = sizeof(live_ple);
    view.ple_conv       = live_ple;
    view.ple_conv_ckpt  = ckpt_ple;
    for (int il = 0; il < NL; il++) {
        if (il != 3) { /* layers 0,1,2 are GDN; layer 3 is QSA */
            view.gdn_conv[il]      = live_conv[il];
            view.gdn_ssm[il]       = live_ssm[il];
            view.gdn_conv_ckpt[il] = ckpt_conv[il];
            view.gdn_ssm_ckpt[il]  = ckpt_ssm[il];
        }
    }

    /* Simulate batched verify advancing live state across t = 0..3 and capturing checkpoints */
    for (uint32_t t = 0; t < MAX_STEPS; t++) {
        for (int il = 0; il < 3; il++) {
            for (int i = 0; i < CONV_N; i++) live_conv[il][i] = (float)(t + 1) * 100.0f + (float)(il * 10 + i);
            for (int i = 0; i < SSM_N;  i++) live_ssm[il][i]  = (float)(t + 1) * 1000.0f + (float)(il * 50 + i);
        }
        for (int i = 0; i < PLE_N; i++) live_ple[i] = (float)(t + 1) * 7.0f + (float)i;
        gzla_mtp_ckpt_capture_host(&view, t);
        if (t == 0) {
            memcpy(ref_conv_step0, live_conv, sizeof(live_conv));
            memcpy(ref_ssm_step0,  live_ssm,  sizeof(live_ssm));
            memcpy(ref_ple_step0,  live_ple,  sizeof(live_ple));
        } else if (t == 1) {
            memcpy(ref_conv_step1, live_conv, sizeof(live_conv));
            memcpy(ref_ssm_step1,  live_ssm,  sizeof(live_ssm));
            memcpy(ref_ple_step1,  live_ple,  sizeof(live_ple));
        }
    }

    /* Verify step: draft={101, 202, 303}, target={101, 999, 303, 404} -> n_acc=1, n_emit=2 */
    int32_t draft[K_DRAFT] = { 101, 202, 303 };
    int32_t target[MAX_STEPS] = { 101, 999, 303, 404 };
    int32_t out_toks[MAX_STEPS] = { 0 };
    int n_acc = -1;
    int n_emit = gzla_mtp_verify_greedy(draft, target, K_DRAFT, out_toks, &n_acc);
    assert(n_acc == 1 && n_emit == 2 && out_toks[0] == 101 && out_toks[1] == 999);

    /* Rollback to n_acc=1 -> live state must match exact post-step-1 snapshot */
    assert(gzla_mtp_ckpt_restore_host(&view, (uint32_t)n_acc) == 0);
    assert(memcmp(live_conv, ref_conv_step1, sizeof(live_conv)) == 0);
    assert(memcmp(live_ssm,  ref_ssm_step1,  sizeof(live_ssm))  == 0);
    assert(memcmp(live_ple,  ref_ple_step1,  sizeof(live_ple))  == 0);

    /* Rollback to n_acc=0 (0 drafts accepted) -> exact post-step-0 snapshot */
    assert(gzla_mtp_ckpt_restore_host(&view, 0u) == 0);
    assert(memcmp(live_conv, ref_conv_step0, sizeof(live_conv)) == 0);
    assert(memcmp(live_ssm,  ref_ssm_step0,  sizeof(live_ssm))  == 0);
    assert(memcmp(live_ple,  ref_ple_step0,  sizeof(live_ple))  == 0);

    /* Out-of-bounds rollback must fail cleanly */
    assert(gzla_mtp_ckpt_restore_host(&view, MAX_STEPS) != 0);

    printf("  [PASS] test_mtp_qwen4exp_schema_compat_and_rollback\n");
}

static void write_kv_str(FILE *fp, const char *k, const char *v) {
    uint64_t kl = strlen(k), vl = strlen(v); uint32_t vt = 8;
    fwrite(&kl, 8, 1, fp); fwrite(k, 1, kl, fp); fwrite(&vt, 4, 1, fp);
    fwrite(&vl, 8, 1, fp); fwrite(v, 1, vl, fp);
}

static void write_kv_u32(FILE *fp, const char *k, uint32_t val) {
    uint64_t kl = strlen(k); uint32_t vt = 4;
    fwrite(&kl, 8, 1, fp); fwrite(k, 1, kl, fp); fwrite(&vt, 4, 1, fp);
    fwrite(&val, 4, 1, fp);
}

static void test_gguf_shard_metadata(void) {
    const char *paths[] = {"meta-00001-of-00002.gguf", "meta-00002-of-00002.gguf"};
    const char *keys[] = {NULL, "qwen4exp.ple.layers", "qwen4exp.rope.freq_base",
                          "qwen4exp.attention.layer_norm_rms_epsilon", "tokenizer.ggml.tokens"};
    for (unsigned i = 0; i < sizeof(keys) / sizeof(*keys); ++i) {
        for (unsigned shard = 0; shard < 2; ++shard) {
            FILE *fp = fopen(paths[shard], "wb");
            assert(fp);
            uint32_t header[] = {0x46554747, 3};
            uint64_t counts[] = {0, 3 + (shard && keys[i])};
            fwrite(header, sizeof(header), 1, fp);
            fwrite(counts, sizeof(counts), 1, fp);
            write_kv_u32(fp, "split.no", shard);
            write_kv_u32(fp, "split.count", 2);
            write_kv_u32(fp, "split.tensors.count", 0);
            if (shard && keys[i]) write_kv_u32(fp, keys[i], 1);
            fclose(fp);
        }
        gzla_gguf_t g;
        assert((gzla_gguf_open(paths[0], &g) == 0) == (i == 0));
        gzla_gguf_close(&g);
    }
    remove(paths[0]);
    remove(paths[1]);
    printf("  [PASS] test_gguf_shard_metadata\n");
}

static void test_gguf_bounds(void) {
    const char *path = "test_bounds.gguf";
    struct { uint32_t rank, type; uint64_t k, rows, offset; } cases[] = {
        {1, GGML_TYPE_F32, 32, 0, 0}, /* exact fit */
        {0, GGML_TYPE_F32, 32, 0, 0},
        {1, GGML_TYPE_F32, 33, 0, 0},
        {1, GGML_TYPE_F32, 1, 0, UINT64_MAX - 31},
        {2, GGML_TYPE_F32, UINT32_MAX, UINT32_MAX, 0},
        {2, GGML_TYPE_Q4_0, 16, 2, 0},
        {1, GGML_TYPE_Q4_K, 32, 0, 0},
        {1, 23, 256, 0, 0}, /* IQ4_XS */
        {1, 999, 32, 0, 0},
    };
    for (unsigned i = 0; i < sizeof(cases) / sizeof(*cases); ++i) {
        FILE *fp = fopen(path, "wb");
        assert(fp);
        uint32_t hdr[2] = {0x46554747, 3};
        uint64_t counts[3] = {1, 0, 1};
        fwrite(hdr, sizeof(hdr), 1, fp);
        fwrite(counts, sizeof(counts), 1, fp);
        fputc('x', fp);
        fwrite(&cases[i].rank, 4, 1, fp);
        if (cases[i].rank) fwrite(&cases[i].k, 8, 1, fp);
        if (cases[i].rank == 2) fwrite(&cases[i].rows, 8, 1, fp);
        fwrite(&cases[i].type, 4, 1, fp);
        fwrite(&cases[i].offset, 8, 1, fp);
        assert(fseek(fp, ((ftell(fp) + 31) & ~31L) + 127, SEEK_SET) == 0);
        fputc(0, fp);
        fclose(fp);
        gzla_gguf_t g;
        assert((gzla_gguf_open(path, &g) == 0) == (i == 0));
        gzla_gguf_close(&g);
    }
    remove(path);
    printf("  [PASS] test_gguf_bounds\n");
}

static void test_gguf_intervals(void) {
    const char *path = "intervals.gguf";
    /* Reverse file order. Each tensor spans 64 bytes. */
    for (uint64_t off = 0; off <= 64; off += 32) {
        FILE *fp = fopen(path, "wb");
        assert(fp);
        uint32_t header[] = {0x46554747, 3};
        uint64_t counts[] = {2, 0};
        fwrite(header, sizeof(header), 1, fp);
        fwrite(counts, sizeof(counts), 1, fp);
        for (int i = 0; i < 2; ++i) {
            uint64_t len = 1, elements = 16, offset = i ? 0 : off;
            uint32_t rank = 1, type = GGML_TYPE_F32;
            fwrite(&len, 8, 1, fp);
            fputc('x' + i, fp);
            fwrite(&rank, 4, 1, fp);
            fwrite(&elements, 8, 1, fp);
            fwrite(&type, 4, 1, fp);
            fwrite(&offset, 8, 1, fp);
        }
        assert(!fseek(fp, ((ftell(fp) + 31) & ~31L) + 127, SEEK_SET));
        fputc(0, fp);
        fclose(fp);
        gzla_gguf_t g;
        assert((gzla_gguf_open(path, &g) == 0) == (off == 64));
        gzla_gguf_close(&g);
    }
    remove(path);
    printf("  [PASS] test_gguf_intervals\n");
}

static void test_q4_layouts(void) {
    uint32_t unsupported[] = { 0, 320, 640, 768, 2560 };
    uint8_t src[1600] = {0}, dst[1920] = {1};
    for (unsigned i = 0; i < sizeof(unsupported) / sizeof(*unsupported); ++i) {
        uint32_t k = unsupported[i];
        assert(!gzla_repack_q4_0_bytes(1, k) && !gzla_repack_q4_1_bytes(1, k));
        gzla_repack_q4_0_to_g32(src, dst, 1, k);
        gzla_repack_q4_1_to_g32a(src, dst, 1, k);
        assert(dst[0] == 1);
    }
    assert(gzla_repack_q4_0_bytes(1, 256) == 160);
    assert(gzla_repack_q4_1_bytes(1, 512) == 384);
    assert(gzla_repack_q4_0_bytes(1, 2048) == 1280);
    assert(!gzla_repack_q4_1_bytes(UINT64_MAX, 1024));
    printf("  [PASS] test_q4_layouts\n");
}

static void test_flash_next_dequant_rows(void) {
    /* 1. IQ4_NL (32 weights, 18 bytes) */
    static const int8_t iq4nl_lut[16] = {
        -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
    };
    uint8_t iq_blk[18];
    uint16_t dh = f32_to_f16_simple(0.5f);
    memcpy(iq_blk, &dh, 2);
    for (int i = 0; i < 16; i++) iq_blk[2 + i] = (uint8_t)((i & 0xFu) | (((15 - i) & 0xFu) << 4));
    float out32[32];
    assert(gzla_gguf_row_bytes(GGML_TYPE_IQ4_NL, 32) == 18);
    assert(gzla_dequant_row(GGML_TYPE_IQ4_NL, iq_blk, out32, 32) == 0);
    for (int i = 0; i < 16; i++) {
        assert(fabsf(out32[i]      - 0.5f * (float)iq4nl_lut[i])      < 1e-5f);
        assert(fabsf(out32[i + 16] - 0.5f * (float)iq4nl_lut[15 - i]) < 1e-5f);
    }

    /* 2. Q5_1 (32 weights, 24 bytes) */
    uint8_t q51_blk[24];
    uint16_t d5 = f32_to_f16_simple(0.25f), m5 = f32_to_f16_simple(-1.0f);
    uint32_t qh = 0xAAAA5555u;
    memcpy(q51_blk, &d5, 2); memcpy(q51_blk + 2, &m5, 2); memcpy(q51_blk + 4, &qh, 4);
    for (int i = 0; i < 16; i++) q51_blk[8 + i] = (uint8_t)((i & 0xFu) | (((i * 3) & 0xFu) << 4));
    assert(gzla_gguf_row_bytes(GGML_TYPE_Q5_1, 32) == 24);
    assert(gzla_dequant_row(GGML_TYPE_Q5_1, q51_blk, out32, 32) == 0);
    for (int i = 0; i < 16; i++) {
        uint32_t v0 = (uint32_t)i | (((qh >> i) & 1u) << 4);
        uint32_t v1 = (uint32_t)((i * 3) & 0xFu) | (((qh >> (i + 16)) & 1u) << 4);
        assert(fabsf(out32[i]      - ((float)v0 * 0.25f - 1.0f)) < 1e-5f);
        assert(fabsf(out32[i + 16] - ((float)v1 * 0.25f - 1.0f)) < 1e-5f);
    }

    /* 3. Q4_K (256 weights, 144 bytes) & Q5_K (256 weights, 176 bytes) */
    uint8_t q4k_blk[144]; memset(q4k_blk, 0, sizeof(q4k_blk));
    uint16_t dk = f32_to_f16_simple(0.5f), dmk = f32_to_f16_simple(0.25f);
    memcpy(q4k_blk, &dk, 2); memcpy(q4k_blk + 2, &dmk, 2);
    q4k_blk[4] = 2; q4k_blk[8] = 1; /* group 0 lo: d1=1.0, min1=0.25 */
    q4k_blk[16] = 0x35u; /* elem 0 = 5 -> 5*1 - 0.25 = 4.75 */
    float out256[256];
    assert(gzla_gguf_row_bytes(GGML_TYPE_Q4_K, 256) == 144);
    assert(gzla_dequant_row(GGML_TYPE_Q4_K, q4k_blk, out256, 256) == 0);
    assert(fabsf(out256[0] - 4.75f) < 1e-5f);

    uint8_t q5k_blk[176]; memset(q5k_blk, 0, sizeof(q5k_blk));
    memcpy(q5k_blk, &dk, 2); memcpy(q5k_blk + 2, &dmk, 2);
    q5k_blk[4] = 2; q5k_blk[8] = 1; /* d1=1.0, min1=0.25 */
    q5k_blk[16] = 1; /* high bit set for elem 0 -> +16 */
    q5k_blk[48] = 0x05u; /* elem 0 = 5 + 16 = 21 -> 21*1 - 0.25 = 20.75 */
    assert(gzla_gguf_row_bytes(GGML_TYPE_Q5_K, 256) == 176);
    assert(gzla_dequant_row(GGML_TYPE_Q5_K, q5k_blk, out256, 256) == 0);
    assert(fabsf(out256[0] - 20.75f) < 1e-5f);

    printf("  [PASS] test_flash_next_dequant_rows (IQ4_NL, Q5_1, Q4_K, Q5_K)\n");
}

/* Sparse Flash-Next draft with the full layer dimensions. Ordinary drafts
 * keep the four-lane hidden norm here to exercise the invalid pairing. */
static void write_flash_draft(const char *path, bool globals, bool hc, const char *extra) {
    const struct {
        const char *name;
        uint32_t type;
        uint64_t dims[3];
    } weights[] = {
        {globals ? "token_embd.weight" : NULL, GGML_TYPE_Q8_0, {2560, 2}},
        {globals ? "output.weight" : NULL, GGML_TYPE_Q8_0, {2560, 2}},
        {extra, GGML_TYPE_F32, {1}},
        {"blk.48.nextn.enorm.weight", GGML_TYPE_F32, {2560}},
        {"blk.48.nextn.hnorm.weight", GGML_TYPE_F32, {10240}},
        {"blk.48.nextn.eh_proj.weight", GGML_TYPE_Q8_0, {5120, 2560}},
        {"blk.48.attn_q.weight", GGML_TYPE_Q8_0, {2560, 12288}},
        {"blk.48.attn_k.weight", GGML_TYPE_Q8_0, {2560, 512}},
        {"blk.48.attn_v.weight", GGML_TYPE_Q8_0, {2560, 512}},
        {"blk.48.attn_output.weight", GGML_TYPE_Q8_0, {6144, 2560}},
        {"blk.48.attn_q_norm.weight", GGML_TYPE_F32, {256}},
        {"blk.48.attn_k_norm.weight", GGML_TYPE_F32, {256}},
        {"blk.48.ffn_gate_inp.weight", GGML_TYPE_F32, {2560, 512}},
        {"blk.48.ffn_gate_inp_shexp.weight", GGML_TYPE_F32, {2560}},
        {"blk.48.ffn_gate_shexp.weight", GGML_TYPE_Q8_0, {2560, 640}},
        {"blk.48.ffn_up_shexp.weight", GGML_TYPE_Q8_0, {2560, 640}},
        {"blk.48.ffn_down_shexp.weight", GGML_TYPE_Q8_0, {640, 2560}},
        {"blk.48.ffn_gate_exps.weight", GGML_TYPE_Q8_0, {2560, 640, 512}},
        {"blk.48.ffn_up_exps.weight", GGML_TYPE_Q8_0, {2560, 640, 512}},
        {"blk.48.ffn_down_exps.weight", GGML_TYPE_Q8_0, {640, 2560, 512}},
        {"blk.48.indexer.k_norm.weight", GGML_TYPE_F32, {128}},
        {"blk.48.indexer.k_proj.weight", GGML_TYPE_BF16, {2560, 128}},
        {"blk.48.indexer.q_norm.weight", GGML_TYPE_F32, {128}},
        {"blk.48.indexer.q_proj.weight", GGML_TYPE_BF16, {2560, 512}},
        {hc ? NULL : "blk.48.attn_norm.weight", GGML_TYPE_F32, {2560}},
        {hc ? NULL : "blk.48.ffn_norm.weight", GGML_TYPE_F32, {2560}},
        {hc ? "blk.48.nextn.hc_head_norm.weight" : NULL, GGML_TYPE_F32, {10240}},
        {hc ? "blk.48.nextn.hc_head_down.weight" : NULL, GGML_TYPE_Q8_0, {10240, 320}},
        {hc ? "blk.48.nextn.hc_head_up.weight" : NULL, GGML_TYPE_Q8_0, {320, 10240}},
        {hc ? "blk.48.hc_attn_norm.weight" : NULL, GGML_TYPE_F32, {10240}},
        {hc ? "blk.48.hc_attn_down.weight" : NULL, GGML_TYPE_Q8_0, {10240, 320}},
        {hc ? "blk.48.hc_attn_inject.weight" : NULL, GGML_TYPE_Q8_0, {10240, 4}},
        {hc ? "blk.48.hc_attn_up.weight" : NULL, GGML_TYPE_Q8_0, {320, 10240}},
        {hc ? "blk.48.hc_ffn_norm.weight" : NULL, GGML_TYPE_F32, {10240}},
        {hc ? "blk.48.hc_ffn_down.weight" : NULL, GGML_TYPE_Q8_0, {10240, 320}},
        {hc ? "blk.48.hc_ffn_inject.weight" : NULL, GGML_TYPE_Q8_0, {10240, 4}},
        {hc ? "blk.48.hc_ffn_up.weight" : NULL, GGML_TYPE_Q8_0, {320, 10240}},
    };
    FILE *fp = fopen(path, "wb");
    assert(fp);
    uint32_t header[] = {0x46554747, 3};
    uint64_t counts[] = {0, 9};
    for (size_t i = 0; i < sizeof(weights) / sizeof(*weights); ++i)
        counts[0] += weights[i].name != NULL;
    fwrite(header, sizeof(header), 1, fp);
    fwrite(counts, sizeof(counts), 1, fp);
    write_kv_str(fp, "general.architecture", "qwen4exp");
    write_kv_u32(fp, "qwen4exp.block_count", 49);
    write_kv_u32(fp, "qwen4exp.embedding_length", 2560);
    write_kv_u32(fp, "qwen4exp.attention.head_count", 24);
    write_kv_u32(fp, "qwen4exp.attention.head_count_kv", 2);
    write_kv_u32(fp, "qwen4exp.attention.key_length", 256);
    write_kv_u32(fp, "qwen4exp.expert_count", 512);
    write_kv_u32(fp, "qwen4exp.expert_used_count", 10);
    write_kv_u32(fp, "qwen4exp.expert_feed_forward_length", 640);
    uint64_t off = 0;
    for (size_t i = 0; i < sizeof(weights) / sizeof(*weights); ++i) {
        if (!weights[i].name) continue;
        const uint64_t *dims = weights[i].dims;
        uint32_t nd = dims[2] ? 3 : dims[1] ? 2 : 1;
        uint64_t len = strlen(weights[i].name);
        fwrite(&len, 8, 1, fp); fwrite(weights[i].name, 1, len, fp);
        fwrite(&nd, 4, 1, fp); fwrite(dims, 8, nd, fp);
        fwrite(&weights[i].type, 4, 1, fp); fwrite(&off, 8, 1, fp);
        uint64_t bytes = gzla_gguf_row_bytes(weights[i].type, dims[0]);
        for (uint32_t j = 1; j < nd; ++j) bytes *= dims[j];
        off += (bytes + 31u) & ~UINT64_C(31);
    }
    assert(!fseek(fp, ((ftell(fp) + 31) & ~31L) + (long)off - 1, SEEK_SET));
    assert(fputc(0, fp) == 0 && !fclose(fp));
}

static void test_flash_next_split_gguf_and_mtp_compat(void) {
    /* 1. Synthetic 3-shard split GGUF matching Qwen3.8-Flash-Next (D=2560, L=48, H=24, E=512, topK=10) */
    const char *p1 = "test_flash_next-00001-of-00003.gguf";
    const char *p2 = "test_flash_next-00002-of-00003.gguf";
    const char *p3 = "test_flash_next-00003-of-00003.gguf";
    uint32_t magic = 0x46554747u, ver = 3;

    /* Shard 1: 0 tensors, full Qwen3.8-Flash-Next metadata + split.{no,count,tensors.count} */
    {
        FILE *fp = fopen(p1, "wb"); assert(fp != NULL);
        uint64_t nt = 0, nkv = 20;
        fwrite(&magic, 4, 1, fp); fwrite(&ver, 4, 1, fp);
        fwrite(&nt, 8, 1, fp); fwrite(&nkv, 8, 1, fp);
        write_kv_str(fp, "general.architecture", "qwen4exp");
        write_kv_u32(fp, "qwen4exp.block_count", 48);
        write_kv_u32(fp, "qwen4exp.embedding_length", 2560);
        write_kv_u32(fp, "qwen4exp.attention.head_count", 24);
        write_kv_u32(fp, "qwen4exp.attention.head_count_kv", 2);
        write_kv_u32(fp, "qwen4exp.attention.key_length", 256);
        write_kv_u32(fp, "qwen4exp.rope.dimension_count", 64);
        write_kv_u32(fp, "qwen4exp.expert_count", 512);
        write_kv_u32(fp, "qwen4exp.expert_used_count", 10);
        write_kv_u32(fp, "qwen4exp.expert_feed_forward_length", 640);
        write_kv_u32(fp, "qwen4exp.expert_shared_feed_forward_length", 640);
        write_kv_u32(fp, "qwen4exp.full_attention_interval", 4);
        write_kv_u32(fp, "qwen4exp.hyper_connection.count", 4);
        write_kv_u32(fp, "qwen4exp.hyper_connection.low_rank", 320);
        write_kv_u32(fp, "qwen4exp.ssm.group_count", 16);
        write_kv_u32(fp, "qwen4exp.ssm.time_step_rank", 48);
        write_kv_u32(fp, "qwen4exp.ssm.state_size", 128);
        write_kv_u32(fp, "split.no", 0);
        write_kv_u32(fp, "split.count", 3);
        write_kv_u32(fp, "split.tensors.count", 3);
        uint8_t pad[64] = {0}; fwrite(pad, 1, sizeof(pad), fp);
        fclose(fp);
    }
    /* Shard 2: 2 F32 tensors */
    {
        FILE *fp = fopen(p2, "wb"); assert(fp != NULL);
        uint64_t nt = 2, nkv = 3;
        fwrite(&magic, 4, 1, fp); fwrite(&ver, 4, 1, fp);
        fwrite(&nt, 8, 1, fp); fwrite(&nkv, 8, 1, fp);
        write_kv_u32(fp, "split.no", 1);
        write_kv_u32(fp, "split.count", 3);
        write_kv_u32(fp, "split.tensors.count", 3);
        const char *t1 = "blk.0.ssm_a", *t2 = "blk.47.attn_q_norm.weight";
        uint64_t l1 = strlen(t1), l2 = strlen(t2), ne1 = 4, ne2 = 4, o1 = 0, o2 = 32;
        uint32_t nd = 1, ty = GGML_TYPE_F32;
        fwrite(&l1, 8, 1, fp); fwrite(t1, 1, l1, fp); fwrite(&nd, 4, 1, fp); fwrite(&ne1, 8, 1, fp); fwrite(&ty, 4, 1, fp); fwrite(&o1, 8, 1, fp);
        fwrite(&l2, 8, 1, fp); fwrite(t2, 1, l2, fp); fwrite(&nd, 4, 1, fp); fwrite(&ne2, 8, 1, fp); fwrite(&ty, 4, 1, fp); fwrite(&o2, 8, 1, fp);
        long pos = ftell(fp); long aligned = (pos + 31L) & ~31L;
        for (long i = pos; i < aligned; i++) fputc(0, fp);
        float v1[4] = { 1.5f, 2.5f, 3.5f, 4.5f };
        float v2[4] = { -1.0f, 0.25f, 0.5f, 0.75f };
        uint8_t z16[16] = {0};
        fwrite(v1, sizeof(float), 4, fp); fwrite(z16, 1, 16, fp);
        fwrite(v2, sizeof(float), 4, fp);
        fclose(fp);
    }
    /* Shard 3: 1 IQ4_NL PLE tensor */
    {
        FILE *fp = fopen(p3, "wb"); assert(fp != NULL);
        uint64_t nt = 1, nkv = 3;
        fwrite(&magic, 4, 1, fp); fwrite(&ver, 4, 1, fp);
        fwrite(&nt, 8, 1, fp); fwrite(&nkv, 8, 1, fp);
        write_kv_u32(fp, "split.no", 2);
        write_kv_u32(fp, "split.count", 3);
        write_kv_u32(fp, "split.tensors.count", 3);
        const char *t3 = "per_layer_token_embd.weight";
        uint64_t l3 = strlen(t3), ne3 = 32, o3 = 0;
        uint32_t nd = 1, ty = GGML_TYPE_IQ4_NL;
        fwrite(&l3, 8, 1, fp); fwrite(t3, 1, l3, fp); fwrite(&nd, 4, 1, fp); fwrite(&ne3, 8, 1, fp); fwrite(&ty, 4, 1, fp); fwrite(&o3, 8, 1, fp);
        long pos = ftell(fp); long aligned = (pos + 31L) & ~31L;
        for (long i = pos; i < aligned; i++) fputc(0, fp);
        uint8_t iq[18]; uint16_t dh = f32_to_f16_simple(1.0f);
        memcpy(iq, &dh, 2); memset(iq + 2, 0x88, 16); /* index 8 -> +1 */
        fwrite(iq, 1, sizeof(iq), fp);
        fclose(fp);
    }

    gzla_gguf_t g;
    assert(gzla_gguf_open(p1, &g) == 0);
    assert(g.n_shards == 3 && g.split_count == 3 && g.n_tensors == 3);
    assert(g.hp.n_layer == 48 && g.hp.n_embd == 2560 && g.hp.n_head == 24 && g.hp.n_head_kv == 2);
    assert(g.hp.n_expert == 512 && g.hp.n_expert_used == 10 && g.hp.n_ff_exp == 640);
    assert(g.hp.hc_lowrank == 320 && g.hp.ssm_dt_rank == 48);
    const gzla_gguf_tensor_t *ta = gzla_gguf_find(&g, "blk.0.ssm_a");
    const gzla_gguf_tensor_t *tb = gzla_gguf_find(&g, "blk.47.attn_q_norm.weight");
    const gzla_gguf_tensor_t *tc = gzla_gguf_find(&g, "per_layer_token_embd.weight");
    assert(ta != NULL && tb != NULL && tc != NULL);
    assert(fabsf(((const float *)ta->data)[0] - 1.5f) < 1e-6f);
    assert(fabsf(((const float *)tb->data)[3] - 0.75f) < 1e-6f);
    float iq_out[32];
    assert(gzla_dequant_row(tc->type, tc->data, iq_out, 32) == 0);
    assert(fabsf(iq_out[0] - 1.0f) < 1e-5f && fabsf(iq_out[31] - 1.0f) < 1e-5f);

    /* 2. Pair both shared and standalone exact block inventories. */
    const char *pmtp = "test_flash_next_mtp_d2560.gguf";
    gzla_mtp_info_t minfo;
    for (unsigned globals = 0; globals <= 1; ++globals) {
        write_flash_draft(pmtp, globals, true, NULL);
        assert(gzla_mtp_inspect_gguf(pmtp, &minfo, false) == 0);
        assert(minfo.schema == GZLA_MTP_SCHEMA_BLK_NEXT && minfo.blk_idx == 48);
        assert(minfo.hnorm_is_hc && minfo.has_hc && minfo.has_hc_head);
        assert(minfo.n_tensors == 32 + 2 * globals && minfo.n_f16_bf16 == 2);
        gzla_gguf_t gmtp;
        assert(gzla_gguf_open_draft(pmtp, &gmtp) == 0);
        char err[256] = {0};
        assert(gzla_mtp_validate_compat(&g.hp, &gmtp.hp, &minfo, err, sizeof(err)) == 0);

        gzla_qwen4_hparams_t hp35b = g.hp;
        hp35b.n_layer = 40; hp35b.n_embd = 2048; hp35b.n_head = 16;
        hp35b.n_expert = 256; hp35b.n_expert_used = 8; hp35b.n_ff_exp = 512;
        assert(gzla_mtp_validate_compat(&hp35b, &gmtp.hp, &minfo, err, sizeof(err)) != 0);
        assert(strstr(err, "embedding_length mismatch") != NULL);
        gzla_gguf_close(&gmtp);
    }
    /* Place conflicting keys before the block weights to test order independence. */
    write_flash_draft(pmtp, false, true, "blk.48.attn_norm.weight");
    assert(gzla_mtp_inspect_gguf(pmtp, &minfo, false) != 0);
    write_flash_draft(pmtp, false, true, "blk.48.ffn_norm.weight");
    assert(gzla_mtp_inspect_gguf(pmtp, &minfo, false) != 0);
    write_flash_draft(pmtp, false, false, "blk.48.nextn.hc_head_norm.weight");
    assert(gzla_mtp_inspect_gguf(pmtp, &minfo, false) != 0);
    write_flash_draft(pmtp, false, false, "blk.48.hc_attn_up.weight");
    assert(gzla_mtp_inspect_gguf(pmtp, &minfo, false) != 0);
    write_flash_draft(pmtp, false, false, NULL);
    gzla_qwen4_t model = {.hp = g.hp, .kfd.kfd_fd = -1};
    assert(gzla_qwen4_mtp_load(&model, pmtp, 3) == -EINVAL);
    assert(!model.mtp.info.has_hc && model.mtp.hnorm_is_hc && !model.mtp.loaded);
    gzla_gguf_close(&g);
    /* Replace shard 3 with a duplicate of a tensor from shard 2. */
    FILE *fp = fopen(p3, "wb");
    assert(fp);
    uint64_t counts[] = {1, 3};
    fwrite(&magic, 4, 1, fp); fwrite(&ver, 4, 1, fp);
    fwrite(counts, sizeof(counts), 1, fp);
    write_kv_u32(fp, "split.no", 2);
    write_kv_u32(fp, "split.count", 3);
    write_kv_u32(fp, "split.tensors.count", 3);
    const char dup[] = "blk.0.ssm_a";
    uint64_t len = strlen(dup), k = 4, offset = 0;
    uint32_t rank = 1, type = GGML_TYPE_F32;
    fwrite(&len, 8, 1, fp); fwrite(dup, 1, len, fp);
    fwrite(&rank, 4, 1, fp); fwrite(&k, 8, 1, fp);
    fwrite(&type, 4, 1, fp); fwrite(&offset, 8, 1, fp);
    assert(fseek(fp, 64, SEEK_CUR) == 0);
    fputc(0, fp);
    fclose(fp);
    assert(gzla_gguf_open(p1, &g) != 0 && !g.n_shards && !g.tensors);
    remove(p1); remove(p2); remove(p3); remove(pmtp);
    printf("  [PASS] test_flash_next_split_gguf_and_mtp_compat (3-shard GGUF + D=2560 L=48 MTP)\n");
}

static void test_tp_config(void) {
    gzla_tp_config_t cfg = GZLA_TP_DEFAULTS;
    gzla_tp_t *link;
    float local[] = {1, -2};
    assert(!gzla_tp_open(&link, &cfg) && !link);
    assert(!gzla_tp_allreduce_f32(link, local, 2) && local[0] == 1 && local[1] == -2);
    assert(!gzla_tp_option(&cfg, "--tp-rank", "1") && gzla_tp_validate(&cfg));
    assert(!gzla_tp_option(&cfg, "--tp-world-size", "2") && gzla_tp_validate(&cfg));
    assert(!gzla_tp_option(&cfg, "--tp-peer", "localhost:12345"));
    assert(!gzla_tp_option(&cfg, "--tp-transport", "tcp") && !gzla_tp_validate(&cfg));
    assert(!gzla_tp_option(&cfg, "--tp-rank", "0") && gzla_tp_validate(&cfg));
    const char *bad[] = {":80", "127.0.0.1", "127.0.0.1:0", "127.0.0.1:65536",
                         "127.0.0.1:80x", "127.0.0.1:-2", "300.0.0.1:80"};
    for (size_t i = 0; i < sizeof(bad) / sizeof(*bad); ++i) {
        cfg.peer = bad[i];
        assert(gzla_tp_validate(&cfg) == -EINVAL);
    }
    cfg.peer = "127.0.0.1:65535";
    assert(!gzla_tp_validate(&cfg));
    assert(gzla_tp_option(&cfg, "--tp-world-size", "3") == -EINVAL);
    assert(gzla_tp_option(&cfg, "--tp-rank", "2") == -EINVAL);
    assert(gzla_tp_option(&cfg, "--tp-rank", "0x") == -EINVAL);
    assert(gzla_tp_option(&cfg, "--tp-transport", "udp") == -EINVAL);
    assert(gzla_tp_option(&cfg, "--tp-gid-index", "-2") == -EINVAL);
    assert(gzla_tp_option(&cfg, "--tp-gid-index", "256") == -EINVAL);
    assert(!gzla_tp_option(&cfg, "--tp-gid-index", "-1"));
    assert(!gzla_tp_option(&cfg, "--tp-gid-index", "2") && gzla_tp_validate(&cfg));
    assert(!gzla_tp_option(&cfg, "--tp-rdma-dev", "irdma0"));
    assert(!gzla_tp_option(&cfg, "--tp-transport", "rdma"));
#ifdef GORGONZOLA_HAVE_IBVERBS
    assert(!gzla_tp_validate(&cfg));
#else
    assert(gzla_tp_validate(&cfg) == -ENOTSUP);
#endif
    printf("  [PASS] test_tp_config (CLI bounds, explicit RDMA and single-node identity)\n");
}

static void test_tp_moe(void) {
    /* Host-compile the actual shard mapping and masked batch combine. Use
     * binary fractions for an exact oracle, poison every unowned slot. */
    enum { D = 17, T = 4 };
    for (unsigned E = 256; E <= 512; E *= 2) {
        unsigned K = E == 256 ? 8 : 10, half = E / 2;
        unsigned ids[T * 10];
        float w[T * 10], gate[T] = {0.5f, 0.25f, 1.0f, 0.75f}, shared[T * D];
        float down[2][T * 10 * D], ref[T * D];
        for (unsigned t = 0; t < T; ++t) {
            for (unsigned i = 0; i < D; ++i) {
                shared[t * D + i] = (float)(i + t + 1);
                ref[t * D + i] = shared[t * D + i] * gate[t];
            }
            for (unsigned k = 0; k < K; ++k) {
                unsigned s = t * K + k;
                /* All left, all right, interleaved and one lonely winner. */
                unsigned right = t < 2 ? t : t == 2 ? (k & 1) : (k != 0);
                ids[s] = right ? half + k : half - 1 - k;
                if (k == K - 1) ids[s] = right ? E - 1 : 0;
                w[s] = k ? 1.0f / 16.0f : (17 - K) / 16.0f;
                for (unsigned r = 0; r < 2; ++r) {
                    unsigned e = tp_expert(ids[s], r * half, half);
                    assert(e == (r == right ? ids[s] % half : ~0u));
                    for (unsigned i = 0; i < D; ++i)
                        down[r][s * D + i] = e == ~0u ? NAN : (float)(r * half + e + i) - 128;
                }
                for (unsigned i = 0; i < D; ++i)
                    ref[t * D + i] += w[s] * ((float)(ids[s] + i) - 128);
            }
            for (unsigned i = 0; i < D; ++i) {
                float a = tp_combine(down[0], ids, w, shared, gate, D, K, 0, half, t, i);
                float b = tp_combine(down[1], ids, w, NULL, NULL, D, K, half, half, t, i);
                assert(a + b == ref[t * D + i]);
            }
        }
    }
    printf("  [PASS] test_tp_moe (256/8, 512/10, empty shards, shared expert once)\n");
}

enum { TP_OK, TP_COUNT_MISMATCH, TP_OVERSIZE_CTRL, TP_DISCONNECT };
typedef struct { const char *peer; int rank, scenario; } tp_test_t;

static void *tp_thread(void *arg) {
    const tp_test_t *test = arg;
    gzla_tp_config_t cfg = GZLA_TP_DEFAULTS;
    cfg.world_size = 2;
    cfg.peer = test->peer;
    cfg.rank = test->rank;
    cfg.transport = GZLA_TP_TCP;
    gzla_tp_t *tp;
    assert(!gzla_tp_open(&tp, &cfg));
    assert(gzla_tp_rank(tp) == cfg.rank && !strcmp(gzla_tp_transport(tp), "tcp"));
    assert(!gzla_tp_agree(tp, UINT64_C(0xdeadbeef12345678)));
    if (test->scenario == TP_COUNT_MISMATCH) {
        float x[2] = {1, 2};
        assert(gzla_tp_allreduce_f32(tp, x, 1 + cfg.rank) < 0);
        assert(gzla_tp_allreduce_f32(tp, x, 2) < 0);
        gzla_tp_close(tp);
        return NULL;
    }
    if (test->scenario == TP_OVERSIZE_CTRL || test->scenario == TP_DISCONNECT) {
        int32_t ids[2] = {41, 42};
        if (cfg.rank) {
            gzla_tp_cmd_t cmd;
            uint32_t n;
            int expected = test->scenario == TP_DISCONNECT ? -ECONNRESET : -EMSGSIZE;
            assert(gzla_tp_recv_ctrl(tp, &cmd, ids, 1, &n) == expected);
            assert(gzla_tp_recv_ctrl(tp, &cmd, ids, 2, &n) == expected);
        } else if (test->scenario == TP_OVERSIZE_CTRL) {
            assert(!gzla_tp_bcast_ctrl(tp, GZLA_TP_PREFILL, ids, 2));
        }
        gzla_tp_close(tp);
        return NULL;
    }
    const size_t sizes[] = { 1, 64, 2048, 2560, 37 * 2048, 640 * 2560, 640 * 4096 + 13 };
    float *buf = malloc(sizes[6] * sizeof(float));
    assert(buf);
    assert(!gzla_tp_allreduce_f32(tp, NULL, 0));
    assert(gzla_tp_allreduce_f32(tp, NULL, 1) == -EINVAL);
    assert(gzla_tp_bcast_ctrl(tp, GZLA_TP_FORWARD, NULL, 0) == -EINVAL);
    for (unsigned step = 0; step <= 135; ++step) {
        gzla_tp_cmd_t cmd = step == 135 ? GZLA_TP_SHUTDOWN : step % 64 == 0 ? GZLA_TP_RESET :
                            step % 64 == 1 ? GZLA_TP_PREFILL : GZLA_TP_FORWARD;
        uint32_t n = cmd == GZLA_TP_PREFILL ? Q4_BATCH_MAX : cmd == GZLA_TP_FORWARD ? 1 : 0;
        int32_t ids[Q4_BATCH_MAX];
        if (!cfg.rank) {
            for (uint32_t i = 0; i < n; ++i) ids[i] = step * 1000 + i;
            assert(!gzla_tp_bcast_ctrl(tp, cmd, ids, n));
        } else {
            gzla_tp_cmd_t got;
            uint32_t received;
            assert(!gzla_tp_recv_ctrl(tp, &got, ids, Q4_BATCH_MAX, &received));
            assert(got == cmd && received == n);
            for (uint32_t i = 0; i < n; ++i) assert(ids[i] == (int32_t)(step * 1000 + i));
        }
        if (!n) continue;
        for (unsigned layer = 0; layer < 4; ++layer) {
            size_t count = step == 1 ? sizes[3 + layer] : sizes[(step + layer) % 4];
            float base = (float)(step * 4 + layer);
            for (size_t i = 0; i < count; ++i)
                buf[i] = cfg.rank ? (float)(i % 257) - base : (float)(i % 101) + 2 * base;
            assert(!gzla_tp_allreduce_f32(tp, buf, count));
            for (size_t i = 0; i < count; ++i)
                assert(buf[i] == (float)(i % 257 + i % 101) + base);
        }
    }
    free(buf);
    gzla_tp_close(tp);
    return NULL;
}

static void test_tp_loopback(void) {
    for (int scenario = TP_OK; scenario <= TP_DISCONNECT; ++scenario) {
        int fd = socket(AF_INET, SOCK_STREAM, 0);
        struct sockaddr_in addr = { .sin_family = AF_INET, .sin_addr.s_addr = htonl(INADDR_LOOPBACK) };
        socklen_t len = sizeof(addr);
        assert(fd >= 0 && !bind(fd, (struct sockaddr *)&addr, len));
        assert(!getsockname(fd, (struct sockaddr *)&addr, &len));
        char peer[32];
        snprintf(peer, sizeof(peer), "127.0.0.1:%d", ntohs(addr.sin_port));
        close(fd);
        tp_test_t test[] = {{peer, 0, scenario}, {peer, 1, scenario}};
        pthread_t worker;
        assert(!pthread_create(&worker, NULL, tp_thread, &test[1]));
        tp_thread(&test[0]);
        assert(!pthread_join(worker, NULL));
    }
    printf("  [PASS] test_tp_loopback (control, 528 reductions, chunk tails, mismatches, disconnect)\n");
}

int main(void) {
    char dir[] = "/tmp/gorgonzola-unit-XXXXXX";
    int cwd = open(".", O_DIRECTORY | O_RDONLY);
    assert(cwd >= 0 && mkdtemp(dir) && !chdir(dir));
    printf("Running Gorgonzola C unit tests...\n");
    test_tp_config();
    test_tp_loopback();
    test_tp_moe();
    test_arch_profiles();
    test_aql_packet_layout();
    test_aql_faults();
    test_late_signal();
    test_drain_faults();
    test_exception_teardown();
    test_trap_teardown();
    test_wave_selection();
    test_attention_faults();
    test_prefill_failure();
    test_bad_hsaco();
    test_bad_requests();
    test_gguf_bounds();
    test_gguf_shard_metadata();
    test_gguf_intervals();
    test_q4_layouts();
    test_gzla_pack_unpack_gemv();
    test_server_reasoning_and_chatml();
    test_server_chat_split();
    test_chatml_control_tokens();
    test_server_stops_and_tokenize();
    test_q5_0_dequant();
    test_q8_0_dequant();
    test_flash_next_dequant_rows();
    test_wmma_flash_attn_cpu_reference();
    test_wmma_moe_grouped_cpu_reference();
    test_mtp_verifiers_and_inspector();
    test_mtp_qwen4exp_schema_compat_and_rollback();
    test_flash_next_split_gguf_and_mtp_compat();
    assert(!fchdir(cwd) && !close(cwd) && !rmdir(dir));
    printf("All C unit tests PASSED.\n");
    return 0;
}
