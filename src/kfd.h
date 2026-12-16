#ifndef GORGONZOLA_KFD_H
#define GORGONZOLA_KFD_H

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>

/*
 * Direct Linux /dev/kfd bare-metal GPU runtime.
 * Zero ROCm runtime (libhsa-runtime64), zero HIP, zero Vulkan.
 * Talks directly to amdgpu/amdkfd ioctls + user-mode AQL ring + MMIO doorbell.
 * Single target: AMD Strix Halo gfx1151 (gfx_target_version 110501, wave32).
 */

#define GZLA_GFX_TARGET_VERSION 110501u
#define GZLA_GFX_MCPU           "gfx1151"

typedef struct {
    uint32_t node_id;
    uint32_t gpu_id;
    uint32_t gfx_target_version;
    uint32_t simd_count;
    uint32_t max_waves_per_simd;
    uint32_t wave_front_size;
    uint32_t lds_size_in_kb;
    uint32_t drm_render_minor;
    uint32_t vendor_id;
    uint32_t device_id;
    uint32_t cwsr_size;
    uint32_t ctl_stack_size;
    uint64_t vram_bytes;
} gzla_kfd_topo_t;

typedef struct {
    void    *ptr;          /* Unified CPU + GPU virtual address */
    uint64_t gpu_va;       /* Equal to (uint64_t)ptr under SVM */
    uint64_t handle;       /* KFD buffer handle */
    uint64_t mmap_offset;  /* DRM render node mmap offset (or userptr VA) */
    size_t   size;
    uint32_t flags;
    bool     is_userptr;   /* Backed by anonymous host pages (RDMA ibv_reg_mr safe) */
} gzla_kfd_buf_t;

typedef struct {
    uint64_t kernel_object;          /* GPU VA of the 64-byte kernel_descriptor_t */
    uint32_t group_segment_size;     /* Static LDS bytes from descriptor[0] */
    uint32_t private_segment_size;   /* Static scratch bytes from descriptor[4] */
    uint32_t kernarg_size;
} gzla_kernel_t;

/* 64-byte HSA AQL Kernel Dispatch Packet (HSA Runtime Spec 1.2) */
typedef struct __attribute__((aligned(64))) {
    union {
        struct { uint16_t header, setup; };
        _Atomic uint32_t header_setup;
    };
    uint16_t workgroup_size_x;
    uint16_t workgroup_size_y;
    uint16_t workgroup_size_z;
    uint16_t reserved0;
    uint32_t grid_size_x;
    uint32_t grid_size_y;
    uint32_t grid_size_z;
    uint32_t private_segment_size;
    uint32_t group_segment_size;
    uint64_t kernel_object;
    uint64_t kernarg_address;
    uint64_t reserved2;
    uint64_t completion_signal;
} gzla_aql_dispatch_pkt_t;

_Static_assert(sizeof(gzla_aql_dispatch_pkt_t) == 64, "AQL packet must be 64 bytes");

/* 64-byte AMD HSA user signal (compatible with gfx11 CP atomic decrement) */
typedef struct __attribute__((aligned(64))) {
    int64_t  kind;              /* 1 = AMD_SIGNAL_KIND_USER */
    int64_t  value;             /* GPU decrements to 0 on kernel completion */
    uint64_t event_mailbox_ptr;
    uint32_t event_id;
    uint32_t reserved1;
    uint64_t start_ts;
    uint64_t end_ts;
    uint64_t queue_ptr;
    uint32_t reserved3[2];
} gzla_amd_signal_t;

_Static_assert(sizeof(gzla_amd_signal_t) == 64, "AMD signal must be 64 bytes");

/* ROCr amd_hsa_queue.h, original (no async scratch reclaim) LP64 ABI. */
typedef struct __attribute__((aligned(64))) {
    uint32_t type, features;
    uint64_t base_address, doorbell_signal;
    uint32_t size, reserved;
    uint64_t id;
    uint32_t caps, reserved1[3];
    volatile uint64_t write_dispatch_id;
    uint32_t group_segment_aperture_base_hi, private_segment_aperture_base_hi;
    uint32_t max_cu_id, max_wave_id;
    uint64_t max_legacy_doorbell_dispatch_id_plus_1;
    uint32_t legacy_doorbell_lock, reserved2[9];
    volatile uint64_t read_dispatch_id;
    uint32_t read_dispatch_id_field_base_byte_offset, compute_tmpring_size;
    uint32_t scratch_resource_descriptor[4];
    uint64_t scratch_backing_memory_location;
    uint32_t reserved3[2], scratch_wave64_lane_byte_size, queue_properties, reserved4[2];
    uint64_t queue_inactive_signal;
    uint32_t reserved5[14];
} gzla_amd_queue_t;

#define GZLA_SIGNAL_OFFSET 0x200u
_Static_assert(offsetof(gzla_amd_queue_t, write_dispatch_id) == 0x38, "AMD wptr");
_Static_assert(offsetof(gzla_amd_queue_t, read_dispatch_id) == 0x80, "AMD rptr");
_Static_assert(offsetof(gzla_amd_queue_t, queue_inactive_signal) == 0xc0, "AMD inactive signal");
_Static_assert(sizeof(gzla_amd_queue_t) <= GZLA_SIGNAL_OFFSET && GZLA_SIGNAL_OFFSET % 64 == 0,
               "completion signal must be separate and aligned");

#define GZLA_HSA_PKT_TYPE_INVALID         1u
#define GZLA_HSA_PKT_TYPE_KERNEL_DISPATCH 2u
#define GZLA_HSA_FENCE_SCOPE_NONE         0u
#define GZLA_HSA_FENCE_SCOPE_AGENT        1u
#define GZLA_HSA_FENCE_SCOPE_SYSTEM       2u

static inline uint16_t gzla_aql_header(uint16_t type, bool barrier,
                                       uint16_t acq_scope, uint16_t rel_scope) {
    return (uint16_t)((type & 0xFFu)
         | ((barrier ? 1u : 0u) << 8)
         | ((acq_scope & 0x3u) << 9)
         | ((rel_scope & 0x3u) << 11));
}

typedef struct {
    int              kfd_fd;
    int              drm_fd;
    uint32_t         kfd_major;
    uint32_t         kfd_minor;
    gzla_kfd_topo_t  topo;

    uint64_t         gpuvm_base;
    uint64_t         gpuvm_limit;

    /* User-mode AQL queue state */
    bool             queue_created;
    bool             faulted, hw_exception, trap_fault, need_sys_acq;
    bool             internal_sync; /* suppress per-layer timing I/O, never timeout diagnostics */
    int              last_error;
    uint32_t         queue_id;
    uint32_t         ring_size;        /* bytes */
    uint32_t         ring_slots;       /* ring_size / 64 */
    uint64_t         write_idx;
    uint64_t         last_read, completed_idx;
    uint64_t         window_start_us, window_elapsed_us, window_timeout_us;
    uint32_t         window_tokens, window_ctx_end;
    uint32_t         exception_ids[2], exception_count;
    uint32_t        *fault_flag;       /* sticky GPU error in the uncached control page */
    gzla_amd_signal_t *pending;
    gzla_kfd_buf_t   ring_buf;
    gzla_kfd_buf_t   ctrl_buf;         /* 4 KB page: wptr, rptr, signal */
    gzla_kfd_buf_t   kernarg_buf;      /* 256 bytes per slot */
    gzla_kfd_buf_t   eop_buf;
    void            *cwsr_raw;
    size_t           cwsr_raw_size;
    void            *cwsr_ptr;
    gzla_kfd_buf_t   trap_buf;
    void            *doorbell_map;
    size_t           doorbell_map_size;
    volatile uint64_t *doorbell;
    volatile uint64_t *rptr;
    volatile uint64_t *wptr;
    gzla_amd_signal_t *signal;
    void            *kernarg_base;
    size_t           kernarg_cap;
} gzla_kfd_t;

/* Discover GPU topology from /sys/class/kfd without opening /dev/kfd */
int  gzla_kfd_discover(gzla_kfd_topo_t *topo_out);

/* Open /dev/kfd, acquire VM, create AQL compute queue & map MMIO doorbell */
int  gzla_kfd_open(gzla_kfd_t *ctx);
int  gzla_kfd_destroy_queue(gzla_kfd_t *ctx);
int  gzla_kfd_fault(gzla_kfd_t *ctx, int err);
uint64_t gzla_kfd_deadline_us(uint64_t base_us, uint32_t tokens, uint32_t ctx_end);
void gzla_kfd_set_window(gzla_kfd_t *ctx, uint64_t base_us, uint32_t tokens, uint32_t ctx_end);
static inline void gzla_kfd_wc_fence(void) {
#if defined(__x86_64__)
    __builtin_ia32_sfence();
#else
    __atomic_thread_fence(__ATOMIC_RELEASE);
#endif
}
static inline void gzla_kfd_mark_cpu_write(gzla_kfd_t *ctx) {
    gzla_kfd_wc_fence();
    ctx->need_sys_acq = true;
}
void gzla_kfd_close(gzla_kfd_t *ctx);

/* Unified memory allocation (CPU + GPU zero-copy SVM) */
int  gzla_kfd_alloc(gzla_kfd_t *ctx, size_t size, bool executable, bool uncached,
                    gzla_kfd_buf_t *out);
/* Anonymous host memory registered via KFD USERPTR — safe for both GPU & RDMA ibv_reg_mr */
int  gzla_kfd_alloc_userptr(gzla_kfd_t *ctx, size_t size, gzla_kfd_buf_t *out);
void gzla_kfd_free(gzla_kfd_t *ctx, gzla_kfd_buf_t *buf);

/* Evict CPU-written weight buffers from Zen 5 L3 cache to LPDDR5X DRAM so GPU
 * reads hit full 220+ GB/s LPDDR5X/MALL bandwidth instead of ~90 GB/s CPU L3 snoops. */
void gzla_kfd_flush_cpu_cache(const void *ptr, size_t size);

/* Submit via AQL + MMIO and wait, including a nonblocking exception poll. */
int  gzla_kfd_dispatch_sync(gzla_kfd_t *ctx,
                            const gzla_kernel_t *k,
                            uint32_t grid_x, uint32_t grid_y, uint32_t grid_z,
                            uint16_t wg_x,   uint16_t wg_y,   uint16_t wg_z,
                            const void *kernargs, size_t kernargs_size,
                            uint64_t timeout_us);

/* Submissions return zero or a sticky negative error. A signaled packet ends
 * a batch: wait for it successfully before submitting more work. */
int  gzla_kfd_dispatch_ex(gzla_kfd_t *ctx,
                          const gzla_kernel_t *k,
                          uint32_t grid_x, uint32_t grid_y, uint32_t grid_z,
                          uint16_t wg_x,   uint16_t wg_y,   uint16_t wg_z,
                          const void *kernargs, size_t kernargs_size,
                          bool barrier, bool ring_doorbell,
                          gzla_amd_signal_t *sig);
int  gzla_kfd_dispatch_async(gzla_kfd_t *ctx,
                             const gzla_kernel_t *k,
                             uint32_t grid_x, uint32_t grid_y, uint32_t grid_z,
                             uint16_t wg_x,   uint16_t wg_y,   uint16_t wg_z,
                             const void *kernargs, size_t kernargs_size,
                             gzla_amd_signal_t *sig);
int  gzla_kfd_wait_signal(gzla_kfd_t *ctx, gzla_amd_signal_t *sig, uint64_t timeout_us);

#endif /* GORGONZOLA_KFD_H */
