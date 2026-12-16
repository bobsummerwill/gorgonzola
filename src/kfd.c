#define _GNU_SOURCE
#include "kfd.h"
#include "trap.h"

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <linux/kfd_ioctl.h>
#include <math.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

static uint64_t now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000ULL + (uint64_t)(ts.tv_nsec / 1000ULL);
}

static double bounded_env(const char *key, double fallback, bool allow_zero) {
    const char *s = getenv(key);
    if (!s) return fallback;
    char *end;
    double x = strtod(s, &end);
    return end != s && !*end && isfinite(x) && (x > 0 || (allow_zero && x == 0)) &&
           x <= 86400 ? x : fallback;
}

uint64_t gzla_kfd_deadline_us(uint64_t base_us, uint32_t tokens, uint32_t ctx_end) {
    /* Initial bring-up allowance: 1 us per query/key pair in a window. */
    double us = ((double)base_us + (double)tokens * ctx_end) *
                bounded_env("GZLA_TIMEOUT_SCALE", 1, false);
    if (us >= (double)UINT64_MAX) return UINT64_MAX;
    return us < 1 ? 1 : (uint64_t)us; /* zero means wait forever */
}

void gzla_kfd_set_window(gzla_kfd_t *ctx, uint64_t base_us, uint32_t tokens, uint32_t ctx_end) {
    ctx->window_tokens = tokens;
    ctx->window_ctx_end = ctx_end;
    ctx->window_timeout_us = gzla_kfd_deadline_us(base_us, tokens, ctx_end);
}

static size_t align_up(size_t v, size_t a) {
    return (v + a - 1) & ~(a - 1);
}

static int read_u64_file(const char *path, uint64_t *out) {
    FILE *f = fopen(path, "r");
    if (!f) return -1;
    unsigned long long val = 0;
    int ok = (fscanf(f, "%llu", &val) == 1) ? 0 : -1;
    fclose(f);
    if (ok == 0) *out = (uint64_t)val;
    return ok;
}

int gzla_kfd_discover(gzla_kfd_topo_t *topo_out) {
    memset(topo_out, 0, sizeof(*topo_out));
    DIR *d = opendir("/sys/class/kfd/kfd/topology/nodes");
    if (!d) return -1;

    struct dirent *ent;
    int found = 0;
    while ((ent = readdir(d)) != NULL) {
        if (ent->d_name[0] == '.') continue;
        char path[512];
        uint64_t gpu_id = 0;
        snprintf(path, sizeof(path), "/sys/class/kfd/kfd/topology/nodes/%s/gpu_id", ent->d_name);
        if (read_u64_file(path, &gpu_id) != 0 || gpu_id == 0) continue;

        snprintf(path, sizeof(path), "/sys/class/kfd/kfd/topology/nodes/%s/properties", ent->d_name);
        FILE *pf = fopen(path, "r");
        if (!pf) continue;

        gzla_kfd_topo_t t;
        memset(&t, 0, sizeof(t));
        t.node_id = (uint32_t)atoi(ent->d_name);
        t.gpu_id  = (uint32_t)gpu_id;

        char key[128];
        unsigned long long val = 0;
        while (fscanf(pf, "%127s %llu", key, &val) == 2) {
            if (val > UINT32_MAX) continue;
            if      (strcmp(key, "gfx_target_version") == 0) t.gfx_target_version = (uint32_t)val;
            else if (strcmp(key, "simd_count") == 0)         t.simd_count         = (uint32_t)val;
            else if (strcmp(key, "max_waves_per_simd") == 0) t.max_waves_per_simd = (uint32_t)val;
            else if (strcmp(key, "wave_front_size") == 0)    t.wave_front_size    = (uint32_t)val;
            else if (strcmp(key, "lds_size_in_kb") == 0)     t.lds_size_in_kb     = (uint32_t)val;
            else if (strcmp(key, "drm_render_minor") == 0)   t.drm_render_minor   = (uint32_t)val;
            else if (strcmp(key, "vendor_id") == 0)          t.vendor_id          = (uint32_t)val;
            else if (strcmp(key, "device_id") == 0)          t.device_id          = (uint32_t)val;
            else if (strcmp(key, "cwsr_size") == 0)          t.cwsr_size          = (uint32_t)val;
            else if (strcmp(key, "ctl_stack_size") == 0)     t.ctl_stack_size     = (uint32_t)val;
        }
        fclose(pf);

        if (t.simd_count == 0) continue;

        /* Read first memory bank size */
        snprintf(path, sizeof(path),
                 "/sys/class/kfd/kfd/topology/nodes/%s/mem_banks/0/properties", ent->d_name);
        FILE *mf = fopen(path, "r");
        if (mf) {
            while (fscanf(mf, "%127s %llu", key, &val) == 2) {
                if (strcmp(key, "size_in_bytes") == 0) t.vram_bytes = (uint64_t)val;
            }
            fclose(mf);
        }

        *topo_out = t;
        found = 1;
        break;
    }
    closedir(d);
    return found ? 0 : -1;
}

static int kfd_alloc_raw(gzla_kfd_t *ctx, size_t size, size_t align, uint32_t flags, gzla_kfd_buf_t *out) {
    memset(out, 0, sizeof(*out));
    if (!size || size > SIZE_MAX - align - 4095) return -EINVAL;
    size = align_up(size, 4096);
    if (align < 4096) align = 4096;

    /* Reserve an aligned unused VA range in userspace for unified SVM */
    void *va = NULL;
    if (align > 4096) {
        size_t req = size + align;
        void *raw = mmap(NULL, req, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (raw == MAP_FAILED) { perror("mmap reserve VA"); return -1; }
        uintptr_t base = (uintptr_t)raw;
        uintptr_t aligned = (base + align - 1) & ~(align - 1);
        if (aligned > base) munmap((void *)base, aligned - base);
        size_t tail = (base + req) - (aligned + size);
        if (tail > 0) munmap((void *)(aligned + size), tail);
        va = (void *)aligned;
    } else {
        va = mmap(NULL, size, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (va == MAP_FAILED) { perror("mmap reserve VA"); return -1; }
    }

    struct kfd_ioctl_alloc_memory_of_gpu_args alloc;
    memset(&alloc, 0, sizeof(alloc));
    alloc.va_addr = (uint64_t)(uintptr_t)va;
    alloc.size    = size;
    alloc.gpu_id  = ctx->topo.gpu_id;
    alloc.flags   = flags;

    if (ioctl(ctx->kfd_fd, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &alloc) < 0) {
        perror("AMDKFD_IOC_ALLOC_MEMORY_OF_GPU");
        munmap(va, size);
        return -1;
    }

    /* Map the exact same VA into CPU address space via DRM render node BEFORE GPU map
     * so MAP_FIXED replacement never triggers an MMU-notifier invalidation of GPU PTEs. */
    void *cpu_map = va;
    if (flags & (KFD_IOC_ALLOC_MEM_FLAGS_GTT | KFD_IOC_ALLOC_MEM_FLAGS_DOORBELL)) {
        cpu_map = MAP_FAILED;
        if (flags & KFD_IOC_ALLOC_MEM_FLAGS_AQL_QUEUE_MEM) {
            size_t half = size / 2;
            void *m0 = mmap(va, half, PROT_READ | PROT_WRITE,
                            MAP_SHARED | MAP_FIXED, ctx->drm_fd, (off_t)alloc.mmap_offset);
            if (m0 != MAP_FAILED) {
                void *m1 = mmap((uint8_t *)va + half, half, PROT_READ | PROT_WRITE,
                                MAP_SHARED | MAP_FIXED, ctx->drm_fd, (off_t)alloc.mmap_offset);
                if (m1 != MAP_FAILED) cpu_map = m0;
            }
        } else {
            cpu_map = mmap(va, size, PROT_READ | PROT_WRITE,
                           MAP_SHARED | MAP_FIXED, ctx->drm_fd, (off_t)alloc.mmap_offset);
        }
    }
    if (cpu_map == MAP_FAILED) {
        perror("mmap DRM BO");
        struct kfd_ioctl_free_memory_of_gpu_args fr = { .handle = alloc.handle };
        ioctl(ctx->kfd_fd, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &fr);
        munmap(va, size);
        return -1;
    }

    /* Map the BO onto the GPU page tables */
    uint32_t dev_id = ctx->topo.gpu_id;
    struct kfd_ioctl_map_memory_to_gpu_args map_args;
    memset(&map_args, 0, sizeof(map_args));
    map_args.handle               = alloc.handle;
    map_args.device_ids_array_ptr = (uint64_t)(uintptr_t)&dev_id;
    map_args.n_devices            = 1;
    map_args.n_success            = 0;
    if (ioctl(ctx->kfd_fd, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map_args) < 0) {
        perror("AMDKFD_IOC_MAP_MEMORY_TO_GPU");
        munmap(cpu_map, size);
        struct kfd_ioctl_free_memory_of_gpu_args fr = { .handle = alloc.handle };
        ioctl(ctx->kfd_fd, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &fr);
        return -1;
    }

    out->ptr         = cpu_map;
    out->gpu_va      = (uint64_t)(uintptr_t)cpu_map;
    out->handle      = alloc.handle;
    out->mmap_offset = alloc.mmap_offset;
    out->size        = size;
    out->flags       = flags;
    return 0;
}

int gzla_kfd_alloc(gzla_kfd_t *ctx, size_t size, bool executable, bool uncached,
                   gzla_kfd_buf_t *out) {
    /* Non-coherent GTT enables full L1/L2/32MB-MALL caching on gfx1151;
     * AQL SYSTEM acquire/release fences keep CPU-GPU coherent at kernel boundaries. */
    uint32_t flags = KFD_IOC_ALLOC_MEM_FLAGS_GTT
                   | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE
                   | KFD_IOC_ALLOC_MEM_FLAGS_PUBLIC;
    if (executable) flags |= KFD_IOC_ALLOC_MEM_FLAGS_EXECUTABLE;
    if (uncached)   flags |= KFD_IOC_ALLOC_MEM_FLAGS_COHERENT | KFD_IOC_ALLOC_MEM_FLAGS_UNCACHED;
    return kfd_alloc_raw(ctx, size, 4096, flags, out);
}

int gzla_kfd_alloc_userptr(gzla_kfd_t *ctx, size_t size, gzla_kfd_buf_t *out) {
    memset(out, 0, sizeof(*out));
    if (!size || size > SIZE_MAX - 4095) return -EINVAL;
    size = align_up(size, 4096);

    void *ptr = mmap(NULL, size, PROT_READ | PROT_WRITE,
                     MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (ptr == MAP_FAILED) {
        perror("mmap userptr");
        return -1;
    }
    /* Fault pages in before KFD USERPTR / RDMA MR registration */
    memset(ptr, 0, size);

    uint32_t flags = KFD_IOC_ALLOC_MEM_FLAGS_USERPTR
                   | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE
                   | KFD_IOC_ALLOC_MEM_FLAGS_NO_SUBSTITUTE
                   | KFD_IOC_ALLOC_MEM_FLAGS_COHERENT;

    struct kfd_ioctl_alloc_memory_of_gpu_args alloc;
    memset(&alloc, 0, sizeof(alloc));
    alloc.va_addr     = (uint64_t)(uintptr_t)ptr;
    alloc.size        = size;
    alloc.gpu_id      = ctx->topo.gpu_id;
    alloc.flags       = flags;
    alloc.mmap_offset = (uint64_t)(uintptr_t)ptr;

    if (ioctl(ctx->kfd_fd, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &alloc) < 0) {
        perror("AMDKFD_IOC_ALLOC_MEMORY_OF_GPU (USERPTR)");
        munmap(ptr, size);
        return -1;
    }

    uint32_t dev_id = ctx->topo.gpu_id;
    struct kfd_ioctl_map_memory_to_gpu_args map_args;
    memset(&map_args, 0, sizeof(map_args));
    map_args.handle               = alloc.handle;
    map_args.device_ids_array_ptr = (uint64_t)(uintptr_t)&dev_id;
    map_args.n_devices            = 1;
    map_args.n_success            = 0;
    if (ioctl(ctx->kfd_fd, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map_args) < 0) {
        perror("AMDKFD_IOC_MAP_MEMORY_TO_GPU (USERPTR)");
        struct kfd_ioctl_free_memory_of_gpu_args fr = { .handle = alloc.handle };
        ioctl(ctx->kfd_fd, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &fr);
        munmap(ptr, size);
        return -1;
    }

    out->ptr         = ptr;
    out->gpu_va      = (uint64_t)(uintptr_t)ptr;
    out->handle      = alloc.handle;
    out->mmap_offset = alloc.mmap_offset;
    out->size        = size;
    out->flags       = flags;
    out->is_userptr  = true;
    return 0;
}

void gzla_kfd_flush_cpu_cache(const void *ptr, size_t size) {
#if defined(__x86_64__)
    uintptr_t p = (uintptr_t)ptr & ~(uintptr_t)63u;
    for (; p < (uintptr_t)ptr + size; p += 64u)
        __builtin_ia32_clflush((const void *)p);
    __builtin_ia32_mfence();
#else
    (void)ptr; (void)size;
#endif
}

void gzla_kfd_free(gzla_kfd_t *ctx, gzla_kfd_buf_t *buf) {
    if (!buf || !buf->ptr) return;
    if (ctx->queue_created && (ctx->faulted || ctx->completed_idx != ctx->write_idx)) return;
    uint32_t dev_id = ctx->topo.gpu_id;
    struct kfd_ioctl_unmap_memory_from_gpu_args umap;
    memset(&umap, 0, sizeof(umap));
    umap.handle               = buf->handle;
    umap.device_ids_array_ptr = (uint64_t)(uintptr_t)&dev_id;
    umap.n_devices            = 1;
    if (ioctl(ctx->kfd_fd, AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU, &umap) < 0) {
        perror("AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU");
        return;
    }

    munmap(buf->ptr, buf->size);
    struct kfd_ioctl_free_memory_of_gpu_args fr = { .handle = buf->handle };
    if (ioctl(ctx->kfd_fd, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &fr) < 0)
        perror("AMDKFD_IOC_FREE_MEMORY_OF_GPU");
    memset(buf, 0, sizeof(*buf));
}

int gzla_kfd_open(gzla_kfd_t *ctx) {
    memset(ctx, 0, sizeof(*ctx));
    ctx->kfd_fd = -1;
    ctx->drm_fd = -1;

    if (gzla_kfd_discover(&ctx->topo) != 0) {
        fprintf(stderr, "[kfd] No AMD GPU found in /sys/class/kfd/kfd/topology/nodes\n");
        return -1;
    }
    uint32_t ctl_stack_size = ctx->topo.ctl_stack_size;
    uint32_t cwsr_size = ctx->topo.cwsr_size;
    /* kfd_queue_ctx_save_restore_size includes the control stack in cwsr_size. */
    if (ctx->topo.gfx_target_version != GZLA_GFX_TARGET_VERSION || !ctl_stack_size ||
        cwsr_size <= ctl_stack_size || ((ctl_stack_size | cwsr_size) & 4095u)) {
        fprintf(stderr, "[kfd] Expected gfx1151 with valid CWSR topology (gfx=%u save=%u stack=%u)\n",
                ctx->topo.gfx_target_version, cwsr_size, ctl_stack_size);
        return -EINVAL;
    }

    FILE *cwsr = fopen("/sys/module/amdgpu/parameters/cwsr_enable", "r");
    if (cwsr) {
        char setting[16] = {0};
        bool enabled = fgets(setting, sizeof(setting), cwsr) &&
                       (!strcmp(setting, "1\n") || !strcmp(setting, "1") ||
                        !strcmp(setting, "Y\n") || !strcmp(setting, "Y"));
        fclose(cwsr);
        if (!enabled) {
            fprintf(stderr, "[kfd] disabled or invalid amdgpu cwsr_enable\n");
            return -EINVAL;
        }
    } else if (errno != ENOENT) {
        perror("amdgpu cwsr_enable");
        return -EIO;
    }
    ctx->kfd_fd = open("/dev/kfd", O_RDWR | O_CLOEXEC);
    if (ctx->kfd_fd < 0) {
        perror("open /dev/kfd");
        return -1;
    }

    struct kfd_ioctl_get_version_args ver;
    memset(&ver, 0, sizeof(ver));
    if (ioctl(ctx->kfd_fd, AMDKFD_IOC_GET_VERSION, &ver) < 0) {
        perror("AMDKFD_IOC_GET_VERSION");
        gzla_kfd_close(ctx);
        return -1;
    }
    ctx->kfd_major = ver.major_version;
    ctx->kfd_minor = ver.minor_version;

    char drm_path[64];
    uint32_t minor = ctx->topo.drm_render_minor ? ctx->topo.drm_render_minor : 128;
    snprintf(drm_path, sizeof(drm_path), "/dev/dri/renderD%u", minor);
    ctx->drm_fd = open(drm_path, O_RDWR | O_CLOEXEC);
    if (ctx->drm_fd < 0) {
        perror("open /dev/dri/renderD*");
        gzla_kfd_close(ctx);
        return -1;
    }

    struct kfd_process_device_apertures aps[1];
    memset(aps, 0, sizeof(aps));
    struct kfd_ioctl_get_process_apertures_new_args ap_args;
    memset(&ap_args, 0, sizeof(ap_args));
    ap_args.kfd_process_device_apertures_ptr = (uint64_t)(uintptr_t)aps;
    ap_args.num_of_nodes = 1;
    if (ioctl(ctx->kfd_fd, AMDKFD_IOC_GET_PROCESS_APERTURES_NEW, &ap_args) == 0 && ap_args.num_of_nodes >= 1) {
        ctx->gpuvm_base  = aps[0].gpuvm_base;
        ctx->gpuvm_limit = aps[0].gpuvm_limit;
    }

    struct kfd_ioctl_acquire_vm_args acq;
    memset(&acq, 0, sizeof(acq));
    acq.drm_fd = (uint32_t)ctx->drm_fd;
    acq.gpu_id = ctx->topo.gpu_id;
    if (ioctl(ctx->kfd_fd, AMDKFD_IOC_ACQUIRE_VM, &acq) < 0) {
        perror("AMDKFD_IOC_ACQUIRE_VM");
        gzla_kfd_close(ctx);
        return -1;
    }

    struct kfd_ioctl_set_memory_policy_args mp;
    memset(&mp, 0, sizeof(mp));
    mp.gpu_id                  = ctx->topo.gpu_id;
    mp.default_policy          = KFD_IOC_CACHE_POLICY_NONCOHERENT;
    mp.alternate_policy        = KFD_IOC_CACHE_POLICY_COHERENT;
    mp.alternate_aperture_base = 0x200000ULL;
    mp.alternate_aperture_size = 0x7fffffe00000ULL;
    if (ioctl(ctx->kfd_fd, AMDKFD_IOC_SET_MEMORY_POLICY, &mp) < 0) {
        perror("AMDKFD_IOC_SET_MEMORY_POLICY");
        gzla_kfd_close(ctx);
        return -1;
    }

    struct kfd_ioctl_runtime_enable_args re;
    memset(&re, 0, sizeof(re));
    re.mode_mask = KFD_RUNTIME_ENABLE_MODE_ENABLE_MASK;
    if (ioctl(ctx->kfd_fd, AMDKFD_IOC_RUNTIME_ENABLE, &re) < 0) {
        perror("AMDKFD_IOC_RUNTIME_ENABLE");
        gzla_kfd_close(ctx);
        return -1;
    }

    struct kfd_ioctl_set_xnack_mode_args xn;
    memset(&xn, 0, sizeof(xn));
    xn.xnack_enabled = 0;
    if (ioctl(ctx->kfd_fd, AMDKFD_IOC_SET_XNACK_MODE, &xn) < 0) {
        perror("AMDKFD_IOC_SET_XNACK_MODE");
        gzla_kfd_close(ctx);
        return -1;
    }
    if (xn.xnack_enabled) {
        fprintf(stderr, "[kfd] failed to disable XNACK\n");
        gzla_kfd_close(ctx);
        return -EINVAL;
    }
    const uint32_t types[] = { KFD_IOC_EVENT_MEMORY, KFD_IOC_EVENT_HW_EXCEPTION };
    _Static_assert(sizeof(types) == sizeof(ctx->exception_ids), "one event ID per exception type");
    for (size_t i = 0; i < sizeof(types) / sizeof(types[0]); ++i) {
        struct kfd_ioctl_create_event_args ev = { .event_type = types[i], .node_id = ctx->topo.node_id };
        if (ioctl(ctx->kfd_fd, AMDKFD_IOC_CREATE_EVENT, &ev) < 0) {
            perror("AMDKFD_IOC_CREATE_EVENT");
            gzla_kfd_close(ctx);
            return -1;
        }
        ctx->exception_ids[ctx->exception_count++] = ev.event_id;
    }

    /* Allocate AQL ring buffer (256 KB = 4096 packets; plain coherent GTT on gfx11/MES) */
    ctx->ring_size  = 256 * 1024;
    ctx->ring_slots = ctx->ring_size / sizeof(gzla_aql_dispatch_pkt_t);
    uint32_t ring_flags = KFD_IOC_ALLOC_MEM_FLAGS_GTT
                        | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE
                        | KFD_IOC_ALLOC_MEM_FLAGS_EXECUTABLE
                        | KFD_IOC_ALLOC_MEM_FLAGS_NO_SUBSTITUTE
                        | KFD_IOC_ALLOC_MEM_FLAGS_COHERENT
                        | KFD_IOC_ALLOC_MEM_FLAGS_UNCACHED;
    if (kfd_alloc_raw(ctx, ctx->ring_size, ctx->ring_size, ring_flags, &ctx->ring_buf) != 0) {
        gzla_kfd_close(ctx);
        return -1;
    }
    memset(ctx->ring_buf.ptr, 0, ctx->ring_size);
    gzla_aql_dispatch_pkt_t *ring = ctx->ring_buf.ptr;
    for (uint32_t i = 0; i < ctx->ring_slots; ++i)
        atomic_init(&ring[i].header_setup, GZLA_HSA_PKT_TYPE_INVALID);

    /* 4 KB control page: AMD queue followed by independent user signals. */
    uint32_t ctrl_flags = KFD_IOC_ALLOC_MEM_FLAGS_GTT
                        | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE
                        | KFD_IOC_ALLOC_MEM_FLAGS_EXECUTABLE
                        | KFD_IOC_ALLOC_MEM_FLAGS_NO_SUBSTITUTE
                        | KFD_IOC_ALLOC_MEM_FLAGS_COHERENT
                        | KFD_IOC_ALLOC_MEM_FLAGS_UNCACHED;
    if (kfd_alloc_raw(ctx, 4096, 4096, ctrl_flags, &ctx->ctrl_buf) != 0) {
        gzla_kfd_close(ctx);
        return -1;
    }
    memset(ctx->ctrl_buf.ptr, 0, ctx->ctrl_buf.size);
    uint8_t *cb       = (uint8_t *)ctx->ctrl_buf.ptr;
    gzla_amd_queue_t *q = ctx->ctrl_buf.ptr;
    q->type = 1; /* HSA_QUEUE_TYPE_SINGLE */
    q->features = 1; /* HSA_QUEUE_FEATURE_KERNEL_DISPATCH */
    q->base_address = ctx->ring_buf.gpu_va;
    q->size = ctx->ring_slots;
    q->read_dispatch_id_field_base_byte_offset = offsetof(gzla_amd_queue_t, read_dispatch_id);
    q->queue_properties = 1u << 1; /* IS_PTR64 */
    q->queue_inactive_signal = 0;
    ctx->wptr         = &q->write_dispatch_id;
    ctx->rptr         = &q->read_dispatch_id;
    ctx->signal       = (gzla_amd_signal_t *)(cb + GZLA_SIGNAL_OFFSET);
    ctx->signal->kind  = 1; /* AMD_SIGNAL_KIND_USER */
    ctx->signal->value = 0;
    ctx->fault_flag = (uint32_t *)(cb + GZLA_SIGNAL_OFFSET + sizeof(*ctx->signal));

    if (kfd_alloc_raw(ctx, 1024 * 1024, 4096, ctrl_flags, &ctx->kernarg_buf) != 0) {
        gzla_kfd_close(ctx);
        return -1;
    }
    memset(ctx->kernarg_buf.ptr, 0, ctx->kernarg_buf.size);
    ctx->kernarg_base = ctx->kernarg_buf.ptr;
    ctx->kernarg_cap  = ctx->kernarg_buf.size;
    if ((size_t)ctx->ring_slots * 256u > ctx->kernarg_cap) {
        gzla_kfd_close(ctx);
        return -EINVAL;
    }

    uint64_t fault_va = ctx->ctrl_buf.gpu_va + GZLA_SIGNAL_OFFSET + sizeof(*ctx->signal);
    if (kfd_alloc_raw(ctx, 8192, 4096, ring_flags, &ctx->trap_buf) != 0) {
        gzla_kfd_close(ctx);
        return -1;
    }
    gzla_trap_program(ctx->trap_buf.ptr, fault_va);
    for (size_t i = GZLA_TRAP_WORDS; i < ctx->trap_buf.size / 4; ++i)
        ((uint32_t *)ctx->trap_buf.ptr)[i] = 0xbfb00000u; /* gfx11 s_endpgm */
    gzla_kfd_flush_cpu_cache(ctx->trap_buf.ptr, ctx->trap_buf.size);
    struct kfd_ioctl_set_trap_handler_args th;
    memset(&th, 0, sizeof(th));
    th.tba_addr = ctx->trap_buf.gpu_va;
    th.tma_addr = fault_va;
    th.gpu_id   = ctx->topo.gpu_id;
    if (ioctl(ctx->kfd_fd, AMDKFD_IOC_SET_TRAP_HANDLER, &th) < 0) {
        perror("AMDKFD_IOC_SET_TRAP_HANDLER");
        gzla_kfd_close(ctx);
        return -1;
    }

    /* EOP buffer (4 KB VRAM) + CWSR save/restore buffer sized from sysfs topology */
    uint32_t eop_flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM
                       | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE
                       | KFD_IOC_ALLOC_MEM_FLAGS_EXECUTABLE
                       | KFD_IOC_ALLOC_MEM_FLAGS_NO_SUBSTITUTE;
    if (kfd_alloc_raw(ctx, 4096, 4096, eop_flags, &ctx->eop_buf) != 0) {
        gzla_kfd_close(ctx);
        return -1;
    }
    /* Allocate 2 MB-aligned anonymous CWSR region (+ctl_stack +debug headroom) and register via SVM */
    size_t cwsr_svm_sz = align_up((size_t)cwsr_size + ctl_stack_size + 24576 + 1024 * 1024, 4096);
    ctx->cwsr_raw_size = cwsr_svm_sz + 2 * 1024 * 1024;
    ctx->cwsr_raw = mmap(NULL, ctx->cwsr_raw_size, PROT_READ | PROT_WRITE,
                         MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (ctx->cwsr_raw == MAP_FAILED) {
        perror("mmap CWSR");
        ctx->cwsr_raw = NULL;
        gzla_kfd_close(ctx);
        return -1;
    }
    ctx->cwsr_ptr = (void *)(((uintptr_t)ctx->cwsr_raw + 2 * 1024 * 1024 - 1) & ~(2 * 1024 * 1024ULL - 1));
    const struct kfd_ioctl_svm_attribute attrs[] = {
        { KFD_IOCTL_SVM_ATTR_PREFETCH_LOC, ctx->topo.gpu_id },
        { KFD_IOCTL_SVM_ATTR_PREFERRED_LOC, 0 },
        { KFD_IOCTL_SVM_ATTR_CLR_FLAGS, 0xffffffaeu },
        { KFD_IOCTL_SVM_ATTR_SET_FLAGS, 81u },
        { KFD_IOCTL_SVM_ATTR_ACCESS, ctx->topo.gpu_id },
        { KFD_IOCTL_SVM_ATTR_GRANULARITY, 255u }
    };
    struct kfd_ioctl_svm_args sv = {
        .start_addr = (uintptr_t)ctx->cwsr_ptr, .size = cwsr_svm_sz,
        .op = KFD_IOCTL_SVM_OP_SET_ATTR, .nattr = sizeof(attrs) / sizeof(attrs[0])
    };
    _Alignas(struct kfd_ioctl_svm_args) unsigned char request[sizeof(sv) + sizeof(attrs)];
    memcpy(request, &sv, sizeof(sv));
    memcpy(request + offsetof(struct kfd_ioctl_svm_args, attrs), attrs, sizeof(attrs));
    unsigned long svm_ioc = _IOWR(AMDKFD_IOCTL_BASE, 0x20, char[sizeof(request)]);
    if (ioctl(ctx->kfd_fd, svm_ioc, request) < 0) {
        perror("AMDKFD_IOC_SVM (CWSR)");
        gzla_kfd_close(ctx);
        return -1;
    }

    struct kfd_ioctl_create_queue_args cq;
    memset(&cq, 0, sizeof(cq));
    cq.ring_base_address        = ctx->ring_buf.gpu_va;
    cq.write_pointer_address    = (uint64_t)(uintptr_t)ctx->wptr;
    cq.read_pointer_address     = (uint64_t)(uintptr_t)ctx->rptr;
    cq.ring_size                = ctx->ring_size;
    cq.gpu_id                   = ctx->topo.gpu_id;
    cq.queue_type               = KFD_IOC_QUEUE_TYPE_COMPUTE_AQL;
    cq.queue_percentage         = KFD_MAX_QUEUE_PERCENTAGE;
    cq.queue_priority           = 7;
    cq.eop_buffer_address       = ctx->eop_buf.gpu_va;
    cq.eop_buffer_size          = ctx->eop_buf.size;
    cq.ctx_save_restore_address = (uint64_t)(uintptr_t)ctx->cwsr_ptr;
    cq.ctx_save_restore_size    = cwsr_size;
    cq.ctl_stack_size           = ctl_stack_size;

    atomic_thread_fence(memory_order_seq_cst);
    if (ioctl(ctx->kfd_fd, AMDKFD_IOC_CREATE_QUEUE, &cq) < 0) {
        perror("AMDKFD_IOC_CREATE_QUEUE");
        gzla_kfd_close(ctx);
        return -1;
    }
    ctx->queue_id      = cq.queue_id;
    q->id = cq.queue_id;
    gzla_kfd_mark_cpu_write(ctx);
    ctx->queue_created = true;

    /* Map the hardware MMIO doorbell page directly from /dev/kfd */
    size_t page_sz = (size_t)sysconf(_SC_PAGESIZE);
    ctx->doorbell_map_size = page_sz * 2;
    uint64_t slice_mask = ctx->doorbell_map_size - 1;
    uint64_t db_page_off = cq.doorbell_offset & ~slice_mask;
    uint64_t db_in_page  = cq.doorbell_offset & slice_mask;
    if (db_in_page % sizeof(uint64_t)) {
        gzla_kfd_close(ctx);
        return -EINVAL;
    }
    ctx->doorbell_map = mmap(NULL, ctx->doorbell_map_size, PROT_READ | PROT_WRITE,
                             MAP_SHARED, ctx->kfd_fd, (off_t)db_page_off);
    if (ctx->doorbell_map == MAP_FAILED) {
        perror("mmap /dev/kfd doorbell");
        ctx->doorbell_map = NULL;
        gzla_kfd_close(ctx);
        return -1;
    }
    ctx->doorbell = (volatile uint64_t *)((uint8_t *)ctx->doorbell_map + db_in_page);
    ctx->write_idx = 0;
    return 0;
}

int gzla_kfd_fault(gzla_kfd_t *ctx, int err) {
    if (!ctx->faulted) {
        ctx->faulted = true;
        ctx->last_error = err;
        fprintf(stderr, "[kfd] queue disabled at packet %llu: %s\n",
                (unsigned long long)ctx->write_idx, strerror(-err));
    }
    return ctx->last_error;
}

enum { FAULT_POLL_US = 20000 };

static int check_exceptions(gzla_kfd_t *ctx) {
    if (!ctx->exception_count) return 0;
    struct kfd_event_data events[sizeof(ctx->exception_ids) / sizeof(ctx->exception_ids[0])] = {0};
    for (uint32_t i = 0; i < ctx->exception_count; ++i)
        events[i].event_id = ctx->exception_ids[i];
    struct kfd_ioctl_wait_events_args wait = {
        .events_ptr = (uintptr_t)events, .num_events = ctx->exception_count,
        .wait_for_all = 0, .timeout = 0
    };
    int rc;
    do {
        rc = ioctl(ctx->kfd_fd, AMDKFD_IOC_WAIT_EVENTS, &wait);
    } while (rc < 0 && errno == EINTR);
    if (rc >= 0 && wait.wait_result == KFD_IOC_WAIT_RESULT_TIMEOUT) return 0;
    ctx->hw_exception = true;
    fprintf(stderr, "[kfd] GPU memory/hardware exception or failed event poll (rc=%d result=%u)\n",
            rc, wait.wait_result);
    return gzla_kfd_fault(ctx, -EIO);
}

static uint32_t device_faults(gzla_kfd_t *ctx) {
    uint32_t flags = ctx->fault_flag ? __atomic_load_n(ctx->fault_flag, __ATOMIC_ACQUIRE) : 0;
    if ((flags & 2u) && !ctx->trap_fault) {
        ctx->trap_fault = true;
        fprintf(stderr, "[kfd] GPU wave trapped\n");
        gzla_kfd_fault(ctx, -EIO);
    }
    return flags;
}

static int check_faults(gzla_kfd_t *ctx) {
    int rc = check_exceptions(ctx);
    uint32_t flags = device_faults(ctx);
    if (flags & 1u) fprintf(stderr, "[kfd] nonfinite GPU result\n");
    return flags ? gzla_kfd_fault(ctx, -EIO) : rc;
}

/* A timeout prevents further submissions. Keep the queue, signal and all
 * referenced buffers alive while a slow dispatch is still completing. */
static void quiesce(gzla_kfd_t *ctx) {
    device_faults(ctx);
    if (ctx->trap_fault || ctx->hw_exception || (!ctx->pending && ctx->completed_idx == ctx->write_idx)) return;
    const uint64_t grace = (uint64_t)(bounded_env("GZLA_QUEUE_GRACE_S", 600, true) * 1e6);
    if (!grace) return;
    uint64_t start = now_us(), next_log = 0;
    if (!ctx->pending && ctx->doorbell && ctx->write_idx) {
        /* A submission failure may have left a partial batch unannounced. */
        atomic_thread_fence(memory_order_seq_cst);
        *ctx->doorbell = ctx->write_idx - 1;
    }
    for (;;) {
        check_exceptions(ctx);
        device_faults(ctx);
        if (ctx->trap_fault || ctx->hw_exception) return;
        if (ctx->pending) {
            if (!__atomic_load_n(&ctx->pending->value, __ATOMIC_ACQUIRE)) {
                ctx->pending = NULL;
                ctx->completed_idx = ctx->write_idx;
                return;
            }
        } else if (ctx->rptr && __atomic_load_n(ctx->rptr, __ATOMIC_ACQUIRE) == ctx->write_idx) {
            /* Fetch alone is not completion. Only DESTROY_QUEUE permits unmapping. */
            return;
        }
        uint64_t elapsed = now_us() - start;
        if (elapsed >= grace) {
            fprintf(stderr, "[kfd] queue still busy after %.3fs, requesting destruction\n", elapsed / 1e6);
            return;
        }
        if (elapsed >= next_log) {
            fprintf(stderr, "[kfd] waiting for %s before teardown (%.1f/%.1fs)\n",
                    ctx->pending ? "signal" : "rptr", elapsed / 1e6, grace / 1e6);
            next_log = elapsed + 10000000;
        }
        uint64_t delay = grace - elapsed;
        /* An operator interrupt ends the grace period. Still destroy the
         * queue before releasing any mapping. */
        if (usleep(delay < FAULT_POLL_US ? (useconds_t)delay : FAULT_POLL_US) < 0) return;
    }
}

int gzla_kfd_destroy_queue(gzla_kfd_t *ctx) {
    if (!ctx->queue_created) return 0;
    quiesce(ctx);
    struct kfd_ioctl_destroy_queue_args dq = { .queue_id = ctx->queue_id };
    int rc;
    do {
        rc = ioctl(ctx->kfd_fd, AMDKFD_IOC_DESTROY_QUEUE, &dq);
    } while (rc < 0 && errno == EINTR);
    if (rc < 0) {
        int err = -errno;
        perror("AMDKFD_IOC_DESTROY_QUEUE (retaining GPU mappings until exit)");
        return gzla_kfd_fault(ctx, err);
    }
    ctx->queue_created = false;
    ctx->queue_id = 0;
    ctx->pending = NULL;
    return 0;
}

void gzla_kfd_close(gzla_kfd_t *ctx) {
    if (!ctx || gzla_kfd_destroy_queue(ctx) != 0) return;
    if (ctx->doorbell_map) {
        munmap(ctx->doorbell_map, ctx->doorbell_map_size);
        ctx->doorbell_map = NULL;
    }
    if (ctx->cwsr_raw) {
        munmap(ctx->cwsr_raw, ctx->cwsr_raw_size);
        ctx->cwsr_raw = NULL;
        ctx->cwsr_ptr = NULL;
    }
    if (ctx->kfd_fd >= 0) {
        while (ctx->exception_count) {
            struct kfd_ioctl_destroy_event_args ev = {
                .event_id = ctx->exception_ids[--ctx->exception_count]
            };
            if (ioctl(ctx->kfd_fd, AMDKFD_IOC_DESTROY_EVENT, &ev) < 0)
                perror("AMDKFD_IOC_DESTROY_EVENT");
        }
        gzla_kfd_free(ctx, &ctx->trap_buf);
        gzla_kfd_free(ctx, &ctx->eop_buf);
        gzla_kfd_free(ctx, &ctx->kernarg_buf);
        gzla_kfd_free(ctx, &ctx->ctrl_buf);
        gzla_kfd_free(ctx, &ctx->ring_buf);
        close(ctx->kfd_fd);
        ctx->kfd_fd = -1;
    }
    if (ctx->drm_fd >= 0) {
        close(ctx->drm_fd);
        ctx->drm_fd = -1;
    }
}

int gzla_kfd_dispatch_ex(gzla_kfd_t *ctx,
                         const gzla_kernel_t *k,
                         uint32_t grid_x, uint32_t grid_y, uint32_t grid_z,
                         uint16_t wg_x,   uint16_t wg_y,   uint16_t wg_z,
                         const void *kernargs, size_t kernargs_size,
                         bool barrier, bool ring_doorbell,
                         gzla_amd_signal_t *sig) {
    if (ctx->faulted) return ctx->last_error;
    if (!k || !k->kernel_object || k->private_segment_size || k->group_segment_size > 65536u ||
        /* Host pointer fields have 8-byte alignment. LLVM omits struct tail
         * padding from the descriptor (0 or 4 bytes across our dispatches). */
        (kernargs_size != k->kernarg_size &&
         (k->kernarg_size % 8 != 4 || kernargs_size != (size_t)k->kernarg_size + 4)) ||
        kernargs_size > 256u || (kernargs_size && !kernargs) ||
        !ctx->queue_created || ctx->pending || (sig && !barrier) ||
        ctx->ring_slots < 2 || (ctx->ring_slots & (ctx->ring_slots - 1)) ||
        (size_t)ctx->ring_slots * 256u > ctx->kernarg_cap ||
        !grid_x || !grid_y || !grid_z || !wg_x || !wg_y || !wg_z)
        return gzla_kfd_fault(ctx, -EINVAL);

    uint64_t idx = ctx->write_idx;
    if (idx == ctx->completed_idx) ctx->window_start_us = now_us();
    /* CP fetch isn't completion. Never recycle kernargs before a barrier drain. */
    if (idx == UINT64_MAX || idx - ctx->completed_idx >= ctx->ring_slots)
        return gzla_kfd_fault(ctx, -EIO);
    uint64_t r = atomic_load_explicit((_Atomic uint64_t *)ctx->rptr, memory_order_acquire);
    if (r > idx || r < ctx->last_read) return gzla_kfd_fault(ctx, -EIO);
    if (idx - r >= ctx->ring_slots - 1u) {
        uint64_t t0 = now_us();
        uint64_t limit = ctx->window_timeout_us ? ctx->window_timeout_us :
                         gzla_kfd_deadline_us(30000000, 0, 0);
        if (idx > 0) {
            atomic_thread_fence(memory_order_seq_cst);
            *ctx->doorbell = idx - 1;
        }
        uint64_t next_poll = FAULT_POLL_US;
        while (idx - r >= ctx->ring_slots - 1u) {
            uint64_t prev = r;
            r = atomic_load_explicit((_Atomic uint64_t *)ctx->rptr, memory_order_acquire);
            if (r > idx || r < prev) return gzla_kfd_fault(ctx, -EIO);
            uint64_t elapsed = now_us() - t0;
            if (elapsed >= next_poll) {
                if (check_faults(ctx)) return ctx->last_error;
                next_poll = elapsed + FAULT_POLL_US;
            }
            if (elapsed > limit) {
                fprintf(stderr, "[kfd] AQL ring full timeout: write_idx=%llu wptr=%llu rptr=%llu slots=%u\n",
                        (unsigned long long)idx,
                        (unsigned long long)atomic_load_explicit((_Atomic uint64_t *)ctx->wptr, memory_order_acquire),
                        (unsigned long long)r,
                        ctx->ring_slots);
                return gzla_kfd_fault(ctx, -ETIMEDOUT);
            }
#if defined(__x86_64__)
            __builtin_ia32_pause();
#endif
        }
    }
    ctx->last_read = r;
    uint32_t slot = (uint32_t)(idx & (ctx->ring_slots - 1));
    /* Rotate kernarg slice per slot (256 B stride, 1:1 with AQL ring) */
    size_t ka_off = (size_t)slot * 256u;
    void *ka_dst = (uint8_t *)ctx->kernarg_base + ka_off;
    if (kernargs && kernargs_size > 0) {
        memcpy(ka_dst, kernargs, k->kernarg_size);
    }

    if (sig) {
        ctx->pending = sig;
        sig->kind = 1; /* AMD_SIGNAL_KIND_USER */
        atomic_store_explicit((_Atomic int64_t *)&sig->value, 1, memory_order_release);
    }

    gzla_aql_dispatch_pkt_t *ring = (gzla_aql_dispatch_pkt_t *)ctx->ring_buf.ptr;
    gzla_aql_dispatch_pkt_t *pkt  = &ring[slot];
    /* Invalidate header before rewriting a reused slot so CP never sees a torn packet */
    atomic_store_explicit(&pkt->header_setup, GZLA_HSA_PKT_TYPE_INVALID, memory_order_seq_cst);

    uint16_t dims = 1;
    if (grid_z > 1 || wg_z > 1) dims = 3;
    else if (grid_y > 1 || wg_y > 1) dims = 2;

    pkt->workgroup_size_x     = wg_x;
    pkt->workgroup_size_y     = wg_y;
    pkt->workgroup_size_z     = wg_z;
    pkt->reserved0            = 0;
    pkt->grid_size_x          = grid_x;
    pkt->grid_size_y          = grid_y;
    pkt->grid_size_z          = grid_z;
    pkt->private_segment_size = k->private_segment_size;
    pkt->group_segment_size   = k->group_segment_size;
    pkt->kernel_object        = k->kernel_object;
    pkt->kernarg_address      = (uint64_t)(uintptr_t)ka_dst;
    pkt->reserved2            = 0;
    pkt->completion_signal    = sig ? (uint64_t)(uintptr_t)sig : 0;

    /* ring_buf, ctrl_buf and kernarg_buf are UNCACHED (WC on x86-64). C11 release
     * stores emit no sfence on x86-64, so explicitly fence WC buffers before
     * publishing header_setup and again before advancing wptr. */
    gzla_kfd_wc_fence();

    /* Publish header LAST so CP never observes a torn packet body or kernarg slice.
     * Use AGENT scope for GPU->GPU pipelined ops (keeps activations hot in L2/MALL)
     * and SYSTEM scope when signaling completion back to the host CPU. */
    uint16_t scope = sig ? GZLA_HSA_FENCE_SCOPE_SYSTEM : GZLA_HSA_FENCE_SCOPE_AGENT;
    uint16_t hdr = gzla_aql_header(GZLA_HSA_PKT_TYPE_KERNEL_DISPATCH, barrier,
                                   ctx->need_sys_acq ? GZLA_HSA_FENCE_SCOPE_SYSTEM : scope, scope);
    atomic_store_explicit(&pkt->header_setup, hdr | ((uint32_t)dims << 16), memory_order_release);
    gzla_kfd_wc_fence();
    ctx->need_sys_acq = false;
    ctx->write_idx = idx + 1;

    /* Advance write pointer; ring MMIO doorbell on batch boundaries or signal */
    atomic_store_explicit((_Atomic uint64_t *)ctx->wptr, idx + 1, memory_order_release);
    if (ring_doorbell || sig || ((idx & 31u) == 31u)) {
        atomic_thread_fence(memory_order_seq_cst);
        *ctx->doorbell = idx;
    }
    return 0;
}

int gzla_kfd_dispatch_async(gzla_kfd_t *ctx,
                            const gzla_kernel_t *k,
                            uint32_t grid_x, uint32_t grid_y, uint32_t grid_z,
                            uint16_t wg_x,   uint16_t wg_y,   uint16_t wg_z,
                            const void *kernargs, size_t kernargs_size,
                            gzla_amd_signal_t *sig) {
    return gzla_kfd_dispatch_ex(ctx, k,
                                grid_x, grid_y, grid_z, wg_x, wg_y, wg_z,
                                kernargs, kernargs_size, true, false, sig);
}

int gzla_kfd_wait_signal(gzla_kfd_t *ctx, gzla_amd_signal_t *sig, uint64_t timeout_us) {
    if (ctx->faulted) return ctx->last_error;
    if (!sig || sig != ctx->pending) return gzla_kfd_fault(ctx, -EINVAL);
    uint64_t t0 = ctx->window_start_us ? ctx->window_start_us : now_us();
    uint64_t next_poll = FAULT_POLL_US;
    bool timeout = false;
    while (atomic_load_explicit((_Atomic int64_t *)&sig->value, memory_order_acquire) != 0) {
        uint64_t elapsed = now_us() - t0;
        if (elapsed >= next_poll) {
            if (check_faults(ctx)) {
                ctx->window_elapsed_us = elapsed;
                return ctx->last_error;
            }
            next_poll = elapsed + FAULT_POLL_US;
        }
        if (timeout_us > 0 && elapsed > timeout_us) {
            timeout = true;
            break;
        }
#if defined(__x86_64__)
        __builtin_ia32_pause();
#endif
    }
    ctx->window_elapsed_us = now_us() - t0;
    if ((ctx->window_tokens && !ctx->internal_sync) || timeout) {
        fprintf(stderr, "[kfd] T=%u ctx_end=%u packets=%llu window=%.3fms deadline=%.3fms%s\n",
                ctx->window_tokens, ctx->window_ctx_end,
                (unsigned long long)(ctx->write_idx - ctx->completed_idx),
                ctx->window_elapsed_us / 1e3, timeout_us / 1e3, timeout ? " timeout" : "");
    }
    if (timeout) {
        if (check_faults(ctx)) return ctx->last_error;
        return gzla_kfd_fault(ctx, -ETIMEDOUT);
    }
    ctx->completed_idx = ctx->write_idx;
    ctx->pending = NULL;
    gzla_kfd_mark_cpu_write(ctx); /* host regains ownership between batches */
    return check_faults(ctx);
}

int gzla_kfd_dispatch_sync(gzla_kfd_t *ctx,
                           const gzla_kernel_t *k,
                           uint32_t grid_x, uint32_t grid_y, uint32_t grid_z,
                           uint16_t wg_x,   uint16_t wg_y,   uint16_t wg_z,
                           const void *kernargs, size_t kernargs_size,
                           uint64_t timeout_us) {
    if (gzla_kfd_dispatch_async(ctx, k,
                                grid_x, grid_y, grid_z, wg_x, wg_y, wg_z,
                                kernargs, kernargs_size, ctx->signal) != 0) {
        return ctx->last_error;
    }
    return gzla_kfd_wait_signal(ctx, ctx->signal, timeout_us);
}
