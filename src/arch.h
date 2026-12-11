#ifndef GORGONZOLA_ARCH_H
#define GORGONZOLA_ARCH_H

#include <stdint.h>
#include <stdbool.h>

/* Compile-time default target: 395 (Strix Halo, gfx1151) or 495 (Gorgon Halo) */
#ifndef GORGONZOLA_TARGET
#define GORGONZOLA_TARGET 395
#endif

typedef enum {
    GZLA_ARCH_UNKNOWN   = 0,
    GZLA_ARCH_STRIX_395 = 395,  /* AMD Ryzen AI Max+ 395 — Strix Halo (gfx1151) */
    GZLA_ARCH_GORGON_495 = 495  /* AMD Ryzen AI Max+ 495 — Gorgon Halo (gfx115x / next-gen) */
} gzla_arch_id_t;

typedef struct {
    gzla_arch_id_t id;
    const char *name;
    const char *codename;
    const char *llvm_mcpu;
    uint32_t gfx_target_version;  /* e.g. 110501 for gfx1151 */
    uint32_t cu_count;            /* 40 for 395 */
    uint32_t simd_count;          /* 80 for 395 (2 SIMDs/CU) */
    uint32_t wave_size;           /* 32 (RDNA3.5+) */
    uint32_t lds_kb_per_wgp;      /* 64 KB */
    uint32_t mall_mb;             /* 32 MB Infinity Cache (MALL) */
    double   peak_bw_gb_s;        /* Theoretical LPDDR5X peak GB/s */
    double   practical_bw_gb_s;   /* Measured stream roofline GB/s */
    bool     has_wmma_bf16;       /* v_wmma_f32_16x16x16_bf16 */
    bool     has_wmma_fp8;        /* Future Gorgon Halo / RDNA4+ */
} gzla_arch_profile_t;

const gzla_arch_profile_t *gzla_arch_default_profile(void);
const gzla_arch_profile_t *gzla_arch_from_gfx_version(uint32_t gfx_target_version);
const gzla_arch_profile_t *gzla_arch_by_id(gzla_arch_id_t id);
void gzla_arch_print_profile(const gzla_arch_profile_t *p);

#endif /* GORGONZOLA_ARCH_H */
