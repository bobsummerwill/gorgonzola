#include "arch.h"
#include <stdio.h>

static const gzla_arch_profile_t PROFILE_STRIX_395 = {
    .id                 = GZLA_ARCH_STRIX_395,
    .name               = "Ryzen AI Max+ 395 (Radeon 8060S)",
    .codename           = "Strix Halo",
    .llvm_mcpu          = "gfx1151",
    .gfx_target_version = 110501,
    .cu_count           = 40,
    .simd_count         = 80,
    .wave_size          = 32,
    .lds_kb_per_wgp     = 64,
    .mall_mb            = 32,
    .peak_bw_gb_s       = 256.0,
    .practical_bw_gb_s  = 215.0,
    .has_wmma_bf16      = true,
    .has_wmma_fp8       = false,
};

/*
 * Gorgon Halo (Ryzen AI Max+ 495) compile-time profile.
 * Maintains wave32 + MALL + UMA /dev/kfd AQL compatibility with Strix Halo
 * while raising bandwidth / clock / ISA headroom targets.
 */
static const gzla_arch_profile_t PROFILE_GORGON_495 = {
    .id                 = GZLA_ARCH_GORGON_495,
    .name               = "Ryzen AI Max+ 495",
    .codename           = "Gorgon Halo",
    .llvm_mcpu          = "gfx1151", /* Updated to gfx115x once upstream LLVM tags Gorgon */
    .gfx_target_version = 110502,
    .cu_count           = 40,
    .simd_count         = 80,
    .wave_size          = 32,
    .lds_kb_per_wgp     = 64,
    .mall_mb            = 32,
    .peak_bw_gb_s       = 273.0,
    .practical_bw_gb_s  = 235.0,
    .has_wmma_bf16      = true,
    .has_wmma_fp8       = false,
};

const gzla_arch_profile_t *gzla_arch_by_id(gzla_arch_id_t id) {
    switch (id) {
        case GZLA_ARCH_STRIX_395:  return &PROFILE_STRIX_395;
        case GZLA_ARCH_GORGON_495: return &PROFILE_GORGON_495;
        default:                   return &PROFILE_STRIX_395;
    }
}

const gzla_arch_profile_t *gzla_arch_default_profile(void) {
#if GORGONZOLA_TARGET == 495
    return &PROFILE_GORGON_495;
#else
    return &PROFILE_STRIX_395;
#endif
}

const gzla_arch_profile_t *gzla_arch_from_gfx_version(uint32_t gfx_target_version) {
    if (gfx_target_version == 110501) return &PROFILE_STRIX_395;
    if (gfx_target_version >= 110502 && gfx_target_version < 120000) return &PROFILE_GORGON_495;
    return gzla_arch_default_profile();
}

void gzla_arch_print_profile(const gzla_arch_profile_t *p) {
    printf("  Target profile : %s [%s / %s]\n", p->name, p->codename, p->llvm_mcpu);
    printf("  Compute        : %u CUs (%u SIMDs), wave%u, %u KB LDS/WGP, %u MB MALL\n",
           p->cu_count, p->simd_count, p->wave_size, p->lds_kb_per_wgp, p->mall_mb);
    printf("  Bandwidth      : %.1f GB/s peak (%.1f GB/s practical roofline)\n",
           p->peak_bw_gb_s, p->practical_bw_gb_s);
    printf("  WMMA           : BF16=%s  FP8=%s\n",
           p->has_wmma_bf16 ? "yes" : "no",
           p->has_wmma_fp8 ? "yes" : "no");
}
