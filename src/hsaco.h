#ifndef GORGONZOLA_HSACO_H
#define GORGONZOLA_HSACO_H

#include <stdint.h>
#include <stddef.h>
#include "kfd.h"

/*
 * Raw AMDGPU ELF (HSACO) loader.
 * Parses PT_LOAD segments and <kernel>.kd descriptors without ROCr/COMGR.
 */

typedef struct {
    uint64_t kernel_object;          /* GPU VA of the 64-byte kernel_descriptor_t */
    uint32_t group_segment_size;     /* Static LDS bytes from descriptor[0] */
    uint32_t private_segment_size;   /* Static scratch bytes from descriptor[4] */
    uint32_t kernarg_size;
} gzla_kernel_t;

typedef struct {
    gzla_kfd_buf_t code_buf;
    uint64_t       min_vaddr;
    uint8_t       *elf_copy;
    size_t         elf_size;
} gzla_hsaco_t;

/* Parse ELF header/symbols from memory (works offline for unit tests too) */
int gzla_hsaco_find_kd_offset(const uint8_t *elf, size_t elf_size,
                              const char *kernel_name,
                              uint64_t *vaddr_out,
                              uint32_t *group_seg_out,
                              uint32_t *priv_seg_out);

/* Load a .hsaco file into executable GPU memory on KFD */
int  gzla_hsaco_load(gzla_kfd_t *kfd, const char *path, gzla_hsaco_t *out);
int  gzla_hsaco_get_kernel(const gzla_hsaco_t *mod, const char *kernel_name,
                           gzla_kernel_t *out);
void gzla_hsaco_unload(gzla_kfd_t *kfd, gzla_hsaco_t *mod);

#endif /* GORGONZOLA_HSACO_H */
