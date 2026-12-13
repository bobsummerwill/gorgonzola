#include "hsaco.h"
#include <elf.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef EM_AMDGPU
#define EM_AMDGPU 224
#endif

int gzla_hsaco_find_kd_offset(const uint8_t *elf, size_t elf_size,
                              const char *kernel_name,
                              uint64_t *vaddr_out,
                              uint32_t *group_seg_out,
                              uint32_t *priv_seg_out) {
    if (elf_size < sizeof(Elf64_Ehdr)) return -1;
    const Elf64_Ehdr *eh = (const Elf64_Ehdr *)elf;
    if (memcmp(eh->e_ident, ELFMAG, SELFMAG) != 0 || eh->e_machine != EM_AMDGPU) {
        return -2;
    }
    if (eh->e_shoff == 0 || eh->e_shoff + (size_t)eh->e_shnum * eh->e_shentsize > elf_size) {
        return -3;
    }

    char kd_name[256];
    snprintf(kd_name, sizeof(kd_name), "%s.kd", kernel_name);

    const Elf64_Shdr *shdrs = (const Elf64_Shdr *)(elf + eh->e_shoff);
    for (uint16_t i = 0; i < eh->e_shnum; i++) {
        if (shdrs[i].sh_type != SHT_SYMTAB && shdrs[i].sh_type != SHT_DYNSYM) continue;
        if (shdrs[i].sh_link >= eh->e_shnum) continue;
        const Elf64_Shdr *str_sh = &shdrs[shdrs[i].sh_link];
        if (shdrs[i].sh_offset + shdrs[i].sh_size > elf_size) continue;
        if (str_sh->sh_offset + str_sh->sh_size > elf_size) continue;

        const char *strtab = (const char *)(elf + str_sh->sh_offset);
        const Elf64_Sym *syms = (const Elf64_Sym *)(elf + shdrs[i].sh_offset);
        size_t nsyms = shdrs[i].sh_size / sizeof(Elf64_Sym);
        for (size_t s = 0; s < nsyms; s++) {
            if (syms[s].st_name >= str_sh->sh_size) continue;
            const char *nm = strtab + syms[s].st_name;
            if (strcmp(nm, kd_name) == 0) {
                uint64_t vaddr = syms[s].st_value;
                if (vaddr_out) *vaddr_out = vaddr;
                /* Locate file offset of the 64-byte kernel descriptor via PT_LOAD */
                const Elf64_Phdr *phdrs = (const Elf64_Phdr *)(elf + eh->e_phoff);
                for (uint16_t p = 0; p < eh->e_phnum; p++) {
                    if (phdrs[p].p_type != PT_LOAD) continue;
                    if (vaddr >= phdrs[p].p_vaddr && vaddr + 16 <= phdrs[p].p_vaddr + phdrs[p].p_filesz) {
                        size_t foff = (size_t)(phdrs[p].p_offset + (vaddr - phdrs[p].p_vaddr));
                        if (foff + 16 <= elf_size) {
                            uint32_t gseg = 0, pseg = 0;
                            memcpy(&gseg, elf + foff + 0, 4);
                            memcpy(&pseg, elf + foff + 4, 4);
                            if (group_seg_out) *group_seg_out = gseg;
                            if (priv_seg_out)  *priv_seg_out  = pseg;
                        }
                        return 0;
                    }
                }
                return 0;
            }
        }
    }
    return -4;
}

int gzla_hsaco_load(gzla_kfd_t *kfd, const char *path, gzla_hsaco_t *out) {
    memset(out, 0, sizeof(*out));
    FILE *f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "[hsaco] Cannot open %s\n", path);
        return -1;
    }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (sz <= (long)sizeof(Elf64_Ehdr)) { fclose(f); return -1; }

    uint8_t *elf = (uint8_t *)malloc((size_t)sz);
    if (!elf) { fclose(f); return -1; }
    if (fread(elf, 1, (size_t)sz, f) != (size_t)sz) { free(elf); fclose(f); return -1; }
    fclose(f);

    const Elf64_Ehdr *eh = (const Elf64_Ehdr *)elf;
    if (memcmp(eh->e_ident, ELFMAG, SELFMAG) != 0 || eh->e_machine != EM_AMDGPU) {
        fprintf(stderr, "[hsaco] %s is not an AMDGPU ELF64\n", path);
        free(elf);
        return -2;
    }

    const Elf64_Phdr *phdrs = (const Elf64_Phdr *)(elf + eh->e_phoff);
    uint64_t min_va = UINT64_MAX, max_va = 0;
    for (uint16_t p = 0; p < eh->e_phnum; p++) {
        if (phdrs[p].p_type != PT_LOAD || phdrs[p].p_memsz == 0) continue;
        if (phdrs[p].p_vaddr < min_va) min_va = phdrs[p].p_vaddr;
        if (phdrs[p].p_vaddr + phdrs[p].p_memsz > max_va) max_va = phdrs[p].p_vaddr + phdrs[p].p_memsz;
    }
    if (min_va == UINT64_MAX || max_va <= min_va) {
        free(elf);
        return -3;
    }

    /* Add a 4 KB trailing guard page so GFX11 SQC instruction prefetch past the last
     * kernel in .text never faults on an unmapped page. */
    size_t span = (size_t)(max_va - min_va) + 4096u;
    if (gzla_kfd_alloc(kfd, span, true, false, &out->code_buf) != 0) {
        free(elf);
        return -4;
    }
    memset(out->code_buf.ptr, 0, out->code_buf.size);
    for (uint16_t p = 0; p < eh->e_phnum; p++) {
        if (phdrs[p].p_type != PT_LOAD || phdrs[p].p_filesz == 0) continue;
        uint64_t off = phdrs[p].p_vaddr - min_va;
        memcpy((uint8_t *)out->code_buf.ptr + off, elf + phdrs[p].p_offset, phdrs[p].p_filesz);
    }
    /* Flush non-coherent GTT code_buf from CPU L1/L2/L3 to DRAM so GPU CPF/SQC never
     * reads stale/zero kernel descriptors or shader instructions. */
    gzla_kfd_flush_cpu_cache(out->code_buf.ptr, out->code_buf.size);

    out->min_vaddr = min_va;
    out->elf_copy  = elf;
    out->elf_size  = (size_t)sz;
    return 0;
}

int gzla_hsaco_get_kernel(const gzla_hsaco_t *mod, const char *kernel_name,
                          gzla_kernel_t *out) {
    memset(out, 0, sizeof(*out));
    uint64_t vaddr = 0;
    uint32_t gseg = 0, pseg = 0;
    int rc = gzla_hsaco_find_kd_offset(mod->elf_copy, mod->elf_size, kernel_name,
                                       &vaddr, &gseg, &pseg);
    if (rc != 0) return rc;
    out->kernel_object        = mod->code_buf.gpu_va + (vaddr - mod->min_vaddr);
    out->group_segment_size   = gseg;
    out->private_segment_size = pseg;
    return 0;
}

void gzla_hsaco_unload(gzla_kfd_t *kfd, gzla_hsaco_t *mod) {
    if (!mod) return;
    gzla_kfd_free(kfd, &mod->code_buf);
    free(mod->elf_copy);
    memset(mod, 0, sizeof(*mod));
}
