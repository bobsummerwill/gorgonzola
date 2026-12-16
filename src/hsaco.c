#include "hsaco.h"
#include "abi_hash.h"
#include "kernel_abi_manifest.h"
#include <elf.h>
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef EM_AMDGPU
#define EM_AMDGPU 224
#endif

static bool within(uint64_t off, uint64_t len, uint64_t size) {
    return off <= size && len <= size - off;
}

/* Only linked, self-contained gfx1151 HSA code objects (v4 through v6). */
static bool valid_elf(const uint8_t *elf, size_t size) {
    if (!elf || size < sizeof(Elf64_Ehdr) || (uintptr_t)elf % _Alignof(Elf64_Ehdr)) return false;
    const Elf64_Ehdr *e = (const Elf64_Ehdr *)elf;
    if (memcmp(e->e_ident, ELFMAG, SELFMAG) || e->e_machine != EM_AMDGPU ||
        e->e_type != ET_DYN || e->e_ident[EI_CLASS] != ELFCLASS64 ||
        e->e_ident[EI_DATA] != ELFDATA2LSB || e->e_ident[EI_OSABI] != 64 ||
        e->e_ident[EI_ABIVERSION] < 2 || e->e_ident[EI_ABIVERSION] > 4 ||
        (e->e_flags & 0xff) != 0x4a || e->e_ehsize != sizeof(*e) ||
        !e->e_phnum || e->e_phentsize != sizeof(Elf64_Phdr) ||
        !e->e_shnum || e->e_shentsize != sizeof(Elf64_Shdr) ||
        e->e_phoff < sizeof(*e) || e->e_phoff % _Alignof(Elf64_Phdr) ||
        e->e_shoff < sizeof(*e) || e->e_shoff % _Alignof(Elf64_Shdr) ||
        !within(e->e_phoff, (size_t)e->e_phnum * sizeof(Elf64_Phdr), size) ||
        !within(e->e_shoff, (size_t)e->e_shnum * sizeof(Elf64_Shdr), size)) return false;
    const Elf64_Phdr *ph = (const Elf64_Phdr *)(elf + e->e_phoff);
    uint64_t end = 0;
    for (unsigned i = 0; i < e->e_phnum; ++i) {
        const Elf64_Phdr *p = &ph[i];
        if (!within(p->p_offset, p->p_filesz, size)) return false;
        if (p->p_type != PT_LOAD) continue;
        if (p->p_filesz > p->p_memsz || p->p_vaddr < end ||
            !within(p->p_vaddr, p->p_memsz, UINT64_MAX)) return false;
        end = p->p_vaddr + p->p_memsz;
    }
    const Elf64_Shdr *sh = (const Elf64_Shdr *)(elf + e->e_shoff);
    for (unsigned i = 0; i < e->e_shnum; ++i) {
        const Elf64_Shdr *h = &sh[i];
        if (h->sh_type != SHT_NOBITS && !within(h->sh_offset, h->sh_size, size)) return false;
        if ((h->sh_type == SHT_REL || h->sh_type == SHT_RELA) && h->sh_size) return false;
        if (h->sh_type != SHT_SYMTAB && h->sh_type != SHT_DYNSYM) continue;
        if (h->sh_link >= e->e_shnum || sh[h->sh_link].sh_type != SHT_STRTAB ||
            h->sh_offset % _Alignof(Elf64_Sym) || h->sh_entsize != sizeof(Elf64_Sym) ||
            h->sh_size % sizeof(Elf64_Sym)) return false;
        const Elf64_Shdr *str = &sh[h->sh_link];
        if (!within(str->sh_offset, str->sh_size, size) || !str->sh_size ||
            elf[str->sh_offset + str->sh_size - 1] != 0) return false;
        const Elf64_Sym *sym = (const Elf64_Sym *)(elf + h->sh_offset);
        for (size_t j = 0; j < h->sh_size / sizeof(*sym); ++j)
            if (sym[j].st_name >= str->sh_size) return false;
    }
    return true;
}

static const uint8_t *file_backed(const uint8_t *elf, uint64_t va, size_t len, unsigned flags) {
    const Elf64_Ehdr *e = (const Elf64_Ehdr *)elf;
    const Elf64_Phdr *ph = (const Elf64_Phdr *)(elf + e->e_phoff);
    for (unsigned i = 0; i < e->e_phnum; ++i) {
        const Elf64_Phdr *p = &ph[i];
        if (p->p_type == PT_LOAD && (p->p_flags & flags) == flags && va >= p->p_vaddr &&
            within(va - p->p_vaddr, len, p->p_filesz))
            return elf + p->p_offset + (va - p->p_vaddr);
    }
    return NULL;
}

int gzla_hsaco_find_kd_offset(const uint8_t *elf, size_t elf_size,
                              const char *kernel_name,
                              uint64_t *vaddr_out,
                              uint32_t *group_seg_out,
                              uint32_t *priv_seg_out,
                              uint32_t *kernarg_size_out) {
    if (!valid_elf(elf, elf_size)) return -2;
    const Elf64_Ehdr *eh = (const Elf64_Ehdr *)elf;
    char kd_name[256];
    if (!kernel_name || strlen(kernel_name) > sizeof(kd_name) - 4) return -3;
    snprintf(kd_name, sizeof(kd_name), "%s.kd", kernel_name);
    const Elf64_Shdr *sh = (const Elf64_Shdr *)(elf + eh->e_shoff);
    const uint8_t *kd = NULL;
    uint64_t va = 0;
    for (unsigned i = 0; i < eh->e_shnum; ++i) {
        if (sh[i].sh_type != SHT_SYMTAB && sh[i].sh_type != SHT_DYNSYM) continue;
        const char *names = (const char *)elf + sh[sh[i].sh_link].sh_offset;
        const Elf64_Sym *syms = (const Elf64_Sym *)(elf + sh[i].sh_offset);
        const Elf64_Sym *desc = NULL, *fn = NULL;
        for (size_t s = 0; s < sh[i].sh_size / sizeof(*syms); ++s) {
            const char *name = names + syms[s].st_name;
            if (!strcmp(name, kd_name)) {
                if (desc) return -5;
                desc = &syms[s];
            } else if (!strcmp(name, kernel_name)) {
                if (fn) return -5;
                fn = &syms[s];
            }
        }
        if (!desc) continue;
        /* Each table defining the descriptor must bind it to the same kernel. */
        if (ELF64_ST_TYPE(desc->st_info) != STT_OBJECT || desc->st_size != 64 ||
            !desc->st_shndx || desc->st_shndx >= eh->e_shnum || desc->st_value % 64 ||
            (kd && va != desc->st_value) || !fn || ELF64_ST_TYPE(fn->st_info) != STT_FUNC ||
            !fn->st_shndx || fn->st_shndx >= eh->e_shnum || fn->st_size < 4) return -5;
        va = desc->st_value;
        kd = file_backed(elf, va, 64, PF_R);
        if (!kd) return -5;
        int64_t delta;
        uint64_t entry;
        memcpy(&delta, kd + 16, 8);
        if (__builtin_add_overflow(va, delta, &entry) || entry % 256 ||
            entry != fn->st_value || !file_backed(elf, entry, fn->st_size, PF_X)) return -5;
    }
    if (!kd) return -4;
    uint32_t group, priv, args, rsrc1, rsrc2, rsrc3;
    uint16_t props;
    memcpy(&group, kd, 4);
    memcpy(&priv, kd + 4, 4);
    memcpy(&args, kd + 8, 4);
    memcpy(&rsrc3, kd + 44, 4);
    memcpy(&rsrc1, kd + 48, 4);
    memcpy(&rsrc2, kd + 52, 4);
    memcpy(&props, kd + 56, 2);
    /* Bind all register allocations, FP modes, work-group IDs and prefetch
     * settings to the named kernel, including reserved bits. */
    const struct kernel_abi *abi = NULL;
    for (size_t i = 0; i < sizeof(kernel_abi) / sizeof(*kernel_abi); ++i)
        if (!strcmp(kernel_name, kernel_abi[i].name)) { abi = &kernel_abi[i]; break; }
    if (!abi || priv != abi->priv || group != abi->group || args != abi->args ||
        props != abi->properties || rsrc1 != abi->rsrc1 ||
        rsrc2 != abi->rsrc2 || rsrc3 != abi->rsrc3) return -6;
    if (vaddr_out) *vaddr_out = va;
    if (group_seg_out) *group_seg_out = group;
    if (priv_seg_out) *priv_seg_out = priv;
    if (kernarg_size_out) *kernarg_size_out = args;
    return 0;
}

/* valid_elf has checked the section, string and symbol tables. Check every
 * definition (including .dynsym) against readable bytes in a load segment. */
static bool matches_abi(const uint8_t *elf) {
    const Elf64_Ehdr *eh = (const Elf64_Ehdr *)elf;
    const Elf64_Shdr *sh = (const Elf64_Shdr *)(elf + eh->e_shoff);
    bool found = false;
    for (unsigned i = 0; i < eh->e_shnum; ++i) {
        if (sh[i].sh_type != SHT_SYMTAB && sh[i].sh_type != SHT_DYNSYM) continue;
        const char *names = (const char *)elf + sh[sh[i].sh_link].sh_offset;
        const Elf64_Sym *syms = (const Elf64_Sym *)(elf + sh[i].sh_offset);
        for (size_t j = 0; j < sh[i].sh_size / sizeof(*syms); ++j) {
            const Elf64_Sym *sym = &syms[j];
            if (strcmp(names + sym->st_name, "gzla_abi_hash")) continue;
            uint64_t hash;
            const uint8_t *p = file_backed(elf, sym->st_value, sizeof(hash), PF_R);
            if (!p || sym->st_size != sizeof(hash) || !sym->st_shndx ||
                sym->st_shndx >= eh->e_shnum || ELF64_ST_TYPE(sym->st_info) != STT_OBJECT)
                return false;
            memcpy(&hash, p, sizeof(hash));
            if (hash != GZLA_ABI_HASH) return false;
            found = true;
        }
    }
    return found;
}

int gzla_hsaco_read(const char *path, gzla_hsaco_t *out) {
    memset(out, 0, sizeof(*out));
    FILE *f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "[hsaco] Cannot open %s\n", path);
        return -1;
    }
    if (fseek(f, 0, SEEK_END)) { fclose(f); return -1; }
    long sz = ftell(f);
    if (fseek(f, 0, SEEK_SET)) { fclose(f); return -1; }
    if (sz <= (long)sizeof(Elf64_Ehdr)) { fclose(f); return -1; }

    uint8_t *elf = (uint8_t *)malloc((size_t)sz);
    if (!elf) { fclose(f); return -1; }
    if (fread(elf, 1, (size_t)sz, f) != (size_t)sz) { free(elf); fclose(f); return -1; }
    fclose(f);

    if (!valid_elf(elf, (size_t)sz)) {
        fprintf(stderr, "[hsaco] %s invalid or incompatible gfx1151 ELF64\n", path);
        free(elf);
        return -2;
    }

    if (!matches_abi(elf)) {
        fprintf(stderr, "[hsaco] %s missing or mismatched ABI hash (expected %016lx)\n",
                path, (unsigned long)GZLA_ABI_HASH);
        free(elf);
        return -EINVAL;
    }
    out->elf_copy = elf;
    out->elf_size = (size_t)sz;
    return 0;
}

int gzla_hsaco_load(gzla_kfd_t *kfd, const char *path, gzla_hsaco_t *out) {
    gzla_hsaco_t file;
    memset(out, 0, sizeof(*out));
    int rc = gzla_hsaco_read(path, &file);
    if (rc) return rc;
    uint8_t *elf = file.elf_copy;
    const Elf64_Ehdr *eh = (const Elf64_Ehdr *)elf;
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

    min_va &= ~4095ULL;
    const size_t guard_bytes = 16384u;
    if (max_va - min_va > SIZE_MAX - guard_bytes - 4095u) { free(elf); return -3; }

    /* Add a 16 KB s_endpgm trailing guard (> max GFX11 INST_PREF_SIZE) so SQC
     * instruction prefetch past the last kernel in .text never faults or executes zeros. */
    const size_t img_end = (size_t)(max_va - min_va);
    size_t span = img_end + guard_bytes;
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
    size_t guard_off = (img_end + 3u) & ~(size_t)3u;
    for (size_t off = guard_off; off + 4u <= out->code_buf.size; off += 4u) {
        uint32_t endpgm = 0xbfb00000u;
        memcpy((uint8_t *)out->code_buf.ptr + off, &endpgm, 4);
    }
    /* Flush non-coherent GTT code_buf from CPU L1/L2/L3 to DRAM so GPU CPF/SQC never
     * reads stale/zero kernel descriptors or shader instructions. */
    gzla_kfd_flush_cpu_cache(out->code_buf.ptr, out->code_buf.size);

    gzla_kfd_mark_cpu_write(kfd);
    out->min_vaddr = min_va;
    out->elf_copy  = elf;
    out->elf_size  = file.elf_size;
    return 0;
}

int gzla_hsaco_get_kernel(const gzla_hsaco_t *mod, const char *kernel_name,
                          gzla_kernel_t *out) {
    memset(out, 0, sizeof(*out));
    uint64_t vaddr = 0;
    uint32_t gseg = 0, pseg = 0;
    int rc = gzla_hsaco_find_kd_offset(mod->elf_copy, mod->elf_size, kernel_name,
                                       &vaddr, &gseg, &pseg, &out->kernarg_size);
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
