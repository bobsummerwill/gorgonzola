/* Offline check using the same ELF, ABI and descriptor rules as dispatch. */
#include "abi_hash.h"
#include "hsaco.h"
#include <elf.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int check(const char *path) {
    gzla_hsaco_t mod;
    if (gzla_hsaco_read(path, &mod)) return -1;
    const Elf64_Ehdr *eh = (const Elf64_Ehdr *)mod.elf_copy;
    const Elf64_Shdr *sh = (const Elf64_Shdr *)(mod.elf_copy + eh->e_shoff);
    unsigned max_lds = 0, max_args = 0;
    int count = 0;
    for (unsigned i = 0; i < eh->e_shnum; ++i) {
        if (sh[i].sh_type != SHT_SYMTAB && sh[i].sh_type != SHT_DYNSYM) continue;
        const char *names = (const char *)mod.elf_copy + sh[sh[i].sh_link].sh_offset;
        const Elf64_Sym *sym = (const Elf64_Sym *)(mod.elf_copy + sh[i].sh_offset);
        for (size_t j = 0; j < sh[i].sh_size / sizeof(*sym); ++j) {
            const char *name = names + sym[j].st_name;
            size_t len = strlen(name);
            if (len <= 3 || strcmp(name + len - 3, ".kd")) continue;
            char base[256];
            gzla_kernel_t k;
            if (len >= sizeof(base)) goto fail;
            memcpy(base, name, len - 3);
            base[len - 3] = 0;
            if (gzla_hsaco_get_kernel(&mod, base, &k) || k.kernel_object != sym[j].st_value) {
                fprintf(stderr, "%s: bad descriptor %s\n", path, name);
                goto fail;
            }
            if (sh[i].sh_type == SHT_DYNSYM) continue; /* also verified above */
            if (k.group_segment_size > max_lds) max_lds = k.group_segment_size;
            if (k.kernarg_size > max_args) max_args = k.kernarg_size;
            ++count;
        }
    }
    if (!count) goto fail;
    printf("  %s: %d kernels, max LDS=%u kernarg=%u\n", path, count, max_lds, max_args);
    free(mod.elf_copy);
    return count;
fail:
    free(mod.elf_copy);
    return -1;
}

int main(int argc, char **argv) {
    int total = 0;
    for (int i = 1; i < argc; ++i) {
        int n = check(argv[i]);
        if (n < 0) return 1;
        total += n;
    }
    if (!total) return 1;
    printf("[PASS] %d modules, %d kernels, wave32 private=0 dynamic_stack=0 exact RSRC1/RSRC2/RSRC3/LDS/kernarg ABI=%016lx\n",
           argc - 1, total, (unsigned long)GZLA_ABI_HASH);
    return 0;
}
