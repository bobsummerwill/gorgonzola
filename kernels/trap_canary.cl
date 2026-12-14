/* Diagnostic only. Dispatch exactly one wave. Mask 1 is the no-trap control.
 * If the trap is ignored, all lanes resume so lane zero overwrites the stale
 * sentinel for every mask, even when EXEC was empty on trap entry. */
GZLA_KERNEL void trap_canary(global unsigned int *out, unsigned int magic, unsigned int mask) {
    if (__builtin_amdgcn_workgroup_id_x() != 0) return;
    if (mask != 1u) {
        __asm__ volatile("s_mov_b32 exec_lo, %0\n\t"
                         "s_trap 1\n\t"
                         "s_mov_b32 exec_lo, -1" : : "s"(mask) : "memory");
    }
    if (__builtin_amdgcn_workitem_id_x() == 0) out[0] = magic;
}
