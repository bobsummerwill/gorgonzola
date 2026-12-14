#pragma once
#include <stdint.h>
#include <string.h>

/* gfx1151, wave32. Terminate the wave, so v0/v1 and EXEC need no restore.
 * Always supply literal halves, even when an address fits an inline constant.
 * No incoming TMA registers are assumed. See tests/trap.s for the assembly. */
enum { GZLA_TRAP_WORDS = 11 };
static inline void gzla_trap_program(uint32_t *dst, uint64_t fault_va) {
    const uint32_t trap[GZLA_TRAP_WORDS] = {
        0xbefa00ffu, (uint32_t)fault_va,         /* s_mov_b32 ttmp14, lo */
        0xbefb00ffu, (uint32_t)(fault_va >> 32), /* s_mov_b32 ttmp15, hi */
        0xbefe0081u,              /* s_mov_b32 exec_lo, 1 */
        0x7e000280u,              /* v_mov_b32_e32 v0, 0 */
        0x7e020282u,              /* v_mov_b32_e32 v1, 2 */
        0xdcf60000u, 0x007a0100u, /* global_atomic_or_b32 v0, v1, ttmp[14:15] */
        0xbc7c0000u,              /* s_waitcnt_vscnt null, 0 */
        0xbfb00000u               /* s_endpgm */
    };
    memcpy(dst, trap, sizeof(trap));
}
