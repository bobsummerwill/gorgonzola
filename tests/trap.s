.text
s_mov_b32 ttmp14, 0x89abcdef
s_mov_b32 ttmp15, 0x01234567
s_mov_b32 exec_lo, 1
v_mov_b32_e32 v0, 0
v_mov_b32_e32 v1, 2
global_atomic_or_b32 v0, v1, ttmp[14:15]
s_waitcnt_vscnt null, 0
s_endpgm
