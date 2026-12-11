/*
 * Coalesced 128-bit (uint4) LPDDR5X memory bandwidth roofline probe.
 * Workgroup size = 256 (8 wave32s per WGP).
 */
kernel void stream_copy(global const uint4 *restrict src,
                        global uint4 *restrict dst,
                        unsigned int n_vec4) {
    unsigned int idx = __builtin_amdgcn_workgroup_id_x() * 256u + __builtin_amdgcn_workitem_id_x();
    if (idx < n_vec4) {
        dst[idx] = src[idx];
    }
}
