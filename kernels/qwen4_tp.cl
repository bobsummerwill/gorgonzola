/* Specialize just the decode MoE kernels into a separately loaded HSACO.
 * Single-node kernels retain their original signatures and inner loops. */
#define GZLA_TP_MOE
#include "tp_moe.h"
#include "qwen4_ops.cl"

GZLA_KERNEL void tp_moe_combine_batch(global const float *restrict down,
                                      global const unsigned int *restrict ids,
                                      global const float *restrict weights,
                                      global const float *restrict shared,
                                      global const float *restrict gate,
                                      global float *restrict out,
                                      unsigned int D, unsigned int top_k,
                                      unsigned int first, unsigned int count) {
    unsigned int t = __builtin_amdgcn_workgroup_id_y();
    unsigned int i = __builtin_amdgcn_workgroup_id_x() * 256u + __builtin_amdgcn_workitem_id_x();
    if (i < D) out[(unsigned long)t * D + i] =
        tp_combine(down, ids, weights, shared, gate, D, top_k, first, count, t, i);
}
