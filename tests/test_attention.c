/* Host execution of the four QSA bodies extracted by check_abi.py. Each
 * thread is one lane. The WMMA stand-in computes an FP32 dot in lane order.
 * This exercises masks, barriers and fault propagation, not GPU rounding. */
#define _GNU_SOURCE
#include <assert.h>
#include <math.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include "abi_hash.h"

typedef _Float16 half;
typedef half half2 __attribute__((ext_vector_type(2)));
typedef half half8 __attribute__((ext_vector_type(8)));
typedef half half16 __attribute__((ext_vector_type(16)));
typedef float float4 __attribute__((ext_vector_type(4)));
typedef float float8 __attribute__((ext_vector_type(8)));

static _Thread_local unsigned host_tid, group;
static pthread_barrier_t all, waves[8];
static int words[256];
static half16 rows[256];

static int permute(int offset, int value) {
    unsigned w = host_tid / 32;
    words[host_tid] = value;
    pthread_barrier_wait(&waves[w]);
    int result = words[32 * w + offset / 4];
    pthread_barrier_wait(&waves[w]);
    return result;
}

static inline __attribute__((always_inline)) float8 wmma(half16 a, half16 b, float8 acc) {
    unsigned w = host_tid / 32;
    rows[host_tid] = a;
    pthread_barrier_wait(&waves[w]);
    for (unsigned i = 0; i < 8; ++i) {
        half16 row = rows[w * 32 + 2 * i + ((host_tid / 16) & 1)];
        for (unsigned j = 0; j < 16; ++j) acc[i] += (float)row[j] * (float)b[j];
    }
    pthread_barrier_wait(&waves[w]);
    return acc;
}

#define as_int(x) __builtin_bit_cast(int, (x))
#define as_float(x) __builtin_bit_cast(float, (x))
#define as_half2(x) __builtin_bit_cast(half2, (x))
#define __builtin_amdgcn_workitem_id_x() host_tid
#define __builtin_amdgcn_workgroup_id_x() group
#define __builtin_amdgcn_workgroup_id_y() 0u
#define __builtin_amdgcn_fence(x,y) ((void)0)
#define __builtin_amdgcn_s_barrier() pthread_barrier_wait(&all)
#define __builtin_amdgcn_sched_barrier(x) ((void)0)
#define __builtin_amdgcn_exp2f exp2f
#define __builtin_amdgcn_rsqf(x) (1.0f / sqrtf(x))
#define __builtin_amdgcn_ds_bpermute permute
#define __builtin_amdgcn_wmma_f32_16x16x16_f16_w32 wmma
#define global
#define local _Alignas(32) static
#define __constant static const
#define fma fmaf
#include "attention.h"
static inline __attribute__((always_inline)) half16 load_half16_vec(const half *src) {
    half16 v;
    memcpy(&v, src, sizeof(v));
    return v;
}
#include "qsa_bodies.h"

static _Alignas(32) float q[512], gate[512], out[512], input[512], norm[256], cosines[32], sines[32];
static _Alignas(32) half keys[512], values[512];
static unsigned fault, length;
static bool batch, normalize;

static void *worker(void *arg) {
    host_tid = (uintptr_t)arg;
    if (normalize) {
        for (group = 0; group < 2; ++group) {
            if (batch)
                qsa_qk_norm_rope_kv_batch(input, input, input, norm, norm, cosines, sines,
                                           q, gate, keys, values, 1, 1, 256, 64, 0, 1.0f, &fault);
            else
                qsa_qk_norm_rope_kv(input, input, input, norm, norm, cosines, sines,
                                     q, gate, keys, values, 1, 1, 256, 64, 0, 1.0f, &fault);
        }
    } else if (batch) {
        qsa_gqa_attn_gated_batch(q, gate, keys, values, out, 1, 1, 256, 0, length, 1.f/16, &fault);
    } else {
        qsa_gqa_attn_gated(q, gate, keys, values, out, 1, 1, 256, length, 1.f/16, &fault);
    }
    return NULL;
}

static void execute(unsigned n, unsigned expected) {
    /* Only the first pair of batch waves is live for GQA=1 and T<=2.
     * Static, zero-filled LDS supplies all 14 absent padding rows. */
    unsigned threads = normalize ? 32 : batch ? 64 : 256;
    length = n;
    fault = 2;
    pthread_t ids[256];
    pthread_attr_t attr;
    assert(!pthread_attr_init(&attr));
    assert(!pthread_attr_setstacksize(&attr, 524288));
    assert(!pthread_barrier_init(&all, NULL, threads));
    for (unsigned i = 0; i < threads / 32; ++i) assert(!pthread_barrier_init(&waves[i], NULL, 32));
    for (uintptr_t i = 0; i < threads; ++i) assert(!pthread_create(ids+i, &attr, worker, (void *)i));
    for (unsigned i = 0; i < threads; ++i) assert(!pthread_join(ids[i], NULL));
    for (unsigned i = 0; i < threads / 32; ++i) assert(!pthread_barrier_destroy(&waves[i]));
    assert(!pthread_barrier_destroy(&all));
    assert(!pthread_attr_destroy(&attr));
    assert(fault == (2 | expected));
}

int main(void) {
    for (int mode = 0; mode < 2; ++mode) {
        batch = mode;
        normalize = true;
        for (int i = 0; i < 512; ++i) input[i] = 1;
        for (int i = 0; i < 256; ++i) norm[i] = 1;
        for (int i = 0; i < 32; ++i) cosines[i] = 1;
        execute(1, 0);
        assert(fabsf(q[64] - sqrtf(0.5f)) < 1e-6f && keys[64] == (half)sqrtf(0.5f));
        norm[64] = 100000; /* finite normalized K exceeds FP16 */
        execute(1, 1);
        norm[64] = 1;
        input[64] = 70000; /* V overflows */
        execute(1, 1);
        input[64] = NAN;
        execute(1, 1);
        normalize = false;
        memset(q, 0, sizeof(q));
        memset(gate, 0, sizeof(gate));
        memset(keys, 0, sizeof(keys));
        for (int i = 0; i < 512; ++i) values[i] = i < 256 ? 1 : 3;
        execute(2, 0);
        for (int i = 0; i < 256; ++i) assert(out[batch * 256 + i] == 1);
        keys[320] = NAN;
        execute(1, 0); /* future padding */
        execute(2, 1); /* second key on another wave */
        keys[320] = (half)70000.0f;
        execute(2, 1);
        keys[64] = keys[320] = NAN;
        execute(2, 1);
        keys[64] = keys[320] = 0;
        values[64] = INFINITY;
        execute(2, 1);
        values[64] = 1;
        q[64] = NAN; /* nonfinal verify row */
        execute(2, 1);
    }
    puts("[PASS] host QSA bodies: decode and batch masks, NaN/Inf, FP16 overflow, sticky faults and RMS epsilon");
}
