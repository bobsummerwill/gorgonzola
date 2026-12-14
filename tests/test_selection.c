/* Run the kernels' wave reductions on CPU threads, one per lane. */
#define _GNU_SOURCE
#include <assert.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include "abi_hash.h"

static _Thread_local unsigned lane_id;
static pthread_barrier_t barrier;
static int lanes[32];

static int permute(int byte_offset, int value) {
    lanes[lane_id] = value;
    pthread_barrier_wait(&barrier);
    int other = lanes[byte_offset / 4];
    pthread_barrier_wait(&barrier);
    return other;
}

static int as_int(float f) { int i; memcpy(&i, &f, 4); return i; }
static float as_float(int i) { float f; memcpy(&f, &i, 4); return f; }

#define __builtin_amdgcn_workitem_id_x() lane_id
#define __builtin_amdgcn_ds_bpermute permute
#define __builtin_amdgcn_exp2f exp2f
#define global
#define __constant static const
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunknown-pragmas"
typedef _Float16 half;
#include "../kernels/attention.h"
#pragma GCC diagnostic pop

static float logits[33], weights[3];
static unsigned ids[3], fault;

static void *run_lane(void *arg) {
    lane_id = (uintptr_t)arg;
    /* Stage 1: token 32768 on lane 0 ties with token 1 on lane 1.
     * Stage 2: partial 32 on lane 0 ties with partial 1 on lane 1. */
    float v = lane_id < 2 ? 3.0f : 1.0f;
    float maximum = wave32_max(v);
    assert(wave32_winner(v, maximum, lane_id ? lane_id : 32768) == 1);
    assert(wave32_winner(v, maximum, (lane_id ? lane_id : 32) * 256) == 256);
    v = lane_id == 31 ? 1.0f : -1.0f;
    assert(wave32_winner(v, wave32_max(v), lane_id) == 31);
    router_topk(logits, ids, weights, 33, 3, &fault);
    return NULL;
}

void test_wave_selection(void) {
    pthread_t threads[32];
    logits[1] = logits[32] = 1000.0f;
    assert(!pthread_barrier_init(&barrier, NULL, 32));
    for (uintptr_t i = 0; i < 32; ++i)
        assert(!pthread_create(&threads[i], NULL, run_lane, (void *)i));
    for (unsigned i = 0; i < 32; ++i) assert(!pthread_join(threads[i], NULL));
    assert(!pthread_barrier_destroy(&barrier));
    assert(!fault && ids[0] == 1 && ids[1] == 32 && ids[2] == 0);
    assert(weights[0] == 0.5f && weights[1] == 0.5f && weights[2] == 0.0f);
    const float bad[] = {0, -1, NAN, INFINITY};
    for (unsigned i = 0; i < sizeof(bad) / sizeof(*bad); ++i) {
        fault = 2;
        assert(checked_inv_sum(bad[i], &fault) == 0 && fault == 3);
    }
    printf("  [PASS] test_wave_selection (argmax ties and MoE normalization)\n");
}

/* Host-compile the actual attention guards. Model a zero query with keys on
 * separate decode waves, or on the even/odd lanes of one batched query. */
static float row(bool batch, float key0, float key1, unsigned count, unsigned *flags) {
    float keys[] = {key0, key1}, sum = 0, weighted = 0;
    for (unsigned i = 0; i < 2; ++i) {
        bool live = batch ? attention_visible(0, 1, count - 1, i) : i < count;
        float dot = live ? 0.0f * attention_half(keys[i], flags) : NAN;
        float score = attention_score(dot, live, flags);
        float mass = batch ? attention_probability(score, 0, live) :
                             attention_wave_scale(i, count, score, 0);
        sum += mass;
        weighted += mass * (i ? 3.0f : 1.0f);
    }
    return 0.5f * weighted / attention_sum(sum, flags);
}

void test_attention_faults(void) {
    for (int batch = 0; batch <= 1; ++batch) {
        unsigned flags = 0;
        assert(row(batch, 0, 0, 2, &flags) == 1 && !flags);
        assert(row(batch, 0, NAN, 1, &flags) == 0.5f && !flags);
        assert(attention_probability(-1e31f, -1e31f, true) == 1);
        const float invalid[] = {NAN, INFINITY, 70000.0f};
        for (size_t i = 0; i < 3; ++i) {
            flags = 2;
            row(batch, 0, invalid[i], 2, &flags);
            assert(flags == 3);
            flags = 0;
            row(batch, invalid[i], invalid[i], 2, &flags);
            assert(flags == 1);
            row(batch, 0, 0, 2, &flags); /* later speculative rows cannot clear it */
            assert(flags == 1);
        }
    }
    unsigned flags = 0;
    assert(!attention_visible(1, 1, 2, 1));
    assert(attention_score(NAN, false, &flags) < 0 && !flags);
    assert(attention_score(NAN, true, &flags) == 0 && flags == 1);
    const float invalid_sums[] = {0, -1, INFINITY, NAN};
    for (size_t i = 0; i < 4; ++i) {
        flags = 0;
        attention_sum(invalid_sums[i], &flags);
        assert(flags == 1);
    }
    printf("  [PASS] test_attention_faults (decode, prefill, overflow, masking, live sums)\n");
}
