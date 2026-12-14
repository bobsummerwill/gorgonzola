/* Run the kernels' wave reductions on CPU threads, one per lane. */
#define _GNU_SOURCE
#include <assert.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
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
#include "../kernels/selection.h"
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
