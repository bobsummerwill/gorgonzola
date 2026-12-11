#ifndef GORGONZOLA_ENGINE_H
#define GORGONZOLA_ENGINE_H

#include "kfd.h"
#include "hsaco.h"

typedef struct {
    gzla_kfd_t    kfd;
    gzla_hsaco_t  mod_noop;
    gzla_hsaco_t  mod_stream;
    gzla_hsaco_t  mod_rmsnorm;
    gzla_hsaco_t  mod_gemv;
    gzla_hsaco_t  mod_swiglu;
    gzla_kernel_t k_noop;
    gzla_kernel_t k_stream;
    gzla_kernel_t k_rmsnorm;
    gzla_kernel_t k_gemv;
    gzla_kernel_t k_swiglu;
} gzla_engine_t;

int  gzla_engine_init(gzla_engine_t *eng, const char *kernel_dir);
void gzla_engine_destroy(gzla_engine_t *eng);

/* Run full bare-metal /dev/kfd hardware benchmark suite */
int  gzla_engine_bench(gzla_engine_t *eng);

/* Verify GPU RMSNorm + Q4 GEMV + SwiGLU FFN block against CPU FP32 oracle */
int  gzla_engine_verify(gzla_engine_t *eng);

#endif /* GORGONZOLA_ENGINE_H */
