#include <stdio.h>
#include <string.h>
#include "arch.h"
#include "kfd.h"
#include "rdma.h"
#include "engine.h"

static void usage(const char *prog) {
    printf("Gorgonzola — bare-metal /dev/kfd + RDNA ISA inference engine (395/495 + SFP28)\n");
    printf("Usage: %s <command> [kernel_dir]\n", prog);
    printf("  info     Inspect /dev/kfd topology, 395/495 profile, and E810 SFP28 RDMA HCAs\n");
    printf("  bench    Run /dev/kfd AQL latency, LPDDR5X roofline, and Q4_G32 GEMV benchmarks\n");
    printf("  verify   Run GPU transformer FFN block (RMSNorm + Q4 GEMV + SwiGLU) vs CPU oracle\n");
    printf("  rdma     Inspect SFP28 RoCEv2 (libibverbs) HCAs\n");
}

int main(int argc, char **argv) {
    const char *cmd = (argc >= 2) ? argv[1] : "info";
    const char *kdir = (argc >= 3) ? argv[2] : "build/kernels";

    if (strcmp(cmd, "info") == 0) {
        printf("=== Gorgonzola System Info ===\n");
        gzla_kfd_topo_t topo;
        if (gzla_kfd_discover(&topo) == 0) {
            const gzla_arch_profile_t *p = gzla_arch_from_gfx_version(topo.gfx_target_version);
            gzla_arch_print_profile(p);
            printf("  KFD node       : node=%u gpu_id=%u gfx=%u simds=%u wave=%u lds=%uKB vram=%.1fGB renderD%u\n",
                   topo.node_id, topo.gpu_id, topo.gfx_target_version,
                   topo.simd_count, topo.wave_front_size, topo.lds_size_in_kb,
                   (double)topo.vram_bytes / (1024.0 * 1024.0 * 1024.0),
                   topo.drm_render_minor);
        } else {
            printf("  KFD node       : none detected (showing compile-time default profile)\n");
            gzla_arch_print_profile(gzla_arch_default_profile());
        }
        gzla_rdma_print_info();
        return 0;
    }

    if (strcmp(cmd, "rdma") == 0) {
        gzla_rdma_print_info();
        return 0;
    }

    if (strcmp(cmd, "bench") == 0 || strcmp(cmd, "verify") == 0) {
        gzla_engine_t eng;
        if (gzla_engine_init(&eng, kdir) != 0) {
            fprintf(stderr, "Failed to initialize Gorgonzola /dev/kfd engine (kernel_dir=%s)\n", kdir);
            return 1;
        }
        int rc = (strcmp(cmd, "bench") == 0) ? gzla_engine_bench(&eng) : gzla_engine_verify(&eng);
        gzla_engine_destroy(&eng);
        return rc == 0 ? 0 : 1;
    }

    usage(argv[0]);
    return 1;
}
