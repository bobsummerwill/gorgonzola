#ifndef GORGONZOLA_RDMA_H
#define GORGONZOLA_RDMA_H

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>

/*
 * SFP28 25GbE RoCEv2 (Intel E810-XXVDA2 / irdma) TP=N transport.
 * Compiles with full libibverbs support when GORGONZOLA_HAVE_IBVERBS is set,
 * and cleanly falls back to single-node / TCP discovery otherwise.
 */

typedef struct {
    char     name[64];
    uint32_t vendor_id;
    uint32_t vendor_part_id;
    uint32_t port_state;   /* 1=DOWN, 2=INIT, 3=ARMED, 4=ACTIVE */
    uint32_t max_mtu;
    bool     is_ethernet;
} gzla_rdma_dev_t;

/* Enumerate available RDMA HCAs (returns count, up to max_devs) */
int gzla_rdma_list_devices(gzla_rdma_dev_t *devs, int max_devs);

/* Verify zero-copy ibv_reg_mr() directly on a /dev/kfd unified-memory buffer */
int gzla_rdma_test_uma_mr(const char *dev_name, void *uma_ptr, size_t size);

/* Print RDMA device summary */
void gzla_rdma_print_info(void);

#endif /* GORGONZOLA_RDMA_H */
