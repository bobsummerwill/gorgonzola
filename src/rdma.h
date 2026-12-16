#ifndef GORGONZOLA_RDMA_H
#define GORGONZOLA_RDMA_H

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>

/*
 * SFP28 25GbE RoCEv2 (Intel E810-XXVDA2 / irdma) TP=2 transport.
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

typedef struct gzla_tp gzla_tp_t;
typedef enum { GZLA_TP_AUTO, GZLA_TP_TCP, GZLA_TP_RDMA } gzla_tp_transport_t;
typedef enum {
    GZLA_TP_RESET = 1, GZLA_TP_PREFILL, GZLA_TP_FORWARD, GZLA_TP_SHUTDOWN, GZLA_TP_VERIFY
} gzla_tp_cmd_t;

typedef struct {
    int world_size, rank, gid_index;
    const char *peer, *rdma_dev;
    gzla_tp_transport_t transport;
} gzla_tp_config_t;

#define GZLA_TP_DEFAULTS { .world_size = 1, .rank = -1, .gid_index = -1 }

/* One ordered stream per pair. World size one opens a NULL (local) link. */
int  gzla_tp_option(gzla_tp_config_t *cfg, const char *name, const char *value);
int  gzla_tp_validate(const gzla_tp_config_t *cfg);
int  gzla_tp_open(gzla_tp_t **out, const gzla_tp_config_t *cfg);
void gzla_tp_close(gzla_tp_t *tp);
/* Wake a peer after a local error partway through a collective command. */
int  gzla_tp_abort(gzla_tp_t *tp, int error);
int  gzla_tp_rank(const gzla_tp_t *tp);
const char *gzla_tp_transport(const gzla_tp_t *tp);
/* Both ranks must supply the same tag (e.g. model geometry or bench sizes). */
int  gzla_tp_agree(gzla_tp_t *tp, uint64_t tag);
int  gzla_tp_allreduce_f32(gzla_tp_t *tp, float *buf, size_t count);
/* Rank 0's buf replaces rank 1's, including the sign bit of zero. */
int  gzla_tp_bcast_f32(gzla_tp_t *tp, float *buf, size_t count);
int  gzla_tp_bcast_ctrl(gzla_tp_t *tp, gzla_tp_cmd_t cmd, const int32_t *ids, uint32_t n);
int  gzla_tp_recv_ctrl(gzla_tp_t *tp, gzla_tp_cmd_t *cmd, int32_t *ids, uint32_t cap, uint32_t *n);

#endif /* GORGONZOLA_RDMA_H */
