#include "rdma.h"
#include <stdio.h>
#include <string.h>

#ifdef GORGONZOLA_HAVE_IBVERBS
#include <infiniband/verbs.h>

static const char *port_state_str(uint32_t st) {
    switch (st) {
        case IBV_PORT_DOWN:   return "DOWN";
        case IBV_PORT_INIT:   return "INIT";
        case IBV_PORT_ARMED:  return "ARMED";
        case IBV_PORT_ACTIVE: return "ACTIVE";
        default:              return "UNKNOWN";
    }
}

int gzla_rdma_list_devices(gzla_rdma_dev_t *devs, int max_devs) {
    int num = 0;
    struct ibv_device **list = ibv_get_device_list(&num);
    if (!list || num <= 0) {
        if (list) ibv_free_device_list(list);
        return 0;
    }
    int out_n = 0;
    for (int i = 0; i < num && out_n < max_devs; i++) {
        gzla_rdma_dev_t *d = &devs[out_n];
        memset(d, 0, sizeof(*d));
        strncpy(d->name, ibv_get_device_name(list[i]), sizeof(d->name) - 1);
        struct ibv_context *ctx = ibv_open_device(list[i]);
        if (ctx) {
            struct ibv_device_attr dattr;
            if (ibv_query_device(ctx, &dattr) == 0) {
                d->vendor_id      = dattr.vendor_id;
                d->vendor_part_id = dattr.vendor_part_id;
            }
            struct ibv_port_attr pattr;
            if (ibv_query_port(ctx, 1, &pattr) == 0) {
                d->port_state  = pattr.state;
                d->max_mtu     = pattr.max_mtu;
                d->is_ethernet = (pattr.link_layer == IBV_LINK_LAYER_ETHERNET);
            }
            ibv_close_device(ctx);
        }
        out_n++;
    }
    ibv_free_device_list(list);
    return out_n;
}

int gzla_rdma_test_uma_mr(const char *dev_name, void *uma_ptr, size_t size) {
    int num = 0;
    struct ibv_device **list = ibv_get_device_list(&num);
    if (!list || num <= 0) { if (list) ibv_free_device_list(list); return -1; }

    struct ibv_device *chosen = NULL;
    for (int i = 0; i < num; i++) {
        if (!dev_name || strcmp(ibv_get_device_name(list[i]), dev_name) == 0) {
            chosen = list[i];
            break;
        }
    }
    if (!chosen) { ibv_free_device_list(list); return -2; }

    struct ibv_context *ctx = ibv_open_device(chosen);
    ibv_free_device_list(list);
    if (!ctx) return -3;

    struct ibv_pd *pd = ibv_alloc_pd(ctx);
    if (!pd) { ibv_close_device(ctx); return -4; }

    struct ibv_mr *mr = ibv_reg_mr(pd, uma_ptr, size,
                                   IBV_ACCESS_LOCAL_WRITE |
                                   IBV_ACCESS_REMOTE_WRITE |
                                   IBV_ACCESS_REMOTE_READ);
    int rc = (mr != NULL) ? 0 : -5;
    if (mr) ibv_dereg_mr(mr);
    ibv_dealloc_pd(pd);
    ibv_close_device(ctx);
    return rc;
}

void gzla_rdma_print_info(void) {
    gzla_rdma_dev_t devs[8];
    int n = gzla_rdma_list_devices(devs, 8);
    printf("  RDMA transport : libibverbs enabled (%d HCA%s found)\n", n, n == 1 ? "" : "s");
    for (int i = 0; i < n; i++) {
        printf("    - %-10s vendor=0x%04x part=0x%04x link=%s port1=%s\n",
               devs[i].name, devs[i].vendor_id, devs[i].vendor_part_id,
               devs[i].is_ethernet ? "RoCEv2/Ethernet" : "IB",
               port_state_str(devs[i].port_state));
    }
}

#else

int gzla_rdma_list_devices(gzla_rdma_dev_t *devs, int max_devs) {
    (void)devs; (void)max_devs;
    return 0;
}

int gzla_rdma_test_uma_mr(const char *dev_name, void *uma_ptr, size_t size) {
    (void)dev_name; (void)uma_ptr; (void)size;
    return -1;
}

void gzla_rdma_print_info(void) {
    printf("  RDMA transport : built without libibverbs (single-node / TCP mode)\n");
}

#endif
