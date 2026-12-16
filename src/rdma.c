#define _GNU_SOURCE
#include "rdma.h"
#include <arpa/inet.h>
#include <errno.h>
#include <netdb.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <sys/random.h>
#include <time.h>
#include <unistd.h>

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

/* The engine and wire payloads use native little-endian IEEE FP32 / int32.
 * The hello magic also rejects peers with a different byte order. */
enum { CHUNK_BYTES = 4 << 20, TP_HELLO = 0x475a5401, TP_REDUCE = 0x475a5201, TP_CTRL = 0x475a4301 };
typedef struct {
    uint64_t addr;
    uint32_t magic, rank, transport, capacity;
    uint32_t qpn, psn, lid, mtu, rkey, reserved;
    uint8_t gid[16];
} tp_hello_t;
_Static_assert(sizeof(tp_hello_t) == 64 && sizeof(float) == 4, "TP wire format");

struct gzla_tp {
    int fd, rank, error;
    uint32_t seq;
    float *rx;
#ifdef GORGONZOLA_HAVE_IBVERBS
    struct ibv_context *ctx;
    struct ibv_pd *pd;
    struct ibv_cq *scq, *rcq;
    struct ibv_qp *qp;
    struct ibv_mr *tx_mr, *rx_mr;
    void *tx;
    uint32_t inline_bytes, gid_index, remote_key;
    uint64_t remote_addr;
#endif
};

static int number(const char *s, int max) {
    if (!s || *s < '0' || *s > '9') return -1;
    char *end;
    long n = strtol(s, &end, 10);
    return *end || n > max ? -1 : (int)n;
}

int gzla_tp_option(gzla_tp_config_t *cfg, const char *name, const char *value) {
    if (!cfg || !name || !value || !*value || !strncmp(value, "--", 2)) return -EINVAL;
    if (!strcmp(name, "--tp-world-size")) {
        int n = number(value, 2);
        if (n < 1) return -EINVAL;
        cfg->world_size = n;
    } else if (!strcmp(name, "--tp-rank")) {
        int n = number(value, 1);
        if (n < 0) return -EINVAL;
        cfg->rank = n;
    } else if (!strcmp(name, "--tp-gid-index")) {
        int n = number(value, UINT8_MAX);
        if (n < 0 && strcmp(value, "-1")) return -EINVAL;
        cfg->gid_index = n;
    } else if (!strcmp(name, "--tp-peer")) cfg->peer = value;
    else if (!strcmp(name, "--tp-rdma-dev")) cfg->rdma_dev = value;
    else if (!strcmp(name, "--tp-transport")) {
        if (!strcmp(value, "tcp")) cfg->transport = GZLA_TP_TCP;
        else if (!strcmp(value, "rdma")) cfg->transport = GZLA_TP_RDMA;
        else return -EINVAL;
    } else return -EINVAL;
    return 0;
}

static int endpoint(const gzla_tp_config_t *cfg, char host[256], const char **port) {
    const char *p = cfg->peer ? strchr(cfg->peer, ':') : NULL;
    if (!p || p == cfg->peer || p - cfg->peer >= 256 || number(p + 1, 65535) < 1) return -EINVAL;
    size_t len = p - cfg->peer;
    memcpy(host, cfg->peer, len);
    host[len] = 0;
    *port = p + 1;
    struct in_addr addr;
    if (cfg->rank == 0 && inet_pton(AF_INET, host, &addr) != 1) return -EINVAL;
    return strpbrk(host, " \t\r\n/") ? -EINVAL : 0;
}

int gzla_tp_validate(const gzla_tp_config_t *cfg) {
    if (!cfg) return -EINVAL;
    if (cfg->world_size == 1)
        return (cfg->rank == -1 || cfg->rank == 0) && !cfg->peer && !cfg->rdma_dev &&
               cfg->gid_index == -1 && cfg->transport == GZLA_TP_AUTO ? 0 : -EINVAL;
    if (cfg->world_size != 2 || cfg->rank < 0 || cfg->rank > 1 ||
        cfg->gid_index < -1 || cfg->gid_index > UINT8_MAX || (cfg->rdma_dev && !*cfg->rdma_dev) ||
        (unsigned)cfg->transport > GZLA_TP_RDMA ||
        (cfg->transport == GZLA_TP_TCP && (cfg->rdma_dev || cfg->gid_index >= 0))) return -EINVAL;
    char host[256];
    const char *port;
    if (endpoint(cfg, host, &port)) return -EINVAL;
#ifndef GORGONZOLA_HAVE_IBVERBS
    if (cfg->transport == GZLA_TP_RDMA || cfg->rdma_dev || cfg->gid_index >= 0) return -ENOTSUP;
#endif
    return 0;
}

static int control_socket(const gzla_tp_config_t *cfg) {
    char host[256];
    const char *port;
    if (endpoint(cfg, host, &port)) return -EINVAL;
    struct addrinfo hints = { .ai_family = AF_INET, .ai_socktype = SOCK_STREAM, .ai_flags = AI_NUMERICSERV };
    struct addrinfo *ai;
    if (getaddrinfo(host, port, &hints, &ai)) return -EADDRNOTAVAIL;
    int one = 1, fd = -1, rc = -ECONNREFUSED;
    /* Allow the worker to start just before the coordinator binds. */
    for (int attempt = 0; attempt <= 100; ++attempt) {
        fd = socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
        if (fd < 0) { rc = -errno; break; }
        if (cfg->rank == 0) {
            if (setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one)) ||
                bind(fd, ai->ai_addr, ai->ai_addrlen) || listen(fd, 1)) {
                rc = -errno;
            } else {
                fprintf(stderr, "[tp] waiting for worker on %s\n", cfg->peer);
                rc = accept4(fd, NULL, NULL, SOCK_CLOEXEC);
                if (rc < 0) rc = -errno;
            }
            close(fd);
            break;
        }
        if (!connect(fd, ai->ai_addr, ai->ai_addrlen)) { rc = fd; break; }
        rc = -errno;
        close(fd);
        if (rc != -ECONNREFUSED) break;
        usleep(50000);
    }
    freeaddrinfo(ai);
    if (rc < 0) return rc;
    fd = rc;
    if (setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one))) {
        rc = -errno;
        close(fd);
        return rc;
    }
    return fd;
}

/* A failed frame poisons the stream. Wake a peer blocked in recv or polling
 * an RDMA completion rather than attempting to resynchronize mid-request. */
static int fail(gzla_tp_t *tp, int rc) {
    if (!tp->error) {
        tp->error = rc;
        shutdown(tp->fd, SHUT_RDWR);
    }
    return tp->error;
}

int gzla_tp_abort(gzla_tp_t *tp, int error) {
    return tp && error ? fail(tp, error) : error;
}

static int send_all(gzla_tp_t *tp, const void *data, size_t bytes, bool more) {
    const uint8_t *p = data;
    while (bytes) {
        ssize_t n = send(tp->fd, p, bytes, MSG_NOSIGNAL | (more ? MSG_MORE : 0));
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return fail(tp, n ? -errno : -EPIPE);
        bytes -= n;
        p += n;
    }
    return 0;
}

static int recv_all(gzla_tp_t *tp, void *data, size_t bytes) {
    uint8_t *p = data;
    while (bytes) {
        ssize_t n = recv(tp->fd, p, bytes, 0);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return fail(tp, n ? -errno : -ECONNRESET);
        bytes -= n;
        p += n;
    }
    return 0;
}

int gzla_tp_agree(gzla_tp_t *tp, uint64_t tag) {
    if (!tp) return 0;
    uint64_t remote;
    if (tp->error || send_all(tp, &tag, sizeof(tag), false) ||
        recv_all(tp, &remote, sizeof(remote))) return tp->error;
    return remote == tag ? 0 : fail(tp, -EPROTO);
}

#ifdef GORGONZOLA_HAVE_IBVERBS
/* Verbs operations normally return an errno value; some providers return
 * -1 and set errno instead. Never propagate a positive status into KFD. */
static int verbs_error(int rc) {
    if (rc > 0) return -rc;
    if (rc < -1) return rc;
    return errno ? -errno : -EIO;
}

static int select_hca(gzla_tp_t *tp, const gzla_tp_config_t *cfg, tp_hello_t *local) {
    struct sockaddr_in addr;
    socklen_t len = sizeof(addr);
    if (getsockname(tp->fd, (struct sockaddr *)&addr, &len)) return -errno;
    int n;
    struct ibv_device **list = ibv_get_device_list(&n);
    if (!list) return -ENODEV;
    int rc = -ENODEV;
    for (int i = 0; i < n && !tp->ctx; ++i) {
        const char *name = ibv_get_device_name(list[i]);
        if (cfg->rdma_dev && strcmp(cfg->rdma_dev, name)) continue;
        struct ibv_context *ctx = ibv_open_device(list[i]);
        if (!ctx) continue;
        struct ibv_port_attr port;
        if (ibv_query_port(ctx, 1, &port) || port.state != IBV_PORT_ACTIVE ||
            port.link_layer != IBV_LINK_LAYER_ETHERNET) {
            ibv_close_device(ctx);
            continue;
        }
        rc = -EADDRNOTAVAIL;
        for (int j = 0; j < port.gid_tbl_len && j <= UINT8_MAX; ++j) {
            if (cfg->gid_index >= 0 && j != cfg->gid_index) continue;
            struct ibv_gid_entry g;
            static const uint8_t mapped[12] = { [10] = 0xff, [11] = 0xff };
            if (ibv_query_gid_ex(ctx, 1, j, &g, 0) || g.gid_type != IBV_GID_TYPE_ROCE_V2 ||
                memcmp(g.gid.raw, mapped, sizeof(mapped))) continue;
            if (cfg->gid_index < 0 && memcmp(g.gid.raw + 12, &addr.sin_addr, 4)) continue;
            tp->ctx = ctx;
            tp->gid_index = j;
            local->lid = port.lid;
            local->mtu = port.active_mtu < IBV_MTU_4096 ? port.active_mtu : IBV_MTU_4096;
            memcpy(local->gid, g.gid.raw, sizeof(local->gid));
            fprintf(stderr, "[tp] %s port=1 gid-index=%d\n", name, j);
            rc = 0;
            break;
        }
        if (!tp->ctx) ibv_close_device(ctx);
    }
    ibv_free_device_list(list);
    return rc;
}

static int post_recv(gzla_tp_t *tp, uint32_t seq) {
    /* WRITE_WITH_IMM consumes an RQ entry but writes directly to the MR. */
    struct ibv_recv_wr wr = { .wr_id = seq }, *bad;
    int rc = ibv_post_recv(tp->qp, &wr, &bad);
    return rc ? verbs_error(rc) : 0;
}

static int rdma_prepare(gzla_tp_t *tp, tp_hello_t *local) {
    tp->tx = aligned_alloc(4096, CHUNK_BYTES);
    tp->rx = aligned_alloc(4096, 2 * CHUNK_BYTES);
    if (!tp->tx || !tp->rx) return -ENOMEM;
    tp->pd = ibv_alloc_pd(tp->ctx);
    if (!tp->pd) return verbs_error(-1);
    int access = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ;
    tp->tx_mr = ibv_reg_mr(tp->pd, tp->tx, CHUNK_BYTES, access);
    if (!tp->tx_mr) return verbs_error(-1);
    tp->rx_mr = ibv_reg_mr(tp->pd, tp->rx, 2 * CHUNK_BYTES, access);
    if (!tp->rx_mr) return verbs_error(-1);
    tp->scq = ibv_create_cq(tp->ctx, 8, NULL, NULL, 0);
    if (!tp->scq) return verbs_error(-1);
    tp->rcq = ibv_create_cq(tp->ctx, 8, NULL, NULL, 0);
    if (!tp->rcq) return verbs_error(-1);
    /* Providers may reject a requested inline size instead of clamping it. */
    for (unsigned size = 256; ; size /= 2) {
        struct ibv_qp_init_attr init = {
            .qp_type = IBV_QPT_RC, .send_cq = tp->scq, .recv_cq = tp->rcq,
            .cap = { .max_send_wr = 4, .max_recv_wr = 4, .max_send_sge = 1,
                     .max_recv_sge = 1, .max_inline_data = size }
        };
        tp->qp = ibv_create_qp(tp->pd, &init);
        if (tp->qp) { tp->inline_bytes = init.cap.max_inline_data; break; }
        if (!size) return verbs_error(-1);
    }
    struct ibv_qp_attr attr = {
        .qp_state = IBV_QPS_INIT, .port_num = 1, .pkey_index = 0,
        .qp_access_flags = IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ
    };
    int rc = ibv_modify_qp(tp->qp, &attr, IBV_QP_STATE | IBV_QP_PORT | IBV_QP_PKEY_INDEX | IBV_QP_ACCESS_FLAGS);
    if (rc) return verbs_error(rc);
    if (getrandom(&local->psn, sizeof(local->psn), 0) != sizeof(local->psn)) return -EIO;
    local->psn &= 0xffffff;
    local->qpn = tp->qp->qp_num;
    local->rkey = tp->rx_mr->rkey;
    local->addr = (uintptr_t)tp->rx;
    local->transport = GZLA_TP_RDMA;
    if ((rc = post_recv(tp, 0))) return rc;
    return post_recv(tp, 1);
}

static int rdma_connect(gzla_tp_t *tp, const tp_hello_t *local, const tp_hello_t *remote) {
    if (remote->mtu < IBV_MTU_256 || remote->mtu > IBV_MTU_4096 ||
        remote->addr > UINT64_MAX - 2 * CHUNK_BYTES) return -EPROTO;
    tp->remote_addr = remote->addr;
    tp->remote_key = remote->rkey;
    struct ibv_qp_attr rtr = {
        .qp_state = IBV_QPS_RTR, .dest_qp_num = remote->qpn, .rq_psn = remote->psn,
        .path_mtu = local->mtu < remote->mtu ? local->mtu : remote->mtu,
        .max_dest_rd_atomic = 1, .min_rnr_timer = 12,
        .ah_attr = { .port_num = 1, .dlid = remote->lid, .is_global = 1,
                     .grh = { .sgid_index = tp->gid_index, .hop_limit = 64 } }
    };
    memcpy(rtr.ah_attr.grh.dgid.raw, remote->gid, 16);
    int rc = ibv_modify_qp(tp->qp, &rtr, IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU |
                           IBV_QP_DEST_QPN | IBV_QP_RQ_PSN | IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER);
    if (rc) return verbs_error(rc);
    struct ibv_qp_attr rts = {
        .qp_state = IBV_QPS_RTS, .sq_psn = local->psn, .timeout = 14,
        .retry_cnt = 7, .rnr_retry = 7, .max_rd_atomic = 1
    };
    rc = ibv_modify_qp(tp->qp, &rts, IBV_QP_STATE | IBV_QP_SQ_PSN | IBV_QP_TIMEOUT |
                       IBV_QP_RETRY_CNT | IBV_QP_RNR_RETRY | IBV_QP_MAX_QP_RD_ATOMIC);
    return rc ? verbs_error(rc) : 0;
}

static int completion(gzla_tp_t *tp, struct ibv_cq *cq, struct ibv_wc *wc) {
    struct timespec start = {0}, now;
    for (uint64_t spins = 1; ; ++spins) {
        int n = ibv_poll_cq(cq, 1, wc);
        if (n < 0) return -EIO;
        if (n) {
            if (wc->status != IBV_WC_SUCCESS) {
                fprintf(stderr, "[tp] CQ seq=%u: %s vendor=%u\n", tp->seq,
                        ibv_wc_status_str(wc->status), wc->vendor_err);
                return -EIO;
            }
            return wc->wr_id == tp->seq ? 0 : -EPROTO;
        }
        if (!(spins & 4095)) {
            struct pollfd p = { .fd = tp->fd, .events = POLLRDHUP };
            if (poll(&p, 1, 0) > 0) return -ECONNRESET;
            clock_gettime(CLOCK_MONOTONIC, &now);
            if (spins == 4096) start = now;
            else if (now.tv_sec - start.tv_sec >= 180) return -ETIMEDOUT;
        }
    }
}

static int rdma_chunk(gzla_tp_t *tp, const float *buf, uint32_t bytes, uint32_t offset) {
    memcpy(tp->tx, buf, bytes);
    struct ibv_sge sge = { .addr = (uintptr_t)tp->tx, .length = bytes, .lkey = tp->tx_mr->lkey };
    struct ibv_send_wr wr = {
        .wr_id = tp->seq, .opcode = IBV_WR_RDMA_WRITE_WITH_IMM, .imm_data = htonl(tp->seq),
        .sg_list = &sge, .num_sge = 1, .send_flags = IBV_SEND_SIGNALED,
        .wr.rdma = { .remote_addr = tp->remote_addr + offset, .rkey = tp->remote_key }
    }, *bad;
    if (bytes <= 256 && bytes <= tp->inline_bytes) wr.send_flags |= IBV_SEND_INLINE;
    int rc = ibv_post_send(tp->qp, &wr, &bad);
    if (rc) return verbs_error(rc);
    /* Separate CQs: a fast peer can already have delivered seq+1 while our
     * send completion for seq is pending. Leave that CQE in the receive CQ. */
    struct ibv_wc wc;
    if ((rc = completion(tp, tp->scq, &wc))) return rc;
    if (wc.opcode != IBV_WC_RDMA_WRITE) return -EPROTO;
    if ((rc = completion(tp, tp->rcq, &wc))) return rc;
    if (wc.opcode != IBV_WC_RECV_RDMA_WITH_IMM || !(wc.wc_flags & IBV_WC_WITH_IMM) ||
        ntohl(wc.imm_data) != tp->seq || wc.byte_len != bytes) return -EPROTO;
    return post_recv(tp, tp->seq + 2u);
}
#endif

int gzla_tp_rank(const gzla_tp_t *tp) { return tp ? tp->rank : 0; }

const char *gzla_tp_transport(const gzla_tp_t *tp) {
#ifdef GORGONZOLA_HAVE_IBVERBS
    if (tp && tp->qp) return "rdma";
#endif
    return tp ? "tcp" : "local";
}

void gzla_tp_close(gzla_tp_t *tp) {
    if (!tp) return;
    close(tp->fd);
#ifdef GORGONZOLA_HAVE_IBVERBS
    if (tp->qp) ibv_destroy_qp(tp->qp);
    if (tp->scq) ibv_destroy_cq(tp->scq);
    if (tp->rcq) ibv_destroy_cq(tp->rcq);
    if (tp->tx_mr) ibv_dereg_mr(tp->tx_mr);
    if (tp->rx_mr) ibv_dereg_mr(tp->rx_mr);
    if (tp->pd) ibv_dealloc_pd(tp->pd);
    if (tp->ctx) ibv_close_device(tp->ctx);
    free(tp->tx);
#endif
    free(tp->rx);
    free(tp);
}

int gzla_tp_open(gzla_tp_t **out, const gzla_tp_config_t *cfg) {
    if (!out) return -EINVAL;
    *out = NULL;
    int rc = gzla_tp_validate(cfg);
    if (rc || cfg->world_size == 1) return rc;
    gzla_tp_t *tp = calloc(1, sizeof(*tp));
    if (!tp) return -ENOMEM;
    tp->rank = cfg->rank;
    tp->fd = control_socket(cfg);
    if (tp->fd < 0) { rc = tp->fd; free(tp); return rc; }
    tp_hello_t local = { .magic = TP_HELLO, .rank = tp->rank, .transport = GZLA_TP_TCP,
                         .capacity = CHUNK_BYTES }, remote;
#ifdef GORGONZOLA_HAVE_IBVERBS
    if (cfg->transport != GZLA_TP_TCP) {
        rc = select_hca(tp, cfg, &local);
        if (!rc) {
            if ((rc = rdma_prepare(tp, &local))) goto error;
        } else if (cfg->transport == GZLA_TP_RDMA || cfg->rdma_dev || cfg->gid_index >= 0) {
            fprintf(stderr, "[tp] no matching active port 1 / IPv4 RoCEv2 GID\n");
            goto error;
        }
    }
#endif
    if (!tp->rx && !(tp->rx = malloc(CHUNK_BYTES))) { rc = -ENOMEM; goto error; }
    if ((rc = send_all(tp, &local, sizeof(local), false)) ||
        (rc = recv_all(tp, &remote, sizeof(remote)))) goto error;
    if (remote.magic != TP_HELLO || remote.rank != 1u - local.rank ||
        remote.capacity != local.capacity || remote.transport != local.transport) {
        fprintf(stderr, "[tp] incompatible protocol, rank, transport or slot capacity\n");
        rc = -EPROTO;
        goto error;
    }
#ifdef GORGONZOLA_HAVE_IBVERBS
    if (tp->qp && (rc = rdma_connect(tp, &local, &remote))) goto error;
#endif
    /* Do not issue the first WRITE until both QPs are RTS. */
    if ((rc = gzla_tp_agree(tp, TP_HELLO))) goto error;
    *out = tp;
    return 0;
error:
    gzla_tp_close(tp);
    return rc;
}

static int tcp_chunk(gzla_tp_t *tp, const float *buf, size_t remaining, uint32_t bytes) {
    uint32_t header[] = { TP_REDUCE, tp->seq, (uint32_t)remaining, (uint32_t)((uint64_t)remaining >> 32) };
    uint32_t incoming[4];
    /* Opposite order avoids two blocking sends for multi-megabyte prefill. */
    for (int side = 0; side < 2; ++side) {
        if (tp->rank == side) {
            if (send_all(tp, header, sizeof(header), true) || send_all(tp, buf, bytes, false)) return tp->error;
        } else {
            if (recv_all(tp, incoming, sizeof(incoming))) return tp->error;
            if (memcmp(header, incoming, sizeof(header))) return -EPROTO;
            if (recv_all(tp, tp->rx, bytes)) return tp->error;
        }
    }
    return 0;
}

static int exchange_f32(gzla_tp_t *tp, float *buf, size_t count, bool broadcast) {
    if ((!buf && count) || count > SIZE_MAX / sizeof(float)) return -EINVAL;
    if (!tp || tp->error) return tp ? tp->error : 0;
    while (count) {
        size_t n = count > CHUNK_BYTES / sizeof(float) ? CHUNK_BYTES / sizeof(float) : count;
        uint32_t bytes = n * sizeof(float), offset = 0;
        if (broadcast && tp->rank) memset(buf, 0, bytes);
        int rc;
#ifdef GORGONZOLA_HAVE_IBVERBS
        if (tp->qp) {
            /* Sending N+1 acknowledges consumption of N. N+2 cannot reuse
             * N's slot until the peer receives that acknowledgement. */
            offset = (tp->seq & 1u) * CHUNK_BYTES;
            rc = rdma_chunk(tp, buf, bytes, offset);
        } else
#endif
        rc = tcp_chunk(tp, buf, count, bytes);
        if (rc) return fail(tp, rc);
        const float *other = tp->rx + offset / sizeof(float);
        if (broadcast) {
            if (tp->rank) memcpy(buf, other, bytes);
        } else {
            for (size_t i = 0; i < n; ++i) buf[i] += other[i];
        }
        ++tp->seq;
        buf += n;
        count -= n;
    }
    return 0;
}

int gzla_tp_allreduce_f32(gzla_tp_t *tp, float *buf, size_t count) {
    return exchange_f32(tp, buf, count, false);
}

int gzla_tp_bcast_f32(gzla_tp_t *tp, float *buf, size_t count) {
    return exchange_f32(tp, buf, count, true);
}

static bool valid_ctrl(uint32_t cmd, uint32_t n) {
    switch (cmd) {
        case GZLA_TP_RESET: case GZLA_TP_SHUTDOWN: return !n;
        case GZLA_TP_FORWARD: return n == 1;
        case GZLA_TP_PREFILL: case GZLA_TP_VERIFY: return n > 0;
        default: return false;
    }
}

int gzla_tp_bcast_ctrl(gzla_tp_t *tp, gzla_tp_cmd_t cmd, const int32_t *ids, uint32_t n) {
    if (!tp || tp->rank || !valid_ctrl(cmd, n) || (n && !ids)) return -EINVAL;
    uint32_t header[] = { TP_CTRL, tp->seq, cmd, n };
    if (tp->error || send_all(tp, header, sizeof(header), n != 0)) return tp->error;
    return send_all(tp, ids, (size_t)n * sizeof(*ids), false);
}

int gzla_tp_recv_ctrl(gzla_tp_t *tp, gzla_tp_cmd_t *cmd, int32_t *ids, uint32_t cap, uint32_t *n) {
    if (!tp || !tp->rank || !cmd || !n || (cap && !ids)) return -EINVAL;
    uint32_t header[4];
    if (tp->error || recv_all(tp, header, sizeof(header))) return tp->error;
    if (header[0] != TP_CTRL || header[1] != tp->seq || !valid_ctrl(header[2], header[3]))
        return fail(tp, -EPROTO);
    if (header[3] > cap) return fail(tp, -EMSGSIZE);
    if (recv_all(tp, ids, (size_t)header[3] * sizeof(*ids))) return tp->error;
    *cmd = header[2];
    *n = header[3];
    return 0;
}
