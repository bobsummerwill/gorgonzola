#define _GNU_SOURCE
#include "server.h"

#include <arpa/inet.h>
#include <errno.h>
#include <math.h>
#include <netinet/in.h>
#include <signal.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>

static volatile sig_atomic_t g_stop = 0;
static void on_sigint(int sig) { (void)sig; g_stop = 1; }

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static ssize_t send_all(int fd, const void *buf, size_t len) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t sent = 0;
    while (sent < len) {
        ssize_t n = send(fd, p + sent, len - sent, MSG_NOSIGNAL);
        if (n <= 0) {
            if (n < 0 && errno == EINTR) continue;
            return -1;
        }
        sent += (size_t)n;
    }
    return (ssize_t)sent;
}

static void send_json(int fd, int status, const char *status_text, const char *body) {
    size_t blen = strlen(body);
    char hdr[512];
    int hlen = snprintf(hdr, sizeof(hdr),
        "HTTP/1.1 %d %s\r\n"
        "Content-Type: application/json\r\n"
        "Content-Length: %zu\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "Connection: close\r\n\r\n",
        status, status_text, blen);
    send_all(fd, hdr, (size_t)hlen);
    send_all(fd, body, blen);
}

static void send_sse_headers(int fd) {
    const char *hdr =
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: text/event-stream\r\n"
        "Cache-Control: no-cache\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "Connection: close\r\n\r\n";
    send_all(fd, hdr, strlen(hdr));
}

/* Escape raw bytes as JSON string contents (no surrounding quotes) */
static size_t json_escape(const char *src, size_t slen, char *dst, size_t dcap) {
    size_t o = 0;
    for (size_t i = 0; i < slen && o + 8 < dcap; i++) {
        unsigned char c = (unsigned char)src[i];
        if (c == '"')       { dst[o++] = '\\'; dst[o++] = '"'; }
        else if (c == '\\')  { dst[o++] = '\\'; dst[o++] = '\\'; }
        else if (c == '\n')  { dst[o++] = '\\'; dst[o++] = 'n'; }
        else if (c == '\r')  { dst[o++] = '\\'; dst[o++] = 'r'; }
        else if (c == '\t')  { dst[o++] = '\\'; dst[o++] = 't'; }
        else if (c < 0x20)   { o += (size_t)snprintf(dst + o, dcap - o, "\\u%04x", c); }
        else                 { dst[o++] = (char)c; }
    }
    dst[o] = '\0';
    return o;
}

/* Minimal JSON helpers for OpenAI request bodies */
static const char *json_find_key(const char *json, const char *key) {
    char pat[128];
    snprintf(pat, sizeof(pat), "\"%s\"", key);
    const char *p = json;
    while ((p = strstr(p, pat)) != NULL) {
        p += strlen(pat);
        while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') p++;
        if (*p == ':') {
            p++;
            while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') p++;
            return p;
        }
    }
    return NULL;
}

static const char *json_parse_str(const char *p, char *out, size_t cap) {
    if (!p || *p != '"') return NULL;
    p++;
    size_t o = 0;
    while (*p && *p != '"') {
        if (*p == '\\' && p[1]) {
            p++;
            char c = *p++;
            if (c == 'n') c = '\n';
            else if (c == 'r') c = '\r';
            else if (c == 't') c = '\t';
            if (o + 1 < cap) out[o++] = c;
        } else {
            if (o + 1 < cap) out[o++] = *p;
            p++;
        }
    }
    if (*p == '"') p++;
    out[o] = '\0';
    return p;
}

static bool json_get_bool(const char *json, const char *key, bool defv) {
    const char *p = json_find_key(json, key);
    if (!p) return defv;
    if (strncmp(p, "true", 4) == 0) return true;
    if (strncmp(p, "false", 5) == 0) return false;
    return defv;
}

static double json_get_num(const char *json, const char *key, double defv) {
    const char *p = json_find_key(json, key);
    if (!p) return defv;
    char *end = NULL;
    double v = strtod(p, &end);
    return (end != p) ? v : defv;
}

/* Parse OpenAI messages array into ChatML prompt */
static size_t build_chatml_prompt(const char *body, char *out, size_t cap) {
    const char *p = json_find_key(body, "messages");
    if (!p || *p != '[') return 0;
    p++;
    size_t o = 0;
    char role[64], content[32768];
    while (*p) {
        while (*p && *p != '{' && *p != ']') p++;
        if (!*p || *p == ']') break;
        const char *obj_end = p + 1;
        int depth = 1;
        bool in_str = false;
        while (*obj_end && depth > 0) {
            if (*obj_end == '\\' && in_str && obj_end[1]) { obj_end += 2; continue; }
            if (*obj_end == '"') in_str = !in_str;
            else if (!in_str) {
                if (*obj_end == '{') depth++;
                else if (*obj_end == '}') depth--;
            }
            obj_end++;
        }
        size_t olen = (size_t)(obj_end - p);
        char *obj = (char *)malloc(olen + 1);
        if (!obj) break;
        memcpy(obj, p, olen); obj[olen] = '\0';
        role[0] = '\0'; content[0] = '\0';
        const char *rp = json_find_key(obj, "role");
        if (rp) json_parse_str(rp, role, sizeof(role));
        const char *cp = json_find_key(obj, "content");
        if (cp) json_parse_str(cp, content, sizeof(content));
        free(obj);
        if (role[0]) {
            o += (size_t)snprintf(out + o, cap - o, "<|im_start|>%s\n%s<|im_end|>\n", role, content);
        }
        p = obj_end;
    }
    o += (size_t)snprintf(out + o, cap - o, "<|im_start|>assistant\n");
    return o;
}

/* Fast temperature + top-p sampler (CPU fallback when temp > 0) */
static uint64_t g_rng = 0x9e3779b97f4a7c15ULL;
static float rand_u01(void) {
    uint64_t x = g_rng;
    x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
    g_rng = x;
    return (float)((x * 2685821657736338717ULL) >> 40) * (1.0f / 16777216.0f);
}

typedef struct { int32_t id; float p; } cand_t;
static int cmp_cand_desc(const void *a, const void *b) {
    float pa = ((const cand_t *)a)->p, pb = ((const cand_t *)b)->p;
    return (pb > pa) - (pb < pa);
}

static int32_t sample_logits(const float *logits, uint32_t n, float temp, float top_p) {
    if (temp <= 1e-5f) {
        int32_t bi = 0; float bv = logits[0];
        for (uint32_t i = 1; i < n; i++) {
            if (logits[i] > bv) { bv = logits[i]; bi = (int32_t)i; }
        }
        return bi;
    }
    /* Top-64 shortlist -> softmax -> nucleus top_p */
    cand_t top[64];
    int k = 64;
    for (int i = 0; i < k; i++) { top[i].id = 0; top[i].p = -1e30f; }
    for (uint32_t i = 0; i < n; i++) {
        float v = logits[i];
        if (v > top[k - 1].p) {
            int pos = k - 1;
            while (pos > 0 && v > top[pos - 1].p) { top[pos] = top[pos - 1]; pos--; }
            top[pos].id = (int32_t)i; top[pos].p = v;
        }
    }
    float max_l = top[0].p;
    float inv_t = 1.0f / temp;
    float sum = 0.0f;
    for (int i = 0; i < k; i++) {
        top[i].p = expf((top[i].p - max_l) * inv_t);
        sum += top[i].p;
    }
    for (int i = 0; i < k; i++) top[i].p /= sum;
    qsort(top, (size_t)k, sizeof(cand_t), cmp_cand_desc);
    float cum = 0.0f;
    int cut = k;
    for (int i = 0; i < k; i++) {
        cum += top[i].p;
        if (cum >= top_p) { cut = i + 1; break; }
    }
    float r = rand_u01() * cum;
    float acc = 0.0f;
    for (int i = 0; i < cut; i++) {
        acc += top[i].p;
        if (r <= acc) return top[i].id;
    }
    return top[0].id;
}

static void handle_generate(int fd, gzla_qwen4_t *model, const char *model_id,
                            const char *body, bool is_chat) {
    char *prompt = (char *)calloc(1, 65536);
    if (!prompt) { send_json(fd, 500, "Internal Server Error", "{\"error\":\"oom\"}"); return; }

    if (is_chat) {
        if (build_chatml_prompt(body, prompt, 65536) == 0) {
            free(prompt);
            send_json(fd, 400, "Bad Request", "{\"error\":\"missing messages\"}");
            return;
        }
    } else {
        const char *pp = json_find_key(body, "prompt");
        if (!pp || !json_parse_str(pp, prompt, 65536)) {
            free(prompt);
            send_json(fd, 400, "Bad Request", "{\"error\":\"missing prompt\"}");
            return;
        }
    }

    int max_tokens = (int)json_get_num(body, "max_tokens", 128);
    if (max_tokens <= 0) max_tokens = 128;
    if (max_tokens > 2048) max_tokens = 2048;
    float temp  = (float)json_get_num(body, "temperature", 0.0);
    float top_p = (float)json_get_num(body, "top_p", 0.95);
    bool stream = json_get_bool(body, "stream", false);

    int32_t *toks = (int32_t *)malloc(2048 * sizeof(int32_t));
    int n_prompt = gzla_gguf_encode_simple(&model->gguf, prompt, toks, 2048);
    free(prompt);
    if (n_prompt <= 0) {
        free(toks);
        send_json(fd, 400, "Bad Request", "{\"error\":\"empty prompt\"}");
        return;
    }

    int32_t im_end = gzla_gguf_find_token(&model->gguf, "<|im_end|>");
    int32_t eos    = model->hp.eos_token_id;

    gzla_qwen4_reset(model);
    double t_pf0 = now_sec();
    int32_t next_tok = -1;
    for (int i = 0; i < n_prompt; i++) {
        bool last = (i == n_prompt - 1);
        if (last && temp <= 1e-5f) {
            next_tok = gzla_qwen4_forward_argmax(model, toks[i]);
        } else {
            const float *logits = gzla_qwen4_forward(model, toks[i], last);
            if (last && logits) next_tok = sample_logits(logits, model->hp.vocab_size, temp, top_p);
        }
    }
    double t_pf = now_sec() - t_pf0;
    free(toks);

    long now_ts = (long)time(NULL);
    char *out_buf = (char *)calloc(1, 131072);
    size_t out_len = 0;
    const char *finish_reason = "length";

    if (stream) send_sse_headers(fd);

    double t_dec0 = now_sec();
    int n_gen = 0;
    for (int step = 0; step < max_tokens; step++) {
        if (next_tok < 0 || next_tok == eos || (im_end >= 0 && next_tok == im_end)) {
            finish_reason = "stop";
            break;
        }
        char piece[256];
        size_t plen = gzla_gguf_decode_token(&model->gguf, next_tok, piece, sizeof(piece));
        n_gen++;
        if (stream) {
            char esc[1024], chunk[2048];
            json_escape(piece, plen, esc, sizeof(esc));
            if (is_chat) {
                snprintf(chunk, sizeof(chunk),
                    "data: {\"id\":\"gzla-%ld\",\"object\":\"chat.completion.chunk\",\"created\":%ld,"
                    "\"model\":\"%s\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"%s\"},\"finish_reason\":null}]}\n\n",
                    now_ts, now_ts, model_id, esc);
            } else {
                snprintf(chunk, sizeof(chunk),
                    "data: {\"id\":\"gzla-%ld\",\"object\":\"text_completion\",\"created\":%ld,"
                    "\"model\":\"%s\",\"choices\":[{\"index\":0,\"text\":\"%s\",\"finish_reason\":null}]}\n\n",
                    now_ts, now_ts, model_id, esc);
            }
            if (send_all(fd, chunk, strlen(chunk)) < 0) break;
        } else if (out_len + plen + 1 < 131072) {
            memcpy(out_buf + out_len, piece, plen);
            out_len += plen;
            out_buf[out_len] = '\0';
        }
        if (step + 1 >= max_tokens) break;
        if (temp <= 1e-5f) {
            next_tok = gzla_qwen4_forward_argmax(model, next_tok);
        } else {
            const float *logits = gzla_qwen4_forward(model, next_tok, true);
            next_tok = logits ? sample_logits(logits, model->hp.vocab_size, temp, top_p) : -1;
        }
    }
    double t_dec = now_sec() - t_dec0;
    double pf_tps = (t_pf > 0) ? (n_prompt / t_pf) : 0.0;
    double dec_tps = (t_dec > 0 && n_gen > 1) ? ((n_gen - 1) / t_dec) : 0.0;

    if (stream) {
        char fin[512];
        if (is_chat) {
            snprintf(fin, sizeof(fin),
                "data: {\"id\":\"gzla-%ld\",\"object\":\"chat.completion.chunk\",\"created\":%ld,"
                "\"model\":\"%s\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"%s\"}]}\n\n"
                "data: [DONE]\n\n",
                now_ts, now_ts, model_id, finish_reason);
        } else {
            snprintf(fin, sizeof(fin),
                "data: {\"id\":\"gzla-%ld\",\"object\":\"text_completion\",\"created\":%ld,"
                "\"model\":\"%s\",\"choices\":[{\"index\":0,\"text\":\"\",\"finish_reason\":\"%s\"}]}\n\n"
                "data: [DONE]\n\n",
                now_ts, now_ts, model_id, finish_reason);
        }
        send_all(fd, fin, strlen(fin));
    } else {
        char *esc = (char *)malloc(out_len * 6 + 64);
        char *resp = (char *)malloc(out_len * 6 + 2048);
        json_escape(out_buf, out_len, esc, out_len * 6 + 64);
        if (is_chat) {
            snprintf(resp, out_len * 6 + 2048,
                "{\"id\":\"gzla-%ld\",\"object\":\"chat.completion\",\"created\":%ld,\"model\":\"%s\","
                "\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\"%s\"},\"finish_reason\":\"%s\"}],"
                "\"usage\":{\"prompt_tokens\":%d,\"completion_tokens\":%d,\"total_tokens\":%d},"
                "\"timings\":{\"prompt_per_second\":%.2f,\"predicted_per_second\":%.2f}}",
                now_ts, now_ts, model_id, esc, finish_reason,
                n_prompt, n_gen, n_prompt + n_gen, pf_tps, dec_tps);
        } else {
            snprintf(resp, out_len * 6 + 2048,
                "{\"id\":\"gzla-%ld\",\"object\":\"text_completion\",\"created\":%ld,\"model\":\"%s\","
                "\"choices\":[{\"index\":0,\"text\":\"%s\",\"finish_reason\":\"%s\"}],"
                "\"usage\":{\"prompt_tokens\":%d,\"completion_tokens\":%d,\"total_tokens\":%d},"
                "\"timings\":{\"prompt_per_second\":%.2f,\"predicted_per_second\":%.2f}}",
                now_ts, now_ts, model_id, esc, finish_reason,
                n_prompt, n_gen, n_prompt + n_gen, pf_tps, dec_tps);
        }
        send_json(fd, 200, "OK", resp);
        free(esc);
        free(resp);
    }
    printf("[serve] %s prompt=%d (%.1f tok/s) gen=%d (%.2f tok/s) stream=%d\n",
           is_chat ? "chat" : "comp", n_prompt, pf_tps, n_gen, dec_tps, stream ? 1 : 0);
    fflush(stdout);
    free(out_buf);
}

int gzla_server_run(gzla_qwen4_t *model, const char *model_id, const char *host, int port) {
    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = on_sigint;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = 0; /* no SA_RESTART so SIGINT/SIGTERM interrupts accept() cleanly */
    sigaction(SIGINT, &sa, NULL);
    sigaction(SIGTERM, &sa, NULL);

    int sfd = socket(AF_INET, SOCK_STREAM, 0);
    if (sfd < 0) { perror("socket"); return -1; }
    int opt = 1;
    setsockopt(sfd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_port = htons((uint16_t)port);
    if (inet_pton(AF_INET, host, &addr.sin_addr) <= 0) addr.sin_addr.s_addr = INADDR_ANY;

    if (bind(sfd, (struct sockaddr *)&addr, sizeof(addr)) < 0) { perror("bind"); close(sfd); return -1; }
    if (listen(sfd, 16) < 0) { perror("listen"); close(sfd); return -1; }

    printf("[serve] Gorgonzola bare-metal /dev/kfd OpenAI server listening on http://%s:%d (model=%s)\n",
           host, port, model_id);
    fflush(stdout);

    size_t req_cap = 262144;
    char *req = (char *)malloc(req_cap);
    while (!g_stop) {
        int cfd = accept(sfd, NULL, NULL);
        if (cfd < 0) {
            if (errno == EINTR) continue;
            break;
        }
        size_t total = 0, hdr_end = 0, content_len = 0;
        while (total + 1 < req_cap) {
            ssize_t n = recv(cfd, req + total, req_cap - 1 - total, 0);
            if (n <= 0) break;
            total += (size_t)n;
            req[total] = '\0';
            if (!hdr_end) {
                char *sep = strstr(req, "\r\n\r\n");
                if (sep) {
                    hdr_end = (size_t)(sep - req) + 4;
                    const char *cl = strcasestr(req, "Content-Length:");
                    if (cl && cl < sep) content_len = (size_t)strtoull(cl + 15, NULL, 10);
                }
            }
            if (hdr_end && total >= hdr_end + content_len) break;
        }
        if (total == 0) { close(cfd); continue; }

        char method[16] = {0}, path[256] = {0};
        sscanf(req, "%15s %255s", method, path);
        const char *body = hdr_end ? (req + hdr_end) : "";

        if (strcmp(method, "OPTIONS") == 0) {
            const char *opt_resp = "HTTP/1.1 204 No Content\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Headers: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nConnection: close\r\n\r\n";
            send_all(cfd, opt_resp, strlen(opt_resp));
        } else if (strcmp(method, "GET") == 0 && strcmp(path, "/health") == 0) {
            send_json(cfd, 200, "OK", "{\"status\":\"ok\",\"engine\":\"gorgonzola\",\"backend\":\"dev-kfd-baremetal\"}");
        } else if (strcmp(method, "GET") == 0 && strcmp(path, "/v1/models") == 0) {
            char mresp[512];
            snprintf(mresp, sizeof(mresp),
                "{\"object\":\"list\",\"data\":[{\"id\":\"%s\",\"object\":\"model\",\"owned_by\":\"gorgonzola\"}]}",
                model_id);
            send_json(cfd, 200, "OK", mresp);
        } else if (strcmp(method, "POST") == 0 && strcmp(path, "/v1/chat/completions") == 0) {
            handle_generate(cfd, model, model_id, body, true);
        } else if (strcmp(method, "POST") == 0 && strcmp(path, "/v1/completions") == 0) {
            handle_generate(cfd, model, model_id, body, false);
        } else {
            send_json(cfd, 404, "Not Found", "{\"error\":\"not found\"}");
        }
        close(cfd);
    }
    free(req);
    close(sfd);
    return 0;
}
