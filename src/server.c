#define _GNU_SOURCE
#include "server.h"

#include <arpa/inet.h>
#include <ctype.h>
#include <errno.h>
#include <math.h>
#include <netinet/in.h>
#include <poll.h>
#include <signal.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <time.h>
#include <unistd.h>

static volatile sig_atomic_t g_stop = 0;
static void on_sigint(int sig) { (void)sig; g_stop = 1; }

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

typedef struct {
    int fd;
    bool peer_gone;
    bool loopback, allow_half_close, stream_started;
    double send_wait_left, deadline, next_heartbeat;
} connection_t;

static ssize_t send_all(connection_t *conn, const void *buf, size_t len) {
    if (conn->peer_gone) return -1;
    const uint8_t *p = (const uint8_t *)buf;
    size_t sent = 0;
    while (sent < len && !g_stop) {
        double remaining = conn->deadline ? conn->deadline - now_sec() : INFINITY;
        if (remaining <= 0) { conn->peer_gone = true; return -1; }
        ssize_t n = send(conn->fd, p + sent, len - sent, MSG_NOSIGNAL | MSG_DONTWAIT);
        if (n <= 0) {
            if (n < 0 && errno == EINTR && !g_stop) continue;
            /* SO_SNDTIMEO restarts after partial writes. Charge only time
             * blocked on output against one budget for the whole response. */
            if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK) && conn->send_wait_left > 0) {
                struct pollfd out = { .fd = conn->fd, .events = POLLOUT };
                double start = now_sec();
                int rc = poll(&out, 1, (int)ceil(fmin(remaining, conn->send_wait_left) * 1000));
                int err = errno;
                conn->send_wait_left -= now_sec() - start;
                if ((rc > 0 && out.revents == POLLOUT) || (rc < 0 && err == EINTR)) continue;
            }
            conn->peer_gone = true;
            return -1;
        }
        sent += (size_t)n;
    }
    return sent == len ? (ssize_t)sent : -1;
}

#define CORS_ORIGIN "Access-Control-Allow-Origin: *\r\n"

static void send_json(connection_t *conn, int status, const char *status_text, const char *body) {
    size_t blen = strlen(body);
    char hdr[512];
    int hlen = snprintf(hdr, sizeof(hdr),
        "HTTP/1.1 %d %s\r\n"
        "Content-Type: application/json\r\n"
        "Content-Length: %zu\r\n"
        "%sConnection: close\r\n\r\n",
        status, status_text, blen, conn->loopback ? CORS_ORIGIN : "");
    send_all(conn, hdr, (size_t)hlen);
    send_all(conn, body, blen);
}

static void send_error_json(connection_t *conn, int status, const char *status_text, const char *msg, const char *type) {
    char body[512];
    snprintf(body, sizeof(body),
             "{\"error\":{\"message\":\"%s\",\"type\":\"%s\"}}", msg, type);
    send_json(conn, status, status_text, body);
}

static void send_sse_headers(connection_t *conn) {
    char hdr[256];
    int len = snprintf(hdr, sizeof(hdr),
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: text/event-stream\r\n"
        "Cache-Control: no-cache\r\n"
        "%sConnection: close\r\n\r\n", conn->loopback ? CORS_ORIGIN : "");
    send_all(conn, hdr, (size_t)len);
    conn->stream_started = true;
    conn->next_heartbeat = now_sec() + 5.0;
}

/* Only called after a complete, length-delimited request. No pipelining:
 * check for delayed bytes too. A read FIN normally cancels at this boundary.
 * In half-close mode rely on RST, failed writes and an absolute deadline. */
static bool disconnected(connection_t *conn) {
    if (conn->peer_gone) return true;
    double now = now_sec();
    struct pollfd p = { .fd = conn->fd, .events = POLLIN | POLLRDHUP };
    int rc = poll(&p, 1, 0);
    if ((conn->deadline && now >= conn->deadline) || (rc < 0 && errno != EINTR) ||
        (p.revents & (POLLHUP | POLLERR | POLLNVAL))) return conn->peer_gone = true;
    if (p.revents & (POLLIN | POLLRDHUP)) {
        char extra[4096];
        ssize_t n = recv(conn->fd, extra, sizeof(extra), MSG_DONTWAIT);
        if (n > 0 && !conn->stream_started)
            send_error_json(conn, 400, "Bad Request", "pipelining unsupported", "invalid_request_error");
        if (n > 0 || (!n && !conn->allow_half_close) ||
            (n < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR))
            return conn->peer_gone = true;
    }
    if (conn->allow_half_close && conn->stream_started && now >= conn->next_heartbeat) {
        static const char heartbeat[] = ": keepalive\n\n";
        if (send_all(conn, heartbeat, sizeof(heartbeat) - 1) < 0) return true;
        conn->next_heartbeat = now + 5.0;
    }
    return false;
}

/* Return bytes consumed. A non-final SSE chunk leaves at most three bytes
 * of a partial UTF-8 sequence for the next token. Replace malformed input
 * and any unfinished final character with U+FFFD. */
static size_t json_escape(const char *src, size_t slen, char *dst, size_t dcap, bool final) {
    if (dcap == 0) return 0;
    size_t i = 0, o = 0;
    for (; i < slen && o + 8 < dcap; i++) {
        unsigned char c = (unsigned char)src[i];
        if (c == '"')       { dst[o++] = '\\'; dst[o++] = '"'; }
        else if (c == '\\') { dst[o++] = '\\'; dst[o++] = '\\'; }
        else if (c == '\n') { dst[o++] = '\\'; dst[o++] = 'n'; }
        else if (c == '\r') { dst[o++] = '\\'; dst[o++] = 'r'; }
        else if (c == '\t') { dst[o++] = '\\'; dst[o++] = 't'; }
        else if (c == '\b') { dst[o++] = '\\'; dst[o++] = 'b'; }
        else if (c == '\f') { dst[o++] = '\\'; dst[o++] = 'f'; }
        else if (c < 0x20)  { o += (size_t)snprintf(dst + o, dcap - o, "\\u%04x", c); }
        else if (c < 0x80)  { dst[o++] = (char)c; }
        else {
            size_t width = c < 0xc2 || c > 0xf4 ? 0 : c < 0xe0 ? 2 : c < 0xf0 ? 3 : 4;
            size_t n = 1;
            while (n < width && i + n < slen) {
                unsigned char b = (unsigned char)src[i + n];
                if ((b & 0xc0) != 0x80) break;
                /* Exclude overlong encodings, surrogate halves and values above U+10FFFF. */
                if (n == 1 && ((c == 0xe0 && b < 0xa0) || (c == 0xed && b >= 0xa0) ||
                               (c == 0xf0 && b < 0x90) || (c == 0xf4 && b >= 0x90))) break;
                ++n;
            }
            if (n == width) {
                memcpy(dst + o, src + i, n);
                o += n;
            } else if (!final && n < width && i + n == slen) {
                break;
            } else {
                memcpy(dst + o, "\\ufffd", 6);
                o += 6;
            }
            i += n - 1;
        }
    }
    dst[o] = '\0';
    return i;
}

/* ======================================================================
 * String- and depth-aware JSON helpers (safe on 256K-1M needle prompts!)
 * ====================================================================== */

static const char *json_skip_ws(const char *p) {
    while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') p++;
    return p;
}

static int hex_val(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
    if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
    return -1;
}

static bool parse_hex4(const char *p, uint32_t *out) {
    uint32_t v = 0;
    for (int i = 0; i < 4; i++) {
        int h = hex_val(p[i]);
        if (h < 0) return false;
        v = (v << 4) | (uint32_t)h;
    }
    *out = v;
    return true;
}

/* Count all decoded bytes even when skipping a value or scanning an unknown
 * member name longer than the lookup buffer. Never match a prefix. */
static const char *json_read_string(const char *p, char *out, size_t cap, size_t *len, bool member) {
    if (!p || *p++ != '"') return NULL;
    size_t n = 0;
    while (*p != '"') {
        char c = *p++;
        if ((unsigned char)c < 32) return NULL;
        if (c == '\\') {
            c = *p++;
            switch (c) {
            case '"': case '\\': case '/': break;
            case 'n': c = '\n'; break;
            case 'r': c = '\r'; break;
            case 't': c = '\t'; break;
            case 'b': c = '\b'; break;
            case 'f': c = '\f'; break;
            case 'u': {
                uint32_t cp;
                /* Values feed NUL-terminated APIs. Keys use explicit lengths. */
                if (!parse_hex4(p, &cp) || (!cp && !member)) return NULL;
                p += 4;
                if (cp >= 0xd800 && cp <= 0xdbff) {
                    uint32_t lo;
                    if (p[0] != '\\' || p[1] != 'u' || !parse_hex4(p + 2, &lo) ||
                        lo < 0xdc00 || lo > 0xdfff) return NULL;
                    p += 6;
                    cp = 0x10000 + ((cp - 0xd800) << 10) + (lo - 0xdc00);
                } else if (cp >= 0xdc00 && cp <= 0xdfff) return NULL;
                if (cp < 0x80) {
                    c = (char)cp;
                    break;
                }
                size_t width = cp < 0x800 ? 2 : cp < 0x10000 ? 3 : 4;
                if (n + width <= cap) {
                    for (size_t i = width - 1; i; --i) {
                        out[n + i] = (char)(0x80 | (cp & 63));
                        cp >>= 6;
                    }
                    out[n] = (char)((width == 2 ? 0xc0 : width == 3 ? 0xe0 : 0xf0) | cp);
                }
                n += width;
                continue;
            }
            default: return NULL;
            }
        }
        if (n < cap) out[n] = c;
        ++n;
    }
    if (len) *len = n;
    return p + 1;
}

static const char *json_parse_str_len(const char *p, char *out, size_t cap, size_t *out_len) {
    size_t len;
    const char *end = json_read_string(p, out, cap, &len, false);
    if (!end || len >= cap) return NULL;
    out[len] = '\0';
    if (out_len) *out_len = len;
    return end;
}

static const char *json_parse_str(const char *p, char *out, size_t cap) {
    return json_parse_str_len(p, out, cap, NULL);
}

/* Use one set of recognized names for lookup and per-object duplicate checks. */
typedef enum {
    KEY_UNKNOWN, KEY_PROMPT, KEY_MESSAGES, KEY_ROLE, KEY_CONTENT, KEY_TEXT,
    KEY_REASONING_EFFORT, KEY_CHAT_TEMPLATE_KWARGS, KEY_ENABLE_THINKING, KEY_THINKING,
    KEY_MAX_TOKENS, KEY_MAX_COMPLETION_TOKENS, KEY_TEMPERATURE, KEY_TOP_P,
    KEY_STREAM, KEY_STREAM_OPTIONS, KEY_INCLUDE_USAGE, KEY_STOP, KEY_COUNT
} json_key_t;

static const char *json_member(const char *p, json_key_t *key) {
    static const char names[KEY_COUNT][32] = {
        [KEY_PROMPT] = "prompt", [KEY_MESSAGES] = "messages", [KEY_ROLE] = "role",
        [KEY_CONTENT] = "content", [KEY_TEXT] = "text", [KEY_REASONING_EFFORT] = "reasoning_effort",
        [KEY_CHAT_TEMPLATE_KWARGS] = "chat_template_kwargs", [KEY_ENABLE_THINKING] = "enable_thinking",
        [KEY_THINKING] = "thinking", [KEY_MAX_TOKENS] = "max_tokens",
        [KEY_MAX_COMPLETION_TOKENS] = "max_completion_tokens", [KEY_TEMPERATURE] = "temperature",
        [KEY_TOP_P] = "top_p", [KEY_STREAM] = "stream", [KEY_STREAM_OPTIONS] = "stream_options",
        [KEY_INCLUDE_USAGE] = "include_usage", [KEY_STOP] = "stop",
    };
    char name[sizeof(names[0])];
    size_t len;
    p = json_read_string(p, name, sizeof(name), &len, true);
    if (!p || *(p = json_skip_ws(p)) != ':') return NULL;
    *key = KEY_UNKNOWN;
    for (unsigned i = 1; i < KEY_COUNT; ++i) {
        if (len == strlen(names[i]) && !memcmp(name, names[i], len)) {
            *key = (json_key_t)i;
            break;
        }
    }
    return json_skip_ws(p + 1);
}

static const char *json_value(const char *p, unsigned depth) {
    if (depth > 64) return NULL;
    p = json_skip_ws(p);
    if (*p == '"') return json_read_string(p, NULL, 0, NULL, false);
    if (*p == '{' || *p == '[') {
        char close = *p == '{' ? '}' : ']';
        p = json_skip_ws(p + 1);
        if (*p == close) return p + 1;
        _Static_assert(KEY_COUNT <= 32, "JSON member set exceeds bit mask");
        uint32_t seen = 0;
        for (;;) {
            if (close == '}') {
                json_key_t key;
                p = json_member(p, &key);
                if (!p) return NULL;
                uint32_t bit = key == KEY_UNKNOWN ? 0 : UINT32_C(1) << key;
                if (seen & bit) return NULL;
                seen |= bit;
            }
            const char *end = json_value(p, depth + 1);
            if (!end || end <= p) return NULL;
            p = json_skip_ws(end);
            if (*p == close) return p + 1;
            if (*p != ',') return NULL;
            p = json_skip_ws(p + 1);
        }
    }
    if (!strncmp(p, "true", 4) || !strncmp(p, "null", 4)) return p + 4;
    if (!strncmp(p, "false", 5)) return p + 5;
    if (*p == '-') ++p;
    if (!isdigit((unsigned char)*p)) return NULL;
    if (*p == '0') ++p;
    else while (isdigit((unsigned char)*p)) ++p;
    if (*p == '.') {
        ++p;
        if (!isdigit((unsigned char)*p)) return NULL;
        while (isdigit((unsigned char)*p)) ++p;
    }
    if (*p == 'e' || *p == 'E') {
        ++p;
        if (*p == '+' || *p == '-') ++p;
        if (!isdigit((unsigned char)*p)) return NULL;
        while (isdigit((unsigned char)*p)) ++p;
    }
    return p;
}

static const char *json_skip_value(const char *p) {
    const char *end = json_value(p, 0);
    return end && end > p && strchr(",}] \t\r\n", *end) ? end : NULL;
}

static bool valid_request_json(const char *body) {
    if (!body || *json_skip_ws(body) != '{') return false;
    const char *end = json_skip_value(body);
    return end && !*json_skip_ws(end);
}

/* Find a direct member of an already validated JSON object. */
static const char *json_find_key_obj(const char *json, json_key_t key) {
    if (!json || *(json = json_skip_ws(json)) != '{') return NULL;
    const char *p = json_skip_ws(json + 1);
    while (*p != '}') {
        json_key_t found;
        p = json_member(p, &found);
        if (!p || found == key) return p;
        p = json_skip_value(p);
        if (!p || *(p = json_skip_ws(p)) != ',') break;
        p = json_skip_ws(p + 1);
    }
    return NULL;
}

static bool json_get_bool(const char *json, json_key_t key, bool defv) {
    const char *p = json_find_key_obj(json, key);
    if (!p) return defv;
    if (strncmp(p, "true", 4) == 0) return true;
    if (strncmp(p, "false", 5) == 0) return false;
    return defv;
}

static double json_get_num(const char *json, json_key_t key, double defv) {
    const char *p = json_find_key_obj(json, key);
    if (!p) return defv;
    char *end = NULL;
    double v = strtod(p, &end);
    return (end != p && isfinite(v)) ? v : defv;
}

/* DS4.1-1214 in thinking mode defaults to a budget of 75. Retain the
 * server's off/disabled aliases as well as the template's "none". */
static int reasoning_budget(const char *body) {
    const char *kw = json_find_key_obj(body, KEY_CHAT_TEMPLATE_KWARGS);
    const char *p = json_find_key_obj(body, KEY_REASONING_EFFORT);
    if (!p) p = json_find_key_obj(kw, KEY_REASONING_EFFORT);
    int budget = 75;
    bool enabled = true;
    if (p && *p == '"') {
        char buf[32];
        if (json_parse_str(p, buf, sizeof(buf))) {
            if (!strcasecmp(buf, "off") || !strcasecmp(buf, "none") ||
                !strcasecmp(buf, "disabled") || !strcmp(buf, "0")) enabled = false;
            if (!strcasecmp(buf, "minimal") || !strcasecmp(buf, "low")) budget = 50;
            if (!strcasecmp(buf, "max")) budget = 100;
        }
    } else if (p) {
        if (!strncmp(p, "false", 5)) enabled = false;
        char *end;
        long n = strtol(p, &end, 10);
        if (n >= 1 && n <= 100 && strchr(",} \r\n\t", *end)) budget = (int)n;
    }
    enabled = json_get_bool(body, KEY_ENABLE_THINKING, enabled);
    enabled = json_get_bool(kw, KEY_ENABLE_THINKING, enabled);
    enabled = json_get_bool(body, KEY_THINKING, enabled);
    enabled = json_get_bool(kw, KEY_THINKING, enabled);
    return enabled ? budget : 0;
}

bool gzla_server_thinking_disabled(const char *body) {
    return valid_request_json(body) && !reasoning_budget(body);
}

/* Parse either a JSON string or an OpenAI multimodal content array [{"type":"text","text":"..."}] */
static size_t parse_message_content(const char *cp, char *out, size_t cap) {
    if (!cap) return 0;
    out[0] = '\0';
    if (!cp) return 0;
    if (*cp == '"') {
        size_t len = 0;
        json_parse_str_len(cp, out, cap, &len);
        return len;
    }
    if (*cp == '[') {
        const char *p = cp + 1;
        size_t o = 0;
        bool first = true;
        while (*p) {
            p = json_skip_ws(p);
            if (!*p || *p == ']') break;
            if (*p == ',') { p++; continue; }
            if (*p == '{') {
                const char *tp = json_find_key_obj(p, KEY_TEXT);
                if (tp && *tp == '"' && o + 1 < cap) {
                    if (!first && o + 2 < cap) { out[o++] = '\n'; out[o++] = '\n'; }
                    first = false;
                    size_t plen = 0;
                    json_parse_str_len(tp, out + o, cap - o, &plen);
                    o += plen;
                }
            }
            p = json_skip_value(p);
            if (!p) return 0;
        }
        out[o] = '\0';
        return o;
    }
    return 0;
}

#define DS_BOS  "<\xef\xbd\x9c" "begin\xe2\x96\x81of\xe2\x96\x81sentence\xef\xbd\x9c>"
#define DS_EOS  "<\xef\xbd\x9c" "end\xe2\x96\x81of\xe2\x96\x81sentence\xef\xbd\x9c>"
#define DS_USER "<\xef\xbd\x9c" "User\xef\xbd\x9c>"
#define DS_ASST "<\xef\xbd\x9c" "Assistant\xef\xbd\x9c>"

#define DS_SYSTEM "<｜System｜>"

/* Keep literal text spans separate from template controls all the way
 * through tokenization, as in encoding.py tokenize_prompt(). */
typedef struct {
    char *buf;
    size_t cap, len, plain;
    const gzla_gguf_t *vocab;
    int32_t *ids;
    int limit, n;
} prompt_t;

static bool append_text(prompt_t *w, const char *s, size_t n) {
    if (n >= w->cap - w->len) return false;
    memcpy(w->buf + w->len, s, n);
    w->len += n;
    w->buf[w->len] = '\0';
    return true;
}

static bool append_control(prompt_t *w, const char *marker) {
    if (w->ids) {
        int n = gzla_gguf_encode_text(w->vocab, w->buf + w->plain, w->len - w->plain,
                                      w->ids + w->n, w->limit - w->n);
        if (n < 0) { w->n = n; return false; }
        w->n += n;
        if (w->n >= w->limit) { w->n = -ENOSPC; return false; }
        int32_t id = gzla_gguf_find_token(w->vocab, marker);
        if (!gzla_gguf_is_special(w->vocab, id)) return false;
        w->ids[w->n++] = id;
    }
    if (!append_text(w, marker, strlen(marker))) return false;
    w->plain = w->len;
    return true;
}

static bool render_prompt(prompt_t *w, const char *body) {
    if (!valid_request_json(body) || !w->buf || !w->cap) return false;
    const char *msgs = json_find_key_obj(body, KEY_MESSAGES);
    if (!msgs || *msgs != '[' || !append_control(w, DS_BOS)) return false;
    int budget = reasoning_budget(body);
    if (budget) {
        char prefix[128];
        int n = snprintf(prefix, sizeof(prefix),
                         "Reasoning Effort: %d (range 1-100, the higher the value, the more thorough the reasoning)\n\n",
                         budget);
        if (!append_control(w, DS_SYSTEM) || !append_text(w, prefix, (size_t)n)) return false;
    }

    size_t ccap = strlen(body) + 1;
    char *content = malloc(ccap);
    if (!content) return false;
    bool ok = true, first = true, prev_user = false, have_user = false;
    const char *p = json_skip_ws(msgs + 1);
    while (ok && *p != ']') {
        char role[64];
        const char *rp = json_find_key_obj(p, KEY_ROLE);
        if (!rp || !json_parse_str(rp, role, sizeof(role)) || !role[0]) { ok = false; break; }
        size_t len = parse_message_content(json_find_key_obj(p, KEY_CONTENT), content, ccap);
        if (!strcmp(role, "system") || !strcmp(role, "developer")) {
            ok = ((first && budget) || append_control(w, DS_SYSTEM)) && append_text(w, content, len);
            prev_user = false;
        } else if (!strcmp(role, "assistant")) {
            const char *ans = content;
            if (!strncmp(content, "<think>", 7)) {
                const char *close = strstr(content + 7, "</think>");
                if (close) ans = close + 8;
                while (*ans == '\n' || *ans == '\r') ++ans;
            }
            ok = append_control(w, DS_ASST) && append_control(w, "</think>") &&
                 append_text(w, ans, len - (size_t)(ans - content)) && append_control(w, DS_EOS);
            prev_user = false;
        } else {
            ok = (prev_user ? append_text(w, "\n\n", 2) : append_control(w, DS_USER)) &&
                 append_text(w, content, len);
            have_user = prev_user = true;
        }
        first = false;
        p = json_skip_ws(json_skip_value(p));
        if (*p == ',') p = json_skip_ws(p + 1);
    }
    free(content);
    return ok && have_user && append_control(w, DS_ASST) && append_control(w, budget ? "<think>" : "</think>");
}

size_t gzla_server_build_prompt(const char *body, char *out, size_t cap) {
    prompt_t w = {.buf = out, .cap = cap};
    return render_prompt(&w, body) ? w.len : 0;
}

int gzla_server_encode_chat(const gzla_gguf_t *g, const char *body, char *out, size_t cap,
                            int32_t *ids, int limit) {
    if (!g || !ids || limit < 0) return -EINVAL;
    prompt_t w = {.buf = out, .cap = cap, .vocab = g, .ids = ids, .limit = limit};
    if (!render_prompt(&w, body)) return w.n < 0 ? w.n : -EINVAL;
    return w.n;
}

/* Parse OpenAI "stop" field (either string or array of strings) */
bool gzla_server_parse_stops(const char *body, gzla_stop_list_t *stops) {
    memset(stops, 0, sizeof(*stops));
    if (!valid_request_json(body)) return false;
    const char *p = json_find_key_obj(body, KEY_STOP);
    if (!p || !strncmp(p, "null", 4)) return true;
    bool list = *p == '[';
    if (list) p = json_skip_ws(p + 1);
    for (int i = 0; !list || *p != ']'; ++i) {
        if (i >= GZLA_MAX_STOPS || *p != '"') return false;
        size_t len;
        p = json_parse_str_len(p, stops->seqs[stops->count], GZLA_MAX_STOP_LEN, &len);
        if (!p) return false;
        if (len) {
            stops->lens[stops->count++] = len;
            if (len > stops->max_len) stops->max_len = len;
        }
        if (!list) break;
        p = json_skip_ws(p);
        if (*p == ',') p = json_skip_ws(p + 1);
    }
    return true;
}

/* Return true if any stop sequence occurs in buf[0..len]; sets *match_pos_out to earliest offset. */
bool gzla_server_check_stop(const char *buf, size_t len, const gzla_stop_list_t *stops,
                            size_t *match_pos_out) {
    if (!stops || stops->count <= 0 || len == 0) return false;
    bool found = false;
    size_t best = len;
    for (int i = 0; i < stops->count; i++) {
        size_t slen = stops->lens[i];
        if (slen == 0 || slen > len) continue;
        const char *seq = stops->seqs[i];
        for (size_t pos = 0; pos + slen <= len; pos++) {
            if (pos >= best) break;
            if (buf[pos] == seq[0] && memcmp(buf + pos, seq, slen) == 0) {
                best = pos;
                found = true;
                break;
            }
        }
    }
    if (found && match_pos_out) *match_pos_out = best;
    return found;
}

/* Longest suffix that could still become a complete delimiter. */
static size_t prefix_holdback(const char *buf, size_t len, const char *seq, size_t slen) {
    if (slen <= 1) return 0;
    size_t h = len < slen - 1 ? len : slen - 1;
    for (; h > 0; h--) {
        if (memcmp(buf + len - h, seq, h) == 0) return h;
    }
    return 0;
}

/* A GPT-2 byte token can end partway through a UTF-8 character. */
static size_t utf8_complete_prefix(const char *buf, size_t len) {
    size_t i = len;
    while (i && len - i < 3) {
        unsigned char c = (unsigned char)buf[--i];
        if ((c & 0xc0) == 0x80) continue;
        if (c < 0xc2 || c > 0xf4) break;
        size_t width = c < 0xe0 ? 2 : c < 0xf0 ? 3 : 4;
        if (len - i < width) return i;
        break;
    }
    return len;
}

size_t gzla_server_stop_holdback(const char *buf, size_t len, const gzla_stop_list_t *stops) {
    if (!stops || stops->count <= 0 || len == 0) return 0;
    size_t max_hold = 0;
    for (int i = 0; i < stops->count; i++) {
        size_t h = prefix_holdback(buf, len, stops->seqs[i], stops->lens[i]);
        if (h > max_hold) max_hold = h;
    }
    return max_hold;
}

gzla_chat_phase_t gzla_server_chat_begin(const char *prompt, size_t len) {
    /* Only an open tag in the generation prefix counts, never user/history
     * text or the already closed block used by reasoning_effort=none. */
    static const char suffix[] = DS_ASST "<think>";
    while (len && isspace((unsigned char)prompt[len - 1])) len--;
    size_t n = sizeof(suffix) - 1;
    return len >= n && !memcmp(prompt + len - n, suffix, n)
        ? GZLA_CHAT_PREFILLED : GZLA_CHAT_START;
}

/* Parse only a leading DeepSeek reasoning block. Once the answer starts, tags
 * in code, JSON or prose are literal. Work on decoded bytes so a single
 * special token and a tag split over any number of tokens behave alike. */
size_t gzla_server_split_chat(gzla_chat_phase_t *phase, const char *buf, size_t len,
                              bool final, gzla_chat_parts_t *parts) {
    static const char open[] = "<think>", close[] = "</think>";
    const size_t open_len = sizeof(open) - 1, close_len = sizeof(close) - 1;
    *parts = (gzla_chat_parts_t){0};
    if (!final) len = utf8_complete_prefix(buf, len);
    size_t pos = 0;
    while (*phase == GZLA_CHAT_START || *phase == GZLA_CHAT_PREFILLED) {
        size_t p = pos;
        while (p < len && isspace((unsigned char)buf[p])) p++;
        if (!final && len - p < open_len && !memcmp(buf + p, open, len - p)) {
            /* Leading space belongs to an untagged answer, but whitespace
             * just inside an opener can be discarded immediately. */
            return *phase == GZLA_CHAT_PREFILLED ? p : pos;
        }
        if (len - p >= open_len && !memcmp(buf + p, open, open_len)) {
            pos = p + open_len;
            *phase = GZLA_CHAT_PREFILLED;
            continue;
        }
        if (*phase == GZLA_CHAT_PREFILLED) {
            pos = p;
            *phase = GZLA_CHAT_REASONING;
        } else {
            *phase = GZLA_CHAT_CONTENT;
        }
    }
    if (*phase == GZLA_CHAT_REASONING) {
        const char *end = memmem(buf + pos, len - pos, close, close_len);
        size_t n = end ? (size_t)(end - buf) : len;
        if (!end && !final) n -= prefix_holdback(buf + pos, len - pos, close, close_len);
        parts->reasoning = buf + pos;
        parts->reasoning_len = n - pos;
        if (!end) return n; /* Even at the token limit this is still reasoning. */
        pos = n + close_len;
        *phase = GZLA_CHAT_AFTER_THINK;
    }
    if (*phase == GZLA_CHAT_AFTER_THINK) {
        /* Drop separator newlines after </think>, preserving answer indentation. */
        while (pos < len && (buf[pos] == '\n' || buf[pos] == '\r')) pos++;
        if (pos == len) return pos;
        *phase = GZLA_CHAT_CONTENT;
    }
    parts->content = buf + pos;
    parts->content_len = len - pos;
    return len;
}

/* Format {"tokens":[...]} into a newly malloc'd string (caller frees). */
char *gzla_server_format_tokens_json(const int32_t *toks, int n_toks) {
    if (n_toks < 0) n_toks = 0;
    size_t cap = (size_t)n_toks * 12u + 32u;
    char *buf = (char *)malloc(cap);
    if (!buf) return NULL;
    size_t o = 0;
    memcpy(buf + o, "{\"tokens\":[", 11); o += 11;
    for (int i = 0; i < n_toks; i++) {
        if (o + 16 >= cap) {
            size_t ncap = cap * 2u;
            char *nb = (char *)realloc(buf, ncap);
            if (!nb) { free(buf); return NULL; }
            buf = nb; cap = ncap;
        }
        if (i > 0) buf[o++] = ',';
        int w = snprintf(buf + o, cap - o, "%d", toks[i]);
        if (w > 0) o += (size_t)w;
    }
    buf[o++] = ']';
    buf[o++] = '}';
    buf[o] = '\0';
    return buf;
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

int32_t gzla_server_sample_logits(const float *logits, uint32_t n, float temp, float top_p) {
    if (!logits || !n || !isfinite(temp) || !isfinite(top_p)) return -EINVAL;
    for (uint32_t i = 0; i < n; ++i) if (!isfinite(logits[i])) return -EIO;
    if (temp <= 1e-5f) {
        int32_t bi = 0; float bv = logits[0];
        for (uint32_t i = 1; i < n; i++) {
            if (logits[i] > bv) { bv = logits[i]; bi = (int32_t)i; }
        }
        return bi;
    }
    /* Nucleus mass is measured against the whole vocabulary. */
    cand_t *top = malloc((size_t)n * sizeof(*top));
    if (!top) return -ENOMEM;
    float max_l = logits[0];
    for (uint32_t i = 1; i < n; ++i) max_l = fmaxf(max_l, logits[i]);
    double sum = 0;
    for (uint32_t i = 0; i < n; ++i) {
        top[i] = (cand_t){(int32_t)i, expf((logits[i] - max_l) / temp)};
        sum += top[i].p;
    }
    uint32_t cut = n;
    if (top_p < 1.0f) {
        qsort(top, n, sizeof(*top), cmp_cand_desc);
        double target = top_p * sum;
        sum = 0;
        cut = 0;
        do { sum += top[cut++].p; } while (sum < target && cut < n);
    }
    double r = rand_u01() * sum;
    uint32_t i = 0;
    while (i + 1 < cut && r >= top[i].p) r -= top[i++].p;
    int32_t token = top[i].id;
    free(top);
    return token;
}


static void handle_tokenize(connection_t *conn, ds41_t *model, const char *body) {
    size_t body_len = strlen(body);
    const char *cp = json_find_key_obj(body, KEY_CONTENT);
    if (!cp) cp = json_find_key_obj(body, KEY_TEXT);
    if (!cp) cp = json_find_key_obj(body, KEY_PROMPT);
    if (!cp || *cp != '"') {
        send_error_json(conn, 400, "Bad Request", "missing content string", "invalid_request_error");
        return;
    }
    size_t text_cap = body_len + 64;
    char *text = (char *)malloc(text_cap);
    if (!text) {
        send_error_json(conn, 500, "Internal Server Error", "oom", "server_error");
        return;
    }
    size_t text_len = 0;
    if (!json_parse_str_len(cp, text, text_cap, &text_len)) {
        free(text);
        send_error_json(conn, 400, "Bad Request", "invalid content string", "invalid_request_error");
        return;
    }
    if (text_len == 0) {
        free(text);
        send_json(conn, 200, "OK", "{\"tokens\":[]}");
        return;
    }
    /* Allow sizing prompts larger than max_ctx (e.g. deep-needle.py binary search) */
    size_t max_toks = text_len + 64u;
    if (max_toks < 1024u) max_toks = 1024u;
    if (max_toks > 4u * 1024u * 1024u) max_toks = 4u * 1024u * 1024u;
    int32_t *toks = (int32_t *)malloc(max_toks * sizeof(int32_t));
    if (!toks) {
        free(text);
        send_error_json(conn, 500, "Internal Server Error", "oom", "server_error");
        return;
    }
    int n_toks = gzla_gguf_encode(&model->gguf, text, toks, (int)max_toks);
    free(text);
    if (n_toks <= 0) {
        free(toks);
        send_error_json(conn, 400, "Bad Request",
                        n_toks == -ENOSPC ? "token limit exceeded" : "unencodable text",
                        "invalid_request_error");
        return;
    }
    char *resp = gzla_server_format_tokens_json(toks, n_toks);
    free(toks);
    if (!resp) {
        send_error_json(conn, 500, "Internal Server Error", "oom", "server_error");
        return;
    }
    send_json(conn, 200, "OK", resp);
    free(resp);
}

typedef struct {
    connection_t *conn;
    long now_ts;
    const char *esc_model;
    bool is_chat, sent_role;
    gzla_chat_phase_t phase;
} sse_writer_t;

static int send_sse_delta(sse_writer_t *s, bool reasoning, const char *text, size_t len) {
    if (len == 0) return 0;
    if (len > (SIZE_MAX - 544u - strlen(s->esc_model)) / 6u) return -1;
    size_t ecap = len * 6u + 32u;
    size_t ccap = ecap + strlen(s->esc_model) + 512u;
    char *esc = (char *)malloc(ecap);
    char *chunk = (char *)malloc(ccap);
    if (!esc || !chunk) { free(esc); free(chunk); return -1; }
    size_t consumed = json_escape(text, len, esc, ecap, true);
    if (!consumed) { free(esc); free(chunk); return 0; }
    if (s->is_chat) {
        snprintf(chunk, ccap,
            "data: {\"id\":\"gzla-%ld\",\"object\":\"chat.completion.chunk\",\"created\":%ld,"
            "\"model\":\"%s\",\"choices\":[{\"index\":0,\"delta\":{%s\"%s\":\"%s\"},\"finish_reason\":null}]}\n\n",
            s->now_ts, s->now_ts, s->esc_model, s->sent_role ? "" : "\"role\":\"assistant\",",
            reasoning ? "reasoning_content" : "content", esc);
        s->sent_role = true;
    } else {
        snprintf(chunk, ccap,
            "data: {\"id\":\"gzla-%ld\",\"object\":\"text_completion\",\"created\":%ld,"
            "\"model\":\"%s\",\"choices\":[{\"index\":0,\"text\":\"%s\",\"finish_reason\":null}]}\n\n",
            s->now_ts, s->now_ts, s->esc_model, esc);
    }
    int rc = send_all(s->conn, chunk, strlen(chunk)) < 0 ? -1 : 0;
    free(esc);
    free(chunk);
    return rc;
}

static int send_sse_pending(sse_writer_t *s, char *buf, size_t *len,
                            const gzla_stop_list_t *stops, bool final) {
    size_t safe = *len;
    if (!final) safe -= gzla_server_stop_holdback(buf, safe, stops);
    gzla_chat_parts_t parts;
    size_t used = gzla_server_split_chat(&s->phase, buf, safe, final, &parts);
    if (send_sse_delta(s, true, parts.reasoning, parts.reasoning_len) < 0 ||
        send_sse_delta(s, false, parts.content, parts.content_len) < 0) return -1;
    *len -= used;
    if (used && *len) memmove(buf, buf + used, *len);
    return 0;
}

static void inference_failed(connection_t *conn, ds41_t *model, bool streaming) {
    if (streaming) {
        static const char event[] =
            "data: {\"error\":{\"message\":\"inference failed\",\"type\":\"server_error\"}}\n\n";
        send_all(conn, event, sizeof(event) - 1);
    } else {
        send_error_json(conn, 500, "Internal Server Error", "inference failed", "server_error");
    }
    gzla_kfd_fault(&model->kfd, -EIO);
    g_stop = 1;
}

static void handle_generate(connection_t *conn, ds41_t *model, const char *model_id,
                            const char *body, bool is_chat) {
    size_t body_len = strlen(body);
    size_t prompt_cap = body_len + 4096;
    if (prompt_cap < 65536) prompt_cap = 65536;
    char *prompt = (char *)calloc(1, prompt_cap);
    if (!prompt) { send_error_json(conn, 500, "Internal Server Error", "oom", "server_error"); return; }

    gzla_chat_phase_t phase = GZLA_CHAT_CONTENT; /* raw /v1/completions */
    if (!is_chat) {
        const char *pp = json_find_key_obj(body, KEY_PROMPT);
        if (!pp || !json_parse_str(pp, prompt, prompt_cap)) {
            free(prompt);
            send_error_json(conn, 400, "Bad Request", "missing prompt", "invalid_request_error");
            return;
        }
    }

    double requested = json_get_num(body, KEY_MAX_TOKENS, -1);
    if (requested < 0) requested = json_get_num(body, KEY_MAX_COMPLETION_TOKENS, 256);
    int max_tokens = (int)fmin(model->max_ctx, fmax(0, requested));
    if (max_tokens <= 0) max_tokens = 256;
    if ((uint32_t)max_tokens > model->max_ctx) max_tokens = (int)model->max_ctx;
    float temp  = (float)json_get_num(body, KEY_TEMPERATURE, 0.0);
    float top_p = (float)json_get_num(body, KEY_TOP_P, 0.95);
    if (!isfinite(temp) || !isfinite(top_p)) {
        free(prompt);
        send_error_json(conn, 400, "Bad Request", "invalid sampling parameters", "invalid_request_error");
        return;
    }
    if (top_p <= 0.0f || top_p > 1.0f) top_p = 0.95f;
    bool stream = json_get_bool(body, KEY_STREAM, false);
    bool include_usage = false;
    const char *so = json_find_key_obj(body, KEY_STREAM_OPTIONS);
    if (so && *so == '{') include_usage = json_get_bool(so, KEY_INCLUDE_USAGE, false);

    gzla_stop_list_t stops;
    if (!gzla_server_parse_stops(body, &stops)) {
        free(prompt);
        send_error_json(conn, 400, "Bad Request", "stop accepts up to 16 strings of at most 255 bytes",
                        "invalid_request_error");
        return;
    }

    int32_t *toks = (int32_t *)malloc((size_t)model->max_ctx * sizeof(int32_t));
    if (!toks) { free(prompt); send_error_json(conn, 500, "Internal Server Error", "oom", "server_error"); return; }
    int n_prompt = is_chat
        ? gzla_server_encode_chat(&model->gguf, body, prompt, prompt_cap, toks, (int)model->max_ctx)
        : gzla_gguf_encode(&model->gguf, prompt, toks, (int)model->max_ctx);
    if (is_chat && n_prompt > 0) phase = gzla_server_chat_begin(prompt, strlen(prompt));
    free(prompt);
    if (n_prompt <= 0 && n_prompt != -ENOSPC) {
        free(toks);
        send_error_json(conn, 400, "Bad Request", "empty or unencodable prompt", "invalid_request_error");
        return;
    }
    if (n_prompt == -ENOSPC) {
        free(toks);
        send_error_json(conn, 400, "Bad Request", "prompt exceeds max_ctx", "invalid_request_error");
        return;
    }
    /* Reserve space within max_ctx so decode never overflows KV cache */
    int avail = (int)model->max_ctx - n_prompt;
    if (max_tokens > avail) max_tokens = avail;

    const uint32_t n_vocab = model->hp.n_vocab;
    const int32_t eos = model->hp.eos, ds_eos = gzla_gguf_find_token(&model->gguf, DS_EOS);
    float *logits = temp > 1e-5f ? (float *)malloc((size_t)n_vocab * sizeof(float)) : NULL;
    if (temp > 1e-5f && !logits) {
        free(toks);
        send_error_json(conn, 500, "Internal Server Error", "oom", "server_error");
        return;
    }

    if (conn->allow_half_close) conn->deadline = now_sec() + 600.0;
    if (disconnected(conn)) { free(toks); free(logits); return; }
    if (stream && conn->allow_half_close) send_sse_headers(conn);
    double t_pf0 = now_sec();
    int32_t next_tok = -1;
    int prc = ds41_reset(model);
    if (!prc) prc = ds41_prefill(model, toks, (uint32_t)n_prompt, logits, logits ? NULL : &next_tok);
    if (!prc && logits) next_tok = gzla_server_sample_logits(logits, n_vocab, temp, top_p);
    double t_pf = now_sec() - t_pf0;
    free(toks);
    if (g_stop) { free(logits); return; }
    if (prc || model->kfd.faulted || next_tok < 0 || (uint32_t)next_tok >= n_vocab) {
        free(logits);
        inference_failed(conn, model, conn->stream_started);
        return;
    }

    if (disconnected(conn)) { free(logits); return; }
    long now_ts = (long)time(NULL);
    char esc_model[512];
    json_escape(model_id, strlen(model_id), esc_model, sizeof(esc_model), true);

    /* For SSE this same buffer holds the stop prefix, any incomplete UTF-8
     * character and the next token. JSON retains the entire completion. */
    size_t out_cap = 0, out_len = 0;
    char *out_buf = NULL;
    sse_writer_t sse = { .conn = conn, .now_ts = now_ts, .esc_model = esc_model,
                         .is_chat = is_chat, .phase = phase };
    const char *finish_reason = "length";

    if (stream && !conn->stream_started) send_sse_headers(conn);

    double t_dec0 = now_sec();
    int n_gen = 0;
    for (int step = 0; step < max_tokens && !g_stop; step++) {
        if (disconnected(conn)) break;
        if (next_tok == eos || (ds_eos >= 0 && next_tok == ds_eos)) {
            finish_reason = "stop";
            break;
        }
        size_t need = (size_t)model->gguf.vocab_lens[next_tok] + 1;
        if (need > SIZE_MAX - out_len) goto output_error;
        need += out_len;
        if (need > out_cap) {
            size_t cap = out_cap && out_cap <= SIZE_MAX / 2 ? 2 * out_cap : need;
            if (cap < need) cap = need;
            char *grown = realloc(out_buf, cap);
            if (!grown) goto output_error;
            out_buf = grown;
            out_cap = cap;
        }
        size_t plen = gzla_gguf_decode_token(&model->gguf, next_tok, out_buf + out_len, out_cap - out_len);
        if (plen == SIZE_MAX) goto output_error;
        n_gen++;
        size_t scan = out_len > stops.max_len ? out_len - stops.max_len : 0;
        out_len += plen;
        size_t match;
        if (gzla_server_check_stop(out_buf + scan, out_len - scan, &stops, &match)) {
            out_len = scan + match;
            finish_reason = "stop";
            break;
        }
        if (stream) {
            if (send_sse_pending(&sse, out_buf, &out_len, &stops, false) < 0) {
                free(out_buf);
                free(logits);
                return;
            }
        }
        if (step + 1 >= max_tokens) break;
        int frc = ds41_forward(model, next_tok, logits, logits ? NULL : &next_tok);
        if (!frc && logits) next_tok = gzla_server_sample_logits(logits, n_vocab, temp, top_p);
        else if (frc) next_tok = -1;
        if (model->kfd.faulted || next_tok < 0 || (uint32_t)next_tok >= n_vocab) {
            free(out_buf);
            free(logits);
            inference_failed(conn, model, stream);
            return;
        }
    }
    free(logits);
    logits = NULL;
    if (g_stop || disconnected(conn)) { free(out_buf); return; }
    double t_dec = now_sec() - t_dec0;
    double pf_ms  = t_pf * 1000.0;
    double dec_ms = t_dec * 1000.0;
    double pf_tps = (t_pf > 0.0) ? ((double)n_prompt / t_pf) : 0.0;
    double dec_tps = (t_dec > 0.0 && n_gen > 1) ? ((double)(n_gen - 1) / t_dec) : 0.0;
    double pf_ms_per_tok  = (n_prompt > 0) ? (pf_ms / (double)n_prompt) : 0.0;
    double dec_ms_per_tok = (n_gen > 1) ? (dec_ms / (double)(n_gen - 1)) : 0.0;

    if (stream) {
        if (send_sse_pending(&sse, out_buf, &out_len, &stops, true) < 0) {
            free(out_buf);
            return;
        }
        char fin[1024];
        if (is_chat) {
            snprintf(fin, sizeof(fin),
                "data: {\"id\":\"gzla-%ld\",\"object\":\"chat.completion.chunk\",\"created\":%ld,"
                "\"model\":\"%s\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"%s\"}]}\n\n",
                now_ts, now_ts, esc_model, finish_reason);
        } else {
            snprintf(fin, sizeof(fin),
                "data: {\"id\":\"gzla-%ld\",\"object\":\"text_completion\",\"created\":%ld,"
                "\"model\":\"%s\",\"choices\":[{\"index\":0,\"text\":\"\",\"finish_reason\":\"%s\"}]}\n\n",
                now_ts, now_ts, esc_model, finish_reason);
        }
        send_all(conn, fin, strlen(fin));
        if (include_usage) {
            char uchk[1024 + sizeof(esc_model)];
            snprintf(uchk, sizeof(uchk),
                "data: {\"id\":\"gzla-%ld\",\"object\":\"%s\",\"created\":%ld,\"model\":\"%s\","
                "\"choices\":[],"
                "\"usage\":{\"prompt_tokens\":%d,\"completion_tokens\":%d,\"total_tokens\":%d},"
                "\"timings\":{\"prompt_n\":%d,\"prompt_ms\":%.2f,\"prompt_per_token_ms\":%.3f,\"prompt_per_second\":%.2f,"
                "\"predicted_n\":%d,\"predicted_ms\":%.2f,\"predicted_per_token_ms\":%.3f,\"predicted_per_second\":%.2f}}\n\n",
                now_ts, is_chat ? "chat.completion.chunk" : "text_completion", now_ts, esc_model,
                n_prompt, n_gen, n_prompt + n_gen,
                n_prompt, pf_ms, pf_ms_per_tok, pf_tps,
                n_gen, dec_ms, dec_ms_per_tok, dec_tps);
            send_all(conn, uchk, strlen(uchk));
        }
        send_all(conn, "data: [DONE]\n\n", 14);
    } else {
        if (out_len > (SIZE_MAX - 2112u) / 6u) goto output_error;
        size_t ecap = out_len * 6u + 64u;
        size_t rcap = ecap + 2048u;
        char *esc = (char *)malloc(ecap);
        char *resp = (char *)malloc(rcap);
        if (!esc || !resp) {
            free(esc); free(resp); free(out_buf);
            send_error_json(conn, 500, "Internal Server Error", "oom", "server_error");
            return;
        }
        gzla_chat_parts_t parts;
        gzla_server_split_chat(&phase, out_buf ? out_buf : "", out_len, true, &parts);
        json_escape(parts.content, parts.content_len, esc, ecap, true);
        if (is_chat) {
            /* Disjoint spans: the two escaped strings fit in 6*out_len + slack. */
            size_t used = strlen(esc) + 1;
            char *reason = esc + used;
            json_escape(parts.reasoning, parts.reasoning_len, reason, ecap - used, true);
            snprintf(resp, rcap,
                "{\"id\":\"gzla-%ld\",\"object\":\"chat.completion\",\"created\":%ld,\"model\":\"%s\","
                "\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\"%s\"%s%s%s},\"finish_reason\":\"%s\"}],"
                "\"usage\":{\"prompt_tokens\":%d,\"completion_tokens\":%d,\"total_tokens\":%d},"
                "\"timings\":{\"prompt_n\":%d,\"prompt_ms\":%.2f,\"prompt_per_token_ms\":%.3f,\"prompt_per_second\":%.2f,"
                "\"predicted_n\":%d,\"predicted_ms\":%.2f,\"predicted_per_token_ms\":%.3f,\"predicted_per_second\":%.2f}}",
                now_ts, now_ts, esc_model, esc, parts.reasoning_len ? ",\"reasoning_content\":\"" : "",
                reason, parts.reasoning_len ? "\"" : "", finish_reason,
                n_prompt, n_gen, n_prompt + n_gen,
                n_prompt, pf_ms, pf_ms_per_tok, pf_tps,
                n_gen, dec_ms, dec_ms_per_tok, dec_tps);
        } else {
            snprintf(resp, rcap,
                "{\"id\":\"gzla-%ld\",\"object\":\"text_completion\",\"created\":%ld,\"model\":\"%s\","
                "\"choices\":[{\"index\":0,\"text\":\"%s\",\"finish_reason\":\"%s\"}],"
                "\"usage\":{\"prompt_tokens\":%d,\"completion_tokens\":%d,\"total_tokens\":%d},"
                "\"timings\":{\"prompt_n\":%d,\"prompt_ms\":%.2f,\"prompt_per_token_ms\":%.3f,\"prompt_per_second\":%.2f,"
                "\"predicted_n\":%d,\"predicted_ms\":%.2f,\"predicted_per_token_ms\":%.3f,\"predicted_per_second\":%.2f}}",
                now_ts, now_ts, esc_model, esc, finish_reason,
                n_prompt, n_gen, n_prompt + n_gen,
                n_prompt, pf_ms, pf_ms_per_tok, pf_tps,
                n_gen, dec_ms, dec_ms_per_tok, dec_tps);
        }
        send_json(conn, 200, "OK", resp);
        free(esc);
        free(resp);
    }
    printf("[serve] %s prompt=%d (%.1f tok/s) gen=%d (%.2f tok/s) reason=%s stream=%d\n",
           is_chat ? "chat" : "comp", n_prompt, pf_tps, n_gen, dec_tps, finish_reason, stream ? 1 : 0);
    fflush(stdout);
    free(out_buf);
    return;

output_error:
    free(out_buf);
    free(logits);
    if (stream) {
        static const char event[] = "data: {\"error\":{\"message\":\"output buffer failure\"}}\n\n";
        send_all(conn, event, sizeof(event) - 1);
    } else {
        send_error_json(conn, 500, "Internal Server Error", "output buffer failure", "server_error");
    }
}

/* Parse only complete header lines. No chunked or ambiguous framing. */
int gzla_server_body_length(const char *headers, size_t limit, size_t *length) {
    const char *p = strstr(headers, "\r\n");
    bool seen = false;
    *length = 0;
    if (!p) return 400;
    for (p += 2; ; ) {
        const char *end = strstr(p, "\r\n");
        if (!end) return 400;
        if (p == end) return 0;
        const char *colon = memchr(p, ':', (size_t)(end - p));
        if (!colon || p == colon || isspace((unsigned char)*p) ||
            isspace((unsigned char)colon[-1])) return 400;
        if (colon - p == 17 && !strncasecmp(p, "Transfer-Encoding", 17)) return 400;
        if (colon - p == 14 && !strncasecmp(p, "Content-Length", 14)) {
            if (seen) return 400;
            seen = true;
            p = colon + 1;
            while (*p == ' ' || *p == '\t') ++p;
            if (!isdigit((unsigned char)*p)) return 400;
            while (isdigit((unsigned char)*p)) {
                unsigned digit = *p++ - '0';
                if (digit > limit || *length > (limit - digit) / 10) return 413;
                *length = *length * 10 + digit;
            }
            while (*p == ' ' || *p == '\t') ++p;
            if (p != end) return 400;
        }
        p = end + 2;
    }
}

int gzla_server_run(ds41_t *model, const char *model_id, const char *host, int port) {
    g_stop = 0;
    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = on_sigint;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = 0; /* no SA_RESTART so SIGINT/SIGTERM interrupts accept() cleanly */
    sigaction(SIGINT, &sa, NULL);
    sigaction(SIGTERM, &sa, NULL);
    signal(SIGPIPE, SIG_IGN);

    int sfd = socket(AF_INET, SOCK_STREAM, 0);
    if (sfd < 0) { perror("socket"); return -1; }
    int opt = 1;
    setsockopt(sfd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_port = htons((uint16_t)port);
    if (!host || port < 1 || port > 65535 || inet_pton(AF_INET, host, &addr.sin_addr) != 1) {
        fprintf(stderr, "[serve] invalid IPv4 bind address or port\n");
        close(sfd);
        return -1;
    }

    if (bind(sfd, (struct sockaddr *)&addr, sizeof(addr)) < 0) { perror("bind"); close(sfd); return -1; }
    if (listen(sfd, 16) < 0) { perror("listen"); close(sfd); return -1; }

    printf("[serve] Gorgonzola bare-metal /dev/kfd OpenAI server listening on http://%s:%d (model=%s)\n",
           host, port, model_id);
    fflush(stdout);

    size_t req_cap = 262144;
    const size_t req_max = 64u * 1024u * 1024u;
    char *req = (char *)malloc(req_cap);
    if (!req) { close(sfd); return -1; }

    char esc_model[512];
    json_escape(model_id, strlen(model_id), esc_model, sizeof(esc_model), true);

    const char *half_close = getenv("GZLA_ALLOW_HALF_CLOSE");
    bool allow_half_close = half_close && !strcmp(half_close, "1");
    int rc = 0;
    while (!g_stop && !model->kfd.faulted) {
        int cfd = accept(sfd, NULL, NULL);
        if (cfd < 0) {
            switch (errno) {
                case EINTR: case ECONNABORTED: case EPROTO: case ENETDOWN:
                case ENOPROTOOPT: case EHOSTDOWN: case ENONET: case EHOSTUNREACH:
                case EOPNOTSUPP: case ENETUNREACH: case EAGAIN: case ECONNRESET:
                    continue;
                case EMFILE: case ENFILE: case ENOBUFS: case ENOMEM:
                    usleep(100000);
                    continue;
                default:
                    perror("accept");
                    rc = -1;
            }
            break;
        }
        connection_t conn = { .fd = cfd, .send_wait_left = 15.0, .allow_half_close = allow_half_close,
                              .loopback = (ntohl(addr.sin_addr.s_addr) >> 24) == 127 };
        struct timeval timeout = { .tv_sec = 15 };
        if (setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout))) {
            perror("socket timeout");
            close(cfd);
            continue;
        }
        size_t total = 0, hdr_end = 0, content_len = 0;
        int status = 0;
        double deadline = now_sec() + 60.0;
        while (!g_stop && now_sec() < deadline) {
            size_t want = hdr_end ? hdr_end + content_len : 65536u;
            if (total >= want) { if (!hdr_end) status = 413; break; }
            ssize_t n = recv(cfd, req + total, want - total, 0);
            if (n < 0 && errno == EINTR && !g_stop) continue;
            if (n <= 0) break;
            if (memchr(req + total, 0, (size_t)n)) { status = 400; break; }
            size_t search = total > 3 ? total - 3 : 0;
            total += (size_t)n;
            req[total] = '\0';
            if (!hdr_end) {
                char *sep = strstr(req + search, "\r\n\r\n");
                if (sep) {
                    hdr_end = (size_t)(sep - req) + 4;
                    status = gzla_server_body_length(req, req_max - hdr_end - 1, &content_len);
                    if (status) break;
                    const char *exp100 = strcasestr(req, "Expect: 100-continue");
                    if (exp100 && exp100 < sep) {
                        const char *cont = "HTTP/1.1 100 Continue\r\n\r\n";
                        if (send_all(&conn, cont, strlen(cont)) < 0) break;
                    }
                    size_t need = hdr_end + content_len + 1;
                    if (need > req_cap) {
                        char *nreq = realloc(req, need);
                        if (!nreq) { status = 500; break; }
                        req = nreq;
                        req_cap = need;
                    }
                }
            }
            if (hdr_end && total >= hdr_end + content_len) break;
        }
        if (g_stop) { close(cfd); break; }
        if (conn.peer_gone) { close(cfd); continue; }
        if (status || !hdr_end || total != hdr_end + content_len) {
            if (status == 413)
                send_error_json(&conn, 413, "Payload Too Large", "request too large", "invalid_request_error");
            else if (status == 500)
                send_error_json(&conn, 500, "Internal Server Error", "oom", "server_error");
            else
                send_error_json(&conn, 400, "Bad Request", "invalid or incomplete request", "invalid_request_error");
            close(cfd);
            continue;
        }

        char method[16] = {0}, path[256] = {0};
        sscanf(req, "%15s %255s", method, path);
        char *qmark = strchr(path, '?');
        if (qmark) *qmark = '\0';
        const char *body = hdr_end ? (req + hdr_end) : "";

        if (!strcmp(method, "POST") && !valid_request_json(body)) {
            send_error_json(&conn, 400, "Bad Request", "malformed JSON", "invalid_request_error");
        } else if (strcmp(method, "OPTIONS") == 0) {
            const char *opt_resp = conn.loopback ?
                "HTTP/1.1 204 No Content\r\n" CORS_ORIGIN "Access-Control-Allow-Headers: *\r\n"
                "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\nConnection: close\r\n\r\n" :
                "HTTP/1.1 204 No Content\r\nConnection: close\r\n\r\n";
            send_all(&conn, opt_resp, strlen(opt_resp));
        } else if (strcmp(method, "GET") == 0 && strcmp(path, "/health") == 0) {
            send_json(&conn, 200, "OK", "{\"status\":\"ok\",\"engine\":\"gorgonzola\",\"backend\":\"dev-kfd-baremetal\"}");
        } else if (strcmp(method, "GET") == 0 && strcmp(path, "/v1/models") == 0) {
            char mresp[1024];
            snprintf(mresp, sizeof(mresp),
                "{\"object\":\"list\",\"data\":[{\"id\":\"%s\",\"object\":\"model\",\"created\":0,\"owned_by\":\"gorgonzola\"}]}",
                esc_model);
            send_json(&conn, 200, "OK", mresp);
        } else if (strcmp(method, "POST") == 0 &&
                   (strcmp(path, "/tokenize") == 0 || strcmp(path, "/v1/tokenize") == 0)) {
            handle_tokenize(&conn, model, body);
        } else if (strcmp(method, "POST") == 0 && strcmp(path, "/v1/chat/completions") == 0) {
            handle_generate(&conn, model, model_id, body, true);
        } else if (strcmp(method, "POST") == 0 && strcmp(path, "/v1/completions") == 0) {
            handle_generate(&conn, model, model_id, body, false);
        } else {
            send_error_json(&conn, 404, "Not Found", "not found", "invalid_request_error");
        }
        close(cfd);
    }
    free(req);
    close(sfd);
    return model->kfd.faulted ? -1 : rc;
}
