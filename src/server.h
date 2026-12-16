#ifndef GORGONZOLA_SERVER_H
#define GORGONZOLA_SERVER_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "ds41.h"

#define GZLA_MAX_STOPS    16
#define GZLA_MAX_STOP_LEN 256

typedef struct {
    int    count;
    char   seqs[GZLA_MAX_STOPS][GZLA_MAX_STOP_LEN];
    size_t lens[GZLA_MAX_STOPS];
    size_t max_len;
} gzla_stop_list_t;

typedef enum {
    GZLA_CHAT_START,
    GZLA_CHAT_PREFILLED,
    GZLA_CHAT_REASONING,
    GZLA_CHAT_AFTER_THINK,
    GZLA_CHAT_CONTENT
} gzla_chat_phase_t;

typedef struct {
    const char *reasoning, *content;
    size_t reasoning_len, content_len;
} gzla_chat_parts_t;

int32_t gzla_server_sample_logits(const float *logits, uint32_t n, float temp, float top_p);

/* Pure parsing & formatting helpers (exposed for unit testing) */
int    gzla_server_body_length(const char *headers, size_t limit, size_t *length);
bool   gzla_server_thinking_disabled(const char *body);
/* DeepSeek-V4.1 chat template:
 *   <｜begin▁of▁sentence｜><｜System｜>{effort}{system}<｜User｜>{user}<｜Assistant｜></think>{answer}<｜end▁of▁sentence｜>...
 *   <｜User｜>{user}<｜Assistant｜><think>     (thinking, default)
 *   <｜User｜>{user}<｜Assistant｜></think>    (reasoning_effort none / enable_thinking false) */
size_t gzla_server_build_prompt(const char *body, char *out, size_t cap);
int    gzla_server_encode_chat(const gzla_gguf_t *g, const char *body, char *out, size_t cap,
                               int32_t *ids, int limit);
gzla_chat_phase_t gzla_server_chat_begin(const char *prompt, size_t len);
/* Returns bytes consumed. Keep the unconsumed suffix until the next piece;
 * on the last call pass final=true. Both output spans borrow buf. */
size_t gzla_server_split_chat(gzla_chat_phase_t *phase, const char *buf, size_t len,
                              bool final, gzla_chat_parts_t *parts);
bool   gzla_server_parse_stops(const char *body, gzla_stop_list_t *stops);
bool   gzla_server_check_stop(const char *buf, size_t len, const gzla_stop_list_t *stops,
                              size_t *match_pos_out);
size_t gzla_server_stop_holdback(const char *buf, size_t len, const gzla_stop_list_t *stops);
char  *gzla_server_format_tokens_json(const int32_t *toks, int n_toks);

/* Run OpenAI-compatible HTTP/1.1 inference server.
 * Endpoints:
 *   GET  /health
 *   GET  /v1/models
 *   POST /tokenize  (alias: /v1/tokenize)
 *   POST /v1/completions
 *   POST /v1/chat/completions  (streaming SSE + non-streaming JSON)
 */
int gzla_server_run(ds41_t *model, const char *model_id, const char *host, int port);

#endif /* GORGONZOLA_SERVER_H */
