#ifndef GORGONZOLA_SERVER_H
#define GORGONZOLA_SERVER_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "qwen4.h"

#define GZLA_MAX_STOPS    16
#define GZLA_MAX_STOP_LEN 256

typedef struct {
    int    count;
    char   seqs[GZLA_MAX_STOPS][GZLA_MAX_STOP_LEN];
    size_t lens[GZLA_MAX_STOPS];
    size_t max_len;
} gzla_stop_list_t;

int32_t gzla_server_sample_logits(const float *logits, uint32_t n, float temp, float top_p);

/* Pure parsing & formatting helpers (exposed for unit testing) */
int    gzla_server_body_length(const char *headers, size_t limit, size_t *length);
bool   gzla_server_thinking_disabled(const char *body);
size_t gzla_server_build_chatml_prompt(const char *body, char *out, size_t cap);
bool   gzla_server_parse_stops(const char *body, gzla_stop_list_t *stops);
bool   gzla_server_check_stop(const char *buf, size_t len, const gzla_stop_list_t *stops,
                              size_t *match_pos_out);
size_t gzla_server_stop_holdback(const char *buf, size_t len, const gzla_stop_list_t *stops);
char  *gzla_server_format_tokens_json(const int32_t *toks, int n_toks);

/* Run zero-dependency OpenAI-compatible HTTP/1.1 inference server.
 * Endpoints:
 *   GET  /health
 *   GET  /v1/models
 *   POST /tokenize  (alias: /v1/tokenize)
 *   POST /v1/completions
 *   POST /v1/chat/completions  (streaming SSE + non-streaming JSON)
 */
int gzla_server_run(gzla_qwen4_t *model, const char *model_id, const char *host, int port);

#endif /* GORGONZOLA_SERVER_H */
