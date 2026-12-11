#ifndef GORGONZOLA_SERVER_H
#define GORGONZOLA_SERVER_H

#include "qwen4.h"

/* Run zero-dependency OpenAI-compatible HTTP/1.1 inference server.
 * Endpoints:
 *   GET  /health
 *   GET  /v1/models
 *   POST /v1/completions
 *   POST /v1/chat/completions  (streaming SSE + non-streaming JSON)
 */
int gzla_server_run(gzla_qwen4_t *model, const char *model_id, const char *host, int port);

#endif /* GORGONZOLA_SERVER_H */
