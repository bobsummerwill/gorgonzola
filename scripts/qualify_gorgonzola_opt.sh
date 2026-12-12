#!/usr/bin/env bash
# End-to-end qualification harness for gorgonzola-opt on camel (gfx1151).
# Stops halogen cleanly, builds binary + HSACO kernels with zero-scratch gate,
# runs short decode speed bench, eval-smoke.py, and cold deep-needle.py --depth 256000,
# and always restores halogen on EXIT.
set -euo pipefail

REPO_DIR="${REPO_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
MODEL_GGUF="${MODEL_GGUF:-/home/camel/models/qwen4-q4_0/Qwen4-35B-A3B-Q4_0.gguf}"
MTP_GGUF="${MTP_GGUF:-}"
MTP_STEPS="${MTP_STEPS:-3}"
PORT="${PORT:-8081}"
HOST="${HOST:-127.0.0.1}"
MAX_CTX="${MAX_CTX:-270336}"
EVAL_DIR="${EVAL_DIR:-/home/camel/eval}"
HALOGEN_UNIT="${HALOGEN_UNIT:-halogen-qwen38-flash-next-hgnv2.service}"
RESTORE_HALOGEN="${RESTORE_HALOGEN:-1}"
OUT_DIR="${OUT_DIR:-/home/camel/eval/gorgonzola-opt-$(date +%Y%m%d-%H%M%S)}"

SERVER_PID=""
HALOGEN_STOPPED=0

restore_halogen() {
    local rc=$?
    if [ -n "$SERVER_PID" ] && kill -0 "$SERVER_PID" 2>/dev/null; then
        echo "[qualify] stopping gorgonzola server (pid=$SERVER_PID)..."
        kill -TERM "$SERVER_PID" 2>/dev/null || true
        for _ in $(seq 1 20); do
            kill -0 "$SERVER_PID" 2>/dev/null || break
            sleep 0.5
        done
        kill -KILL "$SERVER_PID" 2>/dev/null || true
        wait "$SERVER_PID" 2>/dev/null || true
    fi
    if [ "$HALOGEN_STOPPED" -eq 1 ] && [ "$RESTORE_HALOGEN" -eq 1 ]; then
        echo "[qualify] restoring $HALOGEN_UNIT..."
        systemctl --user start "$HALOGEN_UNIT" || echo "[qualify] WARNING: failed to restart $HALOGEN_UNIT" >&2
    fi
    exit "$rc"
}
trap restore_halogen EXIT

# Guard against stepping on an active overnight benchmark queue
if [ "${FORCE:-0}" != "1" ] && systemctl --user is-active --quiet overnight-gorg-mag.service 2>/dev/null; then
    echo "[qualify] ERROR: overnight-gorg-mag.service is still active on camel. Wait for completion or set FORCE=1." >&2
    exit 1
fi

if [ ! -f "$MODEL_GGUF" ]; then
    echo "[qualify] ERROR: base model not found: $MODEL_GGUF" >&2
    exit 1
fi

mkdir -p "$OUT_DIR"
cd "$REPO_DIR"

echo "[qualify] repo=$REPO_DIR"
echo "[qualify] model=$MODEL_GGUF"
echo "[qualify] mtp=${MTP_GGUF:-none} (K=$MTP_STEPS)"
echo "[qualify] out=$OUT_DIR"

# 1. Build binary + HSACO kernels + run unit tests
echo "[qualify] === Step 1: Build + Kernels + Unit Tests ==="
make clean
make all
make kernels
make test

# 2. Fail-closed zero-scratch gate on every compiled .hsaco
echo "[qualify] === Step 2: HSACO Zero-Scratch Gate ==="
READOBJ=""
for d in "${ROCM_LLVM_BIN:-}" "$HOME/opt/rocm-10.2/llvm/bin" /opt/rocm/llvm/bin /usr/bin; do
    if [ -n "$d" ] && [ -x "$d/llvm-readobj" ]; then
        READOBJ="$d/llvm-readobj"
        break
    fi
done
[ -n "$READOBJ" ] || READOBJ="$(command -v llvm-readobj || true)"
if [ -z "$READOBJ" ]; then
    echo "[qualify] ERROR: llvm-readobj not found for zero-scratch gate" >&2
    exit 1
fi
python3 - "$READOBJ" build/kernels/*.hsaco <<'PY'
import subprocess, sys, re
readobj = sys.argv[1]
hsacos = sys.argv[2:]
if not hsacos:
    print("ERROR: no hsaco files found", file=sys.stderr)
    sys.exit(1)
bad = []
total = 0
for h in hsacos:
    out = subprocess.check_output([readobj, "--notes", h], text=True)
    cur = None
    for line in out.splitlines():
        m = re.match(r'^\s+\.name:\s+(\S+)', line)
        if m:
            cur = m.group(1)
            total += 1
        elif cur and '.private_segment_fixed_size:' in line:
            val = int(line.split(':')[1].strip())
            if val != 0:
                bad.append((h, cur, val))
if total == 0 or bad:
    print(f"FAIL: total={total} nonzero_scratch={bad}", file=sys.stderr)
    sys.exit(1)
print(f"[qualify] ZERO_SCRATCH_GATE_OK: {total} kernels across {len(hsacos)} HSACOs")
PY

# 3. Stop halogen before touching GPU
if systemctl --user is-active --quiet "$HALOGEN_UNIT" 2>/dev/null; then
    echo "[qualify] stopping $HALOGEN_UNIT for exclusive GPU access..."
    systemctl --user stop "$HALOGEN_UNIT"
    HALOGEN_STOPPED=1
    sleep 2
fi

MTP_ARGS=()
if [ -n "$MTP_GGUF" ]; then
    if [ ! -f "$MTP_GGUF" ]; then
        echo "[qualify] ERROR: MTP_GGUF not found: $MTP_GGUF" >&2
        exit 1
    fi
    MTP_ARGS=(--mtp-model "$MTP_GGUF" --mtp-steps "$MTP_STEPS")
fi

# 4. Short CLI decode speed benchmark
echo "[qualify] === Step 3: Short Decode Speed (128 tok) ==="
./build/gorgonzola run "$MODEL_GGUF" \
    "Write a concise technical explanation of RDNA 3.5 wave32 execution." \
    128 build/kernels 8192 "${MTP_ARGS[@]}" | tee "$OUT_DIR/decode-short.log"

# 5. Launch OpenAI-compatible HTTP server for eval-smoke + 256K deep-needle
echo "[qualify] === Step 4: Start Server (max_ctx=$MAX_CTX) ==="
./build/gorgonzola serve "$MODEL_GGUF" "$PORT" "$HOST" build/kernels "$MAX_CTX" "${MTP_ARGS[@]}" \
    >"$OUT_DIR/server.log" 2>&1 &
SERVER_PID=$!

READY=0
for _ in $(seq 1 120); do
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
        echo "[qualify] ERROR: server exited early; tail of server.log:" >&2
        tail -n 40 "$OUT_DIR/server.log" >&2
        exit 1
    fi
    if curl -sf "http://${HOST}:${PORT}/health" >/dev/null 2>&1; then
        READY=1
        break
    fi
    sleep 1
done
if [ "$READY" -ne 1 ]; then
    echo "[qualify] ERROR: server did not become healthy within 120s" >&2
    exit 1
fi
echo "[qualify] server healthy on http://${HOST}:${PORT}"

# Quick /tokenize sanity check
curl -sf -X POST "http://${HOST}:${PORT}/tokenize" \
    -H "Content-Type: application/json" \
    -d '{"content":"Hello world"}' | tee "$OUT_DIR/tokenize-check.json"
echo

# 6. Quality smoke suite
echo "[qualify] === Step 5: eval-smoke.py ==="
python3 "$EVAL_DIR/eval-smoke.py" \
    --base-url "http://${HOST}:${PORT}/v1" \
    --model "qwen4-35b-a3b-q4_0" \
    --out "$OUT_DIR/eval-smoke.json" | tee "$OUT_DIR/eval-smoke.log"

# 7. Cold 256K deep-needle qualification
echo "[qualify] === Step 6: Cold deep-needle.py --depth 256000 ==="
python3 "$EVAL_DIR/deep-needle.py" \
    --base-url "http://${HOST}:${PORT}/v1" \
    --model "qwen4-35b-a3b-q4_0" \
    --depth 256000 \
    --label "gorgonzola-opt-256k" \
    --out "$OUT_DIR/deep-needle-256k.json" | tee "$OUT_DIR/deep-needle-256k.log"

echo "[qualify] === QUALIFICATION COMPLETE ==="
ls -lh "$OUT_DIR"
