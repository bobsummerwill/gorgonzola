"""Offline GGUF, AQL and HTTP tests. The mock executable never opens KFD."""
import http.client
import json
import math
import os
from pathlib import Path
import socket
import struct
import subprocess
import tempfile
import time

EXE = "./build/mock_gorgonzola"
ENV = {k: v for k, v in os.environ.items() if not k.startswith(("GZLA_", "TEST_"))}
F32, Q4, Q5, Q5_1, Q8, Q4_K = 0, 2, 6, 7, 8, 12
BLOCK = {F32: (1, 4), Q4: (32, 18), Q5: (32, 22), Q5_1: (32, 24),
         Q8: (32, 34), Q4_K: (256, 144)}


def string(text):
    return struct.pack("<Q", len(text)) + text.encode("ascii")


def fixture(path, d=64, f=64, gate=Q8, down=Q8, layers=1, draft=False, **overrides):
    """Use sparse zero weights. Large dimensions are for schema checks only."""
    meta = {
        "block_count": layers, "embedding_length": d, "attention.head_count": 1,
        "attention.head_count_kv": 1, "attention.key_length": 256, "rope.dimension_count": 64,
        "expert_count": 2, "expert_used_count": 2, "expert_feed_forward_length": f,
        "expert_shared_feed_forward_length": f, "full_attention_interval": 4 if layers > 1 else 1,
        "hyper_connection.count": 4, "hyper_connection.low_rank": 64,
        "ssm.conv_kernel": 4, "ssm.state_size": 128, "ssm.group_count": 1,
        "ssm.time_step_rank": 1, **overrides,
    }
    kv = [string("general.architecture") + struct.pack("<I", 8) + string("qwen4exp"),
          string("tokenizer.ggml.tokens") + struct.pack("<IIQ", 9, 8, 2) + string("a") + string("b")]
    kv += [string("qwen4exp." + k) + struct.pack("<II", 4, v) for k, v in meta.items()]
    tensors, size = [], 0

    def add(name, *shape, kind=F32):
        nonlocal size
        block, stride = BLOCK[kind]
        assert shape[0] % block == 0
        tensors.append(string(name) + struct.pack("<I" + "Q" * len(shape) + "IQ",
                                                  len(shape), *shape, kind, size))
        size += math.prod(shape) // block * stride
        size = (size + 31) & ~31

    if draft:
        add("blk.1.nextn.eh_proj.weight", 2 * d, d, kind=Q8)
        add("blk.1.nextn.enorm.weight", d)
        add("blk.1.nextn.hnorm.weight", d)
    else:
        add("token_embd.weight", d, 2)
        add("output.weight", d, 2, kind=Q5)
        add("output_hc_norm.weight", d, 4)
        add("output_hc_down.weight", d * 4, 64)
        add("output_hc_up.weight", 64, d * 4)
    for i in range(layers):
        p = f"blk.{1 if draft else i}."
        for part in ("attn", "ffn"):
            add(p + f"hc_{part}_norm.weight", d, 4)
            add(p + f"hc_{part}_down_inject.weight", 4 * d, 68)
            add(p + f"hc_{part}_up.weight", 64, 4 * d)
        if (i + 1) % meta["full_attention_interval"]:
            add(p + "attn_qkv_gate.weight", d, 512)
            add(p + "ssm_beta_alpha.weight", d, 2)
            add(p + "ssm_conv1d.weight", 4, 384)
            add(p + "ssm_dt.bias", 1)
            add(p + "ssm_a", 1)
            add(p + "ssm_norm.weight", 128)
            add(p + "ssm_out.weight", 128, d)
        else:
            for part in "qkv":
                add(p + f"attn_{part}.weight", d, 512 if part == "q" else 256)
            add(p + "attn_output.weight", 256, d)
            add(p + "attn_q_norm.weight", 256)
            add(p + "attn_k_norm.weight", 256)
        add(p + "ffn_gate_inp.weight", d, 2)
        add(p + "ffn_gate_inp_shexp.weight", d)
        for part in ("gate", "up"):
            add(p + f"ffn_{part}_shexp.weight", d, f, kind=Q4)
            add(p + f"ffn_{part}_exps.weight", d, f, 2, kind=gate)
        add(p + "ffn_down_shexp.weight", f, d)
        add(p + "ffn_down_exps.weight", f, d, 2, kind=down)

    with path.open("wb") as fp:
        fp.write(struct.pack("<4sIQQ", b"GGUF", 3, len(tensors), len(kv)))
        fp.write(b"".join(kv + tensors))
        fp.truncate(((fp.tell() + 31) & ~31) + size)
    return path


def run(*args, status=0, **env):
    proc = subprocess.run([EXE, *args], env=ENV | env, text=True, timeout=30,
                          capture_output=True)
    output = proc.stderr + proc.stdout
    assert proc.returncode == status and "Sanitizer" not in output, output
    return output


def test_schema(tmp):
    path = tmp / "base.gguf"
    for d, f, gate, down, ok in [(2048, 512, Q4, Q4, True), (2560, 640, Q4, Q8, False),
                                  (2560, 640, Q4_K, Q4, False), (2560, 640, Q5, Q8, False),
                                  (2560, 640, Q4_K, Q5_1, True)]:
        fixture(path, d, f, gate, down)
        output = run("--dry-run", path, "270336", status=int(not ok), TEST_FORBID_QUEUE="1")
        assert "output.weight Q5_0" in output and "F32-dequant" in output
        assert ("refused (unsupported expert" in output) != ok
        layout = "native" if d == 2048 else "F32-dequant"
        assert f"ffn_gate_shexp.weight Q4_0 [{d},{f},0] {layout}" in output
    draft = fixture(tmp / "draft.gguf", 2560, 640, draft=True)
    assert "compatible" in run("run", path, "--dry-run", "--mtp-model", draft, TEST_FORBID_QUEUE="1")
    for key, val in [("rope.dimension_count", 66), ("expert_used_count", 3), ("attention.key_length", 128)]:
        fixture(path, **{key: val})
        assert "refused" in run("serve", path, "--dry-run", status=1, TEST_FORBID_QUEUE="1")
    assert "invalid IPv4" in run("serve", path, "8080", "bad", status=1, TEST_FORBID_QUEUE="1")
    print("[PASS] dry-run tensor layouts, hyperparameters and MTP pairing")


def test_server(model):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    with subprocess.Popen([EXE, "serve", model, str(port), "127.0.0.1", "build/kernels", "2048"],
                          env=ENV | {"TEST_FAIL_DECODE": "1"}, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, text=True) as proc:
        try:
            for _ in range(500):
                client = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                try:
                    client.connect()
                    break
                except ConnectionRefusedError:
                    if proc.poll() is not None:
                        raise AssertionError(proc.stdout.read())
                    time.sleep(0.01)
            else:
                raise AssertionError("mock server startup timed out")
            for path, data, expected in [
                    ("/v1/chat/completions", {"messages": [{"role": "u"}] * 6000}, "oversized messages"),
                    ("/tokenize", {"content": "a" * (5 << 20)}, "token limit exceeded"),
                    ("/v1/completions", {"prompt": "a" * 2049}, "prompt exceeds max_ctx")]:
                client.request("POST", path, json.dumps(data))
                response = client.getresponse()
                message = json.loads(response.read())["error"]["message"]
                assert response.status == 400 and expected in message, message
                client.close()
            print("[PASS] HTTP 400 for oversized ChatML, tokenize and completion inputs")
            client.request("POST", "/v1/completions", json.dumps(
                {"prompt": "aa", "max_tokens": 3, "stream": True}))
            client.sock.shutdown(socket.SHUT_WR)  # Still waiting for the reply.
            response = client.getresponse()
            body = response.read().decode()
            client.close()
            assert response.status == 200 and '"text":"a"' in body, body
            assert body.count('data: {"error":') == 1 and "[DONE]" not in body, body
            log, _ = proc.communicate(timeout=5)
            assert proc.returncode == 1 and "nonfinite GPU result" in log and "Sanitizer" not in log, log
        finally:
            if proc.poll() is None:
                proc.kill()
    print("[PASS] HTTP streaming fault, one error event, no DONE, exit 1")


def main():
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        test_schema(tmp)
        base = fixture(tmp / "base.gguf", layers=48)
        draft = fixture(tmp / "draft.gguf", draft=True)
        out = run("run", base, "a" * 1300, "8", "--mtp-model", draft, TEST_SLOW_WINDOW="1")
        assert "reducing prefill to 320" in out and "T=320 ctx_end=960" in out, out
        assert "aaaaaaaa\n=== END" in out and "[mtp] stats:" in out, out
        print("[PASS] 48-layer prefill, chunk reduction, MTP and ring margin",
              out.splitlines()[-1])
        out = run("run", base, "a" * 2047, "5", "build/kernels", "2048")
        assert "=== OUTPUT ===\na\n=== END" in out, out
        out = run("run", base, "a" * 2048, "5", "build/kernels", "2048")
        assert "no tokens generated" in out and "=== OUTPUT ===" not in out, out
        print("[PASS] CLI context clamp")
        test_server(base)


if __name__ == "__main__":
    main()
