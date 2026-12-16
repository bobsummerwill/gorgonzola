"""Offline GGUF, AQL and HTTP tests. The mock executable never opens KFD."""
from contextlib import contextmanager
import http.client
import json
import math
import os
import re
from pathlib import Path
import socket
import struct
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
from kernel_elf import kernel_descriptors

EXE = "./build/mock_gorgonzola"
ENV = {k: v for k, v in os.environ.items() if not k.startswith(("GZLA_", "TEST_"))}
F32, Q4, Q5, Q5_1, Q8, Q4_K, BF16 = 0, 2, 6, 7, 8, 12, 30
BLOCK = {F32: (1, 4), BF16: (1, 2), Q4: (32, 18), Q5: (32, 22), Q5_1: (32, 24),
         Q8: (32, 34), Q4_K: (256, 144)}


def string(text):
    data = text.encode("utf-8")
    return struct.pack("<Q", len(data)) + data


def fixture(path, d=64, f=64, gate=Q8, down=Q8, layers=1, draft=False,
            vocab=("a", "b"), extra_kv=(), extra_tensors=(), arch="qwen4exp",
            draft_index=1, tail_kv=(), markers=False, flat=False, hc=True, hnorm=None,
            flash_draft=False, draft_globals=False, indexer=None, tp_markers=False, **overrides):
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
    kv = [*extra_kv, string("general.architecture") + struct.pack("<I", 8) + string(arch)]
    if vocab:
        kv += [string("tokenizer.ggml.tokens") + struct.pack("<IIQ", 9, 8, len(vocab))
               + b"".join(map(string, vocab))]
    prefix = "qwen4." if arch == "qwen4" else "qwen4exp."
    kv += [string(prefix + k) + struct.pack("<II", 4, v) for k, v in meta.items()] + list(tail_kv)
    tensors, size = [], 0
    expert_offsets = []

    def add(name, *shape, kind=F32):
        nonlocal size
        block, stride = BLOCK[kind]
        assert shape[0] % block == 0
        tensors.append(string(name) + struct.pack("<I" + "Q" * len(shape) + "IQ",
                                                  len(shape), *shape, kind, size))
        length = math.prod(shape) // block * stride
        if tp_markers and name.endswith("_exps.weight"):
            expert_offsets.append((size, size + length // 2))
        size += length
        size = (size + 31) & ~31

    rank = meta["hyper_connection.low_rank"]
    experts = meta["expert_count"]
    q = meta["attention.head_count"] * 256
    kv_width = meta["attention.head_count_kv"] * 256
    dense = Q8 if flash_draft else F32
    if draft:
        if draft_globals:
            add("token_embd.weight", d, len(vocab), kind=Q8)
            add("output.weight", d, len(vocab), kind=Q8)
        prefix = f"blk.{draft_index}." + ("" if flat else "nextn.")
        add(prefix + "eh_proj.weight", 2 * d, d, kind=Q8)
        add(prefix + "enorm.weight", d)
        add(prefix + "hnorm.weight", *(hnorm or (d,)))
        if flash_draft:
            add(prefix + "hc_head_norm.weight", 4 * d)
            add(prefix + "hc_head_down.weight", 4 * d, rank, kind=Q8)
            add(prefix + "hc_head_up.weight", rank, 4 * d, kind=Q8)
    else:
        add("token_embd.weight", d, len(vocab))
        add("output.weight", d, len(vocab), kind=Q5)
        add("output_hc_norm.weight", d, 4)
        add("output_hc_down.weight", d * 4, rank)
        add("output_hc_up.weight", rank, d * 4)
    for i in range(layers):
        p = f"blk.{draft_index if draft else i}."
        for part in ("attn", "ffn"):
            if not hc:
                add(p + f"{part}_norm.weight", d)
                continue
            add(p + f"hc_{part}_norm.weight", d, 4)
            if flash_draft:
                add(p + f"hc_{part}_down.weight", 4 * d, rank, kind=Q8)
                add(p + f"hc_{part}_inject.weight", 4 * d, 4, kind=Q8)
            else:
                add(p + f"hc_{part}_down_inject.weight", 4 * d, rank + 4)
            add(p + f"hc_{part}_up.weight", rank, 4 * d, kind=dense)
        if not draft and (i + 1) % meta["full_attention_interval"]:
            v = meta["ssm.time_step_rank"]
            conv = 128 * v + 256 * meta["ssm.group_count"]
            add(p + "attn_qkv_gate.weight", d, conv + 128 * v)
            add(p + "ssm_beta_alpha.weight", d, 2 * v)
            add(p + "ssm_conv1d.weight", 4, conv)
            add(p + "ssm_dt.bias", v)
            add(p + "ssm_a", v)
            add(p + "ssm_norm.weight", 128)
            add(p + "ssm_out.weight", 128 * v, d)
        else:
            for part in "qkv":
                add(p + f"attn_{part}.weight", d, 2 * q if part == "q" else kv_width, kind=dense)
            add(p + "attn_output.weight", q, d, kind=dense)
            add(p + "attn_q_norm.weight", 256)
            add(p + "attn_k_norm.weight", 256)
            for key, (kind, shape) in (indexer or {}).items():
                add(p + "indexer." + key, *shape, kind=kind)
        add(p + "ffn_gate_inp.weight", d, experts)
        add(p + "ffn_gate_inp_shexp.weight", d)
        for part in ("gate", "up"):
            add(p + f"ffn_{part}_shexp.weight", d, f, kind=Q8 if flash_draft else Q4)
            add(p + f"ffn_{part}_exps.weight", d, f, experts, kind=gate)
        add(p + "ffn_down_shexp.weight", f, d, kind=dense)
        add(p + "ffn_down_exps.weight", f, d, experts, kind=down)

    for tensor in extra_tensors:
        add(*tensor)
    with path.open("wb") as fp:
        fp.write(struct.pack("<4sIQQ", b"GGUF", 3, len(tensors), len(kv)))
        fp.write(b"".join(kv + tensors))
        start = (fp.tell() + 31) & ~31
        fp.truncate(start + size)
        for offsets in expert_offsets:
            for rank, offset in enumerate(offsets):
                fp.seek(start + offset)
                fp.write(struct.pack("<e", rank + 1))
        if markers:
            for i in range(len(vocab)):
                fp.seek(start + i * d * 4)
                fp.write(struct.pack("<f", i))
    return path


def run(*args, status=0, exe=EXE, **env):
    proc = subprocess.run([exe, *args], env=ENV | env, text=True, timeout=30,
                          capture_output=True)
    output = proc.stderr + proc.stdout
    assert proc.returncode == status and "Sanitizer" not in output and "runtime error:" not in output, output
    return output


def test_resource_words(tmp, model):
    source = Path("build/kernels")
    directory = tmp / "kernels"
    directory.mkdir()
    for module in ("qwen4_ops.hsaco", "swiglu_f32.hsaco"):
        (directory / module).symlink_to((source / module).resolve())
    path = directory / "qwen4_prefill.hsaco"
    original = (source / path.name).read_bytes()
    descriptors = kernel_descriptors(original)
    path.write_bytes(original)
    run(path, exe="./build/check_hsaco")
    run("run", model, "aa", "2", directory)
    # Includes the 192 -> 184 VGPR case, FP16 overflow mode and shared VGPRs.
    for name, bits in [("qsa_gqa_attn_gated_batch", range(64)),
                       ("qsa_qk_norm_rope_kv_batch", [32 + 26])]:
        offset, _ = descriptors[name]
        for bit in bits:
            data = bytearray(original)
            data[offset + 44 + bit // 8] ^= 1 << (bit % 8)
            path.write_bytes(data)
            check = run(path, exe="./build/check_hsaco", status=1)
            assert f"bad descriptor {name}.kd" in check, check
            out = run("run", model, "aa", "2", directory, status=1, TEST_FORBID_SUBMIT="1")
            assert f"missing kernel {name}" in out and "[mock] largest window 0/" in out, out
    print("[PASS] all RSRC1/RSRC3 bit flips rejected by checker and loader with zero packets")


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


def indexer_weights(d):
    return {"k_norm.weight": (F32, (128,)), "k_proj.weight": (BF16, (d, 128)),
            "q_norm.weight": (F32, (128,)), "q_proj.weight": (BF16, (d, 512))}


def test_flash_draft(tmp):
    # Use the full Flash-Next dimensions for sparse admission tests, then run
    # both inventories with reduced dimensions through the mock queue.
    full = {"attention.head_count": 24, "attention.head_count_kv": 2, "expert_count": 512,
            "expert_used_count": 10, "hyper_connection.low_rank": 320,
            "ssm.group_count": 16, "ssm.time_step_rank": 48, "full_attention_interval": 4}
    for d, f, hp in [(2560, 640, full), (64, 64, {})]:
        indexer = indexer_weights(d)
        base = fixture(tmp / "flash.gguf", d, f, Q4_K if hp else Q8, Q5_1 if hp else Q8,
                       layers=48, indexer=indexer, **hp)
        for globals_, count in [(False, 32), (True, 34)]:
            draft = fixture(tmp / "flash-mtp.gguf", d, f, draft=True, draft_index=48, block_count=49,
                            flash_draft=True, draft_globals=globals_, hnorm=(4 * d,), indexer=indexer,
                            vocab=("a", "b") if globals_ else None, **hp)
            args = ("--mtp-model", draft, "--mtp-steps", "3")
            out = run("--dry-run", base, "270336", *args, TEST_FORBID_QUEUE="1")
            assert f"{draft} ({count} tensors)" in out and "[dry-run] compatible" in out, out
            assert out.count("  blk.48.") == 32
            for key, (kind, shape) in indexer.items():
                dims = ",".join(map(str, (*shape, 0, 0)[:3]))
                dtype = "BF16" if kind == BF16 else "F32"
                assert f"blk.48.indexer.{key} {dtype} [{dims}] unused (dense attention)" in out
            if not hp:
                out = run("run", base, "aaa", "8", *args)
                assert "prefix=blk.48. hc=1 hc_head=1 hnorm_hc=1" in out and "[mtp] stats:" in out, out
    print("[PASS] paired Flash-Next 32/34-tensor drafts, full-size dry-run and reduced mock load")


def test_metadata(tmp):
    path = tmp / "meta.gguf"

    def check(*kv, valid=False):
        fixture(path, extra_kv=kv)
        out = run("--dry-run", path, status=int(not valid), TEST_FORBID_QUEUE="1")
        assert ("compatible" if valid else "cannot parse GGUF") in out, out

    def array(key, *values):
        return string("qwen4exp.ple." + key) + struct.pack("<IIQ" + "I" * len(values), 9, 4,
                                                         len(values), *values)

    rope = "qwen4exp.rope.freq_base"
    eps = "qwen4exp.attention.layer_norm_rms_epsilon"
    for key in ("general.architecture", rope, eps, "tokenizer.ggml.tokens", "qwen4exp.ple.layers",
                "qwen4exp.ple.layer_multipliers", "qwen4exp.ple.head_offsets", "qwen4exp.ple.head_vocab_sizes"):
        check(string(key) + struct.pack("<II", 4, 1))
    check(string(rope) + struct.pack("<I", 8) + string("bad"))
    check(array("layers"))
    check(array("layers", 0, 1))
    check(string("general.architecture") + struct.pack("<I", 8) + string("qwen4exp"))
    for key in (rope, eps):
        good = string(key) + struct.pack("<If", 6, 1.0)
        check(good, valid=True)
        check(good, good)
    check(array("layers", 0), array("layers", 0))
    for key in ("tokenizer.ggml.bos_token_id", "tokenizer.ggml.eos_token_id", "qwen4exp.ple.eos_token_id"):
        for value in (1, 2, 2**31, 2**32 - 1):
            check(string(key) + struct.pack("<II", 4, value), valid=value == 1)

    ple = [("per_layer_token_embd.weight", 64, 2), ("blk.0.ple_key.weight", 64, 256),
           ("blk.0.ple_value.weight", 64, 64), ("blk.0.ple_conv1d.weight", 4, 256)]
    ple.extend((f"blk.0.ple_norm_{part}.weight", 64, 4) for part in ("key", "query", "conv"))
    for tensor in ple[:2]:
        fixture(path, extra_tensors=[tensor])
        assert "refused base" in run("--dry-run", path, status=1, TEST_FORBID_QUEUE="1")
    fixture(path, extra_tensors=ple, extra_kv=[array("layers", 0), array("layer_multipliers", 1, 3),
            array("head_offsets", 0), array("head_vocab_sizes", 2)],
            **{"ple.ngram_size": 2, "ple.heads_per_ngram": 1, "ple.conv_kernel": 4,
               "embedding_length_per_layer_input": 64})
    assert "PLE_L=0" in run("--dry-run", path, TEST_FORBID_QUEUE="1")
    run("run", path, "aa", "2")

    def reject(*args):
        run("--dry-run", path, *args, status=1, TEST_FORBID_QUEUE="1")
        run("run", path, "aa", "1", *args, status=1, TEST_FORBID_QUEUE="1")

    def number(key, val):
        return string(key) + struct.pack("<II", 4, val)

    for key, val in [("block_count", 1), ("expert_count", 2), ("expert_used_count", 1),
                     ("rope.dimension_count", 32), ("attention.head_count", 1),
                     ("embedding_length", 64)]:
        for where in ("extra_kv", "tail_kv"):
            fixture(path, **{where: [number("qwen4exp." + key, val)]})
            reject()
    for where in ("extra_kv", "tail_kv"):
        fixture(path, layers=4, **{where: [number("qwen4exp.block_count", 1)]})
        reject()
    fixture(path, layers=4, block_count=1)
    reject()
    for offsets, sizes, mul, other in [
            ([0, 1000], [2], [1, 3], []), ([0], [2, 42], [1, 3], []),
            ([0], [2], [1, 3, 5], []), ([0], [2], [1, 3], [("blk.12.ple_key.weight", 64, 256)])]:
        fixture(path, extra_tensors=ple + other, extra_kv=[array("layers", 0),
                array("layer_multipliers", *mul), array("head_offsets", *offsets),
                array("head_vocab_sizes", *sizes)], **{"ple.ngram_size": 2, "ple.heads_per_ngram": 1,
                "ple.conv_kernel": 4, "embedding_length_per_layer_input": 64})
        reject()

    def split(i):
        return [number("split.no", i), number("split.count", 2), number("split.tensors.count", count)]

    path = fixture(tmp / "part-00001-of-00002.gguf")
    count = struct.unpack_from("<Q", path.read_bytes(), 8)[0] + 1
    base_rope = string(rope) + struct.pack("<If", 6, 1e7)
    fixture(path, extra_kv=split(0) + [base_rope])
    for repeat, valid in [([], True), ([base_rope], True), ([base_rope, base_rope], False),
                          ([number("qwen4exp.expert_used_count", 1)], False),
                          ([string(rope) + struct.pack("<If", 6, 1.0)], False),
                          ([string(eps) + struct.pack("<If", 6, 1e-6)], False),
                          ([string("tokenizer.ggml.tokens") + struct.pack("<IIQ", 9, 8, 2)
                            + string("a") + string("c")], False)]:
        kv = split(1) + repeat
        with (tmp / "part-00002-of-00002.gguf").open("wb") as fp:
            fp.write(struct.pack("<4sIQQ", b"GGUF", 3, 1, len(kv)) + b"".join(kv))
            fp.write(string("unused.weight") + struct.pack("<IQIQ", 1, 64, 0, 0))
            fp.truncate(((fp.tell() + 31) & ~31) + 256)
        if valid:
            run("--dry-run", path, TEST_FORBID_QUEUE="1")
        else:
            reject()
    print("[PASS] per-shard metadata, exact base inventory, token IDs and PLE cardinalities")

    path = fixture(tmp / "paired.gguf")
    draft = tmp / "draft.gguf"
    for flat in (False, True):
        fixture(draft, draft=True, draft_index=0, flat=flat)
        run("--dry-run", path, "--mtp-model", draft, TEST_FORBID_QUEUE="1")
    for hc, hnorm in [(False, (64,)), (True, (256,)), (True, (64, 4))]:
        fixture(draft, draft=True, hc=hc, hnorm=hnorm)
        out = run("run", path, "aa", "8", "--mtp-model", draft, "--mtp-steps", "3")
        assert f"hc={int(hc)} hc_head=0 hnorm_hc={int(hc)}" in out and "[mtp] stats:" in out
    for bad in [dict(hc=False, hnorm=(256,)), dict(hc=False, hnorm=(64, 4)),
                dict(extra_tensors=[("blk.1.attn_norm.weight", 1)]),
                dict(extra_tensors=[("blk.1.ffn_norm.weight", 64)]),
                dict(hc=False, extra_tensors=[("blk.1.hc_attn_norm.weight", 256)]),
                dict(hc=False, extra_tensors=[("blk.1.nextn.hc_head_norm.weight", 256)])]:
        fixture(draft, draft=True, **bad)
        reject("--mtp-model", draft, "--mtp-steps", "3")
    print("[PASS] ordinary and HC draft topology and hidden norms checked before queue creation")
    indexer = indexer_weights(64)
    for key, (kind, shape) in indexer.items():
        for invalid in [(BF16 if kind == F32 else F32, shape), (kind, (*shape, 1)),
                        (kind, (*shape[:-1], shape[-1] + 1))]:
            fixture(draft, draft=True, indexer=indexer | {key: invalid})
            reject("--mtp-model", draft)
    for invalid in [{"q_proj.weight": (BF16, (128, 512))}, {"v_norm.weight": (F32, (128,))}]:
        fixture(draft, draft=True, indexer=invalid)
        reject("--mtp-model", draft)
        fixture(path, indexer=invalid)
        reject()
        fixture(path)
    print("[PASS] indexer names, types, ranks and dimensions checked before queue creation")
    for bad in [dict(arch="wrongexp"), dict(draft_index=2),
                dict(draft_index=0, extra_tensors=[("blk.0.eh_proj.weight", 128, 64)]),
                dict(extra_tensors=[("blk.1.hc_attn_down.weight", 256, 64)]),
                dict(extra_tensors=[("unrelated.eh_proj.weight", 128, 64)]),
                dict(extra_tensors=[("blk.2.nextn.enorm.weight", 64)]),
                dict(vocab=("a", "c")), {"rope.dimension_count": 0},
                *[dict(extra_kv=[string(k) + struct.pack("<If", 6, v)])
                  for k in (rope, eps) for v in (float("nan"), 1.0)]]:
        fixture(draft, draft=True, **bad)
        reject("--mtp-model", draft)
    for key in ("tokenizer.ggml.bos_token_id", "tokenizer.ggml.eos_token_id", "qwen4exp.ple.eos_token_id"):
        for val in (1, 2, 2**31):
            fixture(draft, draft=True, vocab=None, extra_kv=[number(key, val)])
            if val == 1:
                run("--dry-run", path, "--mtp-model", draft, TEST_FORBID_QUEUE="1")
                run("run", path, "aa", "4", "--mtp-model", draft)
            else:
                reject("--mtp-model", draft)
    print("[PASS] exact draft names, compatible numerical metadata and shared vocabulary bounds")


def test_steps(model):
    for val in ("", "0", "-1", "9", "abc", "2x", " 2", "4294967297"):
        for args, env in [(("--mtp-steps", val), {}), (("--mtp-steps=" + val,), {}),
                          ((), {"GZLA_MTP_STEPS": val})]:
            out = run("--dry-run", model, *args, status=1, TEST_FORBID_QUEUE="1", **env)
            assert "Invalid MTP steps" in out, out
    run("--dry-run", model, "--mtp-steps=8", GZLA_MTP_STEPS="1", TEST_FORBID_QUEUE="1")
    print("[PASS] strict CLI and environment MTP step bounds")


@contextmanager
def server(model, pass_fds=(), error=None, tp_args=(), **env):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    with subprocess.Popen([EXE, "serve", model, str(port), "127.0.0.1", "build/kernels", "2048", *tp_args],
                          env=ENV | env, pass_fds=pass_fds, stdout=subprocess.PIPE,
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
            yield client
            client.close()
            if not error:
                proc.terminate()
            log, _ = proc.communicate(timeout=5)
            assert proc.returncode == int(bool(error)) and (not error or error in log), log
            assert "Sanitizer" not in log and "runtime error:" not in log, log
        finally:
            if proc.poll() is None:
                proc.kill()


@contextmanager
def worker(model, status=0, ctx="2048", **env):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        peer = f"127.0.0.1:{sock.getsockname()[1]}"
    args = ["--tp-world-size", "2", "--tp-transport", "tcp", "--tp-peer", peer, "--tp-rank"]
    with subprocess.Popen([EXE, "worker", "--model", model, "--ctx", ctx, *args, "1"],
                          env=ENV | env | {"TEST_TP_RANK": "1"}, text=True,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT) as proc:
        try:
            yield [*args, "0"]
            log, _ = proc.communicate(timeout=10)
            assert proc.returncode == status, log
            if not status:
                assert "shared=no" in log and "[mock] largest window" in log, log
        finally:
            if proc.poll() is None:
                proc.kill()


def test_tp(tmp):
    path = tmp / "tp.gguf"
    opts = ["--tp-world-size", "2", "--tp-transport", "tcp", "--tp-peer", "127.0.0.1:1234"]
    for command in [["run", path, "a", "--tp-rank", "1"], ["serve", path, "--tp-rank", "1"],
                    ["worker", "--model", path, "--ctx", "2048", "--tp-rank", "0"],
                    ["run", path, "a", "--tp-rank", "0", "--mtp-model", "draft.gguf"]]:
        out = run(*command, *opts, status=1, TEST_FORBID_QUEUE="1")
        assert "[tp]" in out and "waiting for worker" not in out, out
        if "--mtp-model" in command:
            assert "MTP is not supported" in out
    dry = ["--dry-run", *opts, "--tp-rank", "0"]
    early = string("qwen4.rope.freq_base") + struct.pack("<If", 6, 1e7)
    fixture(path, arch="qwen4", extra_kv=[early])
    assert "compatible" in run("serve", path, *dry, TEST_FORBID_QUEUE="1")
    mixed = string("qwen4exp.rope.freq_base") + struct.pack("<If", 6, 1e7)
    fixture(path, arch="qwen4", extra_kv=[early, mixed])
    assert "cannot parse GGUF" in run("run", path, *dry, status=1, TEST_FORBID_QUEUE="1")
    fixture(path, expert_count=3)
    assert "even expert count" in run("serve", path, *dry, status=1, TEST_FORBID_QUEUE="1")
    assert "compatible" in run("run", path, "--dry-run", "--tp-world-size", "1", TEST_FORBID_QUEUE="1")
    for d, f, gate, down, arch, e, k in [(2048, 512, Q4, Q4, "qwen4", 256, 8),
                                         (2560, 640, Q4_K, Q5_1, "qwen4exp", 512, 10)]:
        fixture(path, d, f, gate, down, arch=arch, expert_count=e, expert_used_count=k)
        assert f"{e // 2} routed experts per rank" in run("run", path, *dry, TEST_FORBID_QUEUE="1")
    for d, f, gate, down, arch in [(1024, 512, Q4, Q4, "qwen4"), (256, 128, Q4_K, Q5_1, "qwen4exp")]:
        fixture(path, d, f, gate, down, layers=4, arch=arch, tp_markers=True, expert_count=4)
        # Worker backoff must not split the second 640-token chunk.
        with worker(path, TEST_SLOW_WINDOW="1") as args:
            out = run("run", path, "a" * 1281, "4", "build/kernels", "2048", *args, TEST_TP_RANK="0")
            assert "shared=yes" in out and "aaaa\n=== END" in out, out
    with worker(path, status=1, ctx="4096") as args:
        out = run("run", path, "aa", "2", "build/kernels", "2048", *args, status=1, TEST_FORBID_QUEUE="1")
        assert "context or kernel ABI differs" in out, out
    with worker(path, status=1, TEST_FAIL_DECODE="1") as args:
        out = run("run", path, "aa", "2", "build/kernels", "2048", *args, status=1, TEST_TP_RANK="0")
        assert "MoE AllReduce failed" in out and "inference failed at decode step 1" in out, out
    fixture(path, layers=20, tp_markers=True)
    with worker(path) as args, server(path, tp_args=args, TEST_TP_RANK="0") as client:
        for temp in (0, 0.8):
            body = {"prompt": "a" * 1100, "max_tokens": 3, "temperature": temp}
            client.request("POST", "/v1/completions", json.dumps(body))
            resp = client.getresponse()
            data = json.loads(resp.read())
            assert resp.status == 200 and len(data["choices"][0]["text"]) == 3, data
            client.close()
    print("[PASS] TP=2 CLI, sharded Q4/native uploads, SYSTEM fences, adaptive prefill, HTTP reset and shutdown")


def test_server(model):
    with server(model, error="nonfinite GPU result", TEST_FAIL_DECODE="1") as client:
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
        response = client.getresponse()
        body = response.read().decode()
        client.close()
        assert response.status == 200 and '"text":"a"' in body, body
        assert body.count('data: {"error":') == 1 and "[DONE]" not in body, body
    print("[PASS] HTTP streaming fault, one error event, no DONE, exit 1")


def test_cancel(model):
    parent, child = socket.socketpair()
    with parent, child, server(model, (child.fileno(),), TEST_WINDOW_FD=str(child.fileno())) as client:
        parent.settimeout(5)
        for prompt, phase in (("a" * 1300, b"P"), ("aa", b"D")):
            client.request("POST", "/v1/completions", json.dumps({"prompt": prompt, "max_tokens": 64}))
            assert parent.recv(1) == b"P"
            if phase == b"D":
                parent.sendall(b"+")
                assert parent.recv(1) == b"D"
            client.close()  # A clean FIN while the server is inside the mock dispatch.
            parent.sendall(b"+")
            # Any further prefill or decode would block waiting for another ack.
            client.request("GET", "/health")
            response = client.getresponse()
            assert response.status == 200 and json.loads(response.read())["status"] == "ok"
            client.close()
    print("[PASS] clean TCP close cancels prefill and non-streaming decode")


def test_utf8(tmp):
    # GPT-2 byte encoding of x, a four-byte emoji, a three-byte CJK character and END.
    vocab = ("x\u00f0", "\u0141", "\u013a", "\u0122\u00e4", "\u00bd", "\u0142", "E", "N", "D", "a")
    model = fixture(tmp / "utf8.gguf", vocab=vocab)
    with server(model, TEST_SEQUENCE="1") as client:
        for limit, stop, expected, finish in [
                (9, None, "x😀你END", "length"), (9, "END", "x😀你", "stop"),
                (9, "你", "x😀", "stop"), (8, "END", "x😀你EN", "length"),
                (3, None, "x\ufffd", "length")]:
            body = {"prompt": "aa", "stream": True, "max_tokens": limit, "stop": stop}
            client.request("POST", "/v1/completions", json.dumps(body))
            response = client.getresponse()
            events = response.read().split(b"\n\n")
            client.close()
            assert response.status == 200 and events[-2:] == [b"data: [DONE]", b""], events
            choices = [json.loads(event.removeprefix(b"data: ").decode("utf-8"))["choices"][0]
                       for event in events[:-2]]
            assert "".join(c["text"] for c in choices) == expected, events
            assert choices[-1]["finish_reason"] == finish, events
    print("[PASS] UTF-8 SSE deltas, split stop strings and incomplete final character")


def test_half_close(model):
    for allow in ("0", "1"):
        parent, child = socket.socketpair()
        with parent, child, server(model, (child.fileno(),), TEST_WINDOW_FD=str(child.fileno()),
                                   GZLA_ALLOW_HALF_CLOSE=allow) as client:
            parent.settimeout(5)
            for stream in (False, True):
                client.request("POST", "/v1/completions", json.dumps(
                    {"prompt": "aa", "max_tokens": 1, "stream": stream}))
                assert parent.recv(1) == b"P"
                client.sock.shutdown(socket.SHUT_WR)
                parent.sendall(b"+")
                if allow == "1":
                    response = client.getresponse()
                    data = response.read()
                    assert response.status == 200
                    if stream:
                        assert data.endswith(b"data: [DONE]\n\n")
                    else:
                        assert json.loads(data)["choices"][0]["text"] == "a"
                else:
                    assert client.sock.recv(1024) == b""
                client.close()
            # Arrive after the framing check, while the first GPU window is held.
            client.request("POST", "/v1/completions", json.dumps({"prompt": "aa", "max_tokens": 3}))
            assert parent.recv(1) == b"P"
            client.sock.sendall(b"GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n")
            parent.sendall(b"+")
            response = client.getresponse()
            assert response.status == 400 and b"pipelining" in response.read()
            client.close()
    print("[PASS] FIN cancellation, opt-in half-close JSON/SSE and delayed pipeline refusal")


def test_output_bytes(tmp):
    piece = "b" * 300 + "\x00c"
    model = fixture(tmp / "wide.gguf", vocab=(piece.replace("\x00", "\u0100"), "a"))
    out = run("run", model, "aa", "3")
    assert "=== OUTPUT ===\n" + piece * 3 + "\n=== END" in out
    with server(model) as client:
        for stream in (False, True):
            body = {"prompt": "aa", "stream": stream, "max_tokens": 3, "stop": ["z" * 255] * 16}
            client.request("POST", "/v1/completions", json.dumps(body))
            response = client.getresponse()
            data = response.read()
            client.close()
            assert response.status == 200
            if stream:
                chunks = data.split(b"\n\n")
                assert chunks[-2:] == [b"data: [DONE]", b""]
                text = "".join(json.loads(event[6:])["choices"][0]["text"] for event in chunks[:-2])
            else:
                text = json.loads(data)["choices"][0]["text"]
            assert text == piece * 3
    with server(model, TEST_FORBID_SUBMIT="1") as client:
        for stop in ("a" * 255 + "z", ["a" * 252 + "😀"], ["x"] * 16 + ["a"]):
            client.request("POST", "/v1/completions", json.dumps(
                {"prompt": "aa", "stream": True, "stop": stop}))
            response = client.getresponse()
            assert response.status == 400 and b"stop accepts" in response.read()
            client.close()
    print("[PASS] long tokens and embedded NUL in CLI/JSON/SSE, stop limits before prefill")


def test_json_members(model):
    # Keep spellings and duplicates intact on the wire.
    def request(client, stream, fields, status=200):
        body = (r'{"pr\u006fmpt":"aa","max_tok\u0065ns":3,"str\u0065am":' +
                json.dumps(stream) + ',' + fields + '}')
        client.request("POST", "/v1/completions", body.encode())
        response = client.getresponse()
        data = response.read()
        client.close()
        assert response.status == status, (body, data)
        if status == 400:
            assert json.loads(data)["error"]["type"] == "invalid_request_error", data
            return
        if stream:
            events = data.split(b"\n\n")
            assert events[-2:] == [b"data: [DONE]", b""], events
            chunks = [json.loads(event[6:]) for event in events[:-2]]
            assert chunks[-1]["usage"]["prompt_tokens"] == 2, chunks
            choices = [chunk["choices"][0] for chunk in chunks[:-1]]
        else:
            choices = json.loads(data)["choices"]
        return "".join(c["text"] for c in choices), choices[-1]["finish_reason"]

    literal, escaped = "stop", r"st\u006fp"
    options = r'"stream_\u006fptions":{"include_\u0075sage":true},'
    with server(model) as client:
        for stream in (False, True):
            for value, expected in [("a", ("", "stop")), ("x" * 251 + "😀", ("aaa", "length")),
                                    (["x"] * 15 + ["a"], ("", "stop"))]:
                for key in (literal, escaped, r"\u0073\u0074\u006F\u0070"):
                    fields = options + f'"{key}":' + json.dumps(value)
                    assert request(client, stream, fields) == expected, fields
            # Unknown names must never alias a recognized prefix. Names in a
            # different object also have their own duplicate set.
            fields = (options + r'"stop\u0000":"a","stop\uD83D\uDE00":"a","\"\\\/\b\f\n\r\t":0,'
                      + '"stop' + 'x' * 512 + r'":"a","other":{"stop":"a"},"stop":"b"')
            assert request(client, stream, fields) == ("aaa", "length")

    with server(model, TEST_FORBID_SUBMIT="1") as client:
        for stream in (False, True):
            for key in (literal, escaped):
                for value in ("a", "x" * 256, "x" * 252 + "😀", ["x"] * 16 + ["a"]):
                    field = f'"{key}":' + json.dumps(value)
                    if value != "a":
                        request(client, stream, field, 400)
                    for first in (literal, escaped):
                        request(client, stream, f'"{first}":"b",' + field, 400)
            for fields in [r'"prompt":"b"', r'"max_tokens":1', r'"stream":false',
                           r'"stream_options":{"include_usage":true,"include_\u0075sage":false}',
                           r'"messages":[{"role":"user","r\u006fle":"other"}]',
                           r'"chat_template_kwargs":{"thinking":false,"think\u0069ng":true}',
                           r'"st\uD800op":1', r'"st\uDC00op":1', r'"st\uD800\u006fP":1']:
                request(client, stream, fields, 400)
    print("[PASS] JSON/SSE decoded keys, nested members, stop limits and duplicates before prefill")


def test_canary():
    for mode, value in (("control", "1"), ("active", "0xffffffff"),
                        ("inactive", "0xfffffffe"), ("empty", "0")):
        assert "[PASS] trap-canary" in run("trap-canary", mode, TEST_CANARY=value)
        if mode != "control":
            assert "[FAIL] trap-canary" in run("trap-canary", mode, status=1,
                                               TEST_CANARY=value, TEST_FALLTHROUGH="1")
    print("[PASS] simulated trap-canary control, three EXEC masks and ignored traps")


def test_draft_history(tmp):
    eps = string("qwen4exp.attention.layer_norm_rms_epsilon") + struct.pack("<If", 6, 1.0)
    base = fixture(tmp / "history.gguf", extra_kv=[eps], markers=True)
    draft = fixture(tmp / "draft.gguf", draft=True, vocab=None)
    run("run", base, "aa", "2", TEST_EPS="1")
    args = ("run", base, "aaa", "13", "--mtp-model", draft, "--mtp-steps", "3")
    out = run(*args, TEST_KV_TRACE="1", TEST_EPS="1")
    trace = re.findall(r"\[draft\] slot=(\d+) rope=(\d+) token=(\d+) row=(-?\d+)", out)
    observed = [tuple(map(int, line)) for line in trace]
    # Two full accepts, one acceptance and a correction, then reuse the
    # first rejected slot. The extra input uses target row K-1, then row K.
    slots = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 10, 11, 12]
    rows = [-1, -1, -1, 2, 3, -1, -1, 2, 3, -1, -1, 1, -1, -1]
    expected = [(pos, pos + 2, int(i not in (0, 4, 8, 11)), rows[i]) for i, pos in enumerate(slots)]
    assert observed == expected, (observed, out)
    assert "steps=4 drafted=12 accepted=8" in out
    run(*args, TEST_KV_TRACE="1", TEST_BAD_VERIFY="1", status=1)
    print("[PASS] continuous draft KV slots, token/hidden/RoPE pairing, rollback and model epsilon")


def main():
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        test_canary()
        test_schema(tmp)
        test_tp(tmp)
        test_flash_draft(tmp)
        test_draft_history(tmp)
        test_output_bytes(tmp)
        test_metadata(tmp)
        small = fixture(tmp / "small.gguf")
        test_resource_words(tmp, small)
        test_steps(small)
        out = run("run", small, "aa", "2", status=1, TEST_BAD_ARGMAX="1")
        assert "queue disabled" in out and "inference failed at decode step 1" in out, out
        print("[PASS] out-of-vocabulary forward_argmax result faults the queue")
        test_cancel(small)
        test_half_close(small)
        test_json_members(small)
        test_utf8(tmp)
        base = fixture(tmp / "base.gguf", layers=48)
        draft = fixture(tmp / "draft.gguf", draft=True, draft_index=48)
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
