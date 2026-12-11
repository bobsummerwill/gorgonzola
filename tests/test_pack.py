#!/usr/bin/env python3
import math
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import gzla_pack


def test_roundtrip():
    K = 2048
    row = [math.sin(k * 0.031) * 1.25 for k in range(K)]
    packed = gzla_pack.pack_q4_row(row)
    assert len(packed) == (K // 1024) * 640
    unpacked = gzla_pack.unpack_q4_row(packed, K)
    max_err = max(abs(a - b) for a, b in zip(row, unpacked))
    # 4-bit symmetric quantization step is amax/7 -> max error <= amax/14 ~= 0.09
    assert max_err < 0.12, f"max_err too high: {max_err}"

    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / "sample.gzla"
        gzla_pack.write_gzla(out, 1, K, 495, packed)
        raw = out.read_bytes()
        assert raw[:4] == b"GZL1"
        assert len(raw) == 4096 + len(packed)
    print(f"  [PASS] test_pack roundtrip (max_q4_err={max_err:.4f})")


if __name__ == "__main__":
    test_roundtrip()
