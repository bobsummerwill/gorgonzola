#!/usr/bin/env python3
"""Gorgonzola (.gzla) offline wave32-pre-swizzled weight packer & verifier."""
import argparse
import math
import struct
import sys
from pathlib import Path

GZLA_MAGIC = 0x314C5A47  # "GZL1"
GZLA_VERSION = 1
SUPERBLOCK_WEIGHTS = 1024  # 32 lanes x 32 weights/lane
SUPERBLOCK_BYTES = 640     # 32*4B scales + 16*32B packed int4


def clamp_i4(v: int) -> int:
    return -8 if v < -8 else (7 if v > 7 else v)


def pack_q4_row(row: list[float]) -> bytes:
    K = len(row)
    if K % SUPERBLOCK_WEIGHTS != 0:
        raise ValueError(f"K={K} must be a multiple of {SUPERBLOCK_WEIGHTS}")
    out = bytearray()
    for sb in range(K // SUPERBLOCK_WEIGHTS):
        base = sb * SUPERBLOCK_WEIGHTS
        scales = [0.0] * 32
        quants = bytearray(16 * 32)
        for lane in range(32):
            g = row[base + lane * 32 : base + (lane + 1) * 32]
            amax = max(abs(v) for v in g)
            scale = amax / 7.0 if amax > 0.0 else 0.0
            inv_s = 1.0 / scale if scale > 0.0 else 0.0
            scales[lane] = scale
            for p in range(16):
                q0 = clamp_i4(int(round(g[2 * p] * inv_s)))
                q1 = clamp_i4(int(round(g[2 * p + 1] * inv_s)))
                quants[p * 32 + lane] = (q0 & 0x0F) | ((q1 & 0x0F) << 4)
        out.extend(struct.pack("<32f", *scales))
        out.extend(quants)
    return bytes(out)


def unpack_q4_row(buf: bytes, K: int) -> list[float]:
    n_sb = K // SUPERBLOCK_WEIGHTS
    if len(buf) != n_sb * SUPERBLOCK_BYTES:
        raise ValueError("buffer length mismatch")
    out = [0.0] * K
    for sb in range(n_sb):
        off = sb * SUPERBLOCK_BYTES
        scales = struct.unpack_from("<32f", buf, off)
        quants = buf[off + 128 : off + 640]
        base = sb * SUPERBLOCK_WEIGHTS
        for lane in range(32):
            s = scales[lane]
            for p in range(16):
                packed = quants[p * 32 + lane]
                q0 = packed & 0x0F
                if q0 >= 8:
                    q0 -= 16
                q1 = (packed >> 4) & 0x0F
                if q1 >= 8:
                    q1 -= 16
                out[base + lane * 32 + 2 * p] = q0 * s
                out[base + lane * 32 + 2 * p + 1] = q1 * s
    return out


def write_gzla(path: Path, M: int, K: int, target_arch: int, payload: bytes) -> None:
    # Matches gzla_header_t (14 x uint32 + 1 x uint64 = 64 bytes)
    hdr = struct.pack(
        "<14IQ",
        GZLA_MAGIC,
        GZLA_VERSION,
        target_arch,
        2,          # GZLA_DTYPE_Q4_G32
        K,          # d_model
        M,          # d_ff
        0, 0, 0, 1, 0, 0, 0,
        1,          # n_tensors
        4096,       # data_offset
    )
    name = b"weight_q4".ljust(64, b"\x00")
    tdesc = name + struct.pack("<6I2Q", 2, 2, M, K, 0, 0, 0, len(payload))
    pad = b"\x00" * (4096 - len(hdr) - len(tdesc))
    path.write_bytes(hdr + tdesc + pad + payload)


def main() -> int:
    ap = argparse.ArgumentParser(description="Pack synthetic or raw FP32 weights into .gzla")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--rows", type=int, default=64)
    ap.add_argument("--cols", type=int, default=1024)
    ap.add_argument("--arch", type=int, default=395, choices=[395, 495])
    args = ap.parse_args()

    payload = bytearray()
    for m in range(args.rows):
        row = [math.sin((m * 13 + k) * 0.017) for k in range(args.cols)]
        payload.extend(pack_q4_row(row))
    write_gzla(args.out, args.rows, args.cols, args.arch, bytes(payload))
    print(f"Wrote {args.out} ({len(payload)} payload bytes, {args.rows}x{args.cols}, arch={args.arch})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
