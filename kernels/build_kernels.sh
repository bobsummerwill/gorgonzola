#!/usr/bin/env bash
set -euo pipefail

MCPU="${GORGONZOLA_MCPU:-gfx1151}"
OUT_DIR="${1:-build/kernels}"
mkdir -p "$OUT_DIR"

# Locate LLVM clang + ld.lld (prefer ROCm LLVM if installed, else PATH)
find_tool() {
    local name="$1"
    for dir in "${ROCM_LLVM_BIN:-}" "$HOME/opt/rocm-10.2/llvm/bin" /opt/rocm/llvm/bin /usr/bin; do
        if [ -n "$dir" ] && [ -x "$dir/$name" ]; then
            echo "$dir/$name"
            return 0
        fi
    done
    command -v "$name" 2>/dev/null || return 1
}

CLANG=$(find_tool clang) || { echo "ERROR: clang not found" >&2; exit 1; }
LLD=$(find_tool ld.lld) || { echo "ERROR: ld.lld not found (needed to link AMDGPU HSACO)" >&2; exit 1; }

echo "[kernels] clang=$CLANG lld=$LLD mcpu=$MCPU"
for src in kernels/*.cl; do
    base=$(basename "$src" .cl)
    obj="$OUT_DIR/${base}.o"
    hsaco="$OUT_DIR/${base}.hsaco"
    "$CLANG" --target=amdgcn-amd-amdhsa -mcpu="$MCPU" -nogpulib -O3 -c "$src" -o "$obj"
    "$LLD" -shared "$obj" -o "$hsaco"
    rm -f "$obj"
    echo "  built $hsaco ($(stat -c%s "$hsaco") bytes)"
done
