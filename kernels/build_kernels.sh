#!/usr/bin/env bash
set -euo pipefail
export LC_ALL=C

# Include names and file boundaries. One identity covers the entire kernel set.
digest=$(sha256sum kernels/*.cl kernels/entry.h | sha256sum)
abi="0x${digest:0:16}UL"
if [[ ${1:-} == --header ]]; then
    tmp=$(mktemp "$2.XXXXXX")
    trap 'rm -f "$tmp"' EXIT
    printf '#define GZLA_ABI_HASH %s\n' "$abi" > "$tmp"
    if ! cmp -s "$tmp" "$2"; then mv "$tmp" "$2"; fi
    exit 0
fi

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

echo "[kernels] clang=$CLANG lld=$LLD mcpu=$MCPU abi=$abi"
for src in kernels/*.cl; do
    base=$(basename "$src" .cl)
    obj="$OUT_DIR/${base}.o"
    hsaco="$OUT_DIR/${base}.hsaco"
    "$CLANG" --target=amdgcn-amd-amdhsa -mcpu="$MCPU" -nogpulib -O3 \
        -DGZLA_ABI_HASH="$abi" -include kernels/entry.h -c "$src" -o "$obj"
    "$LLD" -shared "$obj" -o "$hsaco"
    rm -f "$obj"
    echo "  built $hsaco ($(stat -c%s "$hsaco") bytes)"
done
