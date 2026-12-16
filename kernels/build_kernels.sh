#!/usr/bin/env bash
set -euo pipefail
export LC_ALL=C

# Include names and file boundaries. One identity covers the entire kernel set.
digest=$(sha256sum kernels/*.cl kernels/*.h | sha256sum)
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
# ld.lld, else any LLD in GNU flavour (GZLA_LLD, or rustup's rust-lld).
if [ -n "${GZLA_LLD:-}" ]; then
    LLD=("$GZLA_LLD" -flavor gnu)
elif tool=$(find_tool ld.lld); then
    LLD=("$tool")
elif tool=$(command -v rust-lld 2>/dev/null || ls "$HOME"/.rustup/toolchains/*/lib/rustlib/*/bin/rust-lld 2>/dev/null | head -n1) \
        && [ -n "$tool" ]; then
    LLD=("$tool" -flavor gnu)
else
    echo "ERROR: ld.lld not found (needed to link AMDGPU HSACO; set GZLA_LLD to an LLD binary)" >&2
    exit 1
fi

echo "[kernels] clang=$CLANG lld=${LLD[0]} mcpu=$MCPU abi=$abi"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
for src in kernels/*.cl; do
    base=$(basename "$src" .cl)
    obj="$work/$base.o"
    asm="$work/$base.s"
    hsaco="$OUT_DIR/${base}.hsaco"
    "$CLANG" --target=amdgcn-amd-amdhsa -mcpu="$MCPU" -nogpulib -O3 \
        -Werror -DGZLA_ABI_HASH="$abi" -include kernels/entry.h -S "$src" -o "$asm"
    "$CLANG" --target=amdgcn-amd-amdhsa -mcpu="$MCPU" -c "$asm" -o "$obj"
    "${LLD[@]}" -shared "$obj" -o "$hsaco"
    echo "  built $hsaco ($(stat -c%s "$hsaco") bytes)"
done

# Only fresh compiler output can supply the trusted host ABI.
python3 tools/kernel_manifest.py "$abi" "$work"/*.s > "$work/manifest.h"
if ! cmp -s "$work/manifest.h" src/kernel_abi_manifest.h; then
    mv "$work/manifest.h" src/kernel_abi_manifest.h
fi
