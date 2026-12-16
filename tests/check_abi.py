"""Cross-check linked gfx1151 LLVM metadata with every host dispatch site."""
from collections import Counter
from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
from kernel_elf import kernel_descriptors


def run(*args):
    return subprocess.check_output(args, text=True)


def metadata():
    manifest = {name: tuple(int(v, 0) for v in values)
                for name, *values in re.findall(
                    r'\{"(\w+)", (\d+), (\d+), 0, 0x0408, (0x\w+), (0x\w+), (0x\w+)\}',
                    Path("src/kernel_abi_manifest.h").read_text())}
    kernels = {}
    kinds = Counter()
    for path in sorted(Path("build/kernels").glob("*.hsaco")):
        elf = path.read_bytes()
        descriptors = kernel_descriptors(elf)
        notes = run("llvm-readobj", "--notes", path).split("AMDGPU Metadata: ---")[1]
        meta = yaml.safe_load(notes.split("...")[0])
        assert meta["amdhsa.target"].endswith("gfx1151")
        assert set(descriptors) == {k[".name"] for k in meta["amdhsa.kernels"]}, path
        for entry in meta["amdhsa.kernels"]:
            name = entry[".name"]
            assert name not in kernels and entry[".symbol"] == name + ".kd"
            size, lds, rsrc1, rsrc2, rsrc3 = manifest[name]
            offset, code_bytes = descriptors[name]
            assert struct.unpack_from("<III", elf, offset + 44) == (rsrc3, rsrc1, rsrc2), name
            # LLVM can reserve extra VGPRs for occupancy. The manifest binds
            # the exact allocation, while metadata counts registers used.
            assert entry[".workgroup_processor_mode"] == 1 and rsrc1 & ~63 == 0xe0af0000, name
            assert 0 < entry[".vgpr_count"] <= 8 * ((rsrc1 & 63) + 1) <= 256, name
            assert code_bytes > 0 and rsrc3 == min(63, (code_bytes + 127) // 128) << 4, name
            assert entry[".kernarg_segment_size"] == size <= 256
            assert entry[".group_segment_fixed_size"] == lds <= 65536
            assert entry[".wavefront_size"] == 32 and not entry[".uses_dynamic_stack"]
            assert entry[".private_segment_fixed_size"] == 0 and rsrc2 in (0x84, 0x184)
            assert entry[".sgpr_spill_count"] == entry[".vgpr_spill_count"] == 0, name
            signature = []
            for arg in entry[".args"]:
                if arg[".value_kind"] == "global_buffer":
                    assert arg[".address_space"] == "global" and arg[".type_name"].endswith("*")
                    kind = "pointer"
                else:
                    assert arg[".value_kind"] == "by_value"
                    kind = arg[".type_name"]
                signature.append((arg[".offset"], arg[".size"], kind))
                kinds[kind] += 1
            assert signature[-1][0] + signature[-1][1] == size
            kernels[name] = (size, signature)
            print(f"{name:40} LDS={lds:5} KA={size:3} "
                  f"RSRC1={rsrc1:#010x} RSRC2={rsrc2:#05x} RSRC3={rsrc3:#05x}")
    assert kernels.keys() == manifest.keys()
    registers = Counter(hex(v[3]) for v in manifest.values())
    print(f"[PASS] {len(kernels)} LLVM signatures, {dict(kinds)}, RSRC2 {dict(registers)}, zero spills")
    return kernels


# Struct declarations are local to their call sites. Generate a C probe using
# those declarations verbatim so both host compilers supply the real layout.
STRUCT = re.compile(r"(struct\s+(?:__attribute__\(\(packed\)\)\s*)?\{([^{}]+)\})\s*(\w+)\s*=")
DISPATCH = re.compile(r"gzla_kfd_dispatch_\w+\(\s*&\w+->kfd,\s*(?:&\w+->k_(\w+)|k),"
                      r"[^;]*?&(\w+),\s*sizeof\(\2\)")
TYPES = {"uint64_t": "pointer", "uint32_t": "uint", "int32_t": "int", "float": "float"}


def host_layouts(tmp, kernels):
    code = ["#include <stdint.h>", "#include <stdio.h>", "#include <stddef.h>", "int main(void) {"]
    checks, declarations = [], []
    for path in (Path("src/engine.c"), Path("src/qwen4.c")):
        source = path.read_text()
        bindings = {field: name for name, field in re.findall(
            r'(?:get_kern|load_one)\([^\n]*?"(\w+)",[^\n]*?->k_(\w+)\)', source)}
        decl = {}
        for m in STRUCT.finditer(source):
            index = len(declarations)
            declarations.append((path, m[3]))
            decl.setdefault(m[3], []).append((m.start(), index))
            code.append(f'typedef {m[1]} T{index}; printf("%zu", sizeof(T{index}));')
            for group in re.sub(r"/\*.*?\*/", "", m[2], flags=re.S).split(";"):
                if not group.strip():
                    continue
                ctype, fields = group.split(None, 1)
                for field in map(str.strip, fields.split(",")):
                    if not field.startswith("pad"):
                        code.append(f'printf(" %zu %zu {TYPES[ctype]}", offsetof(T{index}, {field}), '
                                    f'sizeof(((T{index}*)0)->{field}));')
            code.append('puts("");')
        calls = list(DISPATCH.finditer(source))
        assert len(calls) == source.count("gzla_kfd_dispatch_"), path
        for call in calls:
            line = source.count("\n", 0, call.start()) + 1
            _, index = max(item for item in decl[call[2]] if item[0] < call.start())
            if call[1]:
                fields = [call[1]]
            else:
                # Indirect dispatch picks k from the variants in this function.
                start = source.rindex("\nstatic int ", 0, call.start())
                body = source[start:call.start()]
                fields = re.findall(r"&(?:m|tp)->k_(\w+)", body)
                if "dispatch_gemv_ex(" in body:
                    # The early, fixed-K return has a shorter argument list.
                    fixed = "gzla_kfd_dispatch_ex(" not in body
                    fields = [f for f in fields if bool(re.search(r"_k(256|512)$", f)) == fixed]
            assert fields, (path, line)
            for field in fields:
                checks.append((index, bindings[field], line))
        print(f"{path}: {len(bindings)} bindings, {len(calls)} dispatches")
    assert len({c[0] for c in checks}) == len(declarations)
    assert {c[1] for c in checks} == set(kernels)
    code.append("}")
    probe = tmp / "layout.c"
    probe.write_text("\n".join(code))
    for cc in ("gcc", "clang"):
        exe = tmp / cc
        run(cc, "-std=c11", "-Wall", "-Wextra", "-Werror", probe, "-o", exe)
        layouts = run(exe).splitlines()
        padding = Counter()
        for index, name, line in checks:
            values = layouts[index].split()
            total = int(values[0])
            fields = [(int(o), int(w), k) for o, w, k in zip(values[1::3], values[2::3], values[3::3])]
            size, signature = kernels[name]
            assert fields == signature and total == (size + 7) & ~7, (
                cc, declarations[index], line, name, fields, signature, total, size)
            padding[total - size] += 1
        print(f"[PASS] {cc}: {len(declarations)} structs, {len(checks)} dispatch variants, "
              f"LLVM offsets, sizes and kinds match, tail bytes {dict(padding)}")


def trap(tmp):
    obj, binary = tmp / "trap.o", tmp / "trap.bin"
    run("clang", "-target", "amdgcn-amd-amdhsa", "-mcpu=gfx1151", "-c", "tests/trap.s", "-o", obj)
    run("llvm-objcopy", "--dump-section", f".text={binary}", obj, tmp / "copy.o")
    probe = tmp / "trap.c"
    probe.write_text('''#include "trap.h"
#include <stdio.h>
int main(void) {
    uint32_t code[GZLA_TRAP_WORDS];
    gzla_trap_program(code, UINT64_C(0x0123456789abcdef));
    return fwrite(code, sizeof(code), 1, stdout) != 1;
}''')
    run("gcc", "-Isrc", "-Wall", "-Wextra", "-Werror", probe, "-o", tmp / "trap")
    actual = subprocess.check_output([tmp / "trap"])
    assert actual == binary.read_bytes()
    print("[PASS]", run("clang", "--version").splitlines()[0], "gfx1151 trap program", actual.hex(" ", 4))


def attention(tmp):
    decode = Path("kernels/qwen4_ops.cl").read_text()
    batch = Path("kernels/qwen4_prefill.cl").read_text()
    with (tmp / "qsa_bodies.h").open("w") as header:
        for source, names in [(decode, ["fast_sigmoid", "qsa_qk_norm_rope_kv", "qsa_gqa_attn_gated"]),
                              (batch, ["qsa_qk_norm_rope_kv_batch", "qsa_gqa_attn_gated_batch"])]:
            for name in names:
                body = re.search(r"(?:float|void) " + name + r"\(.*?\n}", source, re.S)
                assert body, name
                # Translate the OpenCL address space and vector literal spelling to C.
                code = body[0].replace("(local half8 *)", "(half8 *)")
                print(re.sub(r"\(half2\)\((p_h\[.\], p_h\[.\])\)", r"(half2){\1}", code), file=header)
    run("clang", "-std=c11", "-Wall", "-Wextra", "-Werror", "-Wno-psabi",
        "-O1", "-g", "-fsanitize=address,undefined", "-fno-sanitize-recover=all",
        "-Isrc", "-Ikernels", "-I", tmp, "tests/test_attention.c", "-o", tmp / "qsa", "-lm", "-pthread")
    print(subprocess.check_output([tmp / "qsa"], text=True, timeout=60).strip())


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as directory:
        trap(Path(directory))
        attention(Path(directory))
        host_layouts(Path(directory), metadata())
