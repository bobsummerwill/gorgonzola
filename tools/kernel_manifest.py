"""Derive the host allowlist from fresh Clang assembly and its unlinked objects."""
import re
import struct
import sys
from pathlib import Path

from kernel_elf import kernel_descriptors

expected = {
    "private_segment_fixed_size": 0, "uses_dynamic_stack": 0, "wavefront_size32": 1,
    "user_sgpr_count": 2, "user_sgpr_kernarg_segment_ptr": 1,
    "enable_private_segment": 0, "system_sgpr_workgroup_id_x": 1,
    "system_sgpr_workgroup_id_z": 0, "system_sgpr_workgroup_info": 0,
    "system_vgpr_workitem_id": 0,
    "float_round_mode_32": 0, "float_round_mode_16_64": 0,
    "float_denorm_mode_32": 3, "float_denorm_mode_16_64": 3,
    "dx10_clamp": 1, "ieee_mode": 1, "fp16_overflow": 0,
    "workgroup_processor_mode": 1, "memory_ordered": 1, "forward_progress": 1,
    "shared_vgpr_count": 0,
}
rows = {}
for path in sys.argv[2:]:
    source = Path(path).read_text()
    kernels = re.findall(r"\.amdhsa_kernel\s+(\w+)(.*?)\.end_amdhsa_kernel", source, re.S)
    if not kernels or not re.search(r'\.amdgcn_target "(?:amdgcn|amdgpu11\.51)-amd-amdhsa-(?:unknown-)?gfx1151"', source):
        sys.exit(f"Unsupported kernel assembly in {path}")
    obj = Path(path).with_suffix(".o").read_bytes()
    descriptors = kernel_descriptors(obj)
    if set(descriptors) != {name for name, _ in kernels}:
        sys.exit(f"Assembly and object kernel lists differ in {path}")
    for name, block in kernels:
        fields = {key: int(value) for key, value in re.findall(r"\.amdhsa_(\w+)\s+(\d+)", block)}
        for key, value in expected.items():
            if fields.get(key) != value:
                sys.exit(f"{name} requires {key}={value}")
        y = fields["system_sgpr_workgroup_id_y"]
        size = fields["kernarg_size"]
        lds = fields["group_segment_fixed_size"]
        if name in rows or y not in (0, 1) or lds > 65536 or not 0 < size <= 256 or size % 4:
            sys.exit(f"Duplicate or unsupported kernel {name}")
        # gfx1151 wave32 allocates VGPRs in groups of eight. The fixed high
        # bits encode the FP and scheduling modes checked above.
        vgprs = fields["next_free_vgpr"]
        offset, code_bytes = descriptors[name]
        if not 0 < vgprs <= 256 or not code_bytes:
            sys.exit(f"Invalid VGPR count or function size for {name}")
        rsrc1 = 0xe0af0000 | ((vgprs - 1) // 8)
        rsrc2 = 0x84 | y << 8  # two user SGPRs, X and optionally Y
        # instprefsize is resolved by the assembler. Use the actual symbol
        # size since inline assembly can change Clang's estimated length.
        rsrc3 = min(63, (code_bytes + 127) // 128) << 4
        if struct.unpack_from("<III", obj, offset + 44) != (rsrc3, rsrc1, rsrc2):
            sys.exit(f"Unexpected gfx1151 resource words for {name}")
        rows[name] = (f'    {{"{name}", {size}, {lds}, 0, 0x0408, '
                      f'0x{rsrc1:08x}, 0x{rsrc2:04x}, 0x{rsrc3:04x}}},')
print("/* Generated from fresh gfx1151 assembly and objects by make kernels. */")
print(f'_Static_assert(GZLA_ABI_HASH == {sys.argv[1]}, "stale kernel ABI manifest: run make kernels");')
print("static const struct kernel_abi {")
print("    const char *name;")
print("    uint32_t args, group, priv, properties, rsrc1, rsrc2, rsrc3;")
print("} kernel_abi[] = {")
for name in sorted(rows):
    print(rows[name])
print("};")
