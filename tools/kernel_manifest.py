"""Derive the host allowlist from Clang assembly, before loading any HSACO."""
import re
import sys
from pathlib import Path

expected = {
    "private_segment_fixed_size": 0, "uses_dynamic_stack": 0, "wavefront_size32": 1,
    "user_sgpr_count": 2, "user_sgpr_kernarg_segment_ptr": 1,
    "enable_private_segment": 0, "system_sgpr_workgroup_id_x": 1,
    "system_sgpr_workgroup_id_z": 0, "system_sgpr_workgroup_info": 0,
    "system_vgpr_workitem_id": 0,
}
rows = {}
for path in sys.argv[2:]:
    source = Path(path).read_text()
    kernels = re.findall(r"\.amdhsa_kernel\s+(\w+)(.*?)\.end_amdhsa_kernel", source, re.S)
    if not kernels or "amdgcn-amd-amdhsa-unknown-gfx1151" not in source:
        sys.exit(f"Unsupported kernel assembly in {path}")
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
        # Exactly two user SGPRs, X and optionally Y. All other bits zero.
        rows[name] = f'    {{"{name}", {size}, {lds}, 0, 0x0408, 0x{0x84 | y << 8:04x}}},'
print("/* Generated from gfx1151 .amdhsa_kernel directives by make kernels. */")
print(f'_Static_assert(GZLA_ABI_HASH == {sys.argv[1]}, "stale kernel ABI manifest: run make kernels");')
print("static const struct kernel_abi {")
print("    const char *name;")
print("    uint32_t args, group, priv, properties, rsrc2;")
print("} kernel_abi[] = {")
for name in sorted(rows):
    print(rows[name])
print("};")
