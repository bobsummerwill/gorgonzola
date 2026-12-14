"""Locate named descriptors in the little-endian ELF64 files produced by Clang and LLD."""
import struct


def kernel_descriptors(elf):
    """Return {kernel: (descriptor file offset, function byte size)} for .o or .hsaco."""
    if elf[:6] != b"\x7fELF\x02\x01":
        raise ValueError("expected little-endian ELF64")
    shoff, stride, count = struct.unpack_from("<Q10xHH", elf, 40)
    sections = [struct.unpack_from("<IIQQQQIIQQ", elf, shoff + i * stride) for i in range(count)]
    descriptors, sizes = {}, {}
    for _, kind, _, _, start, length, link, _, _, step in sections:
        if kind != 2:  # SHT_SYMTAB
            continue
        for pos in range(start, start + length, step):
            key, info, _, index, value, size = struct.unpack_from("<IBBHQQ", elf, pos)
            key += sections[link][4]
            name = elf[key:elf.index(b"\0", key)].decode()
            if info & 15 == 2:  # STT_FUNC
                sizes[name] = size
            elif name.endswith(".kd"):
                addr, offset, section_size = sections[index][3:6]
                if info & 15 != 1 or size != 64 or not 0 <= value - addr <= section_size - size:
                    raise ValueError(f"invalid descriptor {name}")
                descriptors[name[:-3]] = offset + value - addr
    return {name: (pos, sizes[name]) for name, pos in descriptors.items()}
