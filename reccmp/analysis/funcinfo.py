"""Parsing SEH (Structured Exception Handling) data.
https://www.openrce.org/articles/full_view/21"""

import re
import struct
from bisect import bisect_right
from typing import Iterator, NamedTuple
from typing_extensions import Buffer
from reccmp.formats import PEImage

# Magic strings:
# - 0x19930520: up to VC6
# - 0x19930521: VC7.x(2002-2003)
# - 0x19930522: VC8 (2005)
FUNCINFO_MAGIC_RE = re.compile(rb"\x20\x05\x93\x19", flags=re.S)


# Match `mov eax, ____` instructions followed by jmp opcode. `B8 .... E9`
MOV_EAX_RE = re.compile(rb"(?=\xb8(.{4})\xe9)", flags=re.S)


# Match the start of a function that uses `__try`, as compiled by VC6 and earlier:
# push ebp / mov ebp, esp / push -1 / push <scope table> / push <handler> / mov eax, fs:[0]
SCOPE_TABLE_PROLOG_RE = re.compile(
    rb"(?=\x55\x8b\xec\x6a\xff\x68(.{4})\x68.{4}\x64\xa1\x00\x00\x00\x00)", flags=re.S
)


class UnwindMapEntry(NamedTuple):
    target_state: int
    action_addr: int


class FuncInfo(NamedTuple):
    addr: int
    unwinds: tuple[UnwindMapEntry, ...]


class ScopeTableEntry(NamedTuple):
    enclosing_level: int
    filter_addr: int  # Zero for `__finally`
    handler_addr: int


class ScopeTable(NamedTuple):
    addr: int
    function_addr: int
    entries: tuple[ScopeTableEntry, ...]


def find_funcinfo_offsets_in_buffer(buf: Buffer) -> Iterator[int]:
    """Return offsets of the FuncInfo magic number."""
    for match in FUNCINFO_MAGIC_RE.finditer(buf):
        yield match.start()


def find_funcinfo_in_buffer(buf: Buffer, base_addr: int) -> Iterator[FuncInfo]:
    """Parse the FuncInfo struct and return its location."""
    for ofs in find_funcinfo_offsets_in_buffer(buf):
        # TODO: The structure may vary depending on the magic string.
        # We support format 19930520 to start.
        max_state, unwind_map_addr = struct.unpack_from("<4x2I", buf, offset=ofs)

        # Unwind offset is an absolute address.
        unwind_map_ofs = unwind_map_addr - base_addr
        unwinds = tuple(
            UnwindMapEntry(
                *struct.unpack_from("<iI", buf, offset=unwind_map_ofs + 8 * i)
            )
            for i in range(max_state)
        )

        yield FuncInfo(addr=base_addr + ofs, unwinds=unwinds)


def find_funcinfo(image: PEImage) -> Iterator[FuncInfo]:
    """Find all FuncInfo structs in the image."""
    for region in image.get_const_regions():
        yield from find_funcinfo_in_buffer(region.data, region.addr)


def find_mov_eax_jmp_in_buffer(
    buf: Buffer, base_addr: int = 0
) -> Iterator[tuple[int, bytes]]:
    """Return offsets in the buffer that match a `mov eax, ____` instruction followed by `jmp`."""
    for match in MOV_EAX_RE.finditer(buf):
        yield (base_addr + match.start(), match.group(1))


def find_eh_handlers(image: PEImage) -> Iterator[tuple[int, FuncInfo]]:
    """Find each SEH handler function and its associated FuncInfo struct."""

    # There can be multiple code and const data sections in a program.
    # I'm not sure how the pairing of those would work (or if we could recognize it)
    # so we begin by detecting all FuncInfo structs before searching for the handlers.
    all_funcinfo = list(find_funcinfo(image))

    # Convert the FuncInfo address back into the LE byte string so it's easier to match it.
    bytes_to_addr = {struct.pack("<I", f.addr): f for f in all_funcinfo}

    for region in image.get_code_regions():
        for handler_addr, funcinfo_bytes in find_mov_eax_jmp_in_buffer(
            region.data, region.addr
        ):
            # If the address in the MOV EAX is one of our FuncInfo addresses
            if (funcinfo := bytes_to_addr.get(funcinfo_bytes)) is not None:
                # Return the EH handler address and the referenced FuncInfo struct
                yield (handler_addr, funcinfo)


def find_scope_table_prologs_in_buffer(
    buf: Buffer, base_addr: int = 0
) -> Iterator[tuple[int, int]]:
    """Return the address of each function that sets up a scope table
    and the address of the table."""
    for match in SCOPE_TABLE_PROLOG_RE.finditer(buf):
        (table_addr,) = struct.unpack("<I", match.group(1))
        yield (base_addr + match.start(), table_addr)


def read_scope_table(
    buf: Buffer, offset: int, end: int, code_range: range
) -> tuple[ScopeTableEntry, ...]:
    """Read scope table entries from `offset` up to `end`. The table does not store its
    length, so stop at the first entry that cannot belong to it: an entry is nested in
    an earlier one (or in none: -1), and its code is part of the function."""
    entries: list[ScopeTableEntry] = []

    for ofs in range(offset, end - 11, 12):
        entry = ScopeTableEntry(*struct.unpack_from("<i2I", buf, offset=ofs))
        if (
            not -1 <= entry.enclosing_level < len(entries)
            or entry.handler_addr not in code_range
            or (entry.filter_addr != 0 and entry.filter_addr not in code_range)
        ):
            break

        entries.append(entry)

    return tuple(entries)


def find_scope_tables(image: PEImage) -> Iterator[ScopeTable]:
    """Find the scope table of each function that uses `__try`
    with `__except` or `__finally` (_except_handler3)."""
    const_regions = list(image.get_const_regions())

    # (function address, table address, end of the code region)
    found = [
        (function_addr, table_addr, region.addr + len(region.data))
        for region in image.get_code_regions()
        for function_addr, table_addr in find_scope_table_prologs_in_buffer(
            region.data, region.addr
        )
    ]
    function_addrs = sorted(function_addr for function_addr, _, __ in found)
    table_addrs = sorted({table_addr for _, table_addr, __ in found})

    for function_addr, table_addr, code_end in found:
        # Neither the code nor the table can run into the next one that we know of.
        next_function = bisect_right(function_addrs, function_addr)
        if next_function < len(function_addrs):
            code_end = min(code_end, function_addrs[next_function])

        for region in const_regions:
            region_end = region.addr + len(region.data)
            if not region.addr <= table_addr < region_end:
                continue

            next_table = bisect_right(table_addrs, table_addr)
            if next_table < len(table_addrs):
                region_end = min(region_end, table_addrs[next_table])

            entries = read_scope_table(
                region.data,
                table_addr - region.addr,
                region_end - region.addr,
                range(function_addr, code_end),
            )
            if entries:
                yield ScopeTable(table_addr, function_addr, entries)
            break
