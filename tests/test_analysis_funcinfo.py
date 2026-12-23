"""Test our detection of SEH data for PE images"""

import struct
from unittest.mock import Mock
from reccmp.formats import PEImage
from reccmp.formats.image import ImageRegion
from reccmp.analysis.funcinfo import (
    ScopeTableEntry,
    UnwindMapEntry,
    find_mov_eax_jmp_in_buffer,
    find_eh_handlers,
    find_funcinfo,
    find_scope_tables,
)


def test_detect_handler_overlap():
    """Must be able to match potential instructions that overlap.
    Because we are not disassembling, we don't know whether a given
    byte is the start of an instruction."""
    code = b"\xb8\x00\x00\xb8\x00\xe9\x00\x00\xe9"
    handlers = list(find_mov_eax_jmp_in_buffer(code))
    assert len(handlers) == 2


def test_funcinfo_count(binfile: PEImage):
    assert len(list(find_funcinfo(binfile))) == 1269


def test_funcinfo_exclude_noise(binfile: PEImage):
    handlers = [addr for (addr, _) in find_eh_handlers(binfile)]

    # `mov eax, -1` followed by `jmp`
    assert 0x10033FBF not in handlers


def test_funcinfo_handlers(binfile: PEImage):
    # Function "Score::DeleteScript" at 10001340.
    # The SEH handler is at 100013f5.
    matching_handlers = [
        (addr, f) for (addr, f) in find_eh_handlers(binfile) if addr == 0x100013F5
    ]

    assert len(matching_handlers) == 1

    _, funcinfo = matching_handlers[0]

    # Order does not seem to be relevant
    assert sorted(funcinfo.unwinds) == [
        UnwindMapEntry(-1, 0x100013FF),
        UnwindMapEntry(0, 0x100013ED),
    ]


def prolog(table_addr: int) -> bytes:
    """Start of a function that uses `__try`, padded to 0x100 bytes."""
    return (
        b"\x55\x8b\xec\x6a\xff\x68"
        + struct.pack("<I", table_addr)
        + b"\x68\x00\x00\x00\x00\x64\xa1\x00\x00\x00\x00"
    ).ljust(0x100, b"\x90")


def scope_image(code: bytes, const: bytes) -> Mock:
    image = Mock(spec=PEImage)
    image.get_code_regions.return_value = [
        ImageRegion(0x1000, memoryview(code), len(code))
    ]
    image.get_const_regions.return_value = [
        ImageRegion(0x2000, memoryview(const), len(const))
    ]
    return image


def test_scope_table_adjacent():
    """The table has no length: it must stop where the next one begins."""
    const = struct.pack(
        "<iIIiIIiII", -1, 0x1020, 0x1030, 0, 0, 0x1040, -1, 0x1120, 0x1130
    )
    tables = list(
        find_scope_tables(scope_image(prolog(0x2000) + prolog(0x2018), const))
    )

    assert [(t.addr, t.function_addr) for t in tables] == [
        (0x2000, 0x1000),
        (0x2018, 0x1100),
    ]
    # The second entry is a nested `__finally`.
    assert tables[0].entries == (
        ScopeTableEntry(-1, 0x1020, 0x1030),
        ScopeTableEntry(0, 0, 0x1040),
    )
    assert tables[1].entries == (ScopeTableEntry(-1, 0x1120, 0x1130),)


def test_scope_table_stops_at_other_data():
    """Data after the last table is not an entry: bad nesting, or code outside the function."""
    for junk in ((5, 0x1020, 0x1030), (-1, 0x1020, 0x5000), (-1, 0x5000, 0x1030)):
        const = struct.pack("<iII", -1, 0x1020, 0x1030) + struct.pack("<iII", *junk)
        (table,) = find_scope_tables(scope_image(prolog(0x2000), const))
        assert len(table.entries) == 1


def test_scope_table_not_a_table():
    """Ignore a function whose pushed address does not lead to a scope table."""
    image = scope_image(prolog(0x2000) + prolog(0x9000), b"\x00" * 24)
    assert not list(find_scope_tables(image))
