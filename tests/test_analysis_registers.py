import pytest
from reccmp.analysis.registers import (
    disassemble,
    find_pointer_loops,
    is_memory_address,
)

# mov ecx, 0x401004
FIRST = b"\xb9\x04\x10\x40\x00"
# cmp dword ptr [ecx - 4], edi
BODY = b"\x39\x79\xfc"
# add ecx, 0x14
STEP = b"\x83\xc1\x14"
# cmp ecx, 0x401194
CMP = b"\x81\xf9\x94\x11\x40\x00"


def loop(
    first: bytes = FIRST, body: bytes = BODY, step: bytes = STEP, end: bytes = CMP
) -> bytes:
    """Return the code with a JL to the body at the end."""
    size = len(body + step + end) + 2
    return first + body + step + end + bytes((0x7C, 0x100 - size)) + b"\xc3"


def test_find_pointer_loops():
    """Should return the value of the pointer in the last pass."""
    cmp_addr = 0x1000 + len(FIRST + BODY + STEP)
    assert find_pointer_loops(loop(), 0x1000) == {cmp_addr: 0x401180}


def test_find_pointer_loops_call_keeps_saved_register():
    """Should follow a register that a function must save, but not ECX."""
    call = b"\xe8\x00\x00\x00\x00"
    saved = loop(
        b"\xbe\x04\x10\x40\x00", call, b"\x83\xc6\x14", b"\x81\xfe\x94\x11\x40\x00"
    )
    assert list(find_pointer_loops(saved, 0).values()) == [0x401180]
    assert not find_pointer_loops(loop(body=call), 0)


@pytest.mark.parametrize(
    "code",
    (
        pytest.param(FIRST + BODY + STEP + CMP + b"\xc3", id="no jump"),
        pytest.param(
            FIRST + BODY + STEP + CMP + b"\x7c\x01\xc3\xc3", id="jump forward"
        ),
        pytest.param(loop().replace(b"\x7c", b"\x7e"), id="one more pass: jle"),
        pytest.param(loop(b"\x8b\x4c\x24\x04\x90"), id="start is not a constant"),
        pytest.param(loop(body=b"\x8b\x09"), id="other value in the register"),
        pytest.param(loop(body=b"\xb1\x01"), id="other value in a part of it"),
        pytest.param(loop(body=STEP), id="two steps"),
        pytest.param(loop(step=b"\x83\xe9\x14"), id="sub instead of add"),
        pytest.param(loop(step=b"\x83\xc1\x13"), id="end is not a multiple of steps"),
        pytest.param(loop(end=b"\x81\xfa\x94\x11\x40\x00"), id="other register"),
        pytest.param(loop(end=b"\x81\xf9\x04\x10\x40\x00"), id="no passes"),
        pytest.param(b"\x74\x05" + loop(), id="jump that skips the start"),
        pytest.param(loop() + b"\x74\xee", id="jump into the loop from behind"),
    ),
)
def test_find_pointer_loops_no_match(code: bytes):
    """Should not guess the value of the pointer."""
    assert not find_pointer_loops(code, 0x1000)


@pytest.mark.parametrize(
    "code, expected",
    (
        pytest.param(b"\xa1\x04\x10\x40\x00", True, id="read"),
        pytest.param(b"\x89\x04\x8d\x04\x10\x40\x00", True, id="write with an index"),
        pytest.param(FIRST + b"\x8b\x01", True, id="read through a register"),
        pytest.param(FIRST + b"\x8b\xd1\x8b\x42\x04", True, id="through a copy"),
        pytest.param(b"\x68\x04\x10\x40\x00", False, id="only pushed"),
        pytest.param(FIRST + b"\x8d\x41\x04\xc3", False, id="only calculated with"),
        pytest.param(FIRST + b"\x33\xc9\x8b\x01", False, id="register is changed"),
        pytest.param(
            FIRST + b"\xe8\x00\x00\x00\x00\x8b\x01", False, id="register after a call"
        ),
        pytest.param(FIRST + b"\xc3\x8b\x01", False, id="after the end"),
    ),
)
def test_is_memory_address(code: bytes, expected: bool):
    """Should be certain that the value is an address."""
    assert is_memory_address(disassemble(code, 0), 0x401004) == expected
