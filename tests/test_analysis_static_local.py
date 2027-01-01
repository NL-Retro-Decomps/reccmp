"""Tests for the guard, atexit function and address of a static local variable.
Each test compares the two functions afterwards, because a match that is not right
must not make them equal."""

from dataclasses import dataclass, replace
from unittest.mock import Mock
import pytest
from reccmp.analysis.static_local import find_static_locals
from reccmp.compare.db import EntityDb
from reccmp.compare.functions import FunctionComparator
from reccmp.compare.lines import LinesDb
from reccmp.compare.mutate import match_static_locals
from reccmp.cvdump.types import CvdumpTypesParser
from reccmp.types import EntityType, ImageId
from .raw_image import RawImage

ATEXIT = 0x80
DESTRUCTOR = 0x90
OTHER_DESTRUCTOR = 0xA0
OTHER_FUNCTION = 0xC0
GUARD = 0x200
OTHER_GUARD = 0x201
VARIABLE = 0x210
OTHER_VARIABLE = 0x220


# pylint: disable=abstract-method
class Image(RawImage):
    @property
    def imagebase(self) -> int:
        return self.base_addr

    @property
    def sections(self):  # type: ignore[override]
        return (Mock(virtual_range=range(self.base_addr, self.base_addr + self.size)),)

    @sections.setter
    def sections(self, _):
        pass

    def is_relocated_addr(self, _: int) -> bool:
        return False


@dataclass(frozen=True)
class Code:
    """The addresses in the function, from the start of the image."""

    guard: int = GUARD
    written_guard: int = GUARD
    bit: int = 1
    variable: int = VARIABLE
    returned: int = VARIABLE
    destructor: int = DESTRUCTOR
    other_function: bytes = b""

    def image(self, base: int) -> Image:
        def addr(offset: int) -> bytes:
            return (base + offset).to_bytes(4, "little")

        code = (
            b"\xa0" + addr(self.guard)  # mov al, byte ptr [guard]
            + b"\xa8" + bytes((self.bit,))  # test al, bit
            + b"\x75\x1e"  # jne to the last MOV
            + b"\x0c" + bytes((self.bit,))  # or al, bit
            + b"\x68" + addr(self.destructor)  # push destructor
            + b"\xa2" + addr(self.written_guard)  # mov byte ptr [guard], al
            + b"\xc7\x05" + addr(self.variable) + bytes(4)  # mov [variable], 0
            + b"\xe8" + (ATEXIT - 0x24).to_bytes(4, "little")  # call atexit
            + b"\x83\xc4\x04"  # add esp, 4
        )  # fmt: skip
        assert len(code) == 0x27
        code += b"\xb8" + addr(self.returned) + b"\xc3"  # mov eax, variable; ret
        memory = bytearray(code.ljust(0x300, b"\x90"))
        memory[OTHER_FUNCTION : OTHER_FUNCTION + len(self.other_function)] = (
            self.other_function
        )
        return Image.from_memory(bytes(memory), base_addr=base)  # type: ignore


SIZE = 0x2D
ORIG = 0x400000
RECOMP = 0x500000
SAME = Code()


def compare(orig: Code, recomp: Code = SAME, **names: str) -> tuple[EntityDb, bool]:
    """Match the static local variables and return whether the functions are equal."""
    db = EntityDb()
    with db.batch() as batch:
        for image_id, base in ((ImageId.ORIG, ORIG), (ImageId.RECOMP, RECOMP)):
            batch.set(image_id, base + ATEXIT, name="_atexit", type=EntityType.FUNCTION)
        batch.match(ORIG + ATEXIT, RECOMP + ATEXIT)
        batch.set(
            ImageId.RECOMP,
            RECOMP,
            name="Test",
            symbol="?Test@@YAHXZ",
            type=EntityType.FUNCTION,
            size=SIZE,
        )
        batch.match(ORIG, RECOMP)
        batch.set(
            ImageId.RECOMP,
            RECOMP + GUARD,
            name=names.get("guard", "?$S1@?1??Test@@YAHXZ@4EA"),
            type=EntityType.DATA,
            size=1,
        )
        for address, name in ((DESTRUCTOR, "$E2"), (OTHER_DESTRUCTOR, "$E3")):
            batch.set(
                ImageId.RECOMP,
                RECOMP + address,
                name=names.get("destructor", name),
                type=EntityType.FUNCTION,
                size=1,
            )

    orig_bin, recomp_bin = orig.image(ORIG), recomp.image(RECOMP)
    match_static_locals(db, orig_bin, recomp_bin)  # type: ignore[arg-type]
    comparator = FunctionComparator(
        db, LinesDb(), orig_bin, recomp_bin, Mock(), CvdumpTypesParser()
    )
    match = db.get_one_match(ORIG)
    assert match is not None
    return db, comparator.compare_function(match).match_ratio == 1.0


def test_static_local():
    """Should match the guard, the atexit function and the variable."""
    db, is_equal = compare(SAME)
    assert db.is_match(ORIG + GUARD, RECOMP + GUARD)
    assert db.is_match(ORIG + DESTRUCTOR, RECOMP + DESTRUCTOR)
    assert db.is_match(ORIG + VARIABLE, RECOMP + VARIABLE)
    assert is_equal


def test_static_local_other_places():
    """Should not depend on where the linker put them."""
    db, is_equal = compare(
        replace(
            SAME,
            guard=OTHER_GUARD,
            written_guard=OTHER_GUARD,
            variable=OTHER_VARIABLE,
            returned=OTHER_VARIABLE,
            destructor=OTHER_DESTRUCTOR,
        )
    )
    assert db.is_match(ORIG + OTHER_GUARD, RECOMP + GUARD)
    assert db.is_match(ORIG + OTHER_DESTRUCTOR, RECOMP + DESTRUCTOR)
    assert db.is_match(ORIG + OTHER_VARIABLE, RECOMP + VARIABLE)
    assert is_equal


@pytest.mark.parametrize(
    "orig",
    (
        pytest.param(replace(SAME, returned=OTHER_VARIABLE), id="other variable"),
        pytest.param(replace(SAME, written_guard=OTHER_GUARD), id="other guard"),
        pytest.param(replace(SAME, bit=2), id="other bit of the guard"),
        pytest.param(
            # mov al, byte ptr [guard]; ret
            replace(SAME, other_function=b"\xa0\x00\x02\x40\x00\xc3"),
            id="guard of another function",
        ),
        pytest.param(
            # mov eax, dword ptr [variable]; ret
            replace(SAME, other_function=b"\xa1\x10\x02\x40\x00\xc3"),
            id="variable of another function",
        ),
        pytest.param(
            # push destructor; ret
            replace(SAME, other_function=b"\x68\x90\x00\x40\x00\xc3"),
            id="destructor of another function",
        ),
    ),
)
def test_static_local_not_equal(orig: Code):
    """Should not make the functions equal if one of the addresses is wrong."""
    _, is_equal = compare(orig)
    assert not is_equal


def test_static_local_other_variable_in_recomp():
    _, is_equal = compare(SAME, replace(SAME, returned=OTHER_VARIABLE))
    assert not is_equal


def test_static_local_loop_end_in_other_function():
    """Should ignore the end of a loop over the variable in front of the static one."""
    # cmp eax, variable; ret
    orig = replace(SAME, other_function=b"\x3d\x10\x02\x40\x00\xc3")
    assert compare(orig)[1]


def test_static_local_guard_name_of_other_function():
    """Should only use a guard that the PDB gives to this function."""
    db, is_equal = compare(SAME, guard="?$S1@?1??Other@@YAHXZ@4EA")
    assert db.get(ImageId.ORIG, ORIG + GUARD) is None
    assert not is_equal


def test_static_local_destructor_from_source():
    """Should not match a function that is not one of the compiler: it can have
    an annotation, and that decides."""
    db, is_equal = compare(SAME, destructor="Close")
    assert db.is_match(ORIG + GUARD, RECOMP + GUARD)
    assert not db.is_match(ORIG + DESTRUCTOR, RECOMP + DESTRUCTOR)
    assert not is_equal


def test_static_local_no_functions():
    image = SAME.image(ORIG)
    found = find_static_locals(EntityDb(), image, image)
    assert not found.guards and not found.destructors and not found.variables
