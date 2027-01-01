"""Names for recomp functions that the original linker folded into another one.

With identical COMDAT folding (link /OPT:ICF) the original linker kept one copy of
functions whose code is identical, for example `vector<A*>::_Destroy` and
`vector<B*>::_Destroy`. The original then calls that one address for both, and it
has one name: the function annotated at that address. Our build links without
folding, so its call goes to a separate copy with its own name, and the call
differs only in that name.

This lookup gives an unmatched recomp function the name of the matched recomp
function whose code is the same, instruction for instruction, when exactly one
original address has such a twin. Branches inside the function are compared by
their offset from the function's start; calls and other addresses must be the
same, so the two functions call the same code.
"""

from collections import defaultdict
from functools import cache

from capstone import Cs, CS_ARCH_X86, CS_MODE_32  # type: ignore

from reccmp.compare.asm.replacement import NameReplacementProtocol
from reccmp.compare.db import EntityDb, ReccmpMatch
from reccmp.formats import Image
from reccmp.formats.exceptions import (
    InvalidVirtualAddressError,
    InvalidVirtualReadError,
)
from reccmp.types import EntityType, ImageId

_FUNCTION_TYPES = (EntityType.FUNCTION, EntityType.THUNK, EntityType.VTORDISP)


def create_folded_name_lookup(
    db: EntityDb, recomp_bin: Image, lookup: NameReplacementProtocol
) -> NameReplacementProtocol:
    """Wrap the recomp name lookup so that a call to a folded twin gets the twin's name."""
    cs = Cs(CS_ARCH_X86, CS_MODE_32)
    by_size: dict[int, list[ReccmpMatch]] | None = None

    def matched_by_size() -> dict[int, list[ReccmpMatch]]:
        nonlocal by_size
        if by_size is None:
            by_size = defaultdict(list)
            for match in db.get_functions():
                size = match.size(ImageId.RECOMP)
                if size:
                    by_size[size].append(match)
        return by_size

    @cache
    def code(addr: int, size: int) -> tuple[str, ...] | None:
        try:
            raw = recomp_bin.read(addr, size)
        except Exception:  # pylint: disable=broad-exception-caught
            return None
        out = []
        end = addr
        for ins_addr, ins_size, mnemonic, op_str in cs.disasm_lite(raw, addr):
            end = ins_addr + ins_size
            if mnemonic.startswith(("j", "loop")) and op_str.startswith("0x"):
                target = int(op_str, 16)
                if addr <= target < addr + size:
                    op_str = f"start+{target - addr:#x}"
            out.append(f"{mnemonic} {op_str}")
        if end != addr + size:
            return None  # data in the function (a jump table): don't guess
        return tuple(out)

    @cache
    def folded_name(addr: int) -> str | None:
        entity = db.get(ImageId.RECOMP, addr, exact=True)
        if (
            entity is None
            or entity.orig_addr is not None
            or entity.get("type") not in _FUNCTION_TYPES
        ):
            return None
        size = entity.size(ImageId.RECOMP)
        if not size:
            return None
        mine = code(addr, size)
        if mine is None:
            return None
        twins = [
            m
            for m in matched_by_size().get(size, [])
            if code(m.recomp_addr, size) == mine
        ]
        if len({m.orig_addr for m in twins}) != 1:
            return None
        return twins[0].match_name()

    def folded_lookup(
        addr: int,
        exact: bool = False,
        indirect: bool = False,
        past_end: bool = False,
        element: int | None = None,
    ) -> str | None:
        if not indirect:
            name = folded_name(addr)
            if name is not None:
                return name
        return lookup(
            addr, exact=exact, indirect=indirect, past_end=past_end, element=element
        )

    return folded_lookup


# One instruction: mnemonic, operand, and the address it transfers to when that
# lies outside the function.
_Instruction = tuple[str, str, int | None]


class FoldedPairMatcher:
    """Whether a recomp target is a folded copy of the original target on the same line.

    `create_folded_name_lookup` gives up when several original functions have the
    same code as the recomp function: it cannot tell which one stands in for it.
    When two lines are compared, the original's line says which one to check.

    The recomp function must have no original address of its own. A function that
    has one was not folded away, so a call to it instead of the original's target
    is a real difference, even when both have the same code.

    The code is read from both binaries. Functions called from it must be paired
    with each other, or be folded copies by the same rule. Any other address in
    the code has to be the same number, so two functions that use global data
    only pass when nothing needs to be guessed.
    """

    def __init__(self, db: EntityDb, orig_bin: Image, recomp_bin: Image) -> None:
        self.db = db
        self.images = {ImageId.ORIG: orig_bin, ImageId.RECOMP: recomp_bin}
        self.cs = Cs(CS_ARCH_X86, CS_MODE_32)
        self._code_cache: dict[
            tuple[ImageId, int, int], tuple[_Instruction, ...] | None
        ] = {}

    def _read(self, image_id: ImageId, addr: int, size: int) -> bytes | None:
        try:
            return bytes(self.images[image_id].read(addr, size))
        except (InvalidVirtualAddressError, InvalidVirtualReadError):
            return None

    def _code(
        self, image_id: ImageId, addr: int, size: int
    ) -> tuple[_Instruction, ...] | None:
        key = (image_id, addr, size)
        if key not in self._code_cache:
            self._code_cache[key] = self._disassemble(image_id, addr, size)
        return self._code_cache[key]

    def _disassemble(
        self, image_id: ImageId, addr: int, size: int
    ) -> tuple[_Instruction, ...] | None:
        raw = self._read(image_id, addr, size)
        if raw is None:
            return None
        out: list[_Instruction] = []
        end = addr
        for ins_addr, ins_size, mnemonic, op_str in self.cs.disasm_lite(raw, addr):
            end = ins_addr + ins_size
            target = None
            if mnemonic.startswith(("j", "loop", "call")) and op_str.startswith("0x"):
                target = int(op_str, 16)
                if addr <= target < addr + size:
                    op_str, target = f"start+{target - addr:#x}", None
                else:
                    op_str = ""
            out.append((mnemonic, op_str, target))
        if end != addr + size:
            return None  # data in the function (a jump table): don't guess
        return tuple(out)

    def _target(self, image_id: ImageId, inst_addr: int) -> tuple[int, int] | None:
        """The opcode and target of a direct call, a near jmp or a pushed address."""
        raw = self._read(image_id, inst_addr, 5)
        if raw is None or len(raw) < 5:
            return None
        if raw[0] in (0xE8, 0xE9):
            offset = int.from_bytes(raw[1:5], "little", signed=True)
            return raw[0], inst_addr + 5 + offset
        if raw[0] == 0x68:
            return raw[0], int.from_bytes(raw[1:5], "little")
        return None

    # pylint: disable-next=too-many-return-statements
    def _is_same_function(
        self, orig_addr: int, recomp_addr: int, pending: frozenset[tuple[int, int]]
    ) -> bool:
        orig = self.db.get(ImageId.ORIG, orig_addr, exact=True)
        recomp = self.db.get(ImageId.RECOMP, recomp_addr, exact=True)
        if orig is None or recomp is None:
            return False
        if recomp.orig_addr is not None:
            return recomp.orig_addr == orig_addr
        if (orig_addr, recomp_addr) in pending:
            return True  # recursion: the rest of the code decides

        if (
            orig.recomp_addr is None
            or orig.get("type") not in _FUNCTION_TYPES
            or recomp.get("type") not in _FUNCTION_TYPES
        ):
            return False
        size = recomp.size(ImageId.RECOMP)
        if not size or size != orig.size(ImageId.RECOMP):
            return False

        orig_code = self._code(ImageId.ORIG, orig_addr, size)
        recomp_code = self._code(ImageId.RECOMP, recomp_addr, size)
        if orig_code is None or recomp_code is None:
            return False
        if [i[:2] for i in orig_code] != [i[:2] for i in recomp_code]:
            return False

        pending = pending | {(orig_addr, recomp_addr)}
        for (_, _, orig_call), (_, _, recomp_call) in zip(orig_code, recomp_code):
            if orig_call is None and recomp_call is None:
                continue
            if orig_call is None or recomp_call is None:
                return False
            if not self._is_same_function(orig_call, recomp_call, pending):
                return False
        return True

    def is_folded_pair(self, orig_inst: int, recomp_inst: int) -> bool:
        """Whether two instructions reach the same function, as far as the folded
        original can show. Takes the addresses of the instructions."""
        orig = self._target(ImageId.ORIG, orig_inst)
        recomp = self._target(ImageId.RECOMP, recomp_inst)
        if orig is None or recomp is None or orig[0] != recomp[0]:
            return False
        return self._is_same_function(orig[1], recomp[1], frozenset())
