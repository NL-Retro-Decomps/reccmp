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
        addr: int, exact: bool = False, indirect: bool = False
    ) -> str | None:
        if not indirect:
            name = folded_name(addr)
            if name is not None:
                return name
        return lookup(addr, exact=exact, indirect=indirect)

    return folded_lookup
