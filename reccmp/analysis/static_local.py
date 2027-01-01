"""Find what the compiler makes for a static local variable with a constructor or
destructor: the guard, which has one bit per variable to show that it was
initialized, and the function that is registered with atexit to destroy it.

The PDB names both in the recomp, but nothing names them in the original. An
annotation is not practical: the numbers in the names ($S14, $E15) depend on the
other code in the file. VC6 does not name the variable itself in the PDB."""

import re
from dataclasses import dataclass, field
from typing import NamedTuple
import capstone
from reccmp.formats import Image
from reccmp.formats.exceptions import (
    InvalidVirtualAddressError,
    InvalidVirtualReadError,
)
from reccmp.types import ImageId
from reccmp.compare.db import EntityDb
from .crt_startup import find_atexit_addrs, find_atexit_registrations
from .registers import disassemble, is_memory_address

GUARD_SYMBOL = re.compile(r"\?\$S\d+@\?[^?]*\?(\?.+)@4EA")
"""Name of a guard, with the symbol of the function that has the static variable.
For example: ?$S14@?1??DrawShadow@@YAXH@Z@4EA"""

ADDRESS = re.compile(r"0x[0-9a-f]{5,8}")


class Instruction(NamedTuple):
    addr: int
    text: str
    """The text without the addresses of code and data."""
    addrs: tuple[int, ...]
    """The addresses that were in the text."""


_disassembler = capstone.Cs(capstone.CS_ARCH_X86, capstone.CS_MODE_32)


def read_instructions(binfile: Image, function: range) -> list[Instruction]:
    """Disassemble the function, and take the addresses of code and data out of the
    text so that it can be compared with the same function in the other image.
    Return an empty list if it has anything other than code (a jump table)."""
    result: list[Instruction] = []
    end = function.start
    for inst_addr, inst_size, mnemonic, op_str in _disassembler.disasm_lite(
        binfile.read(function.start, len(function)), function.start
    ):
        end = inst_addr + inst_size
        addrs = []

        def replace(match: re.Match) -> str:
            value = int(match[0], 16)
            if value in function:
                return f"start+{value - function.start}"
            if not binfile.is_valid_vaddr(value):
                return match[0]
            addrs.append(value)  # pylint: disable=cell-var-from-loop
            return "<address>"

        text = f"{mnemonic} {ADDRESS.sub(replace, op_str)}"
        result.append(Instruction(inst_addr, text, tuple(addrs)))

    return result if end == function.stop else []


def is_used_only_in(binfile: Image, addr: int, function: range) -> bool:
    """Whether every copy of the address in the image is in the code of the function.
    Leave out a CMP of a register with the address in other functions: that is where
    a loop over the variable in front of this one stops."""
    needle = re.escape(addr.to_bytes(4, "little"))
    anywhere = re.compile(needle, re.DOTALL)
    compared = re.compile(rb"(?:\x3d|\x81[\xf8-\xff])" + needle, re.DOTALL)
    code = binfile.read(function.start, len(function))

    def count_other_uses(data: bytes) -> int:
        return len(anywhere.findall(data)) - len(compared.findall(data))

    return count_other_uses(binfile.data) == count_other_uses(code)


def _is_known(db: EntityDb, image_id: ImageId, addr: int) -> bool:
    ent = db.get(image_id, addr)
    return ent is not None and ent.matched


@dataclass
class StaticLocals:
    """The (orig, recomp) addresses that belong to static local variables."""

    guards: list[tuple[int, int]] = field(default_factory=list)
    destructors: list[tuple[int, int]] = field(default_factory=list)
    variables: list[tuple[int, int]] = field(default_factory=list)


def find_guards(db: EntityDb) -> dict[str, set[int]]:
    """Map the symbol of each function to the addresses of its guards in the recomp."""
    guards: dict[str, set[int]] = {}
    for ent in db.unmatched(ImageId.RECOMP):
        # The guard is a local symbol: the PDB gives its decorated name as the name.
        match = GUARD_SYMBOL.fullmatch(ent.name or "")
        if match is not None and ent.recomp_addr is not None:
            guards.setdefault(match[1], set()).add(ent.recomp_addr)

    return guards


def find_static_locals(
    db: EntityDb, orig_bin: Image, recomp_bin: Image
) -> StaticLocals:
    """Find the guards, atexit functions and variables for each matched function that
    has a guard in the recomp.

    The instructions of the two functions must be the same, apart from addresses.
    Then each instruction says which address in the original stands for the one in
    the recomp. It must be the same one everywhere and stand for nothing else, and
    the original must not use it in any other function."""
    result = StaticLocals()
    guards = find_guards(db)
    if not guards:
        return result

    orig_atexit = find_atexit_addrs(db, ImageId.ORIG)
    recomp_atexit = find_atexit_addrs(db, ImageId.RECOMP)

    for function in db.get_functions():
        own_guards = guards.get(function.get("symbol") or "")
        size = function.size(ImageId.RECOMP)
        if own_guards is None or not size:
            continue

        orig_range = range(function.orig_addr, function.orig_addr + size)
        recomp_range = range(function.recomp_addr, function.recomp_addr + size)
        try:
            orig = read_instructions(orig_bin, orig_range)
            recomp = read_instructions(recomp_bin, recomp_range)
        except (InvalidVirtualAddressError, InvalidVirtualReadError):
            continue

        if not orig or [inst.text for inst in orig] != [inst.text for inst in recomp]:
            continue

        # Every pair of addresses at the same place in the two functions.
        pairs = {
            pair
            for orig_inst, recomp_inst in zip(orig, recomp)
            for pair in zip(orig_inst.addrs, recomp_inst.addrs)
        }

        # The functions that are registered by the same instruction.
        orig_functions = dict(
            find_atexit_registrations(orig_bin, function.orig_addr, size, orig_atexit)
        )
        recomp_functions = dict(
            find_atexit_registrations(
                recomp_bin, function.recomp_addr, size, recomp_atexit
            )
        )
        registered = {
            (orig_functions[orig_inst.addr], recomp_functions[recomp_inst.addr])
            for orig_inst, recomp_inst in zip(orig, recomp)
            if orig_inst.addr in orig_functions and recomp_inst.addr in recomp_functions
        }

        code = disassemble(orig_bin.read(function.orig_addr, size), function.orig_addr)

        for orig_addr, recomp_addr in sorted(pairs):
            if (
                sum(orig_addr == o or recomp_addr == r for o, r in pairs) != 1
                or _is_known(db, ImageId.ORIG, orig_addr)
                or _is_known(db, ImageId.RECOMP, recomp_addr)
                or not is_used_only_in(orig_bin, orig_addr, orig_range)
            ):
                continue

            if recomp_addr in own_guards:
                result.guards.append((orig_addr, recomp_addr))
            elif (orig_addr, recomp_addr) in registered:
                # Only a function that the compiler made, not one from the source.
                ent = db.get(ImageId.RECOMP, recomp_addr)
                if ent is not None and (ent.name or "").startswith("$E"):
                    result.destructors.append((orig_addr, recomp_addr))
            elif (
                not db.intersects(ImageId.ORIG, orig_addr)
                and not db.intersects(ImageId.RECOMP, recomp_addr)
                and is_used_only_in(recomp_bin, recomp_addr, recomp_range)
                and is_memory_address(code, orig_addr)
            ):
                result.variables.append((orig_addr, recomp_addr))

    return result
