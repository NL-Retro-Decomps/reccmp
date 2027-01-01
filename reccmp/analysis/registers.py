"""Follow an address in a register from one instruction to another."""

import re
import capstone
from capstone import x86

_disassembler = capstone.Cs(capstone.CS_ARCH_X86, capstone.CS_MODE_32)
_disassembler.detail = True

SCRATCH_REGISTERS = frozenset(("eax", "ecx", "edx"))
"""A function may change these without saving them, in each calling convention."""

_FULL_NAME = {
    part: full
    for full, parts in {
        "eax": ("ax", "al", "ah"),
        "ecx": ("cx", "cl", "ch"),
        "edx": ("dx", "dl", "dh"),
        "ebx": ("bx", "bl", "bh"),
        "esi": ("si",),
        "edi": ("di",),
        "ebp": ("bp",),
        "esp": ("sp",),
    }.items()
    for part in parts
}


def disassemble(code: bytes, addr: int) -> list[capstone.CsInsn]:
    return list(_disassembler.disasm(code, addr))


def register_name(inst: capstone.CsInsn, register: int) -> str:
    """The name of the 32-bit register that contains the given register."""
    name = inst.reg_name(register) or ""
    return _FULL_NAME.get(name, name)


def get_written_registers(inst: capstone.CsInsn) -> set[str]:
    """The registers that may have another value after the instruction."""
    written = {register_name(inst, register) for register in inst.regs_access()[1]}
    if inst.mnemonic == "call":
        written |= SCRATCH_REGISTERS
    return written


_LOOP_END = re.compile(
    rb"(?:\x3d|\x81[\xf8-\xff]).{4}(?:[\x70-\x7f]|\x0f[\x80-\x8f])", re.DOTALL
)
"""CMP of a register with a 32-bit immediate, followed by a conditional jump."""


def find_pointer_loops(data: bytes, addr: int) -> dict[int, int]:
    """Find the loops that move a pointer over an array up to a fixed address:

        mov eax, <first>
    L:  ...
        add eax, <step>
        cmp eax, <end>
        jl L

    Return the address of each CMP with the value of the pointer in the last pass,
    which is <end> - <step>. That is an address in the array, while <end> may be in
    whatever variable follows the array.

    To be sure of that value, the register must have no other change in the loop or
    between the MOV and the loop, and no other code may jump in between them."""
    if _LOOP_END.search(data) is None:
        return {}

    code = disassemble(data, addr)
    index = {inst.address: i for i, inst in enumerate(code)}
    jump_targets = {
        inst.address: inst.operands[0].imm
        for inst in code
        if inst.group(x86.X86_GRP_JUMP) and inst.operands[0].type == x86.X86_OP_IMM
    }
    loops = {}

    for i, (inst, jump) in enumerate(zip(code, code[1:])):
        if (
            inst.mnemonic != "cmp"
            or [operand.type for operand in inst.operands]
            != [x86.X86_OP_REG, x86.X86_OP_IMM]
            or jump.mnemonic not in ("jl", "jb", "jne")
            or index.get(jump_targets.get(jump.address), i) >= i
        ):
            continue

        register = register_name(inst, inst.operands[0].reg)
        changes = [n for n in range(i) if register in get_written_registers(code[n])]
        loop = index[jump_targets[jump.address]]
        # The last two changes before the CMP are the MOV and the ADD.
        if len(changes) < 2 or not changes[-2] < loop <= changes[-1]:
            continue

        first, step = code[changes[-2]], code[changes[-1]]
        if (first.mnemonic, step.mnemonic) != ("mov", "add") or not all(
            change.operands[0].size == 4 and change.operands[1].type == x86.X86_OP_IMM
            for change in (first, step)
        ):
            continue

        if any(
            first.address < target <= inst.address
            and not first.address < source <= jump.address
            for source, target in jump_targets.items()
        ) or any(
            between.mnemonic in ("jmp", "ret") for between in code[changes[-2] : loop]
        ):
            continue

        length = inst.operands[1].imm - first.operands[1].imm
        step_size = step.operands[1].imm
        if step_size > 0 and length > 0 and length % step_size == 0:
            loops[inst.address] = inst.operands[1].imm - step_size

    return loops


def _is_register_used_as_pointer(code: list[capstone.CsInsn], register: str) -> bool:
    """Whether the code reads or writes memory with the value that is in the register."""
    holders = {register}
    for inst in code:
        for operand in inst.operands:
            if (
                operand.type == x86.X86_OP_MEM
                and inst.mnemonic != "lea"
                and register_name(inst, operand.mem.base) in holders
            ):
                return True

        is_copy = (
            inst.mnemonic == "mov"
            and inst.operands[1].type == x86.X86_OP_REG
            and register_name(inst, inst.operands[1].reg) in holders
        )
        holders -= get_written_registers(inst)
        if is_copy and inst.operands[0].type == x86.X86_OP_REG:
            holders.add(register_name(inst, inst.operands[0].reg))

        # Follow one path only: the code after a conditional jump that is not taken.
        if not holders or inst.mnemonic in ("jmp", "ret"):
            return False

    return False


def is_memory_address(code: list[capstone.CsInsn], value: int) -> bool:
    """Whether the value is certainly an address and not a number: the code reads or
    writes the memory there, directly or through a register that it was put in."""
    for i, inst in enumerate(code):
        for operand in inst.operands:
            if operand.type == x86.X86_OP_MEM:
                if operand.mem.disp & 0xFFFFFFFF == value:
                    return True
            elif (
                operand.type == x86.X86_OP_IMM
                and operand.imm & 0xFFFFFFFF == value
                and inst.mnemonic in ("mov", "add")
                and inst.operands[0].type == x86.X86_OP_REG
                and _is_register_used_as_pointer(
                    code[i + 1 :], register_name(inst, inst.operands[0].reg)
                )
            ):
                return True

    return False
