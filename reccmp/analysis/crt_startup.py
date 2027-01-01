import enum
import re
import struct
from collections import Counter
from dataclasses import dataclass, field
from pathlib import PureWindowsPath
from typing import Iterator
import bisect
import capstone
from reccmp.analysis.xref import FunctionXrefMap, Xref, get_function_xrefs
from reccmp.formats import Image
from reccmp.types import EntityType, ImageId
from reccmp.compare.db import EntityDb


class CrtStartupArrayType(enum.Enum):
    C_INIT = enum.auto()
    CPP_INIT = enum.auto()
    C_PRE_TERM = enum.auto()
    C_TERM = enum.auto()


_CRT_STARTUP_ARRAY_BOUNDARIES = {
    CrtStartupArrayType.C_INIT: ("___xi_a", "___xi_z"),
    CrtStartupArrayType.CPP_INIT: ("___xc_a", "___xc_z"),
    CrtStartupArrayType.C_PRE_TERM: ("___xp_a", "___xp_z"),
    CrtStartupArrayType.C_TERM: ("___xt_a", "___xt_z"),
}

_CRT_STARTUP_ARRAY_LABELS = [
    label for pair in _CRT_STARTUP_ARRAY_BOUNDARIES.values() for label in pair
]

_ATEXIT_FUNCTION_NAMES = ("_atexit", "__onexit")
"""CRT functions that register a function to be called at exit."""

_CRT_LABELS = [*_CRT_STARTUP_ARRAY_LABELS, *_ATEXIT_FUNCTION_NAMES]


_CRT_FUNCTION_NAMES = {
    CrtStartupArrayType.C_INIT: "$CRT_C_Initializer",
    CrtStartupArrayType.CPP_INIT: "$CRT_CPP_Initializer",
    CrtStartupArrayType.C_PRE_TERM: "$CRT_C_Pre-Terminator",
    CrtStartupArrayType.C_TERM: "$CRT_C_Terminator",
}


CPP_INITIALIZER_NAME = _CRT_FUNCTION_NAMES[CrtStartupArrayType.CPP_INIT]
"""Used as the name in a SYNTHETIC annotation, this means: the C++ initializer
of the code file that contains the annotation."""


def get_crt_function_name(type_: CrtStartupArrayType) -> str:
    return _CRT_FUNCTION_NAMES[type_]


@dataclass
class CrtStartupArray:
    """Result from analyzing functions in a CRT startup array.
    The functions within are called either before startup or during shutdown.
    For example: addresses of C++ initializer functions are between
    the labels ___xc_a and ___xc_z."""

    entries: list[int] = field(default_factory=list)
    """The addresses in the array."""

    function_set: dict[int, tuple[int, ...]] = field(default_factory=dict)
    """Maps the array entry address to the addresses of related functions."""

    xrefs: FunctionXrefMap = field(default_factory=dict)
    """Maps the array entry to a list of xrefs: addresses used in the function set."""

    destructors: dict[int, int] = field(default_factory=dict)
    """Maps the array entry to the address of the destructor that its initializer
    registers with atexit, if any."""

    guarded_setters: dict[int, int] = field(default_factory=dict)
    """Maps the array entry of a guarded initializer to its atexit setter."""


GUARDED_PATTERN = re.compile(
    rb"\x8a\x0d(.{4})\xb0\x01\x84\xc8\x75\x08\x0a\xc8\x88\x0d\1\xe9(.{4})", re.DOTALL
)
"""Observed pattern for a static member of a class template: test and set the
guard bit, then jump to the atexit setter in both cases (VC6, for example
std::ctype<unsigned short>::id)."""


def read_guarded_setter(binfile: Image, addr: int) -> int | None:
    """If the function at the given address is a guarded initializer, return the
    address of the atexit setter that it jumps to."""
    match = GUARDED_PATTERN.match(binfile.read(addr, 25))
    if match is None:
        return None

    (displacement,) = struct.unpack("<i", match.group(2))
    return addr + match.end() + displacement


def read_crt_array(binfile: Image, span: range) -> Iterator[int]:
    """Read 4-byte (dword) pointers from the specified range.
    Excludes the first element, a zero."""
    try:
        for (addr,) in struct.iter_unpack("<I", binfile.read(span.start, len(span))):
            if addr != 0:
                yield addr
    except struct.error:
        # Don't crash on bad user input: the start or end addrs are incorrect
        pass


def find_crt_startup_labels(db: EntityDb, image_id: ImageId) -> dict[str, int]:
    found = {}

    for ent in db.all(image_id):
        name = ent.get("name")
        if name is not None and name in _CRT_LABELS:
            addr = ent.addr(image_id)
            assert isinstance(addr, int)
            found[name] = addr

            if len(found) == len(_CRT_LABELS):
                break

    return found


JMP_THUNKS = {b"\xe9\x00\x00\x00\x00", b"\xe9\x0b\x00\x00\x00"}
"""Observed thunk patterns for C++ init: jump to a single function, located
either directly after the thunk or at the next 16-byte boundary."""

CALL_JMP_THUNKS = {b"\xe8\x05\x00\x00\x00\xe9", b"\xe8\x0b\x00\x00\x00\xe9"}
"""Observed thunk patterns for C++ init: call the first function, then jump to
the second. The position of the second function depends on the size of the first,
so its displacement is not part of the pattern."""


def read_function_set(binfile: Image, addr: int) -> tuple[int, ...]:
    """For the given address of a function in a CRT startup array, return the list of
    connected functions that follow specific patterns. For example, in the C++ initializer
    array, we have observed two thunk patterns that point to:
    1. JMP only:    Initializer function
    2. CALL + JMP:  Initializer function, atexit destructor setter function"""
    data = binfile.read(addr, 10)
    first_disp, second_disp = struct.unpack("<xixi", data)

    if data[:5] in JMP_THUNKS:
        return (addr + 5 + first_disp,)

    # In the CALL + JMP pattern, we cannot predict the JMP operand value because
    # the displacement depends on the size of the function in the CALL instruction.
    # However, the trend is that the three functions are in sequence, so allow
    # a forward jump only.
    if data[:6] in CALL_JMP_THUNKS and second_disp >= 0:
        return (addr + 5 + first_disp, addr + 10 + second_disp)

    return ()


ATEXIT_PATTERN = re.compile(
    rb"(?:(?:\x68.{4}|\x6a.)*\xb9.{4}\xe8.{4})?\x68(.{4})\xe8(.{4})\x59\xc3", re.DOTALL
)
"""Observed patterns for registering a global object's destructor with atexit:
1. Atexit setter:    PUSH <destructor>; CALL _atexit; POP ECX; RET
2. Initializer:      MOV ECX, <object>; CALL <constructor>; followed by (1).
   The constructor's arguments, if any, are pushed first: PUSH imm32 or PUSH imm8.
The setter is the second function of the CALL + JMP thunk. Without a thunk,
the initializer constructs the object and registers the destructor itself."""


def read_atexit_call(binfile: Image, addr: int) -> tuple[int, int] | None:
    """If the function at the given address matches one of the atexit patterns,
    return the address of the function it pushes (the destructor) and the target
    of the call that follows. The pattern alone does not prove that the call target
    is atexit: see select_atexit_destructors()."""
    view, _ = binfile.seek(addr)
    match = ATEXIT_PATTERN.match(view)
    if match is None:
        return None

    (destructor,) = struct.unpack("<I", match.group(1))
    if not binfile.is_valid_vaddr(destructor):
        return None

    # The call displacement is relative to the end of the instruction,
    # which is also the end of its operand.
    (displacement,) = struct.unpack("<i", match.group(2))
    target = addr + match.end(2) + displacement

    return (destructor, target)


_disassembler = capstone.Cs(capstone.CS_ARCH_X86, capstone.CS_MODE_32)


def find_atexit_registrations(
    binfile: Image, addr: int, size: int, atexit_addrs: set[int]
) -> list[tuple[int, int]]:
    """Return the (address of the PUSH, pushed function) pairs for each call to
    a known atexit function in the code at `addr`.

    The compiler may put other instructions between the PUSH and the CALL, for
    example the ones that set the members of the object. The pushed address is the
    argument only if it is still on top of the stack: there must be no other stack
    operation or jump between the two, and no jump from elsewhere that skips the PUSH.
    """
    found: list[tuple[int, int, int]] = []
    jump_targets: list[int] = []
    pushed: tuple[int, int] | None = None

    for inst_addr, _, mnemonic, op_str in _disassembler.disasm_lite(
        bytes(binfile.read(addr, size)), addr
    ):
        if mnemonic == "push" and op_str.startswith("0x"):
            pushed = (inst_addr, int(op_str, 16))
        elif mnemonic.startswith(("j", "loop")):
            pushed = None
            if op_str.startswith("0x"):
                jump_targets.append(int(op_str, 16))
        elif mnemonic.startswith(("push", "pop", "call", "ret", "enter", "leave")):
            if (
                pushed is not None
                and mnemonic == "call"
                and op_str.startswith("0x")
                and int(op_str, 16) in atexit_addrs
                and binfile.is_valid_vaddr(pushed[1])
            ):
                found.append((*pushed, inst_addr))
            pushed = None
        elif "esp" in op_str.partition(",")[0]:
            pushed = None

    return [
        (push_addr, function)
        for push_addr, function, call_addr in found
        if not any(push_addr < target <= call_addr for target in jump_targets)
    ]


def find_atexit_destructor(
    binfile: Image, addr: int, atexit_addrs: set[int]
) -> int | None:
    """Return the destructor that the initializer at `addr` registers with a known
    atexit function, for an initializer that read_atexit_call() does not recognize:
    its constructor is inlined. Return None unless there is exactly one."""
    view, _ = binfile.seek(addr)
    size = 0
    for inst_addr, inst_size, mnemonic, _ in _disassembler.disasm_lite(
        bytes(view[:1000]), addr
    ):
        if mnemonic == "ret":
            size = inst_addr + inst_size - addr
            break

    destructors = {
        function
        for _, function in find_atexit_registrations(binfile, addr, size, atexit_addrs)
    }
    return destructors.pop() if len(destructors) == 1 else None


def select_atexit_destructors(
    calls: dict[int, tuple[int, int]], atexit_addrs: set[int]
) -> dict[int, int]:
    """Given a map of array entries to the (destructor, call target) pairs read by
    read_atexit_call(), return the map of entries to destructors whose call
    target is atexit.
    If we know where atexit is (`atexit_addrs`), keep only the calls to it.
    Otherwise, assume atexit is the call target shared by most of the calls,
    and keep nothing if there is a tie."""
    if atexit_addrs:
        return {
            entry: destructor
            for entry, (destructor, target) in calls.items()
            if target in atexit_addrs
        }

    counts = Counter(target for (_, target) in calls.values()).most_common(2)
    if not counts or (len(counts) > 1 and counts[0][1] == counts[1][1]):
        return {}

    atexit_addr = counts[0][0]
    return {
        entry: destructor
        for entry, (destructor, target) in calls.items()
        if target == atexit_addr
    }


def read_crt_functions(
    binfile: Image, span: range, atexit_addrs: set[int] | None = None
) -> CrtStartupArray:
    """Create the CRT array structure using the given range of addresses.
    For each function in the array that matches a known thunk pattern,
    "unwrap" the indirection and add the related functions to the list.
    `atexit_addrs` are the known addresses of the CRT functions that register
    a destructor (atexit, _onexit), if any."""
    array = CrtStartupArray()
    atexit_calls = {}
    inlined: dict[int, int] = {}
    # n.b. The first value in the array is zero. It was excluded by read_crt_array.
    for addr in read_crt_array(binfile, span):
        array.entries.append(addr)
        function_set = read_function_set(binfile, addr)
        if function_set:
            array.function_set[addr] = function_set

        setter = read_guarded_setter(binfile, addr)
        if setter is not None:
            array.guarded_setters[addr] = setter

        # The destructor is registered by the last function in the set
        # (the atexit setter, or the initializer if there is no setter).
        # If the entry is not a thunk, the entry itself is the initializer.
        last_function = function_set[-1] if function_set else addr
        call = read_atexit_call(binfile, last_function)
        if call is not None:
            atexit_calls[addr] = call
        elif atexit_addrs:
            destructor = find_atexit_destructor(binfile, last_function, atexit_addrs)
            if destructor is not None:
                inlined[addr] = destructor

    array.destructors = (
        select_atexit_destructors(atexit_calls, atexit_addrs or set()) | inlined
    )
    return array


def collect_crt_xrefs(
    db: EntityDb, image_id: ImageId, binfile: Image, array: CrtStartupArray
):
    """Update the CRT array structure with the xrefs of each function."""
    xrefs: dict[int, tuple[Xref, ...]] = {}
    for entry in array.entries:
        # If the entry in the array is a thunk for a function set, sample the functions
        # from the set instead.
        sampled_funcs = array.function_set.get(entry, (entry,))

        # Xrefs are pooled together for all functions in the set.
        entry_xrefs = tuple(
            xref
            for addr in sampled_funcs
            for xref in get_function_xrefs(db, image_id, binfile, addr)
        )

        if entry_xrefs:
            xrefs[entry] = entry_xrefs

    array.xrefs = xrefs


def find_atexit_addrs(db: EntityDb, image_id: ImageId) -> set[int]:
    """Return the known addresses of the CRT functions that register a destructor."""
    labels = find_crt_startup_labels(db, image_id)
    return {labels[name] for name in _ATEXIT_FUNCTION_NAMES if name in labels}


def iter_crt_array_ranges(
    labels: dict[str, int],
) -> Iterator[tuple[CrtStartupArrayType, range]]:
    """For each CRT array whose start and end labels are known, return the array type and address range."""
    for array_type, (label_start, label_end) in _CRT_STARTUP_ARRAY_BOUNDARIES.items():
        if label_start in labels and label_end in labels:
            array_range = range(labels[label_start], labels[label_end])
            yield (array_type, array_range)


def detect_crt_startup_arrays(
    db: EntityDb, image_id: ImageId, binfile: Image
) -> dict[CrtStartupArrayType, CrtStartupArray]:
    """Return a map of CRT startup array types to each list of functions."""
    labels = find_crt_startup_labels(db, image_id)
    atexit_addrs = find_atexit_addrs(db, image_id)
    return {
        array_type: read_crt_functions(binfile, array_range, atexit_addrs)
        for array_type, array_range in iter_crt_array_ranges(labels)
    }


def read_code_shape(binfile: Image, addr: int, limit: int = 128) -> tuple[str, ...]:
    """Return the mnemonics of the function at `addr` up to its first RET,
    or an empty tuple if there is no RET within `limit` bytes. Two functions
    with the same shape differ at most in their operands."""
    try:
        data = binfile.read(addr, limit)
    except Exception:  # pylint: disable=broad-exception-caught
        return ()
    shape = []
    for inst in _disassembler.disasm(data, addr):
        shape.append(inst.mnemonic)
        if inst.mnemonic == "ret":
            return tuple(shape)
    return ()


def pair_entries_by_module(
    db: EntityDb,
    orig_bin: Image,
    recomp_bin: Image,
    orig_array: CrtStartupArray,
    recomp_array: CrtStartupArray,
    pairs: list[tuple[int, int]],
) -> list[tuple[int, int]]:
    """Pair array entries that the xref matching could not, through the object
    file they come from.

    Typical case: the guarded initializer of a template static member, which
    every object file that uses the member emits for the same variable. All
    copies reference the same guard and the same destructor, so the xrefs
    cannot tell them apart, and the order of the arrays follows the link order,
    which a recompilation may not reproduce.

    An object file's initializers sit next to its code. For an unpaired orig
    entry, take the first matched function after its initializer and before
    the next initializer of the same code shape; the recomp side of that match
    names the module (object file). The entry is paired with the unpaired
    recomp entry of the same code shape from that module, if there is exactly
    one. If two orig entries lead to the same recomp entry, neither is paired."""

    def target(array: CrtStartupArray, entry: int) -> int:
        return array.function_set.get(entry, (entry,))[0]

    orig_paired = {o for o, _ in pairs}
    recomp_paired = {r for _, r in pairs}
    orig_left = {
        entry: target(orig_array, entry)
        for entry in orig_array.entries
        if entry not in orig_paired
    }
    recomp_left = {
        entry: target(recomp_array, entry)
        for entry in recomp_array.entries
        if entry not in recomp_paired
    }
    if not orig_left or not recomp_left:
        return []

    orig_shapes = {e: read_code_shape(orig_bin, t) for e, t in orig_left.items()}
    recomp_shapes = {e: read_code_shape(recomp_bin, t) for e, t in recomp_left.items()}

    # Recomp entries by (module, code shape).
    by_module: dict[tuple[int, tuple[str, ...]], list[int]] = {}
    for entry, addr in recomp_left.items():
        ent = db.get(ImageId.RECOMP, addr)
        module = ent.get("module") if ent is not None else None
        if module is not None and recomp_shapes[entry]:
            by_module.setdefault((module, recomp_shapes[entry]), []).append(entry)

    # Matched functions, by orig address.
    matched = sorted(
        (m.orig_addr, m.recomp_addr)
        for m in db.get_matches()
        if m.entity_type == EntityType.FUNCTION
    )
    matched_orig = [o for o, _ in matched]

    # Orig initializer addresses by code shape, to find where the next object file begins.
    starts: dict[tuple[str, ...], list[int]] = {}
    for entry, addr in orig_left.items():
        starts.setdefault(orig_shapes[entry], []).append(addr)
    for addrs in starts.values():
        addrs.sort()

    proposals: dict[int, list[int]] = {}
    for entry, addr in orig_left.items():
        shape = orig_shapes[entry]
        if not shape:
            continue
        same_shape = starts[shape]
        i = bisect.bisect_right(same_shape, addr)
        limit = same_shape[i] if i < len(same_shape) else None
        j = bisect.bisect_right(matched_orig, addr)
        if j == len(matched_orig):
            continue
        next_orig, next_recomp = matched[j]
        if limit is not None and next_orig >= limit:
            continue
        ent = db.get(ImageId.RECOMP, next_recomp)
        module = ent.get("module") if ent is not None else None
        candidates = by_module.get((module, shape), [])
        if len(candidates) == 1:
            proposals.setdefault(candidates[0], []).append(entry)

    return [
        (orig_entries[0], recomp_entry)
        for recomp_entry, orig_entries in proposals.items()
        if len(orig_entries) == 1
    ]


def find_object_file(source_file: str, object_files: set[str]) -> str | None:
    """Return the object file compiled from the source file: the one with the same
    file name, ignoring the extension. If there are several, compare the names of
    the parent directories too, going up from the file, and take the one with the
    most in common. Return None if that does not leave exactly one."""

    def parts(path: str) -> list[str]:
        # PureWindowsPath accepts both kinds of path separator.
        return [
            part.lower()
            for part in reversed(PureWindowsPath(path).with_suffix("").parts)
        ]

    source_parts = parts(source_file)
    best: list[str] = []
    best_common = 1
    for object_file in object_files:
        common = 0
        for a, b in zip(source_parts, parts(object_file)):
            if a != b:
                break
            common += 1

        if common > best_common:
            best, best_common = [object_file], common
        elif common == best_common:
            best.append(object_file)

    return best[0] if len(best) == 1 else None


def pair_entries_by_source_file(
    db: EntityDb,
    orig_bin: Image,
    recomp_bin: Image,
    orig_array: CrtStartupArray,
    recomp_array: CrtStartupArray,
    pairs: list[tuple[int, int]],
) -> list[tuple[int, int]]:
    """Pair array entries that are annotated as the initializer of a code file.

    This is for an initializer that pair_entries_by_module() cannot find or gives to
    another object file: VC6 puts the one of a template static member behind the code
    of its file, so the function that follows it is from the next file.

    The recomp entry must be unpaired, come from the object file compiled from that
    code file and have the same code shape. An object file can have several of those,
    for example for two global objects of the same class. They are in the order of the
    source code, so they are paired in order if the file has as many annotations
    for that shape. Otherwise none of them is paired."""

    def target(array: CrtStartupArray, entry: int) -> int:
        return array.function_set.get(entry, (entry,))[0]

    orig_paired = {o for o, _ in pairs}
    recomp_paired = {r for _, r in pairs}

    sources: dict[int, str] = {}
    for entry in orig_array.entries:
        ent = db.get(ImageId.ORIG, target(orig_array, entry))
        source_file = ent.get("source_file") if ent is not None else None
        if entry not in orig_paired and source_file is not None:
            sources[entry] = source_file

    if not sources:
        return []

    # Choose from every object file, not only those with an initializer, so that
    # a file without one is not mistaken for another file with the same name.
    object_files = {
        object_file
        for ent in db.all(ImageId.RECOMP)
        if (object_file := ent.get("object_file")) is not None
    }
    by_object: dict[str, list[int]] = {}
    for entry in recomp_array.entries:
        ent = db.get(ImageId.RECOMP, target(recomp_array, entry))
        object_file = ent.get("object_file") if ent is not None else None
        if object_file is not None:
            by_object.setdefault(object_file, []).append(entry)

    annotated: dict[tuple[str, tuple[str, ...]], list[int]] = {}
    for entry, source_file in sources.items():
        shape = read_code_shape(orig_bin, target(orig_array, entry))
        object_file = find_object_file(source_file, object_files)
        if shape and object_file is not None:
            annotated.setdefault((object_file, shape), []).append(entry)

    new_pairs: list[tuple[int, int]] = []
    for (object_file, shape), orig_entries in annotated.items():
        candidates = [
            recomp_entry
            for recomp_entry in by_object.get(object_file, [])
            if recomp_entry not in recomp_paired
            and read_code_shape(recomp_bin, target(recomp_array, recomp_entry)) == shape
        ]
        if len(candidates) == len(orig_entries):
            new_pairs.extend(zip(orig_entries, candidates))

    return new_pairs


def pair_entries_by_object_file(
    db: EntityDb,
    orig_bin: Image,
    recomp_bin: Image,
    orig_array: CrtStartupArray,
    recomp_array: CrtStartupArray,
    pairs: list[tuple[int, int]],
) -> list[tuple[int, int]]:
    """Pair the array entries that the xref matching could not. An annotation says which
    file an initializer is from and the functions next to it only suggest one, so the
    annotations come first."""
    annotated = pair_entries_by_source_file(
        db, orig_bin, recomp_bin, orig_array, recomp_array, pairs
    )
    return annotated + pair_entries_by_module(
        db, orig_bin, recomp_bin, orig_array, recomp_array, pairs + annotated
    )


def match_function_sets(
    orig_array: CrtStartupArray,
    recomp_array: CrtStartupArray,
    pairs: list[tuple[int, int]],
) -> list[tuple[int, int]]:
    """Return a list of matches between functions in the two CRT startup arrays.
    The input list `pairs` contains the array entry addresses matched by xref.
    Expand the list so that members of the function sets are matched."""
    matches: list[tuple[int, int]] = []
    for orig_entry, recomp_entry in pairs:
        assert orig_entry in orig_array.entries
        assert recomp_entry in recomp_array.entries

        # Check whether the arrays have a function set for this entry.
        orig_set = orig_array.function_set.get(orig_entry, ())
        recomp_set = recomp_array.function_set.get(recomp_entry, ())

        if orig_set and recomp_set:
            # Both arrays used a thunk for this entry.
            # If one side used the JMP pattern and the other used CALL + JMP,
            # match the first function in the set only.
            matches.extend(zip(orig_set, recomp_set))
            matches.append((orig_entry, recomp_entry))

        # If one of the arrays has a thunk pattern but the other does not, we assume
        # (following the C++ init pattern) that the non-thunk function is the initializer.
        # Therefore: match the thunked initializer (first function) to the non-thunk in
        # the other array. The thunk on only one side is not matched.
        elif orig_set:
            matches.append((orig_set[0], recomp_entry))

        elif recomp_set:
            matches.append((orig_entry, recomp_set[0]))

        else:
            # Neither side used a thunk pattern, just match the entries directly.
            matches.append((orig_entry, recomp_entry))

        orig_setter = orig_array.guarded_setters.get(orig_entry)
        recomp_setter = recomp_array.guarded_setters.get(recomp_entry)
        if orig_setter is not None and recomp_setter is not None:
            matches.append((orig_setter, recomp_setter))

    return matches


def match_destructors(
    orig_array: CrtStartupArray,
    recomp_array: CrtStartupArray,
    pairs: list[tuple[int, int]],
) -> list[tuple[int, int]]:
    """Return a list of matches between the atexit destructors registered by the
    matched CRT array entries in `pairs`. An entry pair contributes a match only if
    both initializers register a destructor. Initializers may share one: each object file
    that uses the same static member registers the same destructor."""
    return list(
        dict.fromkeys(
            (orig_array.destructors[orig_entry], recomp_array.destructors[recomp_entry])
            for orig_entry, recomp_entry in pairs
            if orig_entry in orig_array.destructors
            and recomp_entry in recomp_array.destructors
        )
    )
