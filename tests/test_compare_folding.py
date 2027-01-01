"""Names of recomp functions that the original linker folded into another (ICF)"""

from reccmp.compare.asm.folding import FoldedPairMatcher, create_folded_name_lookup
from reccmp.compare.db import EntityDb
from reccmp.types import EntityType, ImageId
from .raw_image import RawImage

BASE = 0x1000
# mov eax, [esp+4]; test eax, eax; je +2 (to ret); mov eax, [eax]; ret
SAME = bytes.fromhex("8b442404 85c0 7402 8b00 c3")
# the same, but mov ecx, [eax]
OTHER = bytes.fromhex("8b442404 85c0 7402 8b08 c3")
SIZE = len(SAME)


def fallback(
    addr: int,
    exact: bool = False,
    indirect: bool = False,
    past_end: bool = False,
    element: int | None = None,
) -> str | None:
    return f"own_{addr:x}"


def make_db(*recomp_only: int) -> EntityDb:
    db = EntityDb()
    with db.batch() as batch:
        batch.set(ImageId.ORIG, 0x400, name="kept", type=EntityType.FUNCTION)
        batch.set(ImageId.RECOMP, BASE, size=SIZE, type=EntityType.FUNCTION)
        batch.match(0x400, BASE)
        for addr in recomp_only:
            batch.set(ImageId.RECOMP, addr, size=SIZE, type=EntityType.FUNCTION)
    return db


def test_identical_copy_gets_the_matched_name():
    image = RawImage.from_memory(SAME + SAME, base_addr=BASE)
    lookup = create_folded_name_lookup(make_db(BASE + SIZE), image, fallback)
    assert lookup(BASE + SIZE) == "kept (FUNCTION)"


def test_different_code_keeps_its_own_name():
    image = RawImage.from_memory(SAME + OTHER, base_addr=BASE)
    lookup = create_folded_name_lookup(make_db(BASE + SIZE), image, fallback)
    assert lookup(BASE + SIZE) == f"own_{BASE + SIZE:x}"


def test_matched_function_keeps_its_name():
    image = RawImage.from_memory(SAME, base_addr=BASE)
    lookup = create_folded_name_lookup(make_db(), image, fallback)
    assert lookup(BASE) == f"own_{BASE:x}"


def test_indirect_lookup_is_not_folded():
    image = RawImage.from_memory(SAME + SAME, base_addr=BASE)
    lookup = create_folded_name_lookup(make_db(BASE + SIZE), image, fallback)
    assert lookup(BASE + SIZE, indirect=True) == f"own_{BASE + SIZE:x}"


# Pairs of lines. Both images hold 5-byte instructions at BASE, functions from BASE + 0x10.
RET = b"\xc3"
A, B, C, D = BASE + 0x10, BASE + 0x20, BASE + 0x30, BASE + 0x40


def call(at: int, target: int) -> bytes:
    return b"\xe8" + (target - at - 5).to_bytes(4, "little", signed=True)


def push(target: int) -> bytes:
    return b"\x68" + target.to_bytes(4, "little")


def make_image(line: bytes, functions: dict[int, bytes]) -> RawImage:
    data = bytearray(b"\x90" * 0x60)
    data[: len(line)] = line
    for addr, code in functions.items():
        data[addr - BASE : addr - BASE + len(code)] = code
    return RawImage.from_memory(bytes(data), base_addr=BASE)


def make_pair_db(sizes: dict[int, int], matches: dict[int, int]) -> EntityDb:
    db = EntityDb()
    with db.batch() as batch:
        for addr, size in sizes.items():
            batch.set(ImageId.RECOMP, addr, size=size, type=EntityType.FUNCTION)
        for addr in matches:
            batch.set(ImageId.ORIG, addr, type=EntityType.FUNCTION)
        for orig_addr, recomp_addr in matches.items():
            batch.match(orig_addr, recomp_addr)
    return db


def test_pair_ambiguous_twin():
    """Two original functions have the code; the original's line picks one."""
    funcs = {A: RET, B: RET, C: RET}
    db = make_pair_db({A: 1, B: 1, C: 1}, {A: A, B: B})
    for line in (call, lambda _, target: push(target)):
        matcher = FoldedPairMatcher(
            db, make_image(line(BASE, B), funcs), make_image(line(BASE, C), funcs)
        )
        assert matcher.is_folded_pair(BASE, BASE)


def test_pair_target_with_its_own_address():
    """Calling a different function that exists in the original is a real difference."""
    funcs = {A: RET, B: RET}
    db = make_pair_db({A: 1, B: 1}, {A: A, B: B})
    for line in (call, lambda _, target: push(target)):
        matcher = FoldedPairMatcher(
            db, make_image(line(BASE, A), funcs), make_image(line(BASE, B), funcs)
        )
        assert not matcher.is_folded_pair(BASE, BASE)


def test_pair_different_code():
    db = make_pair_db({A: SIZE, B: SIZE}, {A: A})
    matcher = FoldedPairMatcher(
        db,
        make_image(call(BASE, A), {A: SAME}),
        make_image(call(BASE, B), {A: SAME, B: OTHER}),
    )
    assert not matcher.is_folded_pair(BASE, BASE)


def test_pair_code_comes_from_the_original():
    """The recomp twin looks the same, but the original function does not."""
    db = make_pair_db({A: SIZE, B: SIZE}, {A: A})
    matcher = FoldedPairMatcher(
        db,
        make_image(call(BASE, A), {A: OTHER}),
        make_image(call(BASE, B), {A: SAME, B: SAME}),
    )
    assert not matcher.is_folded_pair(BASE, BASE)


def test_pair_call_is_not_a_push():
    funcs = {A: RET, B: RET}
    db = make_pair_db({A: 1, B: 1}, {A: A})
    matcher = FoldedPairMatcher(
        db, make_image(call(BASE, A), funcs), make_image(push(B), funcs)
    )
    assert not matcher.is_folded_pair(BASE, BASE)


def wrapper_matcher(nested: int, matches: dict[int, int]) -> FoldedPairMatcher:
    """The original calls wrapper A, which calls C. The recomp calls wrapper B,
    which calls `nested`."""
    sizes = {A: 6, B: 6, C: 1, D: 1}
    orig = make_image(call(BASE, A), {A: call(A, C) + RET, C: RET, D: RET})
    recomp = make_image(
        call(BASE, B),
        {A: call(A, C) + RET, B: call(B, nested) + RET, C: RET, D: RET},
    )
    return FoldedPairMatcher(make_pair_db(sizes, matches), orig, recomp)


def test_pair_nested_calls():
    # The same nested function.
    assert wrapper_matcher(C, {A: A, C: C}).is_folded_pair(BASE, BASE)
    # A folded copy of it.
    assert wrapper_matcher(D, {A: A, C: C}).is_folded_pair(BASE, BASE)
    # Another function of the original.
    assert not wrapper_matcher(D, {A: A, C: C, D: D}).is_folded_pair(BASE, BASE)


def test_pair_recursive_function():
    """Two functions that call each other through a folded copy must not loop."""
    sizes = {A: 6, B: 6, C: 6, D: 6}
    orig = make_image(call(BASE, A), {A: call(A, C) + RET, C: call(C, A) + RET})
    recomp = make_image(
        call(BASE, B),
        {addr: call(addr, to) + RET for addr, to in ((A, C), (C, A), (B, D), (D, B))},
    )
    matcher = FoldedPairMatcher(make_pair_db(sizes, {A: A, C: C}), orig, recomp)
    assert matcher.is_folded_pair(BASE, BASE)


def test_pair_unreadable_address():
    db = make_pair_db({A: 1}, {A: A})
    image = make_image(call(BASE, A), {A: RET})
    matcher = FoldedPairMatcher(db, image, image)
    assert not matcher.is_folded_pair(0x10, 0x10)
