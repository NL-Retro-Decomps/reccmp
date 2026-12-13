"""Names of recomp functions that the original linker folded into another (ICF)"""

from reccmp.compare.asm.folding import create_folded_name_lookup
from reccmp.compare.db import EntityDb
from reccmp.types import EntityType, ImageId
from .raw_image import RawImage

BASE = 0x1000
# mov eax, [esp+4]; test eax, eax; je +2 (to ret); mov eax, [eax]; ret
SAME = bytes.fromhex("8b442404 85c0 7402 8b00 c3")
# the same, but mov ecx, [eax]
OTHER = bytes.fromhex("8b442404 85c0 7402 8b08 c3")
SIZE = len(SAME)


def fallback(addr: int, exact: bool = False, indirect: bool = False) -> str | None:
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
