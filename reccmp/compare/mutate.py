"""Part of the core analysis/comparison logic of `reccmp`.
These functions create or update entities using the current information in the database.
"""

import logging
from reccmp.analysis.crt_startup import (
    detect_crt_startup_arrays,
    collect_crt_xrefs,
    match_destructors,
    match_function_sets,
    pair_entries_by_module,
    pair_entries_by_source_file,
)
from reccmp.analysis.static_local import find_static_locals
from reccmp.analysis.xref import create_xref_matches
from reccmp.cvdump.demangler import (
    get_function_arg_string,
)
from reccmp.formats import PEImage
from reccmp.types import EntityType, ImageId
from .db import EntityDb
from .event import ReccmpEvent, ReccmpReportProtocol, reccmp_report_nop
from .queries import get_overloaded_functions, get_named_thunks

logger = logging.getLogger(__name__)


def set_max_size(db: EntityDb, image_id: ImageId):
    """In each section/segment of the image, for compared entities without a size value,
    calculate the distance between the entity and the solid entity that follows.
    Same calculation as db.get_max_size()."""
    assert image_id in (ImageId.ORIG, ImageId.RECOMP), "Invalid image id"

    # Any entity that takes up space can be used to measure against.
    solid_types = EntityType.solid_types()

    # We don't want to measure the size of const data entities like strings.
    # They already have an intrinsic size.
    measured_types = EntityType.variable_size_types()

    with db.batch() as batch:
        for range_ in db.sections(image_id):
            last_addr = None

            for ent in db.all_in_range(image_id, range_):
                this_type = ent.get("type")
                if this_type not in solid_types:
                    # Also excludes null type.
                    continue

                this_addr = ent.addr(image_id)
                assert this_addr is not None

                if last_addr is not None:
                    batch.set(image_id, last_addr, max_size=this_addr - last_addr)
                    last_addr = None

                # Only measure entities with no set size
                if last_addr is None and ent.size(image_id) is None:
                    if this_type in measured_types:
                        # Measure this entity next.
                        last_addr = this_addr

            # Measured against the end of the section/image.
            if last_addr is not None:
                batch.set(image_id, last_addr, max_size=range_.stop - last_addr)


def name_thunks(db: EntityDb):
    """Add the 'Thunk of' prefix or 'vtordisp{x,y}' suffix to thunk or vtordisp entities.
    The current behavior is to use the computed_name (disambiguated) for an entity as the
    entity's "name" attribute."""

    with db.batch() as batch:
        for img, addr, name in get_named_thunks(db):
            batch.set(img, addr, name=name)


def unique_names_for_overloaded_functions(db: EntityDb):
    """Our asm sanitize will use the "friendly" name of a function.
    Overloaded functions will all have the same name. This function detects those
    cases and gives each one a unique name in the db."""
    with db.batch() as batch:
        for func in get_overloaded_functions(db):
            # Just number it to start, in case we don't have a symbol.
            new_name = f"{func.name}({func.nth})"

            if func.symbol is not None:
                dm_args = get_function_arg_string(func.symbol)
                if dm_args is not None:
                    new_name = f"{func.name}{dm_args}"

            if func.orig_addr is not None:
                batch.set(ImageId.ORIG, func.orig_addr, computed_name=new_name)
            elif func.recomp_addr is not None:
                batch.set(ImageId.RECOMP, func.recomp_addr, computed_name=new_name)


def match_crt_startup(
    db: EntityDb,
    orig_bin: PEImage,
    recomp_bin: PEImage,
    report: ReccmpReportProtocol = reccmp_report_nop,
):
    """Match CRT function entities established in create_crt_functions().
    For best performance, call after set_max_size() has provided a limit for
    CRT function size. Otherwise, the xref collector will read more
    bytes than necessary for each function."""
    crt_orig = detect_crt_startup_arrays(db, ImageId.ORIG, orig_bin)
    crt_recomp = detect_crt_startup_arrays(db, ImageId.RECOMP, recomp_bin)

    matches = []

    for array_type, orig_array in crt_orig.items():
        recomp_array = crt_recomp.get(array_type)
        if recomp_array is None:
            continue

        if orig_array.entries and recomp_array.entries:
            collect_crt_xrefs(db, ImageId.ORIG, orig_bin, orig_array)
            collect_crt_xrefs(db, ImageId.RECOMP, recomp_bin, recomp_array)
            pairs = create_xref_matches(orig_array.xrefs, recomp_array.xrefs)
            pairs += pair_entries_by_module(
                db, orig_bin, recomp_bin, orig_array, recomp_array, pairs
            )
            # Last, so that an annotation in the wrong file cannot take an
            # initializer that belongs to another one.
            pairs += pair_entries_by_source_file(
                db, orig_bin, recomp_bin, orig_array, recomp_array, pairs
            )
            matches.extend(match_function_sets(orig_array, recomp_array, pairs))
            matches.extend(match_destructors(orig_array, recomp_array, pairs))

    with db.batch() as batch:
        for orig_addr, recomp_addr in matches:
            batch.match(orig_addr, recomp_addr)

    for ent in db.unmatched(ImageId.ORIG):
        source_file = ent.get("source_file")
        if source_file is not None:
            assert ent.orig_addr is not None
            report(
                ReccmpEvent.NO_MATCH,
                ent.orig_addr,
                msg=f"Failed to match initializer at 0x{ent.orig_addr:x} with file '{source_file}'",
            )


def match_static_locals(db: EntityDb, orig_bin: PEImage, recomp_bin: PEImage):
    """Match the guards and atexit functions of static local variables, and the variables
    that only have a pointer to them in the code. Call this after the functions and the
    CRT functions are matched."""
    found = find_static_locals(db, orig_bin, recomp_bin)

    with db.batch() as batch:
        for orig_addr, recomp_addr in found.variables:
            # Without a name: the comparison uses a placeholder, as for any other
            # variable that we do not know.
            batch.set(ImageId.ORIG, orig_addr, type=EntityType.DATA)
            batch.set(ImageId.RECOMP, recomp_addr, type=EntityType.DATA)

        for orig_addr, recomp_addr in (
            *found.guards,
            *found.destructors,
            *found.variables,
        ):
            batch.match(orig_addr, recomp_addr)
