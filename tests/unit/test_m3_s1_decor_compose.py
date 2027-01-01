"""装飾合成の入力・配置・部分編集と安全評価を検証する。"""

from copy import deepcopy

import pytest
from jsonschema import Draft202012Validator

from worldforge.blockdata.index import default_block_index
from worldforge.ir import (
    AUTHORING_IR_VERSION,
    DecorComposeError,
    build_regular_decor_steps,
    compile_authoring_ir,
    make_wall_frame,
    patch_part,
    place_decor_compose,
)
from worldforge.ir.schema import _load_authoring_schema, validate_basic_decor_props
from worldforge.model.block import BlockState
from worldforge.model.errors import WorldForgeError
from worldforge.storage.volume import BlockVolume, CellAttributes
from worldforge.verify import evaluate_standalone_ornament


FRAME = make_wall_frame("south", (0, 0), (0, 0), 0)
ROLES = {"wall": "stone_bricks", "trim": "stone_bricks", "accent": "bricks", "secondary": "polished_andesite"}


def _wall(width=12, height=10, thickness=4, block="stone_bricks"):
    volume = BlockVolume()
    for v in range(-1, height + 1):
        for u in range(-1, width + 1):
            for w in range(1 - thickness, 1):
                volume.set(FRAME.to_world(u, v, w), BlockState.of(block), CellAttributes(role="wall"), source_id="wall")
    return volume


def _snapshot(volume):
    return {pos: (state, volume.attributes(pos), volume.source_id_at(pos)) for pos, state in volume}


def _pattern(step_id, mask, **props):
    return {"id": step_id, "op": "surface_pattern", "mask": mask, **props}


def _part(props):
    return {"id": "panel", "type": "decor.compose", "host": "south", "u": 2, "v": 1,
            "size": [3, 2], "roles": ROLES, "props": props}


def _ir(parts=(), ops=(), defs=None):
    return {"irVersion": AUTHORING_IR_VERSION, "defs": defs or {}, "buildings": [{
        "id": "hall", "size": [21, 13], "envelope": "box", "facing": "south", "roles": ROLES,
        "stories": [{"id": "main", "height": 8, "parts": list(parts), "ops": list(ops)}],
        "roof": {"type": "none"},
    }]}


@pytest.mark.parametrize("props", [
    {}, {"steps": []}, {"steps": [{"id": "x", "op": "execute"}]},
    {"steps": [_pattern("x", ["#"], lock_stairs=1)]},
    {"steps": [_pattern("x", ["#"], rogue=True)]},
    {"steps": [_pattern("x", ["#"])], "auto_regular": {"shape": "rect_frame"}},
    {"auto_regular": {"shape": "horizontal_band", "tiers": 5}},
    {"auto_regular": {"shape": "horizontal_band", "seed": 4}},
    {"auto_regular": {"shape": "panel_grid", "period": 3, "rhythm_mask": "#.##"}},
])
def test_schema_rejects_invalid_compose(props):
    assert not Draft202012Validator(_load_authoring_schema()).is_valid(_ir(parts=[_part(props)]))
    with pytest.raises(WorldForgeError):
        validate_basic_decor_props("decor.compose", props, "panel")


def test_schema_validates_parts_and_defs_and_rejects_duplicate_ids():
    props = {"steps": [_pattern("panel", ["#+.", "..#"], mode="flat_inlay")]}
    part = _part(props)
    validator = Draft202012Validator(_load_authoring_schema())
    validator.validate(_ir(parts=[part], defs={"panel": part}))
    with pytest.raises(WorldForgeError, match="id が重複"):
        validate_basic_decor_props("decor.compose", {"steps": props["steps"] * 2}, "panel")


def test_layered_frame_dentils_and_sculpt():
    volume = _wall()
    steps = [
        {"id": "frame", "op": "relief_recess", "width": 9, "height": 9,
         "layers": [{"depth": 1, "border": 3}, {"depth": 2, "inset": [1, 1], "border": 2},
                    {"depth": 3, "inset": [2, 2], "border": 1}]},
        {"id": "dentils", "op": "profile_sweep", "u0": 1, "v0": 8, "width": 7,
         "period": 3, "active_offsets": [0, 1], "profile": [{"dw": 2, "role": "accent"}]},
        _pattern("asymmetric", ["#+.", "..#"], u0=3, v0=3, mode="bas_relief"),
        {"id": "finish", "op": "stair_sculpt", "lock_stairs": True, "cells": [
            {"du": 3, "dv": 3, "dw": 2, "kind": "stairs", "shape": "straight"},
            {"du": 4, "dv": 3, "dw": 2, "kind": "slab", "slab_type": "top"},
            {"du": 5, "dv": 4, "dw": 2, "kind": "full", "role": "accent"},
            {"du": 0, "dv": 7, "dw": 2, "kind": "wall"},
            {"du": 0, "dv": 6, "dw": 2, "kind": "trapdoor", "open": True, "facing": "south", "block": "oak_trapdoor"},
        ]},
    ]
    result = place_decor_compose(volume, FRAME, {"steps": steps}, roles=ROLES)
    assert result.failure is None
    assert result.locked_stair_positions == {FRAME.to_world(3, 3, 2)}
    assert [volume.get(FRAME.to_world(u, 4, w)).id for u, w in [(0, 1), (1, 2), (2, 3)]] == [
        "minecraft:stone_bricks"] * 3
    assert [volume.get(FRAME.to_world(u, 8, 2)) is not None for u in range(1, 8)] == [
        True, True, False, True, True, False, True]
    assert volume.get(FRAME.to_world(4, 3, 2)).get("type") == "top"
    assert volume.get(FRAME.to_world(0, 7, 2)).id == "minecraft:stone_brick_wall"
    assert volume.get(FRAME.to_world(0, 6, 2)).get("open") == "true"
    assert volume.get(FRAME.to_world(3, 4, 1)) is None


@pytest.mark.parametrize(("kind", "path", "points"), [
    ("rect_frame", None, {(0, 0), (2, 0), (2, 2), (0, 2)}),
    ("closed_loop", [[0, 0], [2, 0], [2, 2], [0, 2]], {(0, 0), (2, 0), (2, 2), (0, 2)}),
    ("polyline", [[0, 0], [2, 0], [2, 2]], {(0, 0), (2, 0), (2, 2)}),
])
def test_sweep_path_rhythm_follows_corners(kind, path, points):
    step = {"id": "path", "op": "profile_sweep", "path_kind": kind, "width": 3, "height": 3,
            "profile": [{"dw": 1}], "rhythm_mask": "#."}
    if path is not None:
        step["path"] = path
    result = place_decor_compose(_wall(), FRAME, {"steps": [step]}, roles=ROLES)
    assert result.failure is None
    assert set(result.changed) == {FRAME.to_world(u, v, 1) for u, v in points}


def test_rectangular_sweep_keeps_the_whole_offset_section_at_corners():
    volume = _wall()
    step = {"id": "frame", "op": "profile_sweep", "path_kind": "rect_frame", "width": 5, "height": 5,
            "profile": [{"dw": 1}, {"dv": 1, "dw": 1, "role": "accent"}]}
    assert place_decor_compose(volume, FRAME, {"steps": [step]}, roles=ROLES).failure is None
    for u in range(5):
        for v in range(5):
            ring = min(u, 4 - u, v, 4 - v)
            state = volume.get(FRAME.to_world(u, v, 1))
            assert (state.id if state else None) == ("minecraft:stone_bricks", "minecraft:bricks", None)[ring]


@pytest.mark.parametrize(("symmetry", "points"), [
    ("none", {(0, 1)}), ("mirror_u", {(0, 1), (3, 1)}), ("mirror_v", {(0, 1), (0, 2)}),
    ("dihedral_d2", {(0, 1), (3, 1), (0, 2), (3, 2)}),
    ("dihedral_d4", {(0, 1), (3, 1), (0, 2), (3, 2), (1, 0), (2, 0), (1, 3), (2, 3)}),
    ("glide", {(0, 1), (2, 2)}),
])
def test_surface_pattern_symmetry_and_flat_inlay(symmetry, points):
    volume = _wall()
    step = _pattern("inlay", ["....", "A...", "....", "...."], symmetry=symmetry, symbols={"A": "secondary"})
    result = place_decor_compose(volume, FRAME, {"steps": [step]}, roles=ROLES)
    assert result.failure is None
    assert set(result.changed) == {FRAME.to_world(u, v, 0) for u, v in points}
    assert all(volume.get(pos).id == "minecraft:polished_andesite" for pos in result.changed)


def test_continuous_pattern_and_recess_with_half_block_groove():
    volume = _wall(thickness=2)
    volume.set(FRAME.to_world(0, 1, -2), BlockState.of("stone_bricks"))
    steps = [
        _pattern("fret", ["#######", "..+.+..", "..+++.."], v0=5),
        {"id": "recess", "op": "relief_recess", "width": 5, "height": 4, "merge_mode": "carve",
         "layers": [{"depth": -1}, {"depth": -2, "inset": [1, 1]}]},
        {"id": "shadow", "op": "relief_recess", "mode": "shadow_groove", "width": 3, "height": 1, "u0": 6},
    ]
    result = place_decor_compose(volume, FRAME, {"steps": steps}, roles=ROLES)
    assert result.failure is None
    assert volume.get(FRAME.to_world(0, 0, -1)).id == "minecraft:stone_bricks"
    assert volume.get(FRAME.to_world(1, 1, -1)).id == "minecraft:air"
    assert volume.get(FRAME.to_world(1, 1, -2)).id == "minecraft:stone_bricks"
    groove = volume.get(FRAME.to_world(6, 0, 0))
    assert groove.id == "minecraft:stone_brick_stairs"
    assert default_block_index().visual_shape(groove).face_pixel_count("south") == 128
    assert all(volume.get(FRAME.to_world(u, 5, 0)).id == "minecraft:bricks" for u in range(7))


@pytest.mark.parametrize(("merge", "required", "failure"), [
    ("error", False, "step_conflict"), ("replace", True, "required_step_lost"),
    ("replace", False, None), ("carve", False, None), ("preserve_existing", True, "required_step_lost"),
])
def test_merge_modes_preserve_atomicity(merge, required, failure):
    volume = _wall()
    original = _snapshot(volume)
    steps = [_pattern("first", ["#"], required=required),
             _pattern("later", ["+"], merge_mode=merge, mode="carved" if merge == "carve" else "flat_inlay")]
    result = place_decor_compose(volume, FRAME, {"steps": steps}, roles=ROLES)
    if failure:
        assert result.failure.code == failure
        assert result.failure.local_uvw == (0, 0, 0)
        assert result.failure.step_id == ("first" if merge == "replace" else "later")
        assert result.failure.detail and not result.changed
        assert _snapshot(volume) == original
    else:
        assert result.failure is None
        assert volume.get(FRAME.to_world(0, 0, 0)).id == (
            "minecraft:air" if merge == "carve" else "minecraft:polished_andesite")


def test_stair_locks_and_neighbor_validation_are_atomic():
    volume = _wall()
    original = _snapshot(volume)
    step = {"id": "locked", "op": "stair_sculpt", "required": False, "lock_stairs": True,
            "cells": [{"du": 0, "dv": 0, "dw": 1, "kind": "stairs", "shape": "outer_left"}]}
    result = place_decor_compose(volume, FRAME, {"steps": [step]}, roles=ROLES)
    assert result.failure.code == "stair_connection_mismatch"
    assert result.failure.local_uvw == (0, 0, 1)
    step["cells"][0]["shape"] = "straight"
    later = _pattern("overwrite", ["#"], mode="bas_relief", merge_mode="replace")
    result = place_decor_compose(volume, FRAME, {"steps": [step, later]}, roles=ROLES)
    assert (result.failure.step_id, result.failure.local_uvw, result.failure.code) == (
        "overwrite", (0, 0, 1), "step_conflict")
    assert _snapshot(volume) == original


def test_partial_edit_through_compiler_keeps_other_cells_and_metadata():
    part = _part({"steps": [_pattern("lower", ["#+"]), _pattern("upper", ["+#"], v0=1)]})
    before = compile_authoring_ir(_ir(parts=[part]))
    source = before.normalized_ir.buildings[0].stories[0].parts[0].source_id
    patch = {"props": {"step_edits": {"upper": {"patch": {"mask": ["##"]}}}}}
    after = compile_authoring_ir(patch_part(before.normalized_ir, source, patch).to_dict())
    original, edited = _snapshot(before.volume), _snapshot(after.volume)
    changes = [pos for pos in original.keys() | edited.keys() if original.get(pos) != edited.get(pos)]
    assert len(changes) == 1
    assert original[changes[0]][0].id == "minecraft:polished_andesite"
    assert edited[changes[0]][0].id == "minecraft:bricks"
    assert original[changes[0]][1:] == edited[changes[0]][1:]


def test_compiler_keeps_structured_failure():
    part = _part({"steps": [_pattern("base", ["#"]), _pattern("conflict", ["+"])]})
    with pytest.raises(DecorComposeError) as exc:
        compile_authoring_ir(_ir(parts=[part]))
    failure = exc.value.failure
    assert (failure.step_id, failure.local_uvw, failure.code) == ("conflict", (0, 0, 0), "step_conflict")


def test_auto_backing_never_outlives_a_replaced_cut():
    volume = _wall(thickness=1)
    cut = {"id": "cut", "op": "relief_recess", "width": 1, "height": 1, "layers": [{"depth": -1}],
           "required": False, "merge_mode": "carve"}
    inlay = _pattern("fill", ["#"], merge_mode="replace")
    result = place_decor_compose(volume, FRAME, {"steps": [cut, inlay]}, roles=ROLES)
    assert result.failure is None
    assert result.changed == (FRAME.to_world(0, 0, 0),)
    assert volume.get(FRAME.to_world(0, 0, -1)) is None


def test_defs_repeat_mirror_variation_override_and_replacement():
    part = _part({"steps": [_pattern("mark", ["#+."]), _pattern("trim", ["#"], v0=1)]})
    instance = {"op": "instance", "ref": "panel", "id": "inlay"}
    mirror = {"op": "mirror", "axis": "u", "at": 10, "keepOriginal": True,
              "variations": [{"side": "right", "props": {
                  "step_edits": {"mark": {"patch": {"mask": ["#.#"]}}}}}], "target": instance}
    repeat = {"op": "repeat", "direction": "v", "count": 2, "step": 3, "target": mirror}
    override = {"op": "override", "rules": [{"slot": 1, "props": {"step_edits": {
        "trim": {"replace_with": {"op": "surface_pattern", "mask": ["+++"], "v0": 1}}}}}], "target": repeat}
    result = compile_authoring_ir(_ir(ops=[override], defs={"panel": part}))
    parts = result.normalized_ir.buildings[0].stories[0].parts
    assert len(parts) == 4 and sum(p.mirrored for p in parts) == 2
    assert any(set(p.props.get("step_edits", {})) == {"mark", "trim"} for p in parts)
    assert all(any(result.volume.source_id_at(pos) == p.source_id for pos in result.volume.positions()) for p in parts)
    assert _snapshot(compile_authoring_ir(result.normalized_ir.to_dict()).volume) == _snapshot(result.volume)


@pytest.mark.parametrize("op", [
    {"op": "rotate", "steps": 4, "center": [10, 6]},
    {"op": "radial", "count": 4, "radius": 3, "center": [10, 6], "direction": "outward"},
])
def test_rotate_and_radial_transform_local_composition(op):
    part = _part({"steps": [_pattern("mark", ["#+."], mode="bas_relief")]})
    # 回転・放射を水平面で評価し、どの向きでも下の床に支持させる。
    u, v = (13, 6) if op["op"] == "rotate" else (0, 0)
    part.update(host="floor", u=u, v=v, w=-1, size=[3, 1])
    result = compile_authoring_ir(_ir(ops=[{**op, "target": part}]))
    parts = result.normalized_ir.buildings[0].stories[0].parts
    assert len(parts) == 4
    assert {p.decor_rotation % 360 for p in parts} == {0, 90, 180, 270}
    for p in parts:
        assert sum(result.volume.source_id_at(pos) == p.source_id for pos in result.volume.positions()) == 2


@pytest.mark.parametrize(("spec", "size"), [
    ({"shape": "rect_frame", "tiers": 3, "max_protrusion": 3, "max_recess": 2, "symmetry": "dihedral_d4"}, (9, 9)),
    ({"shape": "horizontal_band", "tiers": 2, "period": 5, "active_offsets": [0, 2], "symmetry": "mirror_u"}, (11, 5)),
    ({"shape": "vertical_band", "tiers": 4, "max_protrusion": 2, "rhythm_mask": "#..#..#"}, (5, 9)),
    ({"shape": "panel_grid", "tiers": 1, "max_protrusion": 0, "max_recess": 1, "symmetry": "dihedral_d2"}, (9, 7)),
])
@pytest.mark.parametrize("block", [
    "stone_bricks", "stripped_oak_log", "deepslate_bricks", "waxed_cut_copper", "sandstone", "terracotta",
])
def test_regular_generation_on_unregistered_sizes_and_materials(spec, size, block):
    index = default_block_index()
    baseline = _wall(*size, block=block)
    automatic = _wall(*size, block=block)
    explicit = _wall(*size, block=block)
    roles = {"wall": block}
    steps = build_regular_decor_steps(spec, size)
    assert steps == build_regular_decor_steps(deepcopy(spec), size)
    result = place_decor_compose(automatic, FRAME, {"auto_regular": spec}, size=size, roles=roles, index=index)
    assert result.failure is None and result.changed
    assert place_decor_compose(explicit, FRAME, {"steps": steps}, roles=roles, index=index) == result
    assert _snapshot(explicit) == _snapshot(automatic)
    report = evaluate_standalone_ornament(baseline, automatic, index, frame=FRAME, sealed_support=True)
    assert report.safety_passed, report.safety_violations


def test_generated_steps_can_be_edited_by_id():
    spec = {"shape": "rect_frame", "tiers": 2, "max_protrusion": 2}
    base, edited = _wall(), _wall()
    assert place_decor_compose(base, FRAME, {"auto_regular": spec}, roles=ROLES).failure is None
    result = place_decor_compose(edited, FRAME, {"auto_regular": spec, "step_edits": {
        "tier-2-raised": {"patch": {"symbols": {"#": "secondary"}}},
    }}, roles=ROLES)
    assert result.failure is None
    assert {pos for pos, state in edited if state != base.get(pos)} == {
        FRAME.to_world(u, v, 1) for u in range(1, 6) for v in range(1, 4) if u in (1, 5) or v in (1, 3)
    }
