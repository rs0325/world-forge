"""基本形状の Authoring IR からブロック配置までを検証する。"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator

from worldforge.ir.auto_state import AutoStateLinker
from worldforge.ir.compiler import compile_authoring_ir, patch_part
from worldforge.ir.normalizer import normalize_authoring_ir
from worldforge.ir.schema import load_parts_catalog
from worldforge.model.block import BlockState
from worldforge.model.errors import WorldForgeError
from worldforge.model.transform import Transform
from worldforge.model.vec import Vec3


_SHAPES = {
    "arch": {
        "span": 7, "height": 5, "thickness": 2, "arch_type": "pointed",
        "smooth_intrados": True, "smooth_extrados": True,
    },
    "cylinder_wall": {
        "outer_radius": 4, "height": 3,
        "openings": [
            {"y_start": 0, "y_end": 0, "direction": "east", "width": 2},
            {"y_start": 1, "y_end": 1, "angle_deg": 40},
            {"y_start": 2, "y_end": 2, "cells": [[0, -4], [4, 0]]},
        ],
    },
    "disc_floor": {"radius": 4, "cutouts": [{"origin": [1, -2], "size": [2, 3]}]},
    "revolved_shell": {"radii": [5, 3, 2, 0], "cap_bottom": True},
    "pitched_plane": {"width": 3, "run": 5, "slope_ratio": [2, 3], "fill_under": True, "base_y": -1},
    "pitched_join": {"run": 4, "cross_run": 6, "slope_ratio": [2, 3], "joinType": "hip"},
    "depth_relief": {"width": 5, "height": 4, "depth": 2, "insets": [[0, 0], [1, 1]], "edgeProfile": "bevel"},
    "profile_extrusion": {
        "path": [[0, 0, 0], [4, 0, 0], [4, 0, 4], [0, 0, 4]],
        "closedLoop": True,
        "section": [
            {"s": -1, "v": 0, "block": "minecraft:oak_log[axis=x]"},
            {"s": 0, "v": 1, "block": "minecraft:oak_stairs[facing=north,half=bottom]"},
            {"s": 1, "v": 2, "block": "minecraft:oak_door[facing=north,half=lower,hinge=left]"},
            {"s": 1, "v": 3, "block": "minecraft:oak_door[facing=north,half=upper,hinge=left]"},
        ],
    },
}


def _ir(*, parts=(), ops=(), defs=None, **fields):
    return {
        "irVersion": "worldforge.authoring.v1",
        "defs": defs or {},
        "buildings": [{
            "id": "hall", "facing": "south", "size": [15, 15],
            "stories": [{"id": "ground", "height": 7, "parts": list(parts), "ops": list(ops)}],
        }],
        **fields,
    }


def _part(kind, **fields):
    return {"id": kind, "type": f"shape.{kind}", "host": "floor", "props": _SHAPES[kind], **fields}


def _cells(result, sid):
    return {pos: state for pos, state in result.volume if result.volume.source_id_at(pos) == sid}


@pytest.mark.parametrize("kind", _SHAPES)
def test_catalog_shape_compiles_in_its_stage(kind):
    part = _part(kind, u=7, v=7, w=20)
    ir = json.loads(json.dumps(_ir(parts=[part])))
    spec = load_parts_catalog()["parts"][part["type"]]
    result = compile_authoring_ir(ir, target_stage=spec["stage"])
    sid = f"hall.ground.{kind}"
    cells = _cells(result, sid)
    assert cells
    assert all(
        (attr := result.volume.attributes(pos)).element == "basic_shape" and attr.role == spec["role"]
        for pos, state in cells.items() if state.id != "minecraft:air"
    )
    assert not _cells(compile_authoring_ir(ir, target_stage="site_anchor"), sid)


@pytest.mark.parametrize("kind", [*_SHAPES, "valley"])
@pytest.mark.parametrize("op", ["mirror", "rotate"])
def test_shape_cells_and_block_states_are_equivariant(kind, op):
    fields = {"props": {**_SHAPES["pitched_join"], "joinType": "valley"}} if kind == "valley" else {}
    target = _part("pitched_join" if kind == "valley" else kind, position=[7, 24, 9], w=2, **fields)
    if op == "mirror":
        node = {"op": "mirror", "axis": "x", "at": 23, "keepOriginal": True, "target": target}
        transforms = [Transform.identity(), Transform.mirror("x", 23)]
    else:
        node = {"op": "rotate", "steps": 4, "center": [27, 29], "target": target}
        transforms = [Transform.rotation(angle, Vec3(27, 0, 29)) for angle in range(0, 360, 90)]

    result = compile_authoring_ir(_ir(ops=[node]))
    parts = result.normalized_ir.buildings[0].stories[0].parts
    assert len(parts) == len(transforms)
    reference = _cells(result, parts[0].source_id)
    assert reference
    for part, tf in zip(parts, transforms, strict=True):
        assert _cells(result, part.source_id) == {
            tf.apply(pos): tf.apply_state(state) for pos, state in reference.items()
        }


def test_radial_repeat_and_instance_preserve_nested_geometry():
    target = _part("profile_extrusion", w=21)
    node = {
        "op": "radial", "center": [40, 40], "radius": 18, "count": 4, "startAngleDeg": 90,
        "target": {
            "op": "repeat", "count": 2, "direction": [0, 1, 0], "step": 7,
            "target": {"op": "instance", "ref": "section", "id": "sweep"},
        },
    }
    result = compile_authoring_ir(_ir(ops=[node], defs={"section": target}))
    parts = result.normalized_ir.buildings[0].stories[0].parts
    assert len(parts) == 8
    assert all(part.explicit_instance for part in parts)
    assert len({part.source_id for part in parts}) == 8
    reference = _cells(result, parts[0].source_id)
    for i, part in enumerate(parts):
        quadrant, step = divmod(i, 2)
        tf = Transform.rotation(quadrant * 90, Vec3(40, 0, 40)).then(
            Transform.translation(Vec3(0, 7 * step, 0))
        )
        assert _cells(result, part.source_id) == {
            tf.apply(pos): tf.apply_state(state) for pos, state in reference.items()
        }


def test_roof_host_and_building_ops_reach_shape_dispatch():
    ir = _ir()
    building = ir["buildings"][0]
    building["roof"] = {
        "type": "gable", "axis": "x",
        "parts": [_part("disc_floor", u=4, v=3, w=20)],
    }
    building["ops"] = [{
        "op": "mirror", "axis": "u", "at": "center",
        "target": _part("depth_relief", host="ceiling", u=2, v=3, w=-20),
    }]
    result = compile_authoring_ir(ir)
    roof_part = result.normalized_ir.buildings[0].roof.parts[0]
    shape = result.normalized_ir.buildings[0].stories[0].parts[0]
    assert _cells(result, roof_part.source_id)
    assert min(pos.y for pos in _cells(result, shape.source_id)) == 26


def test_structural_roof_clearance_is_preserved_and_guards_relief():
    reserved = Vec3(4, 30, 14)
    disc = _part("disc_floor", host="south", u=4, v=23, props={"radius": 2})
    disc["clearances"] = [{"kind": "access", "bounds": [reserved.to_list(), reserved.to_list()]}]
    relief = _part("depth_relief", host="south", u=4, v=23, w=-1, props={
        "width": 2, "height": 1, "depth": 1, "block": "minecraft:stone_bricks",
    })
    ir = _ir()
    ir["buildings"][0]["roof"] = {"type": "gable", "axis": "x", "parts": [disc, relief]}
    early = compile_authoring_ir(ir, target_stage="structural_frame")
    final = compile_authoring_ir(ir)
    disc_id = "hall.roof.disc_floor"
    assert [(c.owner_id, c.kind) for c in early.clearances] == [(disc_id, "access")]
    assert final.clearances.count(early.clearances[0]) == 1
    assert final.volume.source_id_at(reserved) == disc_id
    assert final.volume.source_id_at(reserved + Vec3(1, 0, 0)) == "hall.roof.depth_relief"


def test_nested_diagonal_rotations_match_single_quarter_turn():
    part = _part("disc_floor", position=[4, 30, 6], props={
        "radius": 4, "cutouts": [{"origin": [2, 0], "size": [1, 1]}],
    })

    def rotate(steps, target):
        return {"op": "rotate", "center": [8, 10], "steps": steps, "target": target}

    nested = normalize_authoring_ir(_ir(ops=[rotate(8, rotate(8, part))]))
    single = normalize_authoring_ir(_ir(ops=[rotate(4, part)]))
    twice = next(p for p in nested.buildings[0].stories[0].parts if p.source_id.endswith("@rot[1]/rot[1]"))
    once = next(p for p in single.buildings[0].stories[0].parts if p.source_id.endswith("@rot[1]"))
    assert (twice.u, twice.v, twice.w) == (once.u, once.v, once.w)
    assert twice.props["cutouts"] == once.props["cutouts"] == [{"origin": [0, 2], "size": [1, 1]}]


@pytest.mark.parametrize("host", ["floor", "ceiling", "south"])
def test_roof_shape_ops_preserve_world_position(host):
    ir = _ir(defs={"disc": _part("disc_floor", host=host, props={"radius": 1})})
    ir["buildings"][0]["roof"] = {"type": "gable", "axis": "x", "ops": [
        {"op": "instance", "id": "disc", "ref": "disc", "position": [4, 30, 4]},
    ]}
    result = compile_authoring_ir(ir)
    part, = result.normalized_ir.buildings[0].roof.parts
    assert set(_cells(result, part.source_id)) == {
        Vec3(4, 30, 4), Vec3(3, 30, 4), Vec3(5, 30, 4), Vec3(4, 30, 3), Vec3(4, 30, 5),
    }


@pytest.mark.parametrize("field", ["u", "v", "w"])
@pytest.mark.parametrize("value", [1.5, True, "bad"])
def test_shape_local_coordinates_require_integers(field, value):
    part = _part("disc_floor", **{field: value})
    with pytest.raises(WorldForgeError, match=rf"\b{field}\b"):
        normalize_authoring_ir(_ir(parts=[part]))
    with pytest.raises(WorldForgeError, match=rf"\b{field}\b"):
        normalize_authoring_ir(_ir(ops=[{"op": "mirror", "axis": "x", "at": 8, "target": part}]))
    valid = normalize_authoring_ir(_ir(parts=[_part("disc_floor")]))
    with pytest.raises(WorldForgeError, match=rf"\b{field}\b"):
        patch_part(valid, "hall.ground.disc_floor", {field: value})
    stored = valid.to_dict()
    stored["buildings"][0]["stories"][0]["parts"][0][field] = value
    with pytest.raises(WorldForgeError, match=rf"\b{field}\b"):
        normalize_authoring_ir(stored)


@pytest.mark.parametrize("position", [[1.5, 30, 4], [4, True, 4], [4, 30, "bad"], [4, 30]])
def test_shape_op_position_requires_three_integers(position):
    with pytest.raises(WorldForgeError, match="position"):
        normalize_authoring_ir(_ir(ops=[{
            "op": "mirror", "axis": "x", "at": 8, "target": _part("disc_floor", position=position),
        }]))


def test_repeat_uses_the_floor_v_axis():
    result = compile_authoring_ir(_ir(ops=[{
        "op": "repeat", "count": 2, "direction": "v", "step": 5,
        "target": _part("disc_floor", u=4, v=4, w=20, props={"radius": 1}),
    }]))
    first, second = result.normalized_ir.buildings[0].stories[0].parts
    assert (first.v, second.v) == (4, 9)
    assert _cells(result, second.source_id) == {
        pos + Vec3(0, 0, -5): state for pos, state in _cells(result, first.source_id).items()
    }


def test_diagonal_radial_preserves_cylinder_opening_angles():
    wall = _part("cylinder_wall", w=20)
    result = compile_authoring_ir(_ir(ops=[{
        "op": "radial", "center": [25, 25], "radius": 14, "count": 4, "startAngleDeg": 45,
        "target": wall,
    }]))
    first = result.normalized_ir.buildings[0].stories[0].parts[0]
    a, b, _ = first.props["openings"]
    assert a["angle_deg"] == 315 and "direction" not in a
    assert b["angle_deg"] == 355
    assert _cells(result, first.source_id)[Vec3(37, 21, 33)].id == "minecraft:air"


def test_auto_connections_run_once_across_shape_boundaries(monkeypatch):
    apply = AutoStateLinker.apply
    calls = []

    def count(self, volume, **kwargs):
        calls.append(kwargs)
        return apply(self, volume, **kwargs)

    monkeypatch.setattr(AutoStateLinker, "apply", count)
    props = {"radius": 1, "block": "minecraft:oak_fence"}
    result = compile_authoring_ir(_ir(parts=[
        _part("disc_floor", u=4, v=7, w=20, props=props),
        _part("disc_floor", id="neighbor", u=7, v=7, w=20, props=props),
    ]), target_stage="structural_frame")
    assert len(calls) == 1
    west, east = Vec3(5, 21, 7), Vec3(6, 21, 7)
    assert result.volume.get(west).get("east") == "true"
    assert result.volume.get(east).get("west") == "true"
    assert result.volume.source_id_at(east) == "hall.ground.neighbor"


def test_palette_shader_protects_six_faces_and_explicit_axis():
    auto = _part("disc_floor", u=5, v=7, w=20, props={"radius": 2})
    explicit = _part(
        "disc_floor", id="explicit", u=11, v=7, w=20,
        props={"radius": 2, "block": "minecraft:oak_log[axis=y]"},
    )
    ir = _ir(parts=[auto, explicit], palette={
        "theme": "classical", "weathering": 0, "maxVariations": 0, "floor": {"fixedBlock": "minecraft:oak_log"},
    })
    pre = compile_authoring_ir(ir, target_stage="structural_frame")
    post = compile_authoring_ir(ir)
    auto_sid = "hall.ground.disc_floor"
    before, after = _cells(pre, auto_sid), _cells(post, auto_sid)
    assert set(before) == set(after)
    assert {state.id for state in before.values()} == {"minecraft:oak_log"}
    assert any(state.id == "minecraft:oak_wood" for state in after.values())
    assert any(state.id == "minecraft:oak_log" and state.get("axis") in ("x", "z") for state in after.values())
    assert all(post.volume.attributes(pos).axis_auto and post.volume.attributes(pos).face == "up" for pos in after)
    explicit_cells = _cells(post, "hall.ground.explicit")
    assert len(explicit_cells) == 13
    assert all(
        state == BlockState.parse("minecraft:oak_log[axis=y]") and not post.volume.attributes(pos).axis_auto
        for pos, state in explicit_cells.items()
    )


def test_shader_mixes_basic_shape_materials_by_seed():
    floor = _part("disc_floor", u=7, v=7, w=20, props={"radius": 8, "block": "minecraft:stone_bricks"})
    shader = {
        "seed": 123,
        "rules": [{
            "target_roles": ["floor"],
            "base_layers": [["minecraft:stone_bricks", 0.5], ["minecraft:cracked_stone_bricks", 0.5]],
        }],
    }
    sid = "hall.ground.disc_floor"
    ir = _ir(parts=[floor], materialShader=shader)
    first = _cells(compile_authoring_ir(ir), sid)
    assert {s.id for s in first.values()} == {"minecraft:stone_bricks", "minecraft:cracked_stone_bricks"}
    assert first == _cells(compile_authoring_ir(ir), sid)
    second = _cells(compile_authoring_ir(_ir(parts=[floor], materialShader={**shader, "seed": 124})), sid)
    assert set(first) == set(second)
    assert first != second


@pytest.mark.parametrize("depth", [3, -3])
def test_depth_relief_protects_openings_and_patch_replaces_only_one_shape(depth):
    arch = _part("arch", host="south", u=2, props={"span": 5, "height": 4, "thickness": 2})
    door = {"id": "door", "host": "south", "type": "opening.framed_door", "u": 10, "size": [3, 4]}
    window = {"id": "window", "host": "north", "type": "opening.shuttered_window", "u": 4, "v": 1}
    w = -2 if depth > 0 else 1
    south = _part("depth_relief", host="south", u=1, w=w, props={"width": 13, "height": 5, "depth": depth})
    north = _part("depth_relief", id="north_relief", host="north", u=2, w=w, props=south["props"])
    ir = _ir(parts=[south, north, arch, door, window])
    baseline = compile_authoring_ir(ir, target_stage="openings_trims")
    result = compile_authoring_ir(ir)
    positions = {pos for compiled in (baseline, result) for pos, _ in compiled.volume}
    for id_ in ("arch", "door", "window"):
        bounds = [c.bounds for c in baseline.clearances if c.owner_id == f"hall.ground.{id_}"]
        assert bounds
        for pos in positions:
            if any(box.contains(pos) for box in bounds):
                assert result.volume.get(pos) == baseline.volume.get(pos)
                assert result.volume.source_id_at(pos) == baseline.volume.source_id_at(pos)
    relief_sid = "hall.ground.depth_relief"
    assert _cells(result, relief_sid)
    assert any(n.code == "RELIEF_CLEARANCE_PROTECTED" for n in result.notices)
    updated = patch_part(result.normalized_ir.to_dict(), relief_sid, {
        "type": "shape.disc_floor", "host": "floor", "w": 20, "props": {"radius": 2},
    })
    recompiled = compile_authoring_ir(updated)
    assert len(_cells(recompiled, relief_sid)) == 13
    assert _cells(recompiled, "hall.ground.north_relief") == _cells(result, "hall.ground.north_relief")
    assert recompiled.clearances == result.clearances
    with pytest.raises(WorldForgeError, match="radius"):
        patch_part(updated, relief_sid, {"props": {"radius": 0}})


@pytest.mark.parametrize(("kind", "changes", "field"), [
    ("arch", {"arch_type": "unknown"}, "arch_type"),
    ("arch", {"spring_height": 9}, "spring_height"),
    ("cylinder_wall", {"openings": [{"y_start": 2, "y_end": 0, "angle_deg": 0}]}, "openings"),
    ("cylinder_wall", {"openings": [{"y_start": 0, "y_end": 0, "direction": "up"}]}, "openings"),
    ("disc_floor", {"cutouts": [{"origin": [1, 2], "size": [2, 0]}]}, "cutouts"),
    ("revolved_shell", {"radii": [4, -1]}, "radii"),
    ("revolved_shell", {"radii": []}, "radii"),
    ("revolved_shell", {"height": 4}, "height"),
    ("pitched_plane", {"run": 0}, "run"),
    ("pitched_plane", {"slope_ratio": [4, 1]}, "slope_ratio"),
    ("pitched_join", {"joinType": "ridge"}, "joinType"),
    ("pitched_join", {"cross_facing": "north"}, "cross_facing"),
    ("depth_relief", {"insets": [[0, 0], [3, 0]]}, "insets"),
    ("depth_relief", {"edgeProfile": "round"}, "edgeProfile"),
    ("profile_extrusion", {"path": [[0, 0, 0], [1, 0, 1]]}, "path"),
    ("profile_extrusion", {"path": [[0, 0, 0], [2, 0, 0], [2, 0, 2]]}, "path"),
    ("profile_extrusion", {"section": [[0, 1]]}, "section"),
])
@pytest.mark.parametrize("via_op", [False, True])
def test_invalid_props_are_rejected_in_normalization(kind, changes, field, via_op):
    part = _part(kind, props={**_SHAPES[kind], **changes})
    ir = _ir(ops=[{"op": "mirror", "axis": "x", "at": 20, "target": part}]) if via_op else _ir(parts=[part])
    with pytest.raises(WorldForgeError, match=field):
        normalize_authoring_ir(ir)


def test_schema_validates_direct_and_nested_shapes():
    path = Path(__file__).resolve().parents[2] / "data" / "schemas" / "authoring_ir.schema.json"
    validator = Draft202012Validator(json.loads(path.read_text(encoding="utf-8")))
    parts = [_part(kind) for kind in _SHAPES]
    validator.validate(_ir(parts=parts, ops=[{"op": "mirror", "target": parts}]))
    bad = _part("arch", props={"arch_type": "unknown"})
    assert not validator.is_valid(_ir(parts=[bad]))
    assert not validator.is_valid(_ir(ops=[{"op": "mirror", "target": bad}]))
    with pytest.raises(WorldForgeError, match="size"):
        normalize_authoring_ir(_ir(parts=[_part("arch", size=[0, 2])]))
