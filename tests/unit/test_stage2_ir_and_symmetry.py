"""基本装飾の Authoring IR 統合、対称展開、保存・Undo の検証。"""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
from typing import Any

import pytest
from jsonschema import Draft202012Validator
from test_structural_vs_full_symmetry_pipeline import _measure_ir_size

from worldforge.blockdata.index import default_block_index
from worldforge.bridge import LiveFusionWorkflow, SimulatedMinecraftBridge, UndoJournal
from worldforge.ir.compiler import compile_authoring_ir, patch_part
from worldforge.ir.constraints import PlacementConstraints
from worldforge.ir.normalizer import normalize_authoring_ir
from worldforge.ir.schema import AUTHORING_IR_VERSION, load_parts_catalog
from worldforge.model.block import BlockState
from worldforge.model.errors import WorldForgeError
from worldforge.model.transform import DIRECTIONS, Transform
from worldforge.model.vec import Vec3
from worldforge.storage.state_store import BuildState, StateStore


def _facade_parts() -> list[dict[str, Any]]:
    return [
        {
            "id": "relief", "host": "south", "type": "decor.relief_recess", "u": 2, "v": 0, "size": [2, 2],
            "props": {"depth": 1, "block": "minecraft:polished_andesite"},
        },
        {
            "id": "cornice", "host": "south", "type": "decor.profile_sweep", "u": 2, "v": 2, "size": [3, 1],
            "roles": {"trim": "minecraft:stone_bricks"},
            "props": {"profile": [{"dv": 0, "dw": 1, "block_shape": "stairs_top", "facing_mode": "along"}]},
        },
        {
            "id": "sculpt", "host": "south", "type": "decor.stair_sculpt", "u": 2, "v": 3, "w": 1,
            "roles": {"trim": "minecraft:stone_bricks"},
            "props": {"cells": [
                {"du": 0, "dv": 0, "dw": 0, "shape": "outer_left", "facing": "east"},
                {"du": 2, "dv": 0, "dw": 0, "shape": "inner_right", "facing": "north"},
                {
                    "du": 3, "dv": 0, "dw": 0, "kind": "trapdoor", "facing": "east", "open": True,
                    "block": "minecraft:spruce_trapdoor",
                },
            ]},
        },
        {
            "id": "inlay", "host": "south", "type": "decor.surface_pattern", "u": 2, "v": 4, "size": [5, 2],
            "roles": {"accent": "minecraft:chiseled_stone_bricks", "secondary": "minecraft:polished_andesite"},
            "props": {"pattern": "inlay", "inlay_mask": ["#..", ".+#"]},
        },
    ]


def _ir(*, parts=(), ops=(), defs=None, width=19, envelope="none") -> dict[str, Any]:
    return {
        "irVersion": AUTHORING_IR_VERSION,
        "defs": defs or {},
        "buildings": [{
            "id": "hall", "size": [width, 9], "envelope": envelope, "facing": "south",
            "stories": [{"id": "main", "height": 8, "parts": list(parts), "ops": list(ops)}],
            "roof": {"type": "none"},
        }],
    }


def _mirror(target, *, axis="u", at="center", keep=False) -> dict[str, Any]:
    return {"op": "mirror", "axis": axis, "at": at, "keepOriginal": keep, "target": target}


def _transformed(volume, transform: Transform) -> dict[Vec3, BlockState]:
    return {transform.apply(pos): transform.apply_state(state) for pos, state in volume}


def test_catalog_and_schema_validate_parts_and_templates() -> None:
    path = Path(__file__).resolve().parents[2] / "data" / "schemas" / "authoring_ir.schema.json"
    validator = Draft202012Validator(json.loads(path.read_text(encoding="utf-8")))
    validator.check_schema(validator.schema)
    for part in _facade_parts():
        assert part["type"] in load_parts_catalog()["parts"]
        validator.validate(_ir(parts=[part], defs={"sample": part}))
        part["props"]["unknown_field"] = 1
        for authoring in (_ir(parts=[part]), _ir(defs={"sample": part})):
            assert not validator.is_valid(authoring)
        with pytest.raises(WorldForgeError, match="unknown_field"):
            normalize_authoring_ir(_ir(parts=[part]))


@pytest.mark.parametrize(("host", "axis", "at"), [
    ("south", "u", "center"), ("east", "u", "center"),
    ("north", "z", 4), ("west", "x", 9),
])
def test_mirror_matches_direct_volume_transform_and_double_mirror(host, axis, at) -> None:
    parts = _facade_parts()
    for part in parts:
        part["host"] = host
    base = compile_authoring_ir(_ir(parts=parts), target_stage="openings_trims")
    mirrored = compile_authoring_ir(_ir(ops=[_mirror(parts, axis=axis, at=at)]), target_stage="openings_trims")
    again = _mirror(_mirror(parts, axis=axis, at=at), axis=axis, at=at)
    restored = compile_authoring_ir(_ir(ops=[again]), target_stage="openings_trims")

    states = [state for _, state in base.volume]
    assert {"outer_left", "inner_right"} <= {state.get("shape") for state in states}
    assert any(state.id == "minecraft:spruce_trapdoor" and state.get("open") == "true" for state in states)
    assert sum(state.id == "minecraft:chiseled_stone_bricks" for state in states) == 3
    if axis == "u":
        axis, at = ("x", 9) if host == "south" else ("z", 4)
    transform = Transform.mirror(axis, at)
    assert dict(mirrored.volume) == _transformed(base.volume, transform)
    assert dict(restored.volume) == dict(base.volume)
    assert all(not part.mirrored for part in restored.normalized_ir.buildings[0].stories[0].parts)


@pytest.mark.parametrize("host", ["south", "floor", "ceiling"])
def test_rotate_radial_and_clearance_transform(host) -> None:
    part = {
        "id": "stamp", "host": host, "type": "decor.stair_sculpt",
        "props": {"cells": [
            {"du": 1, "dv": 0, "dw": 0, "shape": "outer_right", "facing": "east"},
            {"du": 0, "dv": 1, "dw": 1, "kind": "slab"},
        ]},
    }
    base = compile_authoring_ir(_ir(parts=[part])).volume
    center = Vec3(9, 0, 4)
    rotation = {"op": "rotate", "steps": 4, "target": part}
    rotated = compile_authoring_ir(_ir(ops=[rotation]))
    expected = {}
    for angle in (0, 90, 180, 270):
        expected.update(_transformed(base, Transform.rotation(angle, center)))
    assert dict(rotated.volume) == expected
    assert dict(compile_authoring_ir(rotated.normalized_ir.to_dict()).volume) == expected

    reflected = compile_authoring_ir(_ir(ops=[_mirror(part, axis="z", at=4)])).volume
    assert dict(reflected) == _transformed(base, Transform.mirror("z", 4))

    origin = Vec3(18 if host == "ceiling" else 0, 0, 8)
    # 予約はワールド座標で指定し、放射配置後も同じ局所セルを保護する。
    if host == "south":
        part["clearances"] = [{"kind": "reserved", "bounds": [[1, 1, 8], [1, 1, 8]]}]
        base = compile_authoring_ir(_ir(parts=[part])).volume
        assert Vec3(1, 1, 8) not in base
    radial = {"op": "radial", "center": [20, 20], "radius": 6, "count": 4, "target": part}
    placed = compile_authoring_ir(_ir(ops=[radial]))
    expected = {}
    moves = ((26, 20), (20, 26), (14, 20), (20, 14))
    for angle, (x, z) in zip((270, 0, 90, 180), moves, strict=True):
        transform = (
            Transform.translation(-origin).then(Transform.rotation(angle, Vec3(0, 0, 0)))
            .then(Transform.translation(Vec3(x, 0, z)))
        )
        expected.update(_transformed(base, transform))
    if host == "south":
        assert len(placed.clearances) == 4
        assert all(res.bounds.min not in placed.volume for res in placed.clearances)
    assert dict(placed.volume) == expected


def test_strict_placement_and_clearances_through_catalog_dispatch() -> None:
    parts = _facade_parts()
    parts[0]["props"]["mode"] = "shadow_groove"
    parts[2]["props"]["cells"][-1] = {"du": 3, "dv": 0, "dw": 0, "kind": "slab"}
    parts[-1]["props"]["align"] = "center"
    protected = Vec3(2, 4, 9)
    parts[0]["clearances"] = [{"kind": "reserved", "bounds": [list(protected), list(protected)]}]
    constraints = PlacementConstraints(
        survival_obtainable_only=True, survival_constructible_only=True, survival_state_only=True,
        normal_placement_only=True, respect_physics=True, use_degrading_blocks=False,
    )
    result = compile_authoring_ir(_ir(parts=parts, envelope="box"), constraints=constraints)
    index = default_block_index()
    assert result.volume.get(protected) is None
    assert result.clearances[0].bounds.min == protected
    ids = {part.source_id for part in result.normalized_ir.buildings[0].stories[0].parts}
    seen = set()
    for pos, state in result.volume:
        source = result.volume.source_id_at(pos)
        if source not in ids:
            continue
        seen.add(source)
        neighbors = {
            face: neighbor for face, delta in DIRECTIONS.items()
            if (neighbor := result.volume.get(pos + delta)) is not None
        }
        assert constraints.allows_candidate(state, index, neighbors=neighbors)
        assert state.get("type") != "double"
        assert not state.id.endswith(("_wall", "_fence", "_bars", "_trapdoor"))
    assert seen == ids


def test_repeated_facade_matches_explicit_ir_and_reduces_tokens() -> None:
    parts = _facade_parts()
    defs = {part["id"]: {k: v for k, v in part.items() if k != "id"} for part in parts}
    instances = [{"op": "instance", "id": name, "ref": name} for name in defs]
    for count, goal in ((4, 0.30), (12, 0.45)):
        repeat = {
            "op": "repeat", "direction": "u", "count": count, "step": 7, "target": instances,
        }
        ops = {
            "op": "override", "rules": [{"slot": 1, "roles": {"accent": "minecraft:calcite"}}],
            "target": {
                "op": "variation",
                "rules": [{"modulo": {"divisor": 2, "remainder": 0}, "roles": {"trim": "minecraft:sandstone"}}],
                "target": repeat,
            },
        }
        authored = _ir(defs=defs, ops=[ops], width=count * 7 + 3)
        manual_parts = []
        for slot in range(count):
            for part in parts:
                child = deepcopy(part)
                child["id"] += f"_{slot}"
                child["u"] += slot * 7
                roles = child.setdefault("roles", {})
                if slot % 2 == 0:
                    roles["trim"] = "minecraft:sandstone"
                if slot == 1:
                    roles["accent"] = "minecraft:calcite"
                manual_parts.append(child)
        explicit = _ir(parts=manual_parts, width=count * 7 + 3)
        actual = compile_authoring_ir(authored)
        expected = compile_authoring_ir(explicit)
        assert len(actual.normalized_ir.buildings[0].stories[0].parts) == count * len(parts)
        assert dict(actual.volume) == dict(expected.volume)
        assert any(state.id == "minecraft:calcite" for _, state in actual.volume)
        assert any(state.id == "minecraft:sandstone_stairs" for _, state in actual.volume)
        assert len(authored["defs"]) == len(parts)
        _, compact = _measure_ir_size(authored)
        _, expanded = _measure_ir_size(explicit)
        reduction = 1 - compact / expanded
        print(f"{count} 反復の JSON トークン数: {expanded} → {compact} ({reduction:.1%} 削減)")
        assert reduction >= goal


def test_variation_and_override_merge_decoration_props_per_slot() -> None:
    inlay = _facade_parts()[-1]
    ops = {
        "op": "override",
        "rules": [{"slot": 1, "props": {"inlay_mask": ["+#"]}}],
        "target": {
            "op": "variation",
            "rules": [{"slot": 1, "props": {"relief_w": 1}}],
            "target": {
                "op": "repeat", "count": 2, "step": 7,
                "target": {"op": "instance", "ref": "motif"},
            },
        },
    }
    authored = _ir(ops=[ops], defs={"motif": inlay})
    actual = compile_authoring_ir(authored)
    expected_part = {**inlay, "id": "second", "u": 9, "props": {
        **inlay["props"], "relief_w": 1, "inlay_mask": ["+#"],
    }}
    expected = compile_authoring_ir(_ir(parts=[inlay, expected_part]))
    assert dict(actual.volume) == dict(expected.volume)
    ops["rules"][0]["props"]["inlay_mask"] = ["++", "#"]
    with pytest.raises(WorldForgeError, match="inlay_mask"):
        normalize_authoring_ir(authored)


def test_full_pipeline_keeps_decoration_symmetry_until_shader() -> None:
    ir = _ir(ops=[_mirror(_facade_parts(), keep=True)], envelope="box")
    ir["roles"] = {"wall": "minecraft:stone_bricks"}
    mirror = Transform.mirror("x", 9)
    stage3 = compile_authoring_ir(ir, target_stage="openings_trims").volume
    assert dict(stage3) == _transformed(stage3, mirror)
    assert dict(compile_authoring_ir(ir).volume) == dict(stage3)

    ir["materialShader"] = {
        "name": "wall_mix", "seed": 42,
        "noise": {"wavelength": 6.0, "octaves": 2},
        "rules": [{
            "name": "stone_mix", "target_roles": ["wall"], "target_blocks": ["minecraft:stone_bricks"],
            "base_layers": [["minecraft:stone_bricks", 0.4], ["minecraft:cobblestone", 0.6]],
        }],
    }
    stage4 = compile_authoring_ir(ir).volume
    assert dict(compile_authoring_ir(ir, target_stage="openings_trims").volume) == dict(stage3)
    assert set(stage4.positions()) == set(stage3.positions())
    assert dict(stage4) != _transformed(stage4, mirror)


def test_normalized_state_patch_and_journal_undo(tmp_path: Path) -> None:
    part = _facade_parts()[-1]
    authoring = _ir(ops=[_mirror({"op": "instance", "id": "stamp", "ref": "motif"}, keep=True)], defs={"motif": part})
    result = compile_authoring_ir(authoring)
    store = StateStore(tmp_path / "state", lock_dir=tmp_path / "locks")
    store.save(BuildState(build_id="hall", revision=1, ir=result.normalized_ir.to_dict()), expected_revision=0)
    loaded = store.load("hall", expected_revision=1)
    assert loaded is not None
    restored = compile_authoring_ir(loaded.ir)
    assert dict(restored.volume) == dict(result.volume)
    assert restored.normalized_ir == result.normalized_ir

    source_id = next(part.source_id for part in restored.normalized_ir.buildings[0].stories[0].parts if part.mirrored)
    replacement = patch_part(restored.normalized_ir, source_id, {
        "type": "decor.relief_recess", "props": {"depth": 1, "block": "minecraft:calcite"},
    })
    replaced = compile_authoring_ir(replacement)
    assert any(
        state.id == "minecraft:calcite" and replaced.volume.source_id_at(pos) == source_id
        for pos, state in replaced.volume
    )
    patched = patch_part(restored.normalized_ir, source_id, {"roles": {"accent": "minecraft:calcite"}})
    after = compile_authoring_ir(patched)
    positions = {pos for pos, state in after.volume if state.id == "minecraft:calcite"}
    assert positions
    for pos, state in restored.volume:
        assert after.volume.source_id_at(pos) == restored.volume.source_id_at(pos)
        if pos in positions:
            assert after.volume.source_id_at(pos) == source_id
        else:
            assert after.volume.get(pos) == state

    bridge = SimulatedMinecraftBridge()
    journal = UndoJournal(tmp_path / "undo.sqlite")
    try:
        workflow = LiveFusionWorkflow(bridge, journal, state_root=tmp_path / "state", build_id="hall")
        workflow.service.state_store = store
        session = workflow.session
        assert session.apply_volume(restored.volume).status == "applied"
        change = session.apply_volume(after.volume)
        assert change.status == "applied"
        assert all(bridge.get_block(pos) == after.volume.get(pos) for pos in positions)
        store.save(BuildState(build_id="hall", revision=2, ir=patched.to_dict()), expected_revision=1)
        workflow._tx_context[change.tx_id] = ("patch", "hall_fusion", "hall", loaded)
        assert workflow.safe_undo(change.tx_id).status == "undone"
        assert all(bridge.get_block(pos) == state for pos, state in restored.volume)
        undone = store.load("hall", expected_revision=3)
        assert undone is not None
        recompiled = compile_authoring_ir(undone.ir)
        assert dict(recompiled.volume) == dict(restored.volume)
        assert all(recompiled.volume.source_id_at(pos) == restored.volume.source_id_at(pos) for pos, _ in restored.volume)
    finally:
        journal.close()
