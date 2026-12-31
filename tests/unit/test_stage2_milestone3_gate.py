"""段階2の装飾・対称配置・自動仕上げを同じ配置制約で検証する。"""

from collections import Counter
from copy import deepcopy

import pytest

from test_decoration_density import (
    ALL_BUILDING_THEMES,
    DENSITY_ANCHORS_TEST,
    _assert_geometry_materials,
    _build_theme_ir,
    _building_decor_cells,
)
from test_structural_vs_full_symmetry_pipeline import _measure_ir_size
from test_track_a1_auto_decoration import _sample_cottage_ir
from worldforge.blockdata.index import default_block_index
from worldforge.ir.compiler import compile_authoring_ir
from worldforge.ir.constraints import PlacementConstraints
from worldforge.ir.decoration import _is_full_wall_support
from worldforge.ir.palette_resolver import validate_layer_group_mixing
from worldforge.ir.schema import AUTHORING_IR_VERSION, STAGES
from worldforge.model.transform import DIRECTIONS
from worldforge.storage.volume import BlockVolume
from worldforge.verify.engine import VerificationEngine
from worldforge.verify.texturing import evaluate_texturing_quality


VERSION = "26.4.1"
STRICT = PlacementConstraints(
    survival_obtainable_only=True, survival_constructible_only=True, survival_state_only=True,
    normal_placement_only=True, respect_physics=True, use_degrading_blocks=False,
)


def _verify(result, stage, engine):
    return engine.verify(
        result.volume, build_id="milestone3", revision=1, ground_y=0,
        clearances=[(c.owner_id, c.kind, c.bounds) for c in result.clearances],
        normalized_ir=result.normalized_ir, stage=stage,
        structural_source_ids=result.structural_source_ids,
        entry_anchor=result.entry_anchor, traversal_targets=result.traversal_targets,
    ).violations


def decoration_defects(volume, positions, index):
    counts = dict(constraints=0, double_slabs=0, connections=0, unbacked_trapdoors=0, missing_roles=0)
    for pos in positions:
        state = volume.get(pos)
        attrs = volume.attributes(pos)
        neighbors = {
            face: neighbor for face, delta in DIRECTIONS.items()
            if (neighbor := volume.get(pos + delta)) is not None
        }
        counts["constraints"] += not STRICT.allows_candidate(state, index, neighbors=neighbors)
        counts["double_slabs"] += state.get("type") == "double"
        if not ((volume.source_id_at(pos) or "").endswith(".decor.wall_lantern") and state.id.endswith("_fence")):
            counts["connections"] += state.id.endswith(("_wall", "_fence", "_fence_gate", "_bars", "_pane", "_chain"))
        if state.id.endswith("_trapdoor"):
            opposite = {"north": "south", "south": "north", "east": "west", "west": "east"}
            counts["unbacked_trapdoors"] += not _is_full_wall_support(neighbors.get(opposite.get(attrs.face)), index)
        counts["missing_roles"] += not attrs.role
    return counts


def facade_parts():
    return [
        {"id": "relief", "host": "south", "type": "decor.relief_recess", "u": 2, "v": 1,
         "size": [2, 2], "props": {"mode": "shadow_groove", "block": "minecraft:stone_bricks"}},
        {"id": "cornice", "host": "south", "type": "decor.profile_sweep", "u": 2, "v": 3,
         "size": [4, 1], "roles": {"trim": "minecraft:stone_bricks"},
         "props": {"profile": [{"dv": 0, "dw": 1, "block_shape": "stairs_top", "facing_mode": "outward"}]}},
        {"id": "sculpt", "host": "south", "type": "decor.stair_sculpt", "u": 2, "v": 5, "w": 1,
         "roles": {"trim": "minecraft:stone_bricks"}, "props": {"cells": [
             {"du": 0, "dv": 0, "dw": 0, "facing": "east", "half": "top"},
             {"du": 1, "dv": 0, "dw": 0, "facing": "north", "half": "top"},
         ]}},
        {"id": "inlay", "host": "south", "type": "decor.surface_pattern", "u": 2, "v": 6, "size": [4, 2],
         "roles": {"accent": "minecraft:chiseled_stone_bricks", "secondary": "minecraft:polished_andesite"},
         "props": {"pattern": "inlay", "inlay_mask": ["##..", ".+#."]}},
    ]


def _hall(parts=(), ops=()):
    return {
        "id": "hall", "size": [39, 11], "facing": "south", "envelope": "box",
        "roles": {"wall": "minecraft:stone_bricks"},
        "stories": [{"id": "main", "height": 10, "parts": list(parts), "ops": list(ops)}],
        "roof": {"type": "none"},
    }


def _tower(parts=(), ops=()):
    return {
        "id": "towers", "origin": [0, 22], "size": [25, 13], "facing": "south", "envelope": "none",
        "stories": [{"id": "main", "height": 12, "parts": list(parts), "ops": list(ops)}],
        "roof": {"type": "none"},
    }


def compound_ir(*, expanded=False, integrated=False):
    facade = facade_parts()
    crest = {"id": "crest", "type": "decor.surface_pattern", "host": "south", "u": 5, "v": 8,
             "size": [1, 1], "roles": {"accent": "minecraft:chiseled_stone_bricks"},
             "props": {"pattern": "inlay", "inlay_mask": ["#"]}}
    shaft = {"id": "shaft", "type": "shape.cylinder_wall", "host": "floor", "u": 6, "v": 6, "w": -1,
             "props": {"outer_radius": 4, "height": 12, "thickness": 2, "block": "minecraft:stone_bricks"}}
    wrap = {"id": "wrap", "type": "decor.spiral_wrap", "host": "floor",
            "roles": {"accent": "minecraft:polished_andesite"},
            "props": {"target": "shaft", "style": "band", "total_twist_deg": 180}}
    ir = {"irVersion": AUTHORING_IR_VERSION, "style": "stone_keep"}
    if expanded:
        manual = []
        for slot in range(5):
            for part in facade:
                copy = deepcopy(part)
                copy["id"] = f"{part['id']}_{slot}"
                copy["u"] += 7 * slot
                if slot == 1 and part["id"] == "inlay":
                    copy["roles"]["accent"] = "minecraft:calcite"
                manual.append(copy)
        manual.extend([crest, {**crest, "id": "east_crest", "u": 33}])
        ir["buildings"] = [_hall(manual), _tower([
            shaft, wrap, {**shaft, "id": "east_shaft", "u": 18},
            {**wrap, "id": "east_wrap", "props": {**wrap["props"], "target": "east_shaft"}},
        ])]
        return ir

    ir["defs"] = {part["id"]: {k: v for k, v in part.items() if k != "id"} for part in facade}
    instances = [{"op": "instance", "id": name, "ref": name} for name in ir["defs"]]
    facade_ops = [{
        "op": "override", "rules": [{"slot": 1, "roles": {"accent": "minecraft:calcite"}}],
        "target": {"op": "repeat", "count": 5, "step": 7, "target": instances},
    }]
    if not integrated:
        facade_ops.append({"op": "mirror", "axis": "x", "at": 19, "keepOriginal": True, "target": crest})
    else:
        ir["decorationDensity"] = 0.45
        stamp = {"type": "decor.surface_pattern", "host": "floor", "u": 0, "v": 0, "w": -1, "size": [1, 1],
                 "roles": {"accent": "minecraft:polished_andesite"}, "props": {"pattern": "inlay", "inlay_mask": ["#"]}}
        facade_ops.extend((
            {"op": "mirror", "axis": "x", "at": 19, "keepOriginal": True, "target": [
                {**facade[2], "id": "mirror_stair", "u": 4, "v": 8},
                {**facade[3], "id": "mirror_mask", "u": 5, "v": 8},
            ]},
            {"op": "rotate", "steps": 4, "target": {**stamp, "id": "rotate_stamp", "u": 18, "v": 4}},
            {"op": "radial", "center": [19, 5], "radius": 3, "count": 4,
             "target": {**stamp, "id": "radial_stamp"}},
        ))
    ir["buildings"] = [_hall(ops=facade_ops), _tower(ops=[
        {"op": "repeat", "count": 2, "step": 12, "target": [shaft, wrap]},
    ])]
    if integrated:
        ir["buildings"][0]["size"] = [39, 39]
        facade_ops[-1]["center"] = [19, 19]
        ir["buildings"][0]["stories"][0]["parts"].append(
            {"id": "entry", "host": "south", "type": "opening.framed_door", "u": 19, "v": 0},
        )
        ir["buildings"][1]["origin"] = [0, 46]
    return ir


def parity_ir(*, automatic):
    ir = _sample_cottage_ir(density=1.0 if automatic else None)
    ir["buildings"][0]["stories"][0]["height"] = 6
    if automatic:
        return ir
    ir["buildings"][0]["stories"][0]["parts"].extend([
        {"id": "fascia", "host": "south", "type": "decor.surface_pattern", "u": 3, "v": 2, "size": [7, 1],
         "roles": {"accent": "minecraft:stripped_oak_wood[axis=x]"},
         "props": {"pattern": "inlay", "inlay_mask": ["#######"]}},
        {"id": "belt", "host": "south", "type": "decor.profile_sweep", "u": 2, "v": 3, "size": [9, 1],
         "roles": {"trim": "minecraft:oak_planks"},
         "props": {"profile": [{"dv": 0, "dw": 1, "block_shape": "stairs_top", "facing_mode": "outward"}]}},
        {"id": "groove", "host": "south", "type": "decor.relief_recess", "u": 2, "v": 1, "size": [1, 2],
         "props": {"mode": "shadow_groove", "block": "minecraft:oak_planks"}},
    ])
    return ir


def parity_metrics(result, *, automatic, index):
    volume = result.volume
    names = ("dense_band", "belt_course", "wall_trim") if automatic else ("fascia", "belt", "groove")
    counts = Counter()
    selected = []
    wall = BlockVolume()
    primary = result.normalized_ir.buildings[0].stories[0].roles["wall"]
    for pos, state in volume:
        source = volume.source_id_at(pos) or ""
        attrs = volume.attributes(pos)
        kind = source.rsplit(".", 1)[-1]
        if kind in names:
            selected.append(pos)
        if attrs.face != "south" and not (not automatic and kind in names):
            continue
        if kind in names:
            counts[kind] += 1
        if source.endswith(".walls.south") or kind == names[0]:
            wall.set(pos, state, attrs)
    quality = evaluate_texturing_quality(wall, primary_block=primary, block_index=index)
    return {
        "features": dict(counts),
        "evaluated_wall_cells": quality.evaluated_cells,
        "end_grain": len(quality.end_grain_exposed_cells),
        "grain_conflicts": quality.grain_conflict_edges,
        "material_conflicts": sum(
            not validate_layer_group_mixing((primary, state.id)).compatible for _, state in wall
        ),
        **decoration_defects(volume, selected, index),
    }


@pytest.fixture(scope="module")
def index():
    return default_block_index(VERSION)


def test_all_decoration_and_symmetry_operations_pass_each_stage(index):
    engine = VerificationEngine()
    ir = compound_ir(integrated=True)
    for stage in STAGES:
        result = compile_authoring_ir(ir, target_stage=stage, constraints=STRICT)
        assert not _verify(result, stage, engine), stage
        if stage != STAGES[-1]:
            del result
    volume = result.volume
    sources = {
        part.source_id: part.part_type
        for building in result.normalized_ir.buildings for story in building.stories for part in story.parts
        if part.part_type.startswith("decor.")
    }
    seen = {volume.source_id_at(pos) for pos, _ in volume}
    assert set(sources.values()) == {p["type"] for p in facade_parts()} | {"decor.spiral_wrap"}
    assert sources.keys() <= seen, sources.keys() - seen
    for operation, copies in (("rep", 22), ("inst", 20), ("mir", 4), ("rot", 4), ("rad", 4)):
        assert sum(f"@{operation}[" in source or f"/{operation}[" in source for source in sources) == copies
    assert _building_decor_cells(volume)
    positions = [pos for pos, _ in volume if volume.source_id_at(pos) in sources]
    positions.extend(_building_decor_cells(volume))
    defects = decoration_defects(volume, positions, index)
    assert not any(defects.values()), defects


@pytest.mark.parametrize("automatic", [False, True], ids=["explicit", "automatic"])
def test_explicit_and_automatic_wall_details_meet_the_same_quality_gate(automatic, index):
    result = compile_authoring_ir(parity_ir(automatic=automatic), constraints=STRICT)
    assert not _verify(result, STAGES[-1], VerificationEngine())
    metrics = parity_metrics(result, automatic=automatic, index=index)
    assert len(metrics.pop("features")) == 3
    assert metrics.pop("evaluated_wall_cells") > 0
    assert not any(metrics.values()), metrics


@pytest.mark.parametrize("theme", ALL_BUILDING_THEMES)
def test_density_retains_visible_base_wall_and_compatible_details(theme, index):
    engine = VerificationEngine()
    for density in DENSITY_ANCHORS_TEST:
        result = compile_authoring_ir(_build_theme_ir(theme, density), constraints=STRICT)
        errors = [v for v in _verify(result, STAGES[-1], engine) if v.severity == "error"]
        assert not errors, (theme, density, errors)
        volume = result.volume
        cells = _building_decor_cells(volume)
        retained = Counter(
            sid for pos, _ in volume if ".walls." in (sid := volume.source_id_at(pos) or "")
        )
        if density == 0:
            assert not any(".decor." in (volume.source_id_at(pos) or "") for pos, _ in volume)
            assert retained
            baseline = retained
        else:
            assert sum(retained.values()) >= 0.60 * sum(baseline.values()), (theme, density, retained)
            assert retained.keys() == baseline.keys()
        defects = decoration_defects(volume, cells, index)
        defects.pop("unbacked_trapdoors")
        assert not any(defects.values()), (theme, density, defects)
        _assert_geometry_materials(volume, result.normalized_ir.buildings[0], cells, STRICT)
        del result, volume, cells


def test_compound_facade_and_twin_towers_reduce_tokens_without_changing_blocks():
    compact, expanded = compound_ir(), compound_ir(expanded=True)
    _, compact_tokens = _measure_ir_size(compact)
    _, expanded_tokens = _measure_ir_size(expanded)
    reduction = 1 - compact_tokens / expanded_tokens
    print(f"複合ファサードと双子塔の JSON トークン数: {expanded_tokens} → {compact_tokens} ({reduction:.1%} 削減)")
    assert reduction >= 0.30
    actual = compile_authoring_ir(compact, constraints=STRICT).volume
    expected = compile_authoring_ir(expanded, constraints=STRICT).volume
    assert len(actual) == len(expected)
    assert any(state.id == "minecraft:calcite" for _, state in actual)
    assert all(expected.get(pos) == state and expected.attributes(pos) == actual.attributes(pos)
               for pos, state in actual)
