"""寸法変更による装飾の展開と、工程編集の休止・復帰を検証する。"""

from copy import deepcopy

import pytest
from jsonschema import Draft202012Validator

from worldforge.ir import build_regular_decor_steps, make_wall_frame, place_decor_compose
from worldforge.ir.schema import _load_authoring_schema
from worldforge.model.block import BlockState
from worldforge.storage.volume import BlockVolume, CellAttributes


FRAME = make_wall_frame("south", (0, 0), (0, 0), 0)
ROLES = {"wall": "stone_bricks", "trim": "stone_bricks", "accent": "bricks", "secondary": "polished_andesite"}


def _place(props, size, *, support=None):
    volume = BlockVolume()
    if support is not None:
        for v in range(size[1]):
            for u in range(size[0]):
                volume.set(FRAME.to_world(u, v, support), BlockState.of("stone_bricks"),
                           CellAttributes(role="wall"), source_id="wall")
    result = place_decor_compose(volume, FRAME, props, size=size, roles=ROLES)
    return result, volume


def _pattern(step_id, mask, **kwargs):
    return dict(id=step_id, op="surface_pattern", mask=mask, require_backing=False, **kwargs)


def _plane(volume, size, depth=0):
    return ["".join("#" if volume.get(FRAME.to_world(u, v, depth)) is not None else "."
                    for u in range(size[0])) for v in range(size[1])]


@pytest.mark.parametrize("size", [(12, 9), (13, 8), (6, 5), (5, 6), (6, 6)])
def test_box_centers_with_matching_parity(size):
    step = dict(id="panel", op="relief_recess", width=3, height=4, layers=[{"depth": 1}],
                require_backing=False, box={"inset": [1, 1, 1, 1], "parity_u": "expand", "parity_v": "shrink"})
    result, volume = _place({"steps": [step]}, size, support=0)
    assert result.failure is None
    width, height = size
    span_u, span_v = 3 + (width + 1) % 2, 4 - height % 2
    row = "." * ((width - span_u) // 2) + "#" * span_u + "." * ((width - span_u) // 2)
    pad = (height - span_v) // 2
    assert _plane(volume, size, 1) == ["." * width] * pad + [row] * span_v + ["." * width] * pad


def test_box_upper_bound_alignment_and_required_policy():
    step = dict(id="band", op="profile_sweep", width=4, height=1, profile=[{"dw": 0}],
                require_backing=False, box={"inset": [1, 0, 2, 1], "align_u": "end", "align_v": "start",
                                            "parity_u": "expand", "max_width": 4})
    result, volume = _place({"steps": [step]}, (8, 4))
    assert result.failure.code == "invalid_step"
    assert not list(volume)
    step["required"] = False
    anchor = _pattern("anchor", ["#"])
    result, volume = _place({"steps": [step, anchor]}, (8, 4), support=-1)
    assert result.failure is None
    assert len(result.changed) == 1
    step["box"]["parity_u"] = "shrink"
    result, volume = _place({"steps": [step]}, (8, 4), support=-1)
    assert result.failure is None
    assert _plane(volume, (8, 4))[0] == "...###.."


@pytest.mark.parametrize(("width", "period", "expected"), [
    (12, 2, "#.#.#..#.#.#"), (13, 2, "#.#.#.#.#.#.#"), (12, 3, ".#..#..#..#."),
    (11, 3, "..#..#..#.."),
])
def test_centered_sweep_integer_repeats(width, period, expected):
    step = dict(id="teeth", op="profile_sweep", profile=[{"dw": 0}], period=period,
                rhythm_align="center", require_backing=False)
    result, volume = _place({"steps": [step]}, (width, 1), support=-1)
    assert result.failure is None
    assert _plane(volume, (width, 1)) == [expected]


def test_nine_slice_preserves_fixed_corners_and_repeats_center():
    step = _pattern("frame", ["#.+", ".#.", "+.#"], fit="nine_slice", slice_u=[1, 1], slice_v=[1, 1])
    result, volume = _place({"steps": [step]}, (6, 5), support=-1)
    assert result.failure is None
    assert _plane(volume, (6, 5)) == ["#....#", ".####.", ".####.", ".####.", "#....#"]
    assert volume.get(FRAME.to_world(5, 0, 0)).id == "minecraft:polished_andesite"
    assert volume.get(FRAME.to_world(5, 4, 0)).id == "minecraft:bricks"
    result, _ = _place({"steps": [step]}, (1, 5))
    assert result.failure.code == "invalid_step"


def test_tile_centers_whole_repeats_on_both_axes():
    step = _pattern("tile", ["#.#", ".#."], fit="tile", align_u="center", align_v="center")
    result, volume = _place({"steps": [step]}, (10, 6), support=-1)
    assert result.failure is None
    assert _plane(volume, (10, 6)) == ["..#.##.#..", "...#..#..."] * 3


@pytest.mark.parametrize(("corners", "corner_facing", "count"), [
    ("horizontal", "south", 14), ("vertical", "west", 14), ("omit", None, 10),
])
def test_rim_uses_box_and_corner_ownership(corners, corner_facing, count):
    rim = {"dw": 1, "bottom": {"role": "accent", "block": "brick_stairs", "facing": "south"},
           "left": {"role": "secondary", "block": "stone_brick_stairs", "facing": "west"},
           "corners": corners}
    step = dict(id="rim", op="stair_sculpt", box={"inset": 1}, rim=rim, require_backing=False)
    result, volume = _place({"steps": [step]}, (7, 6), support=0)
    assert result.failure is None
    assert len(result.changed) == count
    corner = FRAME.to_world(1, 1, 1)
    state = volume.get(corner)
    assert (None if state is None else dict(state.properties)["facing"]) == corner_facing
    assert all(volume.get(pos).id.endswith("_stairs") for pos in result.changed)
    edited = {"steps": [step], "step_edits": {"rim": {"patch": {"rim": {"dw": 2}}}}}
    result, volume = _place(edited, (7, 6), support=1)
    assert result.failure is None
    assert corner not in result.changed
    state = volume.get(FRAME.to_world(1, 1, 2))
    assert state.id == "minecraft:stone_brick_stairs"
    assert dict(state.properties)["facing"] == "north"


def _geometry(radius="$radius"):
    return dict(id="curve", op="local_geometry", require_backing=False,
                geometry={"type": "sphere", "center": ["$center", 2.5, 0.5], "radius": radius})


def test_params_resolve_in_dependency_order_and_variants_override_them():
    step = _geometry()
    step["size_variants"] = [{"when": {"max_size": [6, None]}, "patch": {"params": {"radius": {"add": 1}}}}]
    params = {"radius": {"h": 1, "max": "$limit", "parity": "match_w"},
              "center": {"w": 0.5}, "limit": {"add": 3}}
    for size, radius in [((13, 8), 3), ((12, 9), 2), ((6, 5), 1)]:
        result, volume = _place({"params": params, "steps": [step]}, size, support=-1)
        literal = _geometry(radius)
        literal["geometry"]["center"][0] = size[0] / 2
        expected, baseline = _place({"steps": [literal]}, size, support=-1)
        assert result.failure is expected.failure is None
        assert dict(volume) == dict(baseline)


@pytest.mark.parametrize("params", [
    {"radius": {"min": "$limit"}, "limit": {"max": "$radius"}},
    {"radius": {"min": "$missing"}},
    {"radius": {"min": 3, "max": 1}},
    {"radius": {"min": 2, "max": 2, "parity": "odd"}},
    {"radius": {"add": float("nan")}},
    {"radius": {"w": 1e308}},
    {"radius": {"add": -1}},
    {},
])
def test_invalid_params_leave_volume_unchanged(params):
    result, volume = _place({"params": {"center": {"add": 3}, **params}, "steps": [_geometry()]}, (6, 5))
    assert result.failure.code == "invalid_step"
    assert not result.changed
    assert not list(volume)


@pytest.mark.parametrize(("shape", "sizes"), [
    ("rect_frame", [(13, 9), (6, 6), (5, 6)]),
    ("horizontal_band", [(5, 9), (6, 6), (6, 5)]),
    ("vertical_band", [(13, 5), (6, 5), (5, 6)]),
])
def test_regular_min_core_reduces_tiers_and_depth(shape, sizes):
    spec = {"shape": shape, "tiers": 3, "max_protrusion": 3, "min_core": 2}
    for size, depths in zip(sizes, ([3, 2, 1], [2, 1], [1])):
        steps = build_regular_decor_steps(spec, size)
        assert [step["id"] for step in steps] == [f"tier-{i + 1}-raised" for i in range(len(depths))]
        assert [step["depth"] for step in steps] == depths
        width, height = size
        inset_u = len(depths) if shape != "horizontal_band" else 0
        inset_v = len(depths) if shape != "vertical_band" else 0
        assert min(width - 2 * inset_u, height - 2 * inset_v) >= 2
        assert all(step["mask"][v][u] == "." for step in steps
                   for v in range(inset_v, height - inset_v) for u in range(inset_u, width - inset_u))


def test_regular_centered_rhythm_uses_same_phase_as_sweep():
    spec = {"shape": "horizontal_band", "tiers": 1, "period": 2, "rhythm_align": "center"}
    steps = {step["id"]: step for step in build_regular_decor_steps(spec, (12, 5))}
    assert steps["tier-1-raised"]["mask"][0] == "#.#.#..#.#.#"
    assert steps["tier-1-raised"]["mask"][-1] == "#.#.#..#.#.#"


@pytest.mark.parametrize("regular", [False, True])
def test_step_edits_sleep_and_restore_on_both_even_and_odd_sizes(regular):
    if regular:
        props = {"auto_regular": {"shape": "rect_frame", "tiers": 3, "min_core": 2, "max_protrusion": 3}}
        step_id = "tier-3-raised"
    else:
        step_id = "inner"
        props = {"steps": [_pattern("anchor", ["#"], mode="bas_relief"),
                           _pattern(step_id, ["#"], u0=2, v0=2, mode="bas_relief",
                                    when={"min_size": [10, 8]})]}
    edited = {**props, "step_edits": {step_id: {"patch": {"symbols": {"#": "secondary"}}}}}
    original = deepcopy(edited)
    snapshots = []
    for size, active in [((13, 9), True), ((5, 5), False), ((12, 8), True), ((13, 9), True)]:
        result, volume = _place(edited, size, support=0)
        baseline, plain = _place(props, size, support=0)
        assert result.failure is baseline.failure is None
        snapshot = {pos: (state, volume.attributes(pos), volume.source_id_at(pos)) for pos, state in volume}
        plain_snapshot = {pos: (state, plain.attributes(pos), plain.source_id_at(pos)) for pos, state in plain}
        assert (snapshot != plain_snapshot) is active
        snapshots.append(snapshot)
    assert snapshots[0] == snapshots[-1]
    assert edited == original


def test_size_variant_runs_after_edit_and_only_first_match_applies():
    step = _pattern("frame", ["##"], mode="bas_relief", depth=3, size_variants=[
        {"when": {"max_size": [5, None]}, "patch": {"depth": 1, "mask": ["#"]}},
        {"when": {"max_size": [7, None]}, "patch": {"depth": 2}},
    ])
    props = {"steps": [step], "step_edits": {"frame": {"patch": {"depth": 4}}}}
    for width, depth, count in [(5, 1, 1), (6, 2, 2), (8, 4, 2)]:
        result, volume = _place(props, (width, 3), support=0)
        assert result.failure is None
        assert len(result.changed) == depth * count
        assert volume.get(FRAME.to_world(0, 0, depth)) is not None


@pytest.mark.parametrize("props", [
    {"min_size": [7, 4], "steps": [_pattern("mark", ["#"])]},
    {"steps": [_pattern("mark", ["#"], when={"min_size": [None, 7]})]},
    {"auto_regular": {"shape": "rect_frame", "min_core": 5}},
    {"steps": [_pattern("mark", ["#"], box={"inset": 3}, required=False)]},
])
def test_size_too_small_is_atomic(props):
    result, volume = _place(props, (5, 5))
    assert (result.failure.step_id, result.failure.local_uvw, result.failure.code) == (
        "decor.compose", None, "size_too_small")
    assert not result.changed
    assert not list(volume)


@pytest.mark.parametrize("props", [
    {"steps": [_pattern("mark", ["#"], when={"min_size": [None, 7]})]},
    {"auto_regular": {"shape": "rect_frame", "tiers": 3, "min_core": 2}},
])
def test_unknown_step_precedes_dimension_filter(props):
    props["step_edits"] = {"tier-3-inlay": {"patch": {"depth": 2}}}
    result, _ = _place(props, (5, 5))
    assert result.failure.code == "unknown_step"
    assert result.failure.step_id == "tier-3-inlay"


def test_schema_keeps_parameter_references_local_to_geometry_numbers():
    schema = _load_authoring_schema()
    Draft202012Validator.check_schema(schema)
    validator = Draft202012Validator({"$defs": schema["$defs"], "$ref": "#/$defs/BasicDecorCompose"})
    geometry = {"type": "transform", "translation": ["$offset", 0, 0],
                "child": {"type": "sphere", "center": [0, 0, 0], "radius": "$radius", "role": "$role"}}
    step = {**_geometry(), "geometry": geometry}
    assert validator.is_valid({"steps": [step]})
    strict = validator.evolve(schema={"$defs": schema["$defs"], "$ref": "#/$defs/GeometryNode"})
    assert not strict.is_valid(geometry)
    geometry["translation"][0] = 1
    geometry["child"]["radius"] = 1
    assert strict.is_valid(geometry)
    assert not validator.is_valid({"steps": [{**step, "geometry": {**geometry, "type": "$type"}}]})
    assert not validator.is_valid({"steps": [_pattern("tile", ["#"], fit="nine_slice")]})
    assert not validator.is_valid({"steps": [{"id": "rim", "op": "stair_sculpt", "rim": {"dw": 0}, "cells": [
        {"du": 0, "dv": 0, "dw": 0, "kind": "stairs"},
    ]}]})
