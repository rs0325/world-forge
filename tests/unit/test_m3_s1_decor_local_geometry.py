"""装飾合成で連続場とブロック単位の工程を組み合わせる。"""

import itertools
import subprocess
import sys

import pytest

from worldforge.blockdata.index import default_block_index
from worldforge.ir import AUTHORING_IR_VERSION, compile_authoring_ir, make_wall_frame, place_decor_compose
from worldforge.ir.normalizer import make_horizontal_frame
from worldforge.ir.symmetry_ops import transform_local_frame
from worldforge.model.block import BlockState
from worldforge.model.transform import Transform
from worldforge.model.vec import Vec3
from worldforge.storage.volume import BlockVolume, CellAttributes
from worldforge.verify import evaluate_standalone_ornament


FRAME = make_wall_frame("south", (12, 21), (13, 13), 8)
ROLES = {"wall": "stone_bricks", "trim": "stone_bricks", "accent": "bricks"}


def _wall(frame=FRAME, block="stone_bricks", thickness=3):
    volume = BlockVolume()
    for u, v, w in itertools.product(range(-3, 9), range(-3, 9), range(1 - thickness, 1)):
        volume.set(frame.to_world(u, v, w), BlockState.of(block), CellAttributes(role="wall"), source_id="wall")
    return volume


def _snapshot(volume):
    return {pos: (state, volume.attributes(pos), volume.source_id_at(pos)) for pos, state in volume}


def _box(minimum, maximum, **props):
    return {"type": "box", "minimum": list(minimum), "maximum": list(maximum), **props}


def _geometry(node, step_id="geometry", **props):
    return {"id": step_id, "op": "local_geometry", "geometry": node, **props}


def _state_boxes(state, uvw):
    return [
        _box([cell + edge / 16 for cell, edge in zip(uvw, box[:3], strict=True)],
             [cell + edge / 16 for cell, edge in zip(uvw, box[3:], strict=True)])
        for box in default_block_index().visual_shape(state).vis_boxes16
    ]


def _place(volume, *steps, frame=FRAME, roles=ROLES):
    return place_decor_compose(volume, frame, {"steps": list(steps)}, roles=roles)


def _assert_safe(before, after, frame=FRAME):
    report = evaluate_standalone_ornament(before, after, default_block_index(), frame=frame, sealed_support=True)
    assert report.safety_passed, report.safety_violations


@pytest.mark.parametrize("node", [
    {"type": "loft", "start": [3.5, 0, 1], "end": [3.5, 4, 1],
     "interpolation": "cubic", "keyframes": [
         {"t": 0, "profile": {"type": "circle", "radius": 0.65}},
         {"t": 0.5, "profile": {"type": "circle", "radius": 0.9}},
         {"t": 1, "profile": {"type": "circle", "radius": 2.0}}]},
    {"type": "revolved", "center": [3.5, 0, 1], "y_min": 0, "y_max": 4, "radii": [0.65, 0.8, 1.2, 2]},
])
@pytest.mark.parametrize("wall", ["stone_bricks", "stripped_oak_log", "deepslate_bricks"])
def test_flared_capital_on_representative_hosts(node, wall):
    before, volume = _wall(block=wall), _wall(block=wall)
    shape = {"type": "intersection", "children": [node, _box((0, 0, 0), (7, 4, 4))]}
    result = _place(volume, _geometry(shape), roles={"wall": wall})
    assert result.failure is None, result.failure
    widths = [
        sum(volume.get(FRAME.to_world(u, v, 1)) not in (None, BlockState.of("air")) for u in range(8))
        for v in range(4)
    ]
    assert 0 < widths[0] < widths[-1]
    _assert_safe(before, volume)


@pytest.mark.parametrize("node", [
    {"type": "arch", "width": 7, "height": 3.5, "depth": 1.5, "thickness": 1.15},
    {"type": "curve_sweep", "path": {"type": "polyline", "fillet_radius": 0.45,
      "points": [[-3, 0, 0], [-2.35, 1.8, 0], [0, 4.25, 0], [2.35, 1.8, 0], [3, 0, 0]]},
     "profile": {"type": "circle", "radius": 0.8}},
    {"type": "curve_sweep", "path": {"type": "spline", "spline": "cubic_bezier",
      "points": [[-3, 0.25, 0], [-3, 5.2, 0], [2.5, 5.7, 0], [3, 1.5, 0]]},
     "profile": {"type": "circle", "radius": 0.8}},
], ids=["semicircular", "pointed", "asymmetric"])
def test_arch_frames_keep_the_opening(node):
    before, volume = _wall(), _wall()
    shifted = {"type": "transform", "child": node,
               "translation": [3.5, 1.25 if node["type"] == "arch" else 0, 1.35]}
    result = _place(volume, _geometry(shifted))
    assert result.failure is None, result.failure
    assert volume.get(FRAME.to_world(3, 0, 1)) is None
    assert any(volume.get(FRAME.to_world(u, 1, 1)) is not None for u in range(7))
    assert sum(volume.source_id_at(pos) == "decor.compose" for pos in result.changed) >= 6
    _assert_safe(before, volume)


def test_layered_sculpt_preserves_solver_states_and_material_roles():
    before, volume = _wall(), _wall()
    state = _box((0, 0.5, 1), (1, 1, 2))
    bottom = _box((1, 0, 1), (2, 0.5, 2), role="accent")
    step = _geometry({"type": "union", "children": [state, bottom]}, allow_stairs=False,
                     allow_trapdoors=False)
    recess = {"id": "recess", "op": "relief_recess", "u0": 2, "width": 1, "height": 1,
              "layers": [{"depth": -2}], "merge_mode": "carve"}
    sculpt = {"id": "sculpt", "op": "stair_sculpt", "lock_stairs": True, "cells": [
        {"du": 3, "dv": 0, "dw": 1, "kind": "stairs", "facing": "north", "half": "bottom"},
        {"du": 4, "dv": 0, "dw": 1, "kind": "stairs", "facing": "north", "half": "top"},
    ]}
    result = _place(volume, step, recess, sculpt)
    assert result.failure is None, result.failure
    top_pos, bottom_pos = FRAME.to_world(0, 0, 1), FRAME.to_world(1, 0, 1)
    assert volume.get(top_pos) == BlockState.of("stone_brick_slab", type="top", waterlogged="false")
    assert volume.get(bottom_pos) == BlockState.of("brick_slab", type="bottom", waterlogged="false")
    assert volume.attributes(top_pos).role == "trim"
    assert volume.attributes(bottom_pos).role == "accent"
    assert volume.get(FRAME.to_world(2, 0, -1)) == BlockState.of("air")
    assert result.locked_stair_positions == {FRAME.to_world(3, 0, 1), FRAME.to_world(4, 0, 1)}
    _assert_safe(before, volume)


@pytest.mark.parametrize("opened", ["true", "false"])
def test_trapdoor_keeps_open_half_and_facing(opened, monkeypatch):
    from worldforge.ir.shape_solver import VoxelShapeSolver

    chosen = {}
    solve = VoxelShapeSolver.solve

    def record_solve(self, *args, write_cell, **kwargs):
        def record(pos, state, attrs):
            chosen[pos] = state
            write_cell(pos, state, attrs)

        return solve(self, *args, write_cell=record, **kwargs)

    monkeypatch.setattr(VoxelShapeSolver, "solve", record_solve)
    volume = _wall()
    volume.set(FRAME.to_world(0, -1, 1), BlockState.of("stone_bricks"))
    state = BlockState.of("spruce_trapdoor", facing="south", half="bottom", open=opened,
                          powered="false", waterlogged="false")
    node, = _state_boxes(state, (0, 0, 1))
    step = _geometry(node, allow_slabs=False, allow_stairs=False)
    result = _place(volume, step, roles={**ROLES, "trim": "spruce_trapdoor"})
    assert result.failure is None, result.failure
    pos = FRAME.to_world(0, 0, 1)
    actual = volume.get(pos)
    assert actual == chosen[pos]
    assert actual.id == state.id
    for name in ("open", "powered", "waterlogged"):
        assert actual.get(name) == state.get(name)
    if opened == "true":
        assert actual.get("facing") == "south"
        assert actual.get("half") in ("bottom", "top")
    else:
        assert actual.get("half") == "bottom"


def test_geometry_preserves_a_real_corner_stair():
    volume = _wall()
    first = BlockState.of("stone_brick_stairs", facing="east", half="bottom", shape="outer_left")
    second = BlockState.of("stone_brick_stairs", facing="north", half="bottom", shape="straight")
    boxes = [*_state_boxes(first, (0, 0, 1)), *_state_boxes(second, (1, 0, 1))]
    step = _geometry({"type": "union", "children": boxes}, lock_stairs=True,
                     allow_slabs=False, allow_trapdoors=False)
    result = _place(volume, step)
    assert result.failure is None, result.failure
    for u, expected in enumerate((first, second)):
        pos = FRAME.to_world(u, 0, 1)
        assert pos in result.locked_stair_positions
        assert volume.get(pos) == expected.with_property("waterlogged", "false")


@pytest.mark.parametrize(("block", "option", "expected"), [
    ("stone_bricks", "allow_walls", "low"),
    ("oak_planks", "allow_fences", "true"),
])
def test_connectors_link_to_later_discrete_cells(block, option, expected):
    volume = _wall()
    volume.set(FRAME.to_world(0, -1, 1), BlockState.of("stone_bricks"))
    if option == "allow_walls":
        state = BlockState.of("stone_brick_wall", north="low", up="true")
    else:
        state = BlockState.of("oak_fence", north="true")
    node = {"type": "union", "children": _state_boxes(state, (0, 0, 1))}
    connector = _geometry(node, allow_slabs=False, allow_trapdoors=False, allow_stairs=False, **{option: True})
    inlay = {"id": "neighbor", "op": "surface_pattern", "u0": 1, "mode": "bas_relief", "mask": ["#"]}
    result = _place(volume, connector, inlay, roles={**ROLES, "trim": block})
    assert result.failure is None, result.failure
    assert volume.get(FRAME.to_world(0, 0, 1)).id == state.id
    assert volume.get(FRAME.to_world(0, 0, 1)).get("east") == expected


@pytest.mark.parametrize("locked", [False, True])
def test_later_stair_relinks_only_unlocked_geometry(locked):
    volume = _wall()
    before = _snapshot(volume)
    state = BlockState.of("stone_brick_stairs", facing="east", half="bottom", shape="straight")
    boxes = _state_boxes(state, (0, 0, 1))
    first = _geometry({"type": "union", "children": boxes}, lock_stairs=locked,
                      allow_slabs=False, allow_trapdoors=False)
    second = {"id": "sculpt", "op": "stair_sculpt", "cells": [
        {"du": 1, "dv": 0, "dw": 1, "kind": "stairs", "facing": "north", "half": "bottom"},
    ]}
    result = _place(volume, first, second)
    if locked:
        assert (result.failure.step_id, result.failure.local_uvw, result.failure.code) == (
            "geometry", (0, 0, 1), "stair_connection_mismatch")
        assert result.failure.detail and _snapshot(volume) == before
    else:
        assert result.failure is None, result.failure
        assert volume.get(FRAME.to_world(0, 0, 1)).get("shape") == "outer_left"


@pytest.mark.parametrize("host", ["north", "south", "east", "west", "floor", "ceiling"])
def test_cell_centers_and_world_orientation(host):
    args = (host, (12, 21), (13, 13), 8)
    frame = make_wall_frame(*args) if host not in ("floor", "ceiling") else make_horizontal_frame(host, "south", *args[1:])
    volume = _wall(frame)
    asymmetric = _box((0, 1, 1), (2, 2, 2))
    translated = _geometry(asymmetric, u0=2, v0=1, allow_stairs=False, allow_slabs=False, allow_trapdoors=False)
    result = _place(volume, translated, frame=frame)
    assert result.failure is None, result.failure
    assert set(result.changed) == {frame.to_world(u, 2, 1) for u in (2, 3)}


@pytest.mark.parametrize(("host", "slab_type"), [("floor", "bottom"), ("ceiling", "top")])
def test_horizontal_frame_maps_fractional_depth_to_slab_half(host, slab_type):
    frame = make_horizontal_frame(host, "north", (12, 21), (13, 13), 8)
    volume = _wall(frame)
    step = _geometry(_box((0, 0, 1), (1, 1, 1.5)), allow_stairs=False, allow_trapdoors=False)
    result = _place(volume, step, frame=frame)
    assert result.failure is None, result.failure
    assert volume.get(frame.to_world(0, 0, 1)).get("type") == slab_type


@pytest.mark.parametrize("transform", [Transform.mirror("x", 12), Transform.rotation(90, Vec3(12, 8, 33))])
def test_mirror_and_rotation_keep_stair_facing(transform):
    stairs = _geometry({"type": "union", "children": [
        _box((0, 0, 1), (1, 0.5, 2)), _box((0, 0.5, 1), (1, 1, 1.5)),
    ]}, allow_trapdoors=False, allow_slabs=False, lock_stairs=True)
    base = _wall()
    base_result = _place(base, stairs)
    assert base_result.failure is None, base_result.failure
    pos = FRAME.to_world(0, 0, 1)
    state = base.get(pos)
    assert state.id == "minecraft:stone_brick_stairs"
    frame = transform_local_frame(FRAME, transform)
    volume = _wall(frame)
    result = _place(volume, stairs, frame=frame)
    assert result.failure is None, result.failure
    assert result.locked_stair_positions == {frame.to_world(0, 0, 1)}
    assert volume.get(frame.to_world(0, 0, 1)) == transform.apply_state(state)


@pytest.mark.parametrize(("merge", "required", "failure"), [
    ("error", True, "step_conflict"),
    ("replace", True, None),
    ("preserve_existing", False, None),
    ("preserve_existing", True, "required_step_lost"),
    ("carve", True, None),
])
def test_merge_with_discrete_step_and_atomic_diagnostics(merge, required, failure):
    volume = _wall()
    before = _snapshot(volume)
    discrete = {"id": "inlay", "op": "surface_pattern", "mask": ["#"], "required": False}
    shape = _geometry(_box((0, 0, 0), (1, 1, 1)), merge_mode=merge, required=required)
    result = _place(volume, discrete, shape)
    if failure is not None:
        assert (result.failure.step_id, result.failure.local_uvw, result.failure.code) == (
            "geometry", (0, 0, 0), failure)
        assert result.failure.detail and not result.changed
        assert _snapshot(volume) == before
    else:
        assert result.failure is None, result.failure
        expected = {"replace": "stone_bricks", "preserve_existing": "bricks", "carve": "air"}
        assert volume.get(FRAME.to_world(0, 0, 0)) == BlockState.of(expected[merge])


def test_geometry_carve_rolls_back_if_backing_is_breached():
    volume = _wall(thickness=1)
    before = _snapshot(volume)
    shape = _geometry(_box((0, 0, 0), (1, 1, 1)), merge_mode="carve")
    result = _place(volume, shape)
    assert (result.failure.step_id, result.failure.local_uvw, result.failure.code) == (
        "geometry", (0, 0, -1), "backing_breached")
    assert result.failure.detail and _snapshot(volume) == before


def test_carve_only_keeps_the_uncut_half_of_the_host():
    before, volume = _wall(), _wall()
    step = _geometry(_box((0, 0.5, 0), (1, 1, 1)), carve_only=True, merge_mode="replace",
                     allow_stairs=False, allow_trapdoors=False)
    result = _place(volume, step)
    assert result.failure is None, result.failure
    pos = FRAME.to_world(0, 0, 0)
    assert volume.get(pos) == BlockState.of("stone_brick_slab", type="bottom", waterlogged="false")
    assert volume.attributes(pos).role == "wall"
    _assert_safe(before, volume)


@pytest.mark.parametrize("operation", [
    {"op": "mirror", "axis": "u", "at": 8, "keepOriginal": True},
    {"op": "rotate", "steps": 4, "center": [10, 6]},
    {"op": "repeat", "direction": "u", "count": 3, "step": 4},
    {"op": "radial", "count": 4, "radius": 3, "center": [10, 6], "direction": "outward"},
], ids=["mirror", "rotate", "repeat", "radial"])
def test_compiler_expands_geometry_symmetry(operation):
    part = {"id": "panel", "type": "decor.compose", "host": "floor", "u": 13, "v": 6, "w": -1,
            "props": {"steps": [_geometry(_box((0, 0, 1), (2, 1, 2)))]}}
    if operation["op"] == "repeat":
        part["u"] = 1
    if operation["op"] == "radial":
        part.update(u=0, v=0)
    spec = {"irVersion": AUTHORING_IR_VERSION, "buildings": [{
        "id": "hall", "size": [21, 13], "envelope": "box", "facing": "south", "roles": ROLES,
        "stories": [{"id": "main", "height": 8, "ops": [{**operation, "target": part}]}],
        "roof": {"type": "none"},
    }]}
    compiled = compile_authoring_ir(spec)
    parts = compiled.normalized_ir.buildings[0].stories[0].parts
    assert len(parts) == operation.get("count", operation.get("steps", 2))
    for part in parts:
        assert sum(compiled.volume.source_id_at(pos) == part.source_id for pos in compiled.volume.positions()) == 2


@pytest.mark.parametrize("order", tuple(itertools.permutations(("verify", "ir", "mcp"))))
def test_entry_points_can_be_imported_in_any_order(order):
    imports = "\n".join(f"import worldforge.{name}" for name in order)
    subprocess.run([sys.executable, "-c", imports], check=True, capture_output=True, text=True)
