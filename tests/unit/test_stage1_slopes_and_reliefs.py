"""斜面と凹凸の材質、接続、閉殻の回帰検証。"""

from itertools import product
from math import radians, tan

import numpy as np
import pytest

from test_stage1_basic_shapes_sweep import (
    _build_sealed_wall_box_for_relief,
    _evaluate_basic_shape,
    _surface_top_height,
)
from worldforge.blockdata.geometry import visual_shape_for_state
from worldforge.blockdata.physical import get_default_physical_shape_registry
from worldforge.contracts.types import FACE_INDEX, OPPOSITE_FACE
from worldforge.ir import generate_depth_relief, generate_pitched_join, generate_pitched_plane
from worldforge.ir.compiler import _apply_auto_connections
from worldforge.ir.primitives import _pitched_surface_field
from worldforge.model.block import BlockState
from worldforge.model.transform import DIRECTIONS
from worldforge.model.vec import Vec3
from worldforge.storage.volume import BlockVolume


_FACES = ("north", "east", "south", "west")
_SLOPES = ((1, 3), (1, 2), (1, 1), (2, 1), (3, 1))
_ORIGIN = Vec3(0, 2, 0)
_STONE = BlockState.of("minecraft:stone_bricks")
_BACKING = BlockState.of("minecraft:deepslate_bricks")
_STAIR_ID = "minecraft:stone_brick_stairs"
_FULL_FACE_WORD = 0xFFFFFFFFFFFFFFFF


def _roof_columns(volume, placed):
    tops = {}
    for pos in placed:
        xz = pos.x, pos.z
        tops[xz] = max(tops.get(xz, 0), _surface_top_height(pos, volume.get(pos)))
    return tops


def _assert_roof_sealed(volume, tops):
    min_x = min(x for x, z in tops)
    max_x = max(x for x, z in tops)
    min_z = min(z for x, z in tops)
    max_z = max(z for x, z in tops)
    for x in range(min_x - 1, max_x + 2):
        for z in range(min_z - 1, max_z + 2):
            volume.set(Vec3(x, 0, z), _STONE)
            if (x, z) not in tops:
                nearest = (min(max(x, min_x), max_x), min(max(z, min_z), max_z))
                for y in range(1, int(tops[nearest] + 0.5)):
                    volume.set(Vec3(x, y, z), _STONE)
    report = _evaluate_basic_shape(
        volume, build_id="issue68.roof", check_envelope=True, interior_seed=Vec3(0, 1, 0),
    )
    assert report.passed, report


def _assert_backing_hidden(volume, faces):
    for pos, state in volume:
        if state != _BACKING:
            continue
        for face in faces:
            neighbor = volume.get(pos + DIRECTIONS[face])
            assert neighbor is not None, (pos, face)
            mask = visual_shape_for_state(neighbor).vis_face16[FACE_INDEX[OPPOSITE_FACE[face]]]
            assert all(int(word) == _FULL_FACE_WORD for word in mask.flat), (pos, face, neighbor)


def _assert_local_connections(local, deferred, placed, sentinel, original):
    assert local.get(sentinel) == deferred.get(sentinel) == original
    assert local.source_id_at(sentinel) == "unrelated"
    _apply_auto_connections(deferred, get_default_physical_shape_registry())
    assert all(local.get(pos) == deferred.get(pos) for pos in placed)
    before = dict(local)
    _apply_auto_connections(local, get_default_physical_shape_registry())
    assert all(local.get(pos) == before[pos] for pos in placed)


@pytest.mark.parametrize("facing", _FACES)
def test_pitched_plane_half_block_steps_and_ground_fill(facing):
    volume, explicit, filled = BlockVolume(), BlockVolume(), BlockVolume()
    args = dict(facing=facing, slope_ratio=(1, 2), block=_STONE)
    result = generate_pitched_plane(volume, _ORIGIN, 2, 7, **args)
    generate_pitched_plane(explicit, _ORIGIN, 2, 7, fill_under=False, **args)
    filled_result = generate_pitched_plane(filled, _ORIGIN, 2, 7, fill_under=True, base_y=0, **args)
    assert dict(explicit) == dict(volume)
    assert all(state.id != _STAIR_ID for _, state in volume)
    assert len(filled_result.placed_cells) > len(result.placed_cells)
    assert set(result.placed_cells) <= set(filled_result.placed_cells)

    up = DIRECTIONS[OPPOSITE_FACE[facing]]
    tops = _roof_columns(volume, result.placed_cells)
    for r in range(7):
        point = _ORIGIN + up * r
        assert tops[point.x, point.z] == 3 + r / 2
    for (x, z), height in tops.items():
        assert all(filled.get(Vec3(x, y, z)) is not None for y in range(int(height + 0.5)))
    assert all(pos.y >= _ORIGIN.y for pos, _ in volume)


@pytest.mark.parametrize("ratio", [(1, 2), tan(radians(30))])
def test_unbacked_pitched_plane_has_one_continuous_thin_layer(ratio):
    width, run = 2, 7
    field = _pitched_surface_field(
        _ORIGIN, Vec3(1, 0, 0), Vec3(0, 0, 1), width, run, ratio, "linear", 0.35, False,
    )
    slope = 0.5 if ratio == (1, 2) else ratio
    for r in (0.125, *np.arange(run) + 0.5, run - 0.125):
        mid = _ORIGIN.y + 0.75 + slope * (r - 0.5)
        points = np.array([(0.5, mid + dy, r) for dy in (-0.251, -0.249, 0.249, 0.251)])
        assert list(field.eval_signed(points) < 0) == [False, True, True, False]

    if ratio == (1, 2):
        # 後続の薄板ソルバーが使う列重心を、半ブロック中央に量子化する。
        ys = _ORIGIN.y + (np.arange(16 * 5) + 0.5) / 16
        rs = (np.arange(16) + 0.5) / 16
        halves = []
        for column in range(run):
            points = np.array([(0.5, y, column + r) for y, r in product(ys, rs)])
            inside = field.eval_signed(points) < 0
            assert inside.sum() == 16 * 8
            halves.append(round(2 * points[inside, 1].mean() - 0.5))
        assert halves == list(range(2 * _ORIGIN.y + 1, 2 * _ORIGIN.y + 1 + run))


@pytest.mark.parametrize("facing, ratio, curve", tuple(product(_FACES, _SLOPES, ("linear", "convex", "concave"))))
def test_pitched_plane_material_and_seal(facing, ratio, curve):
    volume = BlockVolume()
    result = generate_pitched_plane(
        volume, _ORIGIN, 4, 7, facing=facing, slope_ratio=ratio, curve=curve, block=_STONE,
        backing_block=_BACKING,
    )
    _assert_backing_hidden(volume, (facing,))
    if curve == "linear" and ratio in ((2, 1), (3, 1)):
        assert any(state == _BACKING for _, state in volume)
        assert any(state.id == _STAIR_ID for _, state in volume)
    _assert_roof_sealed(volume, _roof_columns(volume, result.placed_cells))


@pytest.mark.parametrize("facing,cross_facing", tuple(product(("north", "south"), ("east", "west"))))
@pytest.mark.parametrize("join_type,corner,combine", (("hip", "outer_", min), ("valley", "inner_", max)))
def test_pitched_join_corners_material_and_seal(facing, cross_facing, join_type, corner, combine):
    local, deferred = BlockVolume(), BlockVolume()
    uphill = DIRECTIONS[OPPOSITE_FACE[facing]]
    cross_uphill = DIRECTIONS[OPPOSITE_FACE[cross_facing]]
    sentinel = _ORIGIN + uphill * (4 if join_type == "hip" else 0) + Vec3(0, 3, 0)
    original = BlockState.of(_STAIR_ID, facing="north", half="bottom", shape="inner_left")
    pure = BlockVolume()
    args = dict(facing=facing, cross_facing=cross_facing, join_type=join_type, block=_STONE, backing_block=_BACKING)
    result = generate_pitched_join(pure, _ORIGIN, 6, 5, **args)
    tops = _roof_columns(pure, result.placed_cells)
    for i, j in product(range(6), range(5)):
        pos = _ORIGIN + uphill * i + cross_uphill * j
        assert tops[pos.x, pos.z] == 3 + combine(i, j)
    assert any((state.get("shape") or "").startswith(corner) for _, state in pure)
    assert any(state == _BACKING for _, state in pure)
    _assert_backing_hidden(pure, (facing, cross_facing))
    _assert_roof_sealed(pure, tops)

    for volume, connect in ((local, True), (deferred, False)):
        volume.set(sentinel, original, source_id="unrelated")
        generate_pitched_join(volume, _ORIGIN, 6, 5, auto_connect=connect, **args)
    assert local.bounds().contains(sentinel)
    _assert_local_connections(local, deferred, result.placed_cells, sentinel, original)


@pytest.mark.parametrize("facing,cross_facing", tuple(product(("north", "south"), ("east", "west"))))
@pytest.mark.parametrize("run,cross_run", ((5, 6), (6, 5)))
def test_pitched_join_hip_has_outer_corner_at_rectangular_ridge_end(facing, cross_facing, run, cross_run):
    volume = BlockVolume()
    generate_pitched_join(
        volume, _ORIGIN, run, cross_run, facing=facing, cross_facing=cross_facing,
        join_type="hip", slope_ratio=(1, 1), block=_STONE,
    )
    uphill = DIRECTIONS[OPPOSITE_FACE[facing]]
    cross_uphill = DIRECTIONS[OPPOSITE_FACE[cross_facing]]
    end = min(run, cross_run) - 1
    corner = volume.get(_ORIGIN + (uphill + cross_uphill + Vec3(0, 1, 0)) * end)
    assert corner is not None and corner.id == _STAIR_ID
    assert corner.get("shape") in ("outer_left", "outer_right")


@pytest.mark.parametrize("width,height,insets", ((4, 7, [(0, 0), (0, 1), (1, 2)]), (8, 3, [(0, 0), (1, 0), (2, 0)])))
@pytest.mark.parametrize("depth", (-3, 3))
def test_depth_relief_independent_insets(width, height, insets, depth):
    volume = BlockVolume()
    result = generate_depth_relief(
        volume, _ORIGIN, width, height, depth, insets=insets, auto_backing=False,
    )
    cells = result.placed_cells if depth > 0 else result.carved_cells
    expected = {
        _ORIGIN + Vec3(u, v, layer + 1 if depth > 0 else -layer)
        for layer, (du, dv) in enumerate(insets)
        for u in range(du, width - du)
        for v in range(dv, height - dv)
    }
    assert set(cells) == expected


@pytest.mark.parametrize("normal,depth", tuple(product(_FACES, (-2, -1, 1, 2))))
def test_depth_relief_bevel_edges_corners_seal_and_connections(normal, depth):
    square, origin, seed = _build_sealed_wall_box_for_relief(5, 5, normal=normal)
    default, _, _ = _build_sealed_wall_box_for_relief(5, 5, normal=normal)
    local, _, _ = _build_sealed_wall_box_for_relief(5, 5, normal=normal)
    deferred, _, _ = _build_sealed_wall_box_for_relief(5, 5, normal=normal)
    normal_vec = DIRECTIONS[normal]
    lateral = Vec3(normal_vec.z, 0, -normal_vec.x)
    sentinel = origin + lateral * 3 + Vec3(0, 1, 0) + normal_vec * (depth if depth < 0 else 0)
    original = BlockState.of(_STAIR_ID, facing="north", half="bottom", shape="inner_left")
    untouched = origin - lateral + Vec3(0, 1, 0) + normal_vec * (1 if depth > 0 else -3)
    for volume in (local, deferred):
        volume.set(untouched, original, source_id="unrelated")
        if depth < 0:
            # 既存の部分ブロックが彫込み背面にあれば、気密裏打ちの対象になる。
            volume.set(sentinel, original, source_id="unrelated")

    args = dict(normal=normal, block=_STONE)
    default_result = generate_depth_relief(default, origin, 5, 5, depth, **args)
    square_result = generate_depth_relief(square, origin, 5, 5, depth, edge_profile="square", **args)
    assert square_result == default_result
    assert dict(square) == dict(default)

    result = generate_depth_relief(local, origin, 5, 5, depth, edge_profile="bevel", **args)
    generate_depth_relief(deferred, origin, 5, 5, depth, edge_profile="bevel", auto_connect=False, **args)
    side = next(face for face in _FACES if DIRECTIONS[face] == lateral)
    corner_shapes = ("outer_left", "outer_right") if depth > 0 else ("inner_right", "inner_left")
    for layer in range(abs(depth)):
        w = layer + 1 if depth > 0 else -layer
        for v in (layer, 4 - layer):
            half = "bottom" if (v == 4 - layer) == (depth > 0) else "top"
            center = origin + lateral * 2 + Vec3(0, v, 0) + normal_vec * w
            state = local.get(center)
            assert state.id == _STAIR_ID and state.get("half") == half
            assert state.get("facing") == OPPOSITE_FACE[normal]
            assert square.get(center) != state
            corners = ((layer, OPPOSITE_FACE[side]), (4 - layer, side))
            for (u, wall_face), shape in zip(corners, corner_shapes):
                corner = local.get(center + lateral * (u - 2))
                assert corner.id == _STAIR_ID and corner.get("half") == half
                assert corner.get("shape") == shape
                if depth < 0:
                    geometry = visual_shape_for_state(corner)
                    assert geometry.face_pixel_count(wall_face) == 256
                    assert geometry.face_pixel_count(OPPOSITE_FACE[normal]) == 256
                    assert geometry.face_pixel_count("up" if half == "bottom" else "down") == 192

    if depth < 0:
        assert local.get(sentinel) == _STONE
        assert all(
            local.get(pos).get("shape") not in ("outer_left", "outer_right")
            for pos in result.placed_cells
        )
    _assert_local_connections(local, deferred, result.placed_cells, untouched, original)

    report = _evaluate_basic_shape(local, build_id="issue68.bevel", check_envelope=True, interior_seed=seed)
    assert report.envelope_gaps == 0 and not report.shell_breach, report


@pytest.mark.parametrize("normal", _FACES)
@pytest.mark.parametrize("width,height,inset", ((8, 3, (2, 0)), (4, 7, (0, 2))))
@pytest.mark.parametrize("depth", (-2, 2))
def test_depth_relief_bevel_has_no_groove_between_layers(normal, width, height, inset, depth):
    volume, origin, seed = _build_sealed_wall_box_for_relief(width, height, normal=normal)
    generate_depth_relief(
        volume, origin, width, height, depth, normal=normal,
        insets=[(0, 0), inset], edge_profile="bevel",
    )

    forward = DIRECTIONS[normal]
    lateral = Vec3(forward.z, 0, -forward.x)
    du, dv = inset
    for u, v in product(range(width), range(height)):
        pos = origin + lateral * u + Vec3(0, v, 0)
        in_second_layer = du <= u < width - du and dv <= v < height - dv
        on_edge = v in (0, height - 1)
        if depth > 0:
            rear = volume.get(pos + forward)
            if on_edge and not in_second_layer:
                assert rear.id == _STAIR_ID
            else:
                assert rear == _STONE
            if in_second_layer and v in (dv, height - dv - 1):
                assert volume.get(pos + forward * 2).id == _STAIR_ID
        elif on_edge:
            front = volume.get(pos)
            assert front.id == _STAIR_ID
            assert visual_shape_for_state(front).face_pixel_count(OPPOSITE_FACE[normal]) == 256
            rear = volume.get(pos - forward)
            if in_second_layer:
                assert rear.id == _STAIR_ID
            else:
                assert rear == _STONE
        elif in_second_layer and v in (dv, height - dv - 1):
            rear = volume.get(pos - forward)
            assert rear.id == _STAIR_ID
            wall_face = "down" if v == dv else "up"
            assert visual_shape_for_state(rear).face_pixel_count(wall_face) == 256
            assert volume.get(pos - forward + DIRECTIONS[wall_face]) == _STONE

    report = _evaluate_basic_shape(volume, build_id="issue77.bevel_layers", check_envelope=True, interior_seed=seed)
    assert report.envelope_gaps == 0 and not report.shell_breach, report


@pytest.mark.parametrize("normal,depth", tuple(product(_FACES, (1, 2))))
def test_depth_relief_bevel_preserves_wall_behind_full_center(normal, depth):
    volume, origin, seed = _build_sealed_wall_box_for_relief(5, 5, normal=normal)
    normal_vec = DIRECTIONS[normal]
    lateral = Vec3(normal_vec.z, 0, -normal_vec.x)
    center = origin + lateral * 2 + Vec3(0, 2, 0)
    upper_edge = center + Vec3(0, 2, 0)
    pane = BlockState.of("minecraft:glass_pane")
    volume.set(center, pane, source_id="existing.center")
    volume.set(upper_edge, pane, source_id="existing.edge")

    result = generate_depth_relief(volume, origin, 5, 5, depth, normal=normal, edge_profile="bevel")

    assert volume.get(center) == pane
    assert volume.source_id_at(center) == "existing.center"
    assert center not in result.placed_cells
    assert volume.get(center + normal_vec) == _STONE
    assert volume.get(upper_edge) == _STONE
    assert upper_edge in result.placed_cells
    assert volume.get(upper_edge + normal_vec).id == _STAIR_ID
    report = _evaluate_basic_shape(volume, build_id="issue68.bevel_backing", check_envelope=True, interior_seed=seed)
    assert report.envelope_gaps == 0 and not report.shell_breach, report
