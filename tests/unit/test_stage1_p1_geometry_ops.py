"""P1 幾何演算の距離、施工、形状忠実度を検証する。"""

from __future__ import annotations

import json
import math
from itertools import product
from pathlib import Path

import numpy as np
import pytest
from jsonschema import Draft202012Validator

from test_stage1_csg_and_loft import _box, _cells, _ir, _part
from worldforge.ir.compiler import compile_authoring_ir
from worldforge.ir.constraints import PlacementConstraints
from worldforge.ir.geometry_field import (
    BoxField,
    ChamferUnionField,
    CurveSweepField,
    LoftField,
    OffsetShellField,
    Polygon2DOffsetField,
    SmoothUnionField,
    SphereField,
    TransformField,
    TransformedField,
    UnionField,
    build_geometry_field,
)
from worldforge.ir.normalizer import make_horizontal_frame
from worldforge.ir.schema import NormalizedIR
from worldforge.ir.shape_solver import VoxelShapeSolver
from worldforge.model.errors import WorldForgeError
from worldforge.model.transform import Transform
from worldforge.model.vec import Vec3
from worldforge.storage.volume import BlockVolume
from worldforge.verify.engine import VerificationEngine
from worldforge.verify.shape_metrics import evaluate_shape_fidelity


def test_polygon_offset_shrinks_hole_and_splits_concave_outline():
    outer = [(-6, -6), (6, -6), (6, 6), (-6, 6)]
    hole = [(-1, -1), (1, -1), (1, 1), (-1, 1)]
    samples = np.array([(0, 0, 0), (0.75, 0, 0), (5.75, 0, 0), (6.25, 0, 0)])
    for offset, expected in [
        (0.5, [0.5, -0.25, -0.75, -0.25]),
        (1.25, [-0.25, -1, -1.5, -1]),
        (-0.5, [1.5, 0.75, 0.25, 0.75]),
    ]:
        field = Polygon2DOffsetField(outer, 8, offset=offset, holes=[hole[::-1]])
        np.testing.assert_allclose(field.eval_signed(samples), expected)

    island = [(-5, -2), (-2, -2), (-2, -0.5), (2, -0.5), (2, -2), (5, -2),
              (5, 2), (2, 2), (2, 0.5), (-2, 0.5), (-2, 2), (-5, 2)]
    field = Polygon2DOffsetField(island, 3, offset=-0.6, axis="x")
    np.testing.assert_allclose(
        field.eval_signed(np.array([(0, -3.5, 0), (0, 0, 0), (0, 3.5, 0), (2, 3.5, 0)])),
        [-0.9, 0.1, -0.9, 0.5],
    )
    with pytest.raises(WorldForgeError, match="消滅"):
        Polygon2DOffsetField(outer, 4, holes=[hole], offset=-3)


def test_offset_shell_preserves_cavity_and_transforms_normals():
    child = BoxField((0, 0, 0), (8, 7, 6))
    shell = OffsetShellField(child, 1.5)
    assert shell.is_closed_shell
    points = np.array([(4, 3, 3), (4, 3, 1), (4, 3, 2)])
    np.testing.assert_allclose(shell.eval_signed(points), [1.5, -0.5, 0.5])
    moved = TransformField(shell, axis=(0, 1, 0), angle_deg=30, pivot=(4, 0, 3), translation=(1, 0, 0))
    c, s = math.cos(math.pi / 6), math.sin(math.pi / 6)
    rotation = np.array([(c, 0, s), (0, 1, 0), (-s, 0, c)])
    origin = np.array((4, 0, 3))
    expected = (points + (1, 0, 0) - origin) @ rotation.T + origin
    np.testing.assert_allclose(moved.eval_signed(expected), shell.eval_signed(points))
    np.testing.assert_allclose(moved.eval_normal(expected[1:]), shell.eval_normal(points[1:]) @ rotation.T)
    corners = (np.array(list(product((0, 8), (0, 7), (0, 6)))) + (1, 0, 0) - origin) @ rotation.T + origin
    np.testing.assert_allclose(moved.extent, [corners.min(axis=0), corners.max(axis=0)], atol=1e-12)
    assert moved.lipschitz_bound == 1
    seeds = np.array(moved.protected_interior_points())
    assert np.all(moved.eval_interior_cavity(seeds) < 0)
    volume = BlockVolume()
    VoxelShapeSolver().solve(moved, volume, "minecraft:stone_bricks", source_id="shell")
    report = VerificationEngine().verify(volume, build_id="shell", revision=1, ground_y=0)
    assert report.violations == ()
    assert not OffsetShellField(child, 3).is_closed_shell


def test_shell_adaptive_search_finds_off_center_air():
    narrow = BoxField((-20, 0, 0), (20, 0.6, 0.6))
    wide = BoxField((2.1, 0, 0), (4.1, 2, 2))
    shell = OffsetShellField(UnionField(narrow, wide), 0.9)
    seed, = shell.protected_interior_points()
    assert 3 < seed[0] < 3.2
    assert shell.eval_interior_cavity(np.array([seed]))[0] < 0


@pytest.mark.parametrize(("first", "second"), [
    (BoxField((0, 0, 0), (10, 10, 10)), BoxField((40, 3, 3), (44, 7, 7))),
    (SphereField((0, 0, 0), 2), SphereField((3.5, 3.5, 0), 2)),
], ids=["distant_boxes", "overlapping_bounds"])
def test_shell_protects_each_disconnected_cavity(first, second):
    shell = OffsetShellField(UnionField(first, second), 1)
    seeds = np.array(shell.protected_interior_points())
    assert shell.is_closed_shell and len(seeds) == 2
    assert np.all(shell.eval_interior_cavity(seeds) < 0)
    assert np.count_nonzero(first.eval_signed(seeds) < -1) == 1
    assert np.count_nonzero(second.eval_signed(seeds) < -1) == 1


def test_sloped_loft_shell_measures_thickness_along_world_normal():
    loft = LoftField((0, 0, 0), (0, 10, 0), [
        {"t": 0, "profile": {"type": "circle", "radius": 2}},
        {"t": 1, "profile": {"type": "circle", "radius": 12}},
    ])
    # 同じ断面を保ったまま半径だけを補間する 45° の側面。
    surface = np.array([7, 5, 0])
    normal = np.array([1, -1, 0]) / math.sqrt(2)
    points = surface - np.array([0.8, 1, 1.2])[:, None] * normal
    np.testing.assert_allclose(loft.eval_signed(points), -np.array([0.8, 1, 1.2]) * math.sqrt(2))
    shell = OffsetShellField(loft, 1)
    np.testing.assert_allclose(shell.eval_signed(points), [-0.2, 0, 0.2], atol=1e-8)
    assert shell.is_closed_shell


def test_sweep_end_caps_are_independent_of_collinear_subdivision():
    profile = {"type": "circle", "radius": 2}
    whole = CurveSweepField({"type": "polyline", "points": [[0, 0, 0], [10, 0, 0]]}, profile)
    divided = CurveSweepField({
        "type": "polyline", "points": [[0, 0, 0], [0.25, 0, 0], [9.75, 0, 0], [10, 0, 0]],
    }, profile)
    points = np.array([[x, 0, 0] for x in (-0.5, 0, 0.25, 0.5, 1.5, 8.5, 9.5, 9.75, 10, 10.5)])
    expected = [0.5, 0, -0.25, -0.5, -1.5, -1.5, -0.5, -0.25, 0, 0.5]
    np.testing.assert_allclose(whole.eval_signed(points), expected, atol=1e-12)
    np.testing.assert_allclose(divided.eval_signed(points), expected, atol=1e-12)
    divided_shell = OffsetShellField(divided, 1).eval_signed(points)
    np.testing.assert_allclose(divided_shell, OffsetShellField(whole, 1).eval_signed(points), atol=1e-8)
    np.testing.assert_allclose(divided_shell[3:5], [-0.5, 0.5], atol=1e-8)


@pytest.mark.parametrize("profile", [
    {"type": "circle", "radius": 0.5},
    {"type": "ellipse", "radii": [0.5, 0.25]},
    {"type": "rect", "width": 1, "height": 0.5},
    {"type": "regular_polygon", "radius": 0.5, "sides": 6},
    {"type": "polygon", "vertices": [[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]]},
    {"type": "arch_profile", "width": 1, "height": 1},
])
def test_all_profiles_follow_fillet_and_flat_caps(profile):
    path = {"type": "polyline", "points": [[0, 0, 0], [5, 0, 0], [5, 0, 5]], "fillet_radius": 1.5}
    field = CurveSweepField(path, profile)
    join = 1.5 / math.sqrt(2)
    points = np.array([(2, 0, 0), (3.5 + join, 0, 1.5 - join), (5, 0, 4),
                       (5, 0, 0), (-0.1, 0, 0), (5, 0, 5.1), (0, 0, 0)])
    assert list(field.eval_signed(points) < 0) == [True, True, True, False, False, False, False]


@pytest.mark.parametrize(("path", "middle"), [
    ({"type": "spline", "spline": "cubic_bezier", "points": [[0, 0, 0], [0, 4, 0], [4, 4, 0], [4, 0, 0]]},
     (2, 3, 0)),
    ({"type": "spline", "points": [[0, 0, 0], [2, 3, 0], [4, 0, 0]]}, (2, 3, 0)),
    ({"type": "arc", "center": [0, 0, 0], "radius": 3, "sweep_angle_deg": 180}, (0, 0, -3)),
    ({"type": "helix", "center": [0, 0, 0], "radius": 3, "pitch": 4}, (-3, 2, 0)),
])
def test_smooth_path_types(path, middle):
    field = CurveSweepField(path, {"type": "circle", "radius": 0.25})
    inside, outside = field.eval_signed(np.array([middle, np.asarray(middle) + (0, 0.55, 0.55)]))
    assert inside < -0.2 and outside > 0


def test_closed_spline_corrects_transport_twist_and_uses_arc_length():
    path = {"type": "spline", "points": [[0, 0, 0], [5, 0, 0], [5, 3, 5], [0, 0, 5], [-3, -2, 2]]}
    field = CurveSweepField(path, {"type": "rect", "width": 0.8, "height": 0.4}, closed=True, keyframes=[
        {"t": 0}, {"t": 0.25, "scale": [2, 0.5], "twist_deg": 110}, {"t": 1, "twist_deg": 360},
    ])
    np.testing.assert_allclose(field._u[0], field._u[-1], atol=1e-12)
    np.testing.assert_allclose(np.sum(field._u * field._tangents, axis=1), 0, atol=1e-12)
    samples = np.array([field._u[0] * 0.39 + field._tangents[0] * delta for delta in (-1e-4, 0, 1e-4)])
    np.testing.assert_allclose(field.eval_signed(samples), -0.01, atol=2e-3)


def test_sweep_considers_both_legs_of_nearby_fold():
    path = {"type": "polyline", "points": [[0, 0, 0], [6, 0, 0], [6, 0, 1.2], [0, 0, 1.2]],
            "fillet_radius": 0.5}
    field = CurveSweepField(path, {"type": "rect", "width": 2, "height": 1}, keyframes=[
        {"t": 0, "scale": [0.2, 1]}, {"t": 0.4, "scale": [0.2, 1]},
        {"t": 0.6}, {"t": 1},
    ])
    assert list(field.eval_signed(np.array([(2, 0, 0.4), (2, 0, -0.4), (2, 0, 1.2)])) < 0) == [True, False, True]


@pytest.mark.parametrize(("angle", "node", "dy"), [
    (22.5, _box((-2.5, 0, -2), (2.5, 7, 2)), 0),
    (30, _box((-6, 0, -1.5), (6, 4, 1.5)), 0),
    (45, {"type": "arch", "width": 12, "height": 6, "depth": 4, "thickness": 4}, 3),
])
def test_authoring_rotated_tower_wall_arch_metrics(angle, node, dy):
    geometry = {"type": "transform", "child": node, "yaw": angle, "translation": [0, dy, 0]}
    raw = _ir([_part("rotated", geometry, block="minecraft:stone_bricks")])
    result = compile_authoring_ir(raw, target_stage="openings_trims")
    frame = make_horizontal_frame("floor", "south", (0, 0), (15, 15), 1)
    c, s = math.cos(math.radians(angle)), math.sin(math.radians(angle))
    matrix = np.array([(c, 0, s), (0, 1, 0), (-s, 0, c)])
    target = TransformedField(build_geometry_field(node), matrix, tuple(frame.origin + Vec3(0, dy, 0)))
    metrics = evaluate_shape_fidelity(target, result.volume)
    actual = (metrics.volumetric_iou, metrics.chamfer_distance, metrics.hausdorff_distance,
              metrics.normal_consistency, metrics.curvature_error, metrics.silhouette_similarity,
              metrics.surface_continuity, metrics.symmetry_error, metrics.block_efficiency)
    print(f"{angle:g}° " + " ".join(f"{value:.4f}" for value in actual))
    iou, chamfer, hausdorff, normals, curvature, silhouette, continuity, symmetry, efficiency = actual
    verification = VerificationEngine().verify(result.volume, build_id="rotated", revision=1, ground_y=1)
    assert verification.violations == ()
    assert iou >= 0.8 and chamfer < 0.18 and hausdorff < 0.75
    assert normals >= 0.97 and curvature < 0.16 and silhouette >= 0.84
    assert continuity > 0.3 and efficiency > 0.8
    if node["type"] == "box":
        assert metrics.symmetry_transform_count >= 1 and symmetry < 0.15


@pytest.mark.parametrize(("kind", "constructor", "value"), [
    ("smooth_union", SmoothUnionField, 0.5 - 3 / 4),
    ("chamfer_union", ChamferUnionField, (1 - 3) / math.sqrt(2)),
])
def test_column_arch_blend_differs_from_union_and_keeps_roles(kind, constructor, value):
    left = _box((-1, 0, -1), (1, 5, 1), "trim")
    arch = {"type": "transform", "child": {
        "type": "arch", "width": 8, "height": 6, "depth": 2, "thickness": 1.5, "role": "accent",
    }, "translation": [2, 5, 0]}
    a, b = BoxField((-2, -2, -2), (0, 2, 2)), BoxField((1, -2, -2), (3, 2, 2))
    probe = np.array([[0.5, 0, 0]])
    assert UnionField(a, b).eval_signed(probe)[0] == 0.5
    assert constructor(a, b, 3).eval_signed(probe)[0] == pytest.approx(value)

    def compile_blend(node):
        part = _part("junction", node)
        part["roles"] = {"trim": "minecraft:stone_bricks", "accent": "minecraft:bricks"}
        result = compile_authoring_ir(_ir([part]))
        cells = _cells(result, "hall.ground.junction")
        return cells, {result.volume.attributes(pos).role for pos in cells}

    children = [left, arch]
    ordinary, _ = compile_blend({"type": "union", "children": children})
    joined, roles = compile_blend({"type": kind, "k": 2, "children": children})
    assert joined.keys() > ordinary.keys()
    assert roles == {"trim", "accent"}
    assert {block.id for block in joined.values()} >= {"minecraft:stone_bricks", "minecraft:bricks"}


@pytest.mark.parametrize("op", ["mirror", "rotate", "radial"])
def test_symmetry_composes_with_nested_p1_geometry_and_constraints(op):
    child = {"type": "polygon_offset", "vertices": [[0, 0], [4, 0], [4, 3], [0, 3]],
             "holes": [[[1, 1], [2, 1], [2, 2], [1, 2]]], "height": 1, "center": [0, 0.5, 0],
             "role": "trim"}
    part = _part("section", {"type": "transform", "child": child})
    part["roles"] = {"trim": "minecraft:stone_bricks"}
    part["position"] = [10, 3, 8]
    repeat = {"op": "repeat", "count": 2, "direction": [0, 1, 0], "step": 3,
              "target": {"op": "instance", "id": "sweep", "ref": "section"}}
    if op == "mirror":
        options, tf = {"axis": "x", "at": 23, "keepOriginal": True}, Transform.mirror("x", 23)
    elif op == "rotate":
        options = {"steps": 4, "center": [30, 30]}
        tf = Transform.rotation(90, Vec3(30, 0, 30))
    else:
        options = {"count": 4, "center": [40, 40], "radius": 18, "startAngleDeg": 90}
        tf = Transform.rotation(90, Vec3(40, 0, 40))
    raw = _ir(ops=[{"op": op, "target": repeat, **options}], defs={"section": part})
    schema = Path("data/schemas/authoring_ir.schema.json")
    Draft202012Validator(json.loads(schema.read_text(encoding="utf-8"))).validate(raw)
    result = compile_authoring_ir(raw, target_stage="openings_trims")
    first, second, transformed, *_ = result.normalized_ir.buildings[0].stories[0].parts
    original = _cells(result, first.source_id)
    assert len(original) == 11
    assert _cells(result, second.source_id) == {p + Vec3(0, 3, 0): b for p, b in original.items()}
    assert _cells(result, transformed.source_id) == {tf.apply(p): b for p, b in original.items()}
    rebuilt = NormalizedIR.from_dict(result.normalized_ir.to_dict())
    assert _cells(compile_authoring_ir(rebuilt.to_dict()), transformed.source_id) == _cells(result, transformed.source_id)
    with pytest.raises(WorldForgeError, match=r"roles\.trim.*minecraft:stone_bricks"):
        compile_authoring_ir(raw, constraints=PlacementConstraints(denied_blocks=frozenset({"minecraft:stone_bricks"})))


@pytest.mark.parametrize(("node", "reason"), [
    ({"type": "polygon_offset", "height": 3, "vertices": [[0, 0], [3, 3], [3, 0], [0, 3]]}, "自己交差"),
    ({"type": "polygon_offset", "height": 3, "vertices": [[0, 0], [4, 0], [4, 4], [0, 4]],
      "holes": [[[2, 2], [5, 2], [2, 3]]]}, "交差"),
    ({"type": "offset_shell", "child": _box((0, 0, 0), (1, 1, 1)), "thickness": 0}, "thickness"),
    ({"type": "transform", "child": _box((0, 0, 0), (1, 1, 1)), "axis": [0, 0, 0], "angle_deg": 20}, "axis"),
    ({"type": "curve_sweep", "path": {"type": "polyline", "points": [[0, 0, 0], [0, 0, 0]]},
      "profile": {"type": "circle", "radius": 1}}, "連続する点"),
    ({"type": "smooth_union", "k": 0, "children": [_box((0, 0, 0), (1, 1, 1))] * 2}, "geometry.k"),
    ({"type": "chamfer_union", "k": -1, "children": [_box((0, 0, 0), (1, 1, 1))] * 2}, "geometry.k"),
])
def test_p1_invalid_input_has_source_and_reason(node, reason):
    with pytest.raises(WorldForgeError, match=rf"hall\.ground\.invalid.*{reason}"):
        compile_authoring_ir(_ir([_part("invalid", node)]))
