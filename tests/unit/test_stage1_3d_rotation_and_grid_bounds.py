"""段階1の三次元回転と格子境界を施工結果で検証する。"""

from itertools import product

import numpy as np
import pytest
from scipy.ndimage import label

from test_shape_solver_airtight_and_constraints import _dome_stair_counts, _verify_air, _visual_air
from test_shape_solver_invariant_axes_and_rules import assert_axes
from test_stage1_multiscale_and_revision import assert_legal, hard_counts, occupied
from worldforge.blockdata.geometry import unpack_occupancy16
from worldforge.blockdata.index import default_block_index
from worldforge.ir.geometry_field import (
    BoxField, CylinderField, DifferenceField, IntersectionField, Polygon2DOffsetField, SphereShellField,
    TransformedField, TransformField, sample_cell_occupancy_mask,
)
from worldforge.ir.shape_solver import VoxelShapeSolver
from worldforge.model.transform import Transform
from worldforge.model.vec import Vec3
from worldforge.storage.volume import BlockVolume
from worldforge.verify.shape_metrics import _actual_masks, _target_masks, _volume_counts

ANGLES = (15, 22.5, 30, 45)
COMPOUND = ((30, 15, 0), (22.5, 22.5, 15), (45, 30, -15), (15, -30, 22.5))
PHASES = (0, 0.25, 0.5, 0.75)
SHIFTS = ((-37, -16, -53), (-64, -32, 0), (29, 13, -41))
ZERO = Vec3(0, 0, 0)
SWAP_XZ = Transform(((0, 0, 1), (0, 1, 0), (1, 0, 0)), ZERO)


@pytest.fixture(scope="module")
def solver():
    return VoxelShapeSolver(default_block_index("26.4.1"))


def solve(solver, field):
    volume = BlockVolume()
    solver.solve(field, volume, "stone_bricks", source_id="shape")
    assert occupied(volume)
    return volume


def iou(field, volume):
    target, actual = _target_masks(field), _actual_masks(volume, None)[0]
    expected, placed, common, _, _ = _volume_counts(target, actual)
    return common / (expected + placed - common)


def transformed_states(volume, transform):
    return {transform.apply(pos): transform.apply_state(state) for pos, state in occupied(volume).items()}


def mirror_cells(at):
    return Transform.mirror("x", at).then(Transform.translation(Vec3(-1, 0, 0)))


def assert_mirror(solver, left_field, left, right_field, right, at):
    mirror = mirror_cells(at)
    lo, hi = left_field.bounds.min, left_field.bounds.max
    for coords in product(*(range(a, b + 1) for a, b in zip(lo, hi, strict=True))):
        pos = Vec3(*coords)
        other = mirror.apply(pos)
        source = sample_cell_occupancy_mask(left_field, pos)[0]
        target = sample_cell_occupancy_mask(right_field, other)[0]
        np.testing.assert_array_equal(unpack_occupancy16(source)[..., ::-1], unpack_occupancy16(target),
                                      err_msg=str(pos))
    expected_states = transformed_states(left, mirror)
    actual_states = occupied(right)
    assert expected_states.keys() == actual_states.keys()
    corners = ("inner_left", "inner_right", "outer_left", "outer_right")
    for pos, state in occupied(left).items():
        other = mirror.apply(pos)
        expected, actual = expected_states[other], actual_states[other]
        shape = expected.get("shape")
        if expected.id.endswith("_stairs") and shape in corners:
            # コーナー階段は同じ占有形状を二通りの向きと左右で表せる。
            actual_shape = actual.get("shape")
            assert actual.id == expected.id, (other, expected, actual)
            assert actual.get("half") == expected.get("half"), (other, expected, actual)
            assert actual.get("waterlogged") == expected.get("waterlogged"), (other, expected, actual)
            assert actual_shape in corners and actual_shape.split("_")[0] == shape.split("_")[0], (
                other, expected, actual,
            )
        else:
            assert actual == expected, (other, expected, actual)
        before = solver.masks.key(state)
        after = solver.masks.key(actual)
        np.testing.assert_array_equal(unpack_occupancy16(solver.masks.masks[before])[..., ::-1],
                                      unpack_occupancy16(solver.masks.masks[after]), err_msg=str(pos))


def rotation_shape(kind):
    if kind == "prism":
        return BoxField((0, 0, 0), (2, 8, 2)), (1, 0, 1)
    if kind == "shell":
        return DifferenceField(BoxField((-3, -3, -3), (3, 3, 3)),
                               BoxField((-1.5, -1.5, -1.5), (1.5, 1.5, 1.5))), (0, 0, 0)
    thickness = {"thin": 0.6, "unit": 1, "thick": 2, "beam": 2}[kind]
    width = 2 if kind == "beam" else 4
    return BoxField((-width / 2, -thickness / 2, -4), (width / 2, thickness / 2, 4)), (0, 0, 0)


def single_axis_fields(kind, angle):
    shape, pivot = rotation_shape(kind)
    swapped = TransformedField(shape, np.asarray(SWAP_XZ.rows), (0, 0, 0))
    return TransformField(shape, pitch=angle, pivot=pivot), TransformField(swapped, roll=-angle, pivot=pivot)


def compound_field(kind, angles):
    shape, pivot = rotation_shape(kind)
    yaw, pitch, roll = angles
    return TransformField(shape, yaw=yaw, pitch=pitch, roll=roll, pivot=pivot)


@pytest.mark.parametrize("angle", ANGLES)
@pytest.mark.parametrize("kind", ("thin", "unit", "thick", "beam", "prism"))
def test_single_axis_rotation(solver, kind, angle):
    pitch, roll = single_axis_fields(kind, angle)
    left, right = solve(solver, pitch), solve(solver, roll)
    if (kind == "thin" and angle <= 30) or (kind == "thick" and angle == 45):
        for field, volume in ((pitch, left), (roll, right)):
            assert hard_counts(volume, volume.bounds().min.y)["UNGROUNDED_COMPONENT"] == 0
            _, air, _ = _visual_air(field, volume)
            assert label(~air)[1] == 1
    for field, volume, axis in ((pitch, left, 0b100), (roll, right, 0b010)):
        assert_axes(field, volume, solver.masks, required=axis)
        assert occupied(solve(solver, field)) == occupied(volume)
    assert transformed_states(left, SWAP_XZ) == occupied(right)
    if kind == "unit":
        assert iou(pitch, left) >= 0.5
        assert iou(roll, right) == pytest.approx(iou(pitch, left))
        shift = SHIFTS[0]
        moved = solve(solver, TransformedField(pitch, np.eye(3), shift))
        assert transformed_states(left, Transform.translation(Vec3(*shift))) == occupied(moved)


@pytest.mark.parametrize("angles", COMPOUND)
@pytest.mark.parametrize("kind", ("thick", "beam", "shell"))
def test_compound_rotation(solver, kind, angles):
    field = compound_field(kind, angles)
    volume = solve(solver, field)
    assert_legal(volume, ground_y=volume.bounds().min.y)
    assert occupied(solve(solver, field)) == occupied(volume)
    if kind == "shell":
        _verify_air(field, volume)
        assert iou(field, volume) >= 0.65


def phase_wall(phase):
    return BoxField((0, 0, phase - 1), (6, 3, phase + 1))


def phase_dome(phase):
    return SphereShellField((phase, 0, 0), 4, 1, y_min=0)


@pytest.mark.parametrize("phase,expected_thickness,expected_iou", (
    (0, 2, 1), (0.25, 2, 7 / 9), (0.5, 3, 2 / 3), (0.75, 2, 7 / 9),
))
def test_wall_phase(solver, phase, expected_thickness, expected_iou):
    field = phase_wall(phase)
    volume = solve(solver, field)
    np.testing.assert_array_equal(wall_thickness(solver, volume), expected_thickness)
    assert iou(field, volume) >= expected_iou


def wall_thickness(solver, volume):
    thickness = np.zeros((6, 3))
    for pos, state in occupied(volume).items():
        assert 0 <= pos.x < 6 and 0 <= pos.y < 3, pos
        mask = solver.masks.masks[solver.masks.key(state)]
        thickness[pos.x, pos.y] += np.count_nonzero(unpack_occupancy16(mask)) / 4096
    return thickness


def test_dome_phases(solver):
    fields = [phase_dome(phase) for phase in PHASES]
    volumes = [solve(solver, field) for field in fields]
    scores = []
    for phase, field, volume in zip(PHASES, fields, volumes, strict=True):
        _verify_air(field, volume)
        assert _dome_stair_counts(field, volume) == (0, 0), phase
        scores.append(iou(field, volume))
    assert min(scores) >= 0.75, scores
    assert max(scores) - min(scores) <= 0.03, scores
    assert_mirror(solver, fields[1], volumes[1], fields[3], volumes[3], 0.5)


def parity_field(kind, width):
    half = width / 2
    center = (half, 0, 0)
    if kind == "wall":
        return BoxField((0, 0, -0.75), (width, 3, 0.75))
    if kind == "tower":
        return BoxField((0, 0, -half), (width, 4, half))
    if kind == "dome":
        return SphereShellField(center, half, 1, y_min=0)
    ring = CylinderField(center, half, 2, axis="z", inner_radius=half - 1)
    arch = IntersectionField(ring, BoxField((0, 0, -1), (width, half, 1)))
    arch.symmetry_transforms = ("mirror_x",)
    return arch


@pytest.mark.parametrize("width", (6, 7))
@pytest.mark.parametrize("kind", ("wall", "tower", "dome", "arch"))
def test_even_odd_mirror(solver, kind, width):
    field = parity_field(kind, width)
    volume = solve(solver, field)
    assert_mirror(solver, field, volume, field, volume, width / 2)


@pytest.mark.parametrize("shift", SHIFTS)
@pytest.mark.parametrize("kind,angles", (("beam", COMPOUND[1]), ("thin", (0, 30, 0))))
def test_world_translation(solver, kind, angles, shift):
    field = compound_field(kind, angles)
    moved = TransformedField(field, np.eye(3), shift)
    base, translated = solve(solver, field), solve(solver, moved)
    assert transformed_states(base, Transform.translation(Vec3(*shift))) == occupied(translated)


def cylinder(axis):
    return CylinderField((0, 0, 0), 2.25, 6, axis=axis)


def test_horizontal_cylinder_axes(solver):
    x, z = (solve(solver, cylinder(axis)) for axis in ("x", "z"))
    assert transformed_states(x, SWAP_XZ) == occupied(z)


def test_cylinder_grid_symmetry_on_three_axes():
    base = cylinder("x")
    for axis, order in (("y", (1, 0, 2)), ("z", (2, 1, 0))):
        other = cylinder(axis)
        lo, hi = base.bounds.min, base.bounds.max
        for coords in product(*(range(a, b + 1) for a, b in zip(lo, hi, strict=True))):
            source = sample_cell_occupancy_mask(base, Vec3(*coords))[0]
            target = sample_cell_occupancy_mask(other, Vec3(*(coords[i] for i in order)))[0]
            xyz = unpack_occupancy16(source).transpose(2, 0, 1)
            np.testing.assert_array_equal(xyz.transpose(order).transpose(1, 2, 0), unpack_occupancy16(target))


def test_polygon_extrusion_axes(solver):
    profile = ((-2, -2), (1, -2), (2, 0), (0, 2), (-2, 1))
    x = Polygon2DOffsetField(profile, 4, axis="x")
    z = Polygon2DOffsetField(tuple((v, u) for u, v in profile), 4, axis="z")
    assert transformed_states(solve(solver, x), SWAP_XZ) == occupied(solve(solver, z))
