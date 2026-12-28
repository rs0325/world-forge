"""視覚形状プールと連続占有場の境界規則を検証する。"""

import math

import numpy as np
import pytest

from worldforge.blockdata.geometry import (
    occupancy_xor_counts,
    pack_occupancy16,
    rasterize_boxes16,
    unpack_occupancy16,
)
from worldforge.blockdata.store import load_full_visual_shapes
from worldforge.ir.geometry_field import (
    BoxField,
    CylinderField,
    EllipsoidShellField,
    RevolvedField,
    SphereField,
    SphereShellField,
    sample_cell_occupancy_mask,
)
from worldforge.model.vec import AABB, Vec3


def _legacy_grid(boxes):
    grid = np.zeros((16, 16, 16), dtype=bool)
    for x0, y0, z0, x1, y1, z1 in boxes:
        lo = [max(0, min(16, math.floor(c + 1e-6))) for c in (y0, z0, x0)]
        hi = [max(0, min(16, math.ceil(c - 1e-6))) for c in (y1, z1, x1)]
        grid[tuple(slice(a, b) for a, b in zip(lo, hi, strict=True))] = True
    return grid


def test_all_pooled_masks_match_legacy_pinhole():
    store = load_full_visual_shapes("26.4.1", require_full=True)
    assert store is not None
    index = store.mask_index
    assert store.mask_index is index
    assert index.masks.shape == (998, 64)
    assert index.masks.dtype == np.uint64
    assert index.masks.nbytes == 998 * 512
    assert index.counts.shape == (998,)
    assert index.faces.shape == (998, 6, 4)
    assert not any(a.flags.writeable for a in (index.masks, index.counts, index.faces))

    reference = []
    for sid, (faces, boxes) in enumerate(store._pool):
        expected = _legacy_grid(boxes)
        reference.append(expected)
        np.testing.assert_array_equal(unpack_occupancy16(index.masks[sid]), expected)
        np.testing.assert_array_equal(index.faces[sid], faces)
        assert index.counts[sid] == np.count_nonzero(expected)

    target = reference[450]
    expected = np.count_nonzero(np.asarray(reference) != target, axis=(1, 2, 3))
    np.testing.assert_array_equal(occupancy_xor_counts(target, index.masks), expected)
    np.testing.assert_array_equal(occupancy_xor_counts(pack_occupancy16(target), index.masks), expected)
    assert occupancy_xor_counts(target, index.masks[:0]).shape == (0,)


@pytest.mark.parametrize(("state", "count"), [
    ("stone", 4096),
    ("stone_slab[type=bottom]", 2048),
    ("oak_stairs[shape=straight]", 3072),
    ("oak_stairs[shape=outer_left]", 2560),
    ("oak_stairs[shape=inner_left]", 3584),
    ("air", 0),
])
def test_canonical_masks(state, count):
    store = load_full_visual_shapes(require_full=True)
    assert store is not None
    sid = store.resolve_shape_id(f"minecraft:{state}")
    assert sid is not None
    index = store.mask_index
    assert index.counts[sid] == count
    empty = np.zeros((16, 16, 16), dtype=bool)
    assert occupancy_xor_counts(empty, index.masks[sid:sid + 1]).item() == count
    assert occupancy_xor_counts(~empty, index.masks[sid:sid + 1]).item() == 4096 - count


def test_rasterize_offsets_and_rounding():
    boxes = (
        (-1, 4.9999995, 2, 2.0000005, 9, 18),
        (11.999998, 0, 5, 13, 1, 5.000002),
        (0, 0, 7, 16, 16, 7),
    )
    grid = np.zeros((24, 24, 24), dtype=bool)
    rasterize_boxes16(grid, 1, 3, 5, boxes)
    expected = np.zeros_like(grid)
    expected[1:17, 3:19, 5:21] = _legacy_grid(boxes)
    np.testing.assert_array_equal(grid, expected)
    bit = np.zeros((16, 16, 16), dtype=bool)
    bit[1, 2, 3] = True
    assert pack_occupancy16(bit)[4] == (1 << 35)


@pytest.mark.parametrize(("field", "inside", "surface", "outside", "normal", "bound"), [
    (SphereField((0, 0, 0), 2), (1, 0, 0), (2, 0, 0), (3, 0, 0), (1, 0, 0), 1),
    (SphereShellField((0, 0, 0), 3, 1), (2.5, 0, 0), (2, 0, 0), (1, 0, 0), (-1, 0, 0), 1),
    (EllipsoidShellField((0, 0, 0), (4, 3, 2), 1), (3.5, 0, 0), (4, 0, 0), (5, 0, 0), (1, 0, 0), 1),
    (CylinderField((0, 0, 0), 2, 6, axis="x"), (0, 1, 0), (0, 2, 0), (0, 3, 0), (0, 1, 0), 1),
    (CylinderField((0, 0, 0), 2, 6, axis="z", inner_radius=1),
     (1.5, 0, 0), (1, 0, 0), (0.5, 0, 0), (-1, 0, 0), 1),
    (BoxField((-1, -2, -3), (1, 2, 3)), (0, 0, 0), (0, 0, 3), (0, 0, 4), (0, 0, 1), 1),
    (RevolvedField((0, 0, 0), 0, 4, [1, 3, 1]),
     (1.5, 1, 0), (2, 1, 0), (2.5, 1, 0), (2**-0.5, -2**-0.5, 0), math.sqrt(2)),
    (RevolvedField((0, 0, 0), 0, 4, profile=lambda y: 1 + y / 2, max_radius=3),
     (1.5, 2, 0), (2, 2, 0), (2.5, 2, 0), (2 / math.sqrt(5), -1 / math.sqrt(5), 0), None),
])
def test_field_sign_normals_and_lipschitz(field, inside, surface, outside, normal, bound):
    points = np.array([inside, surface, outside], dtype=np.float64)
    values = field.eval_signed(points)
    assert values[0] < 0
    assert values[1] == pytest.approx(0)
    assert values[2] > 0
    np.testing.assert_allclose(field.eval_normal(points[1:2]), [normal], atol=1e-8)
    assert field.lipschitz_bound == bound
    if bound is not None:
        rng = np.random.default_rng(81)
        a, b = rng.uniform(-6, 6, size=(2, 500, 3))
        assert np.all(np.abs(field.eval_signed(a) - field.eval_signed(b))
                      <= bound * np.linalg.norm(a - b, axis=1) + 1e-12)
    if not field.is_closed_shell:
        assert field.protected_interior_points() == ()
        assert field.eval_interior_cavity(points) is None


def test_shell_cavity_and_clipped_dome():
    shell = SphereShellField((0, 0, 0), 4, inner_radius=3)
    points = np.array([[0., 0., 0.], [3., 0., 0.], [5., 0., 0.]])
    assert shell.is_closed_shell
    assert shell.protected_interior_points() == ((0, 0, 0),)
    np.testing.assert_allclose(shell.eval_signed(points), [3, 0, 1])
    np.testing.assert_allclose(shell.eval_interior_cavity(points), [-3, 0, 2])

    dome = SphereShellField((0, 0, 0), 4, 1, y_min=0)
    assert dome.bounds == AABB(Vec3(-4, 0, -4), Vec3(3, 3, 3))
    assert "mirror_y" not in dome.symmetry_transforms
    points = np.array([[0., -1., 0.], [0., 0.5, 0.], [0., 2., 0.]])
    np.testing.assert_allclose(dome.eval_signed(points), [1, -0.5, 1])
    np.testing.assert_allclose(dome.eval_interior_cavity(points), [2, 0.5, -1])

    ellipsoid = EllipsoidShellField((0, 0, 0), (3, 4, 2), 1, y_min=0.5)
    for field in (dome, ellipsoid):
        seed = np.array(field.protected_interior_points())
        assert seed.shape == (1, 3)
        assert field.is_closed_shell
        assert field.eval_signed(seed)[0] > 0
        assert field.eval_interior_cavity(seed)[0] < 0


def test_revolved_closed_and_open_shell():
    closed = RevolvedField((0, 0, 0), 0, 6, [3, 4, 2], thickness=1, closed_shell=True)
    opened = RevolvedField((0, 0, 0), 0, 6, [3, 4, 2], thickness=1)
    points = np.array([[0., 0.5, 0.], [0., 3., 0.], [0., 7., 0.]])
    np.testing.assert_allclose(closed.eval_signed(points), [-0.5, 2, 1])
    np.testing.assert_allclose(closed.eval_interior_cavity(points), [0.5, -2, 2])
    assert closed.is_closed_shell
    assert closed.protected_interior_points() == ((0, 3, 0),)
    assert np.all(opened.eval_signed(points) > 0)
    assert opened.eval_interior_cavity(points) is None
    assert not opened.is_closed_shell


def test_dome_normals_use_the_active_surface_near_the_clip():
    dome = SphereShellField((0, 0, 0), 4, 1, y_min=0)
    x, y = math.sqrt(16 - 1e-12), 1e-6
    inner_x = math.sqrt(9 - 1.5**2)
    points = np.array([[x, y, 0], [x, -y, 0], [0, 1, 0], [inner_x, 1.5, 0]])
    np.testing.assert_allclose(dome.eval_normal(points), [
        [x / 4, y / 4, 0], [0, -1, 0], [0, 1, 0], [-inner_x / 3, -0.5, 0],
    ], atol=1e-12)


def test_revolved_cavity_override_preserves_the_other_components():
    shell = RevolvedField(
        (1, 0, 2), 0, 8, [4, 3, 0, 3, 4], thickness=1, closed_shell=True, cavity_y=2,
    )
    seeds = shell.protected_interior_points()
    assert len(seeds) == 2
    assert seeds[0] == (1, 2, 2)
    assert seeds[1][1] > 4
    assert np.all(shell.eval_interior_cavity(np.array(seeds)) < 0)


def test_revolved_disconnected_cavities_and_analytic_seed():
    sampled = RevolvedField((1, 0, 2), 0, 8, [4, 3, 0, 3, 4], thickness=1, closed_shell=True)
    seeds = np.array(sampled.protected_interior_points())
    assert seeds.shape == (2, 3)
    assert seeds[0, 1] < 4 < seeds[1, 1]
    assert np.all(sampled.eval_signed(seeds) > 0)
    assert np.all(sampled.eval_interior_cavity(seeds) < 0)

    analytic = RevolvedField(
        (1, 0, 2), 0, 8, profile=lambda y: y / 2, max_radius=4,
        thickness=1, closed_shell=True, cavity_y=5,
    )
    assert analytic.lipschitz_bound is None
    assert analytic.protected_interior_points() == ((1, 5, 2),)
    assert analytic.eval_interior_cavity(np.array([[1., 5., 2.]]))[0] < 0


@pytest.mark.parametrize("field", [
    SphereField((0, 0, 0), 2),
    SphereShellField((0, 0, 0), 4, 1),
    SphereShellField((0, 0, 0), 4, 1, y_min=0),
    EllipsoidShellField((0, 0, 0), (3, 4, 3), 1),
    CylinderField((0, 0, 0), 2, 5),
    BoxField((-2, -1, -2), (2, 1, 2)),
    RevolvedField((0, 0, 0), -2, 2, [2, 4, 2]),
])
def test_rotations_and_mirrors(field):
    points = np.array([[0.5, 0.75, 1.25], [1, -0.625, -2.75], [3.4, 1.2, 2.1]])
    x, y, z = points.T
    assert {"mirror_x", "mirror_z", "rot90_y"} <= set(field.symmetry_transforms)
    transforms = {
        "mirror_x": (-x, y, z), "mirror_y": (x, -y, z), "mirror_z": (x, y, -z),
        "rot90_x": (x, -z, y), "rot90_y": (-z, y, x), "rot90_z": (-y, x, z),
    }
    for transform in field.symmetry_transforms:
        np.testing.assert_allclose(
            field.eval_signed(np.column_stack(transforms[transform])), field.eval_signed(points)
        )


def test_cell_mask_uses_world_coordinates_and_centers():
    box = BoxField((-3, 2, 4), (-2.5, 3, 5))
    mask, count = sample_cell_occupancy_mask(box, Vec3(-3, 2, 4))
    expected = np.zeros((16, 16, 16), dtype=bool)
    expected[:, :, :8] = True
    assert count == 2048
    np.testing.assert_array_equal(unpack_occupancy16(mask), expected)

    sphere = SphereField((-2.5, 2.5, 4.5), 0.4)
    mask, count = sample_cell_occupancy_mask(sphere, Vec3(-3, 2, 4))
    coords = (np.arange(16) + 0.5) / 16 - 0.5
    expected = (coords[:, None, None] ** 2 + coords[None, :, None] ** 2
                + coords[None, None, :] ** 2) < 0.4 ** 2
    assert count == np.count_nonzero(expected)
    np.testing.assert_array_equal(unpack_occupancy16(mask), expected)
    assert sample_cell_occupancy_mask(sphere, Vec3(-2, 2, 4))[1] == 0
