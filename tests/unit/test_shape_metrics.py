"""共通占有格子での形状指標の性質と現行ジェネレーターの基準計測。"""

import json
import math
from itertools import product

import numpy as np
import pytest

from worldforge.ir.geometry_field import (
    BoxField,
    GeometryField,
    SphereShellField,
    sample_cell_occupancy_mask,
)
from worldforge.ir.primitives import generate_arch, generate_pitched_plane, generate_revolved_shell
from worldforge.model.block import BlockState
from worldforge.model.vec import AABB, Vec3
from worldforge.storage.volume import BlockVolume
from worldforge.verify import ShapeMetricsReport, evaluate_shape_fidelity
from worldforge.verify import shape_metrics

_ORIGIN = Vec3(0, 0, 0)
_STONE = BlockState.of("minecraft:stone_bricks")
_METRICS = (
    "volumetric_iou", "chamfer_distance", "hausdorff_distance", "normal_consistency",
    "curvature_error", "silhouette_similarity", "surface_continuity", "symmetry_error",
    "block_efficiency",
)
_BASELINES = {
    "dome-5": (0.65830111, 0.23112264, 1.01646600, 0.98243758, 0.16367361,
               0.83463884, 0.59183673, 0.00124146, 0.65830111),
    "sphere-4": (0.59333753, 0.26527212, 0.91429618, 0.98782517, 0.16117972,
                 0.80757729, 0.45647558, 0.04113475, 0.59333753),
    "sphere-6": (0.57490467, 0.28940459, 1.19569540, 0.98523751, 0.16042460,
                 0.83704480, 0.51742627, 0.03310887, 0.57490467),
    "arch": (0.53628823, 0.18275005, 1.46442181, 0.95205212, 0.19265575,
             0.73461174, 0.67346939, 0.00000000, 0.46925220),
    "pitch": (0.41843972, 0.31676616, 1.43750000, 0.87210109, 0.32252680,
              0.73295084, 0.54464286, 0.00000000, 0.41843972),
}


def _blocks(positions) -> BlockVolume:
    volume = BlockVolume()
    for pos in positions:
        volume.set(Vec3(*pos), _STONE)
    return volume


def _values(report: ShapeMetricsReport) -> tuple[float, ...]:
    return tuple(getattr(report, name) for name in _METRICS)


def test_identical_integer_box() -> None:
    target = BoxField((-1, 0, 0), (2, 3, 3))
    actual = _blocks(product(range(-1, 2), range(3), range(3)))
    report = evaluate_shape_fidelity(target, actual)
    assert _values(report) == (1, 0, 0, 1, 0, 1, 1, 0, 1)
    assert report.target_volume == report.actual_volume == report.matched_volume == 27
    assert report.excess_volume == report.deficit_volume == report.redundant_backing_ratio == 0
    assert report.placed_blocks == report.target_cell_count == 27
    assert report.matched_volume_per_block == 1
    assert report.boundary_cell_count == 26
    assert report.target_surface_point_count == report.actual_surface_point_count == 6 * 48**2
    assert report.target_to_actual == report.actual_to_target == report.hausdorff_p95 == 0
    assert report.symmetry_transform_count == 6
    assert len(report.silhouette_breakdown) == 13
    assert report.silhouette_min == report.normal_cosine_mean == 1
    assert json.loads(json.dumps(report.to_dict(), allow_nan=False)) == report.to_dict()


def test_translated_cube_has_exact_diagonal_silhouettes() -> None:
    target = BoxField((0, 0, 0), (1, 1, 1))
    one = evaluate_shape_fidelity(target, _blocks([(1, 0, 0)]))
    two = evaluate_shape_fidelity(target, _blocks([(2, 0, 0)]))
    assert 0 < one.chamfer_distance < two.chamfer_distance
    assert one.hausdorff_distance == 1
    assert two.hausdorff_distance == 2
    assert one.volumetric_iou == 0
    assert one.silhouette_similarity < 1
    assert one.silhouette_breakdown["1,0,0"] == 1
    assert one.silhouette_breakdown["0,1,0"] == 0
    assert one.silhouette_breakdown["1,1,0"] == pytest.approx(1 / 3)
    assert one.silhouette_breakdown["1,1,1"] == pytest.approx(1 / 5)


def test_deficit_and_backing_worsen_volume_and_efficiency() -> None:
    target = BoxField((0, 0, 0), (3, 1, 2))
    cells = list(product(range(3), range(1), range(2)))
    exact = evaluate_shape_fidelity(target, _blocks(cells))
    missing = evaluate_shape_fidelity(target, _blocks(cells[1:]))
    thick = evaluate_shape_fidelity(target, _blocks(cells + [(x, 1, z) for x, _, z in cells]))
    thicker = evaluate_shape_fidelity(
        target, _blocks(cells + [(x, y, z) for x, _, z in cells for y in (1, 2)]),
    )
    assert exact.deficit_volume == 0 < missing.deficit_volume == 1
    assert missing.excess_volume == 0
    assert missing.volumetric_iou == pytest.approx(5 / 6)
    assert missing.symmetry_error > exact.symmetry_error == 0
    assert exact.excess_volume == 0 < thick.excess_volume == 6 < thicker.excess_volume == 12
    assert exact.block_efficiency == 1 > thick.block_efficiency == 1 / 4 > thicker.block_efficiency
    assert thick.redundant_backing_ratio == 1 / 2


def test_adjacent_cells_require_real_face_contact() -> None:
    target = BoxField((0, 0, 0), (2, 1, 1))
    top = BlockState.of("minecraft:stone_brick_slab", type="top")
    bottom = top.with_property("type", "bottom")
    actual = BlockVolume()
    actual.set(_ORIGIN, bottom)
    actual.set(Vec3(1, 0, 0), bottom)
    joined = evaluate_shape_fidelity(target, actual)
    actual.set(Vec3(1, 0, 0), top)
    separated = evaluate_shape_fidelity(target, actual)
    assert joined.actual_volume == separated.actual_volume == 1
    assert joined.surface_continuity == 1
    assert separated.surface_continuity == 0
    assert separated.normal_bend_mean == 0


def test_flat_connection_has_zero_bend_and_step_has_positive_bend() -> None:
    target = BoxField((0, 0, 0), (2, 1, 1))
    actual = _blocks([(0, 0, 0), (1, 0, 0)])
    flat = evaluate_shape_fidelity(target, actual)
    assert flat.normal_bend_mean == 0.0
    actual.set(Vec3(1, 0, 0), BlockState.of("minecraft:stone_brick_slab", type="bottom"))
    step = evaluate_shape_fidelity(target, actual)
    assert step.surface_continuity == flat.surface_continuity == 1.0
    assert step.normal_bend_mean == pytest.approx(math.pi / 4)
    stairs = BlockState.of("minecraft:stone_brick_stairs", facing="east", half="bottom", shape="straight")
    actual.set(_ORIGIN, stairs)
    actual.set(Vec3(1, 0, 0), stairs.with_property("facing", "west"))
    folded = evaluate_shape_fidelity(target, actual)
    assert folded.surface_continuity == 1.0
    assert folded.normal_bend_mean > 0.0


def test_one_voxel_intersection_leaves_backing_redundant() -> None:
    base = BoxField((0, 0, 0), (1, 1, 1))
    sliver = BoxField((1, 0, 0), (1 + 1 / 16, 1 / 16, 1 / 16))

    class SliverTarget(GeometryField):
        bounds = AABB(_ORIGIN, Vec3(1, 0, 0))
        lipschitz_bound = 1.0

        def eval_signed(self, points: np.ndarray) -> np.ndarray:
            return np.minimum(base.eval_signed(points), sliver.eval_signed(points))

    actual = _blocks([(0, 0, 0), (1, 0, 0)])
    report = evaluate_shape_fidelity(SliverTarget(), actual)
    assert report.matched_volume == 1 + 1 / 4096
    assert report.target_cell_count == 1
    assert report.redundant_backing_ratio == 0.5
    assert report.block_efficiency == report.volumetric_iou / 2

    threshold = evaluate_shape_fidelity(BoxField((0, 0, 0), (1 + 1 / 16, 1, 1)), actual)
    assert threshold.target_cell_count == 2
    assert threshold.redundant_backing_ratio == 0.0
    assert threshold.block_efficiency == threshold.volumetric_iou


def test_distant_extra_block_has_bounded_allocations(monkeypatch: pytest.MonkeyPatch) -> None:
    def bounded(allocation):
        def allocate(shape, *args, **kwargs):
            if isinstance(shape, (tuple, list)):
                assert math.prod(map(int, shape)) < 1_000_000
            return allocation(shape, *args, **kwargs)

        return allocate

    monkeypatch.setattr(np, "zeros", bounded(np.zeros))
    monkeypatch.setattr(np, "empty", bounded(np.empty))
    target = BoxField((0, 0, 0), (1, 1, 1))
    report = evaluate_shape_fidelity(target, _blocks([(0, 0, 0), (255, 255, 255)]))
    assert report.target_surface_point_count == 6 * 16**2
    assert report.actual_surface_point_count == 12 * 16**2
    assert report.hausdorff_distance == pytest.approx(255 * math.sqrt(3))
    assert report.hausdorff_p95 > 440
    assert report.volumetric_iou == report.symmetry_error == 0.5
    assert report.silhouette_breakdown["1,0,0"] == 0.5
    assert report.silhouette_breakdown["1,1,1"] == 1.0
    assert report.elapsed_ms < 1500


def test_lipschitz_pruning_matches_cell_sampler() -> None:
    target = SphereShellField((0.6, -0.3, 0.1), 2.1, 0.7)
    cells = product(*(range(lo, hi + 1) for lo, hi in zip(target.bounds.min, target.bounds.max)))
    counts = [sample_cell_occupancy_mask(target, Vec3(*pos))[1] for pos in cells]
    report = evaluate_shape_fidelity(target, BlockVolume())
    assert report.target_volume == sum(counts) / 16**3
    assert report.target_cell_count == sum(count >= 256 for count in counts)
    assert report.target_surface_point_count > report.actual_surface_point_count == 0
    assert report.deficit_volume == report.target_volume


def test_symmetry_is_declared_and_subvoxel_translation_is_weighted() -> None:
    target = BoxField((0, 0, 0), (1, 1, 1))
    target.symmetry_transforms = ()
    volume = _blocks([tuple(_ORIGIN)])
    report = evaluate_shape_fidelity(target, volume)
    assert report.symmetry_transform_count == report.symmetry_error == 0
    assert report.symmetry_breakdown == {}
    target.symmetry_transforms = ("mirror_x",)
    report = evaluate_shape_fidelity(target, volume, symmetry_center=(0.5 + 1 / 64, 0.5, 0.5))
    assert report.symmetry_transform_count == 1
    assert report.symmetry_breakdown == {"mirror_x": 1 / 32}


@pytest.mark.parametrize("rotate", [False, True], ids=["鏡映", "90度回転"])
def test_rotate_or_reflect_target_and_volume_together(rotate: bool) -> None:
    positions = [(0, 0, 0), (1, 0, 0), (0, 0, 1), (2, 0, 1), (0, 1, 0)]
    target = BoxField((0.25, 0.0, 0.0), (2.75, 1.5, 2.0))
    before = evaluate_shape_fidelity(target, _blocks(positions))
    if rotate:
        field = BoxField((-2.0, 0.0, 0.25), (0.0, 1.5, 2.75))
        cells = [(-z - 1, y, x) for x, y, z in positions]
    else:
        field = BoxField((-2.75, 0.0, 0.0), (-0.25, 1.5, 2.0))
        cells = [(-x - 1, y, z) for x, y, z in positions]
    after = evaluate_shape_fidelity(field, _blocks(cells))
    assert _values(after) == pytest.approx(_values(before), abs=2e-7)
    assert after.normal_bend_mean == pytest.approx(before.normal_bend_mean, abs=2e-7)
    assert after.hausdorff_p95 == before.hausdorff_p95
    assert sorted(after.silhouette_breakdown.values()) == sorted(before.silhouette_breakdown.values())


class _ArchTarget(GeometryField):
    bounds = AABB(Vec3(-1, 0, 0), Vec3(10, 5, 0))
    lipschitz_bound = 1.0
    symmetry_transforms = ("mirror_x", "mirror_z")

    def eval_signed(self, points: np.ndarray) -> np.ndarray:
        x, y, z = points.T
        radial = np.hypot(x - 5, y)
        return np.maximum.reduce((radial - 6, 5 - radial, -y, -z, z - 1))


class _PitchedTarget(GeometryField):
    bounds = AABB(Vec3(-9, -2, -11), Vec3(0, 12, 0))
    lipschitz_bound = 1.0
    symmetry_transforms = ("mirror_x",)

    def eval_signed(self, points: np.ndarray) -> np.ndarray:
        x, y, z = points.T
        top = 0.5 - z
        return np.maximum.reduce((
            -9 - x, x - 1, -11 - z, z - 1,
            (y - top) / math.sqrt(2), (top - 1 - y) / math.sqrt(2),
        ))


def _baseline(shape: str) -> tuple[GeometryField, BlockVolume]:
    volume = BlockVolume()
    if shape == "arch":
        generate_arch(volume, _ORIGIN, 10, 5, smooth_intrados=True, smooth_extrados=True)
        return _ArchTarget(), volume
    if shape == "pitch":
        generate_pitched_plane(volume, _ORIGIN, 10, 12)
        return _PitchedTarget(), volume
    dome = shape.startswith("dome-")
    radius = int(shape.split("-")[1])
    middle = 0 if dome else radius
    height = radius + 1 if dome else 2 * radius + 1
    radii = [math.sqrt(radius**2 - (y - middle)**2) for y in range(height)]
    generate_revolved_shell(volume, _ORIGIN, height, radii, cap_bottom=dome)
    return SphereShellField(
        (0.5, middle + 0.5, 0.5), radius, 1, y_min=0 if dome else None,
    ), volume


def test_tile_seams_preserve_surface_and_contacts(monkeypatch: pytest.MonkeyPatch) -> None:
    target, volume = _baseline("pitch")
    compact = evaluate_shape_fidelity(target, volume)
    monkeypatch.setattr(shape_metrics, "_DENSE_CELL_RATIO", 0)
    tiled = evaluate_shape_fidelity(target, volume)
    assert _values(tiled) == pytest.approx(_values(compact), abs=2e-7)
    assert tiled.target_surface_point_count == compact.target_surface_point_count
    assert tiled.actual_surface_point_count == compact.actual_surface_point_count
    assert tiled.normal_bend_mean == pytest.approx(compact.normal_bend_mean, abs=2e-7)


@pytest.mark.parametrize("shape", _BASELINES)
def test_current_shape_baseline(shape: str) -> None:
    target, volume = _baseline(shape)
    report = evaluate_shape_fidelity(target, volume)
    values = _values(report)
    assert values == _values(evaluate_shape_fidelity(target, volume))
    assert values == pytest.approx(_BASELINES[shape], abs=2e-6)
    for i, name in enumerate(_METRICS):
        value = values[i]
        assert math.isfinite(value) and value >= 0
        if name not in ("chamfer_distance", "hausdorff_distance", "curvature_error"):
            assert value <= 1
    assert 0 < report.volumetric_iou < 1
    assert 0 < report.chamfer_distance <= report.hausdorff_distance
    assert 0 < report.silhouette_min <= report.silhouette_similarity
    assert report.elapsed_ms < 3000
    print(shape, *(f"{value:.8f}" for value in values), f"{report.elapsed_ms:.0f} ms")
