import math
from itertools import product
from time import perf_counter

import numpy as np
import pytest

from worldforge.blockdata.geometry import rasterize_boxes16, unpack_occupancy16, visual_shape_for_state
from worldforge.ir.compiler import compile_authoring_ir
from worldforge.ir.geometry_field import (
    BoxField, CurveSweepField, DeformField, LoftField, OffsetShellField,
    SphereShellField, sample_cell_occupancy_mask,
)
from worldforge.ir.primitives import _revolved_surface_field, generate_revolved_shell
from worldforge.ir.shape_solver import VoxelShapeSolver
from worldforge.model.errors import WorldForgeError
from worldforge.model.vec import Vec3
from worldforge.storage.volume import BlockVolume
from worldforge.verify.engine import VerificationEngine


_ORIGIN = Vec3(0, 0, 0)
_HARD_CHECKS = {"ENVELOPE_GAP", "UNGROUNDED_COMPONENT", "EDGE_OR_POINT_ONLY_CONTACT"}
_HELIX = dict(type="helix", center=(0, 0, 0), radius=8, pitch=4, sweep_angle_deg=1080)
_PROFILE = dict(type="rect", width=2.4, height=1.2)
_FINE_AXIS = (np.arange(32) + 0.5) / 32
_Y, _Z, _X = np.meshgrid(_FINE_AXIS, _FINE_AXIS, _FINE_AXIS, indexing="ij")
_FINE = np.column_stack((_X.ravel(), _Y.ravel(), _Z.ravel()))


def _diagnose(field, reference, volume, cells):
    """独立参照があれば連続場差を測り、標本化と配置の誤差を別に記録する。"""
    shape_xor = shape_union = sampling = conversion = occupancy = 0
    for cell in cells:
        points = _FINE + cell.to_list()
        continuous = field.eval_signed(points) < 0
        if reference is not None:
            intended = reference(points) < 0
            shape_xor += np.count_nonzero(intended ^ continuous)
            shape_union += np.count_nonzero(intended | continuous)
        coverage = continuous.reshape(16, 2, 16, 2, 16, 2).mean(axis=(1, 3, 5))
        target = unpack_occupancy16(sample_cell_occupancy_mask(field, cell)[0])
        actual = np.zeros((16, 16, 16), dtype=bool)
        state = volume.get(cell)
        if state is not None:
            rasterize_boxes16(actual, 0, 0, 0, visual_shape_for_state(state).vis_boxes16)
        sampling += np.abs(coverage - target).sum()
        conversion += np.count_nonzero(target ^ actual)
        occupancy += np.count_nonzero(target)
    assert occupancy and (reference is None or shape_union)
    return shape_xor / shape_union if reference is not None else None, sampling / occupancy, conversion / occupancy


def _case(kind):
    if kind == "step":
        return [4, 4, 4, 2.5, 2.5, 2.5, 2.5], None
    if kind == "neck":
        return [4, 4, 2.5, 2.5, 4, 4, 4], None
    height = 8 if kind == "even" else 9
    radius = 4.25 if kind == "odd" else 4
    return [math.sqrt(radius**2 - (i + 0.5 - height / 2)**2) for i in range(height)], height / 2


def _piecewise_shell_reference(radii, thickness):
    vertices = np.r_[0, radii[0], radii, radii[-1], 0] + 1j * np.r_[
        0, 0, np.arange(len(radii)) + 0.5, len(radii), len(radii),
    ]

    def evaluate(points):
        x, y, z = points.T
        radial = np.hypot(x - 0.5, z - 0.5)
        point = radial + 1j * y
        inside = np.zeros(len(points), dtype=bool)
        distance = np.full(len(points), np.inf)
        for a, b in zip(vertices[:-1], vertices[1:], strict=True):
            end = b - a
            projection = (point - a) / end
            crossing = (a.imag <= y) & (y < b.imag) & (projection.imag > 0)
            inside |= crossing
            perpendicular = abs(projection.imag) * abs(end)
            distance = np.minimum(distance, np.where(
                (0 <= projection.real) & (projection.real <= 1), perpendicular,
                np.minimum(abs(point - a), abs(point - b)),
            ))
        return np.where(inside, distance - thickness, 1)

    return evaluate


@pytest.mark.parametrize("kind", ("even", "odd", "odd_tip", "step", "neck"))
@pytest.mark.parametrize("thickness", (1.0, 1.5, 2.0))
def test_revolved_surface_diagnostics(kind, thickness):
    radii, middle = _case(kind)
    linear = _revolved_surface_field(_ORIGIN, radii, thickness, True, True)
    pchip = _revolved_surface_field(_ORIGIN, radii, thickness, True, True, interpolation="pchip")
    if middle is not None:
        reference = SphereShellField((0.5, middle, 0.5), 4.25 if kind == "odd" else 4, thickness).eval_signed
    else:
        reference = _piecewise_shell_reference(radii, thickness)
    if middle is not None:
        assert "mirror_y" in linear.symmetry_transforms
    for transform in ("rot90_x", "rot90_z"):
        assert transform not in linear.symmetry_transforms

    measurements = {}
    for method, field in (("linear", linear), ("pchip", pchip)):
        assert field.is_closed_shell
        volume = BlockVolume()
        if method == "linear":
            generate_revolved_shell(
                volume, _ORIGIN, len(radii), radii, solver="surface", thickness=thickness,
                cap_bottom=True, cap_top=True,
            )
        else:
            VoxelShapeSolver().solve(field, volume, "stone_bricks", source_id="pchip")
        report = VerificationEngine().verify(volume, build_id=method, revision=1, ground_y=0)
        assert not (_HARD_CHECKS & {item.code for item in report.violations})
        assert all(volume.get(Vec3(*map(math.floor, seed))) is None
                   for seed in field.protected_interior_points())
        cells = [Vec3(x, y, 0) for x, y in product(range(5), range(len(radii)))]
        measurements[method] = _diagnose(field, reference, volume, cells)
    print(kind, thickness, measurements)
    assert 0 < measurements["linear"][1] < 0.1
    assert 0 < measurements["linear"][2] < 0.65
    if middle is None:
        assert measurements["linear"][0] < 1e-4 < measurements["pchip"][0]
    else:
        assert measurements["linear"][0] < 0.3


def test_revolved_axis_exchange_requires_spatial_symmetry():
    cylinder = _revolved_surface_field(_ORIGIN, [2.5] * 5, 1, True, True)
    assert "mirror_y" in cylinder.symmetry_transforms
    assert {"rot90_x", "rot90_z"}.isdisjoint(cylinder.symmetry_transforms)
    samples = [math.sqrt(2.5**2 - t**2) for t in (-2, -1, 0, 1, 2)]
    sphere = _revolved_surface_field(_ORIGIN, samples, 1, True, True)
    assert {"rot90_x", "rot90_z"} <= set(sphere.symmetry_transforms)


@pytest.mark.parametrize("kind", ("step", "neck"))
def test_interpolation_preserves_knots_and_linear_preserves_corners(kind):
    radii, _ = _case(kind)
    heights = 0.5 + np.arange(len(radii))
    observed = {}
    for method in ("linear", "pchip"):
        field = _revolved_surface_field(_ORIGIN, radii, 1, True, True, interpolation=method)
        ys = np.linspace(heights[0], heights[-1], (len(radii) - 1) * 64 + 1)
        index = np.minimum(np.searchsorted(heights, ys, side="right") - 1, len(radii) - 2)
        lower = np.minimum(np.asarray(radii)[index], np.asarray(radii)[index + 1])
        upper = np.maximum(np.asarray(radii)[index], np.asarray(radii)[index + 1])
        lo, hi = lower - 0.25, upper + 0.25
        for _ in range(32):
            mid = (lo + hi) / 2
            points = np.column_stack((0.5 + mid, ys, np.full_like(ys, 0.5)))
            outside = field.eval_interior_cavity(points) >= 1
            lo, hi = np.where(outside, lo, mid), np.where(outside, mid, hi)
        observed[method] = (lo + hi) / 2
        assert observed[method][::64] == pytest.approx(radii, abs=1e-8)
        assert np.all(observed[method] >= lower - 1e-8)
        assert np.all(observed[method] <= upper + 1e-8)
    assert observed["linear"] == pytest.approx(np.interp(ys, heights, radii), abs=1e-8)
    rounding = abs(observed["pchip"] - observed["linear"]).max()
    print(kind, "PCHIP の最大半径差", rounding)
    assert 0.14 < rounding < 0.15


def test_revolved_meridian_distance_and_end_conditions():
    radii = [4, 4, 3, 2, 1, 0]
    field = _revolved_surface_field(_ORIGIN, radii, 1.5, True, False)
    points = np.array([[0.5, 1.5, 0.5], [3, 3, 0.5], [0.5, 5.75, 0.5], [0.75, 5.75, 0.5]])
    cavity = field.eval_interior_cavity(points)
    assert cavity[0] == 0
    assert cavity[1] == pytest.approx(1.5)
    assert np.all(field.eval_signed(points[2:]) >= 0)
    assert field.is_closed_shell
    assert field.eval_signed(np.array([[0.51, 5.5, 0.5]]))[0] > 0
    open_tube = _revolved_surface_field(_ORIGIN, [4] * 6, 1.5, False, True)
    assert not open_tube.is_closed_shell
    assert open_tube.eval_interior_cavity(points[:1] - (0, 1.5, 0))[0] == -2.5
    # y + r = 5.5 の直線部分では法線に沿った 1.5 ブロックで内面に当たる。
    surface = np.array([[2.5, 3.5, 0.5]])
    normal = np.array([[1, 1, 0]]) / math.sqrt(2)
    assert field.eval_interior_cavity(surface - 1.5 * normal)[0] == pytest.approx(0, abs=1e-12)


def _dense_candidates(field, points):
    delta = points[:, None, :] - field._points[:-1]
    chord = np.clip(np.einsum("ijk,jk->ij", delta, field._edges) / field._lengths**2, 0, 1)
    distance = np.linalg.norm(delta - chord[..., None] * field._edges, axis=2)
    rows, segments = np.nonzero(distance <= np.maximum(field._radius, distance.min(axis=1, keepdims=True)))
    return rows, segments, chord[rows, segments]


@pytest.mark.parametrize("path,closed,profile", (
    (_HELIX, False, _PROFILE),
    (_HELIX, False, dict(type="ellipse", radii=(1.2, 0.6))),
    (dict(type="arc", center=(0, 0, 0), radius=5), True, _PROFILE),
    (dict(type="polyline", points=((0, 0, 0), (1, 2, 0), (4, 3, 0), (4, 4, 1))), False, _PROFILE),
))
def test_sweep_aabb_matches_exhaustive(path, closed, profile, monkeypatch):
    field = CurveSweepField(path, profile, closed=closed, twist_deg=23, scale=(1.2, 0.8))
    points = np.random.default_rng(98).uniform((-20, -10, -20), (20, 20, 20), (10000, 3))
    points = np.vstack((points, field._points, (field._points[:-1] + field._points[1:]) / 2))
    start = perf_counter()
    actual = field.eval_signed(points)
    pruned = perf_counter() - start
    monkeypatch.setattr(field, "_segment_candidates", lambda batch: _dense_candidates(field, batch))
    start = perf_counter()
    expected = field.eval_signed(points)
    exhaustive = perf_counter() - start
    np.testing.assert_array_equal(actual, expected)
    print(path["type"], "総当たり・枝刈り", exhaustive, pruned)


def test_upright_frames_keep_helix_floor_level_and_cross_vertical_continuously():
    field = CurveSweepField(_HELIX, _PROFILE, frame_mode="upright")
    segments = np.arange(len(field._edges))
    f = np.full((len(segments), 1), 0.5)
    tangent = (field._tangents[:-1] + field._tangents[1:]) / 2
    u = field._section_u(tangent, segments, f)
    assert not np.any(u[:, 1])
    assert np.all(np.cross(u, tangent)[:, 1] > 0)
    path = dict(type="polyline", points=((0, 0, 0), (1, 3, 0), (1, 6, 0), (0, 9, 0)))
    vertical = CurveSweepField(path, _PROFILE, frame_mode="upright")
    f = np.linspace(0, 1, 501)[:, None]
    tangent = (1 - f) * vertical._tangents[1] + f * vertical._tangents[2]
    u = vertical._section_u(tangent, np.ones(len(f), dtype=int), f)
    u -= (u * tangent).sum(axis=1, keepdims=True) * tangent / (tangent**2).sum(axis=1, keepdims=True)
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    assert np.linalg.norm(np.diff(u, axis=0), axis=1).max() < 0.05
    assert np.isfinite(vertical.eval_signed(np.array([[1, 4.5, 0], [0, 4.5, 0]]))).all()


def test_upright_authoring_ir_compiles():
    sweep = {
        "type": "curve_sweep", "frame_mode": "upright", "profile": _PROFILE,
        "path": {"type": "polyline", "points": [[0, 1, 0], [3, 2, 0], [5, 3, 2]]},
    }
    part = {"id": "ramp", "type": "shape.geometry", "host": "floor", "props": {"geometry": sweep}}
    ir = {"buildings": [{"id": "house", "size": [9, 9], "stories": [{"id": "s1", "height": 6, "parts": [part]}]}]}
    compiled = compile_authoring_ir(ir)
    assert any("ramp" in (compiled.volume.source_id_at(pos) or "") for pos, _ in compiled.volume)
    sweep["frame_mode"] = "invalid"
    with pytest.raises(WorldForgeError, match="frame_mode"):
        compile_authoring_ir(ir)


def test_upright_keeps_horizontal_heading_for_nearly_vertical_tangents():
    directions = []
    for run in (-0.1, -0.499, -0.501, -0.51):
        field = CurveSweepField(
            dict(type="polyline", points=((0, 0, 0), (run, 10, 0))), _PROFILE, frame_mode="upright",
        )
        tangent = field._tangents[:1]
        u = field._section_u(tangent, np.array([0]), np.array([[0.5]]))
        u /= np.linalg.norm(u, axis=1, keepdims=True)
        up = np.cross(u, tangent)
        assert up[0, 1] > 0
        directions.append(u[0])
    np.testing.assert_allclose(np.diff(directions, axis=0), 0, atol=1e-12)

    path = dict(type="polyline", points=((0, 0, 0), (-0.1, 10, 0), (-1.2, 20, 0)))
    crossing = CurveSweepField(path, _PROFILE, frame_mode="upright")
    f = np.linspace(0, 1, 101)[:, None]
    tangent = (1 - f) * crossing._tangents[0] + f * crossing._tangents[1]
    u = crossing._section_u(tangent, np.zeros(len(f), dtype=int), f)
    assert np.hypot(tangent[0, 0], tangent[0, 2]) < 0.05 < np.hypot(tangent[-1, 0], tangent[-1, 2])
    assert np.all(np.cross(u, tangent)[:, 1] > 0)
    np.testing.assert_allclose(u / np.linalg.norm(u, axis=1, keepdims=True),
                               np.tile([0, 0, -1], (len(f), 1)), atol=1e-12)

    vertical = CurveSweepField(
        dict(type="polyline", points=((0, 0, 0), (0, 10, 0))), _PROFILE, frame_mode="upright",
    )
    np.testing.assert_allclose(
        vertical._section_u(vertical._tangents[:1], np.array([0]), np.array([[0.5]])), [[0, 0, 1]],
    )


def test_loft_sweep_and_bend_mask_diagnostics():
    loft = LoftField((0, 0, 0), (0, 6, 0), [
        {"t": 0, "profile": {"type": "circle", "radius": 1.25}},
        {"t": 1, "profile": {"type": "circle", "radius": 2.0}},
    ])

    def cone(points):
        x, y, z = points.T
        return np.maximum.reduce((np.hypot(x, z) - (1.25 + y / 8), -y, y - 6))

    sweep = CurveSweepField(dict(type="polyline", points=((0, 1, 0), (6, 1, 0))), _PROFILE)

    def prism(points):
        x, y, z = points.T
        return np.maximum.reduce((-x, x - 6, abs(y - 1) - 0.6, abs(z) - 1.2))

    shell = OffsetShellField(BoxField((-2, 0, -2), (2, 12, 2)), 1)
    bend = DeformField(shell, "bend", t_start=0, t_end=12, angle_deg=20, direction=(1, 0, 0))
    points = np.array([[0, -1, 0], [0, 0, 0], [0, 6, 0], [0, 12, 0], [0, 13, 0]], dtype=float)
    displacement = bend._displacement(points)
    np.testing.assert_array_equal(displacement[[0, 1, 3, 4]], 0)
    curvature = math.radians(20) / 12
    sagitta = (1 - math.cos(6 * curvature)) / curvature
    assert displacement[2, 0] == pytest.approx(sagitta)
    section = np.array([(x, 6, z) for x, z in product(np.linspace(-2.5, 3, 32), repeat=2)])
    np.testing.assert_allclose(bend.eval_signed(section), shell.eval_signed(section - (sagitta, 0, 0)), atol=1e-9)
    for edge, toward in ((0, 1), (12, -1)):
        offsets = toward * np.array((0.01, 0.005))
        moved = abs(bend._displacement(np.column_stack((offsets * 0, edge + offsets, offsets * 0)))[:, 0])
        assert moved[1] < moved[0] / 8
    seeds = np.asarray(bend.protected_interior_points())
    assert np.all(bend.eval_interior_cavity(seeds) < 0)
    samples = np.random.default_rng(98).uniform((-3, -1, -3), (3, 13, 3), size=(300, 3))
    warped = samples + bend._displacement(samples)
    np.testing.assert_allclose(bend._inverse(warped), samples, atol=1e-9)
    for level in (0, 0.5):
        selected = warped[shell.eval_signed(samples) < level]
        lo, hi = bend._positive_extent(level)
        assert np.all((selected >= lo) & (selected <= hi))
    lo, hi = bend.extent
    assert bend.bounds.contains(Vec3(*map(math.floor, lo)))
    assert bend.bounds.contains(Vec3(*(math.ceil(v) - 1 for v in hi)))
    with pytest.raises(ValueError, match="曲げ半径"):
        DeformField(shell, "bend", t_start=0, t_end=2, angle_deg=180)
    with pytest.raises(ValueError, match="ヤコビアン"):
        DeformField(shell, "bend", t_start=0, t_end=12, angle_deg=55)

    for field, reference, cells in (
        (loft, cone, (Vec3(1, 1, 0), Vec3(1, 5, 0))),
        (sweep, prism, (Vec3(1, 0, 1), Vec3(4, 1, 0))),
        (bend, None, (Vec3(2, 6, 0), Vec3(-2, 4, 0))),
    ):
        volume = BlockVolume()
        VoxelShapeSolver().solve(field, volume, "stone_bricks", source_id="diagnostic")
        errors = _diagnose(field, reference, volume, cells)
        print(type(field).__name__, errors)
        if reference is not None:
            assert errors[0] == 0
        else:
            assert errors[0] is None
        assert 0 < errors[1] < 0.1
        assert 0 < errors[2] < 1


def test_bend_preserves_fractional_inverse_for_integer_points():
    shell = BoxField((-2, 0, -2), (2, 12, 2))
    bend = DeformField(shell, "bend", t_start=0, t_end=12, angle_deg=20, direction=(1, 0, 0))
    points = np.array([[0, 6, 0], [2, 6, 0], [3, 6, 0], [0, 12, 0]], dtype=np.int64)
    curvature = math.radians(20) / 12
    sagitta = (1 - math.cos(6 * curvature)) / curvature
    expected = points - np.array([[sagitta, 0, 0]] * 3 + [[0, 0, 0]])
    np.testing.assert_allclose(bend._inverse(points), expected, atol=1e-9)
    np.testing.assert_allclose(bend.eval_signed(points), shell.eval_signed(expected), atol=1e-9)
    assert bend._displacement(points)[0, 0] == pytest.approx(sagitta)


def test_bend_inverse_rejects_nonconvergence(monkeypatch):
    field = DeformField(BoxField((-1, 0, -1), (1, 12, 1)), "bend", t_start=0, t_end=12, angle_deg=20)
    monkeypatch.setattr(field, "_displacement", lambda points: np.column_stack((
        np.where(points[:, 0] == 0, 1, 0), np.zeros((len(points), 2)),
    )))
    with pytest.raises(WorldForgeError, match="逆写像が収束しません"):
        field.eval_signed(np.array([[0, 6, 0]]))
