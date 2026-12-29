"""Phase 3 の配置制約と完成形状を、実ブロックの視覚形状から検証する。"""

import json
from collections import Counter
from hashlib import sha256
from itertools import product
from math import radians, sqrt

import numpy as np
import pytest
from scipy.ndimage import binary_erosion, find_objects, label

from test_stage1_p3_geometry_isotropy_and_fields import _diagnose
from test_stage1_p3_solver_multi_objective import _DiagonalWall, _SlopedWall, _horizontal_areas
from test_stage1_solver_parity_and_upgrade import _generate
from worldforge.blockdata.geometry import rasterize_boxes16, visual_shape_for_state
from worldforge.ir.auto_state import AutoStateLinker
from worldforge.ir.constraints import PlacementConstraints
from worldforge.ir.geometry_field import (
    BoxField, CurveSweepField, DeformField, LoftField, SphereShellField, TransformField,
)
from worldforge.ir.primitives import _revolved_surface_field, generate_revolved_shell
from worldforge.ir.shape_solver import SolverRules, VoxelShapeSolver
from worldforge.model.block import BlockState
from worldforge.model.errors import WorldForgeError
from worldforge.model.vec import Vec3
from worldforge.storage.volume import BlockVolume
from worldforge.verify.engine import VerificationEngine
from worldforge.verify.shape_metrics import evaluate_shape_fidelity


HARD_CODES = ("ENVELOPE_GAP", "UNGROUNDED_COMPONENT", "EDGE_OR_POINT_ONLY_CONTACT")
PROFILES = ("precision", "balanced", "smoothness")
NORMAL = PlacementConstraints(normal_placement_only=True)

# Phase 2 (1600388) の座標・BlockState・出典のスナップショット。
LEGACY_DIGESTS = {
    "arch": "4140e67dd57cd363e962c09edc96966eb6afea4a48551a371052dd5358cd3a60",
    "cylinder_wall": "2d24a115e7883db9320a8426e986b5cf71eee80dffae1b348d3afda3ed1667f0",
    "disc_floor": "0420b298ee2a82b8f1b2bc1dec4522018926da103d9b45bf8441588f6f9e1d38",
    "revolved_shell": "ea977ba6bf3a89206c8a4440674f40098ef2de5371a2d4998690032823916fe5",
    "pitched_plane": "9db78f871b4c7f4b948d355ead7a0927064fe75ef626b7b5073eed3a8aba76ec",
    "pitched_join": "36306467f5bf80e1a64e2c4aabf18b5fff2bbd3ef7ac414c651de7e746754e9e",
    "depth_relief": "9e79a7c56da1a71fae9ec6990cd3e96ff447de25413172aa56adcb484f690d7f",
    "profile_extrusion": "b12c8f7bd00a55ced75fc57fdec4af27e8f0a6ee4d0446bb41dc921e2f9fad0a",
}


@pytest.mark.parametrize("kind", LEGACY_DIGESTS)
def test_legacy_matches_phase2_block_states(kind):
    volume = BlockVolume()
    _generate(kind, volume, solver="legacy")
    cells = sorted((tuple(pos), state.to_string(), volume.source_id_at(pos)) for pos, state in volume)
    digest = sha256(json.dumps(cells, separators=(",", ":")).encode()).hexdigest()
    assert digest == LEGACY_DIGESTS[kind]


def assert_supported(volume):
    ground = min(pos.y for pos, _ in volume)
    violations = VerificationEngine().verify(volume, build_id="phase3", revision=1, ground_y=ground).violations
    counts = Counter(item.code for item in violations)
    assert {code: counts[code] for code in HARD_CODES} == dict.fromkeys(HARD_CODES, 0)


def soil_request(block, constraint, volume):
    field = BoxField((0, 0, 0), (2, 1 if block == "dirt" else 15 / 16, 1))
    return VoxelShapeSolver(constraints=PlacementConstraints(**{constraint: True})).solve(
        field, volume, block, source_id="soil", require_placement=True,
    )


@pytest.mark.parametrize("block", ("dirt", "dirt_path", "farmland"))
def test_survival_constraints_accept_or_reject_each_material_atomically(block):
    def preexisting():
        volume = BlockVolume()
        volume.set(Vec3(1, 0, 0), BlockState.parse("dirt"), source_id="soil")
        volume.set(Vec3(2, 0, 0), BlockState.parse("stone"), source_id="protected")
        return volume

    constructible = preexisting()
    soil_request(block, "survival_constructible_only", constructible)
    state = BlockState.parse("farmland[moisture=0]" if block == "farmland" else block)
    expected = {Vec3(x, 0, 0): state for x in range(2)}
    expected[Vec3(2, 0, 0)] = BlockState.parse("stone")
    assert dict(constructible) == expected

    obtainable = preexisting()
    if block == "dirt":
        soil_request(block, "survival_obtainable_only", obtainable)
        assert dict(obtainable) == expected
    else:
        before = [(p, s, obtainable.source_id_at(p), obtainable.attributes(p)) for p, s in obtainable]
        with pytest.raises(WorldForgeError, match=rf"minecraft:{block}.*入手"):
            soil_request(block, "survival_obtainable_only", obtainable)
        assert [(p, s, obtainable.source_id_at(p), obtainable.attributes(p)) for p, s in obtainable] == before


def raster(volume):
    bounds = volume.bounds()
    origin = np.array(tuple(bounds.min))
    x, y, z = bounds.size
    grid = np.zeros((16 * y, 16 * z, 16 * x), dtype=bool)
    for pos, state in volume:
        x, y, z = (np.array(tuple(pos)) - origin) * 16
        rasterize_boxes16(grid, y, z, x, visual_shape_for_state(state).vis_boxes16)
    return grid, origin


def surface_points(grid, origin):
    yzx = np.argwhere(grid & ~binary_erosion(grid))
    return origin + (yzx[:, [2, 0, 1]] + 0.5) / 16


def interior_horizontal_faces(grid):
    core = grid[16:-16]
    return core & ~grid[17:-15], core & ~grid[15:-17]


def rotated_face_metrics(field, volume, *, tower):
    grid, origin = raster(volume)
    points = surface_points(grid, origin)
    if tower:
        local = field._local(points)
        middle = (local[:, 1] > 1) & (local[:, 1] < 6)
        x, z = abs(local[middle, 0]), abs(local[middle, 2])
        distances = np.concatenate((x[z < 1.25] - 2.5, z[x < 1.75] - 2))
    else:
        angle = radians(30)
        normal = np.array([np.sin(angle), 0, np.cos(angle)])
        tangent = np.array([np.cos(angle), 0, -np.sin(angle)])
        wall = points[(points[:, 1] > 1) & (points[:, 1] < 3) & (abs(points @ tangent) < 3.5)]
        distances = abs(wall @ normal) - 1.5
    up, down = interior_horizontal_faces(grid)
    return {
        "plane_rms": float(np.sqrt(np.mean(distances**2))),
        "vertical_step_area": int(up.sum() + down.sum()) / 256,
        "opposing_horizontal_area": int(np.minimum(up.sum(axis=0), down.sum(axis=0)).sum()) / 256,
        "inverted_stair_count": sum(
            state.id.endswith("_stairs") and state.get("half") == "top" for _, state in volume
        ),
    }


def isolated_step_count(volume):
    """上下端の1層を除き、等しい高さと向きで面接続し1ブロック列に収まる踏面を数える。"""
    grid, _ = raster(volume)
    return sum(
        all(span.start // 16 == (span.stop - 1) // 16 for span in patch)
        for faces in interior_horizontal_faces(grid)
        for plane in faces
        if plane.any()
        for patch in find_objects(label(plane)[0])
    )


def contour_distances(field, points):
    signed = field.eval_signed(points)
    step = np.eye(3) / 64
    gradients = np.column_stack([
        (field.eval_signed(points + delta) - field.eval_signed(points - delta)) * 32 for delta in step
    ])
    norm = np.linalg.norm(gradients, axis=1)
    return signed / np.where(norm > 0.25, norm, 1.0)


def solve_shape(field, **options):
    engine = VoxelShapeSolver(**options)
    volume = BlockVolume()
    engine.solve(field, volume, "stone_bricks", source_id="shape")
    return volume, engine.masks


@pytest.mark.parametrize("profile", PROFILES)
def test_vertical_wall_has_no_interior_horizontal_exposure(profile):
    field = _DiagonalWall()
    volume, masks = solve_shape(field, quality_profile=profile)
    assert_supported(volume)
    assert _horizontal_areas(volume, masks) == (0, 0)
    points = surface_points(*raster(volume))
    wall = points[(points[:, 1] > 1) & (points[:, 1] < 5) & (points[:, 2] > 1) & (points[:, 2] < 7)]
    distances = field.eval_signed(wall) / sqrt(1 + 0.414**2)
    side = distances[distances > -1]
    assert np.sqrt(np.mean(side**2)) < 0.6


def test_profiles_reproduce_state_and_trade_accuracy_on_sloped_wall():
    field = _SlopedWall()
    measurements = {}
    for profile in PROFILES:
        volume, masks = solve_shape(field, quality_profile=profile)
        repeat, _ = solve_shape(field, quality_profile=profile)
        assert list(volume) == list(repeat)
        assert_supported(volume)
        iou = evaluate_shape_fidelity(field, volume).volumetric_iou
        folded, horizontal = _horizontal_areas(volume, masks)
        assert 0 <= folded <= horizontal / 2
        measurements[profile] = iou, horizontal
    assert measurements["smoothness"][1] < measurements["precision"][1]
    ious = [iou for iou, _ in measurements.values()]
    assert max(ious) - min(ious) < 0.05


@pytest.mark.parametrize("tower", (True, False), ids=("tower-22.5", "wall-30"))
def test_rotated_vertical_faces_limit_plane_error_and_folded_steps(tower):
    if tower:
        field = TransformField(BoxField((-2.5, 0, -2), (2.5, 7, 2)), yaw=22.5)
    else:
        field = TransformField(BoxField((-5, 0, -1.5), (5, 4, 1.5)), yaw=30)
    volume = BlockVolume()
    VoxelShapeSolver().solve(field, volume, "stone_bricks", source_id="tower" if tower else "wall",
                             role="wall", require_placement=True)
    assert_supported(volume)
    measured = rotated_face_metrics(field, volume, tower=tower)
    assert measured["plane_rms"] < 0.35
    assert measured["vertical_step_area"] == measured["opposing_horizontal_area"] == 0
    assert measured["inverted_stair_count"] == 0

    legacy = BlockVolume()
    VoxelShapeSolver(rules=SolverRules(False, False)).solve(
        field, legacy, "stone_bricks", source_id="shape", role="wall", require_placement=True,
    )
    reference = rotated_face_metrics(field, legacy, tower=tower)
    assert reference["plane_rms"] < (0.28 if tower else 0.27)
    assert measured["plane_rms"] - reference["plane_rms"] < 0.07


@pytest.mark.parametrize("api", (False, True), ids=("analytic", "revolved"))
def test_sphere_axis_exchange_and_conversion_error(api):
    reference = SphereShellField((0.5, 4.5, 0.5), 4, 1)
    if api:
        radii = [sqrt(16 - (y - 4)**2) for y in range(9)]
        field = _revolved_surface_field(Vec3(0, 0, 0), radii, 1, True, True)
        volume = BlockVolume()
        generate_revolved_shell(volume, Vec3(0, 0, 0), 9, radii, solver="surface",
                                cap_top=True, cap_bottom=True)
    else:
        field = reference
        volume, _ = solve_shape(field)
    assert_supported(volume)
    metrics = evaluate_shape_fidelity(reference, volume)
    assert metrics.symmetry_error < 0.14
    assert max(metrics.symmetry_breakdown[axis] for axis in ("rot90_x", "rot90_z")) < 0.25
    shape, sampling, conversion = _diagnose(
        field, reference.eval_signed, volume, [Vec3(x, y, 0) for x, y in product(range(5), range(9))],
    )
    assert 0 <= shape < 0.3
    assert (shape > 0) == api
    assert 0 < sampling < 0.1
    assert sampling < conversion < 0.7


def dome_rim(field, volume, bottom):
    points = surface_points(*raster(volume))
    rim = points[(points[:, 1] >= bottom) & (points[:, 1] < bottom + 2)]
    radial = np.linalg.norm(rim - field._center, axis=1) - field._outer[0]
    excess_slab_volume = 0
    for pos, state in volume:
        if bottom <= pos.y < bottom + 2 and state.id.endswith("_slab"):
            for box in visual_shape_for_state(state).vis_boxes16:
                samples = np.array(list(product(*(range(int(a), int(b)) for a, b in zip(box[:3], box[3:], strict=True)))))
                samples = np.array(tuple(pos)) + (samples + 0.5) / 16
                excess_slab_volume += np.count_nonzero(
                    np.linalg.norm(samples - field._center, axis=1) > field._outer[0]
                )
    return float(np.percentile(radial, 95)), excess_slab_volume / 16**3


def test_dome_bottom_layers_limit_outward_protrusion():
    field = SphereShellField((0.5, 0.5, 0.5), 4, 1, y_min=0)
    volume, _ = solve_shape(field, constraints=NORMAL)
    assert_supported(volume)
    p95, excess = dome_rim(field, volume, 0)
    assert 0 <= p95 < 0.8
    assert 0 <= excess < 8
    assert AutoStateLinker().apply(volume).modified_cells == 0


def loft_contour(field, volume, y_start, y_stop):
    points = surface_points(*raster(volume))
    errors = [
        np.percentile(abs(contour_distances(field, points[(points[:, 1] >= y) & (points[:, 1] < y + 1)])), 95)
        for y in range(y_start, y_stop)
    ]
    return float(np.max(abs(np.diff(errors, n=2)))), sum(
        state.id.endswith("_stairs") and state.get("half") == "top"
        for pos, state in volume if y_start <= pos.y < y_stop
    )


def test_loft_section_transition_limits_contour_acceleration_and_inverted_stairs():
    keys = [{"t": t, "profile": {"type": "circle", "radius": radius}}
            for t, radius in ((0, 3.5), (0.25, 3.5), (0.65, 2), (1, 2))]
    field = LoftField((0, 0, 0), (0, 8, 0), keys)
    volume, _ = solve_shape(field)
    assert_supported(volume)
    acceleration, stairs = loft_contour(field, volume, 1, 7)
    assert acceleration < 0.8
    assert stairs < 24


@pytest.mark.parametrize("mode", ("transport", "upright"))
def test_sweep_helix_contour_through_the_bend(mode):
    path = {"type": "helix", "center": [0, 1, 0], "radius": 2.5, "pitch": 2, "sweep_angle_deg": 160}
    profile = {"type": "rect", "width": 2, "height": 1.25}
    field = CurveSweepField(path, profile, frame_mode=mode)
    other = CurveSweepField(path, profile, frame_mode="upright" if mode == "transport" else "transport")
    volume, _ = solve_shape(field)
    points = surface_points(*raster(volume))
    arc = points[np.linalg.norm(points - field._points[len(field._points) // 2], axis=1) < 1.25]
    assert np.percentile(abs(contour_distances(field, arc)), 95) < 0.85
    assert max(abs(field.eval_signed(arc) - other.eval_signed(arc))) > 0.05


def protrusion_area(field, volume, lo, hi):
    grid, origin = raster(volume)
    area = 0
    for axis in range(3):
        padded = np.pad(grid, [(1, 1) if a == axis else (0, 0) for a in range(3)])
        faces = np.diff(padded, axis=axis)
        coords = np.argwhere(faces)[:, [2, 0, 1]]
        offset = np.full(3, 0.5)
        offset[(1, 2, 0)[axis]] = 0
        points = origin + (coords + offset) / 16
        points = points[(points[:, 1] >= lo) & (points[:, 1] < hi)]
        area += np.count_nonzero(contour_distances(field, points) > 0.25)
    return area / 16**2


def bend_displacement(volume):
    grid, origin = raster(volume)
    return np.array([
        origin[0] + (np.argwhere(grid[layer * 16 + 8])[:, 1].mean() + 0.5) / 16
        for layer in range(grid.shape[0] // 16)
    ])


def bend_errors(volume, length=8, angle_deg=17):
    observed = bend_displacement(volume)
    angle = radians(angle_deg)
    y = np.arange(len(observed)) + 0.5
    phase = np.minimum(y, length - y) / (length / 2)
    weight = phase**3 * (10 + phase * (-15 + 6 * phase))
    expected = length / angle * (np.cos((y / length - 0.5) * angle) - np.cos(angle / 2)) * weight
    chord = np.linspace(observed[0], observed[-1], len(observed))
    return float(np.max(observed - chord)), float(np.sqrt(np.mean((np.diff(observed) - np.diff(expected))**2)))


def test_twist_and_bend_preserve_continuous_surface_and_bowed_displacement():
    column = BoxField((-1.7, 0, -1.2), (1.7, 8, 1.2))
    twist = DeformField(column, "twist", t_start=0, t_end=8, angle_deg=60)
    twisted = BlockVolume()
    VoxelShapeSolver().solve(twist, twisted, "bricks", source_id="twist", role="wall", require_placement=True)
    assert_supported(twisted)
    assert protrusion_area(twist, twisted, 2, 7) < 60
    assert isolated_step_count(twisted) <= 44
    assert evaluate_shape_fidelity(twist, twisted).surface_continuity > 0.30

    column = BoxField((-1.7, 0, -1.2), (1.7, 12, 1.2))
    bend = DeformField(column, "bend", t_start=0, t_end=12, angle_deg=24, direction=[1, 0, 0])
    bent, _ = solve_shape(bend)
    assert_supported(bent)
    displacement, step_error = bend_errors(bent, 12, 24)
    assert displacement > 0.25
    assert step_error < 0.25


def thin_wall_thickness(volume, radius=3.4, width=0.66):
    grid, origin = raster(volume)
    angles = np.linspace(np.pi + 0.25, 2 * np.pi - 0.25, 61)
    offsets = (np.arange(-16, 16) + 0.5) / 16
    directions = np.column_stack((np.cos(angles), np.zeros(len(angles)), -np.sin(angles)))
    rays = directions[:, None, :] * (radius + offsets[None, :, None]) + (0, 1.25, 0)
    indices = np.floor((rays - origin) * 16).astype(int)[:, :, [1, 2, 0]]
    valid = np.all((indices >= 0) & (indices < grid.shape), axis=-1)
    hits = np.zeros(valid.shape, dtype=bool)
    hits[valid] = grid[tuple(indices[valid].T)]
    return float(np.sqrt(np.mean((hits.sum(axis=1) / 16 - width)**2))), float(hits.any(axis=1).mean())


def thin_wall():
    path = {"type": "arc", "center": [0, 1.25, 0], "radius": 3.4, "start_angle_deg": 180, "sweep_angle_deg": 180}
    return CurveSweepField(path, {"type": "rect", "width": 0.66, "height": 2.5})


@pytest.mark.parametrize("decorated", (False, True), ids=("auto", "protected"))
def test_thin_curved_wall_thickness_and_normal_placement(decorated):
    field = thin_wall()
    volume = BlockVolume()
    details = {
        Vec3(3, 2, 0): BlockState.parse("stone_brick_slab[type=bottom]"),
        Vec3(3, 1, 0): BlockState.parse("spruce_trapdoor[facing=south,open=true,half=bottom]"),
    } if decorated else {}
    for pos, state in details.items():
        volume.set(pos, state, source_id="decoration")
    VoxelShapeSolver(constraints=NORMAL).solve(
        field, volume, "stone_bricks", source_id="shape", palette=("cobblestone_wall",),
    )
    assert all(volume.get(pos) == state and volume.source_id_at(pos) == "decoration" for pos, state in details.items())
    assert any(volume.source_id_at(pos) == "shape" for pos, _ in volume)
    rms, continuity = thin_wall_thickness(volume)
    assert rms < 0.55
    assert continuity > 0.9
    assert AutoStateLinker().apply(volume).modified_cells == 0
