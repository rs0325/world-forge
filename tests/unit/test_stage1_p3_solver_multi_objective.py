import os
import subprocess
import sys
from math import floor

import numpy as np
import pytest

from worldforge.ir import shape_solver as solver
from worldforge.ir.constraints import PlacementConstraints
from worldforge.ir.geometry_field import EllipsoidShellField, GeometryField, sample_cell_occupancy_mask
from worldforge.model.block import BlockState
from worldforge.model.errors import WorldForgeError
from worldforge.model.vec import AABB, Vec3
from worldforge.storage.volume import BlockVolume
from worldforge.verify.engine import VerificationEngine
from worldforge.verify.shape_metrics import evaluate_shape_fidelity

_STONE = BlockState.parse("stone_bricks")
_ORIGIN = Vec3(0, 0, 0)


class _DiagonalWall(GeometryField):
    bounds = AABB(Vec3(-6, 0, 0), Vec3(2, 5, 7))
    lipschitz_bound = 2

    def eval_signed(self, points):
        return points[:, 0] + 0.414 * points[:, 2] - 1.12


class _SlopedWall(_DiagonalWall):
    def eval_signed(self, points):
        return super().eval_signed(points) + 0.31 * points[:, 1]


class _DomeRim(GeometryField):
    bounds = AABB(Vec3(-5, 0, -5), Vec3(5, 4, 5))
    lipschitz_bound = 1

    def eval_signed(self, points):
        return np.linalg.norm(points - (0.5, -1.75, 0.5), axis=1) - 3.65


@pytest.fixture
def xor_reference(monkeypatch):
    monkeypatch.setitem(solver._WEIGHTS, "xor", solver.SolverWeights(0, 0, 0, 0, 0, 0))
    return "xor"


def _solve(field, profile="balanced", volume=None, **kwargs):
    volume = BlockVolume() if volume is None else volume
    engine = solver.VoxelShapeSolver(quality_profile=profile)
    engine.solve(field, volume, _STONE, source_id="shape", **kwargs)
    return volume, engine.masks


def _horizontal_areas(volume, masks):
    keys = {pos: masks.key(state) for pos, state in volume}
    faces = solver._FaceTable(masks)
    faces.include([solver._AIR_KEY, *keys.values()])
    areas = []
    for pos, key in keys.items():
        if 1 <= pos.y <= 4:
            neighbors = [faces.rows[keys.get(pos + step, solver._AIR_KEY)] for step in solver._STEPS]
            areas.append(faces.areas(faces.rows[key], neighbors)[:2])
    return int(sum(map(min, areas))), int(sum(map(sum, areas)))


def _slab_excess(field, volume, masks):
    excess = 0
    for pos, state in volume:
        if pos.y == 0 and state.id.endswith("_slab") and state.get("type") != "double":
            target, _ = sample_cell_occupancy_mask(field, pos)
            extra = masks.masks[masks.key(state)] & ~target
            excess += sum(int(word).bit_count() for word in extra)
    return excess


@pytest.mark.parametrize("profile", ("precision", "balanced", "smoothness"))
def test_vertical_wall_preserves_axes_in_every_profile(profile):
    field = _DiagonalWall()
    volume, masks = _solve(field, profile)
    without_axes, _ = _solve(field, profile, rules=solver.SolverRules(preserve_invariant_axes=False))
    for result in (volume, without_axes):
        assert {state.id for _, state in result} == {_STONE.id}
        assert _horizontal_areas(result, masks) == (0, 0)


def test_sloped_wall_profiles_obey_iou_budget(xor_reference):
    field = _SlopedWall()
    reference, masks = _solve(field, xor_reference)
    reference_iou = evaluate_shape_fidelity(field, reference).volumetric_iou
    exposed = {}
    for profile, budget in (("precision", 0.005), ("balanced", 0.020), ("smoothness", 0.050)):
        volume, masks = _solve(field, profile)
        repeat, _ = _solve(field, quality_profile=profile)
        report = evaluate_shape_fidelity(field, volume)
        areas = _horizontal_areas(volume, masks)
        assert dict(volume) == dict(repeat)
        assert report.volumetric_iou >= reference_iou - budget
        exposed[profile] = areas[1]
        print(profile, report.volumetric_iou, areas, report.block_efficiency)
    assert exposed["smoothness"] < exposed["precision"]


def test_dome_rim_removes_horizontal_slab_protrusion(xor_reference):
    field = _DomeRim()
    old, old_masks = _solve(field, xor_reference)
    volume, masks = _solve(field)
    before = _slab_excess(field, old, old_masks)
    after = _slab_excess(field, volume, masks)
    print("ドーム裾のスラブ過剰占有", before, after)
    assert 0 <= after <= before / 2
    assert before > 0
    assert evaluate_shape_fidelity(field, volume).volumetric_iou >= (
        evaluate_shape_fidelity(field, old).volumetric_iou - 0.020
    )


def test_distance_uses_both_sides_and_does_not_keep_fine_samples():
    class Plane(GeometryField):
        bounds = AABB(_ORIGIN, _ORIGIN)

        def eval_signed(self, points):
            return 7 * (points[:, 0] - 0.125)

    target = solver._sample_target(Plane(), _ORIGIN, probe=False)
    assert target.distance.shape == (64,)
    assert target.distance.dtype == np.float32
    assert target.distance.nbytes == 256
    np.testing.assert_allclose(target.distance.reshape(4, 4, 4)[0, 0], (0.0625, 0.25, 0.5, 0.75))


def test_face_table_uses_world_coordinates_and_tracks_internal_stair_faces():
    masks = solver.VoxelShapeSolver().masks
    stairs = masks.key(BlockState.parse("stone_brick_stairs[facing=east,half=bottom,shape=straight]"))
    lower = masks.key(BlockState.parse("stone_brick_slab[type=bottom]"))
    upper = masks.key(BlockState.parse("stone_brick_slab[type=top]"))
    table = solver._FaceTable(masks)
    table.include((stairs, lower))
    table.include((upper, solver._AIR_KEY))
    a, b, c = map(table.rows.__getitem__, (stairs, lower, upper))
    assert table.internal[a][solver.FACE_INDEX["up"]] == 128
    assert table.exposed[solver.FACE_INDEX["east"], b, b] == 0
    assert table.exposed[solver.FACE_INDEX["east"], b, c] == 128
    assert table.xor[2, b, c] == 256
    for key in (stairs, lower, upper):
        assert table.boundaries[table.rows[key]] == solver._face_bits(solver.unpack_occupancy16(masks.masks[key]))


def test_candidate_table_keeps_virtual_wall_and_identical_material_masks():
    engine = solver.VoxelShapeSolver()
    masks = engine.masks
    wall = BlockState.parse("stone_brick_wall")
    actual = engine.linker.resolve_local_state(_ORIGIN, wall, lambda pos: None)
    virtual = engine.linker.resolve_local_state(
        _ORIGIN, wall, lambda pos: wall if pos in {Vec3(-1, 0, 0), Vec3(1, 0, 0)} else None,
    )
    old, connected = masks.key(actual), masks.key(virtual)
    assert old != connected
    target = solver._Target(masks.masks[connected])
    candidates = {actual: old, solver.AIR: solver._AIR_KEY}
    exact_grid = solver.unpack_occupancy16(target.mask).ravel()
    for i, voxel in enumerate(np.flatnonzero(exact_grid)[:10]):
        altered = exact_grid.copy()
        altered[voxel] = False
        mask = solver.pack_occupancy16(altered.reshape(16, 16, 16))
        key = mask.tobytes()
        masks.masks[key], masks.volumes[key] = mask, target.count - 1
        candidates[BlockState.parse(f"test:shape_{i}")] = key
    duplicate = BlockState.parse("test:other_material")
    candidates[duplicate] = candidates[BlockState.parse("test:shape_0")]
    def actual_allows(state, key):
        return key != old

    default = solver._top_candidates(candidates, target, masks, solver.AIR, solver.AIR, {}, actual_allows)
    selected = solver._top_candidates(
        candidates, target, masks, solver.AIR, solver.AIR, {actual: connected}, actual_allows,
    )
    assert actual not in default
    assert set(selected) - set(default) == {actual}
    assert {duplicate, BlockState.parse("test:shape_0")} <= set(selected)
    assert len({candidates[state] for state in default if state != solver.AIR}) == 8
    rays = solver._thickness_rays(np.array([0.0, 1.0, 0.0]))
    slab = masks.key(BlockState.parse("stone_brick_slab[type=bottom]"))
    assert solver._thickness(solver.unpack_occupancy16(target.mask), rays) == pytest.approx(6 / 16)
    assert solver._thickness(solver.unpack_occupancy16(masks.masks[slab]), rays) == 1
    print("仮想接続の壁候補", int(actual in default), int(actual in selected))


def test_quality_does_not_reselect_original_material_outside_role(monkeypatch):
    class LowCeiling(GeometryField):
        bounds = AABB(_ORIGIN, _ORIGIN)

        def eval_signed(self, points):
            return points[:, 1] - 11 / 16

    volume = BlockVolume()
    original = BlockState.parse("stone_brick_slab[type=bottom]")
    glass = BlockState.parse("glass")
    volume.set(_ORIGIN, original, source_id="shape")

    def prefer_original(target, features, keys, neighbor_keys, neighbor_targets, faces, weights, neighbor_normals):
        return np.array([float(key != faces.masks.key(original)) for key in keys])

    monkeypatch.setattr(solver, "_quality_scores", prefer_original)
    _solve(LowCeiling(), volume=volume, role="wall", role_blocks={"wall": glass})
    assert volume.get(_ORIGIN) == glass


def test_lookahead_uses_existing_nonair_neighbor_below_target_threshold(monkeypatch):
    east = Vec3(1, 0, 0)

    class WallEdge(GeometryField):
        bounds = AABB(_ORIGIN, east)

        def eval_signed(self, points):
            x, y, z = points.T
            return np.where(x < 1, y - 11 / 16, np.maximum(y - 1 / 16, z - 0.5))

    field = WallEdge()
    assert sample_cell_occupancy_mask(field, east)[1] == 128
    volume = BlockVolume()
    old = BlockState.parse("oak_slab[type=bottom]")
    volume.set(east, old, source_id="protected")
    engine = solver.VoxelShapeSolver()
    resolve = engine.linker.resolve_local_state
    connections = {}

    def observe(pos, state, get_block, **kwargs):
        resolved = resolve(pos, state, get_block, **kwargs)
        if pos == _ORIGIN and state.id == "minecraft:stone_brick_wall":
            connections[get_block(east).id] = resolved.get("east")
        return resolved

    monkeypatch.setattr(engine.linker, "resolve_local_state", observe)
    engine.solve(field, volume, _STONE, source_id="shape", palette=("stone_brick_wall",))
    assert connections[old.id] == "none"
    assert connections["minecraft:stone_brick_wall"] in {"low", "tall"}
    assert volume.get(east) == old


@pytest.mark.parametrize("missing_face", [None, "north"])
def test_candidate_curvature_matches_target_scale_in_same_normal_field(missing_face):
    def normals(z, x):
        return np.array([np.sqrt(1 - (0.2 * z)**2 - (0.4 * x)**2), 0.2 * z, 0.4 * x])

    # Y 成分は Y に依存せず、Z と X の軸で発散がそれぞれ 0.2 と 0.4 になる。
    samples = np.linspace(-1, 1, 9)
    field = normals(*np.meshgrid(samples, samples, indexing="ij"))
    target_curvature = (np.gradient(field[1], 0.25, axis=0).mean()
                        + np.gradient(field[2], 0.25, axis=1).mean()) / 2
    adjacent = tuple(None if face == missing_face else normals(step.z, step.x)
                     for face, step in zip(solver._FACES, solver._STEPS, strict=True))
    masks = solver.VoxelShapeSolver().masks
    full = masks.key(_STONE)
    neighbors = tuple(solver._AIR_KEY if face == "up" else full for face in solver._FACES)
    features = solver._Features(normals(0, 0), 1, target_curvature)
    scores = solver._quality_scores(
        solver._Target(masks.masks[full]), features, (full,), neighbors, (None,) * 6,
        solver._FaceTable(masks), solver.SolverWeights(0, 0, 0, 1, 0, 0), adjacent,
    )
    assert scores[0] == pytest.approx(0, abs=1e-12)


def test_distance_score_matches_exhaustive_normalized_reference():
    engine = solver.VoxelShapeSolver()
    masks = engine.masks
    slab = masks.key(BlockState.parse("stone_brick_slab[type=bottom]"))
    full = masks.key(_STONE)
    grid = solver.unpack_occupancy16(masks.masks[slab])
    distance = np.linspace(0, 1, 64, dtype=np.float32)
    target = solver._Target(masks.masks[slab], distance=distance)
    features = solver._Features(np.zeros(3), 0, None)
    keys = (solver._AIR_KEY, slab, full)
    table = solver._FaceTable(masks)
    scores = solver._quality_scores(
        target, features, keys, (solver._AIR_KEY,) * 6, (None,) * 6, table,
        solver._WEIGHTS["balanced"], (None,) * 6,
    )
    fine_weights = distance.reshape(4, 4, 4).repeat(4, 0).repeat(4, 1).repeat(4, 2)
    expected = []
    for key in keys:
        actual = solver.unpack_occupancy16(masks.masks[key])
        expected.append((fine_weights[grid & ~actual].sum() + 1.15 * fine_weights[actual & ~grid].sum())
                        / (1.15 * fine_weights.sum()))
    np.testing.assert_allclose(scores, expected, rtol=1e-6)
    assert np.argmin(scores) == 1
    assert np.all((0 <= scores) & (scores <= 1))


def test_hard_constraints_protect_cavity_and_do_not_rank_denied_material():
    shell = EllipsoidShellField((0.5, 0.5, 0.5), (3,) * 3, 1, y_min=0)
    volume, _ = _solve(shell, "smoothness")
    violations = VerificationEngine().verify(volume, build_id="shell", revision=1).violations
    assert not {"ENVELOPE_GAP", "UNGROUNDED_COMPONENT", "EDGE_OR_POINT_ONLY_CONTACT"} & {
        item.code for item in violations
    }
    bed = BlockState.parse("red_bed[part=foot,facing=north,occupied=false]")
    seed = Vec3(*map(floor, shell.protected_interior_points()[0]))
    volume.set(seed, bed, source_id="shape")
    before = dict(volume)
    with pytest.raises(WorldForgeError, match="保護空洞"):
        _solve(shell, "smoothness", volume)
    assert dict(volume) == before
    engine = solver.VoxelShapeSolver(
        constraints=PlacementConstraints(denied_blocks=frozenset({"minecraft:stone_brick_stairs"})),
        quality_profile="smoothness",
    )
    volume = BlockVolume()
    engine.solve(_DiagonalWall(), volume, _STONE, source_id="shape")
    assert len(dict(volume)) > 100
    assert not any(state.id.endswith("_stairs") for _, state in volume)


def test_unknown_protected_neighbor_does_not_block_solver():
    volume = BlockVolume()
    protected = Vec3(1, 2, 2)
    state = BlockState.parse("test:unknown_shape")
    volume.set(protected, state, source_id="protected")
    _solve(_DiagonalWall(), volume=volume)
    assert volume.get(protected) == state
    assert volume.source_id_at(protected) == "protected"
    assert sum(1 for _ in volume) > 100


def test_solver_peak_rss_under_512_mib():
    code = """
import ctypes
import sys
from worldforge.ir.geometry_field import SphereShellField
from worldforge.ir.shape_solver import VoxelShapeSolver
from worldforge.storage.volume import BlockVolume

volume = BlockVolume()
VoxelShapeSolver().solve(SphereShellField((0.5, 8.5, 0.5), 8, 1),
                         volume, 'stone_bricks', source_id='memory')
assert any(iter(volume))
if sys.platform == 'win32':
    class Counters(ctypes.Structure):
        _fields_ = [('cb', ctypes.c_ulong), ('PageFaultCount', ctypes.c_ulong)] + [
            (name, ctypes.c_size_t) for name in ('PeakWorkingSetSize', 'WorkingSetSize',
            'QuotaPeakPagedPoolUsage', 'QuotaPagedPoolUsage', 'QuotaPeakNonPagedPoolUsage',
            'QuotaNonPagedPoolUsage', 'PagefileUsage', 'PeakPagefileUsage')]
    counters = Counters()
    counters.cb = ctypes.sizeof(counters)
    ctypes.windll.kernel32.GetCurrentProcess.restype = ctypes.c_void_p
    handle = ctypes.windll.kernel32.GetCurrentProcess()
    if not ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.c_void_p(handle),
                                                    ctypes.byref(counters), counters.cb):
        raise ctypes.WinError()
    peak = counters.PeakWorkingSetSize
else:
    import resource
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == 'darwin' else 1024)
print(peak)
"""
    process = subprocess.run([sys.executable, "-c", code], env=os.environ.copy(), check=True,
                             capture_output=True, text=True, timeout=180, encoding="utf-8")
    peak = int(process.stdout.strip())
    print(f"Peak RSS {peak / (1024**2):.2f} MiB")
    assert 0 < peak <= 512 * 1024**2
