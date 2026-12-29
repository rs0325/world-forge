from dataclasses import replace
from math import floor, sqrt

import numpy as np
import pytest

from worldforge.ir import shape_solver as solver
from worldforge.ir.auto_state import AutoStateLinker
from worldforge.ir.constraints import PlacementConstraints
from worldforge.ir.geometry_field import (
    BoxField, EllipsoidShellField, GeometryField, SphereShellField, sample_cell_occupancy_mask,
)
from worldforge.ir.primitives import generate_revolved_shell
from worldforge.ir.schema import ClearanceReservation
from worldforge.model.block import BlockState
from worldforge.model.vec import AABB, Vec3
from worldforge.storage.volume import BlockVolume
from worldforge.verify.engine import VerificationEngine

_ORIGIN = Vec3(0, 0, 0)
_EAST = Vec3(1, 0, 0)
_UP = Vec3(0, 1, 0)
_STONE = BlockState.parse("stone_bricks")
_HARD_CODES = {"ENVELOPE_GAP", "UNGROUNDED_COMPONENT", "EDGE_OR_POINT_ONLY_CONTACT"}


class _ThinCurve(GeometryField):
    bounds = AABB(_ORIGIN, _EAST)

    def eval_signed(self, points):
        x, y, z = points.T
        return np.maximum(np.abs(z - 0.583 + 0.195 * (x - 1)**2 - 0.292 * (x - 1)) - 0.272,
                          y - 1.044 + 0.0215 * (x - 1))


class _Corner(GeometryField):
    bounds = AABB(_ORIGIN, _EAST)

    def eval_signed(self, points):
        x, y, z = points.T
        high = np.where(x < 1, np.maximum(0.296 - x, 0.604 - z), 0.323 - z)
        return np.minimum(y - 0.698, high)


class _Stack(GeometryField):
    bounds = AABB(_ORIGIN, _UP)

    def eval_signed(self, points):
        x, y, z = points.T
        return x - 0.65 - 0.2 * np.abs(y - 1) + 0.5 * (z - 0.5)


def _solve(field, *, profile="balanced", palette=(), volume=None, constraints=None, **kwargs):
    volume = BlockVolume() if volume is None else volume
    engine = solver.VoxelShapeSolver(
        quality_profile=profile, constraints=constraints or PlacementConstraints(normal_placement_only=True),
    )
    result = engine.solve(field, volume, _STONE, source_id="shape", palette=palette, **kwargs)
    return volume, result


def _pair_comparison(monkeypatch, field, **kwargs):
    with monkeypatch.context() as patch:
        patch.setattr(solver, "_PAIR_PASSES", 0)
        singles, single_result = _solve(field, **kwargs)
    paired, result = _solve(field, **kwargs)
    assert result.pair_updates == 1
    assert result.neighborhood_energy_delta < single_result.neighborhood_energy_delta - 1e-9
    assert dict(singles) != dict(paired)
    assert AutoStateLinker().apply(paired).modified_cells == 0
    return singles, paired


def test_thin_curve_connects_two_walls_together(monkeypatch):
    # 旧ルールで、初期配置の階段をペア更新で接続済みの塀に置き換える経路を検証する。
    before, after = _pair_comparison(
        monkeypatch, _ThinCurve(), profile="smoothness", palette=("stone_brick_wall",),
        rules=solver.SolverRules(preserve_invariant_axes=False, prefer_solid_thin_wall=False),
    )
    assert all(not state.id.endswith("_wall") for _, state in before)
    assert after.get(_ORIGIN).id.endswith("_wall") and after.get(_ORIGIN).get("east") == "low"
    assert after.get(_EAST).id.endswith("_wall") and after.get(_EAST).get("west") == "low"
    default, _ = _solve(_ThinCurve(), profile="smoothness", palette=("stone_brick_wall",))
    assert dict(default) == dict(after)


def test_normal_placement_resolves_corner_from_a_pair(monkeypatch):
    before, after = _pair_comparison(monkeypatch, _Corner(), palette=("stone_brick_stairs",))
    assert all(not state.id.endswith("_stairs") for _, state in before)
    assert after.get(_ORIGIN).get("shape") == "straight"
    assert after.get(_EAST).get("shape") == "inner_right"
    default, _ = _solve(_Corner())
    assert default.get(_EAST).get("shape") != "inner_right"


def test_vertical_stair_pair_is_replaced_by_continuous_full_masks(monkeypatch):
    before, after = _pair_comparison(monkeypatch, _Stack(), profile="smoothness")
    assert all(before.get(pos).id.endswith("_stairs") for pos in (_ORIGIN, _UP))
    masks = solver.VoxelShapeSolver().masks
    assert all(masks.key(after.get(pos)) == solver._FULL_KEY for pos in (_ORIGIN, _UP))


def test_trial_resolves_wall_below_a_changed_upper_connection():
    linker = AutoStateLinker()
    upper, upper_east = _UP, _UP + _EAST
    volume = BlockVolume()
    wall = BlockState.parse("stone_brick_wall")
    for pos in (_ORIGIN, _EAST, upper):
        volume.set(pos, wall)
    linker.apply(volume)
    states = dict(volume)
    states[upper_east] = solver.AIR
    snapshot = states.copy()
    trial = solver._resolve_trial({upper_east: wall}, states, states.get, linker.resolve_local_state)
    assert trial is not None
    assert trial[upper].get("east") == "low"
    assert trial[_ORIGIN].get("east") == "tall"
    assert states == snapshot
    assert linker.apply(volume).modified_cells == 0


def test_nonconvergent_trial_does_not_write_any_part(monkeypatch):
    states = dict.fromkeys((_ORIGIN, _EAST), solver.AIR)
    fence = BlockState.parse("oak_fence[east=false]")

    def oscillating(pos, state, read):
        if pos == _ORIGIN:
            return state.with_property("east", "true" if state.get("east") == "false" else "false")
        return state

    monkeypatch.setattr(solver, "_PASSES", 3)
    assert solver._resolve_trial(dict.fromkeys(states, fence), states, states.get, oscillating) is None
    assert states == dict.fromkeys(states, solver.AIR)


def test_sampled_empty_repair_target_forbids_protrusion():
    field = BoxField((3, 0, 0), (4, 1, 1))
    mask, count = sample_cell_occupancy_mask(field, _ORIGIN)
    assert count == 0 and mask is not solver._EMPTY
    target = solver._Target(mask)
    np.testing.assert_array_equal(solver._distant_mask(target), solver._FULL)


def test_normal_placement_keeps_external_locked_stair_and_preexisting_connection():
    volume = BlockVolume()
    locked = BlockState.parse("stone_brick_stairs[facing=east,half=bottom,shape=inner_right]")
    remote = Vec3(8, 0, 0)
    fence = BlockState.parse("oak_fence[east=true]")
    volume.set(_EAST, locked, source_id="external")
    volume.set(remote, fence, source_id="external")
    _solve(BoxField((0, 0, 0), (1, 1, 1)), volume=volume, locked_positions=(_EAST,))
    assert volume.get(_ORIGIN) is not None
    assert volume.get(_EAST) == locked and volume.get(remote) == fence
    assert AutoStateLinker().apply(volume, locked_positions=(_EAST,), target_positions=(_ORIGIN,)).modified_cells == 0


def test_fractional_symmetry_does_not_allow_a_pair_to_break_a_lattice_mirror(monkeypatch):
    class MirroredCorner(GeometryField):
        bounds = AABB(Vec3(0, 0, -1), Vec3(1, 0, 1))
        extent = ((0, 0, -1), (1.5, 1, 2))
        symmetry_transforms = ("mirror_z", "mirror_x")

        def eval_signed(self, points):
            x, y, z = points.T
            local_z = np.where(z > .5, z - 1, -z)
            return np.maximum(_Corner().eval_signed(np.column_stack((x, y, local_z))), .5 - abs(z - .5))

    field = MirroredCorner()
    monkeypatch.setattr(solver, "_COORDINATE_PASSES", 0)
    monkeypatch.setitem(solver._WEIGHTS, "balanced", replace(solver._WEIGHTS["balanced"], iou_loss=1))
    masks = solver.VoxelShapeSolver().masks
    slab = BlockState.parse("stone_brick_slab[type=bottom]")
    slab_key = masks.key(slab)
    tried = False

    def one_side(updates, states, read, resolve):
        nonlocal tried
        if all(pos.z == 1 for pos in updates):
            assert all(not np.any(masks.masks[slab_key] & ~masks.masks[masks.key(states[pos])])
                       for pos in updates)
            tried = True
            return dict.fromkeys(updates, slab)
        return None

    def prefer_slab(target, features, keys, neighbors, neighbor_targets, faces, weights, normals):
        return np.array([1.0 if len(keys) == 1 and key == slab_key else 3.0 for key in keys])

    monkeypatch.setattr(solver, "_resolve_trial", one_side)
    monkeypatch.setattr(solver, "_quality_scores", prefer_slab)
    volume, result = _solve(field)
    mirror = solver._repair_symmetry_group(field)[1]
    assert tried and result.pair_updates == 0
    for pos, state in volume:
        transformed = solver._transform_mask(masks.masks[masks.key(state)], mirror)
        other = volume.get(mirror.apply(pos))
        assert transformed == masks.key(other)


def test_ground_anchor_is_kept_by_the_first_single_cell_update(monkeypatch):
    class Column(BoxField):
        def protected_interior_points(self):
            return ((.5, 3.5, .5),)

    calls = []

    def verify_shell(self, field, volume, source_id, clearances, seeds, read, targets, candidates, apply):
        calls.append(read(_ORIGIN))

    def prefer_air(target, features, keys, neighbors, neighbor_targets, faces, weights, normals):
        return np.array([0.0 if key == solver._AIR_KEY else 1.0 for key in keys])

    monkeypatch.setattr(solver.VoxelShapeSolver, "_seal_shell", verify_shell)
    monkeypatch.setattr(solver, "_quality_scores", prefer_air)
    monkeypatch.setitem(solver._WEIGHTS, "balanced", replace(solver._WEIGHTS["balanced"], iou_loss=1))
    monkeypatch.setattr(solver, "_COORDINATE_PASSES", 0)
    monkeypatch.setattr(solver, "_PAIR_PASSES", 0)
    volume, _ = _solve(Column((0, .4, 0), (1, 4, 1)), require_airtight=True)
    assert calls and not solver._is_air(calls[0])
    assert all(not solver._is_air(state) for state in calls) and volume.get(_ORIGIN) is not None


def test_pair_edges_reuse_partner_independent_lookahead(monkeypatch):
    class ThreeCells(_ThinCurve):
        bounds = AABB(_ORIGIN, Vec3(2, 0, 0))

    center = _EAST
    resolve_state = AutoStateLinker.resolve_local_state
    generic_probes = 0
    edges = set()

    def count_generic(self, pos, state, read, **kwargs):
        nonlocal generic_probes
        if pos == center and read.__name__ == "virtual_read" and state.id.endswith("_wall"):
            generic_probes += 1
        return resolve_state(self, pos, state, read, **kwargs)

    def no_updates(updates, states, read, resolve):
        edges.add(frozenset(updates))
        return None

    monkeypatch.setattr(AutoStateLinker, "resolve_local_state", count_generic)
    monkeypatch.setattr(solver, "_resolve_trial", no_updates)
    monkeypatch.setattr(solver, "_COORDINATE_PASSES", 0)
    with monkeypatch.context() as patch:
        patch.setattr(solver, "_PAIR_PASSES", 0)
        _solve(ThreeCells(), profile="smoothness", palette=("stone_brick_wall",))
    baseline = generic_probes
    monkeypatch.setattr(solver, "_PAIR_PASSES", 1)
    _solve(ThreeCells(), profile="smoothness", palette=("stone_brick_wall",))
    assert len([edge for edge in edges if center in edge]) == 2
    assert generic_probes - 2 * baseline == 1


def test_fallback_keeps_protected_cells_and_locked_stair():
    field = BoxField((-3.0, -0.1, -3.0), (4.0, 0.9, 4.0))
    volume = BlockVolume()
    locked = BlockState.parse("stone_brick_stairs[facing=east,half=bottom,shape=inner_right]")
    fixtures = {
        _ORIGIN: (locked, "shape"),
        _EAST: (BlockState.parse("red_bed"), "shape"),
        Vec3(0, 0, 1): (BlockState.parse("chest"), "shape"),
        Vec3(-2, 0, 0): (BlockState.parse("glass"), "external"),
        Vec3(0, 0, -1): (BlockState.parse("gold_block"), "shape"),
    }
    for pos, (state, owner) in fixtures.items():
        volume.set(pos, state, source_id=owner)
    reserved = Vec3(1, 0, 1)
    _solve(
        field, volume=volume, locked_positions=(_ORIGIN,), block_entity_positions=(Vec3(0, 0, -1),),
        clearances=(ClearanceReservation("air", "opening", AABB(reserved, reserved)),),
        constraints=PlacementConstraints(denied_blocks=frozenset({"minecraft:stone_brick_slab"})),
    )
    assert volume.get(reserved) is None
    for pos, (state, owner) in fixtures.items():
        assert volume.get(pos) == state
        assert volume.source_id_at(pos) == owner
    assert all(not state.id.endswith("_slab") for _, state in volume)
    assert len(volume) > len(fixtures)


def test_pair_does_not_change_external_fence_connection():
    volume = BlockVolume()
    west = Vec3(-1, 0, 0)
    fence = BlockState.parse("oak_fence[east=false,north=false,south=false,west=false,waterlogged=false]")
    volume.set(west, fence, source_id="external")
    field = _ThinCurve()
    _solve(field, volume=volume, profile="smoothness", palette=("stone_brick_wall",))
    assert volume.get(west) == fence
    assert AutoStateLinker().apply(volume).modified_cells == 0


def test_physics_keeps_support_for_external_torch():
    volume = BlockVolume()
    volume.set(_ORIGIN, _STONE, source_id="shape")
    torch = BlockState.parse("torch")
    volume.set(_UP, torch, source_id="external")
    field = BoxField((0, 0, 0), (1, 0.4, 1))
    constraints = PlacementConstraints(respect_physics=True)
    _solve(field, volume=volume, constraints=constraints)
    state = volume.get(_ORIGIN)
    assert state is not None
    assert volume.get(_UP) == torch
    assert constraints.allows_candidate(torch, solver.VoxelShapeSolver().index, neighbors={"down": state})


@pytest.mark.parametrize("dome", (False, True), ids=("sphere", "dome"))
def test_closed_shell_accepts_a_symmetry_orbit(dome):
    center = (0.5, 3.5, 0.5)
    if dome:
        field = EllipsoidShellField(center, (3,) * 3, 1, y_min=3.5)
    else:
        field = SphereShellField(center, 3, 1)
    volume, result = _solve(field)
    assert result.orbit_updates > 0
    assert result.neighborhood_energy_delta < -1e-9
    assert AutoStateLinker().apply(volume).modified_cells == 0


def test_fractional_symmetry_with_external_obstruction_uses_individual_cells():
    field = EllipsoidShellField((0.25, 3.5, 0.5), (3,) * 3, 1, y_min=3.5)
    volume = BlockVolume()
    protected = Vec3(-2, 4, -2)
    volume.set(protected, _STONE, source_id="external")
    assert any(np.any(offset != np.rint(offset)) for _, offset in solver._symmetry_generators(field))
    _, result = _solve(field, volume=volume)
    assert result.orbit_updates == 0
    assert volume.get(protected) == _STONE and volume.source_id_at(protected) == "external"
    assert AutoStateLinker().apply(volume).modified_cells == 0


def test_shell_rolls_back_when_repair_erases_the_orbit_improvement(monkeypatch):
    field = SphereShellField((0.5, 3.5, 0.5), 3, 1)
    with monkeypatch.context() as patch:
        patch.setattr(solver, "_COORDINATE_PASSES", 0)
        patch.setattr(solver, "_PAIR_PASSES", 0)
        baseline, _ = _solve(field)
    seal = solver.VoxelShapeSolver._seal_shell
    undo = {pos: baseline.get(pos) for pos in (Vec3(0, 1, 0), Vec3(0, 5, 0))}
    assert [state.get("type") for state in undo.values()] == ["bottom", "top"]
    attempted = False

    def restore_slabs(engine, field, volume, source_id, clearances, seeds, read, targets, candidates, apply):
        nonlocal attempted
        seal(engine, field, volume, source_id, clearances, seeds, read, targets, candidates, apply)
        if apply.__name__ == "apply_repair" and all(read(pos) == _STONE for pos in undo):
            assert apply(undo, commit=True)
            seal(engine, field, volume, source_id, clearances, seeds, read, targets, candidates, apply)
            attempted = True

    monkeypatch.setattr(solver.VoxelShapeSolver, "_seal_shell", restore_slabs)
    volume, result = _solve(field)
    assert attempted
    assert dict(volume) == dict(baseline)
    assert result.orbit_updates == 0
    assert result.neighborhood_energy_delta == 0


@pytest.mark.parametrize(("radius", "profile"), ((4, "precision"), (6, "balanced"), (8, "smoothness")))
@pytest.mark.parametrize("api", ("analytic", "revolved"))
def test_shell_profiles_are_deterministic_and_stable(monkeypatch, radius, profile, api):
    def generate():
        if api == "analytic":
            field = SphereShellField((0.5, radius + 0.5, 0.5), radius, 1)
            volume, result = _solve(field, profile=profile)
            seeds = tuple(Vec3(*map(floor, point)) for point in field.protected_interior_points())
            assert all(solver._is_air(volume.get(pos)) for pos in seeds)
            assert result.neighborhood_energy_delta <= 0
            return volume

        volume = BlockVolume()
        radii = [sqrt(radius**2 - (y + 0.5 - radius)**2) for y in range(2 * radius)]
        solve = solver.VoxelShapeSolver.solve

        def select_profile(engine, *args, **kwargs):
            return solve(engine, *args, quality_profile=profile, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(solver.VoxelShapeSolver, "solve", select_profile)
            generate_revolved_shell(
                volume, _ORIGIN, len(radii), radii, cap_top=True, cap_bottom=True, solver="surface",
                constraints=PlacementConstraints(normal_placement_only=True),
            )
        assert solver._is_air(volume.get(Vec3(0, radius, 0)))
        return volume

    volume = generate()
    assert dict(volume) == dict(generate())
    findings = VerificationEngine().verify(volume, build_id="shell", revision=1, ground_y=0).violations
    assert not {item.code for item in findings} & _HARD_CODES
    assert AutoStateLinker().apply(volume).modified_cells == 0
