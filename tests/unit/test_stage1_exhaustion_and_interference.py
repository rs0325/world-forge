"""段階1の候補枯渇と既存建築との干渉を検証する。"""

from itertools import product

import numpy as np
import pytest

from test_shape_solver_airtight_and_constraints import _verify_air
from test_stage1_multiscale_and_revision import ExtrudedSlope, HARD_CODES, hard_counts, occupied
from worldforge.blockdata.geometry import rasterize_boxes16, unpack_occupancy16
from worldforge.blockdata.index import default_block_index
from worldforge.ir.auto_state import AutoStateLinker
from worldforge.ir.constraints import PlacementConstraints
from worldforge.ir.geometry_field import (
    BoxField, CurveSweepField, DifferenceField, OffsetShellField, SphereShellField, TransformField,
    UnionField, sample_cell_occupancy_mask,
)
from worldforge.ir.schema import ClearanceReservation
from worldforge.ir.shape_solver import VoxelShapeSolver
from worldforge.model.block import BlockState
from worldforge.model.errors import WorldForgeError
from worldforge.model.transform import DIRECTIONS
from worldforge.model.vec import AABB, Vec3
from worldforge.storage.volume import BlockVolume, CellAttributes


_MATERIALS = ("stone_bricks", "oak_planks", "cut_copper")
_SHAPES = ("wall", "diagonal", "curved", "slope", "dome", "plate")
_CONNECTED = ("_wall", "_fence", "_fence_gate", "_pane")
_HOST = CellAttributes(role="wall", element="original", face="south", owner="house", source="survey")
_SOURCE = "extension"


def shape_fields():
    return {
        "wall": BoxField((0, 0, 0), (5, 2.5, 1)),
        "diagonal": TransformField(BoxField((-3, 0, -1), (3, 2.5, 1)), yaw=30),
        "curved": CurveSweepField(
            {"type": "arc", "center": [0, 1.25, 0], "radius": 3.4,
             "start_angle_deg": 0, "sweep_angle_deg": 120},
            {"type": "rect", "width": 1.5, "height": 2.5},
        ),
        "slope": ExtrudedSlope(False),
        "dome": SphereShellField((0, 0, 0), 4, 1, y_min=0),
        "plate": BoxField((0, 0.32, 0), (4, 0.68, 3)),
    }


def denied_variants(index, material, variants):
    family = index.get(f"minecraft:{material}").family_variants
    settings = PlacementConstraints()
    states = [BlockState.parse(family[variant]) for variant in variants]
    return frozenset(state.id for state in states) | frozenset(
        settings.copper_variant(state, index).id for state in states
    )


def combined_constraints(index, material):
    return PlacementConstraints(
        survival_obtainable_only=True, survival_constructible_only=True,
        normal_placement_only=True, survival_state_only=True, respect_physics=True,
        use_degrading_blocks=False,
        denied_blocks=denied_variants(index, material, ("stairs",)),
        denied_tags=frozenset({"minecraft:wool"}),
    )


def snapshot(volume):
    return {pos: (state, volume.attributes(pos), volume.source_id_at(pos)) for pos, state in volume}


def put(volume, pos, spec, source="house", attrs=_HOST):
    volume.set(pos, BlockState.parse(spec), attrs, source_id=source)


@pytest.fixture(scope="module")
def index():
    return default_block_index("26.4.1")


@pytest.fixture(scope="module", params=(("slab",), ("stairs",), ("slab", "stairs")),
                ids=("no-slab", "no-stairs", "no-slab-or-stairs"))
def restricted_solver(request, index):
    return VoxelShapeSolver(index=index, constraints=PlacementConstraints(
        denied_blocks=frozenset().union(*(denied_variants(index, block, request.param) for block in _MATERIALS)),
    ))


@pytest.fixture(scope="module")
def solver(index):
    return VoxelShapeSolver(index=index, constraints=PlacementConstraints(respect_physics=True))


def invariant_violations(field, cells, index):
    violations = 0
    for pos, state in cells.items():
        ideal = unpack_occupancy16(sample_cell_occupancy_mask(field, pos)[0])
        actual = np.zeros((16, 16, 16), dtype=bool)
        rasterize_boxes16(actual, 0, 0, 0, index.visual_shape(state).vis_boxes16)
        violations += sum(
            np.array_equal(np.take(ideal, [0] * 16, axis=axis), ideal)
            and not np.array_equal(np.take(actual, [0] * 16, axis=axis), actual)
            for axis in range(3)
        )
    return violations


@pytest.mark.parametrize("material", _MATERIALS)
@pytest.mark.parametrize("shape", _SHAPES)
def test_candidates_exhaustion_keeps_shape_axes_and_dome_airtight(restricted_solver, index, material, shape):
    field = shape_fields()[shape]
    volume = BlockVolume()
    restricted_solver.solve(field, volume, material, source_id=_SOURCE)
    cells = occupied(volume)
    assert cells
    assert {state.id for state in cells.values()}.isdisjoint(restricted_solver.constraints.denied_blocks)
    assert not any(state.get("type") == "double" or state.id.endswith(_CONNECTED) for state in cells.values())
    assert invariant_violations(field, cells, index) == 0

    if shape in ("wall", "diagonal", "curved"):
        layers = [{(p.x, p.z): s for p, s in cells.items() if p.y == y} for y in range(3)]
        assert layers[0] and layers[0] == layers[1]
        assert layers[2].keys() == layers[0].keys()
    if shape == "slope":
        for x, y in product(range(8), range(4)):
            assert len({cells.get(Vec3(x, y, z)) for z in range(4)}) == 1, (x, y)
    if shape == "plate":
        assert cells.keys() == {Vec3(x, 0, z) for x, z in product(range(4), range(3))}
        assert len(set(cells.values())) == 1
    if shape == "dome":
        _verify_air(field, volume)


@pytest.mark.parametrize("material", _MATERIALS)
def test_all_constraints_together(index, material):
    constraints = combined_constraints(index, material)
    solver = VoxelShapeSolver(index=index, constraints=constraints)
    volume = BlockVolume()
    solver.solve(shape_fields()["slope"], volume, material, source_id=_SOURCE, palette=("white_wool", "barrier"))
    cells = occupied(volume)
    assert cells
    assert not constraints.allows_candidate(BlockState.parse("white_wool"), index)
    for pos, state in cells.items():
        neighbors = {face: cells[pos + step] for face, step in DIRECTIONS.items() if pos + step in cells}
        assert constraints.allows_candidate(state, index, neighbors=neighbors), (pos, state)
        assert state.get("type") != "double"
    if material == "cut_copper":
        assert all(state.id.startswith("minecraft:waxed_cut_copper") for state in cells.values())
    assert AutoStateLinker().apply(volume).modified_cells == 0
    assert hard_counts(volume) == dict.fromkeys(HARD_CODES, 0)


def rollback_scene(solver, protection):
    field = OffsetShellField(BoxField((0, 0, 0), (5, 5, 5)), 1)
    volume = BlockVolume()
    leak = Vec3(0, 2, 2)
    repairable = Vec3(4, 2, 2)
    for xyz in product(range(5), repeat=3):
        pos = Vec3(*xyz)
        if (0 in xyz or 4 in xyz) and pos not in (leak, repairable):
            put(volume, pos, "stone_bricks")
    put(volume, leak, "air", attrs=CellAttributes(role="vent", owner="house"))
    put(volume, repairable, "air", source="survey", attrs=CellAttributes(role="opening"))
    put(volume, Vec3(2, 0, 2), "chiseled_stone_bricks", source="foundation")

    options = {}
    if protection == "reservation":
        options["clearances"] = (ClearanceReservation("house", "circulation", AABB(leak, leak)),)
    if protection == "lock":
        options["locked_positions"] = (leak,)
    if protection == "entity":
        options["block_entity_positions"] = (leak,)
    if protection == "candidates":
        denied = denied_variants(solver.index, "stone_bricks", ("slab", "stairs")) | {"minecraft:stone_bricks"}
        solver = VoxelShapeSolver(index=solver.index, constraints=PlacementConstraints(denied_blocks=denied))
    return solver, field, volume, leak, repairable, options


@pytest.mark.parametrize("protection", ("reservation", "lock", "entity", "candidates"))
def test_failed_seal_preserves_states_attributes_and_sources(solver, protection):
    blocked, field, volume, leak, repairable, options = rollback_scene(solver, protection)
    before = snapshot(volume)
    with pytest.raises(WorldForgeError, match="保護空洞へ外気が到達|漏洩シーム"):
        blocked.solve(field, volume, "stone_bricks", source_id=_SOURCE, **options)
    assert snapshot(volume) == before

    solver.solve(field, volume, "stone_bricks", source_id=_SOURCE)
    assert {leak, repairable} <= occupied(volume).keys()
    _verify_air(field, volume)


def carve_scene(solver):
    wall = BlockVolume()
    for x, y, z in product(range(7), range(4), range(2)):
        put(wall, Vec3(x, y, z), "stone_bricks", source=f"house.course{y}")
    opening = BoxField((2, 0, 0), (5, 2.5, 2))
    before = snapshot(wall)
    solver.solve(opening, wall, "stone_bricks", source_id=_SOURCE, carve_only=True,
                 editable_source_ids=("house.course0", "house.course1", "house.course2"))
    return wall, before


def test_carve_only_opens_existing_wall_across_its_depth(solver):
    wall, before = carve_scene(solver)
    remaining = occupied(wall)
    removed = {Vec3(x, y, z) for x, y, z in product(range(2, 5), range(2), range(2))}
    assert remaining.keys() == before.keys() - removed
    assert all((wall.attributes(pos), wall.source_id_at(pos)) == before[pos][1:] for pos in remaining)
    lintel = {Vec3(x, 2, z) for x, z in product(range(2, 5), range(2))}
    assert all(remaining[pos].id == "minecraft:stone_brick_slab" and remaining[pos].get("type") == "top"
               for pos in lintel)
    assert all(remaining[pos] == before[pos][0] for pos in remaining.keys() - lintel)
    assert all(remaining.get(Vec3(x, y, 0)) == remaining.get(Vec3(x, y, 1))
               for x, y in product(range(7), range(4)))


def protected_scene(solver):
    volume = BlockVolume()
    for x, z in product(range(9), range(3)):
        put(volume, Vec3(x, 0, z), "oak_planks")
    corner = Vec3(0, 1, 0)
    put(volume, corner, "stone_brick_stairs[facing=north,half=bottom,shape=straight,waterlogged=false]", "fixtures")
    put(volume, Vec3(0, 1, 1), "stone_brick_stairs[facing=east,half=bottom,shape=straight,waterlogged=false]", "fixtures")
    put(volume, Vec3(2, 1, 0), "stone_brick_wall", "fixtures")
    put(volume, Vec3(3, 1, 0), "stone_bricks", "fixtures")
    put(volume, Vec3(4, 1, 0), "glass_pane", "fixtures")
    put(volume, Vec3(6, 1, 0), "oak_log[axis=y]")
    put(volume, Vec3(6, 2, 0), "torch", "fixtures")
    put(volume, Vec3(8, 1, 2), "oak_log[axis=y]")
    entity = Vec3(7, 1, 0)
    put(volume, entity, "note_block[instrument=harp,note=12,powered=false]")
    reserve = Vec3(5, 1, 1)
    put(volume, reserve, "air", attrs=CellAttributes(role="walkway", owner="house"))
    clearance = ClearanceReservation("house", "circulation", AABB(reserve, reserve))
    AutoStateLinker().apply(volume)
    assert volume.get(corner).get("shape") == "inner_right"
    before = snapshot(volume)
    extension = DifferenceField(
        BoxField((0, 1, 0), (9, 2, 3)),
        BoxField((8, 1, 2), (9, 2, 3)),
    )
    solver.solve(extension, volume, "oak_planks", source_id=_SOURCE, preserve_host=True,
                 editable_source_ids=("house",), clearances=(clearance,), locked_positions=(corner,),
                 block_entity_positions=(entity,))
    return volume, before, corner


def test_preserve_host_with_protected_connections_and_clearance(solver):
    volume, before, _ = protected_scene(solver)
    after = snapshot(volume)
    assert {pos: after[pos] for pos in before} == before
    new = after.keys() - before.keys()
    assert new
    assert all(after[pos][2] == _SOURCE for pos in new)


def test_extension_connects_to_stone_pillars_without_changing_protected_cells(solver):
    volume = BlockVolume()
    for x, z in product(range(8), range(5)):
        put(volume, Vec3(x, 0, z), "stone_bricks")
    for x, y in product((0, 3, 7), range(1, 4)):
        put(volume, Vec3(x, y, 1), "stone_bricks")

    corner = Vec3(3, 1, 3)
    put(volume, corner, "stone_brick_stairs[facing=north,half=bottom,shape=straight]", "fixtures")
    for pos in (Vec3(3, 1, 4), Vec3(7, 1, 3)):
        put(volume, pos, "stone_brick_stairs[facing=east,half=bottom,shape=straight]", "fixtures")
    protected_wall = Vec3(6, 2, 1)
    protected_pane = Vec3(1, 3, 1)
    put(volume, protected_wall, "stone_brick_wall", "fixtures")
    put(volume, protected_pane, "glass_pane", "fixtures")
    put(volume, Vec3(5, 1, 2), "stone_bricks")
    put(volume, Vec3(5, 2, 2), "torch", "fixtures")

    linker = AutoStateLinker()
    linker.apply(volume)
    assert volume.get(corner).get("shape") == "inner_right"
    assert volume.get(protected_wall).get("east") == "low"
    assert volume.get(protected_pane).get("west") == "true"
    before = snapshot(volume)

    options = dict(source_id=_SOURCE, preserve_host=True, locked_positions=(corner,))
    solver.solve(BoxField((1, 1, 1.4375), (3, 3, 1.5625)), volume, "glass_pane", **options)
    solver.solve(BoxField((4, 1, 1.25), (7, 2, 1.75)), volume, "stone_brick_wall", **options)
    for x in (3, 7):
        step = UnionField(
            BoxField((x, 1, 2), (x + 1, 1.5, 3)),
            BoxField((x, 1.5, 2), (x + 1, 2, 2.5)),
        )
        if x == 7:
            step = UnionField(step, BoxField((7.5, 1.5, 2.5), (8, 2, 3)))
        solver.solve(step, volume, "stone_brick_stairs", **options)

    after = snapshot(volume)
    assert {pos: after[pos] for pos in before} == before
    new = after.keys() - before.keys()
    for x, direction in ((1, "west"), (2, "east")):
        for y in (1, 2):
            pos = Vec3(x, y, 1)
            assert pos in new
            state = after[pos][0]
            assert state.id == "minecraft:glass_pane"
            assert state.get(direction) == "true"
    for x, direction in ((4, "west"), (6, "east")):
        pos = Vec3(x, 1, 1)
        assert pos in new
        state = after[pos][0]
        assert state.id == "minecraft:stone_brick_wall"
        assert state.get(direction) in ("low", "tall")
    for x, shape in ((3, "straight"), (7, "inner_right")):
        pos = Vec3(x, 1, 2)
        assert pos in new
        state = after[pos][0]
        assert state.id == "minecraft:stone_brick_stairs"
        assert state.get("facing") == "north"
        assert state.get("shape") == shape
    assert all(after[pos][2] == _SOURCE for pos in new)

    assert linker.apply(volume, locked_positions=(corner,)).modified_cells == 0
    assert snapshot(volume) == after
