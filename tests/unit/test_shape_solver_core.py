"""連続占有マスクによる配置選択と、後段への階段ロック伝播を検証する。"""

from itertools import product

import numpy as np
import pytest

from worldforge.blockdata.geometry import occupancy_xor_counts, pack_occupancy16, rasterize_boxes16
from worldforge.blockdata.index import default_block_index
from worldforge.bridge import BlockOp, LiveFusionWorkflow, SimulatedMinecraftBridge, UndoJournal
from worldforge.bridge.diff import AIR, is_air
from worldforge.ir import DistrictBuildingSpec, FusedBuildingPlacement, PlotSpec, compile_authoring_ir
from worldforge.ir import primitives
from worldforge.ir.auto_state import AutoStateLinker
from worldforge.ir.constraints import PlacementConstraints
from worldforge.ir.geometry_field import (
    BoxField, GeometryField, SphereField, SphereShellField, sample_cell_occupancy_mask,
)
from worldforge.ir.schema import ClearanceReservation
from worldforge.ir.shape_solver import VoxelShapeSolver
from worldforge.model.block import BlockState
from worldforge.model.vec import AABB, Vec3
from worldforge.storage.volume import BlockVolume, CellAttributes, RegionVolume

_ORIGIN = Vec3(0, 0, 0)
_STONE = BlockState.of("stone_bricks")


class _Boxes(GeometryField):
    def __init__(self, bounds, boxes):
        self.bounds = bounds
        self.boxes = np.asarray(boxes)

    def eval_signed(self, points):
        distances = np.maximum(
            self.boxes[:, :3] - points[:, None, :], points[:, None, :] - self.boxes[:, 3:],
        )
        return distances.max(axis=2).min(axis=1)


def _state_field(states):
    index = default_block_index()
    boxes = [
        tuple(np.asarray(box) / 16 + tuple(pos) * 2)
        for pos, state in states.items()
        for box in index.visual_shape(state).vis_boxes16
    ]
    return _Boxes(AABB.from_points(states), boxes)


@pytest.mark.parametrize("volume_class", [BlockVolume, RegionVolume])
def test_keep_replace_add_remove_inside_bounds(volume_class):
    bounds = AABB(_ORIGIN, Vec3(4, 0, 0))
    volume = volume_class() if volume_class is BlockVolume else volume_class(bounds)
    expected = (Vec3(0, 0, 0), Vec3(1, 0, 0), Vec3(2, 0, 0), Vec3(3, 0, 0))
    kept, replaced, added, removed = expected
    volume.set(kept, _STONE, CellAttributes(role="wall"), source_id="shape")
    volume.set(replaced, _STONE, source_id="old")
    volume.set(removed, _STONE, source_id="old")
    field = _Boxes(bounds, [
        (0, 0, 0, 1, 1, 1), (1, 0, 0, 2, 0.5, 1), (2, 0, 0, 3, 1, 1),
    ])

    result = VoxelShapeSolver().solve(field, volume, _STONE, source_id="shape", editable_source_ids={"old"})

    assert (result.maintained_cells, result.replaced_cells, result.added_cells, result.carved_cells) == tuple(
        (pos,) for pos in expected
    )
    assert volume.attributes(kept).role == "wall"
    assert volume.get(replaced).get("type") == "bottom"
    assert volume.get(added) == _STONE and is_air(volume.get(removed))
    assert volume.attributes(added).element == volume.attributes(replaced).element == "basic_shape"
    assert volume.source_id_at(replaced) == "shape"


@pytest.mark.parametrize("shape", ["outer_left", "inner_right"])
def test_isolated_corners_are_locked(shape):
    stair = BlockState.of("stone_brick_stairs", facing="east", half="bottom", shape=shape)
    volume = BlockVolume()
    result = VoxelShapeSolver().solve(_state_field({_ORIGIN: stair}), volume, _STONE, source_id="shape")
    assert result.locked_stair_positions == {_ORIGIN}
    placed = volume.get(_ORIGIN)
    assert default_block_index().visual_shape(placed).vis_boxes16 == default_block_index().visual_shape(stair).vis_boxes16
    assert AutoStateLinker().apply(volume, locked_positions=result.locked_stair_positions).modified_cells == 0


@pytest.mark.parametrize("mode", [
    {"constraints": PlacementConstraints(normal_placement_only=True)},
    {"constraints": PlacementConstraints(survival_state_only=True)},
    {"allow_strict_states": False},
])
def test_connected_modes_replace_isolated_corners(mode):
    stair = BlockState.of("stone_brick_stairs", facing="east", half="bottom", shape="outer_left")
    volume = BlockVolume()
    result = VoxelShapeSolver(**mode).solve(_state_field({_ORIGIN: stair}), volume, _STONE, source_id="shape")
    assert not result.locked_stair_positions
    assert not is_air(volume.get(_ORIGIN))
    assert volume.get(_ORIGIN).get("shape") in (None, "straight")
    assert AutoStateLinker().apply(volume).modified_cells == 0


def test_non_strict_resolves_a_corner_after_placing_the_adjacent_stair():
    east = Vec3(1, 0, 0)
    authored = {
        _ORIGIN: BlockState.of("stone_brick_stairs", facing="east", half="bottom", shape="outer_left"),
        east: BlockState.of("stone_brick_stairs", facing="north", half="bottom", shape="straight"),
    }
    volume = BlockVolume()
    result = VoxelShapeSolver(allow_strict_states=False).solve(
        _state_field(authored), volume, _STONE, source_id="shape",
    )
    assert not result.locked_stair_positions
    assert volume.get(_ORIGIN).get("shape") == "outer_left"
    assert AutoStateLinker().apply(volume).modified_cells == 0


@pytest.mark.parametrize("text", [
    "stone_brick_wall", "stone_brick_slab[type=top]", "oak_trapdoor[facing=west,open=true]",
    "oak_fence", "glass_pane",
])
def test_non_strict_uses_thin_and_connectable_shapes(text):
    state = BlockState.parse(text)
    authored = BlockVolume()
    authored.set(_ORIGIN, state)
    if state.id.endswith(("_wall", "_fence", "_pane")):
        authored.set(Vec3(1, 0, 0), state)
    AutoStateLinker().apply(authored)
    volume = BlockVolume()
    VoxelShapeSolver(allow_strict_states=False).solve(
        _state_field(dict(authored)), volume, _STONE, source_id="shape", palette=(state,),
    )
    assert dict(volume).keys() == dict(authored).keys()
    assert all(volume.get(pos).id == state.id for pos, state in authored)
    index = default_block_index()
    assert all(index.visual_shape(volume.get(pos)).vis_boxes16 == index.visual_shape(st).vis_boxes16
               for pos, st in authored)
    assert AutoStateLinker().apply(volume).modified_cells == 0


@pytest.mark.parametrize("shell", [False, True])
def test_sphere_and_shell_preserve_grid_symmetries(shell):
    field = SphereShellField((0.5, 0.5, 0.5), 2.6, 0.75) if shell else SphereField((0.5, 0.5, 0.5), 2.6)
    volume = BlockVolume()
    VoxelShapeSolver().solve(field, volume, _STONE, source_id="shape")
    assert is_air(volume.get(_ORIGIN)) == shell
    lo, hi = field.bounds.min, field.bounds.max
    side = hi.x - lo.x + 1
    grid = np.zeros((side * 16,) * 3, dtype=bool)
    for pos, state in volume:
        x, y, z = (pos - lo) * 16
        rasterize_boxes16(grid, y, z, x, default_block_index().visual_shape(state).vis_boxes16)
    assert grid.any()
    np.testing.assert_array_equal(grid, np.rot90(grid, axes=(1, 2)))
    np.testing.assert_array_equal(grid, grid[:, :, ::-1])
    # 赤道のセル自体が鏡映不変になるのは、最小誤差の候補に不変な形状がある場合に限る。
    equator = (side // 2) * 16
    np.testing.assert_array_equal(grid[:equator], grid[equator + 16:][::-1])


def test_diagonal_and_unbounded_thin_layer():
    class _Diagonal(GeometryField):
        bounds = AABB(_ORIGIN, _ORIGIN)
        lipschitz_bound = np.sqrt(2)

        def eval_signed(self, points):
            return points[:, 0] + points[:, 1] - 1.25

    solver = VoxelShapeSolver()
    volume = BlockVolume()
    solver.solve(_Diagonal(), volume, _STONE, source_id="diagonal")
    assert volume.get(_ORIGIN).id == "minecraft:stone_brick_stairs"

    # 最初のプローブが通る 1/16 の隙間で分かれた二枚の薄い層。
    thin = _Boxes(AABB(_ORIGIN, _ORIGIN), [
        (0, 0, 0, 1, 1 / 16, 1), (0, 2 / 16, 0, 1, 3 / 16, 1),
    ])
    solver.solve(thin, volume, "oak_trapdoor", source_id="thin", editable_source_ids={"diagonal"})
    assert volume.get(_ORIGIN).id == "minecraft:oak_trapdoor"
    assert volume.get(_ORIGIN).get("half") == "bottom"


def test_support_and_removal_of_support_in_same_solve():
    upper = Vec3(0, 1, 0)
    field = _Boxes(AABB(_ORIGIN, upper), [(0, 1, 0, 1, 2, 1)])
    volume = BlockVolume()
    volume.set(_ORIGIN, _STONE, source_id="shape")
    solver = VoxelShapeSolver(constraints=PlacementConstraints(respect_physics=True))
    result = solver.solve(field, volume, "sand", source_id="shape")
    assert result.carved_cells == (_ORIGIN,)
    assert is_air(volume.get(upper))

    volume.set(_ORIGIN, _STONE, source_id="terrain")
    solver.solve(field, volume, "sand", source_id="shape")
    assert volume.get(upper).id == "minecraft:sand"


def test_support_profile_requires_the_top_of_a_slab():
    up = Vec3(0, 1, 0)
    lantern = BlockState.of("lantern", hanging="false", waterlogged="false")
    field = _state_field({up: lantern})
    solver = VoxelShapeSolver(constraints=PlacementConstraints(respect_physics=True))
    volume = BlockVolume()
    volume.set(_ORIGIN, BlockState.of("stone_brick_slab", type="bottom"), source_id="terrain")
    solver.solve(field, volume, lantern, source_id="shape")
    assert is_air(volume.get(up))
    volume.set(_ORIGIN, BlockState.of("stone_brick_slab", type="top"), source_id="terrain")
    solver.solve(field, volume, lantern, source_id="shape")
    assert volume.get(up) == lantern


@pytest.mark.parametrize(("dependent", "pos"), [
    (BlockState.of("sand"), Vec3(0, 1, 0)),
    (BlockState.of("wall_torch", facing="east"), Vec3(1, 0, 0)),
])
def test_preserves_support_of_foreign_blocks_outside_field(dependent, pos):
    volume = BlockVolume()
    volume.set(_ORIGIN, _STONE, source_id="shape")
    volume.set(pos, dependent, source_id="foreign")
    empty = _Boxes(AABB(_ORIGIN, _ORIGIN), [(0, 0, 0, 1, 0, 1)])
    solver = VoxelShapeSolver(constraints=PlacementConstraints(respect_physics=True))

    result = solver.solve(empty, volume, "obsidian", source_id="shape")

    assert result.maintained_cells == (_ORIGIN,)
    assert volume.get(_ORIGIN) == _STONE
    assert volume.get(pos) == dependent
    assert volume.source_id_at(pos) == "foreign"


@pytest.mark.parametrize("remove", [False, True])
def test_placement_leaves_foreign_fence_connections_unchanged(remove):
    fence_pos = Vec3(1, 0, 0)
    free_pos = Vec3(0, 0, 2)
    volume = BlockVolume()
    volume.set(fence_pos, BlockState.of("oak_fence"), source_id="foreign")
    if remove:
        volume.set(_ORIGIN, _STONE, source_id="shape")
    linker = AutoStateLinker()
    linker.apply(volume)
    fence = volume.get(fence_pos)
    field = _state_field({free_pos: _STONE} if remove else {_ORIGIN: _STONE, free_pos: _STONE})
    field.bounds = AABB(_ORIGIN, free_pos)

    VoxelShapeSolver(allow_strict_states=False).solve(field, volume, _STONE, source_id="shape")

    assert volume.get(free_pos) == _STONE
    assert volume.get(fence_pos) == fence
    assert linker.apply(volume).modified_cells == 0


def test_tie_break_keeps_minimum_xor_for_symmetric_layers():
    field = _Boxes(AABB(_ORIGIN, _ORIGIN), [(0, 0, 0, 1, 3 / 16, 1), (0, 13 / 16, 0, 1, 1, 1)])
    volume = BlockVolume()
    VoxelShapeSolver().solve(field, volume, "oak_trapdoor", source_id="shape")

    state = volume.get(_ORIGIN)
    assert state is not None and state.id == "minecraft:oak_trapdoor"
    visual = np.zeros((16, 16, 16), dtype=bool)
    rasterize_boxes16(visual, 0, 0, 0, default_block_index().visual_shape(state).vis_boxes16)
    target, count = sample_cell_occupancy_mask(field, _ORIGIN)
    assert count == 1536
    assert occupancy_xor_counts(target, pack_occupancy16(visual)[None, :]).item() == 768


@pytest.mark.parametrize(("degrading", "expected"), [
    (False, "minecraft:waxed_copper_block"), (True, "minecraft:copper_block"),
])
def test_copper_switch_and_deny(degrading, expected):
    field = BoxField((0, 0, 0), (1, 1, 1))
    volume = BlockVolume()
    VoxelShapeSolver(constraints=PlacementConstraints(use_degrading_blocks=degrading)).solve(
        field, volume, "copper_block", source_id="shape",
    )
    assert volume.get(_ORIGIN).id == expected

    constraints = PlacementConstraints(
        use_degrading_blocks=degrading, denied_blocks=frozenset({expected}),
    )
    VoxelShapeSolver(constraints=constraints).solve(field, volume, "copper_block", source_id="shape")
    assert volume.get(_ORIGIN).id != expected


@pytest.mark.parametrize("constraints", [
    PlacementConstraints(survival_obtainable_only=True),
    PlacementConstraints(survival_constructible_only=True),
    PlacementConstraints(denied_tags=frozenset({"minecraft:dragon_immune"})),
])
def test_candidate_pool_excludes_bedrock_by_survival_and_tag(constraints):
    field = BoxField((0, 0, 0), (1, 1, 1))
    volume = BlockVolume()
    VoxelShapeSolver(constraints=constraints).solve(
        field, volume, "bedrock", source_id="shape", palette=(_STONE,),
    )
    assert volume.get(_ORIGIN) == _STONE


def test_foreign_reserved_and_block_entity_cells_survive():
    volume = BlockVolume()
    foreign, clear, chest, nbt, reserved, cleared, empty, named_air = (Vec3(i, 0, 0) for i in range(8))
    for pos in (foreign, clear, nbt, reserved, cleared):
        volume.set(pos, _STONE, source_id="shape" if pos != foreign else "foreign")
    volume.set(chest, BlockState.of("chest"), source_id="shape")
    volume.set(named_air, BlockState.of("example:air"), source_id="foreign")
    volume.set(reserved, _STONE, CellAttributes(reserved="opening"), source_id="shape")
    clearances = [ClearanceReservation("shape", "opening", AABB(pos, pos)) for pos in (clear, empty)]
    protected = (foreign, clear, chest, nbt, reserved, empty, named_air)
    before = {pos: (volume.get(pos), volume.attributes(pos), volume.source_id_at(pos)) for pos in protected}
    for height in (0.5, 0.0):
        field = _Boxes(AABB(foreign, named_air), [(0, 0, 0, 8, height, 1)])
        VoxelShapeSolver().solve(
            field, volume, _STONE, source_id="shape", clearances=clearances, block_entity_positions={nbt},
        )
        assert {pos: (volume.get(pos), volume.attributes(pos), volume.source_id_at(pos))
                for pos in protected} == before
    assert volume.get(cleared) == AIR


@pytest.mark.parametrize("block", ["red_bed", "white_wall_banner", "oak_hanging_sign", "chest"])
def test_preserves_same_source_beds_and_block_entities(block):
    volume = BlockVolume()
    state = BlockState.of(block)
    attrs = CellAttributes(role="furniture")
    volume.set(_ORIGIN, state, attrs, source_id="shape")
    empty = _Boxes(AABB(_ORIGIN, _ORIGIN), [(0, 0, 0, 1, 0, 1)])
    full = BoxField((0, 0, 0), (1, 1, 1))
    solver = VoxelShapeSolver()
    for field in (empty, full):
        solver.solve(field, volume, _STONE, source_id="shape")
        assert volume.get(_ORIGIN) == state
        assert volume.attributes(_ORIGIN) == attrs
        assert volume.source_id_at(_ORIGIN) == "shape"


def test_solver_locks_reach_compiler_and_live_workflow(monkeypatch, tmp_path):
    solver = VoxelShapeSolver()

    def solve_primitive(volume, origin, *, block, source_id, **_):
        shapes = ("outer_left", "inner_right")
        stairs = {
            origin + Vec3(2 * i, 0, 0): BlockState.of(
                "stone_brick_stairs", facing="east", half="bottom", shape=shape,
            )
            for i, shape in enumerate(shapes)
        }
        result = solver.solve(_state_field(stairs), volume, block, source_id=source_id)
        return primitives.PrimitiveResult(
            source_id, result.placed_cells, result.carved_cells,
            locked_stair_positions=result.locked_stair_positions,
        )

    monkeypatch.setattr(primitives, "generate_disc_floor", solve_primitive)
    part = {
        "id": "corner", "type": "shape.disc_floor", "host": "floor",
        "u": 3, "v": 4, "w": 3, "props": {"radius": 1, "block": str(_STONE)},
    }
    ir = {
        "irVersion": "worldforge.authoring.v1",
        "buildings": [{
            "id": "house", "size": [9, 9], "facing": "south",
            "stories": [{"id": "ground", "height": 5, "parts": [part]}],
        }],
    }
    compiled = compile_authoring_ir(ir)
    corners = {
        pos: state for pos, state in compiled.volume
        if compiled.volume.source_id_at(pos) == "house.ground.corner"
    }
    assert len(corners) == 2
    assert corners.keys() <= compiled.locked_stair_positions
    shapes = {state.get("shape").split("_")[0] for state in corners.values()}
    assert shapes == {"outer", "inner"}

    bridge = SimulatedMinecraftBridge()
    terrain = AABB(_ORIGIN, Vec3(24, 18, 24))
    seed = [BlockOp(Vec3(x, 0, z), _STONE, phase=2, reason="terrain") for x, z in product(range(25), repeat=2)]
    assert bridge.apply_phase_ops(seed, suppress_updates=True).ok
    journal = UndoJournal(tmp_path / "undo.sqlite")
    building = DistrictBuildingSpec(building_id="house", authoring_ir=ir)
    plot = PlotSpec("house", (6, 6), (9, 9), building, facing="south")
    try:
        with LiveFusionWorkflow(bridge, journal, state_root=tmp_path / "state") as workflow:
            plan = workflow.plan_and_verify_fusion(
                workflow.read_existing_terrain(terrain), (FusedBuildingPlacement(plot),),
                road_origin_xz=(10, 20), verify_all_stages=False, reject_on_error=False,
            )
            fusion = plan.fusion_result
            live_corners = {
                pos: state for pos, state in fusion.volume
                if (fusion.volume.source_id_at(pos) or "").endswith(".ground.corner")
            }
            assert len(live_corners) == 2
            assert live_corners.keys() <= fusion.locked_stairs_by_plot["house"]
            assert {state.get("shape").split("_")[0] for state in live_corners.values()} == shapes
    finally:
        journal.close()


def test_profile_extrusion_locks_are_cleared_when_overwritten():
    section = [{"s": 0, "v": 0, "block": "stone_brick_stairs[facing=east,half=bottom,shape=outer_left]"}]
    profile = {
        "id": "profile", "type": "shape.profile_extrusion", "host": "floor",
        "u": 3, "v": 4, "w": 3, "props": {"path": [[0, 0, 0], [2, 0, 0]], "section": section},
    }
    parts = [profile]
    ir = {
        "irVersion": "worldforge.authoring.v1",
        "buildings": [{
            "id": "house", "size": [9, 9], "facing": "south",
            "stories": [{"id": "ground", "height": 5, "parts": parts}],
        }],
    }
    compiled = compile_authoring_ir(ir)
    locks = {
        pos for pos in compiled.locked_stair_positions
        if compiled.volume.source_id_at(pos) == "house.ground.profile"
    }
    assert len(locks) == 3
    assert all(compiled.volume.get(pos).get("shape") == "outer_left" for pos in locks)

    parts.append({
        **profile, "id": "overwrite",
        "props": {**profile["props"], "section": [
            {"s": 0, "v": 0, "block": "stone_brick_stairs[facing=east,half=bottom,shape=straight]"},
        ]},
    })
    overwritten = compile_authoring_ir(ir)
    assert locks.isdisjoint(overwritten.locked_stair_positions)
    assert all(overwritten.volume.get(pos).get("shape") == "straight" for pos in locks)
