from itertools import product
from math import floor

import numpy as np
import pytest
from scipy.ndimage import binary_propagation
from worldforge.blockdata.geometry import rasterize_boxes16
from worldforge.blockdata.index import BlockSelectionQuery, HardConstraints, default_block_index
from worldforge.ir.auto_state import AutoStateLinker
from worldforge.ir.constraints import PlacementConstraints
from worldforge.ir.geometry_field import (
    BoxField, CylinderField, IntersectionField, RevolvedField,
    SphereShellField, TransformField, sample_cell_occupancy_mask,
)
from worldforge.ir.shape_solver import VoxelShapeSolver, _invariant_axes, _trapdoor_backing_face
from worldforge.model.block import BlockState
from worldforge.model.errors import WorldForgeError
from worldforge.model.transform import DIRECTIONS
from worldforge.model.vec import Vec3
from worldforge.storage.volume import BlockVolume
from worldforge.verify.contact import is_air_state
from worldforge.verify.engine import VerificationEngine
from worldforge.verify.shape_metrics import evaluate_shape_fidelity


COPPER_STAGES = ("", "exposed_", "weathered_", "oxidized_")
COPPER_PREFIXES = tuple(wax + stage for wax, stage in product(("", "waxed_"), COPPER_STAGES))
CHAINS = ("iron_chain", *(f"{prefix}copper_chain" for prefix in COPPER_PREFIXES))
ORIGIN = Vec3(0, 0, 0)


@pytest.fixture(scope="module")
def index():
    return default_block_index("26.4.1")


@pytest.fixture(scope="module", params=(False, True), ids=("stable", "degrading"))
def copper_solver(request, index):
    return VoxelShapeSolver(index, constraints=PlacementConstraints(use_degrading_blocks=request.param))


@pytest.fixture(scope="module")
def solver(index):
    return VoxelShapeSolver(index)


def dome():
    return SphereShellField((0.5, 0, 0.5), 4, 1, y_min=0)


def cylinder(height=3):
    return RevolvedField((0.5, 0, 0.5), 0, height, (3, 3), thickness=1.25)


def sloped_plate():
    return TransformField(BoxField((-3, -0.35, -1.5), (3, 0.35, 1.5)), pitch=30)


def diagonal_wall():
    return TransformField(BoxField((-3, 0, -1), (3, 3, 1)), yaw=30, translation=(0.5, 0, 0.5))


def arch():
    ring = CylinderField((0.5, 0, 0), 3, 2, axis="z", inner_radius=1.75)
    return IntersectionField(ring, BoxField((-3, 0, -1), (4, 3, 1)))


def solve(solver, field, block, **kwargs):
    volume = BlockVolume()
    solver.solve(field, volume, block, source_id="test", require_placement=True, **kwargs)
    return volume


def occupied(volume):
    return {pos: state for pos, state in volume if not is_air_state(state)}


def hard_violations(volume):
    report = VerificationEngine().verify(
        volume, build_id="material", revision=1, ground_y=min(pos.y for pos in occupied(volume)),
    )
    return tuple(item.code for item in report.violations if item.severity == "error" or item.code in (
        "ENVELOPE_GAP", "EDGE_OR_POINT_ONLY_CONTACT", "UNGROUNDED_COMPONENT",
    ))


def assert_shape(solver, field, volume, allowed_ids):
    cells = occupied(volume)
    assert cells
    for pos, state in cells.items():
        assert state.id in allowed_ids, (pos, state)
        assert state.get("type") != "double", (pos, state)
        axes = _invariant_axes(sample_cell_occupancy_mask(field, pos)[0])
        assert solver.masks.invariant_axes(solver.masks.key(state)) & axes == axes, (pos, state)
    assert not hard_violations(volume), type(field).__name__


def assert_airtight(index, field, volume):
    border = Vec3(1, 1, 1)
    origin = field.bounds.min * 16 - border
    size = field.bounds.size * 16 + border * 2
    air = np.zeros((size.y, size.z, size.x), dtype=bool)
    for pos, state in occupied(volume).items():
        x, y, z = pos * 16 - origin
        rasterize_boxes16(air, y, z, x, index.visual_shape(state).vis_boxes16)
    np.logical_not(air, out=air)
    exterior = np.zeros_like(air)
    exterior[0, 0, 0] = True
    binary_propagation(exterior, mask=air.view(np.int8), output=exterior)
    assert field.protected_interior_points()
    for point in field.protected_interior_points():
        cell = Vec3(*(floor(coord) for coord in point))
        x, y, z = (floor(coord * 16) - offset for coord, offset in zip(point, origin, strict=True))
        assert is_air_state(volume.get(cell))
        assert air[y, z, x] and not exterior[y, z, x], point


def copper_name(family, stage, wax):
    if family == "copper_block" and stage:
        return f"{wax}{stage}copper"
    return f"{wax}{stage}{family}"


@pytest.mark.parametrize("family", ("cut_copper", "copper_block"))
@pytest.mark.parametrize("stage", COPPER_STAGES, ids=("fresh", "exposed", "weathered", "oxidized"))
@pytest.mark.parametrize("wax", ("", "waxed_"), ids=("bare", "waxed"))
def test_copper_shapes(copper_solver, family, stage, wax):
    original = copper_name(family, stage, wax)
    selected_wax = "" if copper_solver.constraints.use_degrading_blocks else "waxed_"
    expected = copper_name(family, stage, selected_wax)
    allowed = {f"minecraft:{expected}"}
    if family == "cut_copper":
        allowed.update(f"minecraft:{expected}_{shape}" for shape in ("stairs", "slab"))
    else:
        allowed.add(f"minecraft:{selected_wax}{stage}copper_trapdoor")
    assert {state.id for state in copper_solver._palette(original, ())} == allowed

    shapes = ((dome(), 0.40), (cylinder(2.5), 0.55), (sloped_plate(), 0.20))
    for field, min_iou in shapes:
        volume = solve(copper_solver, field, original)
        assert_shape(copper_solver, field, volume, allowed)
        assert evaluate_shape_fidelity(field, volume).volumetric_iou >= min_iou, type(field).__name__
        if family == "copper_block" and isinstance(field, SphereShellField):
            for pos, state in occupied(volume).items():
                if state.id == f"minecraft:{selected_wax}{stage}copper_trapdoor":
                    face = _trapdoor_backing_face(state)
                    backing = volume.get(pos + DIRECTIONS[face])
                    assert backing is not None and backing.id == f"minecraft:{expected}", (pos, state, face)
        if isinstance(field, RevolvedField):
            top = [state for pos, state in occupied(volume).items() if pos.y == 2]
            assert top
            assert all(
                state.id == f"minecraft:{expected}_slab" and state.get("type") == "bottom"
                if family == "cut_copper" else state.id == f"minecraft:{expected}" for state in top
            )


@pytest.mark.parametrize("family", ("cut_copper", "copper_block"))
@pytest.mark.parametrize("degrading", (False, True), ids=("stable", "degrading"))
@pytest.mark.parametrize("side", ("source", "destination"))
@pytest.mark.parametrize("kind", ("id", "tag"))
def test_copper_denial_checks_both_sides(index, monkeypatch, family, degrading, side, kind):
    bare = f"minecraft:{copper_name(family, 'weathered_', '')}"
    waxed = f"minecraft:{copper_name(family, 'weathered_', 'waxed_')}"
    source, destination = (waxed, bare) if degrading else (bare, waxed)
    denied = source if side == "source" else destination
    if kind == "tag":
        # 実タグを片側だけから参照し、変換前後それぞれの判定を独立して検証する。
        tag = "minecraft:needs_stone_tool"
        original_tags = index.block_tags_for
        assert tag in original_tags(denied)
        monkeypatch.setattr(index, "block_tags_for", lambda block: (
            original_tags(block) - {tag} if block in (source, destination) and block != denied
            else original_tags(block)
        ))
        options = {"denied_tags": frozenset({tag})}
    else:
        options = {"denied_blocks": frozenset({denied})}
    constraints = PlacementConstraints(use_degrading_blocks=degrading, **options)
    constrained = VoxelShapeSolver(index, constraints=constraints)
    assert constraints.copper_variant(BlockState.parse(source), index).id == destination
    assert {state.id for state in constrained._palette("glass", (source,))} == {"minecraft:glass"}
    with pytest.raises(WorldForgeError, match="禁止"):
        constraints.resolve_explicit(BlockState.parse(source), index)


@pytest.mark.parametrize("block", ("glass", "light_blue_stained_glass"))
def test_full_glass_shapes(index, solver, block):
    for field in (BoxField((0, 0, 0), (6, 3, 1)), cylinder(), dome()):
        is_dome = isinstance(field, SphereShellField)
        volume = solve(solver, field, block, require_airtight=is_dome)
        assert_shape(solver, field, volume, {f"minecraft:{block}"})
        if is_dome:
            assert_airtight(index, field, volume)
        if isinstance(field, RevolvedField):
            assert is_air_state(volume.get(Vec3(0, 1, 0)))


def link_explicit(layout, constraints=PlacementConstraints()):
    index = default_block_index("26.4.1")
    volume = BlockVolume()
    for pos, spec in layout.items():
        state = constraints.resolve_explicit(BlockState.parse(spec), index)
        volume.set(pos, state, source_id="explicit")
    linker = AutoStateLinker()
    linker.apply(volume)
    linked = dict(volume)
    assert linker.apply(volume).modified_cells == 0
    assert dict(volume) == linked
    return volume


@pytest.mark.parametrize("block", (
    "glass_pane", "light_blue_stained_glass_pane", "iron_bars",
    *(f"{prefix}copper_bars" for prefix in COPPER_PREFIXES),
))
def test_explicit_panes_and_bars_connect(index, block):
    assert index.get(f"minecraft:{block}").shape == "pane"
    layouts = (
        ({"east": block, "south": block}, {"east", "south"}),
        ({"east": block, "west": block, "south": block}, {"east", "west", "south"}),
        ({"east": "stone_bricks", "west": "stone_bricks"}, {"east", "west"}),
    )
    for neighbors, connected in layouts:
        volume = link_explicit({ORIGIN: block, **{DIRECTIONS[d]: spec for d, spec in neighbors.items()}},
                               PlacementConstraints(use_degrading_blocks=not block.startswith("waxed_")))
        state = volume.get(ORIGIN)
        assert state.id == f"minecraft:{block}"
        assert {d for d in ("east", "west", "south", "north") if state.get(d) == "true"} == connected
        for direction, spec in neighbors.items():
            if spec == block:
                opposite = {"east": "west", "west": "east", "south": "north"}[direction]
                assert volume.get(DIRECTIONS[direction]).get(opposite) == "true"


def test_chain_solids_are_not_palette_candidates(index, solver):
    chain_ids = {f"minecraft:{block}" for block in CHAINS}
    query = BlockSelectionQuery(hard=HardConstraints(
        shapes=("full",), required_provided_support={direction: "full" for direction in DIRECTIONS},
    ))
    control = {"minecraft:stone"}
    candidates = index.select(query, allowed=(control | chain_ids).__contains__)
    assert {candidate.block_id for candidate in candidates} == control
    field = diagonal_wall()
    volume = solve(solver, field, "iron_block")
    assert_shape(solver, field, volume, {"minecraft:iron_block"})


@pytest.mark.parametrize("block", CHAINS)
def test_explicit_chain_geometry_and_wall_post(index, block):
    constraints = PlacementConstraints(use_degrading_blocks=not block.startswith("waxed_"))
    for axis in "xyz":
        spec = f"{block}[axis={axis}]"
        state = BlockState.parse(spec)
        voxels = np.zeros((16, 16, 16), dtype=bool)
        rasterize_boxes16(voxels, 0, 0, 0, index.visual_shape(state).vis_boxes16)
        assert 0 < voxels.mean() < 0.1
        assert index.physical_shape(state).sturdy_faces == (False,) * 6
        volume = link_explicit({Vec3(x, 0, 0): "cobblestone_wall" for x in (-1, 0, 1)}
                               | {Vec3(0, 1, 0): spec}, constraints)
        actual = volume.get(Vec3(0, 1, 0))
        assert (actual.id, actual.get("axis")) == (state.id, axis)
        wall = volume.get(ORIGIN)
        assert (wall.get("west"), wall.get("east"), wall.get("up")) == ("low", "low", "true")


def test_oak_planks_shapes_exclude_fences_and_gates(solver):
    allowed = {"minecraft:oak_planks", "minecraft:oak_slab", "minecraft:oak_stairs", "minecraft:oak_trapdoor"}
    for field in (dome(), cylinder(2.5), diagonal_wall()):
        assert_shape(solver, field, solve(solver, field, "oak_planks"), allowed)


@pytest.mark.parametrize(("neighbor", "in_wall", "connection"), (
    ("oak_fence", "false", "true"), ("cobblestone_wall", "true", "low"),
))
def test_explicit_fence_gate_between_neighbors(neighbor, in_wall, connection):
    volume = link_explicit({
        ORIGIN: f"oak_fence_gate[facing=north,in_wall={'true' if in_wall == 'false' else 'false'}]",
        Vec3(-1, 0, 0): neighbor,
        Vec3(1, 0, 0): neighbor,
    })
    assert volume.get(ORIGIN).get("in_wall") == in_wall
    assert volume.get(Vec3(-1, 0, 0)).get("east") == connection
    assert volume.get(Vec3(1, 0, 0)).get("west") == connection


@pytest.mark.parametrize("block", ("terracotta", "oak_log"))
def test_single_full_block_shapes(index, solver, block):
    block_id = f"minecraft:{block}"
    assert index.get(block_id).family_variants == {}
    for field in (dome(), arch(), cylinder(), diagonal_wall()):
        volume = solve(solver, field, block)
        assert_shape(solver, field, volume, {block_id})
        if block == "oak_log":
            assert {state.get("axis") for state in occupied(volume).values()} == {"y"}


@pytest.mark.parametrize(("axis", "lengths"), (("x", (5, 1, 1)), ("y", (1, 5, 1)), ("z", (1, 1, 5))))
def test_explicit_log_axis(solver, axis, lengths):
    field = BoxField((0, 0, 0), lengths)
    volume = solve(solver, field, f"oak_log[axis={axis}]")
    assert_shape(solver, field, volume, {"minecraft:oak_log"})
    assert len(occupied(volume)) == 5
    assert {state.get("axis") for state in occupied(volume).values()} == {axis}
