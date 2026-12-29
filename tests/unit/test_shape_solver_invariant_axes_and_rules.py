"""自動建築の不変軸と薄壁の欠け防止を施工結果で検証する。"""

from itertools import product

import numpy as np
import pytest
from scipy.ndimage import label

from test_shape_solver_core import _state_field
from test_shape_solver_wood_and_cutout_trapdoors import _thin_wall
from worldforge.blockdata.geometry import pack_occupancy16, unpack_occupancy16
from worldforge.ir.auto_state import AutoStateLinker
from worldforge.ir.constraints import PlacementConstraints
from worldforge.ir.geometry_field import (
    BoxField, GeometryField, LoftField, SphereShellField, TransformField, UnionField, sample_cell_occupancy_mask,
)
from worldforge.ir.shape_solver import SolverRules, VoxelShapeSolver, _invariant_axes
from worldforge.model.block import BlockState
from worldforge.model.errors import WorldForgeError
from worldforge.model.vec import AABB, Vec3
from worldforge.storage.volume import BlockVolume

ORIGIN = Vec3(0, 0, 0)
MATERIALS = ("stone_bricks", "smooth_stone", "spruce_planks", "bamboo_planks", "cut_copper")


def solve(field, material, *, volume=None, constraints=PlacementConstraints(), rules=SolverRules(), **options):
    engine = VoxelShapeSolver(constraints=constraints, rules=rules)
    if volume is None:
        volume = BlockVolume()
    engine.solve(field, volume, material, source_id="shape", **options)
    return volume, engine.masks


def assert_axes(field, volume, masks, required=0):
    assert len(list(volume)) > 0
    for pos, state in volume:
        target = sample_cell_occupancy_mask(field, pos)[0]
        axes = _invariant_axes(target)
        assert axes & required == required, pos
        assert masks.invariant_axes(masks.key(state)) & axes == axes, (pos, state, axes)


@pytest.mark.parametrize("angle,material", tuple(zip((0, 15, 22.5, 30, 45), MATERIALS, strict=True)))
@pytest.mark.parametrize("depth", (1.25, 3), ids=("wall", "tower"))
def test_vertical_walls_and_towers(angle, material, depth):
    field = TransformField(BoxField((-2, 0, -depth / 2), (2, 3, depth / 2)), yaw=angle,
                           translation=(0.5, 0, 0.5))
    volume, masks = solve(field, material)
    assert_axes(field, volume, masks, 1)
    for pos, state in volume:
        if pos.y == 1:
            assert masks.key(state) == masks.key(volume.get(Vec3(pos.x, 0, pos.z)))


class _RoundWall(GeometryField):
    bounds = AABB(Vec3(-3, 0, -3), Vec3(3, 2, 3))

    def __init__(self, thickness):
        self.thickness = thickness

    def eval_signed(self, points):
        radius = np.linalg.norm(points[:, (0, 2)] - 0.5, axis=1)
        radial = radius - 2.3 if self.thickness is None else abs(radius - 2.3) - self.thickness / 2
        return np.maximum.reduce((radial, -points[:, 1], points[:, 1] - 3))


def raster_occupancy(field, volume, masks):
    size = field.bounds.size * 16
    grid = np.zeros((size.y, size.z + 2, size.x + 2), dtype=bool)
    for pos, state in volume:
        x, y, z = (pos - field.bounds.min) * 16
        grid[y:y + 16, z + 1:z + 17, x + 1:x + 17] = unpack_occupancy16(masks.masks[masks.key(state)])
    return grid


@pytest.mark.parametrize("material,thickness", (
    ("bamboo_planks", None), ("bamboo_planks", 0.45),
    ("stone_bricks", 0.45), ("spruce_planks", 0.45),
))
def test_cylinder_and_thin_cylindrical_wall(material, thickness):
    field = _RoundWall(thickness)
    volume, masks = solve(field, material)
    assert_axes(field, volume, masks, 1)
    assert (volume.get(Vec3(0, 1, 0)) is None) == (thickness is not None)
    if thickness is None:
        return

    grid = raster_occupancy(field, volume, masks)
    assert np.all(grid == grid[0])
    ring = grid[0]
    assert label(ring)[1] == 1
    air, _ = label(~ring)
    center = ring.shape[0] // 2, ring.shape[1] // 2
    assert air[center] not in (0, air[0, 0])


def test_bamboo_curved_wall_is_connected_throughout_its_constant_section():
    field = _thin_wall()
    volume, masks = solve(field, "bamboo_planks")
    grid = raster_occupancy(field, volume, masks)
    bottom = (0 - field.bounds.min.y) * 16
    assert label(grid[bottom])[1] == 1
    assert np.all(grid[bottom:bottom + 32] == grid[bottom])
    assert label(grid)[1] == 1


def test_vertical_section_can_use_tall_wall_under_a_roof():
    volume = BlockVolume()
    for x, y in product((-1, 1), range(2)):
        volume.set(Vec3(x, y, 0), BlockState.parse("stone"), source_id="host")
    volume.set(Vec3(0, 2, 0), BlockState.parse("stone"), source_id="host")
    field = BoxField((0, 0, 0.3125), (1, 2, 0.6875))
    volume, masks = solve(field, "stone_bricks", volume=volume)
    bottom, top = volume.get(ORIGIN), volume.get(Vec3(0, 1, 0))
    assert bottom.id == top.id == "minecraft:stone_brick_wall"
    assert bottom.get("east") == top.get("east") == "tall"
    assert masks.key(bottom) == masks.key(top)


@pytest.mark.parametrize("thickness,center,angle", tuple(product((0.45, 0.5), (0, 0.5, 0.625), (0, 30, 45))))
def test_thin_wall_has_occupied_unbacked_columns(thickness, center, angle):
    field = TransformField(BoxField((-2.5, 0, -thickness / 2), (2.5, 3, thickness / 2)),
                           yaw=angle, translation=(0.5, 0, center))
    volume, masks = solve(field, "smooth_stone")
    assert_axes(field, volume, masks, 1)
    assert all(any(pos.x == x and pos.y == 1 for pos, _ in volume) for x in (-1, 0, 1))
    if angle == 0 and center == 0:
        assert all(volume.get(Vec3(x, 1, z)) is not None for x, z in product((-1, 0, 1), (-1, 0)))


@pytest.mark.parametrize("pixels", (1, 2))
def test_thick_wall_outer_sliver_can_remain_empty(pixels):
    field = BoxField((0, 0, pixels / 16), (3, 3, 1 + pixels / 16))
    volume, _ = solve(field, "smooth_stone")
    assert volume.get(Vec3(1, 1, 0)) is not None
    assert volume.get(Vec3(1, 1, 1)) is None


def test_small_corner_bridge_survives_when_orthogonal_neighbors_touch():
    field = TransformField(BoxField((-1.7, 0, 0.275), (2.7, 3, 0.725)), yaw=45, pivot=(0.5, 0, 0.5))
    volume, _ = solve(field, "smooth_stone")
    for x in (-1, 0):
        # 対角の主セルを結ぶ角のどちらかに橋が残る。
        choices = (Vec3(x, 1, -x - 1), Vec3(x + 1, 1, -x))
        assert all(0 < sample_cell_occupancy_mask(field, pos)[1] < 768 for pos in choices)
        assert any(volume.get(pos) is not None for pos in choices)


@pytest.mark.parametrize("kind", ("slope", "gable", "chamfer", "arch", "pitch", "roll", "flat", "floating"))
def test_extrusions_and_horizontal_plates_preserve_their_constant_axes(kind):
    class Extrusion(GeometryField):
        bounds = AABB(Vec3(0, 0, 0), Vec3(2, 2, 1))

        def eval_signed(self, points):
            x, y, _ = points.T
            if kind == "slope":
                return y - x - 0.25
            if kind == "gable":
                return y + abs(x - 1.5) - 2
            if kind == "arch":
                return abs(np.hypot(x - 1.5, y) - 1.18) - 0.35
            return np.maximum(y - 1.5, x + y - 3.35)

    constraints = PlacementConstraints()
    required = 2
    if kind == "pitch":
        field = TransformField(BoxField((-3, -0.35, -1.5), (3, 0.35, 1.5)), pitch=30)
        required = 0
    elif kind == "roll":
        field = TransformField(BoxField((-1.5, -0.35, -3), (1.5, 0.35, 3)), roll=30)
        required = 0
    elif kind in ("flat", "floating"):
        field = BoxField((0, 0.32 if kind == "floating" else 0, 0),
                         (3, 0.68 if kind == "floating" else 0.625, 2))
        required = 6
        if kind == "flat":
            constraints = PlacementConstraints(denied_blocks=frozenset({"minecraft:spruce_slab"}))
    else:
        field = Extrusion()
    volume, masks = solve(field, "spruce_planks", constraints=constraints)
    if kind == "floating":
        assert not list(volume)
    else:
        assert_axes(field, volume, masks, required)


def test_exact_axis_bits_and_resolved_wall_and_double_slab_masks():
    grid = np.zeros((16, 16, 16), dtype=bool)
    grid[:, :, 4:11] = True
    for axis, expected in enumerate((0b110, 0b101, 0b011)):
        assert _invariant_axes(pack_occupancy16(np.moveaxis(grid, 2, axis))) == expected
    grid[0, 0, 4] = False
    assert _invariant_axes(pack_occupancy16(grid)) == 0
    engine = VoxelShapeSolver()
    masks = engine.masks
    for east, expected in (("low", False), ("tall", True)):
        state = BlockState.parse(f"stone_brick_wall[east={east},up=true]")
        assert bool(masks.invariant_axes(masks.key(state)) & 1) == expected
    slab = BlockState.parse("stone_brick_slab[type=double]")
    assert masks.invariant_axes(masks.key(slab)) == 0b111
    volume, _ = solve(BoxField((0, 0, 0), (1, 1, 1)), slab,
                      constraints=PlacementConstraints(denied_blocks=frozenset({"minecraft:stone_bricks"})))
    assert volume.get(ORIGIN).get("type") == "double"


def test_axis_preservation_and_thin_wall_preference_are_independent():
    field = BoxField((0, 0, 0), (1, 1, 0.5))
    defaults, masks = solve(field, "stone_bricks")
    without_axes, _ = solve(field, "stone_bricks", rules=SolverRules(preserve_invariant_axes=False))
    assert_axes(field, defaults, masks, 1)
    assert not masks.invariant_axes(masks.key(without_axes.get(ORIGIN))) & 1
    centered = BoxField((0, 0, 0.25), (1, 1, 0.75))
    without_thin, _ = solve(centered, "smooth_stone", rules=SolverRules(prefer_solid_thin_wall=False))
    assert without_thin.get(ORIGIN) is None
    assert solve(centered, "smooth_stone")[0].get(ORIGIN) is not None


def test_explicit_stair_and_existing_state_remain_valid_exceptions():
    field = BoxField((0, 0, 0), (1, 1, 0.5))
    volume, _ = solve(field, "stone_bricks", palette=("stone_brick_stairs",))
    stair = volume.get(ORIGIN)
    assert stair is not None and stair.id == "minecraft:stone_brick_stairs"
    kept = BlockVolume()
    kept.set(ORIGIN, stair, source_id="shape")
    solve(field, "stone_bricks", volume=kept)
    assert kept.get(ORIGIN) == stair


def test_carve_only_respects_remaining_axes_but_does_not_fill_the_thin_wall():
    field = BoxField((0, 0.625, 0), (1, 1, 1))
    constraints = PlacementConstraints(denied_blocks=frozenset({
        "minecraft:stone_brick_slab", "minecraft:stone_brick_wall",
    }))
    for preserve in (False, True):
        volume = BlockVolume()
        volume.set(ORIGIN, BlockState.parse("stone_bricks"), source_id="shape")
        solve(field, "stone_bricks", volume=volume, constraints=constraints,
              rules=SolverRules(preserve_invariant_axes=preserve), carve_only=True)
        assert volume.get(ORIGIN).id == ("minecraft:stone_bricks" if preserve else "minecraft:stone_brick_stairs")

    wall = BlockVolume()
    wall.set(ORIGIN, BlockState.parse("smooth_stone"), source_id="shape")
    solve(BoxField((0, 0, 0.25), (1, 1, 1)), "smooth_stone", volume=wall, carve_only=True)
    assert wall.get(ORIGIN) is None or wall.get(ORIGIN).id == "minecraft:air"


def test_thin_wall_does_not_force_a_candidate_without_occupancy_overlap():
    class FixedPalette(VoxelShapeSolver):
        def _palette(self, block, palette):
            return (BlockState.parse(block),)

    volume = BlockVolume()
    field = BoxField((0, 0, 0.5), (1, 1, 0.875))
    FixedPalette().solve(field, volume, "spruce_trapdoor[open=true,facing=south,powered=false,half=bottom]",
                         source_id="shape")
    assert not list(volume)


def test_tall_wall_is_reselected_after_the_cap_exposes_low_arms(monkeypatch):
    engine = VoxelShapeSolver()
    volume = BlockVolume()
    cap = Vec3(0, 1, 0)
    for x in (-1, 1):
        volume.set(Vec3(x, 0, 0), BlockState.parse("stone"), source_id="host")
    volume.set(cap, BlockState.parse("stone_bricks"), source_id="shape")
    field = UnionField(BoxField((0, 0, 0.3125), (1, 1, 0.6875)),
                       BoxField((0, 1.5, 0), (1, 2, 1)))
    seen = set()
    resolve = engine.linker.resolve_local_state

    def observe(pos, state, get_block, **kwargs):
        resolved = resolve(pos, state, get_block, **kwargs)
        if pos == ORIGIN and state.id == "minecraft:stone_brick_wall":
            seen.add(resolved.get("east"))
        return resolved

    monkeypatch.setattr(engine.linker, "resolve_local_state", observe)
    engine.solve(field, volume, "stone_bricks", source_id="shape")
    assert {"tall", "low"} <= seen
    assert volume.get(cap).get("type") == "top"
    assert volume.get(ORIGIN).id == "minecraft:stone_bricks"


def test_corner_propagation_cannot_change_an_extruded_stair_axis():
    east = Vec3(1, 0, 0)
    straight = BlockState.parse("stone_brick_stairs[facing=east,half=bottom,shape=straight]")
    perpendicular = straight.with_property("facing", "north")
    authored = {ORIGIN: straight, east: perpendicular}
    engine = VoxelShapeSolver(allow_strict_states=False)
    corner = engine.linker.resolve_local_state(ORIGIN, straight, authored.get)
    assert corner.get("shape") == "outer_left"
    assert engine.masks.invariant_axes(engine.masks.key(straight)) == 0b010
    assert engine.masks.invariant_axes(engine.masks.key(corner)) == 0
    field = _state_field(authored)
    volume = BlockVolume()
    result = engine.solve(field, volume, "stone_bricks", source_id="shape")
    assert_axes(field, volume, engine.masks)
    assert AutoStateLinker().apply(volume, locked_positions=result.locked_stair_positions).modified_cells == 0


def test_connection_cycle_uses_a_nonconnecting_replacement_for_an_editable_host(monkeypatch):
    engine = VoxelShapeSolver(rules=SolverRules(preserve_invariant_axes=False))
    volume = BlockVolume()
    volume.set(ORIGIN, BlockState.parse("spruce_fence[east=false]"), source_id="host")
    resolve = engine.linker.resolve_local_state
    toggles = 0

    def oscillating(pos, state, get_block, **kwargs):
        nonlocal toggles
        if state.id == "minecraft:spruce_fence":
            toggles += 1
            return state.with_property("east", "false" if state.get("east") == "true" else "true")
        return resolve(pos, state, get_block, **kwargs)

    monkeypatch.setattr(engine.linker, "resolve_local_state", oscillating)
    engine.solve(BoxField((0.3125, 0, 0.3125), (0.6875, 1, 0.6875)),
                 volume, "spruce_planks", source_id="shape",
                 editable_source_ids=("host",), preserve_host=True)
    assert toggles >= 8
    assert volume.get(ORIGIN).id == "minecraft:spruce_planks"


def test_vertical_loft_and_concave_outline_preserve_axes_where_the_cross_section_is_constant():
    rect = {"type": "rect", "width": 2.5, "height": 1.5}
    loft = LoftField((0.5, 0, 0.5), (0.5, 4, 0.5), (
        {"t": 0, "profile": rect}, {"t": 0.5, "profile": rect},
        {"t": 1, "profile": rect, "scale": (0.5, 0.5)},
    ))
    concave = TransformField(UnionField(
        BoxField((-2, 0, -2), (0, 3, 2)), BoxField((0, 0, 0), (2, 3, 2)),
    ), translation=(0.375, 0, 0.625), yaw=15)
    for field in (loft, concave):
        volume, masks = solve(field, "stone_bricks")
        assert_axes(field, volume, masks, 1 if field is concave else 0)
        repeat, _ = solve(field, "stone_bricks")
        assert dict(repeat) == dict(volume)


def test_airtight_repair_failure_leaves_the_volume_untouched():
    field = SphereShellField((0.5, 3.5, 0.5), 3, 0.5)
    volume = BlockVolume()
    host = BlockState.parse("dirt")
    pos = Vec3(8, 0, 0)
    volume.set(pos, host, source_id="host")
    engine = VoxelShapeSolver(constraints=PlacementConstraints(denied_blocks=frozenset({
        "minecraft:stone_bricks", "minecraft:stone_brick_slab", "minecraft:stone_brick_stairs",
        "minecraft:stone_brick_wall",
    })))
    with pytest.raises(WorldForgeError, match="修復できません"):
        engine.solve(field, volume, "stone_bricks", source_id="shape")
    assert dict(volume) == {pos: host}
