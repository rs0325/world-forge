"""自動建築の不変軸と垂直形状の候補選出を施工結果で検証する。"""

from itertools import product
from math import ceil, sqrt

import numpy as np
import pytest
from scipy.ndimage import label

from test_shape_solver_core import _state_field
from worldforge.blockdata.geometry import pack_occupancy16, unpack_occupancy16
from worldforge.ir.auto_state import AutoStateLinker
from worldforge.ir.constraints import PlacementConstraints
from worldforge.ir.geometry_field import (
    BoxField, GeometryField, LoftField, SphereShellField, TransformField, UnionField, sample_cell_occupancy_mask,
)
from worldforge.ir.primitives import _pitched_surface_field
from worldforge.ir.shape_solver import SolverRules, VoxelShapeSolver, _invariant_axes
from worldforge.model.block import BlockState
from worldforge.model.errors import WorldForgeError
from worldforge.model.transform import DIRECTIONS
from worldforge.model.vec import AABB, Vec3
from worldforge.storage.volume import BlockVolume
from worldforge.verify.engine import VerificationEngine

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
        assert state.id == f"minecraft:{material}" or (
            material == "cut_copper" and state.id == "minecraft:waxed_cut_copper"
        )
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
    ("bamboo_planks", None), ("bamboo_planks", 1.0),
    ("stone_bricks", 1.0), ("spruce_planks", 1.25),
))
def test_cylinder_and_cylindrical_wall(material, thickness):
    field = _RoundWall(thickness)
    volume, masks = solve(field, material)
    assert_axes(field, volume, masks, 1)
    assert {state.id for _, state in volume} == {f"minecraft:{material}"}
    assert (volume.get(Vec3(0, 1, 0)) is None) == (thickness is not None)
    if thickness is None:
        return

    grid = raster_occupancy(field, volume, masks)
    assert np.all(grid == grid[0])
    ring = grid[0]
    center = ring.shape[0] // 2, ring.shape[1] // 2
    assert not ring[center]
    if thickness == 1.25:
        assert label(ring)[1] == 1
        air, _ = label(~ring)
        assert air[center] != air[0, 0]


def test_vertical_section_can_use_an_explicit_tall_wall_under_a_roof():
    volume = BlockVolume()
    for x, y in product((-1, 1), range(2)):
        volume.set(Vec3(x, y, 0), BlockState.parse("stone"), source_id="host")
    volume.set(Vec3(0, 2, 0), BlockState.parse("stone"), source_id="host")
    field = BoxField((0, 0, 0.3125), (1, 2, 0.6875))
    volume, masks = solve(field, "stone_bricks", volume=volume, palette=("stone_brick_wall",))
    bottom, top = volume.get(ORIGIN), volume.get(Vec3(0, 1, 0))
    assert bottom.id == top.id == "minecraft:stone_brick_wall"
    assert bottom.get("east") == top.get("east") == "tall"
    assert masks.key(bottom) == masks.key(top)


@pytest.mark.parametrize("pixels", (1, 2))
def test_thick_wall_outer_sliver_can_remain_empty(pixels):
    field = BoxField((0, 0, pixels / 16), (3, 3, 1 + pixels / 16))
    volume, _ = solve(field, "smooth_stone")
    assert volume.get(Vec3(1, 1, 0)) is not None
    assert volume.get(Vec3(1, 1, 1)) is None


def test_small_corner_bridge_is_not_forced_into_the_wall():
    field = TransformField(BoxField((-1.7, 0, 0.275), (2.7, 3, 0.725)), yaw=45, pivot=(0.5, 0, 0.5))
    volume, _ = solve(field, "smooth_stone")
    for x in (-1, 0):
        choices = (Vec3(x, 1, -x - 1), Vec3(x + 1, 1, -x))
        assert all(0 < sample_cell_occupancy_mask(field, pos)[1] < 768 for pos in choices)
        assert all(volume.get(pos) is None for pos in choices)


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
    assert_axes(field, volume, masks, required)
    if kind == "floating":
        assert len(list(volume)) == 6
        assert {state.get("type") for _, state in volume} == {"bottom"}


@pytest.mark.parametrize("width,depth,axis,peak,material", (
    (4, 3, "x", 2.25, "stone_bricks"),
    (4, 5, "z", 2.25, "stone_bricks"),
    (4, 3, "x", 2.25, "smooth_stone"),
    (5, 3, "z", 2.08, "stone_bricks"),
    (5, 4, "x", 2.38, "stone_bricks"),
    (5, 5, "z", 2.38, "smooth_stone"),
))
def test_gable_ridge_reaches_both_ends(width, depth, axis, peak, material):
    def point(x, y, z):
        return Vec3(x, y, z) if axis == "x" else Vec3(z, y, x)

    class Gable(GeometryField):
        bounds = AABB(ORIGIN, point(width - 1, 2, depth - 1))
        symmetry_transforms = ("mirror_x", "mirror_z")

        def eval_signed(self, points):
            x, y, _ = points.T if axis == "x" else points[:, (2, 1, 0)].T
            return y + abs(x - width / 2) - peak

    field = Gable()
    volume, masks = solve(field, material)
    grid = raster_occupancy(field, volume, masks)
    np.testing.assert_array_equal(grid, np.flip(grid, axis=2 if axis == "x" else 1))
    for x, y in product(range(width), range(3)):
        section = [volume.get(point(x, y, z)) for z in range(depth)]
        assert section == [section[0]] * depth, (x, y, section)
    ridge = width // 2
    for z in range(depth):
        assert volume.get(point(ridge, 1, z)) is not None
        if width % 2 == 0:
            left = volume.get(point(ridge - 1, 1, z))
            right = volume.get(point(ridge, 1, z))
            assert left is not None
            if material == "stone_bricks":
                assert {left.get("facing"), right.get("facing")} == ({"east", "west"} if axis == "x"
                                                                   else {"north", "south"})
        elif peak < 2.25:
            assert 0 < sample_cell_occupancy_mask(field, point(ridge, 2, z))[1] < 256
            assert volume.get(point(ridge, 2, z)) is None
        else:
            assert volume.get(point(ridge, 2, z)).get("type") == "bottom"
    assert not VerificationEngine().verify(volume, build_id="gable", revision=1).violations


@pytest.mark.parametrize("bottom,top,supports,deny_slab,expected", (
    (0.32, 0.68, (), False, "bottom"),
    (0.12, 0.46, (), False, "bottom"),
    (0.54, 0.88, (), False, "top"),
    (0.32, 0.68, (1,), False, "top"),
    (0.32, 0.68, (-1, 1), False, None),
    (0.32, 0.68, (), True, None),
    (0.1, 0.9, (), False, None),
))
def test_horizontal_thin_plate_retains_each_column(bottom, top, supports, deny_slab, expected):
    volume = BlockVolume()
    for y in supports:
        volume.set(Vec3(0, y, 0), BlockState.parse("stone"), source_id="support")
    constraints = PlacementConstraints(denied_blocks=frozenset({"minecraft:stone_brick_slab"})
                                       if deny_slab else frozenset())
    field = BoxField((0, bottom, 0), (1, top, 1))
    volume, _ = solve(field, "stone_bricks", volume=volume, constraints=constraints)
    state = volume.get(ORIGIN)
    assert state is not None and state.get("type") == expected
    assert state.id == ("minecraft:stone_brick_slab" if expected else "minecraft:stone_bricks")
    assert not VerificationEngine().verify(volume, build_id="plate", revision=1).violations


@pytest.mark.parametrize("length,slope,supported", (
    (8, 0.5, True), (8, 0.5, False), (26, 1 / sqrt(3), True),
))
def test_pitch_plate_keeps_half_step_heights_and_face_contact(length, slope, supported):
    class Pitch(GeometryField):
        bounds = AABB(ORIGIN, Vec3(length - 1, ceil(length * slope), 1))
        symmetry_transforms = ("mirror_z",)

        def eval_signed(self, points):
            x, y, _ = points.T
            return abs(y - (0.25 + slope * np.maximum(x - 0.5, 0))) - 0.25

    volume = BlockVolume()
    levels = [round(2 * slope * x) for x in range(length)]
    for x, level in enumerate(levels):
        if supported:
            for y in range(level // 2 + 1):
                volume.set(Vec3(x, y, -1), BlockState.parse("stone"), source_id="wall")
    field = Pitch()
    volume, masks = solve(field, "stone_bricks", volume=volume)
    plate = {pos: state for pos, state in volume if volume.source_id_at(pos) == "shape"}
    assert {(pos.x, pos.y): state for pos, state in plate.items() if pos.z == 0} == {
        (pos.x, pos.y): state for pos, state in plate.items() if pos.z == 1
    }
    for x, level in enumerate(levels):
        y, half = divmod(level, 2)
        state = plate[Vec3(x, y, 0)]
        jump = (not half and x + 1 < length and levels[x + 1] == level + 2
                or half and x > 0 and levels[x - 1] == level - 2)
        if jump:
            assert (state.id, state.get("facing"), state.get("half"), state.get("shape")) == (
                "minecraft:stone_brick_stairs", "east", "bottom", "straight",
            )
        else:
            occupied = unpack_occupancy16(masks.masks[masks.key(state)])
            assert np.flatnonzero(occupied.any(axis=(1, 2)))[-1] == (15 if half else 7)
            if supported:
                assert state.get("type") == ("top" if half else "bottom")
    if supported:
        assert len(plate) == 2 * length
    else:
        up = Vec3(0, 1, 0)
        assert any(pos.y < levels[pos.x] // 2 for pos in plate)
        assert all(0 <= pos.z < 2 and (sample_cell_occupancy_mask(field, pos)[1]
                                      or sample_cell_occupancy_mask(field, pos + up)[1]) for pos in plate)
    failures = VerificationEngine().verify(volume, build_id="pitch", revision=1).violations
    assert not [item for item in failures if item.code in {
        "ENVELOPE_GAP", "EDGE_OR_POINT_ONLY_CONTACT", "UNGROUNDED_COMPONENT",
    }]


def _pitch_strip(z, width):
    return _pitched_surface_field(
        Vec3(0, 0, z), DIRECTIONS["south"], DIRECTIONS["east"], width, 8, 0.5, "linear", 0.35, False,
    )


def _swap_xz(volume):
    swapped = {
        "north": "west", "west": "north", "south": "east", "east": "south",
        "inner_left": "inner_right", "inner_right": "inner_left",
        "outer_left": "outer_right", "outer_right": "outer_left",
    }
    return {
        Vec3(pos.z, pos.y, pos.x): BlockState(
            state.id, tuple((key, swapped.get(value, value)) for key, value in state.properties),
        )
        for pos, state in volume
    }


@pytest.mark.parametrize("angle", (15, 22.5, 30, 45))
def test_tilted_prism_matches_after_swapping_x_and_z(angle):
    prism = BoxField((0, 0, 0), (2, 8, 2))
    pivot = (1, 0, 1)
    pitch, _ = solve(TransformField(prism, pitch=angle, pivot=pivot), "stone_bricks")
    roll, _ = solve(TransformField(prism, roll=-angle, pivot=pivot), "stone_bricks")
    assert _swap_xz(pitch) == dict(roll)


def _rotated_thin_plate(angle, roll):
    if roll:
        plate = BoxField((0, -0.3, 0), (8, 0.3, 4))
        return TransformField(plate, roll=-angle, pivot=(4, 0, 2))
    plate = BoxField((0, -0.3, 0), (4, 0.3, 8))
    return TransformField(plate, pitch=angle, pivot=(2, 0, 4))


@pytest.mark.parametrize("roll", (False, True), ids=("pitch", "roll"))
def test_gentle_thin_plate_connects_to_ground_without_raising_the_top(roll):
    field = _rotated_thin_plate(15, roll)
    volume, masks = solve(field, "stone_bricks")
    grid = raster_occupancy(field, volume, masks)
    assert label(grid)[1] == 1
    failures = VerificationEngine().verify(volume, build_id="plate", revision=1).violations
    assert not [item for item in failures if item.code == "UNGROUNDED_COMPONENT"]

    if roll:
        grid = grid.transpose(0, 2, 1)
    tops = [field.bounds.min.y * 16 + np.flatnonzero(row.any(axis=(1, 2)))[-1] + 1
            for row in np.split(grid[:, 1:-1, :], 8, axis=1)]
    assert tops == [16, 16, 8, 8, 0, 0, -8, -8]


def test_gentle_thin_plate_preserves_unregistered_ground_block():
    field = _rotated_thin_plate(15, False)
    volume = BlockVolume()
    pos = field.bounds.min
    pedestal = BlockState.parse("mod:custom_pedestal")
    volume.set(pos, pedestal, source_id="host")

    volume, masks = solve(field, "stone_bricks", volume=volume)

    assert pos.y == min(point.y for point, _ in volume)
    assert volume.get(pos) == pedestal
    assert volume.source_id_at(pos) == "host"
    plate = [(point, state) for point, state in volume if volume.source_id_at(point) == "shape"]
    assert label(raster_occupancy(field, plate, masks))[1] == 1


def test_45_degree_thin_plate_matches_after_swapping_x_and_z():
    pitch, _ = solve(_rotated_thin_plate(45, False), "stone_bricks")
    roll, _ = solve(_rotated_thin_plate(45, True), "stone_bricks")
    assert _swap_xz(pitch) == dict(roll)


def test_pitch_plate_connects_separated_sections_independently():
    field = UnionField(_pitch_strip(0, 2), _pitch_strip(4, 2))
    volume = BlockVolume()
    for x in range(8):
        for y in range((1 + x) // 2 + 1):
            volume.set(Vec3(x, y, 6), BlockState.parse("stone"), source_id="wall")
    volume, _ = solve(field, "stone_bricks", volume=volume)
    plate = {pos: state for pos, state in volume if volume.source_id_at(pos) == "shape"}
    expected = {}
    for x, z in product(range(8), (4, 5)):
        y, half = divmod(1 + x, 2)
        expected[Vec3(x, y, z)] = "top" if half else "bottom"
    supported = {pos: state.get("type") for pos, state in plate.items() if pos.z in (4, 5)}
    assert supported == expected
    independent = {pos for pos in plate if pos.z in (0, 1)}
    assert len(independent) > len(expected)
    failures = VerificationEngine().verify(volume, build_id="pitch", revision=1).violations
    assert not [item for item in failures if item.code == "UNGROUNDED_COMPONENT"]


def test_pitch_plate_synchronizes_shapes_across_materials():
    stone, brick = _pitch_strip(0, 1), _pitch_strip(1, 1)
    stone.role, brick.role = "stone", "brick"
    volume, masks = solve(UnionField(stone, brick), "stone_bricks",
                          role="plate", role_blocks={"stone": "stone_bricks", "brick": "bricks"})
    sections = [{(pos.x, pos.y): state for pos, state in volume if pos.z == z and state.id != "minecraft:air"}
                for z in (0, 1)]
    assert len(sections[0]) > 8
    assert set(state.id for state in sections[0].values()) <= {"minecraft:stone_bricks", "minecraft:stone_brick_slab"}
    assert set(state.id for state in sections[1].values()) <= {"minecraft:bricks", "minecraft:brick_slab"}
    stone_shapes, brick_shapes = [{pos: masks.key(state) for pos, state in section.items()} for section in sections]
    assert stone_shapes == brick_shapes
    failures = VerificationEngine().verify(volume, build_id="pitch", revision=1).violations
    assert not [item for item in failures if item.code == "UNGROUNDED_COMPONENT"]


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


@pytest.mark.parametrize("material", MATERIALS)
@pytest.mark.parametrize("kind", ("arch", "chamfer"))
def test_automatic_full_blocks_are_not_replaced_with_double_slabs(material, kind):
    class Extrusion(GeometryField):
        bounds = AABB(Vec3(-2, 0, -1), Vec3(1, 2, 1))

        def eval_signed(self, points):
            x, y, z = points.T
            if kind == "arch":
                profile = abs(np.hypot(x, y) - 1.45) - 0.45
            else:
                profile = np.maximum(y - 1.6, abs(x) + y - 2.3)
            return np.maximum.reduce((profile, -y, abs(x) - 2, abs(z - 0.5) - 1.5))

    volume, _ = solve(Extrusion(), material)
    assert list(volume)
    assert all(state.get("type") != "double" for _, state in volume)
    if material == "smooth_stone" and kind == "arch":
        for pos in (Vec3(-2, 0, -1), Vec3(0, 1, 1)):
            assert volume.get(pos).id == "minecraft:smooth_stone"


def test_bare_slab_palette_does_not_expand_to_double_when_full_is_denied():
    field = BoxField((0, 0, 0), (1, 1, 1))
    constraints = PlacementConstraints(denied_blocks=frozenset({"minecraft:stone_bricks"}))
    auto, _ = solve(field, "stone_bricks", constraints=constraints)
    assert auto.get(ORIGIN).get("type") == "double"

    stairs = "stone_brick_stairs"
    slab = "stone_brick_slab"
    bare, _ = solve(field, "stone_bricks", constraints=constraints, palette=(stairs, slab))
    assert all(state.get("type") != "double" for _, state in bare)

    explicit, _ = solve(field, "stone_bricks", constraints=constraints, palette=(stairs, f"{slab}[type=double]"))
    assert explicit.get(ORIGIN).get("type") == "double"

    explicit_base, _ = solve(field, f"{slab}[type=double]")
    assert explicit_base.get(ORIGIN).get("type") == "double"


@pytest.mark.parametrize("supported", (False, True))
def test_double_slab_fallback_depends_on_full_block_support(supported):
    field = BoxField((0, 1, 0), (1, 2, 1))
    volume = BlockVolume()
    if supported:
        volume.set(ORIGIN, BlockState.parse("stone"), source_id="host")
    constraints = PlacementConstraints(
        respect_physics=True, denied_blocks=frozenset({"minecraft:stone_bricks"}),
    )
    solve(field, "stone_bricks", volume=volume, constraints=constraints, palette=("sand",))
    state = volume.get(Vec3(0, 1, 0))
    if supported:
        assert state.id == "minecraft:sand"
    else:
        assert state.id == "minecraft:stone_brick_slab" and state.get("type") == "double"


def test_axis_preservation_can_be_disabled():
    field = BoxField((0, 0, 0), (1, 1, 0.625))
    defaults, masks = solve(field, "stone_bricks")
    without_axes, _ = solve(field, "stone_bricks", rules=SolverRules(preserve_invariant_axes=False))
    assert_axes(field, defaults, masks, 1)
    assert not masks.invariant_axes(masks.key(without_axes.get(ORIGIN))) & 1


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


def test_solver_does_not_place_a_candidate_without_occupancy_overlap():
    class FixedPalette(VoxelShapeSolver):
        def _palette(self, block, palette):
            return (BlockState.parse(block),)

    volume = BlockVolume()
    field = BoxField((0, 0, 0.5), (1, 1, 0.875))
    FixedPalette().solve(field, volume, "spruce_trapdoor[open=true,facing=south,powered=false,half=bottom]",
                         source_id="shape")
    assert not list(volume)


def test_explicit_tall_wall_resolves_low_arms_after_the_upper_slab_changes(monkeypatch):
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
    engine.solve(field, volume, "stone_bricks", source_id="shape", palette=("stone_brick_wall",))
    assert {"tall", "low"} <= seen
    assert volume.get(cap).get("type") == "top"
    state = volume.get(ORIGIN)
    assert state.id == "minecraft:stone_brick_wall"
    assert state.get("east") == state.get("west") == "low"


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
                 editable_source_ids=("host",), preserve_host=True, palette=("spruce_fence",))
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
