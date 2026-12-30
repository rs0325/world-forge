"""段階1の基本形状を実建築の寸法で検証する。"""

from collections import Counter
from dataclasses import replace
from itertools import product
from math import ceil, floor, sqrt

import numpy as np
import pytest

from worldforge.blockdata.geometry import unpack_occupancy16
from test_shape_solver_airtight_and_constraints import _verify_air
from worldforge.blockdata.index import (
    BlockSelectionQuery, HardConstraints, SoftConstraints, SoftWeights, default_block_index, load_full_block_index,
)
from worldforge.ir.constraints import PlacementConstraints, load_placement_constraints
from worldforge.ir.geometry_field import (
    BoxField, CurveSweepField, CylinderField, GeometryField, LoftField, SphereShellField,
    TransformField, sample_cell_occupancy_mask,
)
from worldforge.ir.palette_resolver import PaletteIntent, PaletteResolutionError, SlotIntent, resolve_material_palette
from worldforge.ir.primitives import _pitched_surface_field, generate_arch, generate_pitched_plane
from worldforge.ir.shape_solver import VoxelShapeSolver
from worldforge.model.block import BlockState
from worldforge.model.transform import DIRECTIONS
from worldforge.model.vec import AABB, Vec3
from worldforge.storage.volume import BlockVolume
from worldforge.verify.contact import is_air_state
from worldforge.verify.engine import VerificationEngine


ORIGIN = Vec3(0, 0, 0)
UP = Vec3(0, 1, 0)
FULL = BlockState.parse("stone_bricks")
SUPPORT = BlockState.parse("stone")
SLAB = "minecraft:stone_brick_slab"
NO_SLAB = PlacementConstraints(denied_blocks=frozenset({SLAB}))
ONLY_FULL = PlacementConstraints(denied_blocks=frozenset({
    SLAB, "minecraft:stone_brick_stairs", "minecraft:stone_brick_wall",
}))
HARD_CODES = ("ENVELOPE_GAP", "UNGROUNDED_COMPONENT", "EDGE_OR_POINT_ONLY_CONTACT")
ANGLES = (0, 15, 22.5, 30, 45)
TOWER_WIDTHS = (5, 7, 11, 15, 21)
CYLINDER_RADII = (2, 3, 5, 8, 12)
ARCH_TYPES = ("semicircular", "pointed", "segmental")
PRISM_DIMENSIONS = ((9, 18), (15, 24), (21, 32))
PRISM_ANGLES = (0, 45, -45, 60, 90)
DOME_RADII = (4, 6, 8, 12)
PLATES = (
    (0.32, 0.68, (), "bottom"),
    (0.12, 0.46, (), "bottom"),
    (0.54, 0.88, (), "top"),
    (0.32, 0.68, (1,), "top"),
    (0.32, 0.68, (-1, 1), None),
)


def occupied(volume):
    return {pos: state for pos, state in volume if not is_air_state(state)}


def hard_counts(volume, ground_y=0):
    report = VerificationEngine().verify(volume, build_id="stage1", revision=1, ground_y=ground_y)
    counts = Counter(item.code for item in report.violations)
    return {code: counts[code] for code in HARD_CODES}


def assert_legal(volume, constraints=PlacementConstraints(), *, ground_y=0):
    states = occupied(volume)
    assert states
    assert hard_counts(volume, ground_y) == dict.fromkeys(HARD_CODES, 0)
    index = default_block_index("26.4.1")
    for pos, state in states.items():
        nearby = {face: states[pos + step] for face, step in DIRECTIONS.items() if pos + step in states}
        assert constraints.allows_candidate(state, index, neighbors=nearby), (pos, state)
        assert state.get("type") != "double", (pos, state)


def solve(field, block=FULL, *, volume=None, constraints=PlacementConstraints(), **options):
    if volume is None:
        volume = BlockVolume()
    VoxelShapeSolver(constraints=constraints).solve(field, volume, block, source_id="shape", **options)
    return volume


def wall(length, angle):
    field = BoxField((-length / 2, 0, -1), (length / 2, 4, 1))
    return solve(TransformField(field, yaw=angle, translation=(0.5, 0, 0.5)))


def tower(width):
    half = width / 2
    field = BoxField((-half, 0, -half), (half, width * 2, half))
    return solve(TransformField(field, yaw=22.5, translation=(0.5, 0, 0.5)))


def cylinder(radius, hollow):
    height = 2 * radius
    # 半径2の中空だけは、1ブロックの穴を面接触する8ブロックで囲むためセル中央に合わせる。
    center = 0.5 if radius == 2 and hollow else 0.0
    field = CylinderField((center, height / 2, center), radius, height, inner_radius=radius - 1.5 if hollow else 0)
    return solve(field)


def curved_wall(height):
    path = {"type": "arc", "center": [0, height / 2, 0], "radius": 5.4,
            "start_angle_deg": 180, "sweep_angle_deg": 180}
    return solve(CurveSweepField(path, {"type": "rect", "width": 1.5, "height": height}))


def footprints(volume, height):
    layers = [{} for _ in range(height)]
    for pos, state in occupied(volume).items():
        assert 0 <= pos.y < height, pos
        layers[pos.y][pos.x, pos.z] = state
    return layers


def assert_full_body(layers):
    assert layers[0]
    assert set(layers[0].values()) == {FULL}
    for level, layer in enumerate(layers[1:], start=1):
        assert layer == layers[0], level


@pytest.mark.parametrize("length,angle", tuple(product((16, 32, 64), ANGLES)))
def test_long_wall(length, angle):
    volume = wall(length, angle)
    layers = footprints(volume, 4)
    assert len(layers[0]) >= length
    assert_full_body(layers)
    assert_legal(volume)


@pytest.mark.parametrize("width", TOWER_WIDTHS)
def test_tower(width):
    volume = tower(width)
    layers = footprints(volume, width * 2)
    assert len(layers[0]) >= width * (width - 1)
    assert_full_body(layers)
    assert_legal(volume)


@pytest.mark.parametrize("radius,hollow", tuple(product(CYLINDER_RADII, (False, True))))
def test_cylinder(radius, hollow):
    volume = cylinder(radius, hollow)
    layers = footprints(volume, 2 * radius)
    assert_full_body(layers)
    section = layers[0].keys()
    if radius == 2 and hollow:
        assert section == set(product(range(-1, 2), repeat=2)) - {(0, 0)}
    else:
        low, high = -radius, radius - 1
        corners = set(product((low, high), repeat=2))
        center = set(product((-1, 0), repeat=2))
        assert not corners & section
        assert {(low, 0), (high, 0), (0, low), (0, high)} <= section
        assert section <= set(product(range(low, high + 1), repeat=2))
        assert section & center == (set() if hollow else center)
        if radius <= 3:
            expected = set(product(range(low, high + 1), repeat=2)) - corners
            assert section == (expected - center if hollow else expected)
    assert_legal(volume)


@pytest.mark.parametrize("height", (2, 2.5, 3.5))
def test_curved_wall_cap(height):
    volume = curved_wall(height)
    layers = footprints(volume, ceil(height))
    assert_full_body(layers[:floor(height)])
    if height % 1:
        assert layers[-1].keys() == layers[-2].keys()
        assert {(state.id, state.get("type")) for state in layers[-1].values()} == {(SLAB, "bottom")}
    assert_legal(volume)


def arch(width, ratio, kind, material):
    volume = BlockVolume()
    rise = arch_rise(width, ratio)
    generate_arch(volume, ORIGIN, width, rise, thickness=2, arch_type=kind, block=material, solver="surface")
    return volume


def arch_rise(width, ratio):
    # 整数ブロック単位の開口高は、目標の開口を下回らないよう切り上げる。
    return max(2, ceil(width * ratio))


@pytest.mark.parametrize("width,ratio,kind,material", tuple(product(
    (5, 9, 15, 23), (0.25, 0.5, 0.75), ARCH_TYPES, ("smooth_stone", "stone_bricks"),
)))
def test_arch(width, ratio, kind, material):
    volume = arch(width, ratio, kind, material)
    states = occupied(volume)
    assert all(Vec3(x, 0, 0) not in states for x in range(width))
    crown = max(pos.y for pos in states if pos.x == width // 2)
    assert crown >= arch_rise(width, ratio) - 1
    assert_legal(volume)


def prism(sides, width, height, angle):
    profile = {"type": "regular_polygon", "sides": sides, "radius": width / 2}
    field = LoftField((0, 0, 0), (0, height, 0), (
        {"t": 0, "profile": profile}, {"t": 1, "profile": profile, "twist_deg": angle},
    ), stepped_twist=True)
    return field, solve(field, constraints=ONLY_FULL)


@pytest.mark.parametrize("sides,dimensions,angle", tuple(product((3, 4), PRISM_DIMENSIONS, PRISM_ANGLES)))
def test_stepped_prism(sides, dimensions, angle):
    width, height = dimensions
    field, volume = prism(sides, width, height, angle)
    layers = footprints(volume, height)
    assert all(layers)
    assert all(lower.keys() & upper.keys() for lower, upper in zip(layers, layers[1:]))
    assert {state for layer in layers for state in layer.values()} == {FULL}
    moments = [sum(complex(x + 0.5, z + 0.5) ** sides for x, z in layer) for layer in layers]
    phases = np.unwrap(np.angle(moments))
    assert np.rad2deg(phases[-1] - phases[0]) / sides == pytest.approx(angle, abs=8)
    for y, layer in enumerate(layers):
        x, z = max(layer)
        samples = np.array([(x + dx, y + dy, z + dz)
                            for dy, dx, dz in product((0.125, 0.875), (0.125, 0.875), (0.125, 0.875))])
        lower, upper = (field.eval_signed(samples) < 0).reshape(2, 4)
        np.testing.assert_array_equal(lower, upper)
    assert_legal(volume, ONLY_FULL)


def dome(radius, center_y):
    field = SphereShellField((0, center_y, 0), radius, 1, y_min=center_y)
    return field, solve(field)


def dome_stair_counts(field, volume):
    states = occupied(volume)
    checked = unwanted = 0
    for pos, state in states.items():
        upper = states.get(pos + UP)
        if upper is None or not (upper.id.endswith("_stairs") and upper.get("half") == "bottom"):
            continue
        lower_face = unpack_occupancy16(sample_cell_occupancy_mask(field, pos)[0])[-1]
        upper_face = unpack_occupancy16(sample_cell_occupancy_mask(field, pos + UP)[0])[0]
        if not np.any(upper_face & ~lower_face):
            checked += 1
            unwanted += state.id.endswith("_stairs") and state.get("half") == "bottom"
    return checked, unwanted


@pytest.mark.parametrize("radius,center_y", tuple(product(DOME_RADII, (0, 0.5))))
def test_dome(radius, center_y):
    field, volume = dome(radius, center_y)
    checked, unwanted = dome_stair_counts(field, volume)
    assert checked > 0
    assert unwanted == 0
    assert_legal(volume)


class RoofSection(GeometryField):
    symmetry_transforms = ("mirror_x", "mirror_z")

    def __init__(self, width, depth, slope):
        self.width = width
        self.slope = slope
        self.peak = 1 + slope * width / 2
        self.bounds = AABB(ORIGIN, Vec3(width - 1, ceil(self.peak) - 1, depth - 1))

    def eval_signed(self, points):
        x, y, _ = points.T
        return y + self.slope * abs(x - self.width / 2) - self.peak


@pytest.mark.parametrize("width,depth,slope", tuple(product((8, 9), (4, 7), (0.5, 1))))
def test_gable_ridge(width, depth, slope):
    field = RoofSection(width, depth, slope)
    volume = solve(field)
    cells = occupied(volume)
    ridge_y = ceil(field.peak - slope / 2) - 1
    for x in {(width - 1) // 2, width // 2}:
        assert all(Vec3(x, ridge_y, z) in cells for z in range(depth))
    for x, y in product(range(width), range(field.bounds.max.y + 1)):
        row = [cells.get(Vec3(x, y, z)) for z in range(depth)]
        assert row == [row[0]] * depth, (x, y, row)
    assert_legal(volume)


def pitch(slope, run, supported):
    volume = BlockVolume()
    if supported:
        for offset in range(run):
            peak = round(1 + 2 * slope * offset) // 2
            for y in range(peak + 1):
                volume.set(Vec3(-1, y, offset), SUPPORT, source_id="wall")
    generate_pitched_plane(volume, ORIGIN, 2, run, facing="north", block=FULL,
                           slope_ratio=slope, backing=False, fill_under=False, solver="surface", source_id="shape")
    return volume


@pytest.mark.parametrize("slope,run", ((0.5, 12), (1 / sqrt(3), 26)))
@pytest.mark.parametrize("supported", (False, True))
def test_pitch_plate(slope, run, supported):
    volume = pitch(slope, run, supported)
    levels = [divmod(round(1 + 2 * slope * offset), 2) for offset in range(run)]
    slab_cells = {}
    for offset, (y, half) in enumerate(levels):
        for x in (0, 1):
            slab_cells[Vec3(x, y, offset)] = "top" if half else "bottom"
    actual = {pos: state for pos, state in occupied(volume).items() if volume.source_id_at(pos) == "shape"}
    assert slab_cells.keys() <= actual.keys()
    if supported:
        assert {pos: state.get("type") for pos, state in actual.items()} == slab_cells
    else:
        assert actual == occupied(volume)
        assert all(state.id == SLAB or state == FULL for state in actual.values())
        field = _pitched_surface_field(
            ORIGIN, DIRECTIONS["east"], DIRECTIONS["south"], 2, run, slope, "linear", 0.35, False,
        )
        assert all(sample_cell_occupancy_mask(field, pos)[1] for pos in actual)

        # 高さが変わる境目には、左右いずれか一方に接続セルが1個あればよい。
        bridges = []
        transition_columns = set()
        for z, ((lower, _), (upper, _)) in enumerate(zip(levels, levels[1:])):
            if lower != upper:
                bridges.append({Vec3(x, y, column) for x in (0, 1)
                                for y, column in ((upper, z), (lower, z + 1))})
                transition_columns.update((z, z + 1))
        extras = actual.keys() - slab_cells.keys()
        assert len(extras) == len(bridges)
        assert all(len(extras & candidates) == 1 for candidates in bridges)
        full_cells = {pos for pos, state in actual.items() if state == FULL}
        assert len(full_cells) <= len(bridges)
        assert all(pos.z in transition_columns for pos in full_cells)
        assert all(actual[pos].get("type") == half
                   for pos, half in slab_cells.items() if pos not in full_cells)
        for pos in full_cells:
            # 上下どちらのハーフに戻しても、面で接続できなくなることを確かめる。
            for half in ("bottom", "top"):
                volume.set(pos, BlockState.parse(f"{SLAB}[type={half}]"), source_id="shape")
                assert hard_counts(volume)["UNGROUNDED_COMPONENT"] > 0, (pos, half)
            volume.set(pos, FULL, source_id="shape")
    assert_legal(volume)


def plate(bottom, top, supports, constraints):
    volume = BlockVolume()
    for x, z, y in product(range(5), range(3), supports):
        volume.set(Vec3(x, y, z), SUPPORT, source_id="wall")
    return solve(BoxField((0, bottom, 0), (5, top, 3)), volume=volume, constraints=constraints)


@pytest.mark.parametrize("bottom,top,supports,expected", (*PLATES, (0.32, 0.68, (), None)))
def test_floating_plate(bottom, top, supports, expected):
    constraints = NO_SLAB if expected is None and not supports else PlacementConstraints()
    volume = plate(bottom, top, supports, constraints)
    expected_id = SLAB if expected else FULL.id
    assert {(pos.x, pos.z): (state.id, state.get("type"))
            for pos, state in occupied(volume).items() if pos.y == 0} == {
        (x, z): (expected_id, expected) for x, z in product(range(5), range(3))
    }
    assert_legal(volume, constraints, ground_y=min((0, *supports)))


def material_ranking(usage):
    index = load_full_block_index("26.4.1")
    smooth = index.get("minecraft:smooth_stone")
    bricks = index.get("minecraft:stone_bricks")
    target = tuple(0.75 * a + 0.25 * b for a, b in
                   zip(smooth.face_oklab["side"], bricks.face_oklab["side"], strict=True))
    weights = SoftWeights(usage=0.0) if usage in ("floor", None) else SoftWeights()
    query = BlockSelectionQuery(hard=HardConstraints(shapes=("full",)),
                                soft=SoftConstraints(usage=usage, material="stone", target_oklab=target, weights=weights))
    return index.select(query, allowed={smooth.block_id, bricks.block_id}.__contains__)


@pytest.mark.parametrize("usage,penalty", (("roof", 0.14), ("wall", 0.09), ("floor", 0.0)))
def test_material_preference(usage, penalty):
    ranked = material_ranking(usage)
    best = "stone_bricks" if penalty else "smooth_stone"
    assert ranked[0].block_id == f"minecraft:{best}"
    by_id = {candidate.block_id: candidate for candidate in ranked}
    assert by_id["minecraft:smooth_stone"].score_breakdown.get("family_shape_penalty", 0.0) == pytest.approx(penalty)
    assert by_id["minecraft:stone_bricks"].score_breakdown.get("family_shape_penalty", 0.0) == 0
    if usage == "floor":
        baseline = material_ranking(None)
        assert [(c.block_id, c.score) for c in ranked] == [(c.block_id, c.score) for c in baseline]


def test_explicit_material_selection():
    slot = SlotIntent(fixed_block="minecraft:smooth_stone")
    intent = PaletteIntent(theme="medieval", roof=slot)
    palette = resolve_material_palette(intent)
    assert palette.roof.primary == "minecraft:smooth_stone"
    assert palette.roles["roof_slab"] == "minecraft:smooth_stone_slab"
    with pytest.raises(PaletteResolutionError, match="派生形状"):
        resolve_material_palette(replace(intent, roof=replace(slot, required_family_shapes=("stairs",))))
    automatic = resolve_material_palette(replace(intent, roof=SlotIntent(required_family_shapes=("stairs",))))
    assert automatic.roles["roof_stairs"].endswith("_stairs")


def test_placement_constraints_toml(tmp_path):
    config = tmp_path / "worldforge.constraints.toml"
    config.write_text('[constraints]\nnormal_placement_only = true\ndenied_blocks = ["stone_brick_slab"]\n',
                      encoding="utf-8")
    constraints = load_placement_constraints(tmp_path, {"denied_blocks": ["stone_brick_stairs"]})
    assert constraints == PlacementConstraints(normal_placement_only=True, denied_blocks=frozenset({
        SLAB, "minecraft:stone_brick_stairs",
    }))
    volume = plate(0.32, 0.68, (), constraints)
    assert set(occupied(volume).values()) == {FULL}
    assert_legal(volume, constraints)


class ExtrudedSlope(GeometryField):
    bounds = AABB(ORIGIN, Vec3(7, 3, 3))

    def __init__(self, chamfer):
        self.chamfer = chamfer

    def eval_signed(self, points):
        x, y, _ = points.T
        slope = y - 0.5 * x - 0.25
        if self.chamfer:
            return np.maximum(y - 2.5, slope)
        return slope


@pytest.mark.parametrize("chamfer", (False, True), ids=("slope", "chamfer"))
def test_extruded_slope_and_chamfer(chamfer):
    volume = solve(ExtrudedSlope(chamfer))
    cells = occupied(volume)
    for x, y in product(range(8), range(4)):
        row = [cells.get(Vec3(x, y, z)) for z in range(4)]
        assert row == [row[0]] * 4, (x, y, row)
    assert cells[Vec3(7, 0, 0)] == FULL
    assert any(state.id.endswith("_stairs") or state.id == SLAB for state in cells.values())
    if chamfer:
        assert not any(pos.y >= 3 for pos in cells)
    else:
        assert any(pos.y == 3 for pos in cells)
    assert_legal(volume)


def test_horizontal_surface_without_slabs():
    volume = solve(BoxField((0, 0, 0), (6, 0.625, 4)), constraints=NO_SLAB)
    assert occupied(volume) == {Vec3(x, 0, z): FULL for x, z in product(range(6), range(4))}
    assert_legal(volume, NO_SLAB)


def sphere():
    field = SphereShellField((0.5, 4.5, 0.5), 4, 1)
    return field, solve(field)


def test_sphere_shell():
    field, volume = sphere()
    assert Vec3(0, 4, 0) not in occupied(volume)
    _verify_air(field, volume)
    assert_legal(volume)


def trapdoor(backing):
    volume = BlockVolume()
    if backing:
        volume.set(DIRECTIONS["south"], SUPPORT, source_id="wall")
    return solve(BoxField((0, 0, 13 / 16), (1, 1, 1)), "bamboo_planks", volume=volume)


def test_cutout_trapdoor_backing():
    backed = trapdoor(True)
    state = backed.get(ORIGIN)
    assert state.id == "minecraft:bamboo_trapdoor"
    assert state.get("open") == "true"
    assert state.get("powered") == "false"
    unbacked = occupied(trapdoor(False))
    assert all(state.id != "minecraft:bamboo_trapdoor" for state in unbacked.values())
    assert_legal(backed)
