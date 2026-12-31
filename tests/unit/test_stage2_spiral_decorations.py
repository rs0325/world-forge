"""外殻スパイラル装飾の形状、施工制約、Authoring IR 統合を検証する。"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator

from worldforge.blockdata.geometry import contact_pixels
from worldforge.blockdata.index import default_block_index
from worldforge.ir.auto_state import AutoStateLinker
from worldforge.ir.compiler import compile_authoring_ir
from worldforge.ir.constraints import PlacementConstraints
from worldforge.ir.geometry_field import LoftField
from worldforge.ir.normalizer import normalize_authoring_ir
from worldforge.ir.primitives import generate_cylinder_wall
from worldforge.ir.schema import AUTHORING_IR_VERSION, ClearanceReservation, load_parts_catalog
from worldforge.ir.shape_solver import VoxelShapeSolver
from worldforge.ir.spiral_ops import _outer_loops, spiral_wrap
from worldforge.model.block import BlockState
from worldforge.model.errors import WorldForgeError
from worldforge.model.transform import DIRECTIONS, Transform
from worldforge.model.vec import AABB, Vec3
from worldforge.storage.volume import BlockVolume, CellAttributes
from worldforge.verify.contact import is_air_state
from worldforge.verify.engine import VerificationEngine

_ORIGIN = Vec3(0, 0, 0)
_STRICT = PlacementConstraints(
    survival_obtainable_only=True, survival_constructible_only=True,
    normal_placement_only=True, survival_state_only=True, respect_physics=True,
)


def _cylinder(radius=6, thickness=2, height=12, block="stone_bricks"):
    volume = BlockVolume()
    placed = generate_cylinder_wall(
        volume, _ORIGIN, radius, thickness=thickness, height=height, block=f"minecraft:{block}",
    ).placed_cells
    return volume, placed


@pytest.mark.parametrize("radius", (2, 3, 4, 6, 8, 10))
@pytest.mark.parametrize("thickness", (1, 2, 3))
def test_cylinder_band_keeps_every_shell_cell_and_attributes(radius, thickness):
    height = (6, 12, 20)[(radius + thickness) % 3]
    volume, shell = _cylinder(radius, thickness, height)
    attrs = CellAttributes(role="wall", element="basic_shape")
    south = Vec3(0, height - 1, radius)
    volume.set(south, volume.get(south), attrs)
    result = spiral_wrap(volume, shell, total_twist_deg=90)
    assert Vec3(radius, 0, 0) in result.placed_cells
    assert south in result.placed_cells
    assert volume.attributes(south) == attrs
    assert set(volume.positions()) == set(shell)
    assert all(not is_air_state(state) for _, state in volume)
    assert len(set(result.placed_cells)) == height


@pytest.mark.parametrize("twist,strands,width", [(90, 1, 2), (180, 2, 1), (360, 3, 2), (180, 4, 1)])
def test_phase_pitch_period_direction_and_determinism(twist, strands, width):
    def run(**props):
        volume, shell = _cylinder(height=12)
        return spiral_wrap(volume, shell, strands=strands, band_width=width, **props).placed_cells

    first = run(total_twist_deg=twist, start_angle_deg=23)
    assert first == run(pitch=11 * 360 / twist, start_angle_deg=23)
    assert first == run(total_twist_deg=twist, start_angle_deg=383)
    assert first == run(total_twist_deg=twist, start_angle_deg=23)
    mirror = Transform.mirror("z", 0)
    assert {mirror.apply(pos) for pos in first} == set(run(
        total_twist_deg=twist, direction="ccw", start_angle_deg=-23,
    ))
    endpoint = [p for p in first if p.y == 11]
    want = (23 + twist) % 360
    error = min(abs((math.degrees(math.atan2(p.z, p.x)) - want + 180) % 360 - 180) for p in endpoint)
    assert error <= math.degrees(math.atan2(1, 5))


@pytest.mark.parametrize("base,accent", [
    ("stone_bricks", "chiseled_stone_bricks"),
    ("deepslate_bricks", "deepslate_tiles"),
    ("oak_planks", "spruce_planks"),
    ("waxed_copper_block", "cut_copper"),
])
@pytest.mark.parametrize("style", ("band", "flute", "rib", "profile"))
def test_material_and_style_sweep(base, accent, style):
    volume = BlockVolume()
    shell = tuple(Vec3(x, y, z) for x in range(-4, 5) for y in range(6) for z in range(-4, 5))
    for pos in shell:
        volume.set(pos, BlockState.parse(f"minecraft:{base}"))
    profile = [{"dv": 0, "dw": 1, "block_shape": "stairs_bottom", "facing_mode": "inward"}] if style == "profile" else None
    result = spiral_wrap(
        volume, shell, style="rib" if profile else style, profile=profile,
        constraints=_STRICT, roles={role: f"minecraft:{accent}" for role in ("accent", "trim")},
        total_twist_deg=90, start_angle_deg=10,
    )
    AutoStateLinker().apply(volume)
    index = default_block_index()
    shell_set = set(shell)
    if style == "flute":
        assert result.carved_cells and not result.placed_cells
        assert all(pos in shell_set and max(abs(pos.x), abs(pos.z)) == 4 for pos in result.carved_cells)
    else:
        assert result.placed_cells and not result.carved_cells
    if style == "band":
        assert set(result.placed_cells) <= shell_set
    for pos in set(result.placed_cells) - shell_set:
        state = volume.get(pos)
        neighbors = {name: volume.get(pos + delta) for name, delta in DIRECTIONS.items() if volume.get(pos + delta)}
        assert _STRICT.allows_candidate(state, index, neighbors=neighbors)
        assert any(
            contact_pixels(index.visual_shape(state), face, index.visual_shape(neighbor)) >= 16
            for face, neighbor in neighbors.items() if pos + DIRECTIONS[face] in shell_set
        )
        assert not state.id.endswith(("_wall", "_fence", "_bars"))
        assert state.get("type") != "double"
        if "copper" in state.id:
            assert state.id.startswith("minecraft:waxed_")
    report = VerificationEngine().verify(volume, build_id="spiral", revision=1, ground_y=0)
    assert report.violations == ()


def _assert_connected(volume, positions):
    index = default_block_index()
    remaining = set(positions)
    pending = [remaining.pop()]
    while pending:
        pos = pending.pop()
        for face, delta in DIRECTIONS.items():
            if (neighbor := pos + delta) in remaining and contact_pixels(
                index.visual_shape(volume.get(pos)), face, index.visual_shape(volume.get(neighbor)),
            ) >= 16:
                remaining.remove(neighbor)
                pending.append(neighbor)
    assert not remaining


def test_rib_faces_connect_at_every_layer_and_convex_corner():
    volume, shell = _cylinder()
    result = spiral_wrap(volume, shell, style="rib", total_twist_deg=180, start_angle_deg=7)
    assert set(range(12)) == {pos.y for pos in result.placed_cells}
    _assert_connected(volume, result.placed_cells)


def test_bottom_slab_rib_rejects_disconnected_vertical_steps_before_writing():
    volume, shell = _cylinder(height=12)
    original = dict(volume)
    with pytest.raises(WorldForgeError, match="実面接触"):
        spiral_wrap(
            volume, shell, style="rib", total_twist_deg=30,
            profile=[{"dv": 0, "dw": 1, "block_shape": "slab_bottom"}],
        )
    assert dict(volume) == original


@pytest.mark.parametrize("setback", [1, 2])
def test_rib_continues_when_the_supporting_wall_steps_inward(setback):
    volume = BlockVolume()
    block = BlockState.of("minecraft:stone_bricks")
    for y in range(12):
        radius = 4 if y < 6 else 4 - setback
        for x in range(-radius, radius + 1):
            for z in range(-radius, radius + 1):
                volume.set(Vec3(x, y, z), block)
    result = spiral_wrap(
        volume, tuple(volume.positions()), style="rib", start_angle_deg=-15, total_twist_deg=30,
    )
    assert set(range(12)) == {pos.y for pos in result.placed_cells}
    _assert_connected(volume, result.placed_cells)


def test_flute_keeps_existing_backing_of_a_closed_hollow_tower():
    volume, shell = _cylinder(thickness=3)
    wall = BlockState.parse("minecraft:stone_bricks")
    for x in range(-6, 7):
        for z in range(-6, 7):
            if x * x + z * z <= 36:
                for y in (-1, 12):
                    volume.set(Vec3(x, y, z), wall)
    before = dict(volume)
    result = spiral_wrap(volume, shell, style="flute", y_margin_bottom=1, y_margin_top=1)
    assert result.carved_cells
    assert all(state == before[pos] for pos, state in volume if pos not in result.carved_cells)
    assert all(volume.get(Vec3(0, y, 0)) is None for y in range(12))
    assert VerificationEngine().verify(volume, build_id="flute", revision=1, ground_y=-1).violations == ()


@pytest.mark.parametrize("reserved", [False, True])
def test_missing_cells_and_reservations_leave_an_opening_in_a_hollow_tower(reserved):
    volume, shell = _cylinder()
    opening = [
        p for p in shell if 2 <= p.y <= 7 and p.x >= 3 and abs(p.z) <= 2
    ]
    # 東端の外寸が変わり、開口を通して室内に達する。
    for pos in opening:
        volume.set(pos, BlockState.of("minecraft:air"))
    clearances = [ClearanceReservation("door", "opening", AABB(pos, pos)) for pos in opening] if reserved else []
    result = spiral_wrap(volume, shell, total_twist_deg=120, start_angle_deg=-60, clearances=clearances)
    assert any(pos.y < 2 or pos.y > 7 for pos in result.placed_cells)
    assert set(result.placed_cells).isdisjoint(opening)
    assert all(math.hypot(pos.x, pos.z) >= 5 for pos in result.placed_cells)


@pytest.mark.parametrize("restore", ["shell", "opening", None])
def test_full_height_opening_never_exposes_the_inner_wall_to_flute(restore):
    volume, shell = _cylinder(thickness=3)
    opening = {pos for pos in shell if pos.x >= 3 and abs(pos.z) <= 2}
    for pos in opening:
        volume.set(pos, BlockState.of("minecraft:air"))
    remaining = tuple(pos for pos in shell if pos not in opening)
    original = dict(volume)
    props = dict(style="flute", total_twist_deg=120, start_angle_deg=-60, y_margin_bottom=1, y_margin_top=1)
    if restore is None:
        with pytest.raises(WorldForgeError, match="外周と内壁を区別"):
            spiral_wrap(volume, remaining, **props)
        assert dict(volume) == original
        return

    clearances = [
        ClearanceReservation("shaft", "opening", AABB(pos, pos)) for pos in opening
    ] if restore == "opening" else []
    target = shell if restore == "shell" else remaining
    with pytest.raises(WorldForgeError, match="内側へ貫通"):
        spiral_wrap(volume, target, target_sources={"shaft"}, clearances=clearances, **props)
    assert dict(volume) == original

    props["start_angle_deg"] = 90
    result = spiral_wrap(volume, target, target_sources={"shaft"}, clearances=clearances, **props)
    assert result.carved_cells
    assert set(result.carved_cells).isdisjoint(opening)
    assert all(math.hypot(pos.x, pos.z) >= 5 for pos in result.carved_cells)


@pytest.mark.parametrize("props,match", [
    ({"strands": 100}, "重な"),
    ({"total_twist_deg": 0.001}, "識別"),
    ({"y_margin_bottom": 11}, "高さ"),
    ({"style": "flute"}, "フル不透過"),
])
def test_infeasible_geometry_preserves_input(props, match):
    volume, shell = _cylinder(thickness=1)
    original = dict(volume)
    with pytest.raises(WorldForgeError, match=match):
        spiral_wrap(volume, shell, **props)
    assert dict(volume) == original


def _wrap(**props):
    return {"id": "wrap", "type": "decor.spiral_wrap", "host": "floor", "props": props}


def _shape(name, geometry, **coords):
    return {"id": name, "type": "shape.geometry", "host": "floor", "props": {"geometry": geometry}, **coords}


def _box(lo, hi):
    return {"type": "box", "minimum": list(lo), "maximum": list(hi)}


def _ir(*parts, ops=(), envelope="none"):
    return {
        "irVersion": AUTHORING_IR_VERSION,
        "buildings": [{
            "id": "tower", "size": [19, 19], "facing": "south", "envelope": envelope,
            "stories": [{"id": "main", "height": 20, "parts": list(parts), "ops": list(ops)}],
            "roof": {"type": "none"},
        }],
    }


def _compile(*parts, **kwargs):
    return compile_authoring_ir(_ir(*parts, **kwargs), target_stage="openings_trims", constraints=_STRICT)


def _decoration(result):
    return {pos for pos in result.volume.positions() if ".wrap" in (result.volume.source_id_at(pos) or "")}


@pytest.mark.parametrize("props", [
    {"total_twist_deg": 90, "pitch": 8}, {"pitch": 0}, {"total_twist_deg": -5}, {"start_angle_deg": float("inf")},
    {"pitch": float("nan")}, {"strands": 0}, {"y_margin_top": -1}, {"style": "flute", "profile": [{"dv": 0, "dw": 1}]},
    {"style": "rib", "profile": [{"dv": 0, "dw": 2}]}, {"totalTwistDeg": 180},
])
def test_schema_and_normalizer_reject_invalid_props(props):
    path = Path(__file__).resolve().parents[2] / "data" / "schemas" / "authoring_ir.schema.json"
    validator = Draft202012Validator(json.loads(path.read_text(encoding="utf-8")))
    assert "decor.spiral_wrap" in load_parts_catalog()["parts"]
    validator.validate(_ir(_wrap()))
    if all(not isinstance(value, float) or math.isfinite(value) for value in props.values()):
        assert not validator.is_valid(_ir(_wrap(**props)))
    with pytest.raises(WorldForgeError, match="props"):
        normalize_authoring_ir(_ir(_wrap(**props)))


def test_band_preserves_the_explicit_copper_accent():
    shaft = _shape("shaft", _box((-4, 0, -4), (4, 11, 4)), u=9, v=7)
    shaft["roles"] = {"wall": "minecraft:stone_bricks"}
    wrap = _wrap(target="shaft", total_twist_deg=90)
    wrap["roles"] = {"accent": "minecraft:waxed_cut_copper"}
    result = _compile(shaft, wrap)
    marks = _decoration(result)
    assert marks
    assert {result.volume.get(pos).id for pos in marks} == {"minecraft:waxed_cut_copper"}


def test_implicit_box_target_and_openings_stage():
    bare = compile_authoring_ir(_ir(_wrap(), envelope="box"), target_stage="envelope_roof")
    decorated = _compile(_wrap(), envelope="box")
    assert _decoration(decorated)
    assert set(bare.volume.positions()) == set(decorated.volume.positions())
    assert all(bare.volume.attributes(p) == decorated.volume.attributes(p) for p in _decoration(decorated))


@pytest.mark.parametrize("axis,at", [("x", 9), ("z", 7)])
def test_ir_mirror_moves_target_phase_and_profile(axis, at):
    shaft = _shape("shaft", _box((-4, 0, -4), (4, 11, 4)), u=9, v=7)
    wrap = _wrap(target="shaft", style="rib", start_angle_deg=17, total_twist_deg=90, profile=[
        {"dv": 0, "dw": 1, "block_shape": "stairs_bottom", "facing_mode": "along"},
    ])

    def mirror(target):
        return {"op": "mirror", "axis": axis, "at": at, "keepOriginal": False, "target": target}

    base = _compile(shaft, wrap)
    reflected = _compile(ops=[mirror([shaft, wrap])])
    twice = _compile(ops=[mirror(mirror([shaft, wrap]))])
    transform = Transform.mirror(axis, at)
    props = next(p.props for p in reflected.normalized_ir.buildings[0].stories[0].parts if p.part_type == "decor.spiral_wrap")
    assert props["direction"] == "ccw"
    assert props["start_angle_deg"] == (180 - 17 if axis == "x" else 360 - 17)
    assert dict(reflected.volume) == {transform.apply(p): transform.apply_state(s) for p, s in base.volume}
    assert dict(twice.volume) == dict(base.volume)


@pytest.mark.parametrize("sides,height", [(4, 6), (6, 12), (8, 20)])
def test_polygon_loft_twist_is_not_added_to_the_decoration_phase(sides, height):
    profile = {"type": "regular_polygon", "sides": sides, "radius": 6}
    loft = LoftField(
        (0, 0, 0), (0, height, 0), [{"t": 0, "profile": profile}, {"t": 1, "profile": profile, "twist_deg": 90}],
        stepped_twist=True,
    )
    volume = BlockVolume()
    shell = VoxelShapeSolver().solve(loft, volume, "minecraft:stone_bricks", source_id="shaft").placed_cells
    before = set(volume.positions())
    marks = spiral_wrap(volume, shell, total_twist_deg=90).placed_cells
    end_y = max(p.y for p in shell)
    end = next(p for p in marks if p.y == end_y)
    assert abs(end.x) <= 1 and end.z > 0
    assert set(volume.positions()) == before


def test_separate_outer_loops_and_stepped_compound_tower():
    assert sorted(len(loop) for loop in _outer_loops({(0, 0), (1, 1)})) == [4, 4]
    shaft = _shape("shaft", {"type": "union", "children": [
        _box((1, 0, 2), (7, 6, 8)), _box((2, 6, 3), (6, 12, 7)), _box((11, 0, 2), (17, 12, 8)),
    ]})
    result = _compile(shaft, _wrap(target="shaft", total_twist_deg=180))
    marks = _decoration(result)
    assert len(marks) == 24
    assert all(pos.x < 8 or pos.x >= 11 for pos in marks)


@pytest.mark.parametrize("y_start,y_end", [(2, 8), (0, 11)])
def test_cylinder_opening_breaks_contour_without_decorating_interior(y_start, y_end):
    shaft = {"id": "shaft", "type": "shape.cylinder_wall", "host": "floor", "u": 10, "v": 8, "props": {
        "outer_radius": 6, "height": 12, "thickness": 2,
        "openings": [{"y_start": y_start, "y_end": y_end, "direction": "east", "width": 7}],
    }}
    result = _compile(shaft, _wrap(target="tower.main.shaft", total_twist_deg=90, start_angle_deg=-40))
    assert result.clearances
    marks = _decoration(result)
    assert marks and len(marks) < 12
    assert not any(res.bounds.contains(pos) for res in result.clearances for pos in marks)
    assert all(math.hypot(pos.x - 10, pos.z - 10) >= 5 for pos in marks)


def test_height_one_missing_ambiguous_and_cyclic_targets():
    volume, shell = _cylinder(height=1)
    with pytest.raises(WorldForgeError, match="高さ"):
        spiral_wrap(volume, shell)
    shaft = _shape("shaft", _box((-2, 0, -2), (2, 6, 2)), u=4, v=7)
    repeat = {"op": "repeat", "count": 2, "step": 8, "target": shaft}
    with pytest.raises(WorldForgeError, match="曖昧"):
        _compile(_wrap(target="shaft"), ops=[repeat])
    with pytest.raises(WorldForgeError, match="未生成"):
        _compile(_wrap(target="missing"))
    with pytest.raises(WorldForgeError, match="循環"):
        _compile(_wrap(target="wrap"))


@pytest.mark.parametrize("reference", ["shaft", "tower.main.saved.shaft"])
def test_repeat_binds_each_spiral_to_its_own_target_instance(reference):
    shaft = _shape("shaft", _box((-2, 0, -2), (2, 6, 2)), u=4, v=7)
    shaft["sourceId"] = "tower.main.saved.shaft"
    wrap = _wrap(target=reference, style="band")
    repeat = {"op": "repeat", "count": 2, "step": 8, "target": [shaft, wrap]}
    result = _compile(ops=[repeat])
    marks = _decoration(result)
    assert len(marks) == 12
    for slot, center_x in enumerate((4, 12)):
        branch = {p for p in marks if result.volume.source_id_at(p).endswith(f"@rep[{slot}]")}
        assert len(branch) == 6
        assert all(abs(p.x - center_x) <= 2 for p in branch)
