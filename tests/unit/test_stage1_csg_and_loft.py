"""連続場での CSG・ロフトと Authoring IR の施工を検証する。"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from jsonschema import Draft202012Validator

from worldforge.blockdata.index import default_block_index
from worldforge.bridge.diff import AIR
from worldforge.ir.compiler import compile_authoring_ir, patch_part
from worldforge.ir.constraints import PlacementConstraints
from worldforge.ir.geometry_field import (
    BoxField,
    DifferenceField,
    IntersectionField,
    LoftField,
    SphereShellField,
    UnionField,
    sample_cell_occupancy_mask,
)
from worldforge.ir.normalizer import make_horizontal_frame, make_wall_frame
from worldforge.ir.schema import ClearanceReservation, NormalizedIR
from worldforge.ir.shape_solver import VoxelShapeSolver
from worldforge.model.block import BlockState
from worldforge.model.errors import WorldForgeError
from worldforge.model.transform import Transform
from worldforge.model.vec import AABB, Vec3
from worldforge.storage.volume import BlockVolume, CellAttributes
from worldforge.verify.engine import VerificationEngine


def _box(lo, hi, role=None):
    return {"type": "box", "minimum": list(lo), "maximum": list(hi),
            **({"role": role} if role is not None else {})}


def _part(name, geometry, host="floor", **props):
    return {"id": name, "type": "shape.geometry", "host": host, "props": {"geometry": geometry, **props}}


def _ir(parts=(), *, ops=(), defs=None, envelope="none", roof=None, **fields):
    return {
        "irVersion": "worldforge.authoring.v1",
        "defs": defs or {},
        "buildings": [{
            "id": "hall", "size": [15, 15], "facing": "south", "envelope": envelope,
            "roof": roof or {"type": "none"},
            "stories": [{"id": "ground", "height": 6, "parts": list(parts), "ops": list(ops)}],
        }],
        **fields,
    }


def _cells(result, source_id):
    return {pos: state for pos, state in result.volume
            if state != AIR and result.volume.source_id_at(pos) == source_id}


@pytest.mark.parametrize(
    ("operation", "xs", "bounds"),
    [(UnionField, {0, 1, 2}, (0, 2)), (DifferenceField, {0}, (0, 1)),
     (IntersectionField, {1}, (1, 1))],
)
def test_csg_bounds_occupancy_and_verification(operation, xs, bounds):
    left = BoxField((0, 0, 0), (2, 1, 1))
    right = BoxField((1, 0, 0), (3, 1, 1))
    field = operation(left, right)
    assert field.bounds == AABB(Vec3(bounds[0], 0, 0), Vec3(bounds[1], 0, 0))
    assert field.lipschitz_bound == 1
    volume = BlockVolume()
    VoxelShapeSolver().solve(field, volume, "minecraft:stone_bricks", source_id="csg")
    assert {pos.x for pos, state in volume if state != AIR} == xs
    assert VerificationEngine().verify(volume, build_id="csg", revision=1, ground_y=0).violations == ()


def test_empty_intersection_in_one_voxel_and_nested_union():
    left = BoxField((0, 0, 0), (0.4, 1, 1))
    right = BoxField((0.6, 0, 0), (1, 1, 1))
    empty = IntersectionField(left, right)
    assert empty.bounds is None
    assert UnionField(empty, left).bounds == left.bounds
    result = VoxelShapeSolver().solve(empty, BlockVolume(), "minecraft:stone", source_id="empty")
    assert result.placed_cells == ()


def test_csg_active_normals_and_shell_protection():
    shell = SphereShellField((0, 0, 0), 4, 1)
    notch = BoxField((3.25, -1, -1), (5, 1, 1))
    tunnel = BoxField((1, -1, -1), (5, 1, 1))
    assert DifferenceField(shell, notch).protected_interior_points() == ((0, 0, 0),)
    drilled = DifferenceField(shell, tunnel)
    assert not drilled.is_closed_shell
    assert drilled.protected_interior_points() == ()
    assert drilled.eval_interior_cavity(np.zeros((1, 3))) is None
    np.testing.assert_allclose(drilled.eval_normal(np.array([[3.5, 1.0, 0]])), [[0, -1, 0]])
    assert IntersectionField(shell, BoxField((-6,) * 3, (6,) * 3)).is_closed_shell
    assert not IntersectionField(shell, BoxField((0, -6, -6), (6,) * 3)).is_closed_shell
    enclosed = DifferenceField(BoxField((-5,) * 3, (5,) * 3), BoxField((-1,) * 3, (2,) * 3))
    assert enclosed.is_closed_shell
    assert enclosed.protected_interior_points() == ((0.5,) * 3,)


def test_difference_protects_exactly_one_enclosed_cell():
    outer = BoxField((-3,) * 3, (4,) * 3)
    field = DifferenceField(outer, BoxField((0,) * 3, (1,) * 3))
    assert field.is_closed_shell
    assert field.protected_interior_points() == ((0.5, 0.5, 0.5),)
    assert field.eval_interior_cavity(np.array([[0.5, 0.5, 0.5]]))[0] == -0.5
    volume = BlockVolume()
    VoxelShapeSolver().solve(field, volume, "minecraft:stone_bricks", source_id="cell_cavity")
    assert volume.get(Vec3(0, 0, 0)) in (None, AIR)
    assert VerificationEngine().verify(volume, build_id="cavity", revision=1, ground_y=-3).violations == ()
    partial = DifferenceField(outer, BoxField((0,) * 3, (0.75, 1, 1)))
    assert not partial.is_closed_shell and not partial.protected_interior_points()


@pytest.mark.parametrize("kind", ["union", "intersection", "difference"])
def test_ir_material_assignment_and_cut_surface(kind):
    left = _box((0, 0, 0), (3, 2, 2), "trim")
    right = _box((2, 0, 0), (4, 2, 2), "accent")
    part = _part("mixed", {"type": kind, "children": [left, right]})
    part["roles"] = {"trim": "minecraft:stone_bricks", "accent": "minecraft:bricks"}
    result = compile_authoring_ir(_ir([part]), target_stage="openings_trims")
    frame = make_horizontal_frame("floor", "south", (0, 0), (15, 15), 1)
    origin = frame.origin
    overlap = origin + Vec3(2 if kind != "difference" else 1, 0, 0)
    assert result.volume.get(overlap).id == "minecraft:stone_bricks"
    assert result.volume.attributes(overlap).role == "trim"
    assert result.volume.attributes(overlap).element == "basic_shape"
    if kind == "union":
        other = origin + Vec3(3, 0, 0)
        assert result.volume.get(other).id == "minecraft:bricks"
        assert result.volume.attributes(other).role == "accent"


def _frame(t, kind="circle", **transforms):
    profiles = {
        "circle": {"radius": 2},
        "ellipse": {"radii": [2, 1]},
        "rect": {"width": 4, "height": 2},
        "regular_polygon": {"radius": 2, "sides": 8},
        "polygon": {"vertices": [[-2, -2], [2, -2], [2, 0], [0, 0], [0, 2], [-2, 2]]},
        "arch_profile": {"width": 4, "height": 4, "rise": 2},
    }
    return {"t": t, "profile": {"type": kind, **profiles[kind]}, **transforms}


@pytest.mark.parametrize("interpolation", ["linear", "cubic"])
def test_loft_uses_scale_twist_offset_and_profile_interpolation(interpolation):
    field = LoftField((0, 0, 0), (0, 8, 0), [
        _frame(0, "regular_polygon"),
        _frame(0.5, "circle"),
        _frame(1, "rect", scale=[2, 0.5], twist_deg=90, offset=[3, 1]),
    ], interpolation=interpolation)
    assert UnionField(field, BoxField((10, 0, 0), (11, 1, 1))).lipschitz_bound is None
    points = np.array([[0, 1, 0], [0, 4, 1.9], [3, 7.99, 3.5], [4, 7.99, 3.5], [3, 8.1, 1]])
    assert list(field.eval_signed(points) < 0) == [True, True, True, False, False]


def test_cubic_interpolation_differs_from_linear_between_knots():
    keys = [_frame(0), _frame(0.5, scale=[3, 3]), _frame(1, scale=[3, 3])]
    point = np.array([[4.4, 2, 0]])
    assert LoftField((0, 0, 0), (0, 8, 0), keys).eval_signed(point)[0] > 0
    assert LoftField((0, 0, 0), (0, 8, 0), keys, interpolation="cubic").eval_signed(point)[0] < 0


@pytest.mark.parametrize("angle", (-90, 90))
def test_stepped_loft_keeps_the_rotation_constant_within_each_integer_section(angle):
    profile = {"type": "regular_polygon", "sides": 3, "radius": 7.5}
    keys = [{"t": 0, "profile": profile}, {"t": 1, "profile": profile, "twist_deg": angle}]
    field = LoftField((1, -3, 2), (1, 21, 2), keys, stepped_twist=True)
    radii = np.linspace(4, 8, 5)
    azimuth = np.linspace(0, 2 * np.pi, 72, endpoint=False)
    x = (radii[:, None] * np.cos(azimuth)).ravel() + 1
    z = (radii[:, None] * np.sin(azimuth)).ravel() + 2
    # 外周半径 7.5 と総角度 90 度から 16 回転間隔・17 区画になる。
    for y in range(24):
        expected_angle = angle * (y * 17 // 24) / 16
        reference = LoftField((1, -3, 2), (1, 21, 2), [dict(key, twist_deg=expected_angle) for key in keys])
        for fraction in (1 / 32, 31 / 32):
            points = np.column_stack((x, np.full_like(x, y - 3 + fraction), z))
            np.testing.assert_allclose(field.eval_signed(points), reference.eval_signed(points), atol=1e-12)


def test_stepped_loft_caps_rotation_intervals_at_the_column_height():
    keys = [_frame(0, "rect"), _frame(1, "rect", twist_deg=90)]
    start, end = (0, 0, 0), (0, 2, 0)
    field = LoftField(start, end, keys, stepped_twist=True)
    points = np.array([[1.5, 0.9, 0], [1.5, 1.0, 0], [1.5, 1.1, 0]])
    assert list(field.eval_signed(points) < 0) == [True, False, False]
    single = LoftField(start, (0, 1, 0), keys, stepped_twist=True)
    assert single.eval_signed(points[:1])[0] < 0


@pytest.mark.parametrize(
    ("kind", "inside", "outside"),
    [("ellipse", (0, 0.7), (0, 1.2)), ("polygon", (-1, 1), (1, 1)),
     ("arch_profile", (0.8, 1.5), (1.8, 1.5))],
)
def test_section_shapes(kind, inside, outside):
    field = LoftField((0, 0, 0), (0, 4, 0), [_frame(0, kind), _frame(1, kind)])
    samples = np.array([[x, 2, z] for x, z in (inside, outside)])
    assert list(field.eval_signed(samples) < 0) == [True, False]


def test_loft_closed_and_open_shell():
    keys = [_frame(0, "rect", scale=[2, 2]), _frame(1, "rect", scale=[2, 2])]
    points = np.array([[0, 0.5, 0], [0, 3, 0], [3.5, 3, 0]])
    closed = LoftField((0, 0, 0), (0, 6, 0), keys, shell_thickness=1)
    opened = LoftField((0, 0, 0), (0, 6, 0), keys, shell_thickness=1, closed_ends=False)
    assert closed.is_closed_shell and closed.protected_interior_points()
    assert not opened.is_closed_shell and not opened.protected_interior_points()
    assert list(closed.eval_signed(points) < 0) == [True, False, True]
    assert list(opened.eval_signed(points) < 0) == [False, False, True]
    volume = BlockVolume()
    VoxelShapeSolver().solve(closed, volume, "minecraft:stone_bricks", source_id="loft")
    assert VerificationEngine().verify(volume, build_id="loft", revision=1, ground_y=0).violations == ()


def test_offset_shell_keeps_a_local_cavity_and_bound():
    keys = [_frame(t, offset=[1000, 1000]) for t in (0, 1)]
    loft = LoftField((0, 0, 0), (0, 6, 0), keys, shell_thickness=0.5)
    seed, = loft.protected_interior_points()
    np.testing.assert_allclose((seed[0], seed[2]), (1000, 1000))
    assert loft.bounds.size.x < 8 and loft.bounds.size.z < 8


def test_shell_loft_finds_bulge_between_coarse_samples():
    profile = {"type": "polygon", "vertices": [
        [-120, -0.5], [3, -0.5], [3, -2], [7, -2], [7, -0.5], [120, -0.5],
        [120, 0.5], [7, 0.5], [7, 2], [3, 2], [3, 0.5], [-120, 0.5],
    ]}
    keys = [{"t": t, "profile": profile} for t in (0, 1)]
    field = LoftField((0, 0, 0), (0, 6, 0), keys, shell_thickness=1)
    seeds = np.array(field.protected_interior_points())
    assert field.is_closed_shell and len(seeds)
    assert np.all(field.eval_interior_cavity(seeds) < 0)
    assert 4 < seeds[0, 0] < 6
    assert sample_cell_occupancy_mask(field, Vec3(5, 2, 0))[1] == 0
    assert sample_cell_occupancy_mask(field, Vec3(5, 2, 1))[1] == 4096
    volume = BlockVolume(write_bounds=AABB(Vec3(1, 0, -3), Vec3(8, 5, 2)))
    VoxelShapeSolver().solve(field, volume, "minecraft:stone_bricks", source_id="bulge")
    assert volume.get(Vec3(5, 2, 0)) in (None, AIR)
    assert volume.get(Vec3(5, 2, 1)) == BlockState.parse("minecraft:stone_bricks")


@pytest.mark.parametrize(
    ("keys", "thickness", "match"),
    [
        ([_frame(0)], None, "2 点以上"),
        ([_frame(0), _frame(0.8), _frame(0.6), _frame(1)], None, "昇順"),
        ([_frame(0, scale=[0, 1]), _frame(1)], None, "scale"),
        ([{"t": 0, "profile": {"type": "circle", "radius": 0}}, _frame(1)], None, "寸法"),
        ([{"t": 0, "profile": {"type": "polygon", "vertices": [[0, 0], [2, 2], [0, 2], [2, 0]]}},
          _frame(1)], None, "自己交差"),
        ([_frame(0), _frame(1)], 0, "shell_thickness"),
        ([_frame(0), _frame(1)], 2.5, "内部空洞"),
    ],
)
def test_invalid_loft_reports_reason(keys, thickness, match):
    with pytest.raises(WorldForgeError, match=match):
        LoftField((0, 0, 0), (0, 8, 0), keys, shell_thickness=thickness)


def test_invalid_geometry_ir_reports_nested_field():
    loft = {"type": "loft", "start": [0, 0, 0], "end": [0, 4, 0],
            "keyframes": [_frame(0), _frame(1, scale=[0, 1])]}
    part = _part("invalid", {"type": "union", "children": [_box((0, 0, 0), (1, 1, 1)), loft]})
    with pytest.raises(WorldForgeError, match=r"hall\.ground\.invalid.*children\.1\.keyframes\.1\.scale\.0"):
        compile_authoring_ir(_ir([part]))


@pytest.mark.parametrize("op", ["mirror", "rotate", "radial"])
def test_instance_repeat_spatial_pose_and_material_orientation(op):
    part = _part("section", _box((0, 0, 0), (3, 1, 1), "trim"))
    part["roles"] = {"trim": "minecraft:oak_log[axis=x]"}
    part["position"] = [10, 3, 8]
    repeat = {"op": "repeat", "count": 2, "direction": [0, 1, 0], "step": 3,
              "target": {"op": "instance", "ref": "section", "id": "sweep"}}
    if op == "mirror":
        operation = {"axis": "x", "at": 23, "keepOriginal": True}
        transform = Transform.mirror("x", 23)
    elif op == "rotate":
        operation = {"steps": 4, "center": [30, 30]}
        transform = Transform.rotation(90, Vec3(30, 0, 30))
    else:
        operation = {"count": 4, "center": [40, 40], "radius": 18, "startAngleDeg": 90}
        transform = Transform.rotation(90, Vec3(40, 0, 40))
    ir = _ir(ops=[{"op": op, "target": repeat, **operation}], defs={"section": part})
    result = compile_authoring_ir(ir, target_stage="openings_trims")
    parts = result.normalized_ir.buildings[0].stories[0].parts
    assert all(p.explicit_instance for p in parts)
    a, b, c, _ = parts[:4]
    first = _cells(result, a.source_id)
    assert len(first) == 3
    assert _cells(result, b.source_id) == {p + Vec3(0, 3, 0): s for p, s in first.items()}
    assert _cells(result, c.source_id) == {transform.apply(p): transform.apply_state(s) for p, s in first.items()}


def test_authoring_loft_schema_patch_shader_and_constraints():
    loft = {"type": "loft", "start": [0.5, 0, 0.5], "end": [0.5, 3, 0.5],
            "keyframes": [_frame(0), _frame(1, "rect")], "role": "trim"}
    part = _part("tower", loft)
    part["roles"] = {"trim": "minecraft:stone_bricks"}
    shader = {"seed": 123, "rules": [{
        "target_roles": ["trim"],
        "base_layers": [["minecraft:stone_bricks", 0.5], ["minecraft:cracked_stone_bricks", 0.5]],
    }]}
    raw = _ir([part], materialShader=shader)
    schema = Path("data/schemas/authoring_ir.schema.json")
    Draft202012Validator(json.loads(schema.read_text(encoding="utf-8"))).validate(raw)
    original = compile_authoring_ir(raw)
    sid = "hall.ground.tower"
    assert {s.id for s in _cells(original, sid).values()} >= {
        "minecraft:stone_bricks", "minecraft:cracked_stone_bricks",
    }
    normalized = NormalizedIR.from_dict(original.normalized_ir.to_dict())
    patched = patch_part(normalized, sid, {"props": {"geometry": _box((0, 0, 0), (2, 2, 2), "trim")}})
    assert patched.buildings[0].stories[0].parts[0].props["geometry"]["type"] == "box"
    rebuilt = compile_authoring_ir(patched.to_dict(), target_stage="openings_trims")
    assert len(_cells(rebuilt, sid)) == 8
    constrained = compile_authoring_ir(
        raw, constraints=PlacementConstraints(denied_blocks=frozenset({"minecraft:stone_brick_stairs"})),
    )
    assert _cells(constrained, sid)
    assert all(state.id != "minecraft:stone_brick_stairs" for state in _cells(constrained, sid).values())


def test_geometry_locks_corner_stairs_and_respects_normal_placement():
    state = BlockState.parse("minecraft:stone_brick_stairs[facing=north,half=bottom,shape=outer_left,waterlogged=false]")
    boxes = default_block_index().visual_shape(state).vis_boxes16
    geometry = {"type": "union", "children": [
        _box([v / 16 for v in box[:3]], [v / 16 for v in box[3:]]) for box in boxes
    ]}
    ir = _ir([_part("stairs", geometry, block="minecraft:stone_bricks")])
    result = compile_authoring_ir(ir, target_stage="openings_trims")
    pos, = _cells(result, "hall.ground.stairs")
    assert result.locked_stair_positions == {pos}
    assert result.volume.get(pos).get("shape") in ("outer_left", "outer_right")
    normal = compile_authoring_ir(
        ir, target_stage="openings_trims", constraints=PlacementConstraints(normal_placement_only=True),
    )
    assert not normal.locked_stair_positions


def test_geometry_role_uses_m1_palette():
    part = _part("platform", _box((0, 0, 0), (3, 1, 3), "floor"))
    raw = _ir([part], palette={
        "theme": "classical", "weathering": 0, "maxVariations": 0,
        "floor": {"fixedBlock": "minecraft:oak_log"},
    })
    before = compile_authoring_ir(raw, target_stage="openings_trims")
    after = compile_authoring_ir(raw)
    sid = "hall.ground.platform"
    assert set(_cells(before, sid)) == set(_cells(after, sid))
    assert {state.id for state in _cells(before, sid).values()} == {"minecraft:oak_log"}
    assert all(after.volume.attributes(pos).axis_auto and after.volume.attributes(pos).face == "up"
               for pos in _cells(after, sid))


@pytest.mark.parametrize(("block", "constraints", "reason"), [
    ("minecraft:stone_bricks", PlacementConstraints(denied_blocks=frozenset({"minecraft:stone_bricks"})),
     "minecraft:stone_bricks.*禁止ブロック"),
    ("minecraft:oak_planks", PlacementConstraints(denied_tags=frozenset({"minecraft:planks"})),
     "minecraft:oak_planks.*禁止タグ"),
    ("minecraft:bedrock", PlacementConstraints(survival_obtainable_only=True),
     "minecraft:bedrock.*サバイバル"),
    ("minecraft:waxed_copper_block", PlacementConstraints(
        use_degrading_blocks=True, denied_blocks=frozenset({"minecraft:copper_block"}),
    ), "minecraft:copper_block.*禁止ブロック"),
])
def test_explicit_geometry_block_rejects_material_conflict(block, constraints, reason):
    part = _part("forbidden", _box((0, 0, 0), (2, 2, 2)), block=block)
    with pytest.raises(WorldForgeError, match=rf"hall\.ground\.forbidden.*props\.block.*wall.*{reason}"):
        compile_authoring_ir(_ir([part]), target_stage="openings_trims", constraints=constraints)


def test_explicit_geometry_role_rejects_copper_target():
    part = _part("cladding", _box((0, 0, 0), (2, 2, 2), "trim"))
    part["roles"] = {"trim": "minecraft:waxed_copper_block"}
    with pytest.raises(WorldForgeError, match=r"hall\.ground\.cladding.*roles\.trim.*minecraft:copper_block.*禁止ブロック"):
        compile_authoring_ir(
            _ir([part]), target_stage="openings_trims",
            constraints=PlacementConstraints(
                use_degrading_blocks=True, denied_blocks=frozenset({"minecraft:copper_block"}),
            ),
        )


def test_diagonal_radial_retains_continuous_orientation():
    part = _part("beam", _box((0, 0, 0), (7, 1, 1)), block="minecraft:stone_bricks")
    part["position"] = [0, 1, 0]
    operation = {"op": "radial", "count": 8, "center": [30, 30], "radius": 19,
                 "startAngleDeg": 90, "target": part}
    result = compile_authoring_ir(_ir(ops=[operation]), target_stage="openings_trims")
    _, diagonal, *_ = result.normalized_ir.buildings[0].stories[0].parts
    cells = _cells(result, diagonal.source_id)
    assert len({p.x for p in cells}) >= 4 and len({p.z for p in cells}) >= 4
    rebuilt = compile_authoring_ir(result.normalized_ir.to_dict(), target_stage="openings_trims")
    assert _cells(rebuilt, diagonal.source_id) == cells


@pytest.mark.parametrize("host", ["south", "floor", "roof"])
def test_compile_carves_generated_hosts_only(host):
    base = _ir(envelope="box", roof={"type": "gable"} if host == "roof" else None)
    original = compile_authoring_ir(base, target_stage="openings_trims")
    if host == "south":
        source = "hall.ground.walls.south"
        frame = make_wall_frame("south", (0, 0), (15, 15), 1)
    elif host == "floor":
        source = "hall.ground.floor"
        frame = make_horizontal_frame("floor", "south", (0, 0), (15, 15), 1)
    else:
        source = "hall.roof.gable"
        roof = original.normalized_ir.buildings[0].roof
        frame = make_wall_frame("south", (0, 0), (15, 15), roof.base_y - 1)
    target = next(iter(_cells(original, source)))
    delta = target - frame.origin
    cutter = _part("cut", _box(tuple(delta), tuple(delta + Vec3(1, 1, 1))),
                   host=frame.host, carve_host=True)
    building = base["buildings"][0]
    scope = building["roof"] if host == "roof" else building["stories"][0]
    scope["parts"] = [cutter]
    result = compile_authoring_ir(base, target_stage="openings_trims")
    assert result.volume.get(target) == AIR
    assert _cells(result, source) == {p: s for p, s in _cells(original, source).items() if p != target}
    assert ClearanceReservation(
        f"hall.{'roof' if host == 'roof' else 'ground'}.cut", "opening", AABB(target, target),
    ) in result.clearances


def test_host_cut_respects_clearances_entities_sources_and_material():
    volume = BlockVolume()
    masonry = BlockState.parse("minecraft:stone_bricks")
    attributes = CellAttributes(role="foundation", element="wall", face="south")
    for x in range(5):
        volume.set(Vec3(x, 0, 0), masonry, attributes, source_id="host" if x != 3 else "other")
    volume.set(Vec3(4, 0, 0), BlockState.parse("minecraft:chest"), source_id="host")
    reserved = Vec3(1, 0, 0)
    report = VoxelShapeSolver().solve(
        BoxField((0, 0.5, 0), (5, 1, 1)), volume, "minecraft:bricks", source_id="cut",
        carve_only=True, editable_source_ids=("host",),
        clearances=(ClearanceReservation("opening", "access", AABB(reserved, reserved)),),
        block_entity_positions=(Vec3(2, 0, 0),),
    )
    cut = Vec3(0, 0, 0)
    assert report.replaced_cells == (cut,)
    assert volume.get(cut).id == "minecraft:stone_brick_slab"
    assert volume.source_id_at(cut) == "host" and volume.attributes(cut) == attributes
    assert all(volume.get(Vec3(x, 0, 0)) == masonry for x in (1, 2, 3))
    assert volume.get(Vec3(4, 0, 0)).id == "minecraft:chest"


def test_explicit_cut_source_and_later_clearance():
    host = _part("wall", _box((0, 0, 0), (3, 1, 1)), block="minecraft:stone_bricks")
    cut = _part("cut", _box((0, 0, 0), (3, 1, 1)), mode="difference", editable_source_ids=["hall.ground.wall"])
    future = _part("fixture", _box((0, 4, 0), (1, 5, 1)))
    origin = make_horizontal_frame("floor", "south", (0, 0), (15, 15), 1).origin
    protected = origin + Vec3(1, 0, 0)
    future["clearances"] = [{"kind": "access", "bounds": [protected.to_list(), protected.to_list()]}]
    baseline = compile_authoring_ir(_ir([host]), target_stage="openings_trims")
    result = compile_authoring_ir(_ir([host, cut, future]), target_stage="openings_trims")
    assert len(_cells(baseline, "hall.ground.wall")) == 3
    assert not _cells(result, "hall.ground.wall")
    assert result.volume.get(protected) is None
    assert {c.bounds.min for c in result.clearances if c.owner_id == "hall.ground.cut"} == {
        origin, origin + Vec3(2, 0, 0),
    }
