"""基本形状のソルバー切り替えと Authoring IR の統合検証。"""

from __future__ import annotations

import json
import math
from dataclasses import replace

import pytest

from worldforge.ir.compiler import compile_authoring_ir, patch_part
from worldforge.ir.constraints import PlacementConstraints
from worldforge.ir.parts import compile_part
from worldforge.ir.primitives import (
    extrude_profile_section,
    generate_arch,
    generate_cylinder_wall,
    generate_depth_relief,
    generate_disc_floor,
    generate_pitched_join,
    generate_pitched_plane,
    generate_revolved_shell,
)
from worldforge.ir.shape_solver import VoxelShapeSolver
from worldforge.ir.schema import ClearanceReservation, LocalFrame
from worldforge.model.block import BlockState
from worldforge.model.errors import WorldForgeError
from worldforge.model.transform import Transform
from worldforge.model.vec import AABB, Vec3
from worldforge.storage.volume import BlockVolume
from worldforge.verify.contact import is_air_state
from worldforge.verify.engine import VerificationEngine
from worldforge.verify.shape_metrics import evaluate_shape_fidelity


_ORIGIN = Vec3(0, 0, 0)
_PATH = [Vec3(0, 0, 0), Vec3(3, 0, 0), Vec3(3, 0, 3)]
_DOME = [4, 4, 3.5, 2.5, 0]
_SPHERE = [0, 2.5, 3.5, 4, 3.5, 2.5, 0]
_SHAPES = {
    "arch": (generate_arch, {"span": 5, "height": 3}),
    "cylinder_wall": (generate_cylinder_wall, {"outer_radius": 3, "height": 2}),
    "disc_floor": (generate_disc_floor, {"radius": 3}),
    "revolved_shell": (generate_revolved_shell, {"radii": _DOME, "cap_bottom": True}),
    "pitched_plane": (generate_pitched_plane, {"width": 3, "run": 4, "fill_under": True}),
    "pitched_join": (generate_pitched_join, {"run": 4, "cross_run": 4}),
    "depth_relief": (generate_depth_relief, {"width": 5, "height": 3, "depth": 2, "edgeProfile": "bevel"}),
    "profile_extrusion": (
        extrude_profile_section,
        {"path": [p.to_list() for p in _PATH], "section": [{"s": 0, "v": 0}, {"s": 0, "v": 1}]},
    ),
}
_VIOLATIONS = ("EDGE_OR_POINT_ONLY_CONTACT", "UNGROUNDED_COMPONENT", "ENVELOPE_GAP")


def _generate(kind, volume, props=None, **options):
    generator, defaults = _SHAPES[kind]
    args = dict(defaults if props is None else props)
    if kind == "profile_extrusion":
        section = [(c["s"], c["v"]) for c in args.pop("section")]
        path = [Vec3.from_seq(point) for point in args.pop("path")]
        return generator(volume, section, path=path, **args, **options)
    if kind == "revolved_shell":
        radii = args.pop("radii")
        args.update(height=len(radii), radius_fn=radii)
    if kind == "depth_relief":
        args["edge_profile"] = args.pop("edgeProfile", "square")
    return generator(volume, _ORIGIN, **args, **options)


def _part(kind, *, props=None, **fields):
    return {
        "id": kind, "type": f"shape.{kind}", "host": "floor", "position": [8, 0, 8],
        "props": dict(_SHAPES[kind][1] if props is None else props), **fields,
    }


def _ir(*parts, ops=(), defs=None, envelope="none", **fields):
    return {
        "irVersion": "worldforge.authoring.v1",
        "defs": defs or {},
        "buildings": [{
            "id": "test", "envelope": envelope, "facing": "south", "size": [18, 18], "roof": {"type": "none"},
            "stories": [{"id": "floor", "height": 8, "parts": list(parts), "ops": list(ops)}],
        }],
        **fields,
    }


def _verify(volume, clearances=()):
    ground_y = min(pos.y for pos, state in volume if not is_air_state(state))
    report = VerificationEngine().verify(volume, build_id="solver", revision=1, ground_y=ground_y,
                                         clearances=clearances)
    return tuple(sum(v.code == code for v in report.violations) for code in _VIOLATIONS)


def _source_volume(compiled, source_id):
    result = BlockVolume()
    for pos, state in compiled.volume:
        if compiled.volume.source_id_at(pos) == source_id:
            result.set(pos, state, compiled.volume.attributes(pos), source_id=source_id)
    return result


@pytest.mark.parametrize("kind", _SHAPES)
def test_legacy_parity_and_surface_entry_points(kind):
    implicit, legacy, surface = BlockVolume(), BlockVolume(), BlockVolume()
    assert _generate(kind, implicit) == _generate(kind, legacy, solver="legacy")
    assert list(implicit) == list(legacy)
    assert all(implicit.attributes(p) == legacy.attributes(p) and implicit.source_id_at(p) == legacy.source_id_at(p)
               for p, _ in implicit)
    with pytest.raises(WorldForgeError, match="solver"):
        _generate(kind, BlockVolume(), solver="invalid")
    result = _generate(kind, surface, solver="surface")
    assert result.placed_cells
    assert _verify(surface, result.clearances) == (0, 0, 0)

    part = _part(kind)
    implicit_ir = compile_authoring_ir(_ir(part))
    part["props"]["solver"] = "legacy"
    legacy_ir = compile_authoring_ir(_ir(part))
    assert list(implicit_ir.volume) == list(legacy_ir.volume)
    assert implicit_ir.clearances == legacy_ir.clearances
    assert implicit_ir.locked_stair_positions == legacy_ir.locked_stair_positions
    part["props"]["solver"] = "invalid"
    with pytest.raises(WorldForgeError, match="solver"):
        compile_authoring_ir(_ir(part))
    part["props"]["solver"] = "surface"
    compiled = compile_authoring_ir(json.loads(json.dumps(_ir(part))))
    shape_volume = _source_volume(compiled, f"test.floor.{kind}")
    cells = [(p, shape_volume.attributes(p)) for p, state in shape_volume if not is_air_state(state)]
    assert cells and all(attr.element == "basic_shape" for _, attr in cells)
    assert _verify(shape_volume, compiled.clearances) == (0, 0, 0)


@pytest.mark.parametrize(("kind", "props"), [
    pytest.param("revolved_shell", {"radii": _SPHERE}, id="sphere"),
    pytest.param("revolved_shell", {"radii": _DOME, "cap_bottom": True}, id="dome"),
    pytest.param("arch", {"span": 5, "height": 3, "smooth_intrados": True}, id="arch"),
    pytest.param("pitched_plane", {"width": 3, "run": 4, "fill_under": True}, id="plane"),
    pytest.param("pitched_join", {"run": 4, "cross_run": 4}, id="join"),
])
def test_fidelity_comparison(kind, props, monkeypatch):
    recorded_fields = []
    solve = VoxelShapeSolver.solve

    def record(self, field, *args, **kwargs):
        recorded_fields.append(field)
        return solve(self, field, *args, **kwargs)

    monkeypatch.setattr(VoxelShapeSolver, "solve", record)
    legacy, surface = BlockVolume(), BlockVolume()
    before = _generate(kind, legacy, props)
    after = _generate(kind, surface, props, solver="surface")
    field, = recorded_fields
    metrics = (
        "volumetric_iou", "chamfer_distance", "hausdorff_distance", "normal_consistency", "curvature_error",
        "silhouette_similarity", "surface_continuity", "symmetry_error", "block_efficiency",
    )
    scores = {}
    symmetry = {}
    for name, volume, generated in (("legacy", legacy, before), ("surface", surface, after)):
        report = evaluate_shape_fidelity(field, volume)
        values = {key: round(getattr(report, key), 5) for key in metrics}
        assert all(math.isfinite(value) for value in values.values())
        scores[name] = report.volumetric_iou
        symmetry[name] = report.symmetry_error
        violations = _verify(volume, generated.clearances)
        if name == "surface":
            assert violations == (0, 0, 0)
        print(f"{kind} {name} {values} {violations}")
    assert scores["surface"] > scores["legacy"]
    if kind == "revolved_shell":
        assert field.is_closed_shell
        assert symmetry["surface"] <= symmetry["legacy"]
        assert symmetry["surface"] == 0.0
        for point in field.protected_interior_points():
            assert is_air_state(surface.get(Vec3(*map(math.floor, point))))


def test_surface_constraints_and_section_locks():
    with pytest.raises(WorldForgeError, match="禁止ブロック"):
        generate_disc_floor(
            BlockVolume(), _ORIGIN, 2, solver="surface", block="minecraft:stone_bricks",
            constraints=PlacementConstraints(denied_blocks=frozenset({"minecraft:stone_bricks"})),
        )
    with pytest.raises(WorldForgeError, match="禁止タグ"):
        extrude_profile_section(
            BlockVolume(), [(0, 0, "minecraft:oak_log")], origin=_ORIGIN, length=2, solver="surface",
            constraints=PlacementConstraints(denied_tags=frozenset({"minecraft:logs"})),
        )
    copper = _part("disc_floor", props={"radius": 2, "block": "minecraft:cut_copper", "solver": "surface"})
    for degrading in (False, True):
        options = PlacementConstraints(use_degrading_blocks=degrading)
        volume = _source_volume(compile_authoring_ir(_ir(copper), constraints=options), "test.floor.disc_floor")
        prefix = "minecraft:cut_copper" if degrading else "minecraft:waxed_cut_copper"
        assert list(volume) and all(state.id.startswith(prefix) for _, state in volume)

    corner = "minecraft:stone_brick_stairs[facing=north,half=bottom,shape=outer_left]"
    section = _part("profile_extrusion", props={
        "path": [[0, 0, 0], [3, 0, 0]], "section": [{"s": 0, "v": 0, "block": corner}],
        "solver": "surface",
    })
    fixed = compile_authoring_ir(_ir(section))
    assert len(fixed.locked_stair_positions) == 4
    assert all(fixed.volume.get(p).get("shape") == "outer_left" for p in fixed.locked_stair_positions)
    normal = compile_authoring_ir(_ir(section), constraints=PlacementConstraints(normal_placement_only=True))
    assert not normal.locked_stair_positions
    volume = _source_volume(normal, "test.floor.profile_extrusion")
    assert len(list(volume)) == 4
    assert all(state.get("shape") == "straight" for _, state in volume)


def test_surface_section_shader_and_contact_diagnostic():
    section = _part("profile_extrusion", props={
        "path": [[0, 0, 0], [4, 0, 0]],
        "section": [
            {"s": 0, "v": 0, "block": "minecraft:oak_log"},
            {"s": 1, "v": 0, "block": "minecraft:oak_log[axis=y]"},
        ],
        "solver": "surface",
    })
    compiled = compile_authoring_ir(_ir(section))
    auto, explicit = [], []
    for pos, state in _source_volume(compiled, "test.floor.profile_extrusion"):
        (auto if compiled.volume.attributes(pos).axis_auto else explicit).append(state)
    assert len(auto) == len(explicit) == 5
    assert all(state.get("axis") == "y" and state.id == "minecraft:oak_log" for state in explicit)
    assert any(state.get("axis") != "y" or state.id == "minecraft:oak_wood" for state in auto)

    section_cells = [(0, 0), (0, 1, "minecraft:oak_slab[type=bottom]"), (1, 1, "minecraft:oak_slab[type=top]")]
    legacy = extrude_profile_section(BlockVolume(), section_cells, origin=_ORIGIN, length=2)
    surface = extrude_profile_section(BlockVolume(), section_cells, origin=_ORIGIN, length=2, solver="surface")
    assert legacy.notices
    assert surface.notices == legacy.notices


def test_surface_section_retains_explicit_connected_material():
    volume = BlockVolume()
    result = extrude_profile_section(
        volume, [(0, 0, "minecraft:oak_fence")], origin=_ORIGIN, length=4, solver="surface",
    )
    assert set(result.placed_cells) == {Vec3(x, 0, 0) for x in range(4)}
    assert all(state.id == "minecraft:oak_fence" for _, state in volume)
    assert volume.get(Vec3(1, 0, 0)).get("east") == volume.get(Vec3(1, 0, 0)).get("west") == "true"


def test_surface_arch_clearances_protect_against_host_difference():
    arch = _part("arch", host="south", u=4,
                 props={"span": 5, "height": 4, "solver": "surface"})
    relief = _part("depth_relief", host="south", u=2,
                   props={"width": 12, "height": 4, "depth": -1, "solver": "surface"})
    before = compile_authoring_ir(_ir(arch, envelope="box"))
    after = compile_authoring_ir(_ir(arch, relief, envelope="box"))
    opening = [c for c in before.clearances if c.owner_id == "test.floor.arch"]
    assert opening
    for pos, state in before.volume:
        if any(c.bounds.contains(pos) for c in opening):
            assert is_air_state(state)
            assert after.volume.get(pos) == state
            assert after.volume.source_id_at(pos) == before.volume.source_id_at(pos)
    assert any(c.owner_id == "test.floor.depth_relief" for c in after.clearances)
    assert any(n.code == "RELIEF_CLEARANCE_PROTECTED" for n in after.notices)


def test_surface_arch_replaces_host_wall_with_all_arch_materials():
    arch = _part("arch", host="south", u=4, props={
        "span": 5, "height": 4, "solver": "surface",
        "block": "minecraft:gold_block", "keystone_block": "minecraft:diamond_block",
    })
    free = compile_authoring_ir(_ir(arch))
    hosted = compile_authoring_ir(_ir(arch, envelope="box"))
    sid = "test.floor.arch"
    expected = {pos: state for pos, state in _source_volume(free, sid) if not is_air_state(state)}
    actual = {pos: state for pos, state in _source_volume(hosted, sid) if not is_air_state(state)}
    assert actual == expected
    assert sum(state.id == "minecraft:diamond_block" for state in actual.values()) == 1
    assert sum(state.id == "minecraft:gold_block" for state in actual.values()) >= 14
    openings = [c for c in hosted.clearances if c.owner_id == sid]
    assert openings and all(
        is_air_state(hosted.volume.get(Vec3(x, y, z)))
        for c in openings
        for x in range(c.bounds.min.x, c.bounds.max.x + 1)
        for y in range(c.bounds.min.y, c.bounds.max.y + 1)
        for z in range(c.bounds.min.z, c.bounds.max.z + 1)
    )


def test_surface_arch_keeps_other_parts_block_entities_and_reservations():
    arch = _part("arch", host="south", u=4, props={"span": 5, "height": 4, "solver": "surface"})
    compiled = compile_authoring_ir(_ir(arch))
    part = replace(compiled.normalized_ir.buildings[0].stories[0].parts[0], u=0, v=0)
    frame = LocalFrame("south", _ORIGIN, Vec3(1, 0, 0), Vec3(0, 1, 0), Vec3(0, 0, 1), Transform.identity())
    volume = BlockVolume()
    chest, other_part, reserved, opening = (Vec3(x, 0, 0) for x in range(4))
    protected = {
        chest: (BlockState.of("minecraft:chest"), "wall"),
        other_part: (BlockState.of("minecraft:emerald_block"), "other_part"),
        reserved: (BlockState.of("minecraft:stone"), "wall"),
    }
    for pos, (state, source) in protected.items():
        volume.set(pos, state, source_id=source)
    volume.set(opening, BlockState.of("minecraft:stone"), source_id="wall")
    compile_part(
        volume, part, frame, (9, 9), geometry_host_source_ids=("wall",),
        existing_clearances=(ClearanceReservation("passage", "opening", AABB(reserved, reserved)),),
    )
    assert is_air_state(volume.get(opening))
    assert volume.source_id_at(opening) == part.source_id
    assert all((volume.get(pos), volume.source_id_at(pos)) == value for pos, value in protected.items())


@pytest.mark.parametrize("kind", ["disc_floor", "profile_extrusion"])
def test_surface_explicit_sand_requires_support(kind):
    def generate(volume):
        options = {"solver": "surface", "constraints": PlacementConstraints(respect_physics=True)}
        if kind == "disc_floor":
            return generate_disc_floor(volume, _ORIGIN, 2, block="minecraft:sand", **options)
        return extrude_profile_section(
            volume, [(0, 0, "minecraft:sand")], origin=_ORIGIN, length=3, **options,
        )

    volume = BlockVolume()
    with pytest.raises(WorldForgeError, match="sand.*支持"):
        generate(volume)
    assert not list(volume)
    for x in range(-2, 3):
        for z in range(-2, 3):
            volume.set(Vec3(x, -1, z), BlockState.of("minecraft:stone"), source_id="support")
    placed = generate(volume).placed_cells
    assert placed and all(volume.get(pos).id == "minecraft:sand" for pos in placed)


def test_surface_pitched_plane_keeps_backing_behind_eaves():
    volume = BlockVolume()
    cells = generate_pitched_plane(
        volume, _ORIGIN, 3, 4, facing="south", fill_under=True, base_y=-1, solver="surface",
        block="minecraft:gold_block", backing_block="minecraft:diamond_block",
    ).placed_cells
    eaves = {pos for pos in cells if pos.z == 0}
    assert eaves == {Vec3(x, y, 0) for x in range(-2, 1) for y in (-1, 0)}
    assert all(volume.get(pos).id == "minecraft:gold_block" for pos in eaves)
    assert any(volume.get(pos).id == "minecraft:diamond_block" for pos in cells if pos.z < 0)


def test_surface_solver_survives_symmetry_and_patch():
    part = _part("disc_floor", props={"radius": 2, "solver": "surface"})
    node = {
        "op": "radial", "center": [45, 45], "radius": 15, "count": 4, "startAngleDeg": 90,
        "target": {
            "op": "repeat", "count": 2, "direction": [1, 0, 0], "step": 7,
            "target": {"op": "instance", "ref": "disc", "id": "sweep"},
        },
    }
    rotate = {"op": "rotate", "steps": 4, "center": [8, 0], "target": {**part, "position": [8, 0, 8]}}
    mirror = {"op": "mirror", "axis": "x", "at": 0, "keepOriginal": False, "target": rotate}
    result = compile_authoring_ir(_ir(ops=[node, mirror], defs={"disc": part}))
    parts = result.normalized_ir.buildings[0].stories[0].parts
    assert len(parts) == 12
    assert all(p.props["solver"] == "surface" for p in parts)
    sources = {result.volume.source_id_at(p) for p, _ in result.volume
               if result.volume.attributes(p).element == "basic_shape"}
    assert sources == {p.source_id for p in parts}
    target = parts[0].source_id
    patched = patch_part(result.normalized_ir.to_dict(), target, {"props": {"solver": "legacy"}})
    changed = compile_authoring_ir(patched)
    assert [(p, state) for p, state in changed.volume if changed.volume.source_id_at(p) != target] == [
        (p, state) for p, state in result.volume if result.volume.source_id_at(p) != target
    ]
    assert sum(changed.volume.source_id_at(pos) == target for pos, _ in changed.volume) == 13
