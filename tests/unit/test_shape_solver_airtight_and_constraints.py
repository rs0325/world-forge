from collections import Counter
from itertools import product
from math import floor, isfinite, sqrt

import numpy as np
import pytest
from scipy.ndimage import binary_propagation

from worldforge.blockdata.geometry import rasterize_boxes16
from worldforge.blockdata.index import default_block_index
from worldforge.ir.auto_state import AutoStateLinker
from worldforge.ir.compiler import compile_authoring_ir
from worldforge.ir.constraints import PlacementConstraints
from worldforge.ir.geometry_field import (
    BoxField, EllipsoidShellField, GeometryField, OffsetShellField, SphereShellField, UnionField,
    sample_cell_occupancy_mask,
)
from worldforge.ir.normalizer import normalize_authoring_ir
from worldforge.ir.palette_resolver import resolve_material_palette
from worldforge.ir.primitives import generate_revolved_shell
from worldforge.ir.schema import ClearanceReservation
from worldforge.ir.shaders import CopperOxidationRule, MaterialLayerRule, MaterialShader, apply_material_shader
from worldforge.ir.shape_solver import VoxelShapeSolver
from worldforge.ir.texturing_types import TexturingParams
from worldforge.ir.weather import apply_weather
from worldforge.model.block import BlockState
from worldforge.model.errors import WorldForgeError
from worldforge.model.vec import AABB, Vec3
from worldforge.storage.volume import BlockVolume, CellAttributes
from worldforge.verify.contact import is_air_state
from worldforge.verify.engine import VerificationEngine
from worldforge.verify.pinhole import detect_envelope_pinholes
from worldforge.verify.shape_metrics import evaluate_shape_fidelity

_UNIT_METRICS = (
    "volumetric_iou", "normal_consistency", "silhouette_similarity",
    "surface_continuity", "symmetry_error", "block_efficiency",
)
_DISTANCE_METRICS = "chamfer_distance", "hausdorff_distance", "curvature_error"
_CHECKS = "ENVELOPE_GAP", "EDGE_OR_POINT_ONLY_CONTACT", "UNGROUNDED_COMPONENT"
_ORIGIN = Vec3(0, 0, 0)


def _visual_air(field, volume, seals=()):
    origin = field.bounds.min * 16 - Vec3(1, 1, 1)
    size = field.bounds.size * 16 + Vec3(2, 2, 2)
    grid = np.zeros((size.y, size.z, size.x), dtype=bool)
    index = default_block_index()
    for pos, state in volume:
        x, y, z = pos * 16 - origin
        rasterize_boxes16(grid, y, z, x, index.visual_shape(state).vis_boxes16)
    for pos in seals:
        x, y, z = pos * 16 - origin
        grid[y:y + 16, z:z + 16, x:x + 16] = True
    air = np.logical_not(grid, out=grid)
    exterior = np.zeros_like(air)
    exterior[0, 0, 0] = True
    # int8 のビューを渡して SciPy によるマスク全体の型変換を省く。
    binary_propagation(exterior, mask=air.view(np.int8), output=exterior)
    return origin, air, exterior


def _verify_air(field, volume, seals=()):
    origin, air, exterior = _visual_air(field, volume, seals)
    for point in field.protected_interior_points():
        pos = Vec3(*(floor(value) for value in point))
        assert is_air_state(volume.get(pos))
        x, y, z = pos * 16 - origin
        assert air[y, z, x] and not exterior[y, z, x]


def _dome_stair_counts(field, volume):
    origin, air, exterior = _visual_air(field, volume)
    y_min_sub = round(field.extent[0][1] * 16) - origin.y
    overhangs = sum(np.count_nonzero(exterior[y] & ~air[y + 1])
                    for y in range(y_min_sub, air.shape[0] - 1))
    stacking = 0
    up = Vec3(0, 1, 0)
    for pos, state in volume:
        upper = volume.get(pos + up)
        if not (state.id.endswith("_stairs") and upper is not None and upper.id.endswith("_stairs")):
            continue
        x, y, z = pos * 16 - origin
        stacking += bool(exterior[max(y, y_min_sub):y + 16, z:z + 16, x:x + 16].any())
    return overhangs, stacking


def _assert_no_dome_stair_insets(field, volume):
    assert _dome_stair_counts(field, volume) == (0, 0)


@pytest.mark.parametrize("radius", (4, 6, 8))
def test_upper_dome_side_has_no_stair_under_a_stair(radius):
    field = SphereShellField((0, 0, 0), radius, 1, y_min=0)
    volume = BlockVolume()
    VoxelShapeSolver().solve(field, volume, "stone_bricks", source_id="dome")
    _assert_no_dome_stair_insets(field, volume)
    _verify_air(field, volume)
    assert not tuple(item for item in VerificationEngine().verify(volume, build_id="dome", revision=1).violations
                     if item.code in _CHECKS)


@pytest.mark.parametrize("radius", (4, 6, 8))
@pytest.mark.parametrize("dome", (False, True), ids=("sphere", "dome"))
def test_closed_shell_metrics(radius, dome):
    center = (0.5, radius + 0.5, 0.5)
    field = (
        EllipsoidShellField(center, (radius,) * 3, 1, y_min=radius)
        if dome else SphereShellField(center, radius, 1)
    )
    old = BlockVolume()
    first_y = radius if dome else 0
    radii = [sqrt(radius**2 - (y - radius)**2) for y in range(first_y, 2 * radius + 1)]
    generate_revolved_shell(
        old, Vec3(0, first_y, 0), len(radii), radii, cap_top=True, cap_bottom=True, mirrored=True,
    )
    baseline = evaluate_shape_fidelity(field, old)
    for mode in ("old", "strict", "normal"):
        volume = old
        if mode != "old":
            volume = BlockVolume()
            solver = VoxelShapeSolver(constraints=PlacementConstraints(normal_placement_only=mode == "normal"))
            solver.solve(field, volume, "stone_bricks", source_id="shell")
            _verify_air(field, volume)
            if dome:
                _assert_no_dome_stair_insets(field, volume)
            if mode == "normal":
                assert AutoStateLinker().apply(volume).modified_cells == 0
        verification = VerificationEngine().verify(volume, build_id="shell", revision=1)
        checks = Counter(item.code for item in verification.violations)
        for code in _CHECKS:
            assert checks[code] == 0, (radius, dome, mode, code)
        report = baseline if mode == "old" else evaluate_shape_fidelity(field, volume)
        for name in _UNIT_METRICS:
            value = getattr(report, name)
            assert isfinite(value) and 0 <= value <= 1, (mode, name, value)
        for name in (*_DISTANCE_METRICS, "excess_volume"):
            value = getattr(report, name)
            assert isfinite(value) and value >= 0, (mode, name, value)
        if mode != "old":
            assert report.volumetric_iou > baseline.volumetric_iou
            assert report.chamfer_distance < baseline.chamfer_distance
            assert report.hausdorff_distance < baseline.hausdorff_distance
            assert report.silhouette_similarity > baseline.silhouette_similarity
            assert report.symmetry_error < baseline.symmetry_error
            assert report.block_efficiency > baseline.block_efficiency
            assert report.excess_volume < baseline.excess_volume


@pytest.mark.parametrize("radius", (4, 6))
@pytest.mark.parametrize("dome", (False, True), ids=("sphere", "dome"))
@pytest.mark.parametrize("normal", (False, True), ids=("strict", "normal"))
def test_revolved_surface_seals_and_connects_to_its_base(radius, dome, normal):
    height = radius if dome else 2 * radius
    center_y = 0 if dome else radius
    radii = [sqrt(radius**2 - (y + 0.5 - center_y)**2) for y in range(height)]
    volume = BlockVolume()
    generate_revolved_shell(
        volume, _ORIGIN, height, radii, cap_top=True, cap_bottom=True,
        solver="surface", constraints=PlacementConstraints(normal_placement_only=normal),
        slab_block="stone_brick_slab", stair_block="stone_brick_stairs",
    )
    report = VerificationEngine().verify(volume, build_id="revolved", revision=1, ground_y=0)
    assert not tuple(item for item in report.violations if item.code in _CHECKS)
    if normal:
        assert AutoStateLinker().apply(volume).modified_cells == 0


def test_disconnected_shell_fails_before_writing_when_no_bridge_is_possible():
    lower = OffsetShellField(BoxField((0, 0, 0), (4, 4, 4)), 1)
    upper = OffsetShellField(BoxField((0, 7, 0), (4, 11, 4)), 1)
    volume = BlockVolume()
    with pytest.raises(WorldForgeError, match="shell.*非接地成分"):
        VoxelShapeSolver().solve(UnionField(lower, upper), volume, "stone_bricks", source_id="shell")
    assert not dict(volume)


def test_declared_opening_keeps_its_clearance_and_seals_only_during_verification():
    field = SphereShellField((0.5, 0.5, 0.5), 4, 1)
    opening = Vec3(4, 0, 0)
    clearance = ClearanceReservation("entrance", "opening", AABB(opening, opening))
    volume = BlockVolume()
    VoxelShapeSolver().solve(field, volume, "stone_bricks", source_id="shell", clearances=(clearance,))
    assert is_air_state(volume.get(opening))
    _verify_air(field, volume, (opening,))
    report = VerificationEngine().verify(volume, build_id="shell", revision=1, clearances=(clearance,))
    assert not any(item.code in _CHECKS for item in report.violations)


def test_occupied_protected_cavity_fails_without_writing():
    volume = BlockVolume()
    bed = BlockState.parse("red_bed")
    volume.set(_ORIGIN, bed, source_id="furniture")
    field = SphereShellField((0.5, 0.5, 0.5), 3, 1)
    with pytest.raises(WorldForgeError, match="shell.*保護空洞"):
        VoxelShapeSolver().solve(field, volume, "stone_bricks", source_id="shell")
    assert dict(volume) == {_ORIGIN: bed}
    assert volume.source_id_at(_ORIGIN) == "furniture"


def test_exterior_path_is_rejected_even_when_no_local_pinhole_is_reported():
    class OpenCavity(GeometryField):
        bounds = AABB(_ORIGIN, Vec3(6, 6, 6))

        def eval_signed(self, points):
            cells = np.floor(points)
            tunnel = (cells[:, 0] <= 3) & (cells[:, 1] == 3) & (cells[:, 2] == 3)
            shell = np.any((cells == 0) | (cells == 6), axis=1)
            return np.where(shell & ~tunnel, -1.0, 1.0)

        def protected_interior_points(self):
            return ((3.5, 3.5, 3.5),)

    solver = VoxelShapeSolver()
    field = OpenCavity()
    open_volume = BlockVolume()
    solver.solve(field, open_volume, "stone_bricks", source_id="open")
    assert not detect_envelope_pinholes(open_volume)
    volume = BlockVolume()
    with pytest.raises(WorldForgeError, match="外気が到達"):
        solver.solve(field, volume, "stone_bricks", source_id="open", require_airtight=True)
    assert not dict(volume)


@pytest.mark.parametrize("block", ("dirt_path", "farmland"))
def test_palette_separates_obtainable_and_constructible(block):
    intent = {"theme": "medieval", "wall": {"fixedBlock": block}}
    with pytest.raises(WorldForgeError, match="building.a.*wall.*入手"):
        resolve_material_palette(
            intent, source_id="building.a", constraints=PlacementConstraints(survival_obtainable_only=True),
        )
    resolved = resolve_material_palette(intent, constraints=PlacementConstraints(survival_constructible_only=True))
    assert resolved.wall.primary == f"minecraft:{block}"


def test_palette_applies_denials_before_ranking_and_reports_explicit_conflicts():
    intent = {"theme": "medieval", "wall": {"fixedBlock": "oak_planks"}}
    with pytest.raises(WorldForgeError, match="building.a.*wall.*禁止タグ"):
        resolve_material_palette(
            intent, source_id="building.a",
            constraints=PlacementConstraints(denied_tags=frozenset({"minecraft:planks"})),
        )
    intent = {"theme": "medieval"}
    baseline = resolve_material_palette(intent)
    assert resolve_material_palette(intent, constraints=PlacementConstraints()).to_dict() == baseline.to_dict()
    constraints = PlacementConstraints(
        denied_blocks=frozenset({baseline.wall.primary, "minecraft:oak_log"}),
        denied_tags=frozenset({"minecraft:planks"}),
        normal_placement_only=True, survival_state_only=True, respect_physics=True,
    )
    index = default_block_index()
    resolved = resolve_material_palette(intent, constraints=constraints)
    assert resolved.wall.primary != baseline.wall.primary
    states = map(BlockState.parse, resolved.roles.values())
    assert all(
        state.id not in constraints.denied_blocks and not (constraints.denied_tags & index.block_tags_for(state.id))
        for state in states
    )


@pytest.mark.parametrize(("block", "connected"), (
    ("glass", "glass_pane"),
    ("blue_stained_glass", "blue_stained_glass_pane"),
    ("stone_bricks", "stone_brick_wall"),
    ("oak_planks", "oak_fence"),
    ("oak_planks", "oak_fence_gate"),
))
def test_shape_palette_requires_explicit_connected_blocks(block, connected):
    solver = VoxelShapeSolver(index=default_block_index("26.4.1"))
    connected_id = f"minecraft:{connected}"
    assert connected_id not in {state.id for state in solver._palette(block, ())}
    assert connected_id in {state.id for state in solver._palette(block, (connected,))}
    assert connected_id in {state.id for state in solver._palette(connected, ())}


@pytest.mark.parametrize(("block", "dome", "denied"), (
    ("glass", True, ()),
    ("glass", False, ()),
    ("blue_stained_glass", True, ()),
    ("blue_stained_glass", False, ()),
    ("stone_bricks", True, ("stone_brick_stairs",)),
    ("stone_bricks", True, ("stone_brick_stairs", "stone_brick_slab")),
))
def test_shell_does_not_place_unspecified_connected_blocks(block, dome, denied):
    field = SphereShellField((0, 0, 0), 4, 1, y_min=0 if dome else None)
    constraints = PlacementConstraints(denied_blocks=frozenset(f"minecraft:{name}" for name in denied))
    solver = VoxelShapeSolver(index=default_block_index("26.4.1"), constraints=constraints)
    volume = BlockVolume()
    solver.solve(field, volume, block, source_id="shell")
    ids = {state.id for _, state in volume}
    assert ids
    assert not any(block_id.endswith(("_pane", "_wall")) for block_id in ids)
    assert ids.isdisjoint(constraints.denied_blocks)


@pytest.mark.parametrize("degrading", (False, True))
@pytest.mark.parametrize("denial", ("original", "variant", "tag"))
def test_shape_palette_applies_copper_denials_before_and_after_conversion(degrading, denial):
    index = default_block_index("26.4.1")
    original, variant = "minecraft:cut_copper", "minecraft:waxed_cut_copper"
    if degrading:
        original, variant = variant, original
    options = (
        {"denied_tags": frozenset({"minecraft:needs_stone_tool"})}
        if denial == "tag"
        else {"denied_blocks": frozenset({original if denial == "original" else variant})}
    )
    constraints = PlacementConstraints(use_degrading_blocks=degrading, **options)
    solver = VoxelShapeSolver(index=index, constraints=constraints)
    assert variant not in {state.id for state in solver._palette("glass", (original,))}
    with pytest.raises(WorldForgeError, match="禁止"):
        constraints.resolve_explicit(BlockState.parse(original), index)


def _volume(spec):
    volume = BlockVolume()
    volume.set(_ORIGIN, BlockState.parse(spec), CellAttributes(role="test"), source_id="building.a.cell")
    return volume


def _shader(*blocks, texturing=None):
    return MaterialShader("test", rules=(MaterialLayerRule(
        "test", target_roles=("test",),
        base_layers=tuple((BlockState.parse(block).to_string(), 1.0) for block in blocks),
        texturing=texturing,
    ),))


@pytest.mark.parametrize("texturing", (None, TexturingParams(mix_intensity=1.0)))
def test_shader_chooses_allowed_candidate_and_rejects_explicit_denial(texturing):
    shader = _shader("mossy_stone_bricks", texturing=texturing)
    settings = PlacementConstraints(denied_blocks=frozenset({"minecraft:mossy_stone_bricks"}))
    volume = _volume("stone_brick_stairs[facing=east,half=top,shape=straight,waterlogged=false]")
    original = volume.get(_ORIGIN)
    baseline = _volume(original.to_string())
    apply_material_shader(baseline, shader)
    assert baseline.get(_ORIGIN).id == "minecraft:mossy_stone_brick_stairs"
    assert baseline.get(_ORIGIN).properties == original.properties
    apply_material_shader(
        volume, shader,
        constraints=PlacementConstraints(denied_blocks=frozenset({"minecraft:mossy_stone_brick_stairs"})),
    )
    assert volume.get(_ORIGIN) == original
    with pytest.raises(WorldForgeError, match="building.a.cell.*test.*禁止"):
        apply_material_shader(volume, shader, constraints=settings, explicit_layers=True)
    assert volume.get(_ORIGIN) == original


def test_inline_shader_reports_a_tag_conflict_with_source():
    shader = MaterialShader.from_dict({
        "rules": [{"name": "floor", "target_roles": ["test"], "base_layers": [["oak_planks", 1.0]]}],
    })
    volume = _volume("spruce_planks")
    with pytest.raises(WorldForgeError, match="building.a.cell.*floor.*禁止タグ"):
        apply_material_shader(
            volume, shader, constraints=PlacementConstraints(denied_tags=frozenset({"minecraft:planks"})),
        )
    assert volume.get(_ORIGIN) == BlockState.parse("spruce_planks")


@pytest.mark.parametrize("degrading", (False, True))
def test_copper_mode_across_palette_shader_and_weather(degrading):
    constraints = PlacementConstraints(use_degrading_blocks=degrading)
    wax = "" if degrading else "waxed_"
    chosen = "waxed_weathered_cut_copper" if degrading else "weathered_cut_copper"
    palette = resolve_material_palette({"theme": "medieval", "wall": {"fixedBlock": chosen}}, constraints=constraints)
    assert palette.wall.primary == f"minecraft:{wax}weathered_cut_copper"
    assert palette.wall.family_variants["stairs"] == f"minecraft:{wax}weathered_cut_copper_stairs"
    volume = _volume("cut_copper_stairs[facing=east,half=top,shape=straight,waterlogged=false]")
    original = volume.get(_ORIGIN)
    shader = MaterialShader("copper", rules=(MaterialLayerRule(
        "copper", target_roles=("test",), copper_oxidation=CopperOxidationRule(intensity=1.0),
    ),))
    apply_material_shader(volume, shader, constraints=constraints)
    assert volume.get(_ORIGIN) == BlockState(f"minecraft:{wax}oxidized_cut_copper_stairs", original.properties)
    volume = _volume(original.to_string())
    apply_weather(
        volume, seed=3, config={"age": 1.0, "oxidation": {"amount": 1.0, "allow_unwaxed": not degrading}},
        constraints=constraints,
    )
    assert volume.get(_ORIGIN) == BlockState(f"minecraft:{wax}oxidized_cut_copper_stairs", original.properties)
    assert volume.source_id_at(_ORIGIN) == "building.a.cell"


@pytest.mark.parametrize(("candidate", "original"), (
    ("tube_coral_block", "dead_tube_coral_block"),
    ("oak_leaves[persistent=false]", "spruce_leaves[persistent=true]"),
))
def test_unstable_blocks_require_an_explicit_layer(candidate, original):
    constraints = PlacementConstraints(use_degrading_blocks=True)
    volume = _volume(original)
    shader = _shader(candidate)
    apply_material_shader(volume, shader, constraints=constraints)
    assert volume.get(_ORIGIN) == BlockState.parse(original)
    apply_material_shader(volume, shader, constraints=constraints, explicit_layers=True)
    assert volume.get(_ORIGIN) == BlockState.parse(candidate)
    result = resolve_material_palette({"theme": "medieval"}, constraints=constraints)
    assert BlockState.parse(candidate).id not in {BlockState.parse(value).id for value in result.roles.values()}


def test_weather_respects_denials_and_keeps_existing_support():
    config = {"age": 1.0, "moss": {"amount": 1.0}, "missing_blocks": 1.0}
    volume = _volume("cobblestone")
    torch = Vec3(0, 1, 0)
    volume.set(torch, BlockState.parse("torch"), CellAttributes(reserved="structure"))
    apply_weather(volume, seed=0, config=config, constraints=PlacementConstraints(
        respect_physics=True, denied_blocks=frozenset({"minecraft:mossy_cobblestone"}),
        survival_obtainable_only=True, survival_constructible_only=True,
    ))
    assert volume.get(_ORIGIN) == BlockState.parse("cobblestone")
    assert volume.get(torch) == BlockState.parse("torch")


def test_compiler_threads_palette_constraints_into_structure():
    ir = {
        "palette": {"theme": "medieval", "wall": {"fixedBlock": "oak_planks"}},
        "buildings": [{"id": "house", "size": [7, 7], "stories": [{"height": 4}]}],
    }
    constraints = PlacementConstraints(denied_blocks=frozenset({"minecraft:oak_planks"}))
    with pytest.raises(WorldForgeError, match="palette.*wall.*禁止"):
        compile_authoring_ir(ir, target_stage="envelope_roof", constraints=constraints)


def _building_ir():
    return {
        "buildings": [{
            "id": "house", "size": [13, 9], "roof": {"type": "gable", "axis": "x"},
            "stories": [{
                "id": "s1", "height": 5,
                "parts": [{"id": "entry", "host": "south", "type": "opening.framed_door", "u": 5}],
            }],
        }],
    }


@pytest.mark.parametrize("scope", ("root", "building", "story", "roof", "part", "normalized"))
def test_explicit_roles_reject_denied_block_at_each_scope(scope):
    ir = _building_ir()
    building = ir["buildings"][0]
    story = building["stories"][0]
    if scope == "normalized":
        ir = normalize_authoring_ir(ir).to_dict()
        story = ir["buildings"][0]["stories"][0]
    source, node = {
        "root": ("IR", ir), "building": ("house", building), "story": ("house.s1", story),
        "roof": ("house.roof", building["roof"]), "part": ("house.s1.entry", story["parts"][0]),
        "normalized": ("house.s1", story),
    }[scope]
    node["roles"] = {"wall": "minecraft:diamond_block"}
    constraints = PlacementConstraints(denied_blocks=frozenset({"minecraft:diamond_block"}))
    with pytest.raises(WorldForgeError, match=rf"{source}.*roles\.wall.*禁止"):
        compile_authoring_ir(ir, target_stage="envelope_roof", constraints=constraints)


@pytest.mark.parametrize(("block", "constraints", "reason"), (
    ("dirt_path", PlacementConstraints(survival_obtainable_only=True), "入手"),
    ("barrier", PlacementConstraints(survival_constructible_only=True), "建築"),
))
def test_explicit_role_rejects_invalid_survival_material(block, constraints, reason):
    ir = _building_ir()
    ir["buildings"][0]["roles"] = {"wall": block}
    with pytest.raises(WorldForgeError, match=rf"house.*roles\.wall.*{reason}"):
        compile_authoring_ir(ir, constraints=constraints)


@pytest.mark.parametrize(("degrading", "provided", "expected"), (
    (False, "weathered_cut_copper", "waxed_weathered_cut_copper"),
    (True, "waxed_weathered_cut_copper", "weathered_cut_copper"),
))
def test_explicit_wall_copper_variant_reaches_compiled_cells(degrading, provided, expected):
    ir = _building_ir()
    ir["buildings"][0]["roles"] = {"surface": provided, "wall": "surface"}
    result = compile_authoring_ir(
        ir, target_stage="envelope_roof", constraints=PlacementConstraints(use_degrading_blocks=degrading),
    )
    walls = {state.id for pos, state in result.volume if result.volume.attributes(pos).role == "wall"}
    assert walls == {f"minecraft:{expected}"}


@pytest.mark.parametrize("denied", ("minecraft:lantern", "minecraft:oak_fence"))
@pytest.mark.parametrize("normalized", (False, True))
def test_auto_decoration_skips_entire_lantern_unit_if_a_member_is_denied(denied, normalized):
    ir = _building_ir()
    ir["decorationDensity"] = 1.0
    if normalized:
        ir = normalize_authoring_ir(ir)
    baseline = compile_authoring_ir(ir).volume

    def lantern_unit(volume):
        return {
            state.id for pos, state in volume
            if (volume.source_id_at(pos) or "").endswith(".decor.wall_lantern")
        }

    assert lantern_unit(baseline) == {"minecraft:lantern", "minecraft:oak_fence"}
    result = compile_authoring_ir(ir, constraints=PlacementConstraints(denied_blocks=frozenset({denied})))
    assert not lantern_unit(result.volume)
    assert all(state.id != denied for _, state in result.volume)
    assert any(".decor." in (result.volume.source_id_at(pos) or "") for pos, _ in result.volume)


def test_default_constraints_preserve_explicit_noncopper_roles():
    ir = _building_ir()
    ir["roles"] = {"wall": "stone_bricks", "custom": "example:unregistered"}
    baseline = compile_authoring_ir(ir, target_stage="envelope_roof")
    constrained = compile_authoring_ir(ir, target_stage="envelope_roof", constraints=PlacementConstraints())
    assert dict(constrained.volume) == dict(baseline.volume)
    assert constrained.normalized_ir.roles == baseline.normalized_ir.roles


def test_closed_shell_repair_is_written_after_connection_rollback(monkeypatch):
    class BoxShell(GeometryField):
        bounds = AABB(_ORIGIN, Vec3(4, 4, 4))
        is_closed_shell = True

        def eval_signed(self, points):
            depth = np.minimum(points, 5 - points).min(axis=1)
            return np.maximum(-depth, depth - 1)

        def protected_interior_points(self):
            return ((2.5, 2.5, 2.5),)

    field = BoxShell()
    volume = BlockVolume()
    full = BlockState.parse("stone_bricks")
    leak, anchor = Vec3(0, 2, 2), Vec3(0, 4, 0)
    slab = BlockState.parse("stone_brick_slab[type=bottom]")
    for xyz in product(range(5), repeat=3):
        if 0 in xyz or 4 in xyz:
            pos = Vec3(*xyz)
            volume.set(pos, slab if pos == leak else full, source_id="shell")
    torch_pos = anchor + Vec3(0, 1, 0)
    torch = BlockState.parse("torch")
    volume.set(torch_pos, torch, source_id="protected")

    solver = VoxelShapeSolver(constraints=PlacementConstraints(respect_physics=True))
    connected = solver._connected
    seal_shell = solver._seal_shell

    def unstable_anchor(pos, state, read, locks):
        # このセルは安定化で除去候補になるが、既存の松明を支えているので書き換えられない。
        return BlockState.parse("air") if pos == anchor else connected(pos, state, read, locks)

    def check_rollback(field, volume, source_id, clearances, seeds, read, targets, candidates, apply):
        assert read(leak) == slab
        seal_shell(field, volume, source_id, clearances, seeds, read, targets, candidates, apply)

    monkeypatch.setattr(solver, "_connected", unstable_anchor)
    monkeypatch.setattr(solver, "_seal_shell", check_rollback)
    result = solver.solve(field, volume, full, source_id="shell")
    assert leak in result.replaced_cells
    assert volume.get(leak) != slab
    assert volume.get(torch_pos) == torch and volume.source_id_at(torch_pos) == "protected"
    _verify_air(field, volume)
