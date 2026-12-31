"""無装飾の支持面を使った装飾単体の統合ゲート。"""

from dataclasses import replace

import pytest
from jsonschema import Draft202012Validator
from test_structural_vs_full_symmetry_pipeline import _measure_ir_size

from worldforge.blockdata.index import default_block_index
from worldforge.bridge import LiveFusionWorkflow, SimulatedMinecraftBridge, UndoJournal
from worldforge.ir import (
    DecorIntent,
    compile_authoring_ir,
    normalize_authoring_ir,
    patch_part,
    place_ornament,
    synthesize_ornament,
)
from worldforge.ir.normalizer import make_wall_frame
from worldforge.ir.parts import compile_part
from worldforge.ir.schema import AUTHORING_IR_VERSION, _load_authoring_schema, _part_props_validator, load_parts_catalog
from worldforge.ir.symmetry_ops import transform_local_frame
from worldforge.model.block import BlockState
from worldforge.model.errors import WorldForgeError
from worldforge.model.transform import Transform
from worldforge.model.vec import Vec3
from worldforge.storage.volume import BlockVolume
from worldforge.verify.decor_metrics import compute_ornament_diversity, evaluate_standalone_ornament

_FAMILIES = ("profile", "relief", "sculpt", "pattern")
_WALL = (25, 25)
_STONE = "stone_bricks"
_FRAME = make_wall_frame("south", (0, 0), (1, 1), 0)


def _support(frame=_FRAME, size=(9, 7), material=_STONE):
    volume = BlockVolume()
    state = BlockState.parse(material)
    for u in range(-1, size[0] + 1):
        for v in range(-1, size[1] + 1):
            for w in range(-2, 1):
                volume.set(frame.to_world(u, v, w), state, source_id="support")
    return volume


def _report(intent, material=_STONE):
    size = synthesize_ornament(intent).nominal_size
    baseline = _support(size=size, material=material)
    decorated = _support(size=size, material=material)
    placed = place_ornament(decorated, _FRAME, intent)
    assert placed.failure is None, (intent, material, placed.failure)
    return evaluate_standalone_ornament(baseline, decorated, default_block_index(), sealed_support=True)


@pytest.mark.parametrize("family", _FAMILIES)
def test_seed_diversity(family):
    reports = [_report(DecorIntent(family, seed=seed)) for seed in range(16)]
    assert all(not report.strict_constraint_violations for report in reports)
    signatures = [report.shape_signature for report in reports]
    assert compute_ornament_diversity(signatures).unique_shape_count >= 6


@pytest.mark.parametrize(("family", "motif"), [
    *(("profile", m) for m in ("overhang", "plinth", "cyma", "torus_band")),
    *(("relief", m) for m in ("recessed", "raised", "coffered", "fluted", "boss_niche")),
    *(("sculpt", m) for m in ("corbel", "bracket", "crest", "blind_arch", "rosette")),
    *(("pattern", m) for m in ("rosette", "lattice")),
])
@pytest.mark.parametrize("symmetry", ("auto", "mirror"))
def test_architectural_motifs_are_symmetric_after_placement(family, motif, symmetry):
    for seed in (0, 2, 3, 4, 5):
        report = _report(DecorIntent(family, motif, seed=seed, symmetry=symmetry, density=0.85))
        assert report.mirror_symmetry_error == 0.0, (family, motif, symmetry, seed)
        assert not report.strict_constraint_violations
        assert not report.unsupported_cells
        assert report.auto_double_slab_count == report.non_explicit_connected_count == 0
        assert report.pinhole_count == report.end_grain_exposed_count == 0
        if family == "relief" and motif != "fluted":
            shape = report.shape_signature
            height_px = 16 * 5
            assert shape.columns == tuple(sorted(
                (u, height_px - 1 - v, solid, cut) for u, v, solid, cut in shape.columns
            ))


@pytest.mark.parametrize(("family", "motif", "options"), [
    ("profile", "cyma", {"rhythm": "dentil"}),
    ("relief", "boss_niche", {"relief_mode": "carved"}),
    ("sculpt", "scroll", {"symmetry": "asymmetric_left"}),
    ("pattern", "chevron", {"relief_mode": "bas_relief"}),
])
def test_density_preserves_primary_contour(family, motif, options):
    intent = DecorIntent(family, motif, seed=2, size=(9, 7), **options)
    previous = set()
    primary = None
    counts = []
    for density in (0.25, 0.55, 0.85):
        spec = synthesize_ornament(replace(intent, density=density))
        current_primary = {cell for cell in spec.cells if cell.is_primary}
        if primary is None:
            primary = current_primary
        assert current_primary == primary
        details = set(spec.cells) - primary
        assert previous <= details
        previous = details
        counts.append(len(details))
    assert counts[0] < counts[-1]


@pytest.mark.parametrize("material", [
    "stone_bricks", "stripped_oak_log[axis=y]", "deepslate_bricks", "waxed_weathered_cut_copper",
    "sandstone", "terracotta",
])
def test_automatic_palette_on_representative_walls(material):
    report = _report(DecorIntent("pattern", "chevron", relief_mode="flat_inlay", seed=2), material)
    assert not report.violations
    assert (
        (report.flat_inlay_contrast_oklab or 0) >= 0.06
        or max(report.flat_inlay_regularity_diff or 0, report.flat_inlay_directionality_diff or 0) >= 0.15
    )
    relief = _report(DecorIntent("relief", "boss_niche", density=0.85, seed=2), material)
    assert not relief.strict_constraint_violations
    assert relief.depth_change_ratio > 0


def _node(family, **props):
    return {"id": "motif", "host": "south", "type": "decor.ornament", "u": 4, "v": 2,
            "props": {"family": family, **props}}


def _normalize(*, parts=(), ops=(), defs=None):
    return normalize_authoring_ir({
        "irVersion": AUTHORING_IR_VERSION,
        "defs": defs or {},
        "buildings": [{
            "id": "standalone", "size": list(_WALL), "envelope": "none", "roles": {"wall": _STONE},
            "stories": [{"id": "surface", "height": 12, "parts": list(parts), "ops": list(ops)}],
        }],
    })


def _parts(ir):
    return ir.buildings[0].stories[0].parts


def _host_frame(part):
    return make_wall_frame(part.host, (0, 0), _WALL, 1)


def _render(part, support_frame=None):
    frame = _host_frame(part)
    origin = frame.to_world(part.u or 0, part.v or 0, part.w)
    volume = _support(support_frame or replace(frame, origin=origin))
    compile_part(volume, part, frame, _WALL)
    return volume


def _writes(volume, source_id):
    return {pos: state for pos, state in volume if volume.source_id_at(pos) == source_id}


@pytest.mark.parametrize("family", _FAMILIES)
def test_engine_and_authoring_ir_place_identical_states(family):
    node = _node(family, seed=2)
    if family == "pattern":
        node["props"]["roles"] = {"accent": "polished_andesite"}
    support = {"id": "support", "host": "south", "type": "shape.geometry", "u": 4, "v": 2, "props": {
        "geometry": {"type": "box", "minimum": [-1, -1, -2], "maximum": [10, 8, 1]},
    }}
    authored = _normalize(parts=[support, node])
    _, part = _parts(authored)
    host = _host_frame(part)
    frame = replace(host, origin=host.to_world(part.u, part.v, part.w))
    actual = dict(compile_authoring_ir(authored).volume)
    direct = compile_authoring_ir(_normalize(parts=[support])).volume
    intent_props = dict(node["props"])
    roles = intent_props.pop("roles", None)
    placed = place_ornament(direct, frame, DecorIntent(**intent_props), roles=roles)
    assert placed.failure is None
    assert actual == dict(direct)


@pytest.mark.parametrize(("family", "motif", "options"), [
    ("sculpt", "scroll", {}),
    ("pattern", "chevron", {"relief_mode": "bas_relief"}),
])
@pytest.mark.parametrize("axis", ["x", "z"])
def test_asymmetric_ornament_mirror_and_double_mirror(family, motif, options, axis):
    node = _node(family, motif=motif, symmetry="asymmetric_left", density=0.85, seed=4, **options)
    plain, = _parts(_normalize(parts=[node]))
    mirror = {"op": "mirror", "axis": axis, "at": 12, "keepOriginal": False, "target": node}
    mirrored, = _parts(_normalize(ops=[mirror]))
    restored, = _parts(_normalize(ops=[{**mirror, "target": mirror}]))
    transform = Transform.mirror(axis, 12)
    frame = _host_frame(plain)
    support = replace(frame, origin=frame.to_world(3, 0))
    original = _writes(_render(plain, support), plain.source_id)
    reflected_support = transform_local_frame(support, transform)
    actual = _writes(_render(mirrored, reflected_support), mirrored.source_id)
    assert actual == {transform.apply(pos): transform.apply_state(state) for pos, state in original.items()}
    assert original == _writes(_render(restored, support), restored.source_id)
    assert mirrored.mirrored and not restored.mirrored
    if axis == "z":
        assert any(state.get("facing") != transform.apply_state(state).get("facing") for state in original.values())


def test_defs_repeat_variation_override_patch_and_undo(tmp_path):
    node = _node("pattern", motif="chevron", relief_mode="flat_inlay")
    repeat = {"op": "repeat", "count": 2, "step": 9, "target": {"op": "instance", "ref": "motif"}}
    variation = {"op": "variation", "rules": [{"slot": 1, "props": {"density": 0.85}}], "target": repeat}
    override = {"op": "override", "rules": [{"slot": 1, "roles": {"accent": "andesite"}}], "target": variation}
    ir = _normalize(ops=[override], defs={"motif": node})
    first, second = _parts(ir)
    assert (first.u, second.u) == (4, 13)
    assert "density" not in first.props and second.props["density"] == 0.85
    before = _render(second)
    assert {state.id for state in _writes(before, second.source_id).values()} == {"minecraft:andesite"}
    patched = patch_part(ir, second.source_id, {"roles": {"accent": "calcite"}})
    first_after, second_after = _parts(patched)
    assert first_after == first and second_after.source_id == second.source_id
    after = _render(second_after)
    assert {state.id for state in _writes(after, second.source_id).values()} == {"minecraft:calcite"}
    bridge = SimulatedMinecraftBridge()
    journal = UndoJournal(tmp_path / "undo.sqlite")
    try:
        workflow = LiveFusionWorkflow(bridge, journal, state_root=tmp_path / "state", build_id="ornament")
        assert workflow.session.apply_volume(before).status == "applied"
        change = workflow.session.apply_volume(after)
        assert change.status == "applied"
        assert all(bridge.get_block(pos) == state for pos, state in after)
        assert workflow.safe_undo(change.tx_id).status == "undone"
        assert all(bridge.get_block(pos) == state for pos, state in before)
    finally:
        journal.close()


@pytest.mark.parametrize("operation", ["rotate", "radial"])
def test_rotated_ornament_states(operation):
    node = _node("sculpt", motif="scroll", symmetry="asymmetric_left", seed=4)
    part, = _parts(_normalize(parts=[node]))
    original = _writes(_render(part), part.source_id)
    if operation == "rotate":
        op = {"op": "rotate", "steps": 4, "target": node}
        transforms = [Transform.rotation(angle, Vec3(12, 0, 12)) for angle in (0, 90, 180, 270)]
    else:
        op = {"op": "radial", "center": [40, 40], "radius": 10, "count": 4, "target": node}
        transforms = [
            Transform.translation(Vec3(0, 0, -24)).then(Transform.rotation(angle, Vec3(0, 0, 0)))
            .then(Transform.translation(Vec3(x, 0, z)))
            for angle, (x, z) in zip((270, 0, 90, 180), ((50, 40), (40, 50), (30, 40), (40, 30)), strict=True)
        ]
    children = _parts(_normalize(ops=[op]))
    for child, transform in zip(children, transforms, strict=True):
        expected = {transform.apply(pos): transform.apply_state(state) for pos, state in original.items()}
        assert _writes(_render(child), child.source_id) == expected


@pytest.mark.parametrize(("family", "size", "intent", "explicit_type", "explicit_props"), [
    (
        "profile", (7, 2), {"motif": "cyma"},
        "profile_sweep",
        {"profile": [
            {"dv": 0, "dw": 1, "block_shape": "slab_bottom"},
            {"dv": 1, "dw": 1, "block_shape": "stairs_top", "facing_mode": "inward"},
        ]},
    ),
    (
        "relief", (7, 5), {"motif": "fluted"},
        "relief_recess",
        {"depth": -1, "stepped": True, "auto_backing": True, "block": _STONE, "backing_block": _STONE},
    ),
    (
        "sculpt", (5, 5), {"motif": "scroll"},
        "stair_sculpt",
        {"cells": [
            {"du": u, "dv": v, "dw": 1, "facing": "north"}
            for u, v in ((1, 0), (2, 0), (3, 0), (1, 1), (3, 1), (2, 2))
        ]},
    ),
    (
        "pattern", (9, 7), {"relief_mode": "flat_inlay"},
        "surface_pattern",
        {"pattern": "inlay", "inlay_mask": [
            ".........", "##.....##", ".##...##.", "..##.##..", "...###...", "....#....", ".........",
        ]},
    ),
])
def test_explicit_micro_ops_and_automatic_ornaments(family, size, intent, explicit_type, explicit_props):
    roles = {"wall": _STONE, "trim": _STONE, "secondary": "polished_andesite", "accent": "stone"}
    auto = {**_node(family, **intent), "size": list(size), "roles": roles}
    explicit = {**auto, "type": f"decor.{explicit_type}", "props": explicit_props}
    assert _measure_ir_size(auto)[1] <= 0.90 * _measure_ir_size(explicit)[1]
    for node in (auto, explicit):
        part, = _parts(_normalize(parts=[node]))
        host = _host_frame(part)
        frame = replace(host, origin=host.to_world(part.u, part.v, part.w))
        baseline = _support(frame, size)
        decorated = _support(frame, size)
        compile_part(decorated, part, host, _WALL)
        report = evaluate_standalone_ornament(baseline, decorated, default_block_index(), frame=frame,
                                              sealed_support=True)
        assert not report.violations, (node["type"], report.violations)
        if family == "pattern":
            assert report.flat_inlay_contrast_oklab is not None
        else:
            assert report.depth_change_ratio > 0


def test_schema_shared_and_standalone_failure_atomic():
    schema = _load_authoring_schema()
    validator = Draft202012Validator({"$defs": schema["$defs"], "$ref": "#/$defs/PartNode"})
    node = _node("sculpt")
    validator.validate(node)
    assert not validator.is_valid({**node, "props": {}})
    assert not validator.is_valid({**node, "props": {**node["props"], "unknown": 1}})
    catalog = load_parts_catalog()["parts"]
    legacy = {"relief_recess", "profile_sweep", "stair_sculpt", "spiral_wrap", "surface_pattern"}
    for name in (*sorted(legacy), "ornament"):
        part_validator = _part_props_validator(catalog[f"decor.{name}"]["propsSchema"])
        assert part_validator.schema["$defs"] is schema["$defs"]
    assert _part_props_validator.cache_info().maxsize == 8
    part, = _parts(_normalize(parts=[node]))
    host = _host_frame(part)
    frame = replace(host, origin=host.to_world(part.u, part.v, part.w))
    support = _support(frame)
    last = synthesize_ornament(DecorIntent("sculpt")).cells[-1]
    obstacle = frame.to_world(last.du, last.dv, last.dw)
    support.set(obstacle, BlockState.parse("andesite"), source_id="obstacle")
    before = dict(support)
    with pytest.raises(WorldForgeError, match="装飾を配置できません"):
        compile_part(support, part, host, _WALL)
    assert dict(support) == before
    assert support.source_id_at(obstacle) == "obstacle"
