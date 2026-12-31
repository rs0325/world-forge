"""装飾単体の形状文法と厳格な配置を検証する。"""

from __future__ import annotations

import subprocess
import sys
from dataclasses import replace

import pytest

from worldforge.blockdata.index import BlockIndex, default_block_index, is_functional_block
from worldforge.bridge.diff import is_block_entity
from worldforge.contracts.types import FACE_INDEX
from worldforge.ir.auto_state import AutoStateLinker
from worldforge.ir.constraints import PlacementConstraints
from worldforge.ir.ornament import (
    DecorIntent,
    OrnamentCell,
    OrnamentSpec,
    deterministic_rng,
    get_ornament_generator,
    normalize_intent,
    place_ornament,
    register_ornament_generator,
    resolve_ornament_palette,
    synthesize_ornament,
)
from worldforge.ir.palette_resolver import compute_mixing_compatibility
from worldforge.ir.schema import LocalFrame
from worldforge.model.block import BlockState
from worldforge.model.transform import Transform
from worldforge.model.vec import AABB, Vec3
from worldforge.storage.volume import BlockVolume, CellAttributes
from worldforge.verify import evaluate_standalone_ornament

_PROFILE = ("overhang", "plinth", "cyma", "torus_band")
_RELIEF = ("recessed", "raised", "coffered", "fluted", "boss_niche")
_FRAME = LocalFrame("south", Vec3(0, 0, 0), Vec3(1, 0, 0), Vec3(0, 1, 0), Vec3(0, 0, 1), Transform.identity())
_STONE = BlockState.of("stone_bricks")


@pytest.mark.parametrize(
    "module_name",
    ("worldforge.verify.decor_metrics", "worldforge.ir.ornament"),
)
def test_ornament_modules_importable_in_fresh_subprocess(module_name: str) -> None:
    proc = subprocess.run(
        [sys.executable, "-c", f"import {module_name}"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def _wall(spec: OrnamentSpec, state: BlockState = _STONE, *, thickness: int | None = None) -> BlockVolume:
    volume = BlockVolume()
    width, height = spec.nominal_size
    for u in range(-1, width + 1):
        for v in range(-1, height + 1):
            for offset in range(thickness if thickness is not None else spec.required_host_thickness):
                volume.set(_FRAME.to_world(u, v, -offset), state)
    return volume


def _single_cell() -> OrnamentSpec:
    return OrnamentSpec(
        normalize_intent(DecorIntent("profile", "plinth", size=(1, 1))),
        (1, 1), ((0, 0), (0, 0), (1, 1)), 0, 1, ((0, 0, 0),),
        (OrnamentCell(0, 0, 1, "full", "trim"),),
    )


@pytest.mark.parametrize("motif", _PROFILE)
@pytest.mark.parametrize("rhythm", ("continuous", "dentil", "spaced"))
def test_profile_motifs_and_rhythms(motif, rhythm):
    spec = synthesize_ornament(DecorIntent("profile", motif, rhythm=rhythm, depth=2, seed=4))
    volume = _wall(spec)
    result = place_ornament(volume, _FRAME, spec)
    assert result.failure is None
    assert set(result.placed_cells) == {_FRAME.to_world(c.du, c.dv, c.dw) for c in spec.cells}
    assert dict(spec.metadata)["period"] in (2, 3, 4)
    assert {(c.du, c.dv) for c in spec.cells if c.dw == 1} == {(u, v) for u in range(7) for v in range(2)}
    assert {replace(c, du=6 - c.du) for c in spec.cells} == set(spec.cells)
    assert 0 < len({c.du for c in spec.cells if not c.is_primary}) < 7


@pytest.mark.parametrize("motif", _RELIEF)
def test_relief_motifs_and_opaque_backing(motif):
    spec = synthesize_ornament(DecorIntent("relief", motif, depth=2, seed=3))
    volume = _wall(spec)
    result = place_ornament(volume, _FRAME, spec)
    assert result.failure is None
    idx = default_block_index()
    for cell in spec.cells:
        pos = _FRAME.to_world(cell.du, cell.dv, cell.dw)
        if cell.is_backing:
            assert all(idx.visual_shape(volume.get(pos)).face_pixel_count(face) == 256 for face in FACE_INDEX)
        if cell.shape == "air":
            assert pos in result.carved_cells
            assert volume.get(pos) == BlockState.of("air")
    assert bool(result.carved_cells) == (motif != "raised")


def test_strict_fluting_has_continuous_vertical_ribs_and_backed_grooves():
    for seed in range(16):
        spec = synthesize_ornament(DecorIntent("relief", "fluted", depth=1, seed=seed))
        assert dict(spec.metadata)["groove_axis"] == "vertical"
        volume = _wall(spec)
        result = place_ornament(volume, _FRAME, spec)
        assert result.failure is None
        assert all(not volume.get(pos).id.endswith("_wall") for pos in result.placed_cells)
        assert set(result.carved_cells) == {Vec3(u, v, 0) for u in (1, 3, 5) for v in (1, 2, 3)}
        assert {(c.du, c.dv) for c in spec.cells if c.is_backing and c.role == "secondary"} == {
            (u, v) for u in (1, 3, 5) for v in (1, 2, 3)
        }
        assert {(c.du, c.dv) for c in spec.cells if c.dw == 0 and c.shape == "full"} >= {
            (u, v) for u in (0, 2, 4, 6) for v in range(5)
        }


@pytest.mark.parametrize("kwargs", (
    {"depth": 0}, {"depth": 3}, {"depth": True}, {"density": float("nan")}, {"density": -0.1},
    {"size": (0, 2)}, {"symmetry": "bad"}, {"rhythm": "random"}, {"seed": False},
    {"motif": "recessed"}, {"relief_mode": "flat_inlay"}, {"relief_mode": "carved"},
))
def test_invalid_intents(kwargs):
    with pytest.raises(ValueError):
        normalize_intent(DecorIntent("profile", **kwargs))


def test_intent_defaults_and_registry():
    assert normalize_intent(DecorIntent("sculpt", "corbel")).size == (3, 3)
    assert normalize_intent(DecorIntent("pattern", "flat_inlay")).depth == 0
    with pytest.raises(ValueError):
        normalize_intent(DecorIntent("pattern", "flat_inlay", depth=1))
    with pytest.raises(ValueError):
        normalize_intent(DecorIntent("relief", "recessed", relief_mode="bas_relief"))
    generator = get_ornament_generator("profile")
    register_ornament_generator("profile", generator)
    with pytest.raises(ValueError):
        register_ornament_generator("profile", get_ornament_generator("relief"))
    intent = DecorIntent("profile", seed=821)
    assert synthesize_ornament(intent) == synthesize_ornament(intent)
    assert deterministic_rng(intent, 3).random() == deterministic_rng(intent, 3).random()


def _geometry(spec: OrnamentSpec):
    cells = tuple((c.du, c.dv, c.dw, c.shape, c.facing_local or "", c.half or "") for c in spec.cells)
    variants = []
    for u_sign, v_sign in ((1, 1), (-1, 1), (1, -1), (-1, -1)):
        transformed = []
        for u, v, w, shape, facing, half in cells:
            if u_sign < 0:
                facing = {"left": "right", "right": "left"}.get(facing, facing)
            if v_sign < 0:
                shape = {"slab_top": "slab_bottom", "slab_bottom": "slab_top"}.get(shape, shape)
                half = {"top": "bottom", "bottom": "top"}.get(half, half)
            transformed.append((u * u_sign, v * v_sign, w, shape, facing, half))
        u_min, v_min, w_min = (min(c[i] for c in transformed) for i in range(3))
        variants.append(tuple(sorted((u - u_min, v - v_min, w - w_min, s, f, h) for u, v, w, s, f, h in transformed)))
    return min(variants)


@pytest.mark.parametrize(("family", "motif"), [("profile", motif) for motif in _PROFILE] + [("relief", motif) for motif in _RELIEF])
def test_seed_diversity_ignores_translation_mirroring_and_material(family, motif):
    shapes = set()
    for seed in range(16):
        spec = synthesize_ornament(DecorIntent(family, motif, seed=seed))
        shapes.add(_geometry(spec))
        volume = _wall(spec)
        assert place_ornament(volume, _FRAME, spec).failure is None
        del volume
    assert len(shapes) >= 6


@pytest.mark.parametrize(("family", "motif"), [("profile", m) for m in _PROFILE] + [("relief", m) for m in _RELIEF])
def test_increasing_density_preserves_primary_contour(family, motif):
    previous = set()
    primary = None
    for density in (0.25, 0.55, 0.85):
        spec = synthesize_ornament(DecorIntent(family, motif, seed=2, density=density))
        contour = {c for c in spec.cells if c.is_primary}
        if primary is None:
            primary = contour
        assert contour == primary
        details = {c for c in spec.cells if not c.is_primary and c.shape != "air"}
        assert previous < details
        previous = details


def test_recessed_high_density_bevels_both_edges_of_the_backed_panel():
    intent = DecorIntent("relief", "recessed", depth=1)
    low = synthesize_ornament(replace(intent, density=0.25))
    high = synthesize_ornament(replace(intent, density=0.85))
    assert not any(c.dw == 0 and c.shape == "stairs" for c in low.cells)
    assert {(c.du, c.dv, c.half) for c in high.cells if c.dw == 0 and c.shape == "stairs"} == {
        (u, v, half) for u in range(1, 6) for v, half in ((1, "top"), (3, "bottom"))
    }
    assert place_ornament(_wall(high), _FRAME, high).failure is None


@pytest.mark.parametrize(("family", "motif", "size"), [
    *(("profile", motif, (15, 3)) for motif in _PROFILE),
    *(("relief", motif, (11, 9)) for motif in _RELIEF),
    ("relief", "coffered", (13, 9)),
])
def test_architectural_profiles_and_reliefs(family, motif, size):
    idx = default_block_index()
    width, height = size
    shapes = set()
    for seed in range(16):
        symmetry = "auto" if seed % 2 else "mirror"
        previous = set()
        primary = None
        for density in (0.25, 0.55, 0.85):
            spec = synthesize_ornament(DecorIntent(family, motif, seed=seed, density=density,
                                                  size=size, symmetry=symmetry))
            contour = {c for c in spec.cells if c.is_primary}
            if primary is None:
                primary = contour
            assert contour == primary
            details = {c for c in spec.cells if not c.is_primary and c.shape != "air"}
            assert previous < details
            previous = details

            volume = _wall(spec)
            result = place_ornament(volume, _FRAME, spec, index=idx)
            assert result.failure is None
            for cell in spec.cells:
                if cell.is_backing:
                    shape = idx.visual_shape(volume.get(_FRAME.to_world(cell.du, cell.dv, cell.dw)))
                    assert all(shape.face_pixel_count(face) == 256 for face in FACE_INDEX)
            if density == 0.55 or seed == 0:
                report = evaluate_standalone_ornament(_wall(spec), volume, idx, frame=_FRAME, sealed_support=True)
                assert not report.strict_constraint_violations
                assert not report.unsupported_cells
                assert report.pinhole_count == report.mirror_symmetry_error == 0
                assert report.auto_double_slab_count == report.non_explicit_connected_count == 0
                if density == 0.55:
                    shapes.add(hash(report.shape_signature.columns))
                del report

            if family == "profile":
                rows = {"overhang": (height - 1,), "cyma": (height - 1,),
                        "plinth": (0,), "torus_band": tuple(range(1, height - 1))}[motif]
                assert {(c.du, c.dv) for c in contour if c.dw == 2} == {(u, v) for u in range(width) for v in rows}
            elif motif == "recessed":
                assert {(c.du, c.dv) for c in contour if c.dw == -2 and c.is_backing and c.role == "secondary"} == {
                    (u, v) for u in range(2, width - 2) for v in range(2, height - 2)
                }
                assert any(c.dw == 0 and c.shape == "stairs" for c in contour)
                if density == 0.85:
                    assert any(c.dw == -1 and c.role == "accent" for c in details)
            elif motif == "raised":
                groove = {(c.du, c.dv) for c in contour if c.dw == -1 and c.is_backing}
                assert groove == {(u, v) for u in range(1, width - 1) for v in range(1, height - 1)
                                  if min(u, v, width - 1 - u, height - 1 - v) == 1}
                assert any(c.dw == 2 and c.role == "accent" for c in contour)
            elif motif == "fluted":
                assert all(not volume.get(pos).id.endswith("_wall") for pos in result.placed_cells)
                grooves = {c.du for c in contour if c.is_backing}
                assert len(grooves) in (4, 5)
                assert {(c.du, c.dv, c.dw) for c in contour if c.is_backing} == {
                    (u, v, -1) for u in grooves for v in range(1, height - 1)
                }
                if density == 0.85:
                    assert {(c.du, c.dv, c.half) for c in details if c.dw == 0 and c.shape == "stairs"} == {
                        (u, v, half) for u in grooves for v, half in ((1, "top"), (height - 2, "bottom"))
                    }
            elif motif == "coffered":
                floors = {(c.du, c.dv) for c in contour if c.is_backing}
                middle = height // 2
                upper = {u for u, v in floors if v == middle + 1}
                assert not any(v == middle for _, v in floors)
                assert all((u, v) in floors for u in upper for v in (1, 2, 3, 5, 6, 7))
                starts = sorted(u for u in upper if u - 1 not in upper)
                ends = sorted(u + 1 for u in upper if u + 1 not in upper)
                runs = [end - start for start, end in zip(starts, ends, strict=True)]
                assert len(runs) in ((3,) if width == 13 else (2, 3))
                assert all(run in (2, 3) for run in runs)
                assert all(start - end == 1 for end, start in zip(ends[:-1], starts[1:], strict=True))
            else:
                boss = {(c.du, c.dv) for c in contour if c.dw == 1 and c.role == "accent"}
                assert {u for u, _ in boss} == set(range(width // 2 - 1, width // 2 + 2))
                assert len({v for _, v in boss}) in (3, 5)
            del volume
    assert len(shapes) >= 6


@pytest.mark.parametrize(("pixels", "accepted"), ((15, False), (16, True)))
def test_single_contact_uses_raw_pixel_threshold(monkeypatch, pixels, accepted):
    spec = _single_cell()
    volume = BlockVolume()
    host = BlockState.of("stone")
    volume.set(Vec3(0, 0, 0), host)
    original = BlockIndex.visual_shape

    def visual_shape(self, state):
        shape = original(self, state)
        if state == host:
            masks = shape.vis_face16.copy()
            masks[FACE_INDEX["south"]] = [(1 << pixels) - 1, 0, 0, 0]
            return replace(shape, vis_face16=masks)
        return shape

    monkeypatch.setattr(BlockIndex, "visual_shape", visual_shape)
    result = place_ornament(volume, _FRAME, spec, roles={"trim": _STONE})
    assert bool(result.placed_cells) == accepted
    if accepted:
        assert result.failure is None
    else:
        assert result.failure.code == "support"
        assert dict(volume) == {Vec3(0, 0, 0): host}


@pytest.mark.parametrize("reason", ("clearance", "host_thickness", "bounds", "backing"))
def test_failed_placement_leaves_blocks_and_provenance_unchanged(reason):
    spec = synthesize_ornament(DecorIntent("relief", "recessed", depth=2))
    volume = _wall(spec, thickness=1 if reason == "host_thickness" else 3)
    reserved = _FRAME.to_world(3, 2, 0)
    volume.set(reserved, _STONE, CellAttributes(role="wall"), source_id="test.wall")
    if reason == "bounds":
        volume._write_bounds = AABB(Vec3(0, 0, -2), Vec3(5, 4, 2))
    roles = {"wall": "minecraft:glass"} if reason == "backing" else None
    clearances = (AABB(reserved, reserved),) if reason == "clearance" else ()
    before = (dict(volume), volume.palette, volume.source_id_table, volume.attributes(reserved))
    result = place_ornament(volume, _FRAME, spec, roles=roles, clearances=clearances)
    assert result.failure.code == reason
    assert not result.placed_cells and not result.carved_cells
    assert (dict(volume), volume.palette, volume.source_id_table, volume.attributes(reserved)) == before


def test_double_slab_and_implicit_connectors_rejected():
    spec = _single_cell()
    volume = _wall(spec)
    result = place_ornament(volume, _FRAME, spec, roles={"trim": "stone_brick_slab[type=double]"})
    assert result.failure.code == "double_slab"
    volume = _wall(spec, BlockState.of("cobblestone_wall"))
    result = place_ornament(volume, _FRAME, spec)
    assert result.failure.code == "implicit_connector"
    assert not result.placed_cells
    volume = _wall(spec)
    assert place_ornament(volume, _FRAME, spec, roles={"trim": "cobblestone_wall"}).failure is None


def test_cutout_trapdoor_requires_opaque_backing_even_when_explicit():
    spec = _single_cell()
    volume = _wall(spec)
    options = {"trim": "oak_trapdoor[half=bottom]"}
    result = place_ornament(volume, _FRAME, spec, roles=options)
    assert result.failure.code == "trapdoor_backing"
    support = Vec3(0, -1, 1)
    volume.set(support, _STONE)
    result = place_ornament(volume, _FRAME, spec, roles=options)
    assert result.failure is None


def test_wood_end_grain_is_replaced_and_waxed_copper_keeps_oxidation_stage():
    spec = _single_cell()
    volume = _wall(spec)
    result = place_ornament(volume, _FRAME, spec, roles={"trim": "oak_log[axis=x]"})
    assert result.failure is None
    pos, = result.placed_cells
    assert volume.get(pos) == BlockState.of("oak_wood", axis="x")
    volume = _wall(spec)
    result = place_ornament(
        volume, _FRAME, spec, roles={"trim": "weathered_cut_copper"},
        constraints=PlacementConstraints(use_degrading_blocks=True),
    )
    assert result.failure is None
    pos, = result.placed_cells
    assert volume.get(pos).id == "minecraft:waxed_weathered_cut_copper"


@pytest.mark.parametrize("material", (
    "sand", "bedrock", "iron_trapdoor[facing=south,open=true]",
    "iron_trapdoor[facing=south,open=true,powered=true]",
))
def test_caller_constraints_cannot_disable_strict_placement(material):
    spec = _single_cell()
    volume = _wall(spec)
    before = dict(volume)
    result = place_ornament(volume, _FRAME, spec, roles={"trim": material}, constraints=PlacementConstraints())

    assert result.failure.code == "constraints"
    assert not result.placed_cells
    assert dict(volume) == before


@pytest.mark.parametrize(("stair_id", "constraints", "reserved", "failure"), (
    ("oak_stairs", PlacementConstraints(), False, None),
    ("oak_stairs", PlacementConstraints(denied_blocks=frozenset({"minecraft:oak_stairs"})), False, "constraints"),
    ("oak_stairs", PlacementConstraints(denied_tags=frozenset({"minecraft:wooden_stairs"})), False, "constraints"),
    ("cut_copper_stairs", PlacementConstraints(use_degrading_blocks=True), False, "constraints"),
    ("oak_stairs", PlacementConstraints(), True, "clearance"),
))
def test_existing_stair_relinked_atomically(stair_id, constraints, reserved, failure):
    spec = replace(_single_cell(), cells=(OrnamentCell(0, 0, 1, "stairs", "trim", "right"),))
    volume = _wall(spec)
    adjacent = Vec3(0, 0, 2)
    stair = BlockState.of(stair_id, facing="north", half="bottom", shape="straight")
    attrs = CellAttributes(role="wall", reserved=reserved)
    volume.set(adjacent, stair, attrs, source_id="test.stair")
    placed = Vec3(0, 0, 1)
    before = (dict(volume), volume.palette, volume.source_id_table)
    result = place_ornament(volume, _FRAME, spec, roles={"trim": "andesite"}, constraints=constraints)

    assert volume.attributes(adjacent) == attrs
    assert volume.source_id_at(adjacent) == "test.stair"
    if failure:
        assert result.failure.code == failure
        assert not result.placed_cells
        assert (dict(volume), volume.palette, volume.source_id_table) == before
    else:
        assert result.failure is None
        expected = BlockVolume()
        for pos, state in before[0].items():
            expected.set(pos, state)
        expected.set(placed, BlockState.of("andesite_stairs", facing="east", half="bottom", shape="straight"))
        AutoStateLinker().apply(expected)
        assert expected.get(adjacent).get("shape") == "outer_right"
        assert dict(volume) == dict(expected)


@pytest.mark.parametrize("material", ("stone_brick_slab", "glass"))
def test_flat_inlay_cannot_open_opaque_wall(material):
    spec = synthesize_ornament(DecorIntent("pattern", "flat_inlay", seed=2))
    volume = _wall(spec, thickness=1)
    before = (dict(volume), volume.palette, volume.source_id_table)
    result = place_ornament(volume, _FRAME, spec, roles={"accent": material})

    assert result.failure.code == "backing"
    assert not result.placed_cells and not result.carved_cells
    assert (dict(volume), volume.palette, volume.source_id_table) == before


@pytest.mark.parametrize(("cover", "expected"), (
    ("stone", "oak_log"), ("glass", "oak_wood"), ("oak_leaves[persistent=true]", "oak_wood"),
))
def test_wood_end_grain_visibility_through_glass(cover, expected):
    spec = _single_cell()
    volume = _wall(spec)
    volume.set(Vec3(-1, 0, 1), _STONE)
    volume.set(Vec3(1, 0, 1), BlockState.parse(cover))
    result = place_ornament(volume, _FRAME, spec, roles={"trim": "oak_log[axis=x]"})

    assert result.failure is None
    assert volume.get(Vec3(0, 0, 1)) == BlockState.of(expected, axis="x")


@pytest.mark.parametrize("wall", ("stone_bricks", "deepslate_bricks", "waxed_cut_copper"))
def test_default_flat_inlay_prefers_worked_materials_with_visible_contrast(wall):
    spec = synthesize_ornament(DecorIntent("pattern", "flat_inlay", seed=2))
    spec = replace(spec, cells=(replace(spec.cells[0], role="secondary"), *spec.cells[1:]))
    base = BlockState.of(wall)
    baseline, decorated = _wall(spec, base), _wall(spec, base)
    result = place_ornament(decorated, _FRAME, spec)

    assert result.failure is None
    for pos in result.placed_cells:
        path = decorated.get(pos).id.partition(":")[2]
        if wall == "waxed_cut_copper":
            assert path.startswith("waxed_") and path.endswith("_cut_copper")
        else:
            assert not path.startswith(("cracked_", "mossy_"))
            assert path.startswith(("chiseled_", "polished_", "cut_", "smooth_")) or path.endswith(("_tiles", "_bricks"))
    report = evaluate_standalone_ornament(baseline, decorated, default_block_index(), sealed_support=True)
    assert report.depth_change_ratio == 0
    assert not report.strict_constraint_violations
    assert "insufficient_inlay_contrast" not in report.quality_violations


def test_oak_inlay_prefers_wood_without_block_entity():
    spec = synthesize_ornament(DecorIntent("pattern", "flat_inlay", seed=2))
    idx = default_block_index()
    accent = resolve_ornament_palette(spec, base="oak_planks", index=idx)["accent", "full"]
    assert idx.get(accent.id).material == "wood"
    assert not is_block_entity(accent)
    assert not is_functional_block(accent.id)
    assert compute_mixing_compatibility("oak_planks", accent, idx, face="south").compatible

    explicit = resolve_ornament_palette(spec, base="oak_planks", roles={"accent": "chiseled_bookshelf"}, index=idx)
    assert explicit["accent", "full"] == BlockState.of("chiseled_bookshelf")


def test_terracotta_gets_masonry_trim_and_accent_without_overriding_explicit_roles():
    spec = replace(_single_cell(), cells=(
        OrnamentCell(0, 0, 1, "stairs", "trim"),
        OrnamentCell(1, 0, 1, "slab_bottom", "accent"),
        OrnamentCell(2, 0, 1, "full", "wall"),
    ), nominal_size=(3, 1), support_anchors=((0, 0, 0),))
    palette = resolve_ornament_palette(spec, roles={"wall": "terracotta", "accent": "sandstone"})
    assert palette["wall", "full"].id == "minecraft:terracotta"
    assert "sandstone" in palette["trim", "stairs"].id
    assert palette["accent", "slab_bottom"].id == "minecraft:sandstone_slab"
    implicit = resolve_ornament_palette(spec, base="terracotta")
    idx = default_block_index()
    for key in (("trim", "stairs"), ("accent", "slab_bottom")):
        assert idx.get(implicit[key].id).material in {"stone", "brick"}
    volume = _wall(spec, BlockState.of("terracotta"))
    result = place_ornament(volume, _FRAME, spec, roles={"accent": "sandstone"})
    assert result.failure is None
    assert all(volume.get(pos).get("type") != "double" for pos in result.placed_cells)
