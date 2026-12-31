"""装飾単体の形状文法と厳格な配置を検証する。"""

from __future__ import annotations

from dataclasses import replace

import pytest

from worldforge.blockdata.index import BlockIndex, default_block_index
from worldforge.contracts.types import FACE_INDEX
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

_PROFILE = ("overhang", "plinth", "cyma", "torus_band")
_RELIEF = ("recessed", "raised", "coffered", "fluted", "boss_niche")
_FRAME = LocalFrame("south", Vec3(0, 0, 0), Vec3(1, 0, 0), Vec3(0, 1, 0), Vec3(0, 0, 1), Transform.identity())
_STONE = BlockState.of("stone_bricks")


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
    if rhythm == "spaced":
        assert sum(c.dv == 0 and c.dw == 1 for c in spec.cells) == 7
        assert 0 < sum(c.dv == 1 and c.dw == 1 for c in spec.cells) < 7
    elif rhythm == "dentil":
        sections = {tuple((c.dv, c.dw, c.shape) for c in spec.cells if c.du == u) for u in range(7)}
        assert len(sections) > 1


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


def test_strict_fluting_has_distinct_vertical_and_horizontal_grooves():
    axes = set()
    for seed in range(16):
        spec = synthesize_ornament(DecorIntent("relief", "fluted", depth=1, seed=seed))
        axis = dict(spec.metadata)["groove_axis"]
        if axis in axes:
            continue
        volume = _wall(spec)
        result = place_ornament(volume, _FRAME, spec)
        assert result.failure is None
        assert all(not volume.get(pos).id.endswith("_wall") for pos in result.placed_cells)
        if axis == "vertical":
            assert result.carved_cells
            for u in {p.x for p in result.carved_cells}:
                assert {pos.y for pos in result.carved_cells if pos.x == u} == {1, 2, 3}
        else:
            stairs = [c for c in spec.cells if c.shape == "stairs"]
            assert stairs and all(c.dw == 0 and c.half in {"top", "bottom"} for c in stairs)
            for v in {c.dv for c in stairs}:
                assert {c.du for c in stairs if c.dv == v} == {1, 2, 3, 4, 5}
        axes.add(axis)
    assert axes == {"vertical", "horizontal"}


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


@pytest.mark.parametrize("motif", _RELIEF)
def test_increasing_density_preserves_primary_contour(motif):
    previous = set()
    primary = None
    for density in (0.25, 0.55, 0.85):
        spec = synthesize_ornament(DecorIntent("relief", motif, seed=2, density=density))
        contour = {c for c in spec.cells if c.is_primary}
        if primary is None:
            primary = contour
        assert contour == primary
        details = {c for c in spec.cells if not c.is_primary}
        assert previous < details
        previous = details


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
    result = place_ornament(volume, _FRAME, spec, roles={"trim": "weathered_cut_copper"})
    assert result.failure is None
    pos, = result.placed_cells
    assert volume.get(pos).id == "minecraft:waxed_weathered_cut_copper"


def test_terracotta_gets_shaped_trim_without_overriding_explicit_roles():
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
        record = idx.get(implicit[key].id)
        assert compute_mixing_compatibility("terracotta", record.family_variants["full"], idx).compatible
    volume = _wall(spec, BlockState.of("terracotta"))
    result = place_ornament(volume, _FRAME, spec, roles={"accent": "sandstone"})
    assert result.failure is None
    assert all(volume.get(pos).get("type") != "double" for pos in result.placed_cells)
