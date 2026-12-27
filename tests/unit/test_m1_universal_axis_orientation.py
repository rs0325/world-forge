"""Issue #60 単体テスト: 全 74 種 axis ブロック共通 5 要素統一連続スコア方向最適化・6 面兄弟自動導出・E2E 伝播。"""

from __future__ import annotations

import pytest

from worldforge.blockdata.index import BlockIndex, default_block_index
from worldforge.ir import (
    AxisOrientationEvaluation,
    OrientationContext,
    compute_end_face_discord,
    evaluate_axis_orientation,
    find_six_sided_sibling,
    is_six_face_uniform,
)
from worldforge.ir.compiler import compile_authoring_ir
from worldforge.ir.palette_resolver import PaletteIntent, SlotIntent, resolve_material_palette
from worldforge.ir.schema import NormalizedIR
from worldforge.ir.shaders import (
    MaterialLayerRule,
    MaterialShader,
    apply_material_shader,
    compute_rule_ratio_thresholds,
    resolve_oriented_replacement_state,
    shader_required_halo,
)
from worldforge.ir.texturing_types import TexturingParams
from worldforge.model.block import BlockState
from worldforge.model.vec import AABB, Vec3
from worldforge.storage.spool import RegionTile
from worldforge.storage.volume import CellAttributes, RegionVolume

EXPECTED_24_SIX_SIDED_PAIRS: dict[str, str] = {
    "minecraft:acacia_log": "minecraft:acacia_wood",
    "minecraft:birch_log": "minecraft:birch_wood",
    "minecraft:cherry_log": "minecraft:cherry_wood",
    "minecraft:crimson_stem": "minecraft:crimson_hyphae",
    "minecraft:dark_oak_log": "minecraft:dark_oak_wood",
    "minecraft:jungle_log": "minecraft:jungle_wood",
    "minecraft:mangrove_log": "minecraft:mangrove_wood",
    "minecraft:oak_log": "minecraft:oak_wood",
    "minecraft:pale_oak_log": "minecraft:pale_oak_wood",
    "minecraft:poplar_log": "minecraft:poplar_wood",
    "minecraft:spruce_log": "minecraft:spruce_wood",
    "minecraft:warped_stem": "minecraft:warped_hyphae",
    "minecraft:stripped_acacia_log": "minecraft:stripped_acacia_wood",
    "minecraft:stripped_birch_log": "minecraft:stripped_birch_wood",
    "minecraft:stripped_cherry_log": "minecraft:stripped_cherry_wood",
    "minecraft:stripped_crimson_stem": "minecraft:stripped_crimson_hyphae",
    "minecraft:stripped_dark_oak_log": "minecraft:stripped_dark_oak_wood",
    "minecraft:stripped_jungle_log": "minecraft:stripped_jungle_wood",
    "minecraft:stripped_mangrove_log": "minecraft:stripped_mangrove_wood",
    "minecraft:stripped_oak_log": "minecraft:stripped_oak_wood",
    "minecraft:stripped_pale_oak_log": "minecraft:stripped_pale_oak_wood",
    "minecraft:stripped_poplar_log": "minecraft:stripped_poplar_wood",
    "minecraft:stripped_spruce_log": "minecraft:stripped_spruce_wood",
    "minecraft:stripped_warped_stem": "minecraft:stripped_warped_hyphae",
}


# ---------------------------------------------------------------------------
# 1. 全 24 ペア 6 面同質兄弟の自動導出（0 漏れ・0 誤検出・制限 Index 保護）
# ---------------------------------------------------------------------------


def test_find_six_sided_sibling_derives_all_24_pairs_with_zero_false_positives() -> None:
    idx = default_block_index("26.4.1")
    axis_recs = [r for r in idx._records if "axis" in r.properties]
    assert len(axis_recs) == 74

    found: dict[str, str] = {}
    for rec in axis_recs:
        sib = find_six_sided_sibling(rec.block_id, idx)
        if sib is not None:
            found[rec.block_id] = sib

    assert len(found) == 24
    assert found == EXPECTED_24_SIX_SIDED_PAIRS

    # 全 24 ペアの兄弟側は 6 面同質・端面違和感 0、本体側は非同質・端面違和感 > 0
    for src_id, sib_id in EXPECTED_24_SIX_SIDED_PAIRS.items():
        assert is_six_face_uniform(sib_id, idx) is True
        assert compute_end_face_discord(sib_id, idx) == 0.0
        assert is_six_face_uniform(src_id, idx) is False
        assert compute_end_face_discord(src_id, idx) > 0.0
        assert find_six_sided_sibling(sib_id, idx) is None

    # 制限 Index（stripped_oak_wood 不在・異剥皮 oak_wood / 異樹種 stripped_spruce_wood のみ）では None
    restricted = BlockIndex(
        idx.version,
        tuple(
            r
            for r in (
                idx.get("minecraft:stripped_oak_log"),
                idx.get("minecraft:oak_wood"),
                idx.get("minecraft:stripped_spruce_wood"),
            )
            if r is not None
        ),
    )
    assert find_six_sided_sibling("minecraft:stripped_oak_log", restricted) is None


# ---------------------------------------------------------------------------
# 2. 全 74 種 axis ブロックへの実行健全性
# ---------------------------------------------------------------------------


def test_all_74_axis_blocks_evaluate_without_error_across_roles() -> None:
    idx = default_block_index("26.4.1")
    axis_recs = [r for r in idx._records if "axis" in r.properties]
    assert len(axis_recs) == 74

    contexts = (
        OrientationContext("floor", ("up",), {"up": 1.0}, long_horiz_axis="x"),
        OrientationContext("wall", ("south",), {"south": 1.0}, long_horiz_axis="x"),
        OrientationContext("pillar", ("south",), {"south": 1.0, "east": 1.0}, long_horiz_axis="x"),
        OrientationContext("beam", ("south",), {"south": 1.0, "down": 1.0}, span_axis="x"),
        OrientationContext("roof", ("up",), {"up": 1.0}, long_horiz_axis="z"),
        OrientationContext("trim", ("south",), {"south": 1.0}, span_axis="x"),
    )

    for rec in axis_recs:
        allowed = set(rec.properties["axis"])
        for ctx in contexts:
            ev = evaluate_axis_orientation(rec.block_id, ctx, idx)
            assert isinstance(ev, AxisOrientationEvaluation)
            assert ev.chosen_axis in allowed
            assert ev.resolved_state.get("axis") == ev.chosen_axis
            assert set(ev.axis_scores.keys()) == allowed
            assert 0.0 <= ev.end_exposure_ratio <= 1.0


# ---------------------------------------------------------------------------
# 3. 代表ブロック別（bone_block / oak_log / 石柱系 / deepslate）の方向最適化
# ---------------------------------------------------------------------------


def test_bone_block_orientation_floor_edge_corner_pillar_and_beam() -> None:
    idx = default_block_index("26.4.1")

    # 室内床: 長辺水平軸
    ev_floor_x = evaluate_axis_orientation(
        "minecraft:bone_block",
        OrientationContext("floor", ("up",), {"up": 1.0}, long_horiz_axis="x"),
        idx,
    )
    assert ev_floor_x.resolved_state == BlockState.parse("minecraft:bone_block[axis=x]")
    assert ev_floor_x.end_exposure_ratio == 0.0

    ev_floor_z = evaluate_axis_orientation(
        "minecraft:bone_block",
        OrientationContext("floor", ("up",), {"up": 1.0}, long_horiz_axis="z"),
        idx,
    )
    assert ev_floor_z.resolved_state == BlockState.parse("minecraft:bone_block[axis=z]")

    # 露出高床東縁 (up + east 露出): east 端面を避けて axis=z へ自然に回り込む
    ev_east_edge = evaluate_axis_orientation(
        "minecraft:bone_block",
        OrientationContext("floor", ("up",), {"up": 1.0, "east": 1.0}, long_horiz_axis="x"),
        idx,
    )
    assert ev_east_edge.resolved_state == BlockState.parse("minecraft:bone_block[axis=z]")
    assert ev_east_edge.end_exposure_ratio == 0.0

    # 高床南東角 (up + east + south 露出): ハード拒否せず最高スコア水平軸 (axis=x) を採用
    ev_se_corner = evaluate_axis_orientation(
        "minecraft:bone_block",
        OrientationContext("floor", ("up",), {"up": 1.0, "east": 1.0, "south": 1.0}, long_horiz_axis="x"),
        idx,
    )
    assert ev_se_corner.resolved_state == BlockState.parse("minecraft:bone_block[axis=x]")
    assert ev_se_corner.used_six_sided_protection is False
    assert ev_se_corner.end_exposure_ratio > 0.0

    # 柱: axis=y / 梁: スパン軸
    ev_pillar = evaluate_axis_orientation(
        "minecraft:bone_block",
        OrientationContext("pillar", ("south",), {"south": 1.0, "east": 1.0}),
        idx,
    )
    assert ev_pillar.resolved_state == BlockState.parse("minecraft:bone_block[axis=y]")

    ev_beam_z = evaluate_axis_orientation(
        "minecraft:bone_block",
        OrientationContext("beam", ("east",), {"east": 1.0, "down": 1.0}, span_axis="z"),
        idx,
    )
    assert ev_beam_z.resolved_state == BlockState.parse("minecraft:bone_block[axis=z]")


@pytest.mark.parametrize(
    ("log_id", "wood_id"),
    (
        ("minecraft:oak_log", "minecraft:oak_wood"),
        ("minecraft:stripped_oak_log", "minecraft:stripped_oak_wood"),
    ),
)
def test_oak_log_and_stripped_oak_log_horizontal_and_six_sided_protection(
    log_id: str,
    wood_id: str,
) -> None:
    idx = default_block_index("26.4.1")

    # 床・壁内側: 水平軸・保護不要
    ev_floor = evaluate_axis_orientation(
        log_id,
        OrientationContext("floor", ("up",), {"up": 1.0}, long_horiz_axis="x"),
        idx,
    )
    assert ev_floor.resolved_state == BlockState.of(log_id, axis="x")
    assert ev_floor.used_six_sided_protection is False

    ev_wall = evaluate_axis_orientation(
        log_id,
        OrientationContext("wall", ("south",), {"south": 1.0}, long_horiz_axis="x"),
        idx,
    )
    assert ev_wall.resolved_state == BlockState.of(log_id, axis="x")
    assert ev_wall.used_six_sided_protection is False

    # 端面露出セル (床の東縁 up + east 露出、および oak_planks 共演壁の東縁): 6 面兄弟へ保護昇格
    ev_floor_edge = evaluate_axis_orientation(
        log_id,
        OrientationContext("floor", ("up",), {"up": 1.0, "east": 1.0}, long_horiz_axis="x"),
        idx,
    )
    assert ev_floor_edge.resolved_state == BlockState.of(wood_id, axis="x")
    assert ev_floor_edge.used_six_sided_protection is True

    ev_wall_edge = evaluate_axis_orientation(
        log_id,
        OrientationContext(
            "wall",
            ("south",),
            {"south": 1.0, "east": 1.0},
            long_horiz_axis="x",
            reference_partner="minecraft:oak_planks",
        ),
        idx,
    )
    assert ev_wall_edge.resolved_state == BlockState.of(wood_id, axis="x")
    assert ev_wall_edge.used_six_sided_protection is True


@pytest.mark.parametrize(
    "block_id",
    (
        "minecraft:calcite_pillar",
        "minecraft:quartz_pillar",
        "minecraft:purpur_pillar",
        "minecraft:polished_basalt",
        "minecraft:deepslate",
    ),
)
def test_stone_pillars_basalt_and_deepslate_orientation_by_role(block_id: str) -> None:
    idx = default_block_index("26.4.1")

    ev_floor = evaluate_axis_orientation(
        block_id,
        OrientationContext("floor", ("up",), {"up": 1.0}, long_horiz_axis="x"),
        idx,
    )
    assert ev_floor.chosen_axis == "x"

    ev_wall = evaluate_axis_orientation(
        block_id,
        OrientationContext("wall", ("south",), {"south": 1.0}, long_horiz_axis="x"),
        idx,
    )
    assert ev_wall.chosen_axis == "y"

    ev_pillar = evaluate_axis_orientation(
        block_id,
        OrientationContext("pillar", ("south",), {"south": 1.0, "east": 1.0}),
        idx,
    )
    assert ev_pillar.chosen_axis == "y"

    ev_beam = evaluate_axis_orientation(
        block_id,
        OrientationContext("beam", ("south",), {"south": 1.0, "down": 1.0}, span_axis="x"),
        idx,
    )
    assert ev_beam.chosen_axis == "x"


# ---------------------------------------------------------------------------
# 4. 明示 [axis=...] 最優先維持
# ---------------------------------------------------------------------------


def test_explicit_axis_takes_highest_priority_everywhere() -> None:
    idx = default_block_index("26.4.1")

    # evaluate_axis_orientation: floor なのに明示 axis=y を維持
    ev = evaluate_axis_orientation(
        BlockState.parse("minecraft:bone_block[axis=y]"),
        OrientationContext("floor", ("up",), {"up": 1.0}, long_horiz_axis="x"),
        idx,
    )
    assert ev.chosen_axis == "y"
    assert ev.resolved_state == BlockState.parse("minecraft:bone_block[axis=y]")
    assert ev.used_six_sided_protection is False

    # palette_resolver: fixed_block に明示 [axis=z] を指定した場合に維持
    palette = resolve_material_palette(
        PaletteIntent(
            theme="classical",
            weathering=0.0,
            floor=SlotIntent(fixed_block="minecraft:bone_block[axis=z]"),
        ),
        index=idx,
    )
    assert palette.floor.primary == "minecraft:bone_block"
    assert palette.floor.primary_state == "minecraft:bone_block[axis=z]"
    assert palette.roles["floor"] == "minecraft:bone_block[axis=z]"
    assert palette.floor.primary_axis_explicit
    assert "floor" not in palette.auto_axis_roles


@pytest.mark.parametrize("log", ("oak_log", "stripped_oak_log"))
@pytest.mark.parametrize("density", (None, 0.3))
def test_compiled_palette_orients_walls_and_protects_exposed_ends(log: str, density: float | None) -> None:
    log_id = f"minecraft:{log}"
    wood_id = log_id.removesuffix("_log") + "_wood"
    palette = PaletteIntent(
        theme="classical",
        weathering=0.0,
        max_variations=0,
        wall=SlotIntent(fixed_block=log_id),
        foundation=SlotIntent(fixed_block=log_id),
        floor=SlotIntent(fixed_block="minecraft:bone_block"),
    )
    building = {
        "id": "hall",
        "origin": [0, 0],
        "baseY": 0,
        "size": [11, 7],
        "facing": "south",
        "stories": [{
            "id": "ground",
            "height": 5,
            "parts": [{"host": "south", "type": "opening.slit_window", "u": 5, "v": 1}],
        }],
    }
    ir = {"schemaVersion": "1.0", "style": "medieval_cottage", "buildings": [building]}
    if density is None:
        ir["palette"] = palette.to_dict()
    else:
        building["palette"] = palette.to_dict()
        building["decorationDensity"] = density
    volume = compile_authoring_ir(ir).volume

    for pos, axis in (
        (Vec3(3, 3, 0), "x"),
        (Vec3(3, 3, 6), "x"),
        (Vec3(0, 2, 4), "z"),
        (Vec3(10, 2, 4), "z"),
    ):
        assert volume.attributes(pos).role == "wall"
        assert volume.attributes(pos).axis_auto
        assert volume.get(pos) == BlockState.of(log_id, axis=axis)

    for pos, role in ((Vec3(0, 0, 0), "foundation"), (Vec3(4, 2, 6), "wall")):
        assert volume.attributes(pos).role == role
        state = volume.get(pos)
        assert state is not None and state.id == wood_id
    assert volume.get(Vec3(5, 0, 3)) == BlockState.of("minecraft:bone_block", axis="x")


@pytest.mark.parametrize("roof_type", ("gable", "gable_multi"))
def test_compiled_roof_and_gable_preserve_axis_provenance_on_ir_round_trip(roof_type: str) -> None:
    palette = PaletteIntent(
        theme="classical",
        weathering=0.0,
        max_variations=0,
        wall=SlotIntent(fixed_block="minecraft:oak_log"),
        roof=SlotIntent(fixed_block="minecraft:bone_block", required_family_shapes=()),
    )
    ir = {
        "schemaVersion": "1.0",
        "style": "medieval_cottage",
        "palette": palette.to_dict(),
        "buildings": [{
            "id": "hall", "origin": [0, 0], "baseY": 0, "size": [9, 7],
            "stories": [{"id": "ground", "height": 4}],
            "roof": {"type": roof_type, "axis": "x", "roles": {"gable_wall": "minecraft:oak_log[axis=x]"}},
        }],
    }
    result = compile_authoring_ir(ir)
    restored = NormalizedIR.from_dict(result.normalized_ir.to_dict())
    assert restored == result.normalized_ir
    volume = compile_authoring_ir(restored).volume

    gables = [(p, st) for p, st in volume if volume.attributes(p).role == "gable_wall"]
    assert gables
    assert all(st == BlockState.of("minecraft:oak_log", axis="x") for _, st in gables)
    assert all(not volume.attributes(p).axis_auto for p, _ in gables)
    roof_cells = [st for p, st in volume if st.id == "minecraft:bone_block" and volume.attributes(p).axis_auto]
    assert roof_cells
    assert all(st.get("axis") in ("x", "z") for st in roof_cells)


@pytest.mark.parametrize("scope", ("root", "building", "story"))
def test_compiled_palette_preserves_explicit_axis(scope: str) -> None:
    palette = PaletteIntent(
        theme="classical",
        weathering=0.0,
        max_variations=0,
        floor=SlotIntent(fixed_block="minecraft:bone_block[axis=y]"),
        wall=SlotIntent(fixed_block="minecraft:oak_log"),
    )
    story = {"id": "ground", "height": 4}
    building = {"id": "hall", "origin": [0, 0], "baseY": 0, "size": [7, 7], "stories": [story]}
    ir = {
        "schemaVersion": "1.0",
        "style": "medieval_cottage",
        "palette": palette.to_dict(),
        "buildings": [building],
    }
    {"root": ir, "building": building, "story": story}[scope]["roles"] = {
        "wall": "minecraft:oak_log[axis=y]",
    }
    volume = compile_authoring_ir(ir).volume

    for role, block_id in (("floor", "minecraft:bone_block"), ("wall", "minecraft:oak_log")):
        cells = [(p, st) for p, st in volume if volume.attributes(p).role == role]
        assert cells
        assert all(st == BlockState.of(block_id, axis="y") for _, st in cells)
        assert all(not volume.attributes(p).axis_auto for p, _ in cells)


@pytest.mark.parametrize("pitch", ("standard", "shallow"))
def test_compiled_gable_fallbacks_preserve_explicit_roof_axis(pitch: str) -> None:
    bone = SlotIntent(fixed_block="minecraft:bone_block[axis=y]", required_family_shapes=())
    palette = PaletteIntent(theme="classical", weathering=0.0, max_variations=0, roof=bone, foundation=bone)
    resolved = resolve_material_palette(palette)
    assert resolved.roles["door_step"] == "minecraft:bone_block[axis=y]"
    assert "roof" not in resolved.auto_axis_roles
    result = compile_authoring_ir({
        "schemaVersion": "1.0",
        "style": "medieval_cottage",
        "palette": palette.to_dict(),
        "buildings": [{
            "id": "hall", "origin": [0, 0], "baseY": 0, "size": [9, 7],
            "stories": [{"id": "ground", "height": 4}],
            "roof": {"type": "gable", "axis": "x", "pitch": pitch},
        }],
    })
    volume = result.volume
    roof_cells = [
        (pos, st) for pos, st in volume
        if (volume.source_id_at(pos) or "").startswith("hall.roof.") and st.id == "minecraft:bone_block"
    ]
    assert roof_cells
    assert all(st.get("axis") == "y" and not volume.attributes(pos).axis_auto for pos, st in roof_cells)


@pytest.mark.parametrize("density", (None, 0.3))
def test_compiled_gable_protects_ridge_cap_ends_and_preserves_beam(density: float | None) -> None:
    palette = PaletteIntent(
        theme="classical", weathering=0.0, max_variations=0,
        roof=SlotIntent(fixed_block="minecraft:oak_log", required_family_shapes=()),
    )
    building = {
        "id": "hall", "origin": [0, 0], "baseY": 0, "size": [9, 7],
        "stories": [{"id": "ground", "height": 4}],
        "roof": {
            "type": "gable", "axis": "x", "ridgeStyle": "beam_and_cap",
            "roles": {"roof_ridge_beam": "minecraft:oak_log"},
        },
    }
    if density is not None:
        building["decorationDensity"] = density
    volume = compile_authoring_ir({
        "schemaVersion": "1.0", "style": "medieval_cottage",
        "palette": palette.to_dict(), "buildings": [building],
    }).volume

    ridge = [(pos, st) for pos, st in volume if volume.source_id_at(pos) == "hall.roof.ridge"]
    assert ridge
    top = max(pos.y for pos, _ in ridge)
    caps = sorted(((pos, st) for pos, st in ridge if pos.y == top), key=lambda cell: cell[0].x)
    for pos, st in (caps[0], caps[-1]):
        assert st.id == "minecraft:oak_wood"
        attr = volume.attributes(pos)
        assert attr.role == "roof_ridge_cap" and attr.axis_auto
    beams = [(pos, st) for pos, st in ridge if pos.y < top]
    assert beams
    for pos, st in beams:
        assert st == BlockState.of("minecraft:oak_log", axis="x")
        attr = volume.attributes(pos)
        assert attr.role == "roof_ridge_beam" and not attr.axis_auto


# ---------------------------------------------------------------------------
# 5. ResolvedSlot.primary_state -> roles -> compiler -> shader -> RegionTile E2E
# ---------------------------------------------------------------------------


def _iter_tiles_3d(bounds: AABB, sx: int, sy: int, sz: int) -> list[AABB]:
    tiles: list[AABB] = []
    for y0 in range(bounds.min.y, bounds.max.y + 1, sy):
        for z0 in range(bounds.min.z, bounds.max.z + 1, sz):
            for x0 in range(bounds.min.x, bounds.max.x + 1, sx):
                tiles.append(
                    AABB(
                        Vec3(x0, y0, z0),
                        Vec3(
                            min(bounds.max.x, x0 + sx - 1),
                            min(bounds.max.y, y0 + sy - 1),
                            min(bounds.max.z, z0 + sz - 1),
                        ),
                    )
                )
    return tiles


def _snapshot(vol: RegionVolume, region: AABB) -> dict[Vec3, tuple[BlockState | None, CellAttributes, str | None]]:
    return {
        Vec3(x, y, z): (
            vol.get(Vec3(x, y, z)),
            vol.attributes(Vec3(x, y, z)),
            vol.source_id_at(Vec3(x, y, z)),
        )
        for y in range(region.min.y, region.max.y + 1)
        for z in range(region.min.z, region.max.z + 1)
        for x in range(region.min.x, region.max.x + 1)
    }


def test_e2e_primary_state_propagation_compiler_shader_and_region_tile_parity() -> None:
    idx = default_block_index("26.4.1")

    # 1. PaletteResolver: bone_block 床が primary_state="minecraft:bone_block[axis=x]" を出力
    palette = resolve_material_palette(
        PaletteIntent(
            theme="classical",
            weathering=0.0,
            floor=SlotIntent(fixed_block="minecraft:bone_block"),
        ),
        index=idx,
    )
    assert palette.floor.primary == "minecraft:bone_block"
    assert palette.floor.primary_state == "minecraft:bone_block[axis=x]"
    assert palette.roles["floor"] == "minecraft:bone_block[axis=x]"

    # 2. compiler.py: palette 指定 IR から床へ bone_block[axis=x] が一貫伝播すること
    ir_dict = {
        "schemaVersion": "1.0",
        "style": "medieval_cottage",
        "palette": {
            "theme": "classical",
            "weathering": 0.0,
            "floor": {"fixedBlock": "minecraft:bone_block"},
        },
        "buildings": [
            {
                "id": "bone_floor_hall",
                "origin": [0, 0],
                "baseY": 0,
                "size": [7, 7],
                "facing": "south",
                "stories": [{"id": "ground", "height": 4}],
            }
        ],
    }
    compiled = compile_authoring_ir(ir_dict)
    floor_states: list[BlockState] = []
    for pos, st in compiled.volume:
        if compiled.volume.attributes(pos).role == "floor":
            floor_states.append(st)
    assert len(floor_states) > 0
    assert any(st == BlockState.parse("minecraft:bone_block[axis=x]") for st in floor_states)
    assert all(
        st.get("axis") == "x"
        for st in floor_states
        if st.id == "minecraft:bone_block"
    )

    # 3. 任意の axis ブロック（bone_block）を含む MaterialShader で halo >= 1 かつ
    #    compute_rule_ratio_thresholds 共有時の RegionTile 分割が 100% ビット完全一致すること
    shader = MaterialShader(
        name="bone_floor_tiled_parity",
        wavelength=8.0,
        rules=(
            MaterialLayerRule(
                name="bone_floor_mix",
                target_blocks=("minecraft:smooth_quartz",),
                base_layers=(
                    ("minecraft:smooth_quartz", 0.55),
                    ("minecraft:bone_block", 0.45),
                ),
                texturing=TexturingParams(mix_intensity=0.45, cluster_strength=0.5),
            ),
        ),
    )
    halo = shader_required_halo(shader)
    assert halo >= 1

    def _make_raised_floor() -> RegionVolume:
        bounds = AABB(Vec3(0, 0, 0), Vec3(11, 2, 7))
        v = RegionVolume(bounds)
        for z in range(1, 7):
            for x in range(1, 11):
                v.set(
                    Vec3(x, 1, z),
                    BlockState.of("minecraft:smooth_quartz"),
                    CellAttributes(role="floor", face="up"),
                    source_id=f"fl.{x}.{z}",
                )
        return v

    mono = _make_raised_floor()
    bounds = mono.region
    apply_material_shader(RegionTile(bounds, mono, bounds), shader, seed=2026, block_index=idx)
    expected = _snapshot(mono, bounds)

    # 東縁セル (x=10, z=2..5) で bone_block が配置された場合は端面非露出の axis=z、
    # 内側セル (x=2..9, z=2..5) では長辺水平軸 axis=x になること
    bone_interior = [
        mono.get(Vec3(x, 1, z))
        for z in range(2, 6)
        for x in range(2, 10)
        if mono.get(Vec3(x, 1, z)) is not None and mono.get(Vec3(x, 1, z)).id == "minecraft:bone_block"  # type: ignore[union-attr]
    ]
    assert len(bone_interior) > 0
    assert all(st.get("axis") == "x" for st in bone_interior if st is not None)

    source = _make_raised_floor()
    thresholds = compute_rule_ratio_thresholds(
        RegionTile(bounds, source, bounds), shader, seed=2026, block_index=idx
    )
    merged: dict[Vec3, tuple[BlockState | None, CellAttributes, str | None]] = {}
    for core in _iter_tiles_3d(bounds, 4, 3, 4):
        padded = AABB(
            Vec3.max(core.min - Vec3(halo, halo, halo), bounds.min),
            Vec3.min(core.max + Vec3(halo, halo, halo), bounds.max),
        )
        sub_vol = source.crop(padded)
        apply_material_shader(
            RegionTile(core, sub_vol, bounds),
            shader,
            seed=2026,
            ratio_thresholds=thresholds,
            block_index=idx,
        )
        merged.update(_snapshot(sub_vol, core))

    assert merged == expected


# ---------------------------------------------------------------------------
# 6. 重点監査回帰テスト（タイブレーク・構造ロール明示軸・ストリーミング100%・
#    隣接軸整合・軸付き主材→別軸変化材の5要素評価・複数変化材 RegionTile 一致）
# ---------------------------------------------------------------------------


def test_long_horiz_axis_z_tie_break_wins_on_equal_scores() -> None:
    idx = default_block_index("26.4.1")
    # 6 面同質材 oak_wood + role="decor" で x と z のスコアが完全同点になる条件
    ev_z = evaluate_axis_orientation(
        "minecraft:oak_wood",
        OrientationContext("decor", ("up",), {"up": 1.0}, long_horiz_axis="z"),
        idx,
    )
    assert ev_z.axis_scores["x"] == ev_z.axis_scores["z"]
    assert ev_z.chosen_axis == "z"
    assert ev_z.resolved_state == BlockState.parse("minecraft:oak_wood[axis=z]")


@pytest.mark.parametrize(("role", "axis"), (("pillar", "y"), ("beam", "z"), ("trim", "y")))
def test_structural_role_explicit_target_axis_takes_priority(role: str, axis: str) -> None:
    idx = default_block_index("26.4.1")
    bounds = AABB(Vec3(0, 0, 0), Vec3(3, 3, 3))
    vol = RegionVolume(bounds)
    pos = Vec3(1, 1, 1)
    original = BlockState.of("minecraft:oak_log", axis=axis)
    attr = CellAttributes(role=role, face="south")
    vol.set(pos, original, attr)
    for replacement in ("minecraft:oak_log", "minecraft:oak_planks"):
        assert resolve_oriented_replacement_state(
            original, replacement, pos=pos, volume=vol, world_bounds=bounds,
            attr=attr, block_index=idx,
        ) == original
    st = resolve_oriented_replacement_state(
        original,
        "minecraft:bone_block[axis=x]",
        pos=pos,
        volume=vol,
        world_bounds=bounds,
        attr=attr,
        block_index=idx,
    )
    assert st == BlockState.of("minecraft:bone_block", axis="x")


def test_axis_primary_floor_evaluates_different_axis_variation_by_exposed_faces() -> None:
    idx = default_block_index("26.4.1")
    bounds = AABB(Vec3(0, 0, 0), Vec3(4, 2, 4))
    vol = RegionVolume(bounds)
    # 3x3 の高床 (y=1, x=1..3, z=1..3) に bone_block[axis=x] を配置
    for z in range(1, 4):
        for x in range(1, 4):
            vol.set(
                Vec3(x, 1, z),
                BlockState.parse("minecraft:bone_block[axis=x]"),
                CellAttributes(role="floor", face="up"),
            )

    # 東縁セル (3, 1, 2): up + east + down 露出
    # 1) 同一ブロック bone_block 維持時は明示 axis=x を保持
    st_same = resolve_oriented_replacement_state(
        BlockState.parse("minecraft:bone_block[axis=x]"),
        "minecraft:bone_block",
        pos=Vec3(3, 1, 2),
        volume=vol,
        world_bounds=bounds,
        attr=CellAttributes(role="floor", face="up"),
        block_index=idx,
    )
    assert st_same == BlockState.parse("minecraft:bone_block[axis=x]")

    # 2) 別軸材 polished_basalt へ置換時は元セル axis=x を盲目コピーせず東縁の端面回避で axis=z へ回る
    st_basalt = resolve_oriented_replacement_state(
        BlockState.parse("minecraft:bone_block[axis=x]"),
        "minecraft:polished_basalt",
        pos=Vec3(3, 1, 2),
        volume=vol,
        world_bounds=bounds,
        attr=CellAttributes(role="floor", face="up"),
        block_index=idx,
    )
    assert st_basalt == BlockState.parse("minecraft:polished_basalt[axis=z]")

    # 3) 別軸材 oak_log へ置換時は 6 面兄弟 oak_wood へ保護昇格する
    st_log = resolve_oriented_replacement_state(
        BlockState.parse("minecraft:bone_block[axis=x]"),
        "minecraft:oak_log",
        pos=Vec3(3, 1, 2),
        volume=vol,
        world_bounds=bounds,
        attr=CellAttributes(role="floor", face="up"),
        block_index=idx,
    )
    assert st_log == BlockState.parse("minecraft:oak_wood[axis=x]")


def test_streaming_100_percent_mix_places_variation_even_on_end_exposed_cells() -> None:
    idx = default_block_index("26.4.1")
    bounds = AABB(Vec3(0, 0, 0), Vec3(7, 3, 2))
    vol = RegionVolume(bounds)
    for y in range(1, 3):
        for x in range(1, 7):
            vol.set(
                Vec3(x, y, 1),
                BlockState.of("minecraft:bamboo_planks"),
                CellAttributes(role="wall", face="south"),
            )

    shader = MaterialShader(
        name="streaming_full_mix_bamboo",
        wavelength=8.0,
        rules=(
            MaterialLayerRule(
                name="bamboo_100",
                target_blocks=("minecraft:bamboo_planks",),
                base_layers=(
                    ("minecraft:bamboo_planks", 0.01),
                    ("minecraft:stripped_bamboo_block", 0.99),
                ),
                texturing=TexturingParams(mix_intensity=1.0, cluster_strength=0.4),
            ),
        ),
    )

    # core != world_bounds かつ ratio_thresholds=None（単一パスストリーミング経路）
    core_left = AABB(Vec3(0, 0, 0), Vec3(3, 3, 2))
    sub = vol.crop(bounds)
    apply_material_shader(
        RegionTile(core_left, sub, bounds),
        shader,
        seed=13,
        ratio_thresholds=None,
        block_index=idx,
    )
    # 左端 x=1（端面露出セル）にも 100% 混合で stripped_bamboo_block が配置されること
    for y in range(1, 3):
        st_edge = sub.get(Vec3(1, y, 1))
        assert st_edge is not None
        assert st_edge.id == "minecraft:stripped_bamboo_block"


def test_neighbor_axes_alignment_in_shader_placement() -> None:
    idx = default_block_index("26.4.1")
    # long_horiz_axis="x" (x幅 9 >= z幅 5) だが、中央セルの 4 近傍がすべて bone_block[axis=z]
    bounds = AABB(Vec3(0, 0, 0), Vec3(8, 2, 4))
    vol = RegionVolume(bounds)
    for z in range(1, 4):
        for x in range(1, 8):
            st = (
                BlockState.of("minecraft:calcite")
                if (x, z) == (4, 2)
                else BlockState.parse("minecraft:bone_block[axis=z]")
            )
            vol.set(Vec3(x, 1, z), st, CellAttributes(role="floor", face="up"))

    st_center = resolve_oriented_replacement_state(
        BlockState.of("minecraft:calcite"),
        "minecraft:bone_block",
        pos=Vec3(4, 1, 2),
        volume=vol,
        world_bounds=bounds,
        attr=CellAttributes(role="floor", face="up"),
        block_index=idx,
    )
    # 隣接軸整合 (+0.14) が long_horiz_axis=x (+0.08) を上回り axis=z に揃うこと
    assert st_center == BlockState.parse("minecraft:bone_block[axis=z]")


@pytest.mark.parametrize("mix_intensity", (0.0, 0.60))
def test_e2e_multi_variation_axis_primary_state_and_region_tile_parity(mix_intensity: float) -> None:
    idx = default_block_index("26.4.1")
    shader = MaterialShader(
        name="multi_var_axis_floor_parity",
        wavelength=8.0,
        rules=(
            MaterialLayerRule(
                name="bone_multi_mix",
                target_blocks=("minecraft:bone_block",),
                base_layers=(
                    ("minecraft:bone_block", 0.40),
                    ("minecraft:smooth_quartz", 0.30),
                    ("minecraft:calcite_pillar", 0.30),
                ),
                texturing=TexturingParams(mix_intensity=mix_intensity, cluster_strength=0.45),
            ),
        ),
    )
    halo = shader_required_halo(shader)
    assert halo >= 1

    def _make_bone_floor() -> RegionVolume:
        bounds = AABB(Vec3(0, 0, 0), Vec3(11, 2, 7))
        v = RegionVolume(bounds)
        for z in range(1, 7):
            for x in range(1, 11):
                v.set(
                    Vec3(x, 1, z),
                    BlockState.parse("minecraft:bone_block[axis=x]"),
                    CellAttributes(role="floor", face="up", axis_auto=True),
                    source_id=f"bf.{x}.{z}",
                )
        return v

    mono = _make_bone_floor()
    bounds = mono.region
    apply_material_shader(RegionTile(bounds, mono, bounds), shader, seed=77, block_index=idx)
    expected = _snapshot(mono, bounds)

    placed_ids = {
        mono.get(Vec3(x, 1, z)).id  # type: ignore[union-attr]
        for z in range(1, 7)
        for x in range(1, 11)
        if mono.get(Vec3(x, 1, z)) is not None
    }
    if mix_intensity == 0.0:
        assert placed_ids == {"minecraft:bone_block"}
        assert mono.get(Vec3(10, 1, 3)) == BlockState.of("minecraft:bone_block", axis="z")
        assert mono.get(Vec3(10, 1, 6)) == BlockState.of("minecraft:bone_block", axis="x")
    else:
        assert placed_ids == {"minecraft:bone_block", "minecraft:smooth_quartz", "minecraft:calcite_pillar"}
    # 無軸変化材 smooth_quartz に不正な axis プロパティが付いていないこと
    for z in range(1, 7):
        for x in range(1, 11):
            st = mono.get(Vec3(x, 1, z))
            assert st is not None
            if st.id == "minecraft:smooth_quartz":
                assert st.get("axis") is None

    source = _make_bone_floor()
    thresholds = compute_rule_ratio_thresholds(
        RegionTile(bounds, source, bounds), shader, seed=77, block_index=idx
    )
    merged: dict[Vec3, tuple[BlockState | None, CellAttributes, str | None]] = {}
    for core in _iter_tiles_3d(bounds, 4, 3, 4):
        padded = AABB(
            Vec3.max(core.min - Vec3(halo, halo, halo), bounds.min),
            Vec3.min(core.max + Vec3(halo, halo, halo), bounds.max),
        )
        sub_vol = source.crop(padded)
        apply_material_shader(
            RegionTile(core, sub_vol, bounds),
            shader,
            seed=77,
            ratio_thresholds=thresholds,
            block_index=idx,
        )
        merged.update(_snapshot(sub_vol, core))

    assert merged == expected
