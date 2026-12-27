"""Issue #40 単体テスト: 加工度ハードゲート廃止・相関補正 S_mix・スケール適応パレット・木材軸制御/木口ガード。"""

from __future__ import annotations

import json
import math

import pytest

from worldforge.blockdata.generator import build_representative_blockdata_v3
from worldforge.blockdata.index import BlockIndex, default_block_index
from worldforge.ir.palette_resolver import (
    MATERIAL_FREEDOM_PROFILES,
    MAX_LIGHTNESS_DIFF,
    MaterialPaletteResolver,
    PaletteIntent,
    SlotIntent,
    classify_material_freedom_family,
    compute_correlated_finish_penalty,
    compute_effective_scale,
    compute_mixing_compatibility,
    resolve_material_palette,
    resolve_scale_adaptive_budget,
    validate_layer_group_mixing,
)
from worldforge.ir.shaders import (
    MaterialLayerRule,
    MaterialShader,
    apply_material_shader,
    is_opaque_full_cube,
    resolve_oriented_replacement_state,
    shader_required_halo,
)
from worldforge.ir.texturing_types import (
    AttributeTolerance,
    GradientDirectionSpec,
    SurfaceScaleContext,
    TexturingParams,
)
from worldforge.model.block import BlockState
from worldforge.model.vec import AABB, Vec3
from worldforge.storage.spool import RegionTile
from worldforge.storage.volume import CellAttributes, RegionVolume


# ---------------------------------------------------------------------------
# (a) 加工度ハードゲート廃止・相関補正 S_mix・石5種/暗石3種/オーク4種
# ---------------------------------------------------------------------------


def test_correlated_finish_penalty_pure_function_and_discount() -> None:
    res = compute_correlated_finish_penalty(
        processing_diff=0.80,
        roughness_diff=0.50,
        border_diff=0.40,
        regularity_diff=0.60,
        directionality_diff=0.50,
    )
    c_vals = sorted([0.09 * 0.80, 0.14 * 0.50, 0.13 * 0.40, 0.10 * 0.60, 0.13 * 0.50], reverse=True)
    expected_total = (
        c_vals[0]
        + 0.35 * c_vals[1]
        + 0.20 * c_vals[2]
        + 0.10 * c_vals[3]
        + 0.05 * c_vals[4]
    )
    assert res.total == pytest.approx(expected_total, abs=1e-6)
    assert res.raw_sum == pytest.approx(sum(c_vals), abs=1e-6)
    assert res.correlation_discount == pytest.approx(sum(c_vals) - expected_total, abs=1e-6)
    assert res.correlation_discount > 0.0


def test_light_stone_5_dark_stone_3_oak_4_all_pairs_compatible_with_correlation_discount() -> None:
    idx = default_block_index("26.4.1")
    light_stone_5 = (
        "minecraft:stone_bricks",
        "minecraft:stone",
        "minecraft:cobblestone",
        "minecraft:andesite",
        "minecraft:tuff",
    )
    dark_stone_3 = (
        "minecraft:deepslate_bricks",
        "minecraft:cobbled_deepslate",
        "minecraft:deepslate_tiles",
    )
    oak_milled = (
        "minecraft:oak_planks",
        "minecraft:stripped_oak_wood",
        "minecraft:stripped_oak_log",
    )
    oak_bark = (
        "minecraft:oak_log",
        "minecraft:oak_wood",
    )

    for group_name, group in (
        ("light_stone_5", light_stone_5),
        ("dark_stone_3", dark_stone_3),
        ("oak_milled", oak_milled),
    ):
        report = validate_layer_group_mixing(group, idx)
        assert report.compatible is True, f"{group_name} に不適合ペアがあります: {report.incompatible_pairs}"
        assert report.min_score >= 0.50, f"{group_name} の最小スコアが低すぎます: {report.min_score}"
        # 異種ペアでは相関補正割引が正で機能していること
        assert any(p.correlation_discount > 0.0 for p in report.pair_results), (
            f"{group_name} で correlation_discount が機能していません"
        )
    bark_report = validate_layer_group_mixing(oak_bark, idx)
    assert bark_report.compatible is True, f"oak_bark が不適合: {bark_report.incompatible_pairs}"

    # 劣化省略時 (weathering=0.0) のパレット解決では劣化材 (mossy / cracked) を除外すること
    palette = resolve_material_palette(
        PaletteIntent(
            theme="medieval",
            weathering=0.0,
            wall=SlotIntent(
                fixed_block="minecraft:stone_bricks",
                surface_scale=SurfaceScaleContext(short_side=24.0, long_side=48.0),
            ),
        ),
        index=idx,
    )
    assert len(palette.wall.variations) >= 2
    for bid in palette.wall.variations:
        rec = idx.get(bid)
        assert rec is not None and rec.degradation_kind == "none", f"weathering=0 で劣化材が混入: {bid}"
    assert palette.wall.damp_layers == ()
    assert palette.wall.top_layers == ()


def test_axis_wood_directionality_uses_rotated_horizontal_grain() -> None:
    idx = default_block_index("26.4.1")
    # oak_planks (horizontal) x stripped_oak_wood (実測 vertical -> 水平接線軸へ90度回転後は horizontal)
    res = compute_mixing_compatibility("minecraft:oak_planks", "minecraft:stripped_oak_wood", idx)
    assert res.compatible is True
    assert res.penalties["directionality"] == 0.0

    # oak_planks (horizontal) x stripped_oak_log (実測 vertical -> 回転後 horizontal)
    res_log = compute_mixing_compatibility("minecraft:oak_planks", "minecraft:stripped_oak_log", idx)
    assert res_log.compatible is True
    assert res_log.penalties["directionality"] == 0.0

    # 外樹皮同士 (oak_log x oak_wood) は許可
    res_bark = compute_mixing_compatibility("minecraft:oak_log", "minecraft:oak_wood", idx)
    assert res_bark.compatible is True
    assert res_bark.penalties["directionality"] == 0.0


# ---------------------------------------------------------------------------
# (b) 全13樹種の剥皮適合・外樹皮遮断・poplar補完・非木材軸材除外
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("planks", "stripped", "bark", "allow_fantasy"),
    (
        ("oak_planks", "stripped_oak_log", "oak_log", False),
        ("spruce_planks", "stripped_spruce_log", "spruce_log", False),
        ("birch_planks", "stripped_birch_log", "birch_log", False),
        ("jungle_planks", "stripped_jungle_log", "jungle_log", False),
        ("acacia_planks", "stripped_acacia_log", "acacia_log", False),
        ("dark_oak_planks", "stripped_dark_oak_log", "dark_oak_log", False),
        ("mangrove_planks", "stripped_mangrove_log", "mangrove_log", False),
        ("cherry_planks", "stripped_cherry_log", "cherry_log", False),
        ("pale_oak_planks", "stripped_pale_oak_log", "pale_oak_log", False),
        ("crimson_planks", "stripped_crimson_stem", "crimson_stem", True),
        ("warped_planks", "stripped_warped_stem", "warped_stem", True),
        ("bamboo_planks", "stripped_bamboo_block", "bamboo_block", False),
        ("poplar_planks", "stripped_poplar_log", "poplar_log", False),
    ),
)
def test_all_13_wood_species_planks_stripped_pass_and_bark_blocked(
    planks: str,
    stripped: str,
    bark: str,
    allow_fantasy: bool,
) -> None:
    idx = default_block_index("26.4.1")
    res_stripped = compute_mixing_compatibility(
        f"minecraft:{planks}",
        f"minecraft:{stripped}",
        idx,
        allow_fantasy=allow_fantasy,
    )
    assert res_stripped.compatible is True, f"{planks} x {stripped} が通過しませんでした: {res_stripped}"

    res_bark = compute_mixing_compatibility(
        f"minecraft:{planks}",
        f"minecraft:{bark}",
        idx,
        allow_fantasy=allow_fantasy,
    )
    assert res_bark.compatible is False
    assert "wood_bark_mismatch" in res_bark.reasons


def test_wood_species_none_sub_material_poplar_fallback_and_unknown_rejection() -> None:
    base_data = build_representative_blockdata_v3()
    planks_tpl = base_data["blocks"]["minecraft:oak_planks"]
    log_tpl = base_data["blocks"]["minecraft:oak_log"]

    def _clone_wood(tpl: dict, *, sub_mat: str | None, lightness: float) -> dict:
        entry = json.loads(json.dumps(tpl))
        entry["attributes"]["subMaterial"] = sub_mat
        for f in ("up", "down", "north", "south", "west", "east"):
            entry["faces"][f]["median"] = [lightness, 0.015, 0.060]
        return entry

    test_data = {
        **base_data,
        "blocks": {
            "minecraft:poplar_planks": _clone_wood(planks_tpl, sub_mat=None, lightness=0.65),
            "minecraft:poplar_log": _clone_wood(log_tpl, sub_mat=None, lightness=0.60),
            "minecraft:stripped_poplar_log": _clone_wood(log_tpl, sub_mat=None, lightness=0.60),
            "minecraft:stripped_poplar_dark_log": _clone_wood(log_tpl, sub_mat=None, lightness=0.455),
            "minecraft:mystery_alpha": _clone_wood(planks_tpl, sub_mat=None, lightness=0.65),
            "minecraft:mystery_beta_log": _clone_wood(log_tpl, sub_mat=None, lightness=0.455),
        },
        "families": {},
    }
    idx = BlockIndex.from_blockdata_v3(test_data)

    # BlockIndex.from_blockdata_v3 が subMaterial=None の poplar 木材を補完すること
    assert idx.get("minecraft:poplar_planks").sub_material == "poplar"  # type: ignore[union-attr]
    assert idx.get("minecraft:stripped_poplar_log").sub_material == "poplar"  # type: ignore[union-attr]
    assert idx.get("minecraft:mystery_alpha").sub_material is None  # type: ignore[union-attr]

    # poplar_planks x stripped_poplar_log (ΔL=0.05 <= 0.18) -> 通過
    poplar_stripped = compute_mixing_compatibility("minecraft:poplar_planks", "minecraft:stripped_poplar_log", idx)
    assert poplar_stripped.compatible is True, f"poplar 剥皮ペアが遮断されました: {poplar_stripped}"

    # poplar_planks x poplar_log (外樹皮異ドメイン) -> wood_bark_mismatch でハード遮断
    poplar_bark = compute_mixing_compatibility("minecraft:poplar_planks", "minecraft:poplar_log", idx)
    assert poplar_bark.compatible is False
    assert "wood_bark_mismatch" in poplar_bark.reasons

    # WOOD_BARK_LIGHTNESS_ALLOWANCE 廃止: ΔL=0.195 > MAX_LIGHTNESS_DIFF は遮断
    dark_res = compute_mixing_compatibility("minecraft:poplar_planks", "minecraft:stripped_poplar_dark_log", idx)
    assert dark_res.compatible is False
    assert "lightness_mismatch" in dark_res.reasons
    assert 0.195 > MAX_LIGHTNESS_DIFF

    mystery_res = compute_mixing_compatibility("minecraft:mystery_alpha", "minecraft:mystery_beta_log", idx)
    assert mystery_res.compatible is False
    assert "wood_bark_mismatch" in mystery_res.reasons
    assert "lightness_mismatch" in mystery_res.reasons


def test_candidate_filter_blocks_non_wood_axis_pillars_chiseled_and_functional() -> None:
    idx = default_block_index("26.4.1")
    for fixed_wall in ("minecraft:stone_bricks", "minecraft:deepslate_bricks", "minecraft:oak_planks"):
        palette = resolve_material_palette(
            PaletteIntent(
                theme="medieval",
                weathering=0.0,
                wall=SlotIntent(
                    fixed_block=fixed_wall,
                    surface_scale=SurfaceScaleContext(short_side=24.0, long_side=48.0),
                ),
            ),
            index=idx,
        )
        for bid in palette.wall.variations:
            path = bid.partition(":")[2]
            rec = idx.get(bid)
            assert rec is not None
            assert "chiseled" not in path
            assert not path.endswith("_pillar")
            if "axis" in rec.default_properties:
                if fixed_wall == "minecraft:oak_planks":
                    assert rec.material == "wood" and rec.sub_material == "oak"
                elif fixed_wall == "minecraft:deepslate_bricks":
                    assert rec.material == "stone" and rec.sub_material == "deepslate"
                else:
                    pytest.fail(f"想定外の axis 変化材が選出されました: {fixed_wall} -> {bid}")


# ---------------------------------------------------------------------------
# (c) 実効スケール・7材質系統自由度・多様性/許容差自動算出・優先順位
# ---------------------------------------------------------------------------


def test_effective_scale_and_adaptive_budget_for_representative_surfaces() -> None:
    light_stone = MATERIAL_FREEDOM_PROFILES["light_stone"]

    s_6x4, k_6x4, tol_6x4 = resolve_scale_adaptive_budget(SurfaceScaleContext(4.0, 6.0, 16.0), light_stone)
    s_100x2, k_100x2, tol_100x2 = resolve_scale_adaptive_budget(SurfaceScaleContext(2.0, 100.0, 16.0), light_stone)
    s_20x10, k_20x10, tol_20x10 = resolve_scale_adaptive_budget(SurfaceScaleContext(10.0, 20.0, 16.0), light_stone)
    s_48x24, k_48x24, tol_48x24 = resolve_scale_adaptive_budget(SurfaceScaleContext(24.0, 48.0, 16.0), light_stone)

    # 同面積 (200) でも細長い 100x2 は 20x10 より大幅に小さい実効スケール・多様性・許容差になる
    assert s_6x4 < s_100x2 < s_20x10 < s_48x24
    assert k_100x2 < k_20x10 <= k_48x24 <= 5
    assert tol_100x2.scalar < tol_20x10.scalar < tol_48x24.scalar
    assert k_48x24 == 5
    assert k_100x2 == 2
    assert k_20x10 == 4

    # 視認距離による変化（近景 < 標準 < 遠景）
    s_near = compute_effective_scale(SurfaceScaleContext(10.0, 20.0, viewing_distance=4.0))
    s_mid = compute_effective_scale(SurfaceScaleContext(10.0, 20.0, viewing_distance=16.0))
    s_far = compute_effective_scale(SurfaceScaleContext(10.0, 20.0, viewing_distance=48.0))
    assert s_near < s_mid < s_far

    # AttributeTolerance は max_processing_diff を持たないこと & 導出式一致
    assert not hasattr(tol_20x10, "max_processing_diff")
    tau = tol_20x10.scalar
    assert tol_20x10.max_lightness_diff == pytest.approx(0.10 + 0.12 * tau, abs=1e-5)
    assert tol_20x10.max_chroma_diff == pytest.approx(0.020 + 0.022 * tau, abs=1e-5)
    assert tol_20x10.min_mixing_score == pytest.approx(0.78 - 0.38 * tau, abs=1e-5)


@pytest.mark.parametrize(
    ("block_id", "expected_family", "expected_freedom", "expected_max_k"),
    (
        ("minecraft:stone_bricks", "light_stone", 1.00, 5),
        ("minecraft:deepslate_bricks", "dark_stone", 0.82, 4),
        ("minecraft:oak_planks", "wood", 0.75, 4),
        ("minecraft:sandstone", "sandstone", 0.68, 3),
        ("minecraft:bricks", "brick", 0.62, 3),
        ("minecraft:white_concrete", "plaster_concrete", 0.35, 2),
        ("minecraft:iron_block", "metal_glass", 0.15, 1),
    ),
)
def test_seven_material_freedom_families(
    block_id: str,
    expected_family: str,
    expected_freedom: float,
    expected_max_k: int,
) -> None:
    idx = default_block_index("26.4.1")
    prof = classify_material_freedom_family(block_id, idx)
    assert prof.family == expected_family
    assert prof.freedom == pytest.approx(expected_freedom)
    assert prof.max_diversity == expected_max_k
    _, k_large, _ = resolve_scale_adaptive_budget(SurfaceScaleContext(40.0, 80.0, 16.0), prof)
    assert 1 <= k_large <= expected_max_k


def test_palette_variation_count_priority_and_texturing_params_roundtrip() -> None:
    idx = default_block_index("26.4.1")
    large_scale = SurfaceScaleContext(24.0, 48.0, 16.0)

    # (4) レガシー既定値: max_variations=None, surface_scale=None -> 最大 2 変化材（主材込み3種）
    p_legacy = resolve_material_palette(
        PaletteIntent(theme="medieval", weathering=0.0, wall=SlotIntent(fixed_block="minecraft:stone_bricks")),
        index=idx,
    )
    assert len(p_legacy.wall.variations) <= 2

    # (3) surface_scale 指定時: K_auto - 1（48x24 light_stone は K_auto=5 -> 最大4変化材）
    p_scale = resolve_material_palette(
        PaletteIntent(
            theme="medieval",
            weathering=0.0,
            wall=SlotIntent(fixed_block="minecraft:stone_bricks", surface_scale=large_scale),
        ),
        index=idx,
    )
    assert len(p_scale.wall.variations) >= 3

    # (2) 明示 max_variations は surface_scale より優先される
    p_maxv = resolve_material_palette(
        PaletteIntent(
            theme="medieval",
            weathering=0.0,
            max_variations=1,
            wall=SlotIntent(fixed_block="minecraft:stone_bricks", surface_scale=large_scale),
        ),
        index=idx,
    )
    assert len(p_maxv.wall.variations) == 1

    # (1) 明示 texturing.material_diversity は max_variations より優先される
    p_div = resolve_material_palette(
        PaletteIntent(
            theme="medieval",
            weathering=0.0,
            max_variations=1,
            wall=SlotIntent(
                fixed_block="minecraft:stone_bricks",
                surface_scale=large_scale,
                texturing=TexturingParams(material_diversity=4),
            ),
        ),
        index=idx,
    )
    assert len(p_div.wall.variations) == 3

    # snake_case / camelCase ラウンドトリップ
    parsed = TexturingParams.from_dict(
        {
            "mixIntensity": 0.35,
            "cluster_strength": 0.8,
            "clusterSize": 9.0,
            "gradient_strength": 0.4,
            "gradientLength": 7.0,
            "gradientDirection": {"kind": "ground_distance", "invert": True},
            "gradient_wave_strength": 0.25,
            "gradientWaveLength": 10.0,
            "materialDiversity": 4,
            "attributeTolerance": 0.65,
        }
    )
    assert parsed.mix_intensity == pytest.approx(0.35)
    assert parsed.gradient_direction == GradientDirectionSpec(kind="ground_distance", invert=True)
    assert parsed.material_diversity == 4
    tol = parsed.resolved_tolerance()
    assert tol is not None and tol.scalar == pytest.approx(0.65)
    re_parsed = TexturingParams.from_dict(parsed.to_dict())
    assert re_parsed == parsed


# ---------------------------------------------------------------------------
# (d) 木材水平接線軸付与・木口露出ガード・構造軸保護・タイル境界ビット完全一致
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
        Vec3(x, y, z): (vol.get(Vec3(x, y, z)), vol.attributes(Vec3(x, y, z)), vol.source_id_at(Vec3(x, y, z)))
        for y in range(region.min.y, region.max.y + 1)
        for z in range(region.min.z, region.max.z + 1)
        for x in range(region.min.x, region.max.x + 1)
    }


def test_wood_axis_orientation_and_end_grain_guard_at_corners_openings_and_glass() -> None:
    idx = default_block_index("26.4.1")
    # 1. 壁面 (north/south -> axis=x, east/west -> axis=z) & 床 (水平長辺軸、axis=y 禁止)
    bounds = AABB(Vec3(0, 0, 0), Vec3(11, 5, 7))
    vol = RegionVolume(bounds)
    # 南壁 (z=2, x=1..10, y=1..4): x=5,y=2 にガラス、x=6,y=2 に空気開口を配置
    for y in range(1, 5):
        for x in range(1, 11):
            vol.set(
                Vec3(x, y, 2),
                BlockState.of("minecraft:oak_planks"),
                CellAttributes(role="wall", face="south"),
                source_id=f"sw.{x}.{y}",
            )
    vol.set(Vec3(5, 2, 2), BlockState.of("minecraft:glass"), CellAttributes(role="window"), source_id="win.glass")
    vol.set(Vec3(6, 2, 2), BlockState.of("minecraft:air"), CellAttributes(role="opening"), source_id="win.air")
    # 東壁 (x=10, z=3..6, y=1..4)
    for y in range(1, 5):
        for z in range(3, 7):
            vol.set(
                Vec3(10, y, z),
                BlockState.of("minecraft:oak_planks"),
                CellAttributes(role="wall", face="east"),
                source_id=f"ew.{z}.{y}",
            )
    # 構造柱 (既に axis=y を持つ oak_log) -> 保護されること
    vol.set(
        Vec3(0, 1, 2),
        BlockState.parse("minecraft:oak_log[axis=y]"),
        CellAttributes(role="pillar"),
        source_id="pillar.0",
    )
    # 床 (y=0, x=1..10, z=3..6)
    for z in range(3, 7):
        for x in range(1, 11):
            vol.set(
                Vec3(x, 0, z),
                BlockState.of("minecraft:oak_planks"),
                CellAttributes(role="floor", face="up"),
                source_id=f"fl.{x}.{z}",
            )

    # stripped_oak_log + stripped_oak_wood を含む木材シェーダ
    shader = MaterialShader(
        name="oak_axis_guard_test",
        wavelength=8.0,
        rules=(
            MaterialLayerRule(
                name="oak_wall_and_floor",
                target_blocks=("minecraft:oak_planks",),
                base_layers=(
                    ("minecraft:stripped_oak_log", 0.70),
                    ("minecraft:stripped_oak_wood", 0.30),
                ),
            ),
            MaterialLayerRule(
                name="pillar_no_replace",
                target_blocks=("minecraft:oak_log",),
                base_layers=(("minecraft:oak_planks", 1.0),),
                match_family_shapes=False,
            ),
        ),
    )

    assert shader_required_halo(shader) >= 1
    assert not is_opaque_full_cube(BlockState.of("minecraft:glass"), block_index=idx)
    assert not is_opaque_full_cube(BlockState.of("minecraft:oak_stairs"), block_index=idx)
    assert is_opaque_full_cube(BlockState.of("minecraft:oak_planks"), block_index=idx)

    apply_material_shader(vol, shader, seed=42, ground_height=0, block_index=idx)

    # 構造柱は axis=y のまま無軸 oak_planks へ誤置換されない
    assert vol.get(Vec3(0, 1, 2)) == BlockState.parse("minecraft:oak_log[axis=y]")

    # 南壁: 全て axis=x、かつ角 (x=1, x=10)・ガラス隣接 (x=4,y=2)・空気開口隣接 (x=7,y=2) は
    # stripped_oak_log の木口が露出するため 6 面同質材 stripped_oak_wood[axis=x] へ自動切替されること
    for y in range(1, 5):
        for x in range(1, 11):
            if (x, y) in ((5, 2), (6, 2)):
                continue
            st = vol.get(Vec3(x, y, 2))
            assert st is not None
            assert st.get("axis") == "x", f"南壁 ({x},{y}) が axis=x ではありません: {st.to_string()}"
    for guarded_pos in (Vec3(1, 2, 2), Vec3(10, 2, 2), Vec3(4, 2, 2), Vec3(7, 2, 2)):
        st = vol.get(guarded_pos)
        assert st is not None
        assert st.id == "minecraft:stripped_oak_wood", f"木口露出ガード未発動: {guarded_pos} -> {st.to_string()}"
        assert st.get("axis") == "x"

    # 東壁: 全て axis=z、かつ角 (z=6) は木口非露出
    for y in range(1, 5):
        for z in range(3, 7):
            st = vol.get(Vec3(10, y, z))
            assert st is not None
            assert st.get("axis") == "z", f"東壁 ({z},{y}) が axis=z ではありません: {st.to_string()}"
    assert vol.get(Vec3(10, 2, 6)).id == "minecraft:stripped_oak_wood"  # type: ignore[union-attr]

    # 床: 水平長辺軸 (bounds x=12 >= z=8 -> axis=x)、axis=y は絶対に付与されない
    for z in range(3, 7):
        for x in range(1, 11):
            st = vol.get(Vec3(x, 0, z))
            assert st is not None
            assert st.get("axis") == "x"


def test_end_grain_guard_direct_derivation_and_fallback_when_six_sided_absent() -> None:
    idx = default_block_index("26.4.1")
    bounds = AABB(Vec3(0, 0, 0), Vec3(5, 3, 3))
    vol = RegionVolume(bounds)
    # x=1..4 の壁（x=1, x=4 は空気隣接で木口露出、x=2, x=3 は両端が不透過フルブロック）
    for x in range(1, 5):
        vol.set(
            Vec3(x, 1, 1),
            BlockState.of("minecraft:oak_planks"),
            CellAttributes(role="wall", face="south"),
        )
    # 1. 完全版 BlockIndex ではルールに 6 面同質材が無くても直接導出で stripped_oak_wood[axis=x] へ昇格
    shader = MaterialShader(
        name="log_only_rule",
        wavelength=8.0,
        rules=(
            MaterialLayerRule(
                name="log_only",
                target_blocks=("minecraft:oak_planks",),
                base_layers=(("minecraft:stripped_oak_log", 1.0),),
            ),
        ),
    )
    apply_material_shader(vol, shader, seed=7, ground_height=0, block_index=idx)

    assert vol.get(Vec3(1, 1, 1)) == BlockState.parse("minecraft:stripped_oak_wood[axis=x]")
    assert vol.get(Vec3(4, 1, 1)) == BlockState.parse("minecraft:stripped_oak_wood[axis=x]")
    assert vol.get(Vec3(2, 1, 1)) == BlockState.parse("minecraft:stripped_oak_log[axis=x]")
    assert vol.get(Vec3(3, 1, 1)) == BlockState.parse("minecraft:stripped_oak_log[axis=x]")

    # 2. 6 面同質材不在の竹ブロック (stripped_bamboo_block) はハード禁止を撤廃し最適水平軸で設置すること
    vol_bamboo = RegionVolume(bounds)
    for x in range(1, 5):
        vol_bamboo.set(
            Vec3(x, 1, 1),
            BlockState.of("minecraft:bamboo_planks"),
            CellAttributes(role="wall", face="south"),
        )
    shader_bamboo = MaterialShader(
        name="bamboo_only_rule",
        wavelength=8.0,
        rules=(
            MaterialLayerRule(
                name="bamboo_only",
                target_blocks=("minecraft:bamboo_planks",),
                base_layers=(("minecraft:stripped_bamboo_block", 1.0),),
            ),
        ),
    )
    apply_material_shader(vol_bamboo, shader_bamboo, seed=7, ground_height=0, block_index=idx)
    for x in range(1, 5):
        assert vol_bamboo.get(Vec3(x, 1, 1)) == BlockState.parse("minecraft:stripped_bamboo_block[axis=x]")

    # 3. 制限 BlockIndex（stripped_oak_wood 不在・異剥皮 oak_wood のみ存在）では異剥皮へ不正昇格せず最適水平軸で設置
    restricted_recs = tuple(
        r
        for r in (idx.get("minecraft:oak_planks"), idx.get("minecraft:stripped_oak_log"), idx.get("minecraft:oak_wood"))
        if r is not None
    )
    restricted_idx = BlockIndex(idx.version, restricted_recs)
    vol_res = RegionVolume(bounds)
    for x in range(1, 5):
        vol_res.set(
            Vec3(x, 1, 1),
            BlockState.of("minecraft:oak_planks"),
            CellAttributes(role="wall", face="south"),
        )
    shader_cross = MaterialShader(
        name="cross_strip_guard",
        wavelength=8.0,
        rules=(
            MaterialLayerRule(
                name="cross_strip",
                target_blocks=("minecraft:oak_planks",),
                base_layers=(
                    ("minecraft:stripped_oak_log", 0.99),
                    ("minecraft:oak_wood", 0.01),
                ),
            ),
        ),
    )
    apply_material_shader(vol_res, shader_cross, seed=7, ground_height=0, block_index=restricted_idx)
    for x in (1, 4):
        st_edge = vol_res.get(Vec3(x, 1, 1))
        assert st_edge == BlockState.parse("minecraft:stripped_oak_log[axis=x]")
        assert st_edge.id != "minecraft:oak_wood"


def test_wood_axis_shader_tiled_matches_monolithic_bit_exact() -> None:
    idx = default_block_index("26.4.1")
    shader = MaterialShader(
        name="wood_tiled_parity",
        wavelength=9.0,
        rules=(
            MaterialLayerRule(
                name="oak_mix",
                target_blocks=("minecraft:oak_planks",),
                base_layers=(
                    ("minecraft:oak_planks", 0.35),
                    ("minecraft:stripped_oak_log", 0.35),
                    ("minecraft:stripped_oak_wood", 0.30),
                ),
            ),
        ),
    )
    halo = shader_required_halo(shader)
    assert halo >= 1

    def _make_wood_scene() -> RegionVolume:
        bounds = AABB(Vec3(0, 0, 0), Vec3(15, 7, 9))
        v = RegionVolume(bounds)
        for y in range(1, 6):
            for x in range(2, 14):
                v.set(Vec3(x, y, 2), BlockState.of("minecraft:oak_planks"), CellAttributes(role="wall"), source_id=f"w.{x}.{y}")
            for z in range(2, 8):
                v.set(Vec3(13, y, z), BlockState.of("minecraft:oak_planks"), CellAttributes(role="wall"), source_id=f"e.{z}.{y}")
        v.set(Vec3(7, 3, 2), BlockState.of("minecraft:glass_pane"), CellAttributes(role="window"), source_id="win.1")
        v.set(Vec3(8, 3, 2), BlockState.of("minecraft:oak_stairs"), CellAttributes(role="trim"), source_id="trim.1")
        return v

    mono = _make_wood_scene()
    bounds = mono.region
    apply_material_shader(RegionTile(bounds, mono, bounds), shader, seed=2026, ground_height=0, block_index=idx)
    expected = _snapshot(mono, bounds)

    source = _make_wood_scene()
    merged: dict[Vec3, tuple[BlockState | None, CellAttributes, str | None]] = {}
    for core in _iter_tiles_3d(bounds, 5, 4, 4):
        padded = AABB(
            Vec3.max(core.min - Vec3(halo, halo, halo), bounds.min),
            Vec3.min(core.max + Vec3(halo, halo, halo), bounds.max),
        )
        sub_vol = source.crop(padded)
        apply_material_shader(RegionTile(core, sub_vol, bounds), shader, seed=2026, ground_height=0, block_index=idx)
        merged.update(_snapshot(sub_vol, core))

    assert merged == expected


def test_end_grain_guard_treats_non_full_cube_blocks_as_exposed() -> None:
    from worldforge.blockdata.store import load_full_blockdata_v3

    idx = default_block_index("26.4.1")
    raw_bd = load_full_blockdata_v3("26.4.1")

    for non_full in ("minecraft:candle", "minecraft:oak_shelf", "minecraft:anvil"):
        st = BlockState.of(non_full)
        assert not is_opaque_full_cube(st, block_index=idx), f"{non_full} を不透過フルキューブと誤判定 (index)"
        assert not is_opaque_full_cube(st, block_data=raw_bd), f"{non_full} を不透過フルキューブと誤判定 (block_data)"

    assert is_opaque_full_cube(BlockState.of("minecraft:oak_planks"), block_index=idx)
    assert is_opaque_full_cube(BlockState.of("minecraft:oak_planks"), block_data=raw_bd)

    # candle / oak_shelf / anvil に隣接する壁セルで stripped_oak_log が木口露出ガードにより
    # stripped_oak_wood[axis=x] へフォールバックすること（6面同質材無しルールでは元ブロック維持）
    for neighbor_id in ("minecraft:candle", "minecraft:oak_shelf", "minecraft:anvil"):
        bounds = AABB(Vec3(0, 0, 0), Vec3(4, 2, 2))
        vol = RegionVolume(bounds)
        vol.set(Vec3(1, 1, 1), BlockState.of("minecraft:oak_planks"), CellAttributes(role="wall", face="south"))
        vol.set(Vec3(2, 1, 1), BlockState.of("minecraft:oak_planks"), CellAttributes(role="wall", face="south"))
        vol.set(Vec3(3, 1, 1), BlockState.of(neighbor_id), CellAttributes(role="decor"))

        shader_with_wood = MaterialShader(
            name="non_full_cube_guard",
            wavelength=8.0,
            rules=(
                MaterialLayerRule(
                    name="oak_mix",
                    target_blocks=("minecraft:oak_planks",),
                    base_layers=(
                        ("minecraft:stripped_oak_log", 0.99),
                        ("minecraft:stripped_oak_wood", 0.01),
                    ),
                ),
            ),
        )
        apply_material_shader(vol, shader_with_wood, seed=5, ground_height=0, block_index=idx)
        assert vol.get(Vec3(2, 1, 1)) == BlockState.parse("minecraft:stripped_oak_wood[axis=x]"), (
            f"{neighbor_id} 隣接で木口露出ガードが発動しませんでした: {vol.get(Vec3(2, 1, 1))}"
        )

        # 完全版 Index ではルールに 6 面同質材が無くても直接導出で stripped_oak_wood[axis=x] へ昇格すること
        vol2 = RegionVolume(bounds)
        vol2.set(Vec3(1, 1, 1), BlockState.of("minecraft:oak_planks"), CellAttributes(role="wall", face="south"))
        vol2.set(Vec3(2, 1, 1), BlockState.of("minecraft:oak_planks"), CellAttributes(role="wall", face="south"))
        vol2.set(Vec3(3, 1, 1), BlockState.of(neighbor_id), CellAttributes(role="decor"))
        shader_log_only = MaterialShader(
            name="non_full_cube_guard_log_only",
            wavelength=8.0,
            rules=(
                MaterialLayerRule(
                    name="log_only",
                    target_blocks=("minecraft:oak_planks",),
                    base_layers=(("minecraft:stripped_oak_log", 1.0),),
                ),
            ),
        )
        apply_material_shader(vol2, shader_log_only, seed=5, ground_height=0, block_index=idx)
        assert vol2.get(Vec3(2, 1, 1)) == BlockState.parse("minecraft:stripped_oak_wood[axis=x]")


def test_non_wood_axis_blocks_are_not_auto_oriented_horizontally() -> None:
    idx = default_block_index("26.4.1")
    for non_wood_axis in ("minecraft:deepslate", "minecraft:quartz_pillar"):
        bounds = AABB(Vec3(0, 0, 0), Vec3(5, 3, 3))
        vol = RegionVolume(bounds)
        for x in range(1, 5):
            vol.set(
                Vec3(x, 1, 1),
                BlockState.of("minecraft:stone_bricks"),
                CellAttributes(role="wall", face="south"),
            )
        shader = MaterialShader(
            name="non_wood_axis_test",
            wavelength=8.0,
            rules=(
                MaterialLayerRule(
                    name="replace_with_non_wood_axis",
                    target_blocks=("minecraft:stone_bricks",),
                    base_layers=((non_wood_axis, 1.0),),
                ),
            ),
        )
        apply_material_shader(vol, shader, seed=1, ground_height=0, block_index=idx)
        for x in range(1, 5):
            st = vol.get(Vec3(x, 1, 1))
            assert st == BlockState.of(non_wood_axis), (
                f"非木材軸ブロック {non_wood_axis} に水平軸が誤付与されました: {st.to_string()}"  # type: ignore[union-attr]
            )


def test_structural_pillar_beam_trim_with_omitted_axis_is_protected() -> None:
    idx = default_block_index("26.4.1")
    bounds = AABB(Vec3(0, 0, 0), Vec3(5, 3, 3))
    vol = RegionVolume(bounds)
    # axis 省略の oak_log を pillar / beam / trim ロールに配置
    vol.set(Vec3(1, 1, 1), BlockState("minecraft:oak_log", ()), CellAttributes(role="pillar", face="south"))
    vol.set(Vec3(2, 1, 1), BlockState("minecraft:oak_log", ()), CellAttributes(role="beam", face="south"))
    vol.set(Vec3(3, 1, 1), BlockState("minecraft:oak_log", ()), CellAttributes(role="trim", face="south"))

    # 1. 無軸 oak_planks への置換ルールで構造軸材が破壊されないこと
    shader_unaxis = MaterialShader(
        name="protect_omitted_axis_from_planks",
        wavelength=8.0,
        rules=(
            MaterialLayerRule(
                name="log_to_planks",
                target_blocks=("minecraft:oak_log",),
                base_layers=(("minecraft:oak_planks", 1.0),),
                match_family_shapes=False,
            ),
        ),
    )
    apply_material_shader(vol, shader_unaxis, seed=3, ground_height=0, block_index=idx)
    for x in (1, 2, 3):
        assert vol.get(Vec3(x, 1, 1)) == BlockState("minecraft:oak_log", ())

    # 2. 軸付き木材への置換ルールでも壁面水平化 (axis=x) されず元の省略軸を保持すること
    shader_axis = MaterialShader(
        name="protect_omitted_axis_from_horizontal",
        wavelength=8.0,
        rules=(
            MaterialLayerRule(
                name="log_to_stripped",
                target_blocks=("minecraft:oak_log",),
                base_layers=(("minecraft:stripped_oak_log", 1.0),),
                match_family_shapes=False,
            ),
        ),
    )
    apply_material_shader(vol, shader_axis, seed=3, ground_height=0, block_index=idx)
    for x in (1, 2, 3):
        st = vol.get(Vec3(x, 1, 1))
        assert st is not None
        assert st.id == "minecraft:stripped_oak_log"
        assert st.properties == (), f"構造ロールセルが壁面水平化されました: {st.to_string()}"
