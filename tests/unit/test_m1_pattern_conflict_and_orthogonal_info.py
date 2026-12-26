"""Milestone 1 Issue #54 単体テスト: 異sub_material加工模様減点強化・模様競合補正・直交複雑度と構造/確率情報量分離。"""

from __future__ import annotations

import json
import math
from types import MappingProxyType

import numpy as np
import pytest

from worldforge.blockdata.index import default_block_index
from worldforge.blockdata.texture_metrics import (
    VISUAL_ATTRIBUTES_COMPACT_ENCODING,
    bundled_visual_attributes_path,
    estimate_visual_attributes,
    extract_2d_texture_features,
    load_bundled_face_visual_attributes,
    load_bundled_visual_attributes,
)
from worldforge.ir.palette_resolver import (
    MASONRY_JOINT_TEXTURES,
    PROCESSED_PATTERN_TEXTURES,
    PaletteIntent,
    SlotIntent,
    VisualProfile,
    _build_base_weights,
    compute_directional_accent_adjustment,
    compute_information_scalar,
    compute_mixing_compatibility,
    compute_pattern_conflict_penalty,
    compute_stochastic_information,
    compute_structural_information,
    resolve_material_palette,
    resolve_visual_profile,
    validate_layer_group_mixing,
)
from worldforge.ir.shaders import inspect_shader_mixing, load_building_presets
from worldforge.ir.texturing_types import SurfaceScaleContext


def _dummy_profile(
    *,
    block_id: str = "minecraft:test_a",
    material: str = "stone",
    sub_material: str | None = "stone",
    texture: str = "brick",
    processing_level: float = 0.75,
    pattern_regularity: float = 0.60,
    surface_roughness: float = 0.35,
    pattern_scale: float = 0.50,
    visual_complexity: float = 0.50,
    border_prominence: float = 0.30,
) -> VisualProfile:
    return VisualProfile(
        block_id=block_id,
        material=material,
        sub_material=sub_material,
        texture=texture,
        degradation_kind="none",
        degradation_stage="clean",
        processing_level=processing_level,
        pattern_regularity=pattern_regularity,
        surface_roughness=surface_roughness,
        pattern_scale=pattern_scale,
        directionality_kind="grid",
        directionality_strength=0.5,
        visual_complexity=visual_complexity,
        metallic_gloss=0.1,
        border_prominence=border_prominence,
        side_oklab=(0.55, 0.0, 0.0),
        oxidation_waxed_chain=None,
        theme_affinity=MappingProxyType({}),
    )


# ---------------------------------------------------------------------------
# 1. 加工模様間の異 sub_material ペナルティ強化
# ---------------------------------------------------------------------------


def test_processed_pattern_cross_sub_material_penalties_and_manual_compat() -> None:
    assert PROCESSED_PATTERN_TEXTURES == frozenset({"brick", "tile", "cut", "polished"})
    assert MASONRY_JOINT_TEXTURES == frozenset({"brick", "tile"})

    idx = default_block_index("26.4.1")

    # 加工模様同士かつ少なくとも片方が brick/tile: sub_material 減点 0.185
    r_st = compute_mixing_compatibility("minecraft:stone_bricks", "minecraft:tuff_bricks", idx)
    assert r_st.penalties["sub_material"] == pytest.approx(0.185)
    assert r_st.score >= 0.45
    assert r_st.compatible is True

    r_sp = compute_mixing_compatibility("minecraft:stone_bricks", "minecraft:polished_andesite", idx)
    assert r_sp.penalties["sub_material"] == pytest.approx(0.185)
    assert r_sp.compatible is True

    # 両方が cut/polished: sub_material 減点 0.095 かつ S_mix >= 0.70 維持
    r_ps = compute_mixing_compatibility("minecraft:polished_andesite", "minecraft:smooth_stone", idx)
    assert r_ps.penalties["sub_material"] == pytest.approx(0.095)
    assert r_ps.score >= 0.70
    assert r_ps.compatible is True

    # 自然粗面同士および加工材×自然粗面: 0.035 を維持
    for a, b in (
        ("minecraft:stone", "minecraft:andesite"),
        ("minecraft:stone", "minecraft:tuff"),
        ("minecraft:stone_bricks", "minecraft:andesite"),
        ("minecraft:stone_bricks", "minecraft:cobblestone"),
        ("minecraft:stone_bricks", "minecraft:tuff"),
    ):
        r = compute_mixing_compatibility(a, b, idx)
        assert r.penalties["sub_material"] == pytest.approx(0.035), (a, b, r.penalties)
        assert r.compatible is True


@pytest.mark.parametrize(
    ("short_side", "long_side", "dist"),
    (
        (4.0, 6.0, 10.0),
        (12.0, 16.0, 16.0),
        (24.0, 48.0, 20.0),
        (40.0, 60.0, 32.0),
    ),
)
@pytest.mark.parametrize("weathering", (0.0, 0.3, 0.7))
def test_stone_bricks_auto_palette_excludes_tuff_bricks_and_polished_andesite_all_scales(
    short_side: float,
    long_side: float,
    dist: float,
    weathering: float,
) -> None:
    idx = default_block_index("26.4.1")
    palette = resolve_material_palette(
        PaletteIntent(
            theme="medieval",
            weathering=weathering,
            wall=SlotIntent(
                fixed_block="minecraft:stone_bricks",
                surface_scale=SurfaceScaleContext(short_side, long_side, dist),
            ),
        ),
        index=idx,
    )
    assert "minecraft:tuff_bricks" not in palette.wall.variations
    assert "minecraft:polished_andesite" not in palette.wall.variations
    assert palette.wall.mixing_report.compatible is True


# ---------------------------------------------------------------------------
# 2. 既存 texture x pattern_scale x border_prominence による模様競合補正
# ---------------------------------------------------------------------------


def test_compute_pattern_conflict_penalty_formulas_and_symmetry() -> None:
    p_brick = _dummy_profile(texture="brick", pattern_scale=0.60, border_prominence=0.30)
    p_tile = _dummy_profile(texture="tile", pattern_scale=0.40, border_prominence=0.50)
    p_cut = _dummy_profile(texture="cut", pattern_scale=0.50, border_prominence=0.45)
    p_pol = _dummy_profile(texture="polished", pattern_scale=0.70, border_prominence=0.65)
    p_rough = _dummy_profile(texture="rough", pattern_scale=0.20, border_prominence=0.10)

    # brick x tile: 0.045 + 0.18*d_s + 0.12*d_b
    expected_bt = round(0.045 + 0.18 * 0.20 + 0.12 * 0.20, 6)
    assert compute_pattern_conflict_penalty(p_brick, p_tile) == pytest.approx(expected_bt)
    assert compute_pattern_conflict_penalty(p_tile, p_brick) == pytest.approx(expected_bt)

    # (brick|tile) x (cut|polished): 0.040 + 0.14*b_geom + 0.10*d_s
    b_geom = math.sqrt(0.30 * 0.65)
    expected_bp = round(0.040 + 0.14 * b_geom + 0.10 * 0.10, 6)
    assert compute_pattern_conflict_penalty(p_brick, p_pol) == pytest.approx(expected_bp)
    assert compute_pattern_conflict_penalty(p_pol, p_brick) == pytest.approx(expected_bp)

    # cut x polished: 0.020 + 0.08*d_s + 0.06*d_b
    expected_cp = round(0.020 + 0.08 * 0.20 + 0.06 * 0.20, 6)
    assert compute_pattern_conflict_penalty(p_cut, p_pol) == pytest.approx(expected_cp)
    assert compute_pattern_conflict_penalty(p_pol, p_cut) == pytest.approx(expected_cp)

    # 同模様・非加工模様は 0.0
    assert compute_pattern_conflict_penalty(p_brick, p_brick) == 0.0
    assert compute_pattern_conflict_penalty(p_brick, p_rough) == 0.0
    assert compute_pattern_conflict_penalty(p_rough, p_pol) == 0.0


def test_pattern_conflict_real_pairs_and_deepslate_bricks_first_variation() -> None:
    idx = default_block_index("26.4.1")

    r_ds = compute_mixing_compatibility("minecraft:deepslate_bricks", "minecraft:deepslate_tiles", idx)
    r_ds_rev = compute_mixing_compatibility("minecraft:deepslate_tiles", "minecraft:deepslate_bricks", idx)
    assert r_ds.score == r_ds_rev.score
    assert r_ds.penalties["pattern_conflict"] > 0.0
    assert r_ds.score >= 0.75
    assert r_ds.compatible is True

    r_tuff = compute_mixing_compatibility("minecraft:tuff_bricks", "minecraft:polished_tuff", idx)
    assert r_tuff.penalties["pattern_conflict"] > 0.0
    assert r_tuff.score >= 0.70
    assert r_tuff.compatible is True

    # deepslate_bricks (weathering=0.0) の自動変化材第1候補が cobbled_deepslate になること
    for scale in (SurfaceScaleContext(12.0, 16.0, 16.0), SurfaceScaleContext(24.0, 48.0, 20.0)):
        palette = resolve_material_palette(
            PaletteIntent(
                theme="gothic",
                weathering=0.0,
                wall=SlotIntent(fixed_block="minecraft:deepslate_bricks", surface_scale=scale),
            ),
            index=idx,
        )
        assert len(palette.wall.variations) >= 1
        assert palette.wall.variations[0] == "minecraft:cobbled_deepslate"


# ---------------------------------------------------------------------------
# 3. visual_complexity と surface_roughness の直交導出 & 構造/確率情報量分離
# ---------------------------------------------------------------------------


def test_26_4_1_visual_complexity_orthogonal_to_surface_roughness() -> None:
    _, blocks = load_bundled_visual_attributes("26.4.1")
    measured = [v for v in blocks.values() if v["visualAttributeSource"] == "measured"]
    assert len(measured) >= 1000

    vc = np.array([v["visualComplexity"] for v in measured], dtype=np.float64)
    sr = np.array([v["surfaceRoughness"] for v in measured], dtype=np.float64)
    pearson_r = float(np.corrcoef(vc, sr)[0, 1])
    assert pearson_r <= 0.40, f"Pearson r(visualComplexity, surfaceRoughness) が高すぎます: {pearson_r:.4f}"


def test_synthetic_motif_vs_random_grain_orthogonality_and_estimated_map() -> None:
    # 対称枠＋明確モチーフ（高構造複雑度・低〜中粗さ）
    motif = np.full((16, 16, 4), 255, dtype=np.uint8)
    motif[:, :, :3] = 170
    motif[0, :, :3] = motif[-1, :, :3] = motif[:, 0, :3] = motif[:, -1, :3] = 75
    motif[4:12, 4:12, :3] = 130
    motif[6:10, 6:10, :3] = 205
    f_motif = extract_2d_texture_features(motif)
    assert f_motif is not None

    # 非対称ランダム高周波ノイズ（高粗さ・低構造複雑度）
    rng = np.random.default_rng(12345)
    noise = np.full((16, 16, 4), 255, dtype=np.uint8)
    gray = rng.integers(55, 205, size=(16, 16), dtype=np.uint8)
    noise[:, :, 0] = gray
    noise[:, :, 1] = gray
    noise[:, :, 2] = gray
    f_noise = extract_2d_texture_features(noise)
    assert f_noise is not None

    assert f_noise["surfaceRoughness"] > f_motif["surfaceRoughness"]
    assert f_motif["visualComplexity"] > f_noise["visualComplexity"] + 0.15

    # 単色（振幅 0）は 0.0 で安全
    solid = np.full((16, 16, 4), 255, dtype=np.uint8)
    solid[:, :, :3] = 150
    f_solid = extract_2d_texture_features(solid)
    assert f_solid is not None
    assert f_solid["visualComplexity"] == 0.0

    # estimate_visual_attributes の complexity_map が構造モチーフ優位であること
    est_chiseled = estimate_visual_attributes(
        material="stone", sub_material="stone", texture="chiseled", degradation_kind="none", degradation_stage="clean"
    )
    est_cobbled = estimate_visual_attributes(
        material="stone", sub_material="stone", texture="cobbled", degradation_kind="none", degradation_stage="clean"
    )
    est_matte = estimate_visual_attributes(
        material="concrete", sub_material=None, texture="matte", degradation_kind="none", degradation_stage="clean"
    )
    assert est_chiseled["visualComplexity"] > est_cobbled["visualComplexity"] > est_matte["visualComplexity"]


def test_structural_and_stochastic_information_split_decision_1a() -> None:
    idx = default_block_index("26.4.1")

    p_sb = resolve_visual_profile("minecraft:stone_bricks", idx)
    p_cobble = resolve_visual_profile("minecraft:cobblestone", idx)
    p_wc = resolve_visual_profile("minecraft:white_concrete", idx)
    assert p_sb is not None and p_cobble is not None and p_wc is not None

    # 定義式と後方互換
    assert compute_information_scalar(p_sb) == compute_structural_information(p_sb)
    assert compute_structural_information(p_sb) == pytest.approx(
        round(0.40 * p_sb.visual_complexity + 0.35 * p_sb.pattern_regularity + 0.25 * p_sb.border_prominence, 6)
    )
    assert compute_stochastic_information(p_cobble) == pytest.approx(
        round(p_cobble.surface_roughness * (1.0 - 0.55 * p_cobble.pattern_regularity), 6)
    )
    # 確率的粗さ情報量は cobblestone > stone_bricks > white_concrete
    assert compute_stochastic_information(p_cobble) > compute_stochastic_information(p_sb)
    assert compute_stochastic_information(p_sb) > compute_stochastic_information(p_wc)

    # 決定 1:A: 候補選択 (rest_bonus / salience_penalty) は ΔI_struct のみ参照し、
    # 極端な無地→強粗面突出のみ weight_multiplier で圧縮される
    p_flat = _dummy_profile(
        block_id="minecraft:flat",
        texture="matte",
        pattern_regularity=0.05,
        surface_roughness=0.05,
        visual_complexity=0.10,
        border_prominence=0.05,
    )
    p_rough_same_struct = _dummy_profile(
        block_id="minecraft:rough_same",
        texture="cobbled",
        pattern_regularity=0.05,
        surface_roughness=0.80,
        visual_complexity=0.10,
        border_prominence=0.05,
    )
    adj_stoch = compute_directional_accent_adjustment(p_flat, p_rough_same_struct, idx)
    assert adj_stoch.rest_bonus == 0.0
    assert adj_stoch.salience_penalty == 0.0
    i_stoch_diff = compute_stochastic_information(p_rough_same_struct) - compute_stochastic_information(p_flat)
    assert i_stoch_diff > 0.35
    assert adj_stoch.weight_multiplier == pytest.approx(round(1.0 - 0.15 * (i_stoch_diff - 0.35), 6))

    # P2 不変条件: calcite -> polished_calcite_bricks (mu < 0.70)
    adj_c2pcb = compute_directional_accent_adjustment(
        "minecraft:calcite", "minecraft:polished_calcite_bricks", idx
    )
    assert 0.40 <= adj_c2pcb.weight_multiplier < 0.70

    # P2 不変条件: stone -> (andesite, stone_bricks, cobblestone)
    w_multi = dict(
        _build_base_weights(
            "minecraft:stone",
            ("minecraft:andesite", "minecraft:stone_bricks", "minecraft:cobblestone"),
            0.30,
            index=idx,
        )
    )
    assert w_multi["minecraft:andesite"] > w_multi["minecraft:stone_bricks"] * 2.0
    assert w_multi["minecraft:andesite"] > w_multi["minecraft:cobblestone"] * 2.0


# ---------------------------------------------------------------------------
# 4. 26.4.1 同梱バンドル整合性・全 11 テーマ・全内蔵プリセット警告ゼロ
# ---------------------------------------------------------------------------


def test_bundled_26_4_1_compact_v1_multiface_and_meta_sizes() -> None:
    va_path = bundled_visual_attributes_path("26.4.1")
    raw = json.loads(va_path.read_text(encoding="utf-8"))
    assert raw["encoding"] == VISUAL_ATTRIBUTES_COMPACT_ENCODING
    assert raw["blockCount"] == 1311
    assert raw["measuredCount"] == 1123
    assert raw["estimatedCount"] == 188

    _, faces = load_bundled_face_visual_attributes("26.4.1")
    assert len(faces) == 192

    bundle_dir = va_path.parent / "26.4.1"
    meta = json.loads((bundle_dir / "meta.json").read_text(encoding="utf-8"))
    for fname, expected_size in meta["fileSizes"].items():
        assert (bundle_dir / fname).stat().st_size == expected_size, fname


@pytest.mark.parametrize(
    "theme",
    (
        "medieval",
        "gothic",
        "modern",
        "rustic",
        "classical",
        "industrial",
        "japanese",
        "desert",
        "red_sandstone",
        "organic",
        "coastal",
    ),
)
def test_all_11_themes_resolve_without_mixing_warnings(theme: str) -> None:
    idx = default_block_index("26.4.1")
    palette = resolve_material_palette(PaletteIntent(theme=theme, weathering=0.45), index=idx)
    for slot in (palette.wall, palette.roof, palette.foundation, palette.floor):
        assert slot.mixing_report.compatible is True, (theme, slot.slot, slot.mixing_report.incompatible_pairs)
    assert inspect_shader_mixing(palette.to_material_shader(), block_index=idx) == ()


def test_all_builtin_presets_zero_mixing_warnings() -> None:
    idx = default_block_index("26.4.1")
    for name, preset in load_building_presets().items():
        for rule in preset["shader"]["rules"]:
            blocks = [
                block
                for key in ("base_layers", "damp_layers", "top_layers")
                for block, _ in rule.get(key, ())
            ]
            report = validate_layer_group_mixing(blocks, idx)
            assert report.compatible is True, (name, rule["name"], report.incompatible_pairs)
