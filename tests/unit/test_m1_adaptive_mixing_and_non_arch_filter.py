"""Milestone 1 Issue #58 単体テスト: 非建築ブロック2層除外・適応混合率・高ΔLクラスタ抑制・明示比率警告。"""

from __future__ import annotations

from dataclasses import replace
import json

import pytest

import worldforge.ir as wf_ir
from worldforge.blockdata.generator import build_representative_blockdata_v3
from worldforge.blockdata.index import (
    BlockIndex,
    BlockSelectionQuery,
    HardConstraints,
    SoftConstraints,
    default_block_index,
)
from worldforge.ir.palette_resolver import (
    FAMILY_MAX_AUTO_MIX_INTENSITY,
    PaletteIntent,
    SlotIntent,
    _build_base_weights,
    _compute_auto_cluster_strength_cap,
    compute_mixing_compatibility,
    is_non_architectural_mixing_block,
    is_non_architectural_palette_candidate,
    resolve_material_palette,
    validate_layer_group_mixing,
)
from worldforge.ir.shaders import (
    CopperOxidationRule,
    MaterialLayerRule,
    MaterialShader,
    apply_material_shader,
    inspect_shader_mixing,
)
from worldforge.ir.texturing_types import SurfaceScaleContext, TexturingParams
from worldforge.model.block import BlockState
from worldforge.model.vec import AABB, Vec3
from worldforge.storage.volume import CellAttributes, RegionVolume


def _make_synthetic_stone_index(
    lightnesses: dict[str, float],
    *,
    material: str = "stone",
    sub_material: str | None = None,
) -> BlockIndex:
    """指定 OKLab 明度を持つ合成フルブロックのみのテスト用 BlockIndex を構築する。"""
    base_data = build_representative_blockdata_v3()
    template = base_data["blocks"]["minecraft:stone"]
    blocks: dict[str, dict] = {}
    for bid, lightness in lightnesses.items():
        entry = json.loads(json.dumps(template))
        entry["material"] = material
        if sub_material is not None:
            entry["subMaterial"] = sub_material
        else:
            entry.pop("subMaterial", None)
        entry["attributes"]["processingLevel"] = 0.50
        entry["attributes"]["surfaceRoughness"] = 0.25
        entry["attributes"]["patternRegularity"] = 0.40
        entry["attributes"]["borderProminence"] = 0.10
        entry["attributes"]["visualComplexity"] = 0.25
        for f in ("up", "down", "north", "south", "west", "east"):
            entry["faces"][f]["median"] = [lightness, 0.0, 0.0]
        blocks[bid] = entry
    return BlockIndex.from_blockdata_v3({**base_data, "blocks": blocks, "families": {}})


def _make_wall(width: int, height: int, *, block_id: str) -> RegionVolume:
    vol = RegionVolume(AABB(Vec3(0, 0, 0), Vec3(width - 1, height - 1, 2)))
    st = BlockState.of(block_id)
    for y in range(height):
        for x in range(width):
            vol.set(
                Vec3(x, y, 1),
                st,
                CellAttributes(role="wall", face="south"),
                source_id=f"w.{x}.{y}",
            )
    return vol


# ---------------------------------------------------------------------------
# 1. 2層分離による非建築ブロック除外
# ---------------------------------------------------------------------------


def test_public_exports_present_in_worldforge_ir() -> None:
    assert wf_ir.FAMILY_MAX_AUTO_MIX_INTENSITY is FAMILY_MAX_AUTO_MIX_INTENSITY
    assert wf_ir.is_non_architectural_mixing_block is is_non_architectural_mixing_block
    assert wf_ir.is_non_architectural_palette_candidate is is_non_architectural_palette_candidate


def test_layer1_non_architectural_mixing_block_covers_all_categories() -> None:
    idx = default_block_index("26.4.1")
    ore_blocks = [r.block_id for r in idx._records if r.material == "ore"]
    assert len(ore_blocks) >= 20

    concrete_powders = [
        r.block_id for r in idx._records if r.sub_material == "concrete_powder"
    ]
    assert len(concrete_powders) == 16

    glazed = [
        r.block_id for r in idx._records if r.sub_material == "glazed_terracotta"
    ]
    assert len(glazed) == 16

    coral_blocks = [
        r.block_id for r in idx._records if r.block_id.endswith("_coral_block")
    ]
    assert len(coral_blocks) >= 10

    explicit_targets = (
        "minecraft:reinforced_deepslate",
        "minecraft:gilded_blackstone",
        "minecraft:sponge",
        "minecraft:wet_sponge",
        "minecraft:melon",
        "minecraft:pumpkin",
        "minecraft:carved_pumpkin",
        "minecraft:jack_o_lantern",
        "minecraft:hay_block",
        "minecraft:honeycomb_block",
        "minecraft:resin_block",
        "minecraft:dried_kelp_block",
        "minecraft:brown_mushroom_block",
        "minecraft:red_mushroom_block",
        "minecraft:mushroom_stem",
        "minecraft:nether_wart_block",
        "minecraft:warped_wart_block",
        "minecraft:bedrock",
        "minecraft:spawner",
        "minecraft:budding_amethyst",
        "minecraft:amethyst_block",
        "minecraft:coal_block",
        "minecraft:diamond_block",
        "minecraft:emerald_block",
        "minecraft:lapis_block",
        "minecraft:redstone_block",
        "minecraft:glowstone",
        "minecraft:shroomlight",
        "minecraft:sea_lantern",
        "minecraft:ochre_froglight",
        "minecraft:pearlescent_froglight",
        "minecraft:verdant_froglight",
        "minecraft:sculk",
        "minecraft:sculk_catalyst",
        "minecraft:potent_sulfur",
    )

    all_layer1 = [*ore_blocks, *concrete_powders, *glazed, *coral_blocks, *explicit_targets]
    for bid in all_layer1:
        assert is_non_architectural_mixing_block(bid), f"Layer 1 除外漏れ: {bid}"
        rec = idx.get(bid)
        if rec is not None:
            assert is_non_architectural_palette_candidate(rec), f"Layer 2 包含漏れ: {bid}"

    # compute_mixing_compatibility は既定設定 (allow_fantasy=False) のまま
    # gilded_blackstone・glowstone を含む Layer 1 対象を reasons=("non_architectural_block",) で遮断する
    for bid in (
        "minecraft:iron_ore",
        "minecraft:deepslate_diamond_ore",
        "minecraft:gilded_blackstone",
        "minecraft:white_concrete_powder",
        "minecraft:sponge",
        "minecraft:tube_coral_block",
        "minecraft:dead_tube_coral_block",
        "minecraft:glowstone",
        "minecraft:sculk",
        "minecraft:potent_sulfur",
    ):
        res = compute_mixing_compatibility("minecraft:stone", bid, idx)
        assert not res.compatible
        assert res.score == 0.0
        assert res.reasons == ("non_architectural_block",), (bid, res.reasons)


def test_layer2_non_architectural_palette_candidate_and_2641_preservations() -> None:
    idx = default_block_index("26.4.1")

    layer2_excluded = (
        "minecraft:dirt",
        "minecraft:coarse_dirt",
        "minecraft:grass_block",
        "minecraft:gravel",
        "minecraft:clay",
        "minecraft:mud",
        "minecraft:sand",
        "minecraft:red_sand",
        "minecraft:ice",
        "minecraft:frosted_ice",
        "minecraft:blue_ice",
        "minecraft:packed_ice",
        "minecraft:snow",
        "minecraft:snow_block",
        "minecraft:powder_snow",
        "minecraft:ice_crystal",
        "minecraft:moss_block",
        "minecraft:pale_moss_block",
        "minecraft:mangrove_roots",
        "minecraft:white_wool",
        "minecraft:red_wool",
        "minecraft:obsidian",
        "minecraft:crying_obsidian",
        "minecraft:netherrack",
        "minecraft:gold_block",
        "minecraft:netherite_block",
    )
    for bid in layer2_excluded:
        rec = idx.get(bid)
        assert rec is not None, f"26.4.1 index に存在しません: {bid}"
        assert is_non_architectural_palette_candidate(rec), f"Layer 2 除外漏れ: {bid}"

    # MC 26.4.1 の派生形状保有建築材および氷雪レンガ・固め泥は保持する
    preserved = (
        "minecraft:packed_mud",
        "minecraft:mud_bricks",
        "minecraft:resin_bricks",
        "minecraft:packed_ice_bricks",
        "minecraft:snow_bricks",
        "minecraft:cinnabar",
        "minecraft:sulfur",
        "minecraft:polished_sulfur",
        "minecraft:sulfur_bricks",
    )
    for bid in preserved:
        rec = idx.get(bid)
        assert rec is not None, f"26.4.1 index に存在しません: {bid}"
        assert not is_non_architectural_mixing_block(bid), f"建築材が Layer 1 誤除外: {bid}"
        assert not is_non_architectural_palette_candidate(rec), f"建築材が Layer 2 誤除外: {bid}"


def test_fixed_block_allows_layer2_block_and_block_index_select_unchanged() -> None:
    idx = default_block_index("26.4.1")

    # BlockIndex.select の既存動作は壊さない（土壌・羊毛も検索可能）
    soil_hits = idx.select(
        BlockSelectionQuery(
            hard=HardConstraints(shapes=("full",)),
            soft=SoftConstraints(material="soil"),
            limit=5,
        )
    )
    assert any(c.block_id == "minecraft:dirt" for c in soil_hits) or len(soil_hits) > 0

    wool_hits = idx.select(
        BlockSelectionQuery(
            hard=HardConstraints(shapes=("full",)),
            soft=SoftConstraints(material="wool"),
            limit=5,
        )
    )
    assert any(c.block_id.endswith("_wool") for c in wool_hits)

    # SlotIntent.fixed_block 明示指定時は is_block_excluded でない限り許容される
    pal = resolve_material_palette(
        PaletteIntent(
            theme="medieval",
            wall=SlotIntent(fixed_block="minecraft:white_wool"),
        ),
        index=idx,
    )
    assert pal.wall.primary == "minecraft:white_wool"


@pytest.mark.parametrize(
    "theme",
    ("medieval", "gothic", "modern", "rustic", "classical", "industrial", "japanese", "desert", "red_sandstone", "organic", "coastal"),
)
def test_auto_resolved_palette_contains_no_non_architectural_candidates(theme: str) -> None:
    idx = default_block_index("26.4.1")
    pal = resolve_material_palette(PaletteIntent(theme=theme, weathering=0.45), index=idx)
    for slot in (pal.wall, pal.roof, pal.foundation, pal.floor):
        for bid in slot.all_layer_blocks:
            rec = idx.get(bid)
            assert rec is not None
            assert not is_non_architectural_palette_candidate(rec), (theme, slot.slot, bid)
    for bid in (pal.decor.pillar, pal.decor.beam, pal.decor.trim, pal.decor.accent):
        rec = idx.get(bid)
        if rec is not None:
            assert not is_non_architectural_palette_candidate(rec), (theme, "decor", bid)


# ---------------------------------------------------------------------------
# 2. 自動算出時のみの適応混合率・変化材別減衰・高ΔLクラスタ抑制
# ---------------------------------------------------------------------------


def test_family_max_auto_mix_intensity_values() -> None:
    assert dict(FAMILY_MAX_AUTO_MIX_INTENSITY) == {
        "light_stone": 0.45,
        "dark_stone": 0.40,
        "wood": 0.30,
        "sandstone": 0.28,
        "brick": 0.26,
        "plaster_concrete": 0.16,
        "metal_glass": 0.08,
    }


def test_adaptive_auto_mix_formula_kappa_dl_kappa_s_kappa_scarcity_and_dk() -> None:
    # 同一加工度・同一粗さ・L 値のみ制御した合成石材（mu=1.0, light_stone）
    idx = _make_synthetic_stone_index(
        {
            "minecraft:s_base": 0.50,
            "minecraft:s_close": 0.53,   # ΔL = 0.03 <= 0.07 -> d_k = 1.0
            "minecraft:s_high": 0.65,    # ΔL = 0.15 > 0.07 -> κ_ΔL < 1, d_k < 1
        },
        material="stone",
    )
    weathering = 0.50
    v_base = min(0.48, 0.22 + 0.26 * weathering)  # 0.35

    # (A) 単一高ΔLペア: ΔL_max = 0.15, S_min = 0.85 (>= 0.72 -> κ_S = 1.0)
    rep_high = validate_layer_group_mixing(("minecraft:s_base", "minecraft:s_high"), idx)
    assert rep_high.compatible
    w_high = dict(
        _build_base_weights(
            "minecraft:s_base",
            ("minecraft:s_high",),
            weathering,
            index=idx,
            mixing_report=rep_high,
            target_var_slots=1,
        )
    )
    expected_kappa_dl = max(0.45, min(1.0, 1.0 - 3.2 * (0.15 - 0.07)))  # 0.744
    expected_m_auto = max(0.05, min(0.45, v_base * 1.0 * expected_kappa_dl * 1.0 * 1.0))
    assert w_high["minecraft:s_high"] == pytest.approx(expected_m_auto, abs=1e-3)

    # (B) κ_scarcity: target_var_slots=3, V_actual=1 -> κ_scarcity = 0.72 + 0.28 * (1/3)
    w_scarce = dict(
        _build_base_weights(
            "minecraft:s_base",
            ("minecraft:s_high",),
            weathering,
            index=idx,
            mixing_report=rep_high,
            target_var_slots=3,
        )
    )
    expected_kappa_scarcity = 0.72 + 0.28 * (1.0 / 3.0)
    expected_m_scarce = max(0.05, min(0.45, expected_m_auto * expected_kappa_scarcity))
    assert w_scarce["minecraft:s_high"] == pytest.approx(expected_m_scarce, abs=1e-3)
    assert w_scarce["minecraft:s_high"] < w_high["minecraft:s_high"]

    # (C) 変化材別個別コントラスト減衰 d_k:
    # (s_high, s_close) 順で渡しても、高ΔL の s_high が d_k により相対的に減衰すること
    rep_both = validate_layer_group_mixing(
        ("minecraft:s_base", "minecraft:s_high", "minecraft:s_close"), idx
    )
    w_both = dict(
        _build_base_weights(
            "minecraft:s_base",
            ("minecraft:s_high", "minecraft:s_close"),
            weathering,
            index=idx,
            mixing_report=rep_both,
            target_var_slots=2,
        )
    )
    # harmonic だけなら 1.0 : 0.5 = 2:1 だが、d_high = 1 - 3.5*0.08 = 0.72 により比率が 0.72 : 0.5 = 1.44 へ縮小
    ratio = w_both["minecraft:s_high"] / w_both["minecraft:s_close"]
    assert ratio == pytest.approx(0.72 / 0.5, abs=0.02)

    # (D) 材質系統上限 m_max(family): plaster_concrete は 0.16 上限
    idx_concrete = _make_synthetic_stone_index(
        {"minecraft:c_base": 0.80, "minecraft:c_var": 0.81},
        material="concrete",
    )
    w_conc = dict(
        _build_base_weights(
            "minecraft:c_base",
            ("minecraft:c_var",),
            1.0,
            index=idx_concrete,
        )
    )
    assert w_conc["minecraft:c_var"] == pytest.approx(0.16, abs=1e-4)


def test_texturing_params_cluster_strength_explicit_tracking_and_defaults_preserved() -> None:
    # 既定値は Issue #59 でマイクロパッチ分散へ更新（cluster_strength=0.30, cluster_size=4.0）
    t_default = TexturingParams()
    assert t_default.cluster_strength == 0.30
    assert t_default.cluster_size == 4.0
    assert t_default.anisotropy == (1.0, 1.0, 1.0)
    assert t_default.cluster_strength_explicit is False

    # 既定値と同一の値でも明示指定なら True
    t_explicit_same = TexturingParams(cluster_strength=0.30)
    assert t_explicit_same.cluster_strength == 0.30
    assert t_explicit_same.cluster_strength_explicit is True
    assert t_explicit_same == t_default  # compare=False により既存等価性契約を維持

    t_explicit_other = TexturingParams(cluster_strength=0.50)
    assert t_explicit_other.cluster_strength == 0.50
    assert t_explicit_other.cluster_strength_explicit is True

    # from_dict でもキー有無を正確に追跡
    assert TexturingParams.from_dict({}).cluster_strength_explicit is False
    assert TexturingParams.from_dict({"mix_intensity": 0.2}).cluster_strength_explicit is False
    assert TexturingParams.from_dict({"cluster_strength": 0.30}).cluster_strength_explicit is True
    assert TexturingParams.from_dict({"clusterStrength": 0.40}).cluster_strength_explicit is True

    # dataclasses.replace で cluster_strength を変更すると明示扱いに昇格し、他フィールド変更は未明示を維持
    t_replaced_cs = replace(t_default, cluster_strength=0.9)
    assert t_replaced_cs.cluster_strength == 0.9
    assert t_replaced_cs.cluster_strength_explicit is True

    t_replaced_other = replace(t_default, mix_intensity=0.2)
    assert t_replaced_other.cluster_strength == 0.30
    assert t_replaced_other.cluster_strength_explicit is False

    # 自動クランプ専用ヘルパーは未明示フラグを維持する
    t_auto_clamped = t_default.with_auto_cluster_strength(0.25)
    assert t_auto_clamped.cluster_strength == 0.25
    assert t_auto_clamped.cluster_strength_explicit is False

    # to_dict -> from_dict 往復で未明示が明示に化けないこと
    default_dict = t_default.to_dict()
    assert "clusterStrength" not in default_dict
    roundtrip_default = TexturingParams.from_dict(default_dict)
    assert roundtrip_default.cluster_strength == 0.30
    assert roundtrip_default.cluster_strength_explicit is False

    explicit_dict = t_explicit_same.to_dict()
    assert explicit_dict["clusterStrength"] == 0.30
    roundtrip_explicit = TexturingParams.from_dict(explicit_dict)
    assert roundtrip_explicit.cluster_strength == 0.30
    assert roundtrip_explicit.cluster_strength_explicit is True

    # replace で明示変更した cluster_strength はパレット解決で自動クランプされない
    idx = default_block_index("26.4.1")
    pal_replaced = resolve_material_palette(
        PaletteIntent(
            theme="medieval",
            weathering=0.45,
            wall=SlotIntent(
                fixed_block="minecraft:stone_bricks",
                texturing=replace(TexturingParams(), cluster_strength=0.9),
            ),
        ),
        index=idx,
    )
    assert pal_replaced.wall.texturing is not None
    assert pal_replaced.wall.texturing.cluster_strength == 0.9


def test_auto_cluster_strength_cap_applied_only_when_auto_mix_and_unexplicit_cluster() -> None:
    idx = default_block_index("26.4.1")

    # 1. texturing 未指定時の r.texturing is None 契約は Issue #58 で維持する
    pal_none = resolve_material_palette(
        PaletteIntent(theme="medieval", weathering=0.45),
        index=idx,
    )
    assert pal_none.wall.texturing is None
    assert pal_none.wall.auto_mix_intensity is not None
    assert 0.05 <= pal_none.wall.auto_mix_intensity <= FAMILY_MAX_AUTO_MIX_INTENSITY["light_stone"]
    assert 0.08 <= pal_none.wall.auto_cluster_strength_cap <= 0.30

    # to_material_shader() の base_layers 非主材合計が auto_mix_intensity と一致する
    shader = pal_none.to_material_shader()
    wall_rule = next(r for r in shader.rules if r.name == "wall_material")
    assert 1.0 - wall_rule.base_layers[0][1] == pytest.approx(pal_none.wall.auto_mix_intensity, abs=1e-3)

    # 2. texturing 指定かつ mix_intensity=None かつ cluster_strength 未明示時は自動キャップ適用
    pal_auto_cap = resolve_material_palette(
        PaletteIntent(
            theme="medieval",
            weathering=0.45,
            wall=SlotIntent(
                fixed_block="minecraft:stone_bricks",
                texturing=TexturingParams(),
                surface_scale=SurfaceScaleContext(short_side=12.0, long_side=24.0),
            ),
        ),
        index=idx,
    )
    assert pal_auto_cap.wall.texturing is not None
    assert pal_auto_cap.wall.texturing.cluster_strength == pytest.approx(
        pal_auto_cap.wall.auto_cluster_strength_cap
    )
    assert pal_auto_cap.wall.texturing.cluster_strength <= 0.30

    # 3. cluster_strength 明示指定時は自動キャップしない
    pal_explicit_cs = resolve_material_palette(
        PaletteIntent(
            theme="medieval",
            weathering=0.45,
            wall=SlotIntent(
                fixed_block="minecraft:stone_bricks",
                texturing=TexturingParams(cluster_strength=0.75),
            ),
        ),
        index=idx,
    )
    assert pal_explicit_cs.wall.texturing is not None
    assert pal_explicit_cs.wall.texturing.cluster_strength == 0.75

    # 4. mix_intensity 明示指定時は自動キャップしない
    pal_explicit_mix = resolve_material_palette(
        PaletteIntent(
            theme="medieval",
            weathering=0.45,
            wall=SlotIntent(
                fixed_block="minecraft:stone_bricks",
                texturing=TexturingParams(mix_intensity=0.35),
            ),
        ),
        index=idx,
    )
    assert pal_explicit_mix.wall.texturing is not None
    assert pal_explicit_mix.wall.texturing.cluster_strength == 0.30

    # c_max(ΔL_max) 単調減少の数式検証
    assert _compute_auto_cluster_strength_cap(0.00) == pytest.approx(0.30)
    assert _compute_auto_cluster_strength_cap(0.06) == pytest.approx(0.30)
    assert _compute_auto_cluster_strength_cap(0.14) == pytest.approx(0.18)
    assert _compute_auto_cluster_strength_cap(0.25) == pytest.approx(0.08)


# ---------------------------------------------------------------------------
# 3. 明示 mix_intensity 指定時の契約維持＋構造化警告
# ---------------------------------------------------------------------------


def test_explicit_mix_intensity_preserves_exact_ratio_and_emits_structured_warning() -> None:
    # (A) plaster_concrete 系統 (m_max=0.16) に mix_intensity=0.40 (> 0.16 + 0.10 = 0.26) を明示指定
    idx_conc = _make_synthetic_stone_index(
        {"minecraft:c_base": 0.80, "minecraft:c_var": 0.81},
        material="concrete",
    )
    shader_conc = MaterialShader(
        name="explicit_high_concrete",
        rules=(
            MaterialLayerRule(
                name="conc_wall",
                target_blocks=("minecraft:c_base",),
                base_layers=(("minecraft:c_base", 0.60), ("minecraft:c_var", 0.40)),
                texturing=TexturingParams(mix_intensity=0.40),
            ),
        ),
    )
    notices = inspect_shader_mixing(shader_conc, block_index=idx_conc)
    hc_notices = [n for n in notices if "high_contrast_mix_intensity" in n.reasons]
    assert len(hc_notices) == 1
    assert hc_notices[0].severity == "warning"
    assert hc_notices[0].rule_name == "conc_wall"

    # apply_material_shader は一切自動縮小せず |m_hat - m| <= 1/(2N) を厳密達成し、
    # report.warnings と report.diagnostics (MIX_HIGH_CONTRAST_INTENSITY_WARNING) へ記録する
    vol = _make_wall(20, 10, block_id="minecraft:c_base")
    report = apply_material_shader(vol, shader_conc, seed=11, block_index=idx_conc)
    n_cells = 20 * 10
    replaced_var = sum(
        1
        for y in range(10)
        for x in range(20)
        if vol.get(Vec3(x, y, 1)).id == "minecraft:c_var"  # type: ignore[union-attr]
    )
    assert abs(replaced_var / n_cells - 0.40) <= 1.0 / (2.0 * n_cells) + 1e-9
    assert any("high_contrast_mix_intensity" in w.reasons for w in report.warnings)
    assert any(
        d.get("code") == "MIX_HIGH_CONTRAST_INTENSITY_WARNING" for d in report.diagnostics
    )

    # (B) light_stone 系統 (m_max=0.45) でも ΔL_max=0.14 (> 0.10) かつ m=0.30 (> 0.25) なら警告
    idx_hi_dl = _make_synthetic_stone_index(
        {"minecraft:s_base": 0.50, "minecraft:s_var": 0.64},
        material="stone",
    )
    shader_hi_dl = MaterialShader(
        name="explicit_hi_dl",
        rules=(
            MaterialLayerRule(
                name="stone_wall",
                target_blocks=("minecraft:s_base",),
                base_layers=(("minecraft:s_base", 0.70), ("minecraft:s_var", 0.30)),
                texturing=TexturingParams(mix_intensity=0.30),
            ),
        ),
    )
    notices_dl = inspect_shader_mixing(shader_hi_dl, block_index=idx_hi_dl)
    assert any(
        "high_contrast_mix_intensity" in n.reasons and n.severity == "warning"
        for n in notices_dl
    )

    # (C) 閾値内（light_stone, ΔL_max=0.03 <= 0.10, m=0.40 <= 0.45 + 0.10）では警告なし
    idx_safe = _make_synthetic_stone_index(
        {"minecraft:s_base": 0.50, "minecraft:s_var": 0.53},
        material="stone",
    )
    shader_safe = MaterialShader(
        name="explicit_safe",
        rules=(
            MaterialLayerRule(
                name="safe_wall",
                target_blocks=("minecraft:s_base",),
                base_layers=(("minecraft:s_base", 0.60), ("minecraft:s_var", 0.40)),
                texturing=TexturingParams(mix_intensity=0.40),
            ),
        ),
    )
    assert inspect_shader_mixing(shader_safe, block_index=idx_safe) == ()

    # (D) copper_oxidation ルールは非テクスチャリング経路のため過剰混合率警告を出さない
    idx_full = default_block_index("26.4.1")
    shader_copper = MaterialShader(
        name="copper_non_texturing",
        rules=(
            MaterialLayerRule(
                name="copper_roof",
                target_blocks=("minecraft:waxed_cut_copper",),
                base_layers=(
                    ("minecraft:waxed_cut_copper", 0.50),
                    ("minecraft:waxed_exposed_cut_copper", 0.50),
                ),
                copper_oxidation=CopperOxidationRule(intensity=0.5, waxed=True),
                texturing=TexturingParams(mix_intensity=0.80),
            ),
        ),
    )
    copper_notices = inspect_shader_mixing(shader_copper, block_index=idx_full)
    assert not any("high_contrast_mix_intensity" in n.reasons for n in copper_notices)
