"""Issue #44 (Milestone 1 P1) 単体テスト: パレット順位校正・木材樹皮/剥皮ドメイン分離・異物除外・木口直接導出。"""

from __future__ import annotations

import pytest

from worldforge.blockdata.classification import _WOOD_SUB_SPECIES
from worldforge.blockdata.index import MATERIAL_SIMILARITY, BlockIndex, default_block_index
from worldforge.blockdata.sidecar import extract_block_sidecar
from worldforge.blockdata.store import load_full_blockdata_v3
from worldforge.ir.palette_resolver import (
    MIXING_MATERIAL_SIMILARITY,
    DirectionalAccentAdjustment,
    MaterialPaletteResolver,
    PaletteIntent,
    SlotIntent,
    VisualProfile,
    compute_directional_accent_adjustment,
    compute_information_scalar,
    compute_mixing_compatibility,
    oriented_directionality_diff,
    oriented_directionality_kind,
    resolve_material_palette,
    resolve_visual_profile,
)
from worldforge.ir.shaders import (
    MaterialLayerRule,
    MaterialShader,
    apply_material_shader,
    is_block_excluded,
    is_shape_and_property_compatible,
    resolve_oriented_replacement_state,
    shader_required_halo,
)
from worldforge.ir.texturing_types import AttributeTolerance, SurfaceScaleContext, TexturingParams
from worldforge.model.block import BlockState
from worldforge.model.vec import AABB, Vec3
from worldforge.storage.volume import CellAttributes, RegionVolume


# ---------------------------------------------------------------------------
# 1. 26.4.1 実測パレット順位校正・代表主材選出
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("short_side", "long_side", "dist"),
    (
        (5.0, 6.0, 10.0),
        (12.0, 16.0, 16.0),
        (30.0, 40.0, 24.0),
    ),
)
def test_stone_bricks_ranks_stone_first_and_excludes_polished_andesite_all_scales(
    short_side: float,
    long_side: float,
    dist: float,
) -> None:
    idx = default_block_index("26.4.1")
    palette = resolve_material_palette(
        PaletteIntent(
            theme="medieval",
            weathering=0.0,
            wall=SlotIntent(
                fixed_block="minecraft:stone_bricks",
                surface_scale=SurfaceScaleContext(short_side, long_side, dist),
            ),
        ),
        index=idx,
    )
    assert len(palette.wall.variations) >= 1
    assert palette.wall.variations[0] == "minecraft:stone"
    assert "minecraft:polished_andesite" not in palette.wall.variations


def test_representative_primaries_26_4_1_selection() -> None:
    idx = default_block_index("26.4.1")
    large = SurfaceScaleContext(24.0, 30.0, 20.0)

    # stone
    p_stone = resolve_material_palette(
        PaletteIntent(theme="medieval", weathering=0.0, wall=SlotIntent(fixed_block="minecraft:stone", surface_scale=large)),
        index=idx,
    )
    assert len(p_stone.wall.variations) >= 2
    assert "minecraft:andesite" in p_stone.wall.variations

    # deepslate_bricks
    p_ds = resolve_material_palette(
        PaletteIntent(theme="gothic", weathering=0.3, wall=SlotIntent(fixed_block="minecraft:deepslate_bricks", surface_scale=large)),
        index=idx,
    )
    assert len(p_ds.wall.variations) >= 2
    assert "minecraft:reinforced_deepslate" not in p_ds.wall.variations
    assert all(idx.get(v).sub_material == "deepslate" for v in p_ds.wall.variations)  # type: ignore[union-attr]

    # oak_planks (medieval / rustic とも stripped_oak_log のみ・異樹種板材や *_wood 不混入)
    for theme in ("medieval", "rustic"):
        p_oak = resolve_material_palette(
            PaletteIntent(theme=theme, weathering=0.3, wall=SlotIntent(fixed_block="minecraft:oak_planks", surface_scale=large)),
            index=idx,
        )
        assert p_oak.wall.variations == ("minecraft:stripped_oak_log",)

    # bamboo_planks (stripped_bamboo_block + bamboo_mosaic)
    p_bamboo = resolve_material_palette(
        PaletteIntent(theme="rustic", weathering=0.3, wall=SlotIntent(fixed_block="minecraft:bamboo_planks", surface_scale=large)),
        index=idx,
    )
    assert set(p_bamboo.wall.variations) == {"minecraft:stripped_bamboo_block", "minecraft:bamboo_mosaic"}

    # white_concrete (calcite / iron_block / white_glazed_terracotta 不混入)
    p_wc = resolve_material_palette(
        PaletteIntent(theme="modern", weathering=0.0, wall=SlotIntent(fixed_block="minecraft:white_concrete", surface_scale=large)),
        index=idx,
    )
    for forbidden in ("minecraft:calcite", "minecraft:iron_block", "minecraft:white_glazed_terracotta"):
        assert forbidden not in p_wc.wall.variations

    # quartz_block (quartz 候補収集反映)
    p_q = resolve_material_palette(
        PaletteIntent(theme="classical", weathering=0.0, wall=SlotIntent(fixed_block="minecraft:quartz_block", surface_scale=large)),
        index=idx,
    )
    assert "minecraft:smooth_quartz" in p_q.wall.variations or "minecraft:quartz_bricks" in p_q.wall.variations

    # calcite
    p_cal = resolve_material_palette(
        PaletteIntent(theme="japanese", weathering=0.0, wall=SlotIntent(fixed_block="minecraft:calcite", surface_scale=large)),
        index=idx,
    )
    for bid in p_cal.wall.variations:
        rec = idx.get(bid)
        assert rec is not None and rec.sub_material == "calcite"

    # poplar_planks (26.4.1 に収録されているため同樹種補完で stripped_poplar_log のみ選出)
    assert "poplar" in _WOOD_SUB_SPECIES
    p_pop = resolve_material_palette(
        PaletteIntent(theme="rustic", weathering=0.3, wall=SlotIntent(fixed_block="minecraft:poplar_planks", surface_scale=large)),
        index=idx,
    )
    assert p_pop.wall.variations == ("minecraft:stripped_poplar_log",)


# ---------------------------------------------------------------------------
# 2. 材質互換表分離・非建築除外・facing 防止・sidecar stripped_ 除去
# ---------------------------------------------------------------------------


def test_mixing_material_similarity_blocks_metal_cross_material_without_mutating_index_table() -> None:
    idx = default_block_index("26.4.1")
    # index.py の MATERIAL_SIMILARITY は不変（metal x stone = 0.45 維持）
    assert MATERIAL_SIMILARITY[("stone", "metal")] == pytest.approx(0.45)
    assert ("stone", "metal") not in MIXING_MATERIAL_SIMILARITY

    for metal_id, other_id in (
        ("minecraft:iron_block", "minecraft:white_concrete"),
        ("minecraft:iron_block", "minecraft:quartz_block"),
        ("minecraft:iron_block", "minecraft:stone"),
        ("minecraft:waxed_copper_block", "minecraft:bricks"),
        ("minecraft:waxed_copper_block", "minecraft:orange_terracotta"),
    ):
        res = compute_mixing_compatibility(metal_id, other_id, idx)
        assert res.compatible is False
        assert "material_mismatch" in res.reasons


def test_non_architectural_blocks_excluded_from_mixing_and_resolver() -> None:
    idx = default_block_index("26.4.1")
    for bad_id, partner_id in (
        ("minecraft:reinforced_deepslate", "minecraft:deepslate_bricks"),
        ("minecraft:white_glazed_terracotta", "minecraft:white_concrete"),
        ("minecraft:cyan_glazed_terracotta", "minecraft:cyan_terracotta"),
    ):
        res = compute_mixing_compatibility(bad_id, partner_id, idx)
        assert res.compatible is False
        assert "non_architectural_block" in res.reasons


def test_facing_property_guard_in_shader_and_palette_resolver() -> None:
    idx = default_block_index("26.4.1")
    # 無 facing ブロック -> facing 保有ブロックは False
    assert not is_shape_and_property_compatible(
        BlockState.of("minecraft:white_concrete"),
        "minecraft:white_glazed_terracotta",
        block_index=idx,
    )
    assert not is_shape_and_property_compatible(
        BlockState.of("minecraft:stone"),
        "minecraft:furnace",
        block_index=idx,
    )
    # 階段 -> 階段（元ブロックに facing あり）は維持
    assert is_shape_and_property_compatible(
        BlockState.parse("minecraft:oak_stairs[facing=north,half=bottom,shape=straight,waterlogged=false]"),
        "minecraft:spruce_stairs",
        block_index=idx,
    )
    assert is_shape_and_property_compatible(
        BlockState.of("minecraft:oak_stairs"),
        "minecraft:spruce_stairs",
        block_index=idx,
    )


def test_sidecar_nether_strips_stripped_prefix_and_recognizes_poplar() -> None:
    stripped_crimson = extract_block_sidecar(
        "minecraft:stripped_crimson_stem",
        {"shape": "full", "material": "wood", "properties": {"axis": ["x", "y", "z"]}},
    )
    assert "NETHER" in stripped_crimson["contextTags"]

    stripped_warped = extract_block_sidecar(
        "minecraft:stripped_warped_stem",
        {"shape": "full", "material": "wood", "properties": {"axis": ["x", "y", "z"]}},
    )
    assert "NETHER" in stripped_warped["contextTags"]

    poplar = extract_block_sidecar(
        "minecraft:poplar_planks",
        {"shape": "full", "material": "wood", "properties": {}},
    )
    assert "TIMBER" in poplar["contextTags"]
    assert "NETHER" not in poplar["contextTags"]


def test_full_26_4_1_index_and_blockdata_enforce_nether_tag_on_stripped_nether_stems() -> None:
    idx = default_block_index("26.4.1")
    raw_bd = load_full_blockdata_v3("26.4.1")
    for bid in (
        "minecraft:stripped_crimson_stem",
        "minecraft:stripped_crimson_hyphae",
        "minecraft:stripped_warped_stem",
        "minecraft:stripped_warped_hyphae",
    ):
        rec = idx.get(bid)
        assert rec is not None
        assert "NETHER" in rec.context_tags, f"{bid} に NETHER タグがありません: {rec.context_tags}"
        assert is_block_excluded(bid, block_index=idx, allow_fantasy=False) is True
        assert is_block_excluded(bid, block_index=idx, allow_fantasy=True) is False
        assert is_block_excluded(bid, block_data=raw_bd, allow_fantasy=False) is True
        assert is_block_excluded(bid, block_data=raw_bd, allow_fantasy=True) is False

    res_blocked = compute_mixing_compatibility(
        "minecraft:crimson_planks",
        "minecraft:stripped_crimson_stem",
        idx,
        allow_fantasy=False,
    )
    assert res_blocked.compatible is False
    assert "excluded_block" in res_blocked.reasons


# ---------------------------------------------------------------------------
# 3. 対称 S_mix・固定知覚分母・非対称有向補正・公開 VisualProfile API
# ---------------------------------------------------------------------------


def test_symmetric_smix_fixed_denominator_and_asymmetric_directional_adjustment() -> None:
    idx = default_block_index("26.4.1")

    # 公開 VisualProfile API
    p_bricks = resolve_visual_profile("minecraft:stone_bricks", idx)
    p_stone = resolve_visual_profile("minecraft:stone", idx)
    p_pa = resolve_visual_profile("minecraft:polished_andesite", idx)
    assert isinstance(p_bricks, VisualProfile)
    assert isinstance(p_stone, VisualProfile)
    assert isinstance(p_pa, VisualProfile)

    # horizontal <-> grid の方向性差が 0.55 * max(sa, sb) であること
    assert oriented_directionality_kind(p_bricks) == "horizontal"
    assert oriented_directionality_kind(p_pa) == "grid"
    assert oriented_directionality_diff(p_bricks, p_pa) == pytest.approx(
        0.55 * max(p_bricks.directionality_strength, p_pa.directionality_strength),
        abs=1e-6,
    )

    # S_mix は厳密対称かつ AttributeTolerance の変化で適合ペアのスコアが変動しない（固定知覚分母）
    r_ab = compute_mixing_compatibility("minecraft:stone_bricks", "minecraft:stone", idx)
    r_ba = compute_mixing_compatibility("minecraft:stone", "minecraft:stone_bricks", idx)
    assert r_ab.compatible and r_ba.compatible
    assert r_ab.score == r_ba.score

    r_tight = compute_mixing_compatibility(
        "minecraft:stone_bricks",
        "minecraft:stone",
        idx,
        tolerance=AttributeTolerance.from_scalar(0.25),
    )
    r_loose = compute_mixing_compatibility(
        "minecraft:stone_bricks",
        "minecraft:stone",
        idx,
        tolerance=AttributeTolerance.from_scalar(0.90),
    )
    assert r_tight.compatible and r_loose.compatible
    assert r_tight.score == r_loose.score == r_ab.score

    # compute_information_scalar & 非対称有向補正
    i_bricks = compute_information_scalar(p_bricks)
    i_stone = compute_information_scalar(p_stone)
    assert i_bricks > i_stone

    adj_b2s = compute_directional_accent_adjustment("minecraft:stone_bricks", "minecraft:stone", idx)
    adj_s2b = compute_directional_accent_adjustment("minecraft:stone", "minecraft:stone_bricks", idx)
    assert isinstance(adj_b2s, DirectionalAccentAdjustment)
    assert adj_b2s.total_adjustment != adj_s2b.total_adjustment
    assert adj_b2s.rest_bonus > 0.0
    assert adj_b2s.same_sub_bonus == pytest.approx(0.035)
    assert adj_s2b.salience_penalty > 0.0

    # stone_bricks -> polished_andesite は境界目立ち・情報量突出により負の有向補正
    adj_b2pa = compute_directional_accent_adjustment("minecraft:stone_bricks", "minecraft:polished_andesite", idx)
    assert adj_b2pa.total_adjustment < 0.0
    assert adj_b2s.total_adjustment > adj_b2pa.total_adjustment


# ---------------------------------------------------------------------------
# 4. 竹ブロック軸・木口ガード & 木口直接導出（剥皮一致必須・論理比率維持）
# ---------------------------------------------------------------------------


def test_bamboo_block_axis_and_end_grain_guard_without_six_sided() -> None:
    idx = default_block_index("26.4.1")
    shader = MaterialShader(
        name="bamboo_axis_test",
        rules=(
            MaterialLayerRule(
                name="bamboo_wall",
                target_blocks=("minecraft:bamboo_planks",),
                base_layers=(
                    ("minecraft:bamboo_planks", 0.50),
                    ("minecraft:stripped_bamboo_block", 0.50),
                ),
                texturing=TexturingParams(mix_intensity=0.50, cluster_strength=0.6),
            ),
        ),
    )
    assert shader_required_halo(shader) >= 1

    bounds = AABB(Vec3(0, 0, 0), Vec3(9, 5, 2))
    vol = RegionVolume(bounds)
    for y in range(6):
        for x in range(10):
            vol.set(
                Vec3(x, y, 1),
                BlockState.of("minecraft:bamboo_planks"),
                CellAttributes(role="wall", face="south"),
            )
    apply_material_shader(vol, shader, seed=11, block_index=idx)

    placed_bamboo = 0
    for y in range(6):
        for x in range(10):
            st = vol.get(Vec3(x, y, 1))
            assert st is not None
            if x in (0, 9):
                # 6 面材不在のため端セルは元ブロック維持
                assert st.id == "minecraft:bamboo_planks"
            elif st.id == "minecraft:stripped_bamboo_block":
                assert st.get("axis") == "x"
                placed_bamboo += 1
    assert placed_bamboo == 30


def test_direct_end_grain_derivation_enforces_strip_and_species_match() -> None:
    idx = default_block_index("26.4.1")
    bounds = AABB(Vec3(0, 0, 0), Vec3(3, 2, 2))
    vol = RegionVolume(bounds)
    vol.set(Vec3(1, 1, 1), BlockState.of("minecraft:oak_planks"), CellAttributes(role="wall", face="south"))
    vol.set(Vec3(2, 1, 1), BlockState.of("minecraft:oak_planks"), CellAttributes(role="wall", face="south"))

    # 完全版 Index: candidate_layers に oak_wood のみあっても stripped_oak_log -> stripped_oak_wood へ直接導出
    st = resolve_oriented_replacement_state(
        BlockState.of("minecraft:oak_planks"),
        "minecraft:stripped_oak_log",
        pos=Vec3(1, 1, 1),
        volume=vol,
        world_bounds=bounds,
        attr=CellAttributes(role="wall", face="south"),
        candidate_layers=(("minecraft:oak_wood", 0.5), ("minecraft:stripped_spruce_wood", 0.5)),
        block_index=idx,
    )
    assert st == BlockState.parse("minecraft:stripped_oak_wood[axis=x]")

    # 制限 Index（stripped_oak_wood 不在）: 異剥皮 oak_wood や異樹種 stripped_spruce_wood へ不正昇格せず
    # 正当な stripped_oak_log[axis=x] を返すこと
    restricted = BlockIndex(
        idx.version,
        tuple(
            r
            for r in (
                idx.get("minecraft:oak_planks"),
                idx.get("minecraft:stripped_oak_log"),
                idx.get("minecraft:oak_wood"),
                idx.get("minecraft:stripped_spruce_wood"),
            )
            if r is not None
        ),
    )
    st_res = resolve_oriented_replacement_state(
        BlockState.of("minecraft:oak_planks"),
        "minecraft:stripped_oak_log",
        pos=Vec3(1, 1, 1),
        volume=vol,
        world_bounds=bounds,
        attr=CellAttributes(role="wall", face="south"),
        candidate_layers=(("minecraft:oak_wood", 0.5), ("minecraft:stripped_spruce_wood", 0.5)),
        block_index=restricted,
    )
    assert st_res == BlockState.parse("minecraft:stripped_oak_log[axis=x]")
    assert st_res.id not in ("minecraft:oak_wood", "minecraft:stripped_spruce_wood")

    # 制限 Index に stripped_oak_wood が未収録なら、candidate_layers に含まれていても不正昇格せず stripped_oak_log[axis=x] を返す
    st_cand_unverified = resolve_oriented_replacement_state(
        BlockState.of("minecraft:oak_planks"),
        "minecraft:stripped_oak_log",
        pos=Vec3(1, 1, 1),
        volume=vol,
        world_bounds=bounds,
        attr=CellAttributes(role="wall", face="south"),
        candidate_layers=(("minecraft:stripped_oak_wood", 0.5),),
        block_index=restricted,
    )
    assert st_cand_unverified == BlockState.parse("minecraft:stripped_oak_log[axis=x]")

    # 制限 block_data 直接参照時にも未収録の stripped_oak_wood へ不正昇格せず stripped_oak_log[axis=x] を返す
    raw_bd = load_full_blockdata_v3("26.4.1")
    restricted_bd = {
        **raw_bd,
        "blocks": {
            k: v
            for k, v in raw_bd["blocks"].items()
            if k in ("minecraft:oak_planks", "minecraft:stripped_oak_log")
        },
    }
    st_bd_unverified = resolve_oriented_replacement_state(
        BlockState.of("minecraft:oak_planks"),
        "minecraft:stripped_oak_log",
        pos=Vec3(1, 1, 1),
        volume=vol,
        world_bounds=bounds,
        attr=CellAttributes(role="wall", face="south"),
        candidate_layers=(("minecraft:stripped_oak_wood", 0.5),),
        block_data=restricted_bd,
    )
    assert st_bd_unverified == BlockState.parse("minecraft:stripped_oak_log[axis=x]")
