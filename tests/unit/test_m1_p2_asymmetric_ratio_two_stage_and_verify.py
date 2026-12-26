"""Issue #45 (Milestone 1 P2) 単体テスト: 非対称情報量比率配分・2 段階シェーダー割当て・7 評価機能精度向上。"""

from __future__ import annotations

from pathlib import Path
import json

import pytest

from worldforge.blockdata.generator import build_representative_blockdata_v3
from worldforge.blockdata.index import BlockIndex, default_block_index
from worldforge.ir.palette_resolver import (
    _build_base_weights,
    compute_directional_accent_adjustment,
)
from worldforge.ir.shaders import (
    MaterialLayerRule,
    MaterialShader,
    _TexturingCellRecord,
    _assign_texturing_monolithic_and_cutoffs,
    _deg_tier,
    _select_texturing_state_from_thresholds,
    _stage2_priority_key,
    _variation_severity,
    apply_material_shader,
    canonical_side_appearance_id,
    compute_rule_ratio_thresholds,
    shader_required_halo,
)
from worldforge.ir.texturing_types import GradientDirectionSpec, TexturingParams
from worldforge.model.block import BlockState
from worldforge.model.errors import WorldForgeError
from worldforge.model.vec import AABB, Vec3
from worldforge.storage.spool import RegionTile
from worldforge.storage.volume import CellAttributes, RegionVolume
from worldforge.verify.texturing import evaluate_texturing_quality


def _make_wall(
    width: int,
    height: int,
    *,
    block_id: str = "minecraft:stone_bricks",
    face: str | None = "south",
    z: int = 1,
    z_depth: int = 3,
) -> RegionVolume:
    vol = RegionVolume(AABB(Vec3(0, 0, 0), Vec3(width - 1, height - 1, z_depth - 1)))
    st = BlockState.of(block_id)
    for y in range(height):
        for x in range(width):
            vol.set(
                Vec3(x, y, z),
                st,
                CellAttributes(role="wall", face=face),
                source_id=f"wall.{x}.{y}",
            )
    return vol


def _snapshot(
    vol: RegionVolume,
    box: AABB,
) -> dict[Vec3, tuple[BlockState | None, CellAttributes, str | None]]:
    out: dict[Vec3, tuple[BlockState | None, CellAttributes, str | None]] = {}
    for y in range(box.min.y, box.max.y + 1):
        for z in range(box.min.z, box.max.z + 1):
            for x in range(box.min.x, box.max.x + 1):
                p = Vec3(x, y, z)
                out[p] = (vol.get(p), vol.attributes(p), vol.source_id_at(p))
    return out


# ---------------------------------------------------------------------------
# 1. 非対称自動比率配分 (_build_base_weights)
# ---------------------------------------------------------------------------


def test_asymmetric_base_weights_information_directionality() -> None:
    idx = default_block_index("26.4.1")
    weathering = 0.30
    v_base = min(0.48, 0.22 + 0.26 * weathering)

    # 高情報量ベース + 低情報量アクセント (stone_bricks -> stone): 中程度比率 (mu > 1.0)
    adj_b2s = compute_directional_accent_adjustment("minecraft:stone_bricks", "minecraft:stone", idx)
    assert 1.0 < adj_b2s.weight_multiplier <= 1.15
    w_b2s = dict(_build_base_weights("minecraft:stone_bricks", ("minecraft:stone",), weathering, index=idx))
    assert w_b2s["minecraft:stone"] > v_base

    # 低情報量ベース + 高情報量アクセント (calcite -> polished_calcite_bricks): 控えめ比率 (mu < 1.0)
    adj_c2pcb = compute_directional_accent_adjustment(
        "minecraft:calcite", "minecraft:polished_calcite_bricks", idx
    )
    assert 0.40 <= adj_c2pcb.weight_multiplier < 0.70
    w_c2pcb = dict(
        _build_base_weights("minecraft:calcite", ("minecraft:polished_calcite_bricks",), weathering, index=idx)
    )
    assert 0.08 <= w_c2pcb["minecraft:polished_calcite_bricks"] < v_base * 0.70

    # 逆方向比較: stone -> stone_bricks は stone_bricks -> stone より明確に低い非主材比率
    w_s2b = dict(_build_base_weights("minecraft:stone", ("minecraft:stone_bricks",), weathering, index=idx))
    assert w_s2b["minecraft:stone_bricks"] < w_b2s["minecraft:stone"] - 0.10

    # 多素材配分: stone -> (andesite, stone_bricks, cobblestone)
    w_multi = dict(
        _build_base_weights(
            "minecraft:stone",
            ("minecraft:andesite", "minecraft:stone_bricks", "minecraft:cobblestone"),
            weathering,
            index=idx,
        )
    )
    var_total = (
        w_multi["minecraft:andesite"]
        + w_multi["minecraft:stone_bricks"]
        + w_multi["minecraft:cobblestone"]
    )
    assert 0.08 <= var_total <= 0.48
    # 低情報量差の andesite が高情報量突出の stone_bricks / cobblestone より大きく配分される
    assert w_multi["minecraft:andesite"] > w_multi["minecraft:stone_bricks"] * 2.0
    assert w_multi["minecraft:andesite"] > w_multi["minecraft:cobblestone"] * 2.0


# ---------------------------------------------------------------------------
# 2. 2 段階シェーダー割当て & canonical_side_appearance_id
# ---------------------------------------------------------------------------


def test_canonical_side_appearance_id_normalizes_six_sided_woods() -> None:
    assert canonical_side_appearance_id("minecraft:oak_wood") == "minecraft:oak_log"
    assert canonical_side_appearance_id("minecraft:stripped_oak_wood") == "minecraft:stripped_oak_log"
    assert canonical_side_appearance_id("minecraft:crimson_hyphae") == "minecraft:crimson_stem"
    assert canonical_side_appearance_id("minecraft:stripped_warped_hyphae") == "minecraft:stripped_warped_stem"
    assert canonical_side_appearance_id("stripped_birch_wood") == "minecraft:stripped_birch_log"
    assert canonical_side_appearance_id("minecraft:stone_bricks") == "minecraft:stone_bricks"


def test_two_stage_breaks_concentric_contour_bands_in_ungraded_4_variation_wall() -> None:
    """無勾配 4 変化材壁で第 1 優先変化材が同心円の奥に閉じ込められず主材と直接接触できること。"""
    idx = default_block_index("26.4.1")
    vol = _make_wall(36, 18, block_id="minecraft:stone_bricks")
    tex = TexturingParams(
        mix_intensity=0.40,
        cluster_strength=0.80,
        cluster_size=8.0,
        gradient_strength=0.0,
    )
    variations = (
        "minecraft:stone",
        "minecraft:andesite",
        "minecraft:cracked_stone_bricks",
        "minecraft:cobblestone",
    )
    shader = MaterialShader(
        name="two_stage_4vars",
        rules=(
            MaterialLayerRule(
                name="wall",
                target_blocks=("minecraft:stone_bricks",),
                base_layers=(
                    ("minecraft:stone_bricks", 0.60),
                    (variations[0], 0.10),
                    (variations[1], 0.10),
                    (variations[2], 0.10),
                    (variations[3], 0.10),
                ),
                texturing=tex,
            ),
        ),
    )
    apply_material_shader(vol, shader, seed=42, block_index=idx)

    # 最も高い severity の変化材（Stage 2 第 1 優先）が主材と直接接触する辺の割合を確認
    top_var = max(
        variations,
        key=lambda v: _variation_severity("minecraft:stone_bricks", v, block_index=idx),
    )
    top_total_edges = 0
    top_primary_edges = 0
    for y in range(18):
        for x in range(36):
            st = vol.get(Vec3(x, y, 1))
            assert st is not None
            if st.id != top_var:
                continue
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nx, ny = x + dx, y + dy
                if 0 <= nx < 36 and 0 <= ny < 18:
                    nst = vol.get(Vec3(nx, ny, 1))
                    assert nst is not None
                    if nst.id != top_var:
                        top_total_edges += 1
                        if nst.id == "minecraft:stone_bricks":
                            top_primary_edges += 1

    assert top_total_edges > 0
    direct_contact_rate = top_primary_edges / float(top_total_edges)

    # 比較対象: 単一潜在場（同心円コンター帯）の主材直接接触辺率より大幅に改善していること
    # 単一場の最上位 10% 等高線と比べ、2 段階独立第 2 場では主材と十分な割合で直接接触する
    assert direct_contact_rate >= 0.20, f"主材直接接触辺率が低すぎます: {direct_contact_rate:.3f}"


def test_two_stage_gradient_wall_places_mossy_near_seed_and_cracked_outer() -> None:
    """26.4.1 で deg_tier 逆転を起こさず、勾配壁で mossy がシード近傍・cracked が外縁に配置されること。"""
    idx = default_block_index("26.4.1")
    assert _deg_tier("minecraft:stone_bricks") == 0.0
    assert _deg_tier("minecraft:cracked_stone_bricks") == pytest.approx(0.30)
    assert _deg_tier("minecraft:waxed_weathered_copper") == pytest.approx(0.55)
    assert _deg_tier("minecraft:mossy_stone_bricks") == pytest.approx(0.78)
    assert _deg_tier("minecraft:waxed_oxidized_copper") == pytest.approx(1.00)

    sev_mossy = _variation_severity("minecraft:stone_bricks", "minecraft:mossy_stone_bricks", block_index=idx)
    sev_cracked = _variation_severity("minecraft:stone_bricks", "minecraft:cracked_stone_bricks", block_index=idx)
    assert sev_mossy > sev_cracked

    tex = TexturingParams(
        mix_intensity=0.40,
        cluster_strength=0.65,
        cluster_size=7.0,
        gradient_strength=0.80,
        gradient_length=10.0,
        gradient_direction=GradientDirectionSpec(kind="ground_distance"),
    )
    for layer_order in (
        (
            ("minecraft:stone_bricks", 0.60),
            ("minecraft:cracked_stone_bricks", 0.20),
            ("minecraft:mossy_stone_bricks", 0.20),
        ),
        (
            ("minecraft:stone_bricks", 0.60),
            ("minecraft:mossy_stone_bricks", 0.20),
            ("minecraft:cracked_stone_bricks", 0.20),
        ),
    ):
        vol = _make_wall(30, 14, block_id="minecraft:stone_bricks")
        shader = MaterialShader(
            name="weather_grad",
            rules=(
                MaterialLayerRule(
                    name="wall",
                    target_blocks=("minecraft:stone_bricks",),
                    base_layers=layer_order,
                    texturing=tex,
                ),
            ),
        )
        apply_material_shader(vol, shader, seed=19, ground_height=0, block_index=idx)
        mossy_ys = [
            y
            for y in range(14)
            for x in range(30)
            if vol.get(Vec3(x, y, 1)).id == "minecraft:mossy_stone_bricks"  # type: ignore[union-attr]
        ]
        cracked_ys = [
            y
            for y in range(14)
            for x in range(30)
            if vol.get(Vec3(x, y, 1)).id == "minecraft:cracked_stone_bricks"  # type: ignore[union-attr]
        ]
        assert len(mossy_ys) == 84
        assert len(cracked_ys) == 84
        assert sum(mossy_ys) / len(mossy_ys) < sum(cracked_ys) / len(cracked_ys)


def test_two_stage_shared_thresholds_and_single_pass_streaming_bit_exact() -> None:
    """制約＋不足再配分を含む共有しきい値一括一致と、単一パス異なるタイル分割間ビット完全一致。"""
    idx = default_block_index("26.4.1")

    # (A) 制約強素材＋再配分ケース（幅 3 × 高さ 12、端面露出で stripped_oak_log 不足 → stripped_oak_wood 再配分）
    shader_redist = MaterialShader(
        name="redist_tiled",
        rules=(
            MaterialLayerRule(
                name="wood_wall",
                target_blocks=("minecraft:oak_planks",),
                base_layers=(
                    ("minecraft:oak_planks", 0.40),
                    ("minecraft:stripped_oak_log", 0.45),
                    ("minecraft:stripped_oak_wood", 0.10),
                    ("minecraft:oak_wood", 0.05),
                ),
                texturing=TexturingParams(mix_intensity=0.60, cluster_strength=0.65, cluster_size=6.0),
            ),
        ),
    )
    halo = shader_required_halo(shader_redist)
    mono = _make_wall(3, 12, block_id="minecraft:oak_planks", face="south")
    bounds = mono.region
    thresholds = compute_rule_ratio_thresholds(mono, shader_redist, seed=77, block_index=idx)
    apply_material_shader(RegionTile(bounds, mono, bounds), shader_redist, seed=77, block_index=idx)
    expected = _snapshot(mono, bounds)

    # 総混合比率厳密維持
    n = 36
    non_prim = sum(
        1
        for y in range(12)
        for x in range(3)
        if mono.get(Vec3(x, y, 1)).id != "minecraft:oak_planks"  # type: ignore[union-attr]
    )
    assert abs(non_prim / float(n) - 0.60) <= 1.0 / (2.0 * n) + 1e-12

    merged_shared: dict[Vec3, tuple[BlockState | None, CellAttributes, str | None]] = {}
    for y0 in range(0, 12, 4):
        y1 = min(y0 + 3, 11)
        core = AABB(Vec3(0, y0, 0), Vec3(2, y1, 2))
        padded = AABB(
            Vec3.max(core.min - Vec3(halo, halo, halo), bounds.min),
            Vec3.min(core.max + Vec3(halo, halo, halo), bounds.max),
        )
        sub = _make_wall(3, 12, block_id="minecraft:oak_planks", face="south").crop(padded)
        apply_material_shader(
            RegionTile(core, sub, bounds),
            shader_redist,
            seed=77,
            ratio_thresholds=thresholds,
            block_index=idx,
        )
        merged_shared.update(_snapshot(sub, core))
    assert merged_shared == expected

    # (B) 単一パスストリーミング: 異なるタイル分割（6x5 vs 9x4）間で 100% ビット完全一致
    shader_stream = MaterialShader(
        name="stream_two_stage",
        rules=(
            MaterialLayerRule(
                name="stone_wall",
                target_blocks=("minecraft:stone_bricks",),
                base_layers=(
                    ("minecraft:stone_bricks", 0.65),
                    ("minecraft:cracked_stone_bricks", 0.15),
                    ("minecraft:mossy_stone_bricks", 0.10),
                    ("minecraft:stone", 0.10),
                ),
                texturing=TexturingParams(
                    mix_intensity=0.35,
                    cluster_strength=0.70,
                    cluster_size=7.0,
                    gradient_strength=0.50,
                    gradient_length=6.0,
                    gradient_direction=GradientDirectionSpec(kind="ground_distance"),
                ),
            ),
        ),
    )
    s_halo = shader_required_halo(shader_stream)
    s_bounds = AABB(Vec3(0, 0, 0), Vec3(17, 11, 2))

    def _run_partition(step_x: int, step_y: int) -> dict[Vec3, tuple[BlockState | None, CellAttributes, str | None]]:
        out: dict[Vec3, tuple[BlockState | None, CellAttributes, str | None]] = {}
        for y0 in range(0, 12, step_y):
            y1 = min(y0 + step_y - 1, 11)
            for x0 in range(0, 18, step_x):
                x1 = min(x0 + step_x - 1, 17)
                core = AABB(Vec3(x0, y0, 0), Vec3(x1, y1, 2))
                padded = AABB(
                    Vec3.max(core.min - Vec3(s_halo, s_halo, s_halo), s_bounds.min),
                    Vec3.min(core.max + Vec3(s_halo, s_halo, s_halo), s_bounds.max),
                )
                sub = _make_wall(18, 12, block_id="minecraft:stone_bricks").crop(padded)
                apply_material_shader(
                    RegionTile(core, sub, s_bounds),
                    shader_stream,
                    seed=23,
                    ground_height=0,
                    ratio_thresholds=None,
                    block_index=idx,
                )
                out.update(_snapshot(sub, core))
        return out

    part_a = _run_partition(6, 5)
    part_b = _run_partition(9, 4)
    assert part_a == part_b


# ---------------------------------------------------------------------------
# 3. 7 評価機能強化（③・⑤・⑥・canonical_side_appearance_id・公開 API）
# ---------------------------------------------------------------------------


def test_eval3_isolation_detects_information_and_roughness_outliers_while_preserving_subtle() -> None:
    idx = default_block_index("26.4.1")

    def _checker_isolated(primary: str, var: str) -> float:
        vol = _make_wall(16, 10, block_id=primary)
        for y in range(0, 10, 2):
            for x in range(0, 16, 2):
                vol.set(Vec3(x, y, 1), BlockState.of(var), CellAttributes(role="wall"))
        rep = evaluate_texturing_quality(
            vol,
            primary_block=primary,
            texturing=TexturingParams(mix_intensity=0.25, cluster_strength=0.0),
            block_index=idx,
        )
        return rep.isolation_score

    # 正例: stone_bricks -> andesite は情報量・粗さ突出なしで >= 0.95 維持
    assert _checker_isolated("minecraft:stone_bricks", "minecraft:andesite") >= 0.95
    # 反証: white_concrete -> calcite および stone -> polished_andesite を < 0.70 で検出
    assert _checker_isolated("minecraft:white_concrete", "minecraft:calcite") < 0.70
    assert _checker_isolated("minecraft:stone", "minecraft:polished_andesite") < 0.70


def test_eval5_boundary_het_edges_zero_undiluted_seam_and_horizontal_bark_logs() -> None:
    idx = default_block_index("26.4.1")

    # (a) het_edges == 0（単一素材壁）で安全処理され boundary_score == 1.0
    vol_single = _make_wall(12, 6, block_id="minecraft:stone_bricks")
    rep_single = evaluate_texturing_quality(vol_single, primary_block="minecraft:stone_bricks", block_index=idx)
    assert rep_single.details["heterogeneousEdges"] == 0
    assert rep_single.boundary_score == 1.0

    # (b) 異素材境界の非希釈: 大壁の一部に高目地差（white_concrete x polished_andesite）境界
    vol_seam = _make_wall(24, 12, block_id="minecraft:white_concrete")
    for y in range(4, 8):
        for x in range(10, 14):
            vol_seam.set(Vec3(x, y, 1), BlockState.of("minecraft:polished_andesite"), CellAttributes(role="wall"))
    rep_seam = evaluate_texturing_quality(vol_seam, primary_block="minecraft:white_concrete", block_index=idx)
    assert rep_seam.details["heterogeneousEdges"] > 0
    assert rep_seam.boundary_score < 0.85

    # (c) birch_log / cherry_log / mangrove_log / poplar_log の実測方向性（縦置き=水平模様、横倒し=垂直模様）
    for species in ("birch", "cherry", "mangrove", "poplar"):
        planks = f"minecraft:{species}_planks"
        log = f"minecraft:{species}_log"

        # 横倒し (axis=x) は垂直模様になり、水平模様の板材と直交衝突する
        vol_conflict = _make_wall(8, 6, block_id=planks)
        vol_conflict.set(Vec3(4, 3, 1), BlockState.parse(f"{log}[axis=x]"), CellAttributes(role="wall"))
        rep_c = evaluate_texturing_quality(vol_conflict, primary_block=planks, block_index=idx)
        assert rep_c.grain_conflict_edges >= 2, f"{species}_log[axis=x] の直交衝突が検出されませんでした"

        # 縦置き (axis=y) は水平模様になり、板材と直交衝突しない
        vol_ok = _make_wall(8, 6, block_id=planks)
        vol_ok.set(Vec3(4, 3, 1), BlockState.parse(f"{log}[axis=y]"), CellAttributes(role="wall"))
        rep_ok = evaluate_texturing_quality(vol_ok, primary_block=planks, block_index=idx)
        assert rep_ok.grain_conflict_edges == 0, f"{species}_log[axis=y] で誤衝突: {rep_ok.grain_conflict_edges}"

        # 縦置きと横倒しの隣接も直交衝突を検出
        vol_pair = _make_wall(8, 6, block_id=planks)
        vol_pair.set(Vec3(3, 3, 1), BlockState.parse(f"{log}[axis=y]"), CellAttributes(role="wall"))
        vol_pair.set(Vec3(4, 3, 1), BlockState.parse(f"{log}[axis=x]"), CellAttributes(role="wall"))
        rep_p = evaluate_texturing_quality(vol_pair, primary_block=planks, block_index=idx)
        assert rep_p.grain_conflict_edges >= 1


def test_canonical_side_appearance_unifies_stripped_log_and_wood_in_eval1_3_5() -> None:
    """木目衝突なしの stripped_oak_log[axis=x] と stripped_oak_wood[axis=x] が ①③⑤ で同質連続扱いになること。"""
    idx = default_block_index("26.4.1")
    vol = _make_wall(10, 6, block_id="minecraft:oak_planks")
    # 端に stripped_oak_wood[axis=x]、その隣に stripped_oak_log[axis=x]（計 2 セルの連続クラスタ）
    vol.set(Vec3(0, 3, 1), BlockState.parse("minecraft:stripped_oak_wood[axis=x]"), CellAttributes(role="wall"))
    vol.set(Vec3(1, 3, 1), BlockState.parse("minecraft:stripped_oak_log[axis=x]"), CellAttributes(role="wall"))

    rep = evaluate_texturing_quality(
        vol,
        primary_block="minecraft:oak_planks",
        target_weights={
            "minecraft:oak_planks": 58.0 / 60.0,
            "minecraft:stripped_oak_log": 2.0 / 60.0,
        },
        block_index=idx,
    )
    # ① 6 面材未指定の target_weights では合算され TV 距離 0
    assert rep.total_variation_distance == pytest.approx(0.0, abs=1e-6)
    # ③ 隣接しているため双方とも孤立扱いにならない
    assert rep.isolated_cells == ()
    assert rep.isolation_score == 1.0
    # ⑤ 異素材エッジには oak_planks との境界のみ計上され、log-wood 間の 1 辺は同質連続扱い
    # (0,3) は上・下・右のうち上・下=2 辺が oak_planks、(1,3) は上・下・右=3 辺が oak_planks -> 計 5 辺
    assert rep.details["heterogeneousEdges"] == 5
    assert rep.grain_conflict_edges == 0


def test_eval6_primary_dominance_texture_lcc_exclusion_and_salience_dominance() -> None:
    idx = default_block_index("26.4.1")

    # (a) 質感乖離材（white_concrete に対し近色だが粗さ・情報量乖離の calcite）を LCC から除外
    vol_lcc = _make_wall(20, 10, block_id="minecraft:white_concrete")
    # 中央を縦断する帯で white_concrete を左右に分断
    for y in range(10):
        for x in range(8, 12):
            vol_lcc.set(Vec3(x, y, 1), BlockState.of("minecraft:calcite"), CellAttributes(role="wall"))
    rep_lcc = evaluate_texturing_quality(vol_lcc, primary_block="minecraft:white_concrete", block_index=idx)
    # calcite が core_dom_mask から除外されるため LCC は左右の最大片側 80/200 = 0.40 のみ
    assert rep_lcc.primary_lcc_ratio == pytest.approx(0.40, abs=1e-6)

    # (b) サリエンシー支配検出: stone 主材に 40% の高サリエンシー polished_andesite
    vol_sal = _make_wall(20, 10, block_id="minecraft:stone")
    for y in range(10):
        for x in range(8):
            vol_sal.set(Vec3(x, y, 1), BlockState.of("minecraft:polished_andesite"), CellAttributes(role="wall"))
    rep_sal = evaluate_texturing_quality(
        vol_sal,
        primary_block="minecraft:stone",
        texturing=TexturingParams(mix_intensity=0.40),
        block_index=idx,
    )
    assert rep_sal.details["visualSalienceShare"] > 0.48
    # 同比率の低サリエンシー材 (andesite) より明確に低い主材支配スコアになる
    vol_calm = _make_wall(20, 10, block_id="minecraft:stone")
    for y in range(10):
        for x in range(8):
            vol_calm.set(Vec3(x, y, 1), BlockState.of("minecraft:andesite"), CellAttributes(role="wall"))
    rep_calm = evaluate_texturing_quality(
        vol_calm,
        primary_block="minecraft:stone",
        texturing=TexturingParams(mix_intensity=0.40),
        block_index=idx,
    )
    assert rep_sal.primary_dominance_score < rep_calm.primary_dominance_score - 0.10


def test_verify_texturing_has_zero_private_visual_profile_references() -> None:
    texturing_path = Path(__file__).resolve().parents[2] / "python" / "worldforge" / "verify" / "texturing.py"
    source = texturing_path.read_text(encoding="utf-8")
    for forbidden in ("_VisualProfile", "_resolve_visual_profile", "_oriented_directionality_diff"):
        assert forbidden not in source, f"verify/texturing.py に非公開参照が残っています: {forbidden}"


# ---------------------------------------------------------------------------
# 4. Astra 重点監査 4 件の回帰テスト
# ---------------------------------------------------------------------------


def test_astra_regression_1_stage2_redistribution_converges_on_11_cell_counterexample() -> None:
    """Astra指摘1回帰: AB共通8・B専用2・A専用1、目標A=1/B=10の反例で全11セル割当て収束＆共有しきい値100%一致。"""
    st_prim = BlockState.of("minecraft:oak_planks")
    st_a = BlockState.of("minecraft:stripped_oak_log")
    st_b = BlockState.of("minecraft:stripped_oak_wood")
    attr = CellAttributes(role="wall", face="south")

    # psi_key 降順に AB 共通 8 セル (i=0..7), B 専用 2 セル (i=8..9), A 専用 1 セル (i=10)
    cells: list[_TexturingCellRecord] = []
    for i in range(11):
        psi_val = 1.0 - (i + 1) * 0.05
        phi_val = 0.99 - i * 0.01
        if i < 8:
            placeable = {st_a.id: st_a, st_b.id: st_b}
        elif i < 10:
            placeable = {st_b.id: st_b}
        else:
            placeable = {st_a.id: st_a}
        cells.append(
            _TexturingCellRecord(
                pos=Vec3(i, 0, 1),
                original=st_prim,
                attr=attr,
                source_id=f"c.{i}",
                phi_key=(phi_val, phi_val, 0, 1, i),
                psi_key=(psi_val, psi_val, 0, 1, i),
                primary_state=st_prim,
                placeable_vars=placeable,
            )
        )

    canonical_layers = [
        ("minecraft:oak_planks", 0.0),
        ("minecraft:stripped_oak_log", 1.0),
        ("minecraft:stripped_oak_wood", 10.0),
    ]
    tex = TexturingParams(mix_intensity=1.0, cluster_strength=0.5)
    assigned, cutoffs = _assign_texturing_monolithic_and_cutoffs(cells, canonical_layers, tex)

    # 全 11 セルが主材漏れゼロで割当て完了すること（A=9, B=2）
    assert all(st != st_prim for st in assigned)
    assert sum(1 for st in assigned if st == st_a) == 9
    assert sum(1 for st in assigned if st == st_b) == 2

    # 共有しきい値再生が一括適用と 100% ビット完全一致すること
    replayed = [
        _select_texturing_state_from_thresholds(cell, canonical_layers, [0.0, 1.0 / 11.0, 10.0 / 11.0], cutoffs)
        for cell in cells
    ]
    assert replayed == assigned


def test_astra_regression_2_deg_tier_never_inverted_by_visual_diff_and_consistent_across_modes() -> None:
    """Astra指摘2回帰: 大視覚差の低deg_tier材と小視覚差の高deg_tier材で風化段階が逆転せず、3経路で順序一貫。"""
    base_data = build_representative_blockdata_v3()
    sb_tpl = base_data["blocks"]["minecraft:stone_bricks"]

    def _clone(
        *,
        lightness: float,
        roughness: float,
        proc: float,
        comp: float,
        reg: float,
        bord: float,
        deg_kind: str,
    ) -> dict:
        entry = json.loads(json.dumps(sb_tpl))
        for f in ("up", "down", "north", "south", "west", "east"):
            entry["faces"][f]["median"] = [lightness, 0.0, 0.0]
        attrs = entry["attributes"]
        attrs["surfaceRoughness"] = roughness
        attrs["processingLevel"] = proc
        attrs["visualComplexity"] = comp
        attrs["patternRegularity"] = reg
        attrs["borderProminence"] = bord
        attrs["degradation"] = {"kind": deg_kind, "stage": "clean" if deg_kind == "none" else "moderate"}
        return entry

    synth_data = {
        **base_data,
        "blocks": {
            "minecraft:stone_bricks": _clone(
                lightness=0.55, roughness=0.50, proc=0.75, comp=0.45, reg=0.60, bord=0.40, deg_kind="none"
            ),
            # 大きな視覚差を持つ低 deg_tier (cracked = 0.30)
            "minecraft:cracked_stone_bricks": _clone(
                lightness=0.20, roughness=0.95, proc=0.10, comp=0.95, reg=0.05, bord=0.95, deg_kind="cracked"
            ),
            # 小さな視覚差の高 deg_tier (mossy = 0.78)
            "minecraft:mossy_stone_bricks": _clone(
                lightness=0.55, roughness=0.50, proc=0.75, comp=0.45, reg=0.60, bord=0.40, deg_kind="mossy"
            ),
            # 同 deg_tier=0 のカスタム非劣化層（勾配時は後半指定＝シード近傍を優先）
            "minecraft:stone": _clone(
                lightness=0.30, roughness=0.90, proc=0.15, comp=0.90, reg=0.10, bord=0.90, deg_kind="none"
            ),
            "minecraft:andesite": _clone(
                lightness=0.54, roughness=0.51, proc=0.74, comp=0.46, reg=0.59, bord=0.41, deg_kind="none"
            ),
        },
        "families": {},
    }
    synth_idx = BlockIndex.from_blockdata_v3(synth_data)

    # 共通ソートキーで常に mossy (deg_tier=0.78) が cracked (deg_tier=0.30) より高優先（値が小さい）
    for grad_on in (True, False):
        k_mossy = _stage2_priority_key(
            "minecraft:stone_bricks",
            "minecraft:mossy_stone_bricks",
            0,
            gradient_enabled=grad_on,
            block_index=synth_idx,
        )
        k_cracked = _stage2_priority_key(
            "minecraft:stone_bricks",
            "minecraft:cracked_stone_bricks",
            1,
            gradient_enabled=grad_on,
            block_index=synth_idx,
        )
        assert k_mossy < k_cracked

    # 勾配有効時の同 deg_tier=0 では明示指定順（後半 index=1 の andesite）が前半 index=0 の stone より高優先
    k_stone_grad = _stage2_priority_key(
        "minecraft:stone_bricks", "minecraft:stone", 0, gradient_enabled=True, block_index=synth_idx
    )
    k_and_grad = _stage2_priority_key(
        "minecraft:stone_bricks", "minecraft:andesite", 1, gradient_enabled=True, block_index=synth_idx
    )
    assert k_and_grad < k_stone_grad

    # 一括・共有しきい値・単一パスの全 3 経路で mossy が cracked より低 Y（シード近傍）に配置される
    tex = TexturingParams(
        mix_intensity=0.40,
        cluster_strength=0.60,
        cluster_size=7.0,
        gradient_strength=0.80,
        gradient_length=10.0,
        gradient_direction=GradientDirectionSpec(kind="ground_distance"),
    )
    shader = MaterialShader(
        name="deg_order_strict",
        rules=(
            MaterialLayerRule(
                name="wall",
                target_blocks=("minecraft:stone_bricks",),
                base_layers=(
                    ("minecraft:stone_bricks", 0.60),
                    ("minecraft:mossy_stone_bricks", 0.20),
                    ("minecraft:cracked_stone_bricks", 0.20),
                ),
                texturing=tex,
            ),
        ),
    )

    # 1) 一括適用
    vol_mono = _make_wall(24, 14, block_id="minecraft:stone_bricks")
    bounds = vol_mono.region
    thresholds = compute_rule_ratio_thresholds(vol_mono, shader, seed=5, ground_height=0, block_index=synth_idx)
    apply_material_shader(RegionTile(bounds, vol_mono, bounds), shader, seed=5, ground_height=0, block_index=synth_idx)

    # 2) 共有しきい値タイル再生
    vol_shared = _make_wall(24, 14, block_id="minecraft:stone_bricks")
    for x0 in (0, 12):
        core = AABB(Vec3(x0, 0, 0), Vec3(x0 + 11, 13, 2))
        sub = vol_shared.crop(core)
        apply_material_shader(
            RegionTile(core, sub, bounds),
            shader,
            seed=5,
            ground_height=0,
            ratio_thresholds=thresholds,
            block_index=synth_idx,
        )
        for p, (st, attr, sid) in _snapshot(sub, core).items():
            if st is not None:
                vol_shared.set(p, st, attr, source_id=sid)
    assert _snapshot(vol_shared, bounds) == _snapshot(vol_mono, bounds)

    # 3) 単一パスストリーミング
    vol_stream = _make_wall(24, 14, block_id="minecraft:stone_bricks")
    for x0 in (0, 12):
        core = AABB(Vec3(x0, 0, 0), Vec3(x0 + 11, 13, 2))
        sub = vol_stream.crop(core)
        apply_material_shader(
            RegionTile(core, sub, bounds),
            shader,
            seed=5,
            ground_height=0,
            ratio_thresholds=None,
            block_index=synth_idx,
        )
        for p, (st, attr, sid) in _snapshot(sub, core).items():
            if st is not None:
                vol_stream.set(p, st, attr, source_id=sid)

    for label, v in (("mono", vol_mono), ("shared", vol_shared), ("stream", vol_stream)):
        my = [y for y in range(14) for x in range(24) if v.get(Vec3(x, y, 1)).id == "minecraft:mossy_stone_bricks"]  # type: ignore[union-attr]
        cy = [y for y in range(14) for x in range(24) if v.get(Vec3(x, y, 1)).id == "minecraft:cracked_stone_bricks"]  # type: ignore[union-attr]
        assert my and cy, f"{label} で mossy/cracked が不足"
        assert sum(my) / len(my) < sum(cy) / len(cy), f"{label} で風化段階が逆転しました"


def test_astra_regression_3_canonical_side_appearance_pair_scoped_and_primary_consistent() -> None:
    """Astra指摘3回帰: 主材stripped_oak_logの木口昇格が一貫して主材扱い＋別樹種6面材存在でもペア単位正規化維持。"""
    idx = default_block_index("26.4.1")

    # (a) 主材が stripped_oak_log で、端セルが木口ガードにより stripped_oak_wood へ切替わった壁
    vol_prim = _make_wall(10, 6, block_id="minecraft:stripped_oak_log")
    for y in range(6):
        for x in range(10):
            if x in (0, 9):
                vol_prim.set(
                    Vec3(x, y, 1),
                    BlockState.parse("minecraft:stripped_oak_wood[axis=x]"),
                    CellAttributes(role="wall", face="south"),
                )
            else:
                vol_prim.set(
                    Vec3(x, y, 1),
                    BlockState.parse("minecraft:stripped_oak_log[axis=x]"),
                    CellAttributes(role="wall", face="south"),
                )
    rep_prim = evaluate_texturing_quality(
        vol_prim,
        primary_block="minecraft:stripped_oak_log",
        target_weights={"minecraft:stripped_oak_log": 1.0},
        block_index=idx,
    )
    assert rep_prim.actual_mix_ratio == 0.0
    assert rep_prim.isolated_cells == ()
    assert rep_prim.total_variation_distance == 0.0
    assert rep_prim.details["visualSalienceShare"] == 0.0
    assert rep_prim.details["heterogeneousEdges"] == 0

    # (b) target_weights に別樹種 6 面材 (stripped_spruce_wood) が含まれても oak ペア正規化を維持
    vol_other = _make_wall(10, 6, block_id="minecraft:oak_planks")
    vol_other.set(Vec3(0, 3, 1), BlockState.parse("minecraft:stripped_oak_wood[axis=x]"), CellAttributes(role="wall"))
    vol_other.set(Vec3(1, 3, 1), BlockState.parse("minecraft:stripped_oak_log[axis=x]"), CellAttributes(role="wall"))
    vol_other.set(Vec3(5, 3, 1), BlockState.parse("minecraft:stripped_spruce_wood[axis=x]"), CellAttributes(role="wall"))
    vol_other.set(Vec3(6, 3, 1), BlockState.parse("minecraft:stripped_spruce_wood[axis=x]"), CellAttributes(role="wall"))
    rep_other = evaluate_texturing_quality(
        vol_other,
        primary_block="minecraft:oak_planks",
        target_weights={
            "minecraft:oak_planks": 56.0 / 60.0,
            "minecraft:stripped_oak_log": 2.0 / 60.0,
            "minecraft:stripped_spruce_wood": 2.0 / 60.0,
        },
        block_index=idx,
    )
    assert rep_other.total_variation_distance == pytest.approx(0.0, abs=1e-6)
    assert rep_other.isolated_cells == ()

    # (c) 同一ペアの両方 (stripped_oak_log と stripped_oak_wood) が個別明示された場合のみペア正規化を解除
    rep_split = evaluate_texturing_quality(
        vol_other,
        primary_block="minecraft:oak_planks",
        target_weights={
            "minecraft:oak_planks": 56.0 / 60.0,
            "minecraft:stripped_oak_log": 2.0 / 60.0,
            "minecraft:stripped_oak_wood": 0.0001,
            "minecraft:stripped_spruce_wood": 2.0 / 60.0,
        },
        block_index=idx,
    )
    assert rep_split.total_variation_distance is not None and rep_split.total_variation_distance > 0.01


def test_astra_regression_4_material_shader_rejects_duplicate_rule_names() -> None:
    """Astra指摘4回帰: 同名ルールを持つ MaterialShader 構築が WorldForgeError で拒否されること。"""
    rule_a = MaterialLayerRule(
        name="dup_wall",
        target_blocks=("minecraft:stone_bricks",),
        base_layers=(("minecraft:stone_bricks", 0.7), ("minecraft:stone", 0.3)),
    )
    rule_b = MaterialLayerRule(
        name="dup_wall",
        target_blocks=("minecraft:cobblestone",),
        base_layers=(("minecraft:cobblestone", 0.7), ("minecraft:andesite", 0.3)),
    )
    with pytest.raises(WorldForgeError, match="重複"):
        MaterialShader(name="dup_shader", rules=(rule_a, rule_b))
