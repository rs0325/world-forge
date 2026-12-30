"""属性ベース・ブロック選択エンジン（Hard Constraints × Soft Constraints）の単体・ベンチマーク検証。

代表データ（オフライン高速）およびローカルキャッシュ済み実 MC 26.4.1 JAR データの双方で
5 ベンチマーク・HardConstraints 全項目・属性同一性・後方互換性を検証する。
"""

from __future__ import annotations

import os
from dataclasses import replace
from functools import cache
from pathlib import Path
from typing import Any

import pytest

from worldforge.blockdata import (
    MATERIAL_SIMILARITY,
    TEXTURE_SIMILARITY,
    BlockIndex,
    BlockSelectionQuery,
    HardConstraints,
    SearchQuery,
    SoftConstraints,
    SoftWeights,
    build_representative_blockdata_v3,
    build_sidecar,
    classify_blocks,
    convert_blocks,
    extract_faces_from_client_jar,
    extract_semantic_attributes,
    representative_block_index,
    validate_blockdata_v3,
)
from worldforge.blockdata.classification import read_block_tags
from worldforge.blockdata.index import default_block_index
import worldforge.ir  # noqa: F401  # verify -> ir 循環初期化回避
from worldforge.model.block import BlockState
from worldforge.model.errors import WorldForgeError
from worldforge.model.vec import Vec3
from worldforge.storage import BlockVolume
from worldforge.verify.semantic import detect_forbidden_blocks


def _mc26_cache_paths() -> tuple[Path, Path, Path] | None:
    local_app = os.environ.get("LOCALAPPDATA")
    if not local_app:
        return None
    base = Path(local_app) / "worldforge" / "cache"
    client_jar = base / "jars" / "client-26.4.1.jar"
    server_jar = base / "jars" / "server-26.4.1.jar"
    blocks_json = base / "reports_26_4_1" / "reports" / "blocks.json"
    if client_jar.is_file() and server_jar.is_file() and blocks_json.is_file():
        return client_jar, server_jar, blocks_json
    return None


@cache
def _load_real_mc26_blockdata_and_index() -> tuple[dict[str, Any], BlockIndex] | None:
    paths = _mc26_cache_paths()
    if paths is None:
        return None
    client_jar, server_jar, blocks_json = paths
    blocks = convert_blocks(blocks_json)
    block_tags = read_block_tags(server_jar)
    families = classify_blocks(blocks, block_tags=block_tags)
    sidecars = build_sidecar({"blocks": blocks})
    for block_id, sc in sidecars.items():
        blocks[block_id].update(sc)
    faces = extract_faces_from_client_jar(client_jar, blocks)
    for block_id, face_colors in faces.items():
        blocks[block_id]["faces"] = face_colors

    data: dict[str, Any] = {
        "schemaVersion": "worldforge.blockdata.v3",
        "minecraftVersion": "26.4.1",
        "dataVersion": 5141,
        "blocks": blocks,
        "blockTags": {tag: sorted(members) for tag, members in block_tags.items()},
        "families": families,
        "physicalShapes": {},
    }
    validate_blockdata_v3(data)
    return data, BlockIndex.from_blockdata_v3(data)


def _rank_map(candidates: tuple[Any, ...]) -> dict[str, int]:
    return {c.block_id: idx for idx, c in enumerate(candidates)}


def _score_map(candidates: tuple[Any, ...]) -> dict[str, float]:
    return {c.block_id: c.score for c in candidates}


@pytest.mark.parametrize(
    ("usage", "penalties"),
    [
        ("roof", (0.0, 0.14, 0.22)),
        ("trim", (0.0, 0.14, 0.22)),
        ("wall", (0.0, 0.09, 0.11)),
        ("foundation", (0.0, 0.09, 0.11)),
        ("decor", (0.0, 0.0, 0.05)),
        *((usage, (0.0, 0.0, 0.0)) for usage in ("floor", "ceiling", "terrain", "glazing", None)),
    ],
)
def test_family_shape_penalty_by_usage(usage, penalties) -> None:
    index = default_block_index("26.4.1")
    record = index.get("minecraft:stone_bricks")
    assert record is not None
    for shapes, penalty in zip((("stairs", "slab", "wall"), ("slab",), ()), penalties, strict=True):
        variants = {shape: record.family_variants[shape] for shape in ("full", *shapes)}
        candidate, = BlockIndex(index.version, (replace(record, family_variants=variants),)).select(
            BlockSelectionQuery(soft=SoftConstraints(usage=usage, weights=SoftWeights(usage=0.0)))
        )
        assert candidate.score_breakdown.get("family_shape_penalty", 0.0) == pytest.approx(penalty)
        assert candidate.score == pytest.approx(1.0 - penalty)


def test_family_shape_penalty_ranks_before_limit_without_masking_strong_color_match() -> None:
    index = default_block_index("26.4.1")
    smooth = index.get("minecraft:smooth_stone")
    bricks = index.get("minecraft:stone_bricks")
    assert smooth is not None and bricks is not None
    smooth_color = smooth.face_oklab["side"]
    bricks_color = bricks.face_oklab["side"]
    target = tuple(0.75 * a + 0.25 * b for a, b in zip(smooth_color, bricks_color, strict=True))
    soft = SoftConstraints(usage="roof", material="stone", target_oklab=target)
    query = BlockSelectionQuery(hard=HardConstraints(shapes=("full",)), soft=soft, limit=1)
    allowed = {smooth.block_id, bricks.block_id}.__contains__
    assert index.select(query, allowed=allowed)[0].block_id == bricks.block_id

    narrow_color = replace(soft, target_oklab=smooth_color, color_sigma=0.02)
    assert index.select(replace(query, soft=narrow_color), allowed=allowed)[0].block_id == smooth.block_id


def _score_single_block(
    index: BlockIndex,
    block_id: str,
    soft: SoftConstraints,
) -> float:
    """同一 SoftConstraints を用いて指定ブロックの総合スコアを直接算出する。"""
    rec = index.get(block_id)
    assert rec is not None, f"{block_id} がインデックスに存在しません"
    single = BlockIndex(index.version, (rec,))
    res = single.select(
        BlockSelectionQuery(
            hard=HardConstraints(
                require_self_supporting=False,
                forbid_gravity=False,
                forbid_replaceable=False,
                allow_translucent=True,
                allow_fantasy=True,
            ),
            soft=soft,
            limit=1,
        )
    )
    assert len(res) == 1
    return res[0].score


def _assert_five_benchmarks(index: BlockIndex) -> None:
    # ------------------------------------------------------------------
    # Benchmark 1: 金属・白色 -> iron_block > white_concrete > white_wool
    #              かつ gold_block が white_wool より下位（同一 SoftConstraints 直接比較）
    # ------------------------------------------------------------------
    b1_soft = SoftConstraints(material="metal", target_color="white")
    b1_all = index.select(
        BlockSelectionQuery(
            hard=HardConstraints(shapes=("full",)),
            soft=b1_soft,
            limit=50,
        )
    )
    b1_scores = _score_map(b1_all)
    assert "minecraft:iron_block" in b1_scores
    assert "minecraft:white_concrete" in b1_scores
    assert "minecraft:white_wool" in b1_scores
    s_gold = b1_scores.get("minecraft:gold_block", _score_single_block(index, "minecraft:gold_block", b1_soft))
    assert b1_scores["minecraft:iron_block"] > b1_scores["minecraft:white_concrete"]
    assert b1_scores["minecraft:white_concrete"] > b1_scores["minecraft:white_wool"]
    assert b1_scores["minecraft:white_wool"] > s_gold

    # ------------------------------------------------------------------
    # Benchmark 2: 銅・劣化 -> waxed_weathered_copper / weathered_copper /
    #              waxed_exposed_copper > orange_wool
    #              (degraded / weathered 双方、prefer_waxed=True/False 検証)
    # ------------------------------------------------------------------
    b2_deg_soft = SoftConstraints(
        material="metal",
        sub_material="copper",
        degradation="degraded",
        prefer_waxed=True,
    )
    b2_degraded_waxed = index.select(
        BlockSelectionQuery(
            hard=HardConstraints(shapes=("full",)),
            soft=b2_deg_soft,
            limit=50,
        )
    )
    s_b2_deg = _score_map(b2_degraded_waxed)
    assert "minecraft:waxed_weathered_copper" in s_b2_deg
    assert "minecraft:weathered_copper" in s_b2_deg
    assert "minecraft:waxed_exposed_copper" in s_b2_deg
    assert s_b2_deg["minecraft:waxed_weathered_copper"] > s_b2_deg["minecraft:weathered_copper"]
    s_orange_wool = s_b2_deg.get(
        "minecraft:orange_wool",
        _score_single_block(index, "minecraft:orange_wool", b2_deg_soft),
    )
    assert s_b2_deg["minecraft:waxed_weathered_copper"] > s_orange_wool
    assert s_b2_deg["minecraft:weathered_copper"] > s_orange_wool
    assert s_b2_deg["minecraft:waxed_exposed_copper"] > s_orange_wool

    b2_weathered_waxed = index.select(
        BlockSelectionQuery(
            hard=HardConstraints(shapes=("full",)),
            soft=SoftConstraints(
                material="metal",
                sub_material="copper",
                degradation="weathered",
                prefer_waxed=True,
            ),
            limit=50,
        )
    )
    s_b2_w_true = _score_map(b2_weathered_waxed)
    assert s_b2_w_true["minecraft:waxed_weathered_copper"] > s_b2_w_true["minecraft:weathered_copper"]

    b2_weathered_unwaxed = index.select(
        BlockSelectionQuery(
            hard=HardConstraints(shapes=("full",)),
            soft=SoftConstraints(
                material="metal",
                sub_material="copper",
                degradation="weathered",
                prefer_waxed=False,
            ),
            limit=50,
        )
    )
    s_b2_w_false = _score_map(b2_weathered_unwaxed)
    assert s_b2_w_false["minecraft:weathered_copper"] > s_b2_w_false["minecraft:waxed_weathered_copper"]

    # ------------------------------------------------------------------
    # Benchmark 3: 金属・白色・赤錆 (degradation="red_rust") -> 空にならず
    #              iron_block > white_concrete > white_wool
    #              かつ score_breakdown["degradation"] == 0.0
    # ------------------------------------------------------------------
    b3 = index.select(
        BlockSelectionQuery(
            hard=HardConstraints(shapes=("full",)),
            soft=SoftConstraints(
                material="metal",
                target_color="white",
                degradation="red_rust",
            ),
            limit=50,
        )
    )
    assert len(b3) > 0
    assert all(c.score_breakdown["degradation"] == 0.0 for c in b3)
    s_b3 = _score_map(b3)
    assert s_b3["minecraft:iron_block"] > s_b3["minecraft:white_concrete"]
    assert s_b3["minecraft:white_concrete"] > s_b3["minecraft:white_wool"]

    # ------------------------------------------------------------------
    # Benchmark 4: 黒色・屋根・石材 -> ブラックストーン系 > black_wool
    #              gilded_blackstone は引き続き NETHER 除外（同一 SoftConstraints 直接比較）
    # ------------------------------------------------------------------
    b4_soft = SoftConstraints(
        target_color="black",
        usage="roof",
        material="stone",
    )
    b4 = index.select(
        BlockSelectionQuery(
            hard=HardConstraints(shapes=("full", "stairs", "slab")),
            soft=b4_soft,
            limit=50,
        )
    )
    s_b4 = _score_map(b4)
    assert "minecraft:gilded_blackstone" not in s_b4
    blackstone_family = (
        "minecraft:blackstone",
        "minecraft:blackstone_stairs",
        "minecraft:blackstone_slab",
        "minecraft:polished_blackstone",
        "minecraft:polished_blackstone_bricks",
        "minecraft:polished_blackstone_brick_stairs",
        "minecraft:polished_blackstone_brick_slab",
    )
    found_blackstones = [bid for bid in blackstone_family if bid in s_b4]
    assert len(found_blackstones) >= 5
    s_black_wool = s_b4.get(
        "minecraft:black_wool",
        _score_single_block(index, "minecraft:black_wool", b4_soft),
    )
    for bid in found_blackstones:
        assert s_b4[bid] > s_black_wool

    # ------------------------------------------------------------------
    # Benchmark 5: 濃灰色・壁・石材・レンガ -> deepslate_bricks > polished_blackstone_bricks
    # ------------------------------------------------------------------
    b5 = index.select(
        BlockSelectionQuery(
            hard=HardConstraints(shapes=("full",)),
            soft=SoftConstraints(
                target_color="dark_gray",
                usage="wall",
                material="stone",
                texture="brick",
            ),
            limit=50,
        )
    )
    s_b5 = _score_map(b5)
    assert "minecraft:deepslate_bricks" in s_b5
    assert "minecraft:polished_blackstone_bricks" in s_b5
    assert s_b5["minecraft:deepslate_bricks"] > s_b5["minecraft:polished_blackstone_bricks"]


# ---------------------------------------------------------------------------
# 1. 代表データでの 5 ベンチマーク・ブラックストーン意味検証・top50 互換検証
# ---------------------------------------------------------------------------


def test_five_benchmarks_on_representative_index() -> None:
    index = representative_block_index()
    _assert_five_benchmarks(index)


def test_blackstone_building_allowed_and_gilded_blackstone_still_nether() -> None:
    vol = BlockVolume()
    building_blackstones = (
        "minecraft:blackstone",
        "minecraft:blackstone_stairs[facing=north,half=bottom,shape=straight]",
        "minecraft:blackstone_slab[type=bottom]",
        "minecraft:polished_blackstone",
        "minecraft:polished_blackstone_bricks",
        "minecraft:polished_blackstone_brick_stairs[facing=north,half=bottom,shape=straight]",
        "minecraft:polished_blackstone_brick_slab[type=bottom]",
        "minecraft:chiseled_polished_blackstone",
        "minecraft:cracked_polished_blackstone_bricks",
    )
    for i, state_str in enumerate(building_blackstones):
        vol.set(Vec3(i, 0, 0), BlockState.parse(state_str))

    assert detect_forbidden_blocks(vol) == []

    # gilded_blackstone は引き続き NETHER 除外
    vol_gilded = BlockVolume()
    vol_gilded.set(Vec3(0, 0, 0), BlockState.parse("minecraft:gilded_blackstone"))
    violations = detect_forbidden_blocks(vol_gilded)
    assert len(violations) == 1
    assert violations[0].code == "FORBIDDEN_BLOCK_POLICY"
    assert "NETHER" in violations[0].message


def test_representative_nether_bricks_stays_within_top50_and_legacy_cache_compat() -> None:
    index = representative_block_index()
    with_fantasy = [c.block_id for c in index.search(SearchQuery(allow_fantasy=True, limit=50))]
    assert "minecraft:nether_bricks" in with_fantasy
    assert with_fantasy.index("minecraft:nether_bricks") < 50

    # 旧キャッシュ（attributes キーなし＋通常ブラックストーン系に旧 NETHER タグが残存）でも
    # BlockIndex.from_blockdata_v3 が現行 sidecar 規則と整合させて正常構築・選択できる
    legacy_data = build_representative_blockdata_v3()
    for bid, entry in legacy_data["blocks"].items():
        entry.pop("attributes", None)
        if "blackstone" in bid:
            entry["contextTags"] = ["NETHER"]
    validate_blockdata_v3(legacy_data)
    legacy_index = BlockIndex.from_blockdata_v3(legacy_data)

    bs_rec = legacy_index.get("minecraft:polished_blackstone_bricks")
    assert bs_rec is not None
    assert "NETHER" not in bs_rec.context_tags
    assert "BUILDING_STANDARD" in bs_rec.context_tags

    gilded_rec = legacy_index.get("minecraft:gilded_blackstone")
    assert gilded_rec is not None
    assert "NETHER" in gilded_rec.context_tags

    _assert_five_benchmarks(legacy_index)


# ---------------------------------------------------------------------------
# 2. HardConstraints 全項目の厳格フィルタ検証・行列対称性・異常入力検証
# ---------------------------------------------------------------------------


def test_hard_constraints_strict_filtering() -> None:
    index = representative_block_index()

    # shapes
    stairs_only = index.select(
        BlockSelectionQuery(hard=HardConstraints(shapes=("stairs",)), limit=50)
    )
    assert stairs_only and all(c.shape == "stairs" for c in stairs_only)

    # required_provided_support: up=full -> stone_bricks は通過、oak_fence / oak_slab(default=bottom) は除外
    up_full = {
        c.block_id
        for c in index.select(
            BlockSelectionQuery(
                hard=HardConstraints(required_provided_support={"up": "full"}),
                limit=50,
            )
        )
    }
    assert "minecraft:stone_bricks" in up_full
    assert "minecraft:oak_fence" not in up_full
    assert "minecraft:oak_slab" not in up_full

    # required_provided_support: up=center -> oak_fence / cobblestone_wall も通過
    up_center = {
        c.block_id
        for c in index.select(
            BlockSelectionQuery(
                hard=HardConstraints(
                    shapes=("fence", "wall"),
                    required_provided_support={"up": "center"},
                ),
                limit=50,
            )
        )
    }
    assert "minecraft:oak_fence" in up_center
    assert "minecraft:cobblestone_wall" in up_center

    # available_support + require_self_supporting=False
    center_down = {
        c.block_id
        for c in index.select(
            BlockSelectionQuery(
                hard=HardConstraints(
                    shapes=("carpet", "door", "full"),
                    require_self_supporting=False,
                    available_support="center_down",
                ),
                soft=SoftConstraints(target_color="white"),
                limit=50,
            )
        )
    }
    assert "minecraft:white_carpet" in center_down
    assert "minecraft:oak_door" not in center_down

    center_down_torch = {
        c.block_id
        for c in index.select(
            BlockSelectionQuery(
                hard=HardConstraints(
                    require_self_supporting=False,
                    available_support="center_down",
                ),
                soft=SoftConstraints(material="light"),
                limit=50,
            )
        )
    }
    assert "minecraft:torch" in center_down_torch

    rigid_down = {
        c.block_id
        for c in index.select(
            BlockSelectionQuery(
                hard=HardConstraints(
                    require_self_supporting=False,
                    available_support="rigid_down",
                    forbid_multiblock=False,
                ),
                limit=50,
            )
        )
    }
    assert "minecraft:oak_door" in rigid_down

    # forbid_multiblock=True で door 除外
    no_multi = {
        c.block_id
        for c in index.select(
            BlockSelectionQuery(
                hard=HardConstraints(
                    require_self_supporting=False,
                    available_support="rigid_down",
                    forbid_multiblock=True,
                ),
                limit=50,
            )
        )
    }
    assert "minecraft:oak_door" not in no_multi

    # available_support="none" では torch/carpet が除外される
    no_support = {
        c.block_id
        for c in index.select(
            BlockSelectionQuery(
                hard=HardConstraints(
                    require_self_supporting=False,
                    available_support="none",
                ),
                limit=50,
            )
        )
    }
    assert "minecraft:torch" not in no_support
    assert "minecraft:white_carpet" not in no_support
    assert "minecraft:stone_bricks" in no_support

    # required_properties
    has_waterlogged_half = index.select(
        BlockSelectionQuery(
            hard=HardConstraints(required_properties=("facing", "half", "waterlogged")),
            limit=50,
        )
    )
    assert has_waterlogged_half
    for c in has_waterlogged_half:
        rec = index.get(c.block_id)
        assert rec is not None
        assert {"facing", "half", "waterlogged"}.issubset(rec.properties.keys())

    # allow_translucent (default False) / only_translucent
    default_opaque = index.select(BlockSelectionQuery(limit=50))
    assert all(not c.translucent for c in default_opaque)

    translucent_only = index.select(
        BlockSelectionQuery(
            hard=HardConstraints(allow_translucent=True, only_translucent=True),
            limit=50,
        )
    )
    assert translucent_only and all(c.translucent for c in translucent_only)
    assert any(c.block_id == "minecraft:blue_stained_glass" for c in translucent_only)

    # allow_fantasy / include_tags
    fantasy_ids = {
        c.block_id
        for c in index.select(
            BlockSelectionQuery(
                hard=HardConstraints(allow_fantasy=True, include_tags=("NETHER",)),
                limit=50,
            )
        )
    }
    assert "minecraft:nether_bricks" in fantasy_ids
    assert "minecraft:gilded_blackstone" in fantasy_ids

    # 異常入力検証
    with pytest.raises(WorldForgeError):
        index.select(
            BlockSelectionQuery(
                soft=SoftConstraints(target_hex="#FFFFFF", target_color="white")
            )
        )
    with pytest.raises(WorldForgeError):
        index.select(
            BlockSelectionQuery(
                soft=SoftConstraints(weights=SoftWeights(color=-0.1))
            )
        )
    with pytest.raises(WorldForgeError):
        index.select(
            BlockSelectionQuery(
                hard=HardConstraints(required_provided_support={"invalid": "full"})
            )
        )
    # 極小/極大/非正 color_sigma はアンダーフロー・ゼロ除算・オーバーフロー前に明示拒否
    for bad_sigma in (1e-200, 1e200, 0.0, -0.1, float("nan"), float("inf")):
        with pytest.raises(WorldForgeError):
            index.select(
                BlockSelectionQuery(
                    soft=SoftConstraints(target_color="white", color_sigma=bad_sigma)
                )
            )


def test_similarity_matrices_are_symmetric_and_bounded() -> None:
    for matrix in (MATERIAL_SIMILARITY, TEXTURE_SIMILARITY):
        for (a, b), val in matrix.items():
            assert (b, a) in matrix
            assert matrix[(b, a)] == val
            assert 0.0 <= val <= 1.0


# ---------------------------------------------------------------------------
# 3. 実 MC 26.4.1 JAR キャッシュデータでの 5 ベンチマーク・属性同一性検証
# ---------------------------------------------------------------------------


def test_five_benchmarks_and_attribute_parity_on_real_mc26_jar() -> None:
    loaded = _load_real_mc26_blockdata_and_index()
    if loaded is None:
        pytest.skip("キャッシュ済み実 MC 26.4.1 JAR / reports がローカルに存在しません")
    real_data, real_index = loaded
    assert len(real_index) >= 1300

    # 1. 全 1,311+ ブロックで 5 ベンチマーク通過
    _assert_five_benchmarks(real_index)

    # 2. 実 JAR 生成と代表生成で extract_semantic_attributes の同一性を検証
    rep_data = build_representative_blockdata_v3()
    for block_id, rep_entry in rep_data["blocks"].items():
        if block_id not in real_data["blocks"]:
            continue
        real_entry = real_data["blocks"][block_id]
        # 同一入力に対して 100% 同一の属性辞書を生成する
        recomputed = extract_semantic_attributes(block_id, real_entry, real_data["families"])
        assert real_entry["attributes"] == recomputed
        # 代表データと実 JAR データで subMaterial / texture / degradation が完全一致する
        assert rep_entry["attributes"]["subMaterial"] == real_entry["attributes"]["subMaterial"], block_id
        assert rep_entry["attributes"]["texture"] == real_entry["attributes"]["texture"], block_id
        assert rep_entry["attributes"]["degradation"] == real_entry["attributes"]["degradation"], block_id

    # 3. 実 JAR の重力・置換可能・壁掛けブロックで HardConstraints を厳格検証
    # forbid_gravity=True (default) vs False
    gravity_excluded = {
        c.block_id
        for c in real_index.select(
            BlockSelectionQuery(
                hard=HardConstraints(require_self_supporting=False, forbid_gravity=True),
                soft=SoftConstraints(target_color="beige", material="sand"),
                limit=50,
            )
        )
    }
    assert "minecraft:sand" not in gravity_excluded
    assert "minecraft:gravel" not in gravity_excluded

    gravity_allowed = {
        c.block_id
        for c in real_index.select(
            BlockSelectionQuery(
                hard=HardConstraints(
                    require_self_supporting=False,
                    forbid_gravity=False,
                    available_support="rigid_down",
                ),
                soft=SoftConstraints(target_color="beige", material="sand"),
                limit=50,
            )
        )
    }
    assert "minecraft:sand" in gravity_allowed

    # forbid_replaceable=True vs False
    repl_excluded = {
        c.block_id
        for c in real_index.select(
            BlockSelectionQuery(
                hard=HardConstraints(
                    require_self_supporting=False,
                    forbid_replaceable=True,
                    shapes=("full", "plant"),
                ),
                soft=SoftConstraints(material="plant", target_color="green"),
                limit=50,
            )
        )
    }
    assert "minecraft:short_grass" not in repl_excluded

    # available_support="full_side" -> wall_torch は許可、torch は除外
    full_side_ids = {
        c.block_id
        for c in real_index.select(
            BlockSelectionQuery(
                hard=HardConstraints(
                    require_self_supporting=False,
                    available_support="full_side",
                ),
                soft=SoftConstraints(material="light", target_color="yellow"),
                limit=50,
            )
        )
    }
    assert "minecraft:wall_torch" in full_side_ids
    assert "minecraft:torch" not in full_side_ids
