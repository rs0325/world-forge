"""BlockData v3 視覚・質感 9 属性、2D テクスチャ解析、同梱 26.4.1 数値テーブル、動的重み付けの単体テスト。"""

from __future__ import annotations

import json
import math
import struct
import zlib
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest

from worldforge.blockdata import (
    DIRECTIONALITY_KINDS,
    THEME_NAMES,
    VISUAL_ATTRIBUTE_SOURCES,
    VISUAL_ATTRIBUTES_SCHEMA_VERSION,
    BlockIndex,
    BlockSelectionQuery,
    HardConstraints,
    SoftConstraints,
    SoftWeights,
    aggregate_face_texture_features,
    build_representative_blockdata_v3,
    bundled_visual_attributes_path,
    classify_blocks,
    compose_measured_visual_attributes,
    compute_theme_affinity,
    estimate_visual_attributes,
    extract_2d_texture_features,
    extract_face_visual_features_from_client_jar,
    extract_faces_and_visual_features_from_client_jar,
    extract_semantic_attributes,
    load_bundled_visual_attributes,
    normalize_texture_frame,
    representative_block_index,
    resolve_dynamic_soft_weights,
    resolve_effective_color_sigma,
    validate_blockdata_v3,
)
from worldforge.blockdata.colors import _decode_png_rgba_01_pure
from worldforge.model.errors import WorldForgeError

REPO_ROOT = Path(__file__).resolve().parents[2]
SCHEMA_V3_PATH = REPO_ROOT / "data" / "schemas" / "blockdata_v3.schema.json"


# ---------------------------------------------------------------------------
# 1. 同梱 26.4.1 数値統計 JSON 上の定量的分離テスト
# ---------------------------------------------------------------------------


def test_bundled_26_4_1_table_structure_and_quantitative_separation() -> None:
    json_path = bundled_visual_attributes_path("26.4.1")
    assert json_path.is_file()
    raw = json.loads(json_path.read_text(encoding="utf-8"))
    assert raw["schemaVersion"] == VISUAL_ATTRIBUTES_SCHEMA_VERSION
    assert raw["minecraftVersion"] == "26.4.1"
    assert raw["blockCount"] >= 1300
    assert raw["measuredCount"] >= 1000
    assert raw["measuredCount"] + raw["estimatedCount"] == raw["blockCount"]

    # Mojang 画像・モデル資産が含まれていないこと（数値統計と source のみ）
    allowed_keys = {
        "processingLevel",
        "patternRegularity",
        "surfaceRoughness",
        "patternScale",
        "directionality",
        "visualComplexity",
        "metallicGloss",
        "borderProminence",
        "themeAffinity",
        "visualAttributeSource",
    }
    mc_ver, blocks = load_bundled_visual_attributes("26.4.1")
    assert mc_ver == "26.4.1"
    for bid, entry in blocks.items():
        assert set(entry.keys()) == allowed_keys, bid
        assert entry["visualAttributeSource"] in VISUAL_ATTRIBUTE_SOURCES
        assert entry["directionality"]["kind"] in DIRECTIONALITY_KINDS

    sb = blocks["minecraft:stone_bricks"]
    cobble = blocks["minecraft:cobblestone"]
    andesite = blocks["minecraft:andesite"]
    polished = blocks["minecraft:polished_andesite"]
    ds_bricks = blocks["minecraft:deepslate_bricks"]
    white_conc = blocks["minecraft:white_concrete"]
    oak_planks = blocks["minecraft:oak_planks"]
    oak_log = blocks["minecraft:oak_log"]

    for entry in (sb, cobble, andesite, polished, ds_bricks, white_conc, oak_planks, oak_log):
        assert entry["visualAttributeSource"] == "measured"

    # processingLevel: 自然岩 < 丸石 < レンガ < 磨き
    assert andesite["processingLevel"] < cobble["processingLevel"]
    assert cobble["processingLevel"] < sb["processingLevel"]
    assert sb["processingLevel"] < polished["processingLevel"]
    assert cobble["processingLevel"] < ds_bricks["processingLevel"]

    # patternRegularity: レンガ・板材・磨き > 丸石・自然安山岩・無地コンクリート
    assert sb["patternRegularity"] > cobble["patternRegularity"] + 0.35
    assert ds_bricks["patternRegularity"] > cobble["patternRegularity"] + 0.35
    assert sb["patternRegularity"] > andesite["patternRegularity"] + 0.35
    assert polished["patternRegularity"] > andesite["patternRegularity"] + 0.35
    assert oak_planks["patternRegularity"] > white_conc["patternRegularity"] + 0.50

    # surfaceRoughness: 丸石 > 安山岩 > 磨き安山岩 > 無地コンクリート
    assert cobble["surfaceRoughness"] > andesite["surfaceRoughness"]
    assert andesite["surfaceRoughness"] > polished["surfaceRoughness"]
    assert polished["surfaceRoughness"] > white_conc["surfaceRoughness"]

    # borderProminence: 縁取りの強い磨き安山岩 > シームレスな安山岩・無地コンクリート
    assert polished["borderProminence"] > andesite["borderProminence"] + 0.30
    assert polished["borderProminence"] > white_conc["borderProminence"] + 0.40

    # directionality: 水平（板材/石レンガ）・垂直（丸太）・格子（磨き安山岩）・等方（丸石/安山岩）
    assert oak_planks["directionality"]["kind"] == "horizontal"
    assert sb["directionality"]["kind"] == "horizontal"
    assert oak_log["directionality"]["kind"] == "vertical"
    assert polished["directionality"]["kind"] == "grid"
    assert cobble["directionality"]["kind"] == "isotropic"
    assert andesite["directionality"]["kind"] == "isotropic"

    # 銅酸化 4 段階: metallicGloss が酸化進行に伴い厳密単調減少
    c0 = blocks["minecraft:copper_block"]
    c1 = blocks["minecraft:exposed_copper"]
    c2 = blocks["minecraft:weathered_copper"]
    c3 = blocks["minecraft:oxidized_copper"]
    assert c0["metallicGloss"] > c1["metallicGloss"] > c2["metallicGloss"] > c3["metallicGloss"]
    assert c0["metallicGloss"] > sb["metallicGloss"] + 0.35


# ---------------------------------------------------------------------------
# 2. アニメーション PNG・単色・透過のエッジケーステスト
# ---------------------------------------------------------------------------


def test_animation_frame_slicing_solid_color_and_transparency_edge_cases() -> None:
    # 2-1. 縦長アニメーション PNG (64x16): フレーム 0 のみ切り出し、後続フレームに影響されない
    frame0 = np.zeros((16, 16, 4), dtype=np.uint8)
    for y in range(16):
        val = 210 if (y % 4 == 0) else 110
        frame0[y, :, :3] = (val, val, val)
        frame0[y, :, 3] = 255
    anim_strip = np.zeros((64, 16, 4), dtype=np.uint8)
    anim_strip[:16, :, :] = frame0
    # フレーム 1..3 はまったく異なるノイズを詰める
    rng = np.random.default_rng(42)
    anim_strip[16:, :, :3] = rng.integers(0, 256, size=(48, 16, 3), dtype=np.uint8)
    anim_strip[16:, :, 3] = 255

    sliced, mask = normalize_texture_frame(anim_strip)
    assert sliced.shape == (16, 16, 4)
    assert mask.shape == (16, 16)
    f_single = extract_2d_texture_features(frame0)
    f_anim = extract_2d_texture_features(anim_strip)
    assert f_single is not None and f_anim is not None
    assert f_anim == f_single
    assert f_anim["directionality"]["kind"] == "horizontal"
    assert f_anim["patternRegularity"] > 0.5

    # 2-2. 単色（分散 0）: ゼロ除算や NaN/Inf を起こさず安全に 0.0 / isotropic を返す
    solid = np.full((16, 16, 4), 180, dtype=np.uint8)
    solid[:, :, 3] = 255
    f_solid = extract_2d_texture_features(solid)
    assert f_solid is not None
    assert f_solid["patternRegularity"] == 0.0
    assert f_solid["surfaceRoughness"] == 0.0
    assert f_solid["patternScale"] == 0.0
    assert f_solid["borderProminence"] == 0.0
    assert f_solid["directionality"] == {"kind": "isotropic", "strength": 0.0}
    for key in ("patternRegularity", "surfaceRoughness", "patternScale", "visualComplexity", "rawGloss", "borderProminence"):
        assert math.isfinite(f_solid[key])

    # 2-3. 全透過 / 可視画素不足: None を返し、集約関数は source="estimated" へフォールバック
    transparent = np.zeros((16, 16, 4), dtype=np.uint8)
    assert extract_2d_texture_features(transparent) is None

    sparse = np.zeros((16, 16, 4), dtype=np.uint8)
    sparse[:2, :2, :] = 255  # 4px (< 16px, < 25%)
    assert extract_2d_texture_features(sparse) is None

    fallback = compose_measured_visual_attributes(
        {},
        material="stone",
        sub_material="stone",
        texture="brick",
        degradation_kind="none",
        degradation_stage="clean",
        minecraft_version="26.4.1",
    )
    assert fallback["visualAttributeSource"] == "estimated"
    assert fallback["minecraftVersion"] == "26.4.1"

    # 2-4. 半透明画像（alpha = 128）でも可視マスクから正常算出
    semi = frame0.copy()
    semi[:, :, 3] = 128
    f_semi = extract_2d_texture_features(semi)
    assert f_semi is not None
    assert f_semi["directionality"]["kind"] == "horizontal"

    # 2-5. アニメーション PNG 切り出し時の外部 visible_mask 整合（元サイズ (64, 16) を同一スライス）
    anim_mask = np.zeros((64, 16), dtype=bool)
    anim_mask[:8, :] = True  # フレーム 0 上半分のみ可視（128px = 50%）
    anim_mask[16:, :] = True  # フレーム 1..3 は全面可視
    f_anim_masked = extract_2d_texture_features(anim_strip, visible_mask=anim_mask)
    f_frame0_masked = extract_2d_texture_features(frame0, visible_mask=anim_mask[:16, :])
    assert f_anim_masked is not None and f_frame0_masked is not None
    assert f_anim_masked == f_frame0_masked

    # フレーム 0 が可視画素不足（マスク False）なら、フレーム 1..3 が True でも None になる
    anim_mask_empty_f0 = np.zeros((64, 16), dtype=bool)
    anim_mask_empty_f0[16:, :] = True
    assert extract_2d_texture_features(anim_strip, visible_mask=anim_mask_empty_f0) is None


# ---------------------------------------------------------------------------
# 3. 動的重み付け・用途別変化・後方互換・BlockIndex 反映テスト
# ---------------------------------------------------------------------------


def test_dynamic_soft_weights_usage_profiles_and_backward_compatibility() -> None:
    # 明示 SoftWeights 指定時は完全後方互換でそのまま返る
    explicit = SoftWeights(color=0.5, material=0.25, texture=0.1, usage=0.1, degradation=0.05)
    soft_explicit = SoftConstraints(usage="trim", degradation="weathered", weights=explicit)
    assert resolve_dynamic_soft_weights(soft_explicit) == explicit
    assert resolve_effective_color_sigma(soft_explicit) == soft_explicit.color_sigma

    # 用途別の重み変化
    w_wall = resolve_dynamic_soft_weights(SoftConstraints(usage="wall"))
    w_foundation = resolve_dynamic_soft_weights(SoftConstraints(usage="foundation"))
    w_trim = resolve_dynamic_soft_weights(SoftConstraints(usage="trim"))
    w_glazing = resolve_dynamic_soft_weights(SoftConstraints(usage="glazing"))
    w_decor = resolve_dynamic_soft_weights(SoftConstraints(usage="decor"))

    assert w_foundation.material > w_wall.material
    assert w_trim.border_prominence > w_wall.border_prominence
    assert w_trim.processing_level > w_wall.processing_level
    assert w_glazing.usage > w_wall.usage
    assert w_decor.theme > w_foundation.theme

    # 指定属性に応じた動的ブースト
    w_with_gloss = resolve_dynamic_soft_weights(SoftConstraints(usage="wall", metallic_gloss=0.8))
    assert w_with_gloss.metallic_gloss > w_wall.metallic_gloss

    # degradation 指定時は color_sigma が緩和される
    sigma_clean = resolve_effective_color_sigma(SoftConstraints(usage="wall"))
    sigma_deg = resolve_effective_color_sigma(SoftConstraints(usage="wall", degradation="weathered"))
    assert sigma_deg > sigma_clean


def test_block_index_nine_attributes_selection_and_border_suppression() -> None:
    index = representative_block_index()

    # BlockRecordV3 から 9 属性とメタデータを直接参照可能
    sb_rec = index.get("minecraft:stone_bricks")
    assert sb_rec is not None
    assert sb_rec.visual_attribute_source == "measured"
    assert sb_rec.visual_attribute_minecraft_version == "26.4.1"
    assert 0.7 <= sb_rec.processing_level <= 1.0
    assert sb_rec.pattern_regularity > 0.5
    assert sb_rec.directionality_kind == "horizontal"
    assert set(sb_rec.theme_affinity.keys()) == set(THEME_NAMES)

    # processing_level 指定で高加工 vs 低加工を分離
    high_proc = index.select(
        BlockSelectionQuery(
            hard=HardConstraints(shapes=("full",)),
            soft=SoftConstraints(material="stone", processing_level=0.95),
            limit=20,
        )
    )
    high_map = {c.block_id: c.score for c in high_proc}
    assert high_map["minecraft:stone_bricks"] > high_map["minecraft:cobblestone"]
    assert high_map["minecraft:cobblestone"] > high_map["minecraft:andesite"]
    assert "processing_level" in high_proc[0].score_breakdown

    # metallic_gloss 指定で未酸化銅 > 酸化銅
    glossy = index.select(
        BlockSelectionQuery(
            hard=HardConstraints(shapes=("full",)),
            soft=SoftConstraints(material="metal", sub_material="copper", metallic_gloss=0.9),
            limit=20,
        )
    )
    gloss_map = {c.block_id: c.score for c in glossy}
    assert gloss_map["minecraft:waxed_copper_block"] > gloss_map["minecraft:waxed_oxidized_copper"]

    # 大面積 wall 用途では過度な borderProminence（>0.55）に抑制がかかる
    # 同一色・同材質条件で border_prominence の高い仮想ブロックと低い仮想ブロックを比較
    base_data = build_representative_blockdata_v3()
    low_border = dict(base_data["blocks"]["minecraft:stone_bricks"])
    low_border["attributes"] = dict(low_border["attributes"], borderProminence=0.10)
    high_border = dict(base_data["blocks"]["minecraft:stone_bricks"])
    high_border["attributes"] = dict(high_border["attributes"], borderProminence=0.95)
    test_data = {
        **base_data,
        "blocks": {
            "minecraft:test_low_border": low_border,
            "minecraft:test_high_border": high_border,
        },
        "families": {},
    }
    test_index = BlockIndex.from_blockdata_v3(test_data)

    wall_res = test_index.select(
        BlockSelectionQuery(
            hard=HardConstraints(shapes=("full",)),
            soft=SoftConstraints(usage="wall", material="stone"),
            limit=5,
        )
    )
    wall_scores = {c.block_id: c.score for c in wall_res}
    assert wall_scores["minecraft:test_low_border"] > wall_scores["minecraft:test_high_border"]

    # trim 用途では borderProminence 抑制がかからない
    trim_res = test_index.select(
        BlockSelectionQuery(
            hard=HardConstraints(shapes=("full",)),
            soft=SoftConstraints(usage="trim", material="stone"),
            limit=5,
        )
    )
    trim_scores = {c.block_id: c.score for c in trim_res}
    assert trim_scores["minecraft:test_low_border"] == trim_scores["minecraft:test_high_border"]

    # 不正な新属性指定は WorldForgeError
    with pytest.raises(WorldForgeError):
        index.select(BlockSelectionQuery(soft=SoftConstraints(processing_level=1.5)))
    with pytest.raises(WorldForgeError):
        index.select(BlockSelectionQuery(soft=SoftConstraints(directionality="unknown")))


# ---------------------------------------------------------------------------
# 4. スキーマ検証・未収録ブロックの estimated フォールバック・themeAffinity 純関数共有
# ---------------------------------------------------------------------------


def test_schema_validation_and_estimated_fallback_for_unknown_block() -> None:
    schema = json.loads(SCHEMA_V3_PATH.read_text(encoding="utf-8"))
    sem_props = schema["$defs"]["SemanticAttributes"]["properties"]
    for key in (
        "processingLevel",
        "patternRegularity",
        "surfaceRoughness",
        "patternScale",
        "directionality",
        "visualComplexity",
        "metallicGloss",
        "borderProminence",
        "themeAffinity",
        "visualAttributeSource",
        "minecraftVersion",
    ):
        assert key in sem_props

    # 代表データ全ブロックがスキーマキー集合および validate_blockdata_v3 に適合
    data = build_representative_blockdata_v3()
    validate_blockdata_v3(data)
    sem_allowed = set(sem_props.keys())
    for bid, entry in data["blocks"].items():
        attrs = entry["attributes"]
        assert set(attrs.keys()).issubset(sem_allowed), bid
        assert attrs["visualAttributeSource"] in VISUAL_ATTRIBUTE_SOURCES
        assert attrs["minecraftVersion"] == "26.4.1"

    # 未収録ブロックは規則推定 (source="estimated") へフォールバック
    custom_attrs = extract_semantic_attributes(
        "minecraft:custom_unlisted_stone_bricks",
        {"material": "stone", "shape": "full"},
    )
    assert custom_attrs["visualAttributeSource"] == "estimated"
    assert set(custom_attrs["themeAffinity"].keys()) == set(THEME_NAMES)

    # themeAffinity 純関数の決定論性と値域
    t1 = compute_theme_affinity(
        material="stone",
        sub_material="deepslate",
        texture="brick",
        degradation_kind="none",
        degradation_stage="clean",
        processing_level=0.8,
        surface_roughness=0.5,
        metallic_gloss=0.08,
        median_oklab=(0.35, 0.0, 0.0),
    )
    t2 = estimate_visual_attributes(
        material="stone",
        sub_material="deepslate",
        texture="brick",
        degradation_kind="none",
        degradation_stage="clean",
        median_oklab=(0.35, 0.0, 0.0),
    )["themeAffinity"]
    assert set(t1.keys()) == set(THEME_NAMES)
    assert all(0.0 <= v <= 1.0 for v in t1.values())
    assert t1["gothic"] > t1["coastal"]
    assert set(t2.keys()) == set(THEME_NAMES)

    # 不正な 9 属性値は validate_blockdata_v3 で拒否される
    broken = build_representative_blockdata_v3()
    broken["blocks"]["minecraft:stone_bricks"]["attributes"]["processingLevel"] = 1.25
    with pytest.raises(WorldForgeError):
        validate_blockdata_v3(broken)

    broken_dir = build_representative_blockdata_v3()
    broken_dir["blocks"]["minecraft:stone_bricks"]["attributes"]["directionality"] = {
        "kind": "spiral",
        "strength": 0.5,
    }
    with pytest.raises(WorldForgeError):
        validate_blockdata_v3(broken_dir)


# ---------------------------------------------------------------------------
# 5. 合成 client JAR からの 2D 特徴量抽出・既存 5 ベンチマーク回帰検証
# ---------------------------------------------------------------------------


def _make_png_chunk(ctype: bytes, payload: bytes) -> bytes:
    crc = zlib.crc32(ctype + payload) & 0xFFFFFFFF
    return struct.pack(">I", len(payload)) + ctype + payload + struct.pack(">I", crc)


def _encode_rgba_png(rgba: np.ndarray) -> bytes:
    """外部依存ゼロで ``(H, W, 4)`` uint8 配列を非圧縮フィルタ 0 PNG へエンコードする。"""
    h, w, _ = rgba.shape
    raw_rows = b"".join(b"\x00" + rgba[y].tobytes() for y in range(h))
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _make_png_chunk(b"IHDR", ihdr)
        + _make_png_chunk(b"IDAT", zlib.compress(raw_rows))
        + _make_png_chunk(b"IEND", b"")
    )


def test_pure_png_decoder_trns_low_bit_gray_and_16bit_rgb_gray() -> None:
    # 1) 4-bit グレースケール (color_type=0, bit_depth=4) の tRNS: 元サンプル値 5 のみ透過
    # 2x1 画像: 左=5 (0x5), 右=10 (0xA) -> 1 バイト 0x5A
    ihdr_4g = struct.pack(">IIBBBBB", 2, 1, 4, 0, 0, 0, 0)
    trns_4g = struct.pack(">H", 5)
    idat_4g = zlib.compress(b"\x00\x5A")
    png_4g = (
        b"\x89PNG\r\n\x1a\n"
        + _make_png_chunk(b"IHDR", ihdr_4g)
        + _make_png_chunk(b"tRNS", trns_4g)
        + _make_png_chunk(b"IDAT", idat_4g)
        + _make_png_chunk(b"IEND", b"")
    )
    dec_4g = _decode_png_rgba_01_pure(png_4g)
    assert dec_4g.shape == (1, 2, 4)
    assert dec_4g[0, 0, 3] == 0.0  # 元サンプル値 5 は透過
    assert dec_4g[0, 1, 3] == 1.0  # 元サンプル値 10 は不透明

    # 2) 16-bit グレースケール (color_type=0, bit_depth=16) の tRNS:
    #    上位バイトが同じでも下位バイトが異なる値 (0x8001 vs 0x8002) を厳密区別
    ihdr_16g = struct.pack(">IIBBBBB", 2, 1, 16, 0, 0, 0, 0)
    trns_16g = struct.pack(">H", 0x8001)
    row_16g = b"\x00" + struct.pack(">HH", 0x8001, 0x8002)
    png_16g = (
        b"\x89PNG\r\n\x1a\n"
        + _make_png_chunk(b"IHDR", ihdr_16g)
        + _make_png_chunk(b"tRNS", trns_16g)
        + _make_png_chunk(b"IDAT", zlib.compress(row_16g))
        + _make_png_chunk(b"IEND", b"")
    )
    dec_16g = _decode_png_rgba_01_pure(png_16g)
    assert dec_16g[0, 0, 3] == 0.0
    assert dec_16g[0, 1, 3] == 1.0

    # 3) 16-bit RGB (color_type=2, bit_depth=16) の tRNS:
    #    上位バイト同一・下位バイト違いの RGB を厳密区別
    ihdr_16rgb = struct.pack(">IIBBBBB", 2, 1, 16, 2, 0, 0, 0)
    trns_16rgb = struct.pack(">HHH", 0x1001, 0x2002, 0x3003)
    row_16rgb = b"\x00" + struct.pack(">HHHHHH", 0x1001, 0x2002, 0x3003, 0x1001, 0x2002, 0x3004)
    png_16rgb = (
        b"\x89PNG\r\n\x1a\n"
        + _make_png_chunk(b"IHDR", ihdr_16rgb)
        + _make_png_chunk(b"tRNS", trns_16rgb)
        + _make_png_chunk(b"IDAT", zlib.compress(row_16rgb))
        + _make_png_chunk(b"IEND", b"")
    )
    dec_16rgb = _decode_png_rgba_01_pure(png_16rgb)
    assert dec_16rgb[0, 0, 3] == 0.0
    assert dec_16rgb[0, 1, 3] == 1.0


def test_unbundled_version_does_not_reuse_26_4_1_and_falls_back_to_estimated() -> None:
    ver, table = load_bundled_visual_attributes("99.0.0")
    assert ver == "99.0.0"
    assert len(table) == 0

    blocks = {"minecraft:stone_bricks": {"properties": {}, "default": {}}}
    classify_blocks(blocks, server_jar=None, minecraft_version="99.0.0")
    attrs = blocks["minecraft:stone_bricks"]["attributes"]
    assert attrs["visualAttributeSource"] == "estimated"
    assert attrs["minecraftVersion"] == "99.0.0"

    rep = build_representative_blockdata_v3(version="99.0.0")
    sb_attrs = rep["blocks"]["minecraft:stone_bricks"]["attributes"]
    assert sb_attrs["visualAttributeSource"] == "estimated"
    assert sb_attrs["minecraftVersion"] == "99.0.0"


def test_partial_visual_attributes_merge_without_zero_drop() -> None:
    base_data = build_representative_blockdata_v3()
    sb_full = base_data["blocks"]["minecraft:stone_bricks"]["attributes"]

    # 9 属性のうち processingLevel・directionality(kind のみ)・themeAffinity(一部のみ) だけ残す
    partial_data = build_representative_blockdata_v3()
    partial_attrs = {
        "subMaterial": sb_full["subMaterial"],
        "texture": sb_full["texture"],
        "usages": sb_full["usages"],
        "degradation": sb_full["degradation"],
        "processingLevel": 0.42,
        "directionality": {"kind": "vertical"},
        "themeAffinity": {"medieval": 0.99},
    }
    partial_data["blocks"]["minecraft:stone_bricks"]["attributes"] = partial_attrs

    idx = BlockIndex.from_blockdata_v3(partial_data)
    rec = idx.get("minecraft:stone_bricks")
    assert rec is not None
    # 明示指定された項目は上書き反映
    assert rec.processing_level == pytest.approx(0.42)
    assert rec.directionality_kind == "vertical"
    assert rec.theme_affinity["medieval"] == pytest.approx(0.99)
    # 未指定の項目は 0.0 落ちせず同梱 26.4.1 実測値で補完される
    assert rec.pattern_regularity == pytest.approx(sb_full["patternRegularity"])
    assert rec.surface_roughness == pytest.approx(sb_full["surfaceRoughness"])
    assert rec.pattern_scale == pytest.approx(sb_full["patternScale"])
    assert rec.visual_complexity == pytest.approx(sb_full["visualComplexity"])
    assert rec.border_prominence == pytest.approx(sb_full["borderProminence"])
    assert rec.directionality_strength == pytest.approx(sb_full["directionality"]["strength"])
    assert "gothic" in rec.theme_affinity


def test_same_face_multitexture_area_weighted_and_order_independent(tmp_path: Path) -> None:
    # テクスチャ A: 16x16 横縞（全面可視 256px）
    tex_a = np.zeros((16, 16, 4), dtype=np.uint8)
    for y in range(16):
        c = 210 if (y % 4 == 0) else 90
        tex_a[y, :, :3] = (c, c, c)
        tex_a[y, :, 3] = 255
    # テクスチャ B: 16x16 上半分のみ可視（128px）の単色
    tex_b = np.zeros((16, 16, 4), dtype=np.uint8)
    tex_b[:8, :, :3] = (140, 140, 140)
    tex_b[:8, :, 3] = 255

    fa = extract_2d_texture_features(tex_a)
    fb = extract_2d_texture_features(tex_b)
    assert fa is not None and fb is not None

    agg_ab = aggregate_face_texture_features([(256, fa), (128, fb)])
    agg_ba = aggregate_face_texture_features([(128, fb), (256, fa)])
    assert agg_ab is not None and agg_ba is not None
    assert agg_ab == agg_ba
    # 単一最大選択 (fa) ではなく、面積比 2:1 の加重平均になっていること
    expected_reg = (256 * fa["patternRegularity"] + 128 * fb["patternRegularity"]) / 384.0
    assert agg_ab["patternRegularity"] == pytest.approx(expected_reg, rel=1e-6)
    assert agg_ab["surfaceRoughness"] < fa["surfaceRoughness"]

    # 合成 client JAR でも 2 要素の列挙順を入れ替えて完全一致することを確認
    def _build_jar(jar_path: Path, order: tuple[str, str]) -> Path:
        with ZipFile(jar_path, "w") as zf:
            zf.writestr("assets/minecraft/textures/block/tex_a.png", _encode_rgba_png(tex_a))
            zf.writestr("assets/minecraft/textures/block/tex_b.png", _encode_rgba_png(tex_b))
            zf.writestr(
                "assets/minecraft/models/block/test_multi.json",
                json.dumps(
                    {
                        "textures": {
                            "a": "minecraft:block/tex_a",
                            "b": "minecraft:block/tex_b",
                        },
                        "elements": [
                            {"from": [0, 0, 0], "to": [16, 16, 16], "faces": {"north": {"texture": f"#{order[0]}"}}},
                            {"from": [0, 0, 0], "to": [16, 16, 16], "faces": {"north": {"texture": f"#{order[1]}"}}},
                        ],
                    }
                ),
            )
            zf.writestr(
                "assets/minecraft/blockstates/test_multi.json",
                json.dumps({"variants": {"": {"model": "minecraft:block/test_multi"}}}),
            )
        return jar_path

    blocks = {"minecraft:test_multi": {"properties": {}, "default": {}}}
    faces1, feats1 = extract_faces_and_visual_features_from_client_jar(
        _build_jar(tmp_path / "c1.jar", ("a", "b")), blocks
    )
    faces2, feats2 = extract_faces_and_visual_features_from_client_jar(
        _build_jar(tmp_path / "c2.jar", ("b", "a")), blocks
    )
    assert feats1["minecraft:test_multi"]["north"] == feats2["minecraft:test_multi"]["north"]
    assert "north" in faces1["minecraft:test_multi"] and "north" in faces2["minecraft:test_multi"]


def test_extract_face_visual_features_from_synthetic_client_jar(tmp_path: Path) -> None:
    # 横縞 32x16 アニメーション PNG（フレーム 0=横縞、フレーム 1=ノイズ）と全透過 PNG
    anim = np.zeros((32, 16, 4), dtype=np.uint8)
    for y in range(16):
        c = 200 if (y % 4 == 0) else 100
        anim[y, :, :3] = (c, c, c)
        anim[y, :, 3] = 255
    anim[16:, :, :3] = 30
    anim[16:, :, 3] = 255
    empty_png = np.zeros((16, 16, 4), dtype=np.uint8)

    client_jar = tmp_path / "client-test.jar"
    with ZipFile(client_jar, "w") as zf:
        zf.writestr("assets/minecraft/textures/block/striped_anim.png", _encode_rgba_png(anim))
        zf.writestr("assets/minecraft/textures/block/empty.png", _encode_rgba_png(empty_png))
        zf.writestr(
            "assets/minecraft/models/block/test_striped.json",
            json.dumps(
                {
                    "textures": {"all": "minecraft:block/striped_anim"},
                    "elements": [
                        {
                            "from": [0, 0, 0],
                            "to": [16, 16, 16],
                            "faces": {
                                f: {"texture": "#all"}
                                for f in ("up", "down", "north", "south", "west", "east")
                            },
                        }
                    ],
                }
            ),
        )
        zf.writestr(
            "assets/minecraft/models/block/test_empty.json",
            json.dumps(
                {
                    "textures": {"all": "minecraft:block/empty"},
                    "elements": [
                        {
                            "from": [0, 0, 0],
                            "to": [16, 16, 16],
                            "faces": {
                                f: {"texture": "#all"}
                                for f in ("up", "down", "north", "south", "west", "east")
                            },
                        }
                    ],
                }
            ),
        )
        zf.writestr(
            "assets/minecraft/blockstates/test_striped.json",
            json.dumps({"variants": {"": {"model": "minecraft:block/test_striped"}}}),
        )
        zf.writestr(
            "assets/minecraft/blockstates/test_empty.json",
            json.dumps({"variants": {"": {"model": "minecraft:block/test_empty"}}}),
        )

    blocks = {
        "minecraft:test_striped": {"properties": {}, "default": {}},
        "minecraft:test_empty": {"properties": {}, "default": {}},
    }
    feats = extract_face_visual_features_from_client_jar(client_jar, blocks)
    assert "minecraft:test_striped" in feats
    assert feats["minecraft:test_striped"]["north"]["directionality"]["kind"] == "horizontal"
    assert "minecraft:test_empty" not in feats
