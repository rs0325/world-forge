"""Milestone 1 基盤: ナイキスト零点修正・面単位視覚属性・7使用箇所/74種axis回転・床/天井OKLab評価の単体テスト。"""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import jsonschema
import numpy as np
import pytest

from worldforge.blockdata import (
    DIRECTIONALITY_KINDS,
    FACE_ATTRIBUTE_KEYS,
    SEMANTIC_USAGES,
    VALID_QUERY_FACES,
    VISUAL_ATTRIBUTES_COMPACT_ENCODING,
    VISUAL_ATTRIBUTES_SCHEMA_VERSION,
    BlockIndex,
    BlockSelectionQuery,
    HardConstraints,
    SoftConstraints,
    build_representative_blockdata_v3,
    bundled_visual_attributes_path,
    compose_face_visual_attributes_diff,
    compose_measured_visual_attributes,
    decode_face_visual_entry,
    default_block_index,
    encode_visual_attributes_table_compact,
    extract_2d_texture_features,
    load_bundled_face_visual_attributes,
    load_bundled_visual_attributes,
    representative_block_index,
    resolve_query_face,
    validate_blockdata_v3,
)
from worldforge.blockdata.store import package_blockdata_dir
from worldforge.blockdata.texture_metrics import _decode_visual_attributes_payload
from worldforge.ir.palette_resolver import (
    USAGE_LOCATIONS,
    MaterialPaletteResolver,
    PaletteIntent,
    SlotIntent,
    compute_mixing_compatibility,
    oriented_directionality_kind,
    resolve_visual_profile,
    validate_layer_group_mixing,
)
from worldforge.model.block import BlockState
from worldforge.model.errors import WorldForgeError
from worldforge.model.vec import AABB, Vec3
from worldforge.storage.volume import CellAttributes, RegionVolume
from worldforge.verify.texturing import evaluate_texturing_quality

REPO_ROOT = Path(__file__).resolve().parents[2]
SCHEMA_V3_PATH = REPO_ROOT / "data" / "schemas" / "blockdata_v3.schema.json"


# ---------------------------------------------------------------------------
# 1. _compute_directionality 1px 交互縞ナイキスト零点修正
# ---------------------------------------------------------------------------


def test_nyquist_1px_alternating_stripes_detected_correctly() -> None:
    # 1px 交互垂直縞（中心差分では完全に 0 になるナイキスト周波数）
    v_stripe = np.zeros((16, 16, 4), dtype=np.uint8)
    for x in range(16):
        val = 235 if (x % 2 == 0) else 120
        v_stripe[:, x, :3] = (val, val, val)
        v_stripe[:, x, 3] = 255
    feat_v = extract_2d_texture_features(v_stripe)
    assert feat_v is not None
    assert feat_v["directionality"]["kind"] == "vertical"
    assert feat_v["directionality"]["strength"] >= 0.70

    # 1px 交互水平縞
    h_stripe = np.zeros((16, 16, 4), dtype=np.uint8)
    for y in range(16):
        val = 235 if (y % 2 == 0) else 120
        h_stripe[y, :, :3] = (val, val, val)
        h_stripe[y, :, 3] = 255
    feat_h = extract_2d_texture_features(h_stripe)
    assert feat_h is not None
    assert feat_h["directionality"]["kind"] == "horizontal"
    assert feat_h["directionality"]["strength"] >= 0.70

    # count_nonzero(vc) < 4 かつ count_nonzero(v2) >= 4 の細帯マスク（2px幅帯2本）でも J^(2) 単独で検出
    small_v = np.zeros((8, 8, 4), dtype=np.uint8)
    for col_a, col_b in ((1, 2), (5, 6)):
        small_v[:, col_a, :3] = (230, 230, 230)
        small_v[:, col_b, :3] = (100, 100, 100)
        small_v[:, col_a : col_b + 1, 3] = 255  # 32/64 = 50% 可視, vc=0 (<4), v2=14 (>=4)
    feat_thin = extract_2d_texture_features(small_v)
    assert feat_thin is not None
    assert feat_thin["directionality"]["kind"] == "vertical"
    assert feat_thin["directionality"]["strength"] >= 0.50


def test_nyquist_fix_preserves_existing_26_4_1_classifications() -> None:
    _, blocks = load_bundled_visual_attributes("26.4.1")
    assert blocks["minecraft:quartz_pillar"]["directionality"]["kind"] == "vertical"
    assert blocks["minecraft:andesite"]["directionality"]["kind"] == "isotropic"
    assert blocks["minecraft:cobblestone"]["directionality"]["kind"] == "isotropic"
    assert blocks["minecraft:oak_planks"]["directionality"]["kind"] == "horizontal"
    assert blocks["minecraft:stone_bricks"]["directionality"]["kind"] == "horizontal"
    assert blocks["minecraft:oak_log"]["directionality"]["kind"] == "vertical"
    assert blocks["minecraft:birch_log"]["directionality"]["kind"] == "horizontal"
    assert blocks["minecraft:polished_andesite"]["directionality"]["kind"] == "grid"


# ---------------------------------------------------------------------------
# 2. 面単位視覚属性コンパクト差分保持・compact_v1・スキーマ検証
# ---------------------------------------------------------------------------


def test_compact_v1_bundled_table_and_legacy_decode_compatibility() -> None:
    path = bundled_visual_attributes_path("26.4.1")
    size_bytes = path.stat().st_size
    assert size_bytes < 350_000, f"visual_attributes_26_4_1.json が肥大化しています: {size_bytes}"

    raw = json.loads(path.read_text(encoding="utf-8"))
    assert raw["schemaVersion"] == VISUAL_ATTRIBUTES_SCHEMA_VERSION
    assert raw["minecraftVersion"] == "26.4.1"
    assert raw["encoding"] == VISUAL_ATTRIBUTES_COMPACT_ENCODING
    assert raw["blockCount"] >= 1300
    assert raw["measuredCount"] + raw["estimatedCount"] == raw["blockCount"]
    assert "faceAttributes" in raw
    assert 150 <= len(raw["faceAttributes"]) <= 260

    mc_ver, blocks = load_bundled_visual_attributes("26.4.1")
    assert mc_ver == "26.4.1"
    assert "faceAttributes" not in blocks["minecraft:oak_log"]

    mc_ver_f, faces = load_bundled_face_visual_attributes("26.4.1")
    assert mc_ver_f == "26.4.1"
    assert "minecraft:oak_log" in faces
    assert "minecraft:grass_block" in faces
    assert "minecraft:quartz_pillar" in faces
    assert "minecraft:stone" not in faces
    assert "minecraft:andesite" not in faces

    # 旧辞書形式からの透過デコード互換
    legacy_payload = {
        "schemaVersion": VISUAL_ATTRIBUTES_SCHEMA_VERSION,
        "minecraftVersion": "26.4.1",
        "blockCount": 1,
        "measuredCount": 1,
        "estimatedCount": 0,
        "blocks": {
            "minecraft:oak_log": {
                **dict(blocks["minecraft:oak_log"]),
                "directionality": dict(blocks["minecraft:oak_log"]["directionality"]),
                "themeAffinity": dict(blocks["minecraft:oak_log"]["themeAffinity"]),
                "faceAttributes": {
                    "end": [0.2, 0.3, 0.4, 0.5, "isotropic", 0.1, 0.4, 0.1, 0.2],
                },
            }
        },
    }
    ver_dec, blocks_dec, faces_dec = _decode_visual_attributes_payload(legacy_payload, "26.4.1")
    assert ver_dec == "26.4.1"
    assert "faceAttributes" not in blocks_dec["minecraft:oak_log"]
    assert blocks_dec["minecraft:oak_log"]["processingLevel"] == blocks["minecraft:oak_log"]["processingLevel"]
    assert "end" in faces_dec["minecraft:oak_log"]

    # compact_v1 ラウンドトリップ
    compact_rt = encode_visual_attributes_table_compact(legacy_payload)
    assert compact_rt["encoding"] == VISUAL_ATTRIBUTES_COMPACT_ENCODING
    _, blocks_rt, faces_rt = _decode_visual_attributes_payload(compact_rt, "26.4.1")
    assert blocks_rt["minecraft:oak_log"]["processingLevel"] == blocks["minecraft:oak_log"]["processingLevel"]
    assert list(faces_rt["minecraft:oak_log"]["end"]) == [0.2, 0.3, 0.4, 0.5, "isotropic", 0.1, 0.4, 0.1, 0.2]


def test_face_attributes_schema_and_validator_oneof_formats() -> None:
    schema = json.loads(SCHEMA_V3_PATH.read_text(encoding="utf-8"))
    rep = build_representative_blockdata_v3()

    # 9 要素コンパクト配列形式
    rep["blocks"]["minecraft:oak_log"]["attributes"]["faceAttributes"] = {
        "side": [0.2, 0.5, 0.4, 0.6, "vertical", 0.7, 0.45, 0.08, 0.2],
        "end": [0.18, 0.3, 0.35, 0.4, "isotropic", 0.1, 0.4, 0.08, 0.3],
    }
    jsonschema.validate(instance=rep, schema=schema)
    validate_blockdata_v3(rep)

    # 互換部分辞書形式
    rep["blocks"]["minecraft:grass_block"]["attributes"]["faceAttributes"] = {
        "up": {"surfaceRoughness": 0.42, "directionality": {"kind": "isotropic", "strength": 0.1}},
        "down": {"borderProminence": 0.12},
    }
    jsonschema.validate(instance=rep, schema=schema)
    validate_blockdata_v3(rep)

    # decode_face_visual_entry が両形式を展開できること
    dec_arr = decode_face_visual_entry(rep["blocks"]["minecraft:oak_log"]["attributes"]["faceAttributes"]["end"])
    assert dec_arr["directionality"] == {"kind": "isotropic", "strength": 0.1}
    dec_dict = decode_face_visual_entry(
        rep["blocks"]["minecraft:grass_block"]["attributes"]["faceAttributes"]["up"],
        base=rep["blocks"]["minecraft:grass_block"]["attributes"],
    )
    assert dec_dict["surfaceRoughness"] == 0.42
    assert dec_dict["directionality"] == {"kind": "isotropic", "strength": 0.1}

    # 不正キーは拒否されること
    bad = build_representative_blockdata_v3()
    bad["blocks"]["minecraft:oak_log"]["attributes"]["faceAttributes"] = {
        "invalid_face": [0.2, 0.5, 0.4, 0.6, "vertical", 0.7, 0.45, 0.08, 0.2],
    }
    with pytest.raises(WorldForgeError):
        validate_blockdata_v3(bad)
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(instance=bad, schema=schema)

    # 同梱 26.4.1 blockdata_v3.json.gz のスキーマ・サイズ確認
    bundle_gz = package_blockdata_dir("26.4.1") / "blockdata_v3.json.gz"
    assert bundle_gz.is_file()
    # 現行の約 350 KB に対し、メタデータの圧縮差や小規模な追加を含めて 400 KB を上限とする。
    assert bundle_gz.stat().st_size <= 400_000
    with gzip.open(bundle_gz, "rt", encoding="utf-8") as fh:
        full_data = json.load(fh)
    validate_blockdata_v3(full_data)
    # 配置制約のメタデータを除いた従来フィールドに、視覚属性の容量上限を適用する。
    full_data.pop("blockTags")
    for entry in full_data["blocks"].values():
        entry.pop("survivalMeta")
        entry.pop("dynamicDegradation", None)
    raw = json.dumps(full_data, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    assert len(gzip.compress(raw, mtime=0)) < 330_000


def test_representative_index_and_custom_partial_attributes_backward_compat() -> None:
    rep_idx = representative_block_index()
    oak_rec = rep_idx.get("minecraft:oak_log")
    assert oak_rec is not None
    assert oak_rec.face_visuals

    # カスタム部分属性（borderProminence 上書き）で face_visuals が上書きを邪魔しないこと
    base_data = build_representative_blockdata_v3()
    custom = dict(base_data["blocks"]["minecraft:stone_bricks"])
    custom["attributes"] = dict(custom["attributes"], borderProminence=0.91)
    custom_data = {**base_data, "blocks": {**base_data["blocks"], "minecraft:custom_brick": custom}}
    custom_idx = BlockIndex.from_blockdata_v3(custom_data)
    rec = custom_idx.get("minecraft:custom_brick")
    assert rec is not None
    assert rec.border_prominence == pytest.approx(0.91)


# ---------------------------------------------------------------------------
# 3. 7 使用箇所・全 74 種 axis ブロック・明示 facing/half 回転解決
# ---------------------------------------------------------------------------


def test_usage_locations_and_semantic_usage_aliases() -> None:
    assert USAGE_LOCATIONS == ("wall", "floor", "ceiling", "terrain", "pillar", "beam", "decor")
    idx = default_block_index()

    for usage in (*USAGE_LOCATIONS, *SEMANTIC_USAGES):
        prof = resolve_visual_profile("minecraft:grass_block", idx, usage=usage)
        assert prof is not None
        assert prof.state_oriented is True
        if usage in ("floor", "terrain"):
            assert prof.target_face == "up"
        elif usage == "ceiling":
            assert prof.target_face == "down"
        else:
            assert prof.target_face == "side"

    with pytest.raises(WorldForgeError):
        resolve_visual_profile("minecraft:stone", idx, usage="unknown_usage")


def test_all_74_axis_blocks_rotation_and_invalid_axis_error() -> None:
    idx = default_block_index()
    axis_records = [r for r in idx._records if "axis" in r.properties]
    assert len(axis_records) == 74

    portal_count = 0
    xyz_count = 0
    for rec in axis_records:
        allowed = rec.properties["axis"]
        if rec.block_id == "minecraft:nether_portal":
            portal_count += 1
            assert allowed == ("x", "z")
            assert rec.default_properties.get("axis") == "x"
            for ax in ("x", "z"):
                p = resolve_visual_profile(f"{rec.block_id}[axis={ax}]", idx)
                assert p is not None
                assert p.effective_state is not None
                assert p.effective_state.get("axis") == ax
                assert p.state_oriented is True
            with pytest.raises(WorldForgeError):
                resolve_visual_profile(f"{rec.block_id}[axis=y]", idx)
        else:
            xyz_count += 1
            assert allowed == ("x", "y", "z")
            assert rec.default_properties.get("axis") == "y"
            for ax in ("x", "y", "z"):
                p = resolve_visual_profile(f"{rec.block_id}[axis={ax}]", idx)
                assert p is not None
                assert p.effective_state is not None
                assert p.effective_state.get("axis") == ax
                assert p.state_oriented is True
            with pytest.raises(WorldForgeError):
                resolve_visual_profile(f"{rec.block_id}[axis=w]", idx)

    assert portal_count == 1
    assert xyz_count == 73

    # 全 74 種について回転後の target_face・target_oklab・directionality_kind の整合を網羅検証
    def _swap(k: str) -> str:
        return "horizontal" if k == "vertical" else ("vertical" if k == "horizontal" else k)

    for rec in axis_records:
        if rec.block_id == "minecraft:nether_portal":
            p_x_n = resolve_visual_profile(f"{rec.block_id}[axis=x]", idx, face="north")
            p_z_e = resolve_visual_profile(f"{rec.block_id}[axis=z]", idx, face="east")
            assert p_x_n is not None and p_z_e is not None
            assert p_x_n.target_face == "north"
            assert p_z_e.target_face == "east"
            assert p_z_e.target_oklab == p_x_n.target_oklab
            continue

        p_y_side = resolve_visual_profile(f"{rec.block_id}[axis=y]", idx, face="side")
        p_y_up = resolve_visual_profile(f"{rec.block_id}[axis=y]", idx, face="up")
        p_x_up = resolve_visual_profile(f"{rec.block_id}[axis=x]", idx, face="up")
        p_x_east = resolve_visual_profile(f"{rec.block_id}[axis=x]", idx, face="east")
        p_x_north = resolve_visual_profile(f"{rec.block_id}[axis=x]", idx, face="north")
        p_z_up = resolve_visual_profile(f"{rec.block_id}[axis=z]", idx, face="up")
        p_z_south = resolve_visual_profile(f"{rec.block_id}[axis=z]", idx, face="south")
        assert all(p is not None for p in (p_y_side, p_y_up, p_x_up, p_x_east, p_x_north, p_z_up, p_z_south))
        assert p_y_side is not None and p_y_up is not None and p_x_up is not None
        assert p_x_east is not None and p_x_north is not None and p_z_up is not None and p_z_south is not None

        assert p_x_up.target_face == "up"
        assert p_x_up.target_oklab == p_y_side.target_oklab
        assert p_x_up.directionality_kind == _swap(p_y_side.directionality_kind)

        assert p_x_north.target_face == "north"
        assert p_x_north.target_oklab == p_y_side.target_oklab
        assert p_x_north.directionality_kind == _swap(p_y_side.directionality_kind)

        assert p_x_east.target_face == "east"
        assert p_x_east.target_oklab == p_y_up.target_oklab
        assert p_x_east.directionality_kind == p_y_up.directionality_kind

        assert p_z_up.target_face == "up"
        assert p_z_up.target_oklab == p_y_side.target_oklab
        assert p_z_up.directionality_kind == p_y_side.directionality_kind

        assert p_z_south.target_face == "south"
        assert p_z_south.target_oklab == p_y_up.target_oklab
        assert p_z_south.directionality_kind == p_y_up.directionality_kind


def test_axis_and_facing_half_orientation_and_no_double_inversion() -> None:
    idx = default_block_index()

    # 従来呼び出し（状態・usage・face なし）は state_oriented=False で後方互換維持
    legacy_oak = resolve_visual_profile("minecraft:oak_log", idx)
    assert legacy_oak is not None
    assert legacy_oak.state_oriented is False
    assert legacy_oak.directionality_kind == "vertical"
    assert oriented_directionality_kind(legacy_oak) == "horizontal"

    # 明示 axis=y は縦のまま（二重反転しない）
    oak_y = resolve_visual_profile("minecraft:oak_log[axis=y]", idx)
    assert oak_y is not None
    assert oak_y.state_oriented is True
    assert oak_y.directionality_kind == "vertical"
    assert oriented_directionality_kind(oak_y) == "vertical"

    # 明示 axis=x は側面が horizontal に回転し、二重反転しない
    oak_x_side = resolve_visual_profile("minecraft:oak_log[axis=x]", idx)
    assert oak_x_side is not None
    assert oak_x_side.state_oriented is True
    assert oak_x_side.directionality_kind == "horizontal"
    assert oriented_directionality_kind(oak_x_side) == "horizontal"

    # axis=x の east 面はモデル up（年輪）色・属性、north/up 面はモデル side（樹皮）色かつ UV 90° 回転
    oak_rec = idx.get("minecraft:oak_log")
    assert oak_rec is not None
    oak_x_east = resolve_visual_profile("minecraft:oak_log[axis=x]", idx, face="east")
    oak_x_north = resolve_visual_profile("minecraft:oak_log[axis=x]", idx, face="north")
    oak_x_up = resolve_visual_profile("minecraft:oak_log[axis=x]", idx, face="up")
    oak_z_up = resolve_visual_profile("minecraft:oak_log[axis=z]", idx, face="up")
    assert oak_x_east is not None and oak_x_north is not None and oak_x_up is not None and oak_z_up is not None
    assert oak_x_east.target_oklab == oak_rec.face_oklab["up"]
    assert oak_x_north.target_oklab == oak_rec.face_oklab["side"]
    assert oak_x_north.directionality_kind == "horizontal"
    assert oak_x_up.target_oklab == oak_rec.face_oklab["side"]
    assert oak_x_up.directionality_kind == "horizontal"
    assert oak_z_up.target_oklab == oak_rec.face_oklab["side"]
    assert oak_z_up.directionality_kind == "vertical"

    # repeater[facing=east] の up 面は 90° 回転により directionality_kind が反転する
    rep_n_up = resolve_visual_profile("minecraft:repeater[facing=north]", idx, face="up")
    rep_e_up = resolve_visual_profile("minecraft:repeater[facing=east]", idx, face="up")
    assert rep_n_up is not None and rep_e_up is not None
    assert rep_n_up.directionality_kind == "vertical"
    assert rep_e_up.directionality_kind == "horizontal"

    # beam vs pillar の暗黙軸差と明示 BlockState 最優先
    oak_pillar = resolve_visual_profile("minecraft:oak_log", idx, usage="pillar")
    oak_beam = resolve_visual_profile("minecraft:oak_log", idx, usage="beam")
    oak_beam_explicit_z = resolve_visual_profile("minecraft:oak_log[axis=z]", idx, usage="beam")
    assert oak_pillar is not None and oak_beam is not None and oak_beam_explicit_z is not None
    assert oak_pillar.effective_state is not None and oak_pillar.effective_state.get("axis") == "y"
    assert oak_pillar.directionality_kind == "vertical"
    assert oak_pillar.state_oriented is True
    assert oak_beam.effective_state is not None and oak_beam.effective_state.get("axis") == "x"
    assert oak_beam.directionality_kind == "horizontal"
    assert oak_beam.state_oriented is True
    assert oak_beam_explicit_z.effective_state is not None
    assert oak_beam_explicit_z.effective_state.get("axis") == "z"

    # decor で側面色欠損時は上面 (up) へフォールバックする
    base_decor_data = build_representative_blockdata_v3()
    carpet_like = dict(base_decor_data["blocks"]["minecraft:white_carpet"])
    carpet_like["faces"] = {"up": dict(base_decor_data["blocks"]["minecraft:white_carpet"]["faces"]["up"])}
    decor_idx = BlockIndex.from_blockdata_v3(
        {**base_decor_data, "blocks": {**base_decor_data["blocks"], "minecraft:test_top_only_decor": carpet_like}}
    )
    decor_prof = resolve_visual_profile("minecraft:test_top_only_decor", decor_idx, usage="decor")
    assert decor_prof is not None
    assert decor_prof.target_face == "up"
    assert decor_prof.target_oklab == decor_idx.get("minecraft:test_top_only_decor").face_oklab["up"]

    # 代表版フォールバック経路での正確な axis 判定（creaking_heart / 9種チェーン / 非軸 stem）
    rep_idx = representative_block_index()
    for axis_bid in (
        "minecraft:creaking_heart",
        "minecraft:iron_chain",
        "minecraft:copper_chain",
        "minecraft:exposed_copper_chain",
        "minecraft:weathered_copper_chain",
        "minecraft:oxidized_copper_chain",
        "minecraft:waxed_copper_chain",
        "minecraft:waxed_exposed_copper_chain",
        "minecraft:waxed_weathered_copper_chain",
        "minecraft:waxed_oxidized_copper_chain",
    ):
        assert rep_idx.get(axis_bid) is None
        p_ax = resolve_visual_profile(axis_bid, rep_idx, usage="beam")
        assert p_ax is not None
        assert p_ax.has_axis is True
        assert p_ax.effective_state is not None and p_ax.effective_state.get("axis") == "x"

    for non_axis_bid in (
        "minecraft:melon_stem",
        "minecraft:pumpkin_stem",
        "minecraft:attached_melon_stem",
        "minecraft:attached_pumpkin_stem",
        "minecraft:big_dripleaf_stem",
    ):
        assert rep_idx.get(non_axis_bid) is None
        p_non = resolve_visual_profile(non_axis_bid, rep_idx)
        assert p_non is not None
        assert p_non.has_axis is False

    # 共有キャッシュ不変性（部分辞書形式のネスト directionality を含む深い読み取り専用化）
    _, bundled_blocks = load_bundled_visual_attributes("26.4.1")
    with pytest.raises(TypeError):
        bundled_blocks["minecraft:oak_log"]["directionality"]["kind"] = "isotropic"  # type: ignore[index]
    nested_legacy = {
        "schemaVersion": VISUAL_ATTRIBUTES_SCHEMA_VERSION,
        "minecraftVersion": "26.4.1",
        "blockCount": 1,
        "measuredCount": 1,
        "estimatedCount": 0,
        "blocks": {
            "minecraft:oak_log": {
                **dict(bundled_blocks["minecraft:oak_log"]),
                "directionality": {"kind": "vertical", "strength": 0.7},
                "themeAffinity": {"medieval": 0.8},
                "faceAttributes": {
                    "end": {"directionality": {"kind": "isotropic", "strength": 0.1}},
                },
            }
        },
    }
    _, dec_b, dec_f = _decode_visual_attributes_payload(nested_legacy, "26.4.1")
    with pytest.raises(TypeError):
        dec_b["minecraft:oak_log"]["directionality"]["kind"] = "horizontal"  # type: ignore[index]
    with pytest.raises(TypeError):
        dec_f["minecraft:oak_log"]["end"]["directionality"]["kind"] = "horizontal"  # type: ignore[index]

    # birch_log: axis=y で horizontal, axis=x で vertical
    birch_y = resolve_visual_profile("minecraft:birch_log[axis=y]", idx)
    birch_x = resolve_visual_profile("minecraft:birch_log[axis=x]", idx)
    assert birch_y is not None and birch_x is not None
    assert birch_y.directionality_kind == "horizontal"
    assert birch_x.directionality_kind == "vertical"
    assert oriented_directionality_kind(birch_x) == "vertical"

    # 明示 facing 回転: furnace[facing=east] の east 面は既定正面 (north) 色に一致
    furnace_rec = idx.get("minecraft:furnace")
    assert furnace_rec is not None
    furnace_east = resolve_visual_profile("minecraft:furnace[facing=east]", idx, face="east")
    assert furnace_east is not None
    assert furnace_east.target_oklab == furnace_rec.face_oklab["north"]

    # 明示 half 反転: half=top で up と down が反転する
    base_data = build_representative_blockdata_v3()
    slab_entry = dict(base_data["blocks"]["minecraft:oak_slab"])
    slab_entry["properties"] = {"half": ["bottom", "top"]}
    slab_entry["default"] = {"half": "bottom"}
    slab_entry["faces"] = dict(base_data["blocks"]["minecraft:grass_block"]["faces"])
    custom_idx = BlockIndex.from_blockdata_v3(
        {**base_data, "blocks": {**base_data["blocks"], "minecraft:test_half_block": slab_entry}}
    )
    p_bot = resolve_visual_profile("minecraft:test_half_block[half=bottom]", custom_idx, face="up")
    p_top = resolve_visual_profile("minecraft:test_half_block[half=top]", custom_idx, face="up")
    assert p_bot is not None and p_top is not None
    assert p_bot.target_oklab == custom_idx.get("minecraft:test_half_block").face_oklab["up"]
    assert p_top.target_oklab == custom_idx.get("minecraft:test_half_block").face_oklab["down"]


# ---------------------------------------------------------------------------
# 4. 床/天井の target-face OKLab 評価・Mixing・Resolver・verify/texturing
# ---------------------------------------------------------------------------


def test_soft_constraints_auto_face_and_block_index_select_floor_ceiling() -> None:
    assert "auto" in VALID_QUERY_FACES
    assert SoftConstraints().face == "auto"
    assert resolve_query_face("auto", "floor") == "up"
    assert resolve_query_face("auto", "terrain") == "up"
    assert resolve_query_face("auto", "ceiling") == "down"
    assert resolve_query_face("auto", "wall") == "side"
    assert resolve_query_face("down", "floor") == "down"

    idx = default_block_index()
    grass_rec = idx.get("minecraft:grass_block")
    assert grass_rec is not None
    grass_up = grass_rec.face_oklab["up"]
    assert grass_up is not None

    # 上面（緑）をターゲットにしたとき、usage="floor" (auto->up) は usage="wall" (auto->side) より grass_block の色距離が小さい
    res_floor = idx.select(
        BlockSelectionQuery(
            hard=HardConstraints(shapes=("full",)),
            soft=SoftConstraints(usage="floor", target_oklab=grass_up),
            limit=50,
        )
    )
    res_wall = idx.select(
        BlockSelectionQuery(
            hard=HardConstraints(shapes=("full",)),
            soft=SoftConstraints(usage="wall", target_oklab=grass_up),
            limit=50,
        )
    )
    floor_map = {c.block_id: c for c in res_floor}
    wall_map = {c.block_id: c for c in res_wall}
    assert "minecraft:grass_block" in floor_map
    assert floor_map["minecraft:grass_block"].color_distance == pytest.approx(0.0, abs=1e-5)
    if "minecraft:grass_block" in wall_map:
        assert wall_map["minecraft:grass_block"].color_distance > 0.05


def test_mixing_compatibility_usage_face_and_floor_resolver() -> None:
    idx = default_block_index()

    # grass_block の下面 (down) は dirt と同一色系 -> ceiling(down) で高適合、floor(up) では色差大
    mix_ceil = compute_mixing_compatibility(
        "minecraft:grass_block", "minecraft:dirt", idx, usage="ceiling"
    )
    mix_floor = compute_mixing_compatibility(
        "minecraft:grass_block", "minecraft:dirt", idx, usage="floor"
    )
    assert mix_ceil.compatible is True
    assert mix_ceil.score > mix_floor.score

    rep_ceil = validate_layer_group_mixing(
        ["minecraft:grass_block", "minecraft:dirt"], idx, usage="ceiling"
    )
    assert rep_ceil.compatible is True

    # MaterialPaletteResolver の floor スロット解決が正常に動作し up 面評価で完了すること
    resolver = MaterialPaletteResolver(idx)
    palette = resolver.resolve(
        PaletteIntent(
            theme="medieval",
            floor=SlotIntent(fixed_block="minecraft:oak_planks"),
        )
    )
    assert palette.floor.primary == "minecraft:oak_planks"
    assert palette.floor.mixing_report.compatible is True


def test_verify_texturing_horizontal_up_and_down_exposed_faces() -> None:
    idx = default_block_index()

    # 1) 上面露出の床 (xz 平面, y=0): grass_block + moss_block は上面 OKLab が近接（緑同士）
    bounds = AABB(Vec3(0, 0, 0), Vec3(7, 2, 7))
    vol_floor = RegionVolume(bounds)
    for x in range(8):
        for z in range(8):
            bid = "minecraft:moss_block" if (x < 3 and z < 3) else "minecraft:grass_block"
            vol_floor.set(
                Vec3(x, 0, z),
                BlockState.of(bid),
                CellAttributes(role="floor", face="up"),
            )
    rep_floor = evaluate_texturing_quality(
        vol_floor,
        primary_block="minecraft:grass_block",
        block_index=idx,
    )
    assert rep_floor.details["dominantEvalFace"] == "up"
    assert rep_floor.multi_resolution_score >= 0.70

    # 2) 下面露出の天井（face 未指定・y=2 に蓋を置いて -Y 自動露出判定）: grass_block + dirt は下面 OKLab が一致（土同士）
    vol_ceil = RegionVolume(bounds)
    for x in range(8):
        for z in range(8):
            bid = "minecraft:dirt" if (x < 3 and z < 3) else "minecraft:grass_block"
            vol_ceil.set(
                Vec3(x, 1, z),
                BlockState.of(bid),
                CellAttributes(role="ceiling"),
            )
            # 上面 (+Y) を塞ぎ、-Y のみ露出させる（target_roles=("ceiling",) で天井セルのみ評価）
            vol_ceil.set(
                Vec3(x, 2, z),
                BlockState.of("minecraft:stone"),
                CellAttributes(role="roof_backing"),
            )
    rep_ceil = evaluate_texturing_quality(
        vol_ceil,
        primary_block="minecraft:grass_block",
        target_roles=("ceiling",),
        block_index=idx,
    )
    assert rep_ceil.details["dominantEvalFace"] == "down"
    assert rep_ceil.centroid_delta_e < 0.02
    assert rep_ceil.multi_resolution_score >= 0.90

    # 3) 床 (+Y 露出) と天井 (-Y 露出) が混在するボリュームでも、主材が各セルの評価面ごとに同一面比較されること
    mixed_bounds = AABB(Vec3(0, 0, 0), Vec3(7, 4, 7))
    vol_mixed = RegionVolume(mixed_bounds)
    for x in range(8):
        for z in range(8):
            # 床 (y=0, +Y 露出): grass_block 主材 + moss_block 変化材（上面=緑同士）
            floor_bid = "minecraft:moss_block" if (x < 2 and z < 2) else "minecraft:grass_block"
            vol_mixed.set(
                Vec3(x, 0, z),
                BlockState.of(floor_bid),
                CellAttributes(role="surface"),
            )
            # 天井 (y=3, -Y 露出、y=4 に蓋): grass_block 主材 + dirt 変化材（下面=土同士）
            ceil_bid = "minecraft:dirt" if (x < 2 and z < 2) else "minecraft:grass_block"
            vol_mixed.set(
                Vec3(x, 3, z),
                BlockState.of(ceil_bid),
                CellAttributes(role="surface"),
            )
            vol_mixed.set(
                Vec3(x, 4, z),
                BlockState.of("minecraft:stone"),
                CellAttributes(role="backing"),
            )
    rep_mixed = evaluate_texturing_quality(
        vol_mixed,
        primary_block="minecraft:grass_block",
        target_roles=("surface",),
        block_index=idx,
    )
    assert rep_mixed.centroid_delta_e < 0.02
    assert rep_mixed.multi_resolution_score >= 0.85
    assert rep_mixed.primary_dominance_score >= 0.85
