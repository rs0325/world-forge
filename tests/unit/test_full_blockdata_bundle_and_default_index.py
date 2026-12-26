"""Issue #36 単体テスト: 26.4.1 完全版 BlockData v3 バンドル・全 BlockState 二重形状・既定化・不在時警告。"""

from __future__ import annotations

import gzip
import json
import logging
import subprocess
import sys
import warnings
from pathlib import Path

import pytest

from worldforge.blockdata import (
    BLOCKDATA_BUNDLE_SCHEMA_VERSION,
    BlockSelectionQuery,
    FullBlockDataMissingError,
    FullBlockDataMissingWarning,
    HardConstraints,
    SoftConstraints,
    build_pooled_physical_shapes_payload,
    build_pooled_visual_shapes_payload,
    build_representative_blockdata_v3,
    clear_block_index_cache,
    clear_blockdata_caches,
    default_block_index,
    has_full_blockdata_bundle,
    load_bundle_meta,
    load_full_block_index,
    package_blockdata_dir,
    physical_shape_for_state,
    representative_block_index,
    save_blockdata_bundle,
    visual_shape_for_state,
)
from worldforge.blockdata import store as blockdata_store
from worldforge.blockdata.geometry import _representative_visual_shape_for_state
from worldforge.blockdata.physical import (
    _extractor_source_path,
    _read_extractor_source_bytes,
    _representative_physical_shape_for_state,
    get_default_physical_shape_registry,
)
from worldforge.contracts.types import FACE_INDEX, FACE_ORDER
from worldforge.ir.palette_resolver import compute_mixing_compatibility
from worldforge.model.block import BlockState
from worldforge.model.vec import Vec3
from worldforge.storage.volume import BlockVolume
from worldforge.verify.engine import VerificationEngine


def _clear_all_caches() -> None:
    clear_blockdata_caches()
    clear_block_index_cache()


# ---------------------------------------------------------------------------
# 1. 26.4.1 同梱データの存在・meta.json 整合・全 1,311 ブロック既定ロード
# ---------------------------------------------------------------------------


def test_bundled_26_4_1_full_blockdata_exists_and_loads_without_warning() -> None:
    _clear_all_caches()
    assert has_full_blockdata_bundle("26.4.1") is True

    meta_entry = load_bundle_meta("26.4.1")
    assert meta_entry is not None
    source, meta = meta_entry
    assert source == "package"
    assert meta["schemaVersion"] == BLOCKDATA_BUNDLE_SCHEMA_VERSION
    assert meta["minecraftVersion"] == "26.4.1"
    assert meta["dataVersion"] == 5141
    assert meta["blockCount"] == 1311
    assert meta["visualStateCount"] == 37840
    assert meta["physicalStateCount"] == 37840
    assert 0 < meta["visualUniqueShapeCount"] < meta["visualStateCount"]
    assert 0 < meta["physicalUniqueShapeCount"] < meta["physicalStateCount"]

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        index = default_block_index("26.4.1")
        full_index = load_full_block_index("26.4.1")

    missing_warns = [w for w in caught if issubclass(w.category, FullBlockDataMissingWarning)]
    assert missing_warns == []
    assert index is full_index
    assert index.is_representative is False
    assert len(index) == 1311

    rep_index = representative_block_index("26.4.1")
    assert rep_index.is_representative is True
    assert len(rep_index) < 200


def test_blockdata_bundle_is_lazily_loaded_not_on_import() -> None:
    """モジュール import 時点では完全版 .json.gz をロードせず、初回利用時に遅延ロードされること。"""
    code = (
        "import worldforge.blockdata as bd\n"
        "from worldforge.blockdata import store\n"
        "assert len(store._BLOCKDATA_V3_CACHE) == 0\n"
        "assert len(store._VISUAL_SHAPES_CACHE) == 0\n"
        "assert len(store._PHYSICAL_SHAPES_CACHE) == 0\n"
        "idx = bd.default_block_index()\n"
        "assert len(idx) == 1311\n"
        "assert '26.4.1' in store._BLOCKDATA_V3_CACHE\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


# ---------------------------------------------------------------------------
# 2. 代表 101 種に欠けていた主力建築ブロックの既定選択・S_mix 評価
# ---------------------------------------------------------------------------


def test_major_vanilla_building_blocks_selectable_and_mixable_in_default_index() -> None:
    index = default_block_index()
    assert index.is_representative is False

    major_blocks = (
        "minecraft:sandstone",
        "minecraft:red_sandstone",
        "minecraft:tuff_bricks",
        "minecraft:polished_andesite",
        "minecraft:deepslate_brick_stairs",
        "minecraft:spruce_stairs",
        "minecraft:dark_oak_stairs",
        "minecraft:mud_bricks",
        "minecraft:smooth_stone",
    )
    for bid in major_blocks:
        rec = index.get(bid)
        assert rec is not None, f"完全版インデックスに主力建築ブロックがありません: {bid}"
        assert rec.face_oklab.get("side") is not None, f"side OKLab が欠落しています: {bid}"

    # 既定 index で砂岩系・凝灰岩レンガ系をクエリ選択できること
    sandstone_hits = {
        c.block_id
        for c in index.select(
            BlockSelectionQuery(
                hard=HardConstraints(shapes=("full",)),
                soft=SoftConstraints(material="stone", sub_material="sandstone", theme="classical"),
                limit=20,
            )
        )
    }
    assert "minecraft:sandstone" in sandstone_hits or "minecraft:smooth_sandstone" in sandstone_hits

    # S_mix 評価（同系統の砂岩・凝灰岩レンガ・安山岩系は互換、明度差大や異材質は非互換）
    mix_sand = compute_mixing_compatibility("minecraft:smooth_sandstone", "minecraft:chiseled_sandstone")
    assert mix_sand.compatible is True
    assert mix_sand.score >= 0.70

    mix_tuff = compute_mixing_compatibility("minecraft:tuff_bricks", "minecraft:polished_tuff")
    assert mix_tuff.compatible is True
    assert mix_tuff.score >= 0.70

    mix_andesite = compute_mixing_compatibility("minecraft:polished_andesite", "minecraft:smooth_stone")
    assert mix_andesite.compatible is True
    assert mix_andesite.score >= 0.70

    # 加工度ハードゲート廃止により sandstone x smooth_sandstone は相関補正連続減点で適合する
    mix_sand_proc = compute_mixing_compatibility("minecraft:sandstone", "minecraft:smooth_sandstone")
    assert mix_sand_proc.compatible is True
    assert mix_sand_proc.score >= 0.70

    mix_light_diff = compute_mixing_compatibility("minecraft:stone_bricks", "minecraft:deepslate_bricks")
    assert mix_light_diff.compatible is False
    assert "lightness_mismatch" in mix_light_diff.reasons

    mix_mud_wood = compute_mixing_compatibility("minecraft:mud_bricks", "minecraft:spruce_planks")
    assert mix_mud_wood.compatible is False
    assert "material_mismatch" in mix_mud_wood.reasons


# ---------------------------------------------------------------------------
# 3. 全 BlockState の VisualShape / PhysicalShape 事前抽出テーブル参照検証
# ---------------------------------------------------------------------------


def test_full_visual_and_physical_shapes_cover_diverse_vanilla_states() -> None:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")

        # 凝灰岩レンガ階段（全 facing / half / shape）
        for half in ("bottom", "top"):
            for facing in ("north", "south", "east", "west"):
                for shape in ("straight", "inner_left", "inner_right", "outer_left", "outer_right"):
                    st = f"minecraft:tuff_brick_stairs[facing={facing},half={half},shape={shape}]"
                    vs = visual_shape_for_state(st)
                    ps = physical_shape_for_state(st)
                    assert len(vs.vis_boxes16) >= 2
                    assert len(ps.collision_boxes24) >= 2
                    if half == "bottom":
                        assert vs.face_pixel_count("down") == 256
                        assert ps.sturdy_faces[FACE_INDEX["down"]] is True
                    else:
                        assert vs.face_pixel_count("up") == 256
                        assert ps.sturdy_faces[FACE_INDEX["up"]] is True

        # 赤砂岩ハーフ（bottom / top / double）
        slab_b_v = visual_shape_for_state("minecraft:red_sandstone_slab[type=bottom]")
        slab_b_p = physical_shape_for_state("minecraft:red_sandstone_slab[type=bottom]")
        assert slab_b_v.face_pixel_count("down") == 256
        assert slab_b_v.face_pixel_count("north") == 128
        assert slab_b_p.collision_boxes24 == ((0, 0, 0, 16, 8, 16),)
        assert slab_b_p.sturdy_faces[FACE_INDEX["down"]] is True

        slab_t_v = visual_shape_for_state("minecraft:red_sandstone_slab[type=top]")
        slab_t_p = physical_shape_for_state("minecraft:red_sandstone_slab[type=top]")
        assert slab_t_v.face_pixel_count("up") == 256
        assert slab_t_p.collision_boxes24 == ((0, 8, 0, 16, 16, 16),)
        assert slab_t_p.sturdy_faces[FACE_INDEX["up"]] is True

        # 銅格子（代表未登録のフルサイズ建築ブロック）
        grate_v = visual_shape_for_state("minecraft:copper_grate")
        grate_p = physical_shape_for_state("minecraft:copper_grate")
        assert all(grate_v.face_pixel_count(f) == 256 for f in FACE_ORDER)
        assert grate_p.collision_boxes24 == ((0, 0, 0, 16, 16, 16),)

        # 鉄鎖 / 銅鎖（軸別回転）
        chain_y_v = visual_shape_for_state("minecraft:iron_chain[axis=y]")
        chain_x_v = visual_shape_for_state("minecraft:copper_chain[axis=x]")
        chain_y_p = physical_shape_for_state("minecraft:iron_chain[axis=y]")
        assert chain_y_v.face_pixel_count("up") > 0
        assert chain_y_v.face_pixel_count("down") > 0
        assert chain_x_v.face_pixel_count("east") > 0
        assert chain_x_v.face_pixel_count("west") > 0
        assert len(chain_y_p.collision_boxes24) >= 1

        # エンドロッド
        rod_v = visual_shape_for_state("minecraft:end_rod[facing=up]")
        rod_p = physical_shape_for_state("minecraft:end_rod[facing=up]")
        assert len(rod_v.vis_boxes16) >= 1
        assert rod_v.face_pixel_count("down") > 0
        assert len(rod_p.collision_boxes24) >= 1

        # 竹フェンス（接続あり）
        bfence_v = visual_shape_for_state(
            "minecraft:bamboo_fence[east=true,north=false,south=false,west=true]"
        )
        bfence_p = physical_shape_for_state(
            "minecraft:bamboo_fence[east=true,north=false,south=false,west=true]"
        )
        assert bfence_v.face_pixel_count("east") >= 12
        assert bfence_v.face_pixel_count("west") >= 12
        assert max(b[4] for b in bfence_p.collision_boxes24) == 24

        # ドア開閉（トウヒドア）
        door_closed_v = visual_shape_for_state(
            "minecraft:spruce_door[facing=north,half=lower,hinge=left,open=false]"
        )
        door_open_v = visual_shape_for_state(
            "minecraft:spruce_door[facing=north,half=lower,hinge=left,open=true]"
        )
        door_closed_p = physical_shape_for_state(
            "minecraft:spruce_door[facing=north,half=lower,hinge=left,open=false]"
        )
        assert door_closed_v.face_pixel_count("south") == 256
        assert door_open_v.face_pixel_count("west") == 256
        assert door_closed_p.open_collision_boxes24 is not None

        # エンティティ描画ブロック（チェスト・旗・壁掛け旗・看板・頭蓋骨）が非空補完されていること
        chest_v = visual_shape_for_state("minecraft:chest[facing=north,type=single]")
        assert len(chest_v.vis_boxes16) == 1
        banner_v = visual_shape_for_state("minecraft:white_banner[rotation=0]")
        assert len(banner_v.vis_boxes16) >= 1
        wall_banner_v = visual_shape_for_state("minecraft:red_wall_banner[facing=north]")
        assert len(wall_banner_v.vis_boxes16) >= 1
        sign_v = visual_shape_for_state("minecraft:oak_sign[rotation=0]")
        assert len(sign_v.vis_boxes16) >= 1
        wall_sign_v = visual_shape_for_state("minecraft:oak_wall_sign[facing=east]")
        assert len(wall_sign_v.vis_boxes16) >= 1
        skull_v = visual_shape_for_state("minecraft:skeleton_skull[rotation=0]")
        assert len(skull_v.vis_boxes16) >= 1

    missing_warns = [w for w in caught if issubclass(w.category, FullBlockDataMissingWarning)]
    assert missing_warns == []


def test_pooled_physical_store_mapping_contract_and_single_cache(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """PooledPhysicalShapeStore の Mapping 契約（len == iter件数）と単一キャッシュ共有・旧JSONL非バイパスを検証する。"""
    from worldforge.blockdata import physical as physical_mod

    _clear_all_caches()
    reg = get_default_physical_shape_registry("26.4.1", require_full=True)
    store = blockdata_store.load_full_physical_shapes("26.4.1", require_full=True)
    assert reg is store
    assert store is not None
    assert store.total_state_count == 37840
    iter_count = sum(1 for _ in store)
    assert len(store) == iter_count
    assert 0 < len(store) < store.total_state_count

    # 旧 shape-extractor JSONL だけが存在する未収録バージョンでは require_full=True をバイパスしないこと
    legacy_ver = "99.88.77"
    legacy_dir = tmp_path / legacy_ver
    legacy_dir.mkdir(parents=True)
    (legacy_dir / f"physical-shapes-{legacy_ver}.jsonl").write_text(
        json.dumps({"stateKey": "minecraft:stone", "sturdyFaces": [True] * 6, "collisionBoxes24": []}),
        encoding="utf-8",
    )
    monkeypatch.setattr(physical_mod, "_extractor_cache_dir", lambda: tmp_path)
    with pytest.raises(FullBlockDataMissingError, match=legacy_ver):
        get_default_physical_shape_registry(legacy_ver, require_full=True)
    with pytest.warns(FullBlockDataMissingWarning, match=legacy_ver):
        fallback_reg = get_default_physical_shape_registry(legacy_ver, require_full=False)
    assert isinstance(fallback_reg, dict)


def test_verification_engine_propagates_minecraft_version_and_warns_when_missing() -> None:
    """VerificationEngine が指定バージョンを形状解決へ伝播し、未収録版では警告を発出すること。"""
    _clear_all_caches()
    vol = BlockVolume()
    vol.set(Vec3(0, 0, 0), BlockState.parse("minecraft:stone_bricks"), source_id="base")
    engine = VerificationEngine(minecraft_version="99.99.99")
    with pytest.warns(FullBlockDataMissingWarning, match="99.99.99"):
        report = engine.verify(vol, build_id="ver_prop_test", revision=1, ground_y=0)
    assert report.minecraft_version == "99.99.99"


def test_shape_extractor_java_resource_bundled_and_synced() -> None:
    """ShapeExtractorMain.java がパッケージ内リソースに同梱され tools/ 側と一致すること。"""
    bundled_bytes = _read_extractor_source_bytes()
    dev_bytes = _extractor_source_path().read_bytes()
    assert bundled_bytes == dev_bytes
    assert b"outlineBoxes24" in bundled_bytes


# ---------------------------------------------------------------------------
# 4. 未抽出バージョンの不在警告・ロガー警告・require_full=True エラー
# ---------------------------------------------------------------------------


def test_missing_version_warns_explicitly_and_raises_when_require_full(
    caplog: pytest.LogCaptureFixture,
) -> None:
    missing_ver = "99.99.99"
    _clear_all_caches()

    # require_full=False: 必ず FullBlockDataMissingWarning とロガー警告を発出し is_representative=True を返す
    with caplog.at_level(logging.WARNING, logger="worldforge.blockdata.store"):
        with pytest.warns(FullBlockDataMissingWarning) as record:
            idx = default_block_index(missing_ver, require_full=False)

    assert idx.is_representative is True
    assert idx.version == missing_ver
    msg = str(record[0].message)
    assert missing_ver in msg
    assert f"worldforge-extract-blockdata --version {missing_ver}" in msg
    assert any(missing_ver in rec.message for rec in caplog.records)

    # require_full=True / load_full_block_index: 例外送出
    with pytest.raises(FullBlockDataMissingError, match=missing_ver):
        default_block_index(missing_ver, require_full=True)
    with pytest.raises(FullBlockDataMissingError, match=missing_ver):
        load_full_block_index(missing_ver)

    # Visual / Physical 形状ローダーも未抽出バージョンでは黙ってフォールバックせず必ず警告・エラー
    with pytest.warns(FullBlockDataMissingWarning, match=missing_ver):
        vs = visual_shape_for_state("minecraft:stone_bricks", version=missing_ver)
    assert vs.face_pixel_count("up") == 256
    with pytest.raises(FullBlockDataMissingError, match=missing_ver):
        visual_shape_for_state("minecraft:stone_bricks", version=missing_ver, require_full=True)

    with pytest.warns(FullBlockDataMissingWarning, match=missing_ver):
        ps = physical_shape_for_state("minecraft:stone_bricks", version=missing_ver)
    assert ps.sturdy_faces == (True, True, True, True, True, True)
    with pytest.raises(FullBlockDataMissingError, match=missing_ver):
        physical_shape_for_state("minecraft:stone_bricks", version=missing_ver, require_full=True)


# ---------------------------------------------------------------------------
# 5. ローカルキャッシュ読込と優先順位（パッケージ同梱 > ローカルキャッシュ > 警告付きフォールバック）
# ---------------------------------------------------------------------------


def test_load_priority_package_over_cache_over_warning_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    custom_ver = "99.1.0"
    monkeypatch.setattr(
        blockdata_store,
        "blockdata_cache_dir",
        lambda version=None: (tmp_path / version) if version is not None else tmp_path,
    )
    _clear_all_caches()

    # 1) キャッシュ不在時は警告付きフォールバック
    with pytest.warns(FullBlockDataMissingWarning, match=custom_ver):
        fallback_idx = default_block_index(custom_ver)
    assert fallback_idx.is_representative is True

    # 2) ローカルキャッシュにカスタム版バンドルを保存すると警告なしで完全版としてロードされる
    rep_data = build_representative_blockdata_v3(version=custom_ver, data_version=9999)
    stone_only_blocks = {"minecraft:stone_bricks": rep_data["blocks"]["minecraft:stone_bricks"]}
    custom_bd = {
        **rep_data,
        "blocks": stone_only_blocks,
        "families": {},
        "physicalShapes": {},
    }
    st_stone = BlockState.parse("minecraft:stone_bricks")
    vis_payload = build_pooled_visual_shapes_payload(
        version=custom_ver,
        data_version=9999,
        blocks=stone_only_blocks,
        shapes_by_block={
            "minecraft:stone_bricks": [({}, _representative_visual_shape_for_state(st_stone))]
        },
    )
    phys_payload = build_pooled_physical_shapes_payload(
        version=custom_ver,
        data_version=9999,
        blocks=stone_only_blocks,
        shapes_by_block={
            "minecraft:stone_bricks": [({}, _representative_physical_shape_for_state(st_stone))]
        },
    )
    save_blockdata_bundle(
        tmp_path / custom_ver,
        version=custom_ver,
        data_version=9999,
        blockdata_v3=custom_bd,
        visual_shapes_payload=vis_payload,
        physical_shapes_payload=phys_payload,
    )

    _clear_all_caches()
    meta_entry = load_bundle_meta(custom_ver)
    assert meta_entry is not None
    assert meta_entry[0] == "cache"

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        cached_idx = default_block_index(custom_ver, require_full=True)
        cached_vs = visual_shape_for_state("minecraft:stone_bricks", version=custom_ver, require_full=True)
        cached_ps = physical_shape_for_state("minecraft:stone_bricks", version=custom_ver, require_full=True)

    assert [w for w in caught if issubclass(w.category, FullBlockDataMissingWarning)] == []
    assert cached_idx.is_representative is False
    assert len(cached_idx) == 1
    assert cached_vs.face_pixel_count("up") == 256
    assert cached_ps.sturdy_faces == (True, True, True, True, True, True)

    # 3) パッケージ同梱 (26.4.1) はローカルキャッシュに同名ディレクトリがあっても同梱を最優先する
    save_blockdata_bundle(
        tmp_path / "26.4.1",
        version="26.4.1",
        data_version=1,
        blockdata_v3=custom_bd,
        visual_shapes_payload=vis_payload,
        physical_shapes_payload=phys_payload,
    )
    _clear_all_caches()
    pkg_meta = load_bundle_meta("26.4.1")
    assert pkg_meta is not None
    assert pkg_meta[0] == "package"
    pkg_idx = default_block_index("26.4.1")
    assert len(pkg_idx) == 1311
    _clear_all_caches()


# ---------------------------------------------------------------------------
# 6. 同梱バンドルに Mojang 生アセット・OS ユーザー名が一切含まれないこと
# ---------------------------------------------------------------------------


def test_bundled_files_contain_no_mojang_assets_or_os_usernames() -> None:
    bundle_dir = package_blockdata_dir("26.4.1")
    expected_files = {
        "meta.json",
        "blockdata_v3.json.gz",
        "visual_shapes.json.gz",
        "physical_shapes.json.gz",
    }
    actual_files = {p.name for p in bundle_dir.iterdir() if p.is_file()}
    assert actual_files == expected_files

    png_magic = b"\x89PNG\r\n\x1a\n"
    zip_magic = b"PK\x03\x04"
    forbidden_tokens = (
        "".join(("r", "y", "u", "m", "a")),
        "".join(("r", "y", "u", "m", "a", "n")),
    )

    total_bytes = 0
    for path in sorted(bundle_dir.iterdir()):
        raw = path.read_bytes()
        total_bytes += len(raw)
        assert png_magic not in raw
        assert zip_magic not in raw
        text = (
            gzip.decompress(raw).decode("utf-8")
            if path.suffix == ".gz"
            else raw.decode("utf-8")
        )
        lowered = text.lower()
        for token in forbidden_tokens:
            assert token not in lowered, f"禁止識別子が同梱データに含まれています: {path.name}"
        # JSON として正常パースでき、生モデル要素配列やテクスチャ PNG 参照を含まないこと
        parsed = json.loads(text)
        assert isinstance(parsed, dict)
        assert "elements" not in parsed

    # 圧縮バンドル合計サイズが 2 MiB 以下に収まっていること
    assert total_bytes <= 2 * 1024 * 1024
