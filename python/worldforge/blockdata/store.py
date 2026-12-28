"""バージョン別 BlockData v3・二重形状プールバンドルの保存・読込・キャッシュ管理。

読込優先順位:
  1. パッケージ同梱 ``worldforge/blockdata/data/<version>/`` (``importlib.resources`` 経由)
  2. ローカル永続キャッシュ ``%LOCALAPPDATA%/worldforge/cache/blockdata/<version>/``
     （非 Windows は ``~/.cache/worldforge/blockdata/<version>/``）

Mojang の生画像 PNG・生モデル JSON・JAR バイナリは一切保存・同梱せず、
派生属性テーブル・ユニーク形状プール（整数 ID 参照）・軸縮約状態マップのみを
``.json.gz`` 形式で永続化する。すべての読込は初回利用時の遅延ロードとする。
"""

from __future__ import annotations

import gzip
import importlib.resources
import json
import logging
import os
import warnings
from collections.abc import Iterator, Mapping, Sequence
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from worldforge.contracts.types import BlockPhysicalShape, BlockVisualShape
from worldforge.model.block import BlockState
from worldforge.model.errors import (
    FullBlockDataMissingError,
    FullBlockDataMissingWarning,
    WorldForgeError,
)
from worldforge.storage._export_utils import DEFAULT_MINECRAFT_VERSION

if TYPE_CHECKING:
    from worldforge.blockdata.geometry import BlockVisualMaskIndex

logger = logging.getLogger(__name__)

BLOCKDATA_BUNDLE_SCHEMA_VERSION = "worldforge.blockdata_bundle.v1"
VISUAL_SHAPES_POOL_SCHEMA_VERSION = "worldforge.visual_shapes_pool.v1"
PHYSICAL_SHAPES_POOL_SCHEMA_VERSION = "worldforge.physical_shapes_pool.v1"

BUNDLE_META_FILENAME = "meta.json"
BUNDLE_BLOCKDATA_FILENAME = "blockdata_v3.json.gz"
BUNDLE_VISUAL_SHAPES_FILENAME = "visual_shapes.json.gz"
BUNDLE_PHYSICAL_SHAPES_FILENAME = "physical_shapes.json.gz"

_PACKAGE_DATA_DIR = Path(__file__).resolve().parent / "data"


def package_blockdata_dir(version: str = DEFAULT_MINECRAFT_VERSION) -> Path:
    """ソースツリー内のバージョン別同梱データディレクトリを返す。"""
    return _PACKAGE_DATA_DIR / version


def blockdata_cache_dir(version: str | None = None) -> Path:
    """OS 標準の WorldForge 事前抽出 BlockData ローカル永続キャッシュディレクトリを返す。"""
    local_app_data = os.environ.get("LOCALAPPDATA")
    if os.name == "nt" and local_app_data:
        base = Path(local_app_data) / "worldforge" / "cache" / "blockdata"
    else:
        base = Path.home() / ".cache" / "worldforge" / "blockdata"
    return (base / version) if version is not None else base


def _write_deterministic_json_gz(path: Path, payload: Mapping[str, Any]) -> int:
    """決定論的 gzip (mtime=0, compresslevel=9) でコンパクト JSON を書き出し、バイト数を返す。"""
    raw = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as fh:
        with gzip.GzipFile(filename="", mode="wb", fileobj=fh, compresslevel=9, mtime=0) as gz:
            gz.write(raw)
    return path.stat().st_size


def _read_json_gz_bytes(data: bytes) -> dict[str, Any]:
    return json.loads(gzip.decompress(data).decode("utf-8"))


def _resolve_package_bundle_file_bytes(version: str, filename: str) -> bytes | None:
    """パッケージ同梱 ``data/<version>/`` から対象ファイルを読み込む。"""
    pkg_dir = importlib.resources.files("worldforge.blockdata").joinpath("data", version)
    pkg_meta = pkg_dir.joinpath(BUNDLE_META_FILENAME)
    pkg_file = pkg_dir.joinpath(filename)
    if pkg_meta.is_file() and pkg_file.is_file():
        return pkg_file.read_bytes()
    return None


def _resolve_bundle_file_bytes(version: str, filename: str) -> tuple[str, bytes] | None:
    """優先順位 (1) パッケージ同梱 -> (2) ローカル永続キャッシュ の順で対象ファイルを読む。"""
    pkg_bytes = _resolve_package_bundle_file_bytes(version, filename)
    if pkg_bytes is not None:
        return "package", pkg_bytes

    cache_ver_dir = blockdata_cache_dir(version)
    cache_meta = cache_ver_dir / BUNDLE_META_FILENAME
    cache_file = cache_ver_dir / filename
    if cache_meta.is_file() and cache_file.is_file():
        return "cache", cache_file.read_bytes()

    return None


def warn_or_raise_missing_full_blockdata(
    version: str,
    *,
    require_full: bool = False,
    target: str = "BlockData v3",
    stacklevel: int = 3,
) -> None:
    """完全版バンドル不在時に例外送出または警告発出＋ロガー警告を行う。"""
    expected_cache = blockdata_cache_dir(version)
    extract_cmd = f"worldforge-extract-blockdata --version {version}"
    message = (
        f"Minecraft {version} の事前抽出済み完全版 {target} バンドルが"
        f"パッケージ同梱・ローカルキャッシュ ({expected_cache}) のいずれにも見つかりません。"
        f"抽出コマンド `{extract_cmd}` を実行して完全版データを生成してください。"
    )
    if require_full:
        raise FullBlockDataMissingError(message)
    fallback_message = f"{message} CI・テスト用の代表データへフォールバックします。"
    logger.warning("%s", fallback_message)
    warnings.warn(fallback_message, FullBlockDataMissingWarning, stacklevel=stacklevel)


def has_full_blockdata_bundle(version: str = DEFAULT_MINECRAFT_VERSION) -> bool:
    """指定バージョンの完全版バンドル 4 ファイルが同梱またはキャッシュに揃っているか返す。"""
    for filename in (
        BUNDLE_META_FILENAME,
        BUNDLE_BLOCKDATA_FILENAME,
        BUNDLE_VISUAL_SHAPES_FILENAME,
        BUNDLE_PHYSICAL_SHAPES_FILENAME,
    ):
        if _resolve_bundle_file_bytes(version, filename) is None:
            return False
    return True


def load_bundle_meta(version: str = DEFAULT_MINECRAFT_VERSION) -> tuple[str, dict[str, Any]] | None:
    """指定バージョンのバンドル ``meta.json`` を ``(source, meta_dict)`` で返す。不在なら ``None``。"""
    found = _resolve_bundle_file_bytes(version, BUNDLE_META_FILENAME)
    if found is None:
        return None
    source, raw = found
    return source, json.loads(raw.decode("utf-8"))


# ---------------------------------------------------------------------------
# ユニーク形状プール重複排除＋非影響プロパティ軸の自動縮約
# ---------------------------------------------------------------------------


def _reduce_block_state_mapping(
    block_id: str,
    block_props: Mapping[str, Sequence[str]],
    block_default: Mapping[str, str],
    state_to_shape_id: Sequence[tuple[Mapping[str, str], int]],
) -> dict[str, Any]:
    """単一ブロックの全状態 -> shapeId 写像から非影響プロパティ軸を自動縮約した辞書を構築する。"""
    if not state_to_shape_id:
        raise WorldForgeError(f"{block_id}: 状態マッピングが空です")

    unique_ids = {sid for _, sid in state_to_shape_id}
    if len(unique_ids) == 1:
        return {"shapeId": next(iter(unique_ids))}

    prop_names = sorted(block_props.keys())
    active_axes: list[str] = []
    for prop in prop_names:
        groups: dict[tuple[str, ...], set[int]] = {}
        varies = False
        for props, sid in state_to_shape_id:
            other_key = tuple(props.get(other, "") for other in prop_names if other != prop)
            bucket = groups.setdefault(other_key, set())
            bucket.add(sid)
            if len(bucket) > 1:
                varies = True
                break
        if varies:
            active_axes.append(prop)

    if not active_axes:
        return {"shapeId": state_to_shape_id[0][1]}

    defaults = [
        str(block_default.get(ax, block_props[ax][0] if block_props[ax] else ""))
        for ax in active_axes
    ]
    states_map: dict[str, int] = {}
    for props, sid in state_to_shape_id:
        key = "|".join(str(props.get(ax, d)) for ax, d in zip(active_axes, defaults, strict=True))
        prev = states_map.get(key)
        if prev is not None and prev != sid:
            raise WorldForgeError(
                f"{block_id}: 軸縮約後にキー衝突が発生しました ({active_axes}, key={key!r})"
            )
        states_map[key] = sid

    return {
        "axes": active_axes,
        "defaults": defaults,
        "states": dict(sorted(states_map.items())),
    }


def _round_box16_for_pool(box: tuple[float, float, float, float, float, float]) -> tuple[float, ...]:
    return tuple(round(float(v), 4) for v in box)


def _format_pool_box16(box: tuple[float, ...]) -> list[int | float]:
    return [int(v) if float(v).is_integer() else float(v) for v in box]


def build_pooled_visual_shapes_payload(
    *,
    version: str,
    data_version: int,
    blocks: Mapping[str, Mapping[str, Any]],
    shapes_by_block: Mapping[str, Sequence[tuple[Mapping[str, str], BlockVisualShape]]],
) -> dict[str, Any]:
    """全 BlockState の ``BlockVisualShape`` をユニーク形状プール＋軸縮約マップへ変換する。"""
    pool_index: dict[tuple[Any, ...], int] = {}
    pool_entries: list[dict[str, Any]] = []
    block_entries: dict[str, dict[str, Any]] = {}
    total_states = 0

    for block_id in sorted(blocks.keys()):
        info = blocks[block_id]
        block_props = info.get("properties", {})
        block_default = info.get("default", {})
        pairs = shapes_by_block.get(block_id, ())
        state_to_id: list[tuple[Mapping[str, str], int]] = []

        for props, shape in pairs:
            face_hex = tuple(
                tuple(f"{int(word):016x}" for word in shape.vis_face16[f_idx])
                for f_idx in range(6)
            )
            boxes_key = tuple(_round_box16_for_pool(b) for b in shape.vis_boxes16)
            sig = (face_hex, boxes_key)
            sid = pool_index.get(sig)
            if sid is None:
                sid = len(pool_entries)
                pool_index[sig] = sid
                pool_entries.append(
                    {
                        "visFace16": [list(words) for words in face_hex],
                        "visBoxes16": [_format_pool_box16(b) for b in boxes_key],
                    }
                )
            state_to_id.append((props, sid))

        total_states += len(state_to_id)
        block_entries[block_id] = _reduce_block_state_mapping(
            block_id, block_props, block_default, state_to_id
        )

    return {
        "schemaVersion": VISUAL_SHAPES_POOL_SCHEMA_VERSION,
        "minecraftVersion": version,
        "dataVersion": int(data_version),
        "blockCount": len(block_entries),
        "stateCount": total_states,
        "uniqueShapeCount": len(pool_entries),
        "pool": pool_entries,
        "blocks": block_entries,
    }


def build_pooled_physical_shapes_payload(
    *,
    version: str,
    data_version: int,
    blocks: Mapping[str, Mapping[str, Any]],
    shapes_by_block: Mapping[str, Sequence[tuple[Mapping[str, str], BlockPhysicalShape]]],
) -> dict[str, Any]:
    """全 BlockState の ``BlockPhysicalShape`` をユニーク形状プール＋軸縮約マップへ変換する。"""
    pool_index: dict[tuple[Any, ...], int] = {}
    pool_entries: list[dict[str, Any]] = []
    block_entries: dict[str, dict[str, Any]] = {}
    total_states = 0

    for block_id in sorted(blocks.keys()):
        info = blocks[block_id]
        block_props = info.get("properties", {})
        block_default = info.get("default", {})
        pairs = shapes_by_block.get(block_id, ())
        state_to_id: list[tuple[Mapping[str, str], int]] = []

        for props, shape in pairs:
            stored_outline = (
                shape.outline_boxes24
                if (
                    shape.outline_boxes24 is not None
                    and shape.outline_boxes24 != shape.collision_boxes24
                )
                else None
            )
            sig = (
                shape.sturdy_faces,
                shape.collision_boxes24,
                shape.open_collision_boxes24,
                shape.support_tags,
                stored_outline,
            )
            sid = pool_index.get(sig)
            if sid is None:
                sid = len(pool_entries)
                pool_index[sig] = sid
                entry: dict[str, Any] = {
                    "sturdyFaces": list(shape.sturdy_faces),
                    "collisionBoxes24": [list(b) for b in shape.collision_boxes24],
                    "supportTags": list(shape.support_tags),
                }
                if shape.open_collision_boxes24 is not None:
                    entry["openCollisionBoxes24"] = [
                        list(b) for b in shape.open_collision_boxes24
                    ]
                if stored_outline is not None:
                    entry["outlineBoxes24"] = [list(b) for b in stored_outline]
                pool_entries.append(entry)
            state_to_id.append((props, sid))

        total_states += len(state_to_id)
        block_entries[block_id] = _reduce_block_state_mapping(
            block_id, block_props, block_default, state_to_id
        )

    return {
        "schemaVersion": PHYSICAL_SHAPES_POOL_SCHEMA_VERSION,
        "minecraftVersion": version,
        "dataVersion": int(data_version),
        "blockCount": len(block_entries),
        "stateCount": total_states,
        "uniqueShapeCount": len(pool_entries),
        "pool": pool_entries,
        "blocks": block_entries,
    }


# ---------------------------------------------------------------------------
# 実行時 O(1) プール型ストア
# ---------------------------------------------------------------------------


def _lookup_shape_id(entry: Mapping[str, Any], props: Mapping[str, str]) -> int | None:
    if "shapeId" in entry:
        return int(entry["shapeId"])
    axes: Sequence[str] = entry["axes"]
    defaults: Sequence[str] = entry["defaults"]
    states: Mapping[str, int] = entry["states"]
    key = "|".join(str(props.get(ax, d)) for ax, d in zip(axes, defaults, strict=True))
    sid = states.get(key)
    if sid is not None:
        return int(sid)
    # 未知のプロパティ値が渡された場合は既定値へフォールバックせず None を返す
    return None


class PooledVisualShapeStore:
    """ユニーク形状プール＋軸縮約マップから O(1) で ``BlockVisualShape`` を解決するストア。"""

    def __init__(self, payload: Mapping[str, Any], *, source: str = "package") -> None:
        if payload.get("schemaVersion") != VISUAL_SHAPES_POOL_SCHEMA_VERSION:
            raise WorldForgeError(
                f"未対応の visual_shapes プールスキーマです: {payload.get('schemaVersion')!r}"
            )
        self.version = str(payload["minecraftVersion"])
        self.data_version = int(payload["dataVersion"])
        self.block_count = int(payload["blockCount"])
        self.state_count = int(payload["stateCount"])
        self.unique_shape_count = int(payload["uniqueShapeCount"])
        self.source = source

        pool_parsed: list[tuple[np.ndarray, tuple[tuple[float, float, float, float, float, float], ...]]] = []
        for item in payload["pool"]:
            arr = np.array(
                [[int(str(w), 16) for w in words] for words in item["visFace16"]],
                dtype=np.uint64,
            )
            arr.setflags(write=False)
            boxes = tuple(
                (float(b[0]), float(b[1]), float(b[2]), float(b[3]), float(b[4]), float(b[5]))
                for b in item.get("visBoxes16", ())
            )
            pool_parsed.append((arr, boxes))
        self._pool = tuple(pool_parsed)
        self._blocks: dict[str, Mapping[str, Any]] = dict(payload["blocks"])
        self._cache: dict[str, BlockVisualShape] = {}

    def has_block(self, block_id: str) -> bool:
        return block_id in self._blocks

    @cached_property
    def mask_index(self) -> BlockVisualMaskIndex:
        """初回アクセス時に全固有形状のマスクを構築する。"""
        from worldforge.blockdata.geometry import BlockVisualMaskIndex

        return BlockVisualMaskIndex(self._pool)

    def resolve_shape_id(self, state: BlockState | str) -> int | None:
        """状態に対応する固有形状 ID を返す。未知の状態は None。"""
        parsed = BlockState.parse(state) if isinstance(state, str) else state
        entry = self._blocks.get(parsed.id)
        return _lookup_shape_id(entry, dict(parsed.properties)) if entry is not None else None

    def resolve(self, state: BlockState | str) -> BlockVisualShape | None:
        parsed = BlockState.parse(state) if isinstance(state, str) else state
        key = parsed.to_string()
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        sid = self.resolve_shape_id(parsed)
        if sid is None:
            return None
        vis_face16, vis_boxes16 = self._pool[sid]
        shape = BlockVisualShape(state_key=key, vis_face16=vis_face16, vis_boxes16=vis_boxes16)
        self._cache[key] = shape
        return shape


class PooledPhysicalShapeStore(Mapping[str, BlockPhysicalShape]):
    """ユニーク形状プール＋軸縮約マップから O(1) で ``BlockPhysicalShape`` を解決する Mapping 互換ストア。"""

    def __init__(self, payload: Mapping[str, Any], *, source: str = "package") -> None:
        if payload.get("schemaVersion") != PHYSICAL_SHAPES_POOL_SCHEMA_VERSION:
            raise WorldForgeError(
                f"未対応の physical_shapes プールスキーマです: {payload.get('schemaVersion')!r}"
            )
        self.version = str(payload["minecraftVersion"])
        self.data_version = int(payload["dataVersion"])
        self.block_count = int(payload["blockCount"])
        self.total_state_count = int(payload["stateCount"])
        self.state_count = self.total_state_count
        self.unique_shape_count = int(payload["uniqueShapeCount"])
        self.source = source

        pool_parsed: list[
            tuple[
                tuple[bool, bool, bool, bool, bool, bool],
                tuple[tuple[int, int, int, int, int, int], ...],
                tuple[tuple[int, int, int, int, int, int], ...] | None,
                tuple[str, ...],
                tuple[tuple[int, int, int, int, int, int], ...] | None,
            ]
        ] = []
        for item in payload["pool"]:
            sturdy = tuple(bool(v) for v in item["sturdyFaces"])
            boxes = tuple(tuple(int(v) for v in b) for b in item.get("collisionBoxes24", ()))
            open_raw = item.get("openCollisionBoxes24")
            open_boxes = (
                tuple(tuple(int(v) for v in b) for b in open_raw)
                if open_raw is not None
                else None
            )
            tags = tuple(str(t) for t in item.get("supportTags", ()))
            outline_raw = item.get("outlineBoxes24")
            outline_boxes = (
                tuple(tuple(int(v) for v in b) for b in outline_raw)
                if outline_raw is not None
                else None
            )
            pool_parsed.append((sturdy, boxes, open_boxes, tags, outline_boxes))  # type: ignore[arg-type]
        self._pool = tuple(pool_parsed)
        self._blocks: dict[str, Mapping[str, Any]] = dict(payload["blocks"])
        self._reduced_entry_count = sum(
            1 if "shapeId" in entry else len(entry["states"])
            for entry in self._blocks.values()
        )
        self._cache: dict[str, BlockPhysicalShape] = {}

    def has_block(self, block_id: str) -> bool:
        return block_id in self._blocks

    def resolve(self, state: BlockState | str) -> BlockPhysicalShape | None:
        parsed = BlockState.parse(state) if isinstance(state, str) else state
        key = parsed.to_string()
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        entry = self._blocks.get(parsed.id)
        if entry is None:
            return None
        sid = _lookup_shape_id(entry, dict(parsed.properties))
        if sid is None:
            return None
        sturdy, boxes, open_boxes, tags, outline_boxes = self._pool[sid]
        shape = BlockPhysicalShape(
            state_key=key,
            sturdy_faces=sturdy,
            collision_boxes24=boxes,
            open_collision_boxes24=open_boxes,
            support_tags=tags,
            outline_boxes24=outline_boxes,
        )
        self._cache[key] = shape
        return shape

    def __getitem__(self, key: str) -> BlockPhysicalShape:
        shape = self.resolve(key)
        if shape is None:
            raise KeyError(key)
        return shape

    def __contains__(self, key: object) -> bool:
        if not isinstance(key, str):
            return False
        try:
            return self.resolve(key) is not None
        except WorldForgeError:
            return False

    def __len__(self) -> int:
        return self._reduced_entry_count

    def __iter__(self) -> Iterator[str]:
        for block_id, entry in self._blocks.items():
            if "shapeId" in entry:
                yield block_id
            else:
                axes: Sequence[str] = entry["axes"]
                for state_key in entry["states"]:
                    vals = state_key.split("|")
                    props_str = ",".join(f"{a}={v}" for a, v in zip(axes, vals, strict=True))
                    yield f"{block_id}[{props_str}]"


# ---------------------------------------------------------------------------
# 保存・遅延ロード API
# ---------------------------------------------------------------------------


def save_blockdata_bundle(
    dest_dir: Path,
    *,
    version: str,
    data_version: int,
    blockdata_v3: Mapping[str, Any],
    visual_shapes_payload: Mapping[str, Any],
    physical_shapes_payload: Mapping[str, Any],
) -> dict[str, Any]:
    """完全版 BlockData v3・Visual/Physical プール・``meta.json`` の 4 ファイルを保存する。"""
    dest_dir.mkdir(parents=True, exist_ok=True)

    # physicalShapes は専用プールへ分離済みのため、重複膨張を防ぎ空辞書で格納する
    compact_v3 = dict(blockdata_v3)
    compact_v3["physicalShapes"] = {}

    bd_size = _write_deterministic_json_gz(dest_dir / BUNDLE_BLOCKDATA_FILENAME, compact_v3)
    vis_size = _write_deterministic_json_gz(
        dest_dir / BUNDLE_VISUAL_SHAPES_FILENAME, visual_shapes_payload
    )
    phys_size = _write_deterministic_json_gz(
        dest_dir / BUNDLE_PHYSICAL_SHAPES_FILENAME, physical_shapes_payload
    )

    meta: dict[str, Any] = {
        "schemaVersion": BLOCKDATA_BUNDLE_SCHEMA_VERSION,
        "minecraftVersion": version,
        "dataVersion": int(data_version),
        "blockCount": len(compact_v3["blocks"]),
        "visualStateCount": int(visual_shapes_payload["stateCount"]),
        "visualUniqueShapeCount": int(visual_shapes_payload["uniqueShapeCount"]),
        "physicalStateCount": int(physical_shapes_payload["stateCount"]),
        "physicalUniqueShapeCount": int(physical_shapes_payload["uniqueShapeCount"]),
        "files": {
            "blockdataV3": BUNDLE_BLOCKDATA_FILENAME,
            "visualShapes": BUNDLE_VISUAL_SHAPES_FILENAME,
            "physicalShapes": BUNDLE_PHYSICAL_SHAPES_FILENAME,
        },
        "fileSizes": {
            BUNDLE_BLOCKDATA_FILENAME: bd_size,
            BUNDLE_VISUAL_SHAPES_FILENAME: vis_size,
            BUNDLE_PHYSICAL_SHAPES_FILENAME: phys_size,
        },
    }
    meta_path = dest_dir / BUNDLE_META_FILENAME
    meta_path.write_text(
        json.dumps(meta, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return meta


_BLOCKDATA_V3_CACHE: dict[str, tuple[str, dict[str, Any]]] = {}
_VISUAL_SHAPES_CACHE: dict[str, PooledVisualShapeStore] = {}
_PHYSICAL_SHAPES_CACHE: dict[str, PooledPhysicalShapeStore] = {}


def load_full_blockdata_v3(
    version: str = DEFAULT_MINECRAFT_VERSION,
    *,
    require_full: bool = False,
) -> dict[str, Any] | None:
    """完全版 BlockData v3 辞書を遅延ロードする。不在時は警告または例外を送出する。"""
    cached = _BLOCKDATA_V3_CACHE.get(version)
    if cached is not None:
        return cached[1]
    found = _resolve_bundle_file_bytes(version, BUNDLE_BLOCKDATA_FILENAME)
    if found is None:
        warn_or_raise_missing_full_blockdata(
            version, require_full=require_full, target="BlockData v3", stacklevel=3
        )
        return None
    source, raw = found
    loaded = _read_json_gz_bytes(raw)
    _BLOCKDATA_V3_CACHE[version] = (source, loaded)
    return loaded


def load_full_visual_shapes(
    version: str = DEFAULT_MINECRAFT_VERSION,
    *,
    require_full: bool = False,
) -> PooledVisualShapeStore | None:
    """完全版 VisualShape プールストアを遅延ロードする。不在時は警告または例外を送出する。"""
    cached = _VISUAL_SHAPES_CACHE.get(version)
    if cached is not None:
        return cached
    found = _resolve_bundle_file_bytes(version, BUNDLE_VISUAL_SHAPES_FILENAME)
    if found is None:
        warn_or_raise_missing_full_blockdata(
            version, require_full=require_full, target="VisualShape", stacklevel=3
        )
        return None
    source, raw = found
    store = PooledVisualShapeStore(_read_json_gz_bytes(raw), source=source)
    _VISUAL_SHAPES_CACHE[version] = store
    return store


def load_full_physical_shapes(
    version: str = DEFAULT_MINECRAFT_VERSION,
    *,
    require_full: bool = False,
) -> PooledPhysicalShapeStore | None:
    """完全版 PhysicalShape プールストアを遅延ロードする。不在時は警告または例外を送出する。"""
    cached = _PHYSICAL_SHAPES_CACHE.get(version)
    if cached is not None:
        return cached
    found = _resolve_bundle_file_bytes(version, BUNDLE_PHYSICAL_SHAPES_FILENAME)
    if found is None:
        warn_or_raise_missing_full_blockdata(
            version, require_full=require_full, target="PhysicalShape", stacklevel=3
        )
        return None
    source, raw = found
    store = PooledPhysicalShapeStore(_read_json_gz_bytes(raw), source=source)
    _PHYSICAL_SHAPES_CACHE[version] = store
    return store


def clear_blockdata_caches() -> None:
    """バンドル読込キャッシュをすべてクリアする（テストおよび再抽出後の再読込用）。"""
    _BLOCKDATA_V3_CACHE.clear()
    _VISUAL_SHAPES_CACHE.clear()
    _PHYSICAL_SHAPES_CACHE.clear()
