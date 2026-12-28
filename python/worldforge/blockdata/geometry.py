"""16x16 境界占有ビットマスク（VisualShape）正本エンジンと代表建築ブロック形状テーブル。

Minecraft の ``models/block`` ``elements``（0..16 AABB 群＋x/y 回転・継承解決）から
6面 ``visFace16`` (``uint64[6, 4]`` = 256 bit/面) と ``visBoxes16`` を決定論的に算出する。
対向面同士は同一の世界軸 (u, v) を共有するため、厳密接触画素数 ``contact_pixels`` を
4回の uint64 ビット積＋popcount で O(1) 算出できる。
"""

from __future__ import annotations

import itertools
import json
import math
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from worldforge.blockdata.jars import read_client_entries
from worldforge.blockdata.store import load_full_visual_shapes
from worldforge.contracts.types import (
    FACE_INDEX,
    OPPOSITE_FACE_INDEX,
    BlockPhysicalShape,
    BlockVisualShape,
)
from worldforge.model.block import BlockState
from worldforge.model.errors import WorldForgeError
from worldforge.model.transform import Transform
from worldforge.storage._export_utils import DEFAULT_MINECRAFT_VERSION

Box16 = tuple[float, float, float, float, float, float]

_EPS = 1e-6
_BYTE_POPCOUNT = np.array([i.bit_count() for i in range(256)], dtype=np.uint8)


def _subvoxel_span(lo: float, hi: float) -> tuple[int, int]:
    return max(0, min(16, math.floor(lo + _EPS))), max(0, min(16, math.ceil(hi - _EPS)))


def rasterize_boxes16(
    grid: np.ndarray, oy: int, oz: int, ox: int, boxes: Sequence[Box16]
) -> None:
    """0..16 の AABB 群を (Y, Z, X) 順の配列の指定オフセットへ加算描画する。"""
    for x0, y0, z0, x1, y1, z1 in boxes:
        ix0, ix1 = _subvoxel_span(x0, x1)
        iy0, iy1 = _subvoxel_span(y0, y1)
        iz0, iz1 = _subvoxel_span(z0, z1)
        if ix1 > ix0 and iy1 > iy0 and iz1 > iz0:
            grid[oy + iy0 : oy + iy1, oz + iz0 : oz + iz1, ox + ix0 : ox + ix1] = True


def pack_occupancy16(grid: np.ndarray) -> np.ndarray:
    """(16, 16, 16) bool 配列を uint64[64] に詰める。ビット番号は y*256+z*16+x。"""
    return np.packbits(grid, bitorder="little").view("<u8").astype(np.uint64, copy=False)


def unpack_occupancy16(mask: np.ndarray) -> np.ndarray:
    """uint64[64] を (Y, Z, X) 順の (16, 16, 16) bool 配列に戻す。"""
    words = np.ascontiguousarray(mask, dtype="<u8")
    return np.unpackbits(words.view(np.uint8), bitorder="little").view(np.bool_).reshape(16, 16, 16)


def occupancy_xor_counts(target: np.ndarray, candidates: np.ndarray) -> np.ndarray:
    """目標の bool 格子または uint64[64] と uint64[K, 64] の対称差を uint16[K] で返す。"""
    if target.dtype == np.bool_:
        target = pack_occupancy16(target)
    xor = np.ascontiguousarray(np.bitwise_xor(candidates, target))
    return _BYTE_POPCOUNT[xor.view(np.uint8)].sum(axis=1, dtype=np.uint16)


class BlockVisualMaskIndex:
    """固有形状 ID を行番号とする、読み取り専用の占有・体積・接触面マスク。"""

    def __init__(self, pool: Sequence[tuple[np.ndarray, tuple[Box16, ...]]]) -> None:
        masks = np.empty((len(pool), 64), dtype=np.uint64)
        counts = np.empty(len(pool), dtype=np.uint16)
        faces = np.empty((len(pool), 6, 4), dtype=np.uint64)
        grid = np.empty((16, 16, 16), dtype=np.bool_)
        for sid, (vis_face16, boxes) in enumerate(pool):
            grid.fill(False)
            rasterize_boxes16(grid, 0, 0, 0, boxes)
            masks[sid] = pack_occupancy16(grid)
            counts[sid] = np.count_nonzero(grid)
            faces[sid] = vis_face16
        for array in (masks, counts, faces):
            array.setflags(write=False)
        self.masks = masks
        self.counts = counts
        self.faces = faces


def _normalize_model_id(model_id: str) -> str:
    text = model_id.removeprefix("minecraft:")
    return text.removeprefix("block/")


def _rotate_point_x(x: float, y: float, z: float, angle: int) -> tuple[float, float, float]:
    turns = (angle // 90) % 4
    dy, dz = y - 8.0, z - 8.0
    for _ in range(turns):
        dy, dz = dz, -dy
    return (x, dy + 8.0, dz + 8.0)


def _rotate_point_y(x: float, y: float, z: float, angle: int) -> tuple[float, float, float]:
    turns = (angle // 90) % 4
    dx, dz = x - 8.0, z - 8.0
    for _ in range(turns):
        dx, dz = -dz, dx
    return (dx + 8.0, y, dz + 8.0)


def _rotate_point_z(x: float, y: float, z: float, angle: int) -> tuple[float, float, float]:
    turns = (angle // 90) % 4
    dx, dy = x - 8.0, y - 8.0
    for _ in range(turns):
        dx, dy = -dy, dx
    return (dx + 8.0, dy + 8.0, z)


def _rotate_box(box: Box16, rot_x: int = 0, rot_y: int = 0, rot_z: int = 0) -> Box16:
    if rot_x % 90 != 0 or rot_y % 90 != 0 or rot_z % 90 != 0:
        raise WorldForgeError(
            f"ブロックモデル回転角は 90 度刻みである必要があります: x={rot_x}, y={rot_y}, z={rot_z}"
        )
    x0, y0, z0, x1, y1, z1 = box
    p0 = _rotate_point_z(*_rotate_point_y(*_rotate_point_x(x0, y0, z0, rot_x), rot_y), rot_z)
    p1 = _rotate_point_z(*_rotate_point_y(*_rotate_point_x(x1, y1, z1, rot_x), rot_y), rot_z)
    return (
        min(p0[0], p1[0]),
        min(p0[1], p1[1]),
        min(p0[2], p1[2]),
        max(p0[0], p1[0]),
        max(p0[1], p1[1]),
        max(p0[2], p1[2]),
    )


def _rotate_point_around_axis(
    dx: float, dy: float, dz: float, axis: str, angle_deg: float, rescale: bool = False
) -> tuple[float, float, float]:
    if abs(angle_deg) <= _EPS:
        return (dx, dy, dz)
    rad = math.radians(angle_deg)
    c = math.cos(rad)
    s = math.sin(rad)
    scale = (1.0 / max(abs(c), abs(s))) if rescale else 1.0
    if axis == "x":
        return (dx, (dy * c - dz * s) * scale, (dy * s + dz * c) * scale)
    if axis == "y":
        return ((dx * c + dz * s) * scale, dy, (-dx * s + dz * c) * scale)
    if axis == "z":
        return ((dx * c - dy * s) * scale, (dx * s + dy * c) * scale, dz)
    return (dx, dy, dz)


def _apply_element_rotation(box: Box16, rotation: Mapping[str, Any] | None) -> Box16:
    """モデル要素内の任意角度回転（axis/angle または x/y/z オイラー角）の外接 AABB を返す。"""
    if not isinstance(rotation, Mapping):
        return box
    origin_raw = rotation.get("origin", (8.0, 8.0, 8.0))
    ox, oy, oz = float(origin_raw[0]), float(origin_raw[1]), float(origin_raw[2])
    rescale = bool(rotation.get("rescale", False))
    x0, y0, z0, x1, y1, z1 = box
    corners = [
        (cx - ox, cy - oy, cz - oz)
        for cx in (x0, x1)
        for cy in (y0, y1)
        for cz in (z0, z1)
    ]

    if "axis" in rotation and "angle" in rotation:
        axis = str(rotation["axis"])
        angle = float(rotation["angle"])
        rotated = [
            _rotate_point_around_axis(dx, dy, dz, axis, angle, rescale=rescale)
            for dx, dy, dz in corners
        ]
    else:
        rx = float(rotation.get("x", 0.0))
        ry = float(rotation.get("y", 0.0))
        rz = float(rotation.get("z", 0.0))
        rotated = []
        for dx, dy, dz in corners:
            dx, dy, dz = _rotate_point_around_axis(dx, dy, dz, "x", rx, rescale=rescale)
            dx, dy, dz = _rotate_point_around_axis(dx, dy, dz, "y", ry, rescale=rescale)
            dx, dy, dz = _rotate_point_around_axis(dx, dy, dz, "z", rz, rescale=rescale)
            rotated.append((dx, dy, dz))

    xs = [p[0] + ox for p in rotated]
    ys = [p[1] + oy for p in rotated]
    zs = [p[2] + oz for p in rotated]
    return (min(xs), min(ys), min(zs), max(xs), max(ys), max(zs))


def _expand_zero_thickness_quad(box: Box16) -> Box16:
    """2D 平面クワッド（1 軸のみ厚さ 0）に最小 1px 厚みを与え、外皮ラスタライズと面接触を整合させる。"""
    x0, y0, z0, x1, y1, z1 = box
    if x1 - x0 <= _EPS:
        if x0 <= _EPS:
            x0, x1 = 0.0, 1.0
        elif x0 >= 16.0 - _EPS:
            x0, x1 = 15.0, 16.0
        else:
            x0, x1 = max(0.0, x0 - 0.5), min(16.0, x0 + 0.5)
    elif y1 - y0 <= _EPS:
        if y0 <= _EPS:
            y0, y1 = 0.0, 1.0
        elif y0 >= 16.0 - _EPS:
            y0, y1 = 15.0, 16.0
        else:
            y0, y1 = max(0.0, y0 - 0.5), min(16.0, y0 + 0.5)
    elif z1 - z0 <= _EPS:
        if z0 <= _EPS:
            z0, z1 = 0.0, 1.0
        elif z0 >= 16.0 - _EPS:
            z0, z1 = 15.0, 16.0
        else:
            z0, z1 = max(0.0, z0 - 0.5), min(16.0, z0 + 0.5)
    return (x0, y0, z0, x1, y1, z1)


def _clip_box16(box: Box16) -> Box16 | None:
    ox0, oy0, oz0, ox1, oy1, oz1 = box
    if ox1 < -_EPS or ox0 > 16.0 + _EPS:
        return None
    if oy1 < -_EPS or oy0 > 16.0 + _EPS:
        return None
    if oz1 < -_EPS or oz0 > 16.0 + _EPS:
        return None
    x0 = max(0.0, min(16.0, ox0))
    y0 = max(0.0, min(16.0, oy0))
    z0 = max(0.0, min(16.0, oz0))
    x1 = max(0.0, min(16.0, ox1))
    y1 = max(0.0, min(16.0, oy1))
    z1 = max(0.0, min(16.0, oz1))
    if (
        (ox1 - ox0 > _EPS and x1 - x0 <= _EPS)
        or (oy1 - oy0 > _EPS and y1 - y0 <= _EPS)
        or (oz1 - oz0 > _EPS and z1 - z0 <= _EPS)
    ):
        return None
    # 3D ボックスだけでなく 2D 平面クワッド（鉄格子・キノコブロック・レール等）も保持する
    positive_axes = int(x1 - x0 > _EPS) + int(y1 - y0 > _EPS) + int(z1 - z0 > _EPS)
    if positive_axes < 2:
        return None
    return _expand_zero_thickness_quad((x0, y0, z0, x1, y1, z1))


def _fill_rect(mask_words: np.ndarray, u0: float, u1: float, v0: float, v1: float) -> None:
    iu0, iu1 = _subvoxel_span(u0, u1)
    iv0, iv1 = _subvoxel_span(v0, v1)
    if iu1 <= iu0 or iv1 <= iv0:
        return
    row_bits = ((1 << (iu1 - iu0)) - 1) << iu0
    for v in range(iv0, iv1):
        word_idx = v >> 2
        shift = (v & 3) * 16
        mask_words[word_idx] |= np.uint64(row_bits << shift)


def _rasterize_vis_face16(boxes: Sequence[Box16]) -> np.ndarray:
    """0..16 AABB 群から 6 面 16x16 境界占有ビットマスク ``uint64[6, 4]`` を生成する。

    各面の (u, v) 座標系（対向面同士で共通の世界軸）:
      - down (y=0), up (y=16): (u, v) = (x, z)
      - north (z=0), south (z=16): (u, v) = (x, y)
      - west (x=0), east (x=16): (u, v) = (z, y)
    """
    faces = np.zeros((6, 4), dtype=np.uint64)
    for x0, y0, z0, x1, y1, z1 in boxes:
        if y0 <= _EPS:
            _fill_rect(faces[0], x0, x1, z0, z1)
        if y1 >= 16.0 - _EPS:
            _fill_rect(faces[1], x0, x1, z0, z1)
        if z0 <= _EPS:
            _fill_rect(faces[2], x0, x1, y0, y1)
        if z1 >= 16.0 - _EPS:
            _fill_rect(faces[3], x0, x1, y0, y1)
        if x0 <= _EPS:
            _fill_rect(faces[4], z0, z1, y0, y1)
        if x1 >= 16.0 - _EPS:
            _fill_rect(faces[5], z0, z1, y0, y1)
    return faces


def _shape_from_boxes(state_key: str, boxes: Sequence[Box16]) -> BlockVisualShape:
    clipped: list[Box16] = []
    for box in boxes:
        c = _clip_box16(box)
        if c is not None:
            clipped.append(c)
    ordered = tuple(sorted(set(clipped)))
    return BlockVisualShape(
        state_key=state_key,
        vis_face16=_rasterize_vis_face16(ordered),
        vis_boxes16=ordered,
    )


def contact_pixels(a: BlockVisualShape, face: str, b: BlockVisualShape) -> int:
    """セル ``a`` の ``face`` 面と、その先に隣接するセル ``b`` の対向面との厳密接触画素数 (0..256)。"""
    f_idx = FACE_INDEX[face]
    opp_idx = OPPOSITE_FACE_INDEX[f_idx]
    overlap = a.vis_face16[f_idx] & b.vis_face16[opp_idx]
    return (
        int(overlap[0]).bit_count()
        + int(overlap[1]).bit_count()
        + int(overlap[2]).bit_count()
        + int(overlap[3]).bit_count()
    )


def contact_area(a: BlockVisualShape, face: str, b: BlockVisualShape) -> float:
    """対向面の接触面積比 ``contact_pixels(a, face, b) / 256.0`` (0.0..1.0)。"""
    return contact_pixels(a, face, b) / 256.0


def transform_visual_shape(
    shape: BlockVisualShape,
    transform: Transform,
    *,
    state_key: str | None = None,
) -> BlockVisualShape:
    """``Transform`` の線形部（90度回転・鏡映）を ``BlockVisualShape`` へ適用する。"""
    rows = transform.rows
    transformed: list[Box16] = []
    for x0, y0, z0, x1, y1, z1 in shape.vis_boxes16:
        p0 = (x0 - 8.0, y0 - 8.0, z0 - 8.0)
        p1 = (x1 - 8.0, y1 - 8.0, z1 - 8.0)
        q0 = tuple(rows[i][0] * p0[0] + rows[i][1] * p0[1] + rows[i][2] * p0[2] + 8.0 for i in range(3))
        q1 = tuple(rows[i][0] * p1[0] + rows[i][1] * p1[1] + rows[i][2] * p1[2] + 8.0 for i in range(3))
        transformed.append(
            (
                min(q0[0], q1[0]),
                min(q0[1], q1[1]),
                min(q0[2], q1[2]),
                max(q0[0], q1[0]),
                max(q0[1], q1[1]),
                max(q0[2], q1[2]),
            )
        )
    new_key = state_key if state_key is not None else shape.state_key
    return _shape_from_boxes(new_key, transformed)


def resolve_model_elements(
    model_id: str,
    models_by_id: Mapping[str, Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """``parent`` 継承チェーンを辿り、有効な ``elements`` 配列を解決する。"""
    visited: set[str] = set()
    current = _normalize_model_id(model_id)
    while current:
        if current in visited:
            raise WorldForgeError(f"ブロックモデル継承に循環があります: {current}")
        visited.add(current)
        model = models_by_id.get(current)
        if model is None:
            return []
        if "elements" in model:
            return list(model["elements"])
        parent = model.get("parent")
        if not parent:
            return []
        current = _normalize_model_id(str(parent))
    return []


def extract_visual_shape_from_elements(
    state_key: str,
    elements: Sequence[Mapping[str, Any]],
    *,
    rot_x: int = 0,
    rot_y: int = 0,
    rot_z: int = 0,
) -> BlockVisualShape:
    """Minecraft ``models/block`` の ``elements`` 群と要素内・x/y/z 回転から ``BlockVisualShape`` を生成する。"""
    boxes: list[Box16] = []
    for elem in elements:
        lo = elem["from"]
        hi = elem["to"]
        box: Box16 = (
            float(lo[0]),
            float(lo[1]),
            float(lo[2]),
            float(hi[0]),
            float(hi[1]),
            float(hi[2]),
        )
        box = _apply_element_rotation(box, elem.get("rotation"))
        boxes.append(_rotate_box(box, rot_x=rot_x, rot_y=rot_y, rot_z=rot_z))
    return _shape_from_boxes(state_key, boxes)


def _stringify_when_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def _match_when_clause(props: Mapping[str, str], when: Mapping[str, Any]) -> bool:
    if "OR" in when:
        return any(_match_when_clause(props, branch) for branch in when["OR"])
    if "AND" in when:
        return all(_match_when_clause(props, branch) for branch in when["AND"])
    for key, expected in when.items():
        actual = props.get(key)
        if actual is None:
            return False
        allowed = _stringify_when_value(expected).split("|")
        if actual not in allowed:
            return False
    return True


def _pick_model_ref(entry: Any) -> Mapping[str, Any]:
    if isinstance(entry, list):
        return entry[0]
    return entry


def _match_variant_key(props: Mapping[str, str], variant_key: str) -> bool:
    if not variant_key:
        return True
    for pair in variant_key.split(","):
        name, value = pair.split("=", 1)
        if props.get(name) != value:
            return False
    return True


def _boxes_for_model_ref(
    ref: Mapping[str, Any],
    models_by_id: Mapping[str, Mapping[str, Any]],
    ref_cache: dict[tuple[str, int, int, int], tuple[Box16, ...]] | None = None,
) -> tuple[Box16, ...]:
    model_id = str(ref["model"])
    rx = int(ref.get("x", 0))
    ry = int(ref.get("y", 0))
    rz = int(ref.get("z", 0))
    cache_key = (model_id, rx, ry, rz)
    if ref_cache is not None and cache_key in ref_cache:
        return ref_cache[cache_key]
    elems = resolve_model_elements(model_id, models_by_id)
    out: list[Box16] = []
    for elem in elems:
        lo, hi = elem["from"], elem["to"]
        box = _apply_element_rotation(
            (float(lo[0]), float(lo[1]), float(lo[2]), float(hi[0]), float(hi[1]), float(hi[2])),
            elem.get("rotation"),
        )
        out.append(_rotate_box(box, rot_x=rx, rot_y=ry, rot_z=rz))
    result = tuple(out)
    if ref_cache is not None:
        ref_cache[cache_key] = result
    return result


def extract_visual_shape_from_blockstate(
    state: BlockState | str,
    blockstate_json: Mapping[str, Any],
    models_by_id: Mapping[str, Mapping[str, Any]],
    *,
    _ref_cache: dict[tuple[str, int, int, int], tuple[Box16, ...]] | None = None,
) -> BlockVisualShape:
    """Minecraft ``blockstates`` JSON とモデル辞書から ``BlockVisualShape`` を算出する。"""
    parsed = BlockState.parse(state) if isinstance(state, str) else state
    props = dict(parsed.properties)
    boxes: list[Box16] = []

    if "variants" in blockstate_json:
        variants: Mapping[str, Any] = blockstate_json["variants"]
        matched: Mapping[str, Any] | None = None
        for key, raw_ref in variants.items():
            if _match_variant_key(props, key):
                matched = _pick_model_ref(raw_ref)
                break
        if matched is not None:
            boxes.extend(_boxes_for_model_ref(matched, models_by_id, _ref_cache))
    elif "multipart" in blockstate_json:
        for part in blockstate_json["multipart"]:
            when = part.get("when")
            if when is not None and not _match_when_clause(props, when):
                continue
            ref = _pick_model_ref(part["apply"])
            boxes.extend(_boxes_for_model_ref(ref, models_by_id, _ref_cache))

    return _shape_from_boxes(parsed.to_string(), boxes)


_INTENTIONALLY_EMPTY_VISUAL_BLOCKS: frozenset[str] = frozenset(
    {
        "air",
        "cave_air",
        "void_air",
        "water",
        "lava",
        "bubble_column",
        "barrier",
        "light",
        "structure_void",
        "moving_piston",
    }
)


def extract_all_visual_shapes_from_client_jar(
    client_jar: Path,
    blocks: Mapping[str, Mapping[str, Any]],
    *,
    physical_shapes: Mapping[str, BlockPhysicalShape] | None = None,
) -> dict[str, list[tuple[dict[str, str], BlockVisualShape]]]:
    """Mojang client JAR と全ブロック状態定義から全 BlockState の ``BlockVisualShape`` を一括抽出する。

    エンティティ専用描画ブロック（チェスト・ベッド・シュルカーボックス等）でモデル ``elements`` が
    空の場合は、``physical_shapes`` の非空衝突箱（0..16 クリップ）で視覚形状を補完する。
    """
    bs_raw = read_client_entries(client_jar, "assets/minecraft/blockstates/")
    model_raw = read_client_entries(client_jar, "assets/minecraft/models/block/")

    models_by_id: dict[str, dict[str, Any]] = {}
    for path, raw in model_raw.items():
        if not path.endswith(".json"):
            continue
        model_id = path.removeprefix("assets/minecraft/models/block/").removesuffix(".json")
        models_by_id[model_id] = json.loads(raw.decode("utf-8"))

    blockstates_by_name: dict[str, dict[str, Any]] = {}
    for path, raw in bs_raw.items():
        if not path.endswith(".json"):
            continue
        name = path.removeprefix("assets/minecraft/blockstates/").removesuffix(".json")
        blockstates_by_name[name] = json.loads(raw.decode("utf-8"))

    ref_cache: dict[tuple[str, int, int, int], tuple[Box16, ...]] = {}
    out: dict[str, list[tuple[dict[str, str], BlockVisualShape]]] = {}

    for block_id in sorted(blocks.keys()):
        info = blocks[block_id]
        props_spec: Mapping[str, Sequence[str]] = info.get("properties", {})
        block_name = block_id.partition(":")[2]
        bs_json = blockstates_by_name.get(block_name)
        is_intentionally_empty = block_name in _INTENTIONALLY_EMPTY_VISUAL_BLOCKS

        prop_names = sorted(props_spec.keys())
        if prop_names:
            value_lists = [list(props_spec[name]) for name in prop_names]
            combos = [dict(zip(prop_names, vals, strict=True)) for vals in itertools.product(*value_lists)]
        else:
            combos = [{}]

        entries: list[tuple[dict[str, str], BlockVisualShape]] = []
        for props in combos:
            state = BlockState(block_id, tuple(sorted(props.items())))
            state_key = state.to_string()
            if is_intentionally_empty or bs_json is None:
                shape = _shape_from_boxes(state_key, ())
            else:
                shape = extract_visual_shape_from_blockstate(
                    state, bs_json, models_by_id, _ref_cache=ref_cache
                )
            if not shape.vis_boxes16 and not is_intentionally_empty and physical_shapes is not None:
                phys = physical_shapes.get(state_key)
                if phys is not None:
                    fallback_src = phys.collision_boxes24 or phys.outline_boxes24 or ()
                    if fallback_src:
                        fallback_boxes: list[Box16] = [
                            (
                                float(x0),
                                float(y0),
                                float(z0),
                                float(x1),
                                float(y1),
                                float(z1),
                            )
                            for x0, y0, z0, x1, y1, z1 in fallback_src
                        ]
                        shape = _shape_from_boxes(state_key, fallback_boxes)
            entries.append((props, shape))
        out[block_id] = entries
    return out


def load_visual_shapes_from_client_jar(
    client_jar: Path,
    states: Iterable[BlockState | str],
) -> dict[str, BlockVisualShape]:
    """ローカルの Mojang client JAR から指定ブロック状態群の ``BlockVisualShape`` を抽出する。"""
    bs_raw = read_client_entries(client_jar, "assets/minecraft/blockstates/")
    model_raw = read_client_entries(client_jar, "assets/minecraft/models/block/")

    models_by_id: dict[str, dict[str, Any]] = {}
    for path, raw in model_raw.items():
        if not path.endswith(".json"):
            continue
        model_id = path.removeprefix("assets/minecraft/models/block/").removesuffix(".json")
        models_by_id[model_id] = json.loads(raw.decode("utf-8"))

    blockstates_by_name: dict[str, dict[str, Any]] = {}
    for path, raw in bs_raw.items():
        if not path.endswith(".json"):
            continue
        name = path.removeprefix("assets/minecraft/blockstates/").removesuffix(".json")
        blockstates_by_name[name] = json.loads(raw.decode("utf-8"))

    result: dict[str, BlockVisualShape] = {}
    for item in states:
        parsed = BlockState.parse(item) if isinstance(item, str) else item
        block_name = parsed.id.partition(":")[2]
        bs_json = blockstates_by_name.get(block_name)
        if bs_json is None:
            result[parsed.to_string()] = _shape_from_boxes(parsed.to_string(), ())
        else:
            result[parsed.to_string()] = extract_visual_shape_from_blockstate(
                parsed, bs_json, models_by_id
            )
    return result


# ---------------------------------------------------------------------------
# 決定論的建築ブロック幾何定義（Mojang 生アセット非同梱・基準版 26.4.1 準拠）
# ---------------------------------------------------------------------------

_FACING_ROT_Y_FROM_EAST: dict[str, int] = {
    "east": 0,
    "south": 90,
    "west": 180,
    "north": 270,
}

_FACING_ROT_Y_FROM_NORTH: dict[str, int] = {
    "north": 0,
    "east": 90,
    "south": 180,
    "west": 270,
}

_AIR_BLOCKS = frozenset({"air", "cave_air", "void_air"})

_FULL_BLOCKS = frozenset(
    {
        "stone",
        "stone_bricks",
        "cracked_stone_bricks",
        "mossy_stone_bricks",
        "cobblestone",
        "mossy_cobblestone",
        "andesite",
        "polished_andesite",
        "deepslate",
        "deepslate_bricks",
        "cobbled_deepslate",
        "oak_log",
        "stripped_oak_log",
        "spruce_log",
        "stripped_spruce_log",
        "oak_planks",
        "spruce_planks",
        "birch_planks",
        "dark_oak_planks",
        "bricks",
        "glass",
        "tinted_glass",
        "white_terracotta",
        "white_concrete",
        "dirt",
        "grass_block",
        "waxed_copper_block",
        "waxed_oxidized_copper",
    }
)


def _stairs_boxes(facing: str, half: str, shape: str) -> list[Box16]:
    """バニラ階段の 0..16 幾何（facing=east 基準を回転＋half=top で Y 反転）。"""
    rot_y = _FACING_ROT_Y_FROM_EAST[facing]
    if shape == "straight":
        base: list[Box16] = [(0, 0, 0, 16, 8, 16), (8, 8, 0, 16, 16, 16)]
    elif shape == "outer_right":
        base = [(0, 0, 0, 16, 8, 16), (8, 8, 8, 16, 16, 16)]
    elif shape == "outer_left":
        base = [(0, 0, 0, 16, 8, 16), (8, 8, 0, 16, 16, 8)]
    elif shape == "inner_right":
        base = [(0, 0, 0, 16, 8, 16), (8, 8, 0, 16, 16, 16), (0, 8, 8, 8, 16, 16)]
    elif shape == "inner_left":
        base = [(0, 0, 0, 16, 8, 16), (8, 8, 0, 16, 16, 16), (0, 8, 0, 8, 16, 8)]
    else:
        raise WorldForgeError(f"未対応の階段 shape です: {shape!r}")

    rotated = [_rotate_box(b, rot_y=rot_y) for b in base]
    if half == "top":
        return [(x0, 16.0 - y1, z0, x1, 16.0 - y0, z1) for x0, y0, z0, x1, y1, z1 in rotated]
    if half != "bottom":
        raise WorldForgeError(f"未対応の階段 half です: {half!r}")
    return rotated


def _slab_boxes(slab_type: str) -> list[Box16]:
    if slab_type == "bottom":
        return [(0, 0, 0, 16, 8, 16)]
    if slab_type == "top":
        return [(0, 8, 0, 16, 16, 16)]
    if slab_type == "double":
        return [(0, 0, 0, 16, 16, 16)]
    raise WorldForgeError(f"未対応のハーフ type です: {slab_type!r}")


def _trapdoor_boxes(facing: str, half: str, opened: bool) -> list[Box16]:
    if not opened:
        if half == "bottom":
            return [(0, 0, 0, 16, 3, 16)]
        if half == "top":
            return [(0, 13, 0, 16, 16, 16)]
        raise WorldForgeError(f"未対応のトラップドア half です: {half!r}")
    # 開状態: facing=north は南面 (z=13..16) に張り付き北を向く。
    rot_y = _FACING_ROT_Y_FROM_NORTH[facing]
    return [_rotate_box((0, 0, 13, 16, 16, 16), rot_y=rot_y)]


def _pane_boxes(props: Mapping[str, str]) -> list[Box16]:
    boxes: list[Box16] = [(7, 0, 7, 9, 16, 9)]
    if props.get("north") == "true":
        boxes.append((7, 0, 0, 9, 16, 8))
    if props.get("south") == "true":
        boxes.append((7, 0, 8, 9, 16, 16))
    if props.get("west") == "true":
        boxes.append((0, 0, 7, 8, 16, 9))
    if props.get("east") == "true":
        boxes.append((8, 0, 7, 16, 16, 9))
    return boxes


def _fence_boxes(props: Mapping[str, str]) -> list[Box16]:
    boxes: list[Box16] = [(6, 0, 6, 10, 16, 10)]
    if props.get("north") == "true":
        boxes.extend([(7, 6, 0, 9, 9, 8), (7, 12, 0, 9, 15, 8)])
    if props.get("south") == "true":
        boxes.extend([(7, 6, 8, 9, 9, 16), (7, 12, 8, 9, 15, 16)])
    if props.get("west") == "true":
        boxes.extend([(0, 6, 7, 8, 9, 9), (0, 12, 7, 8, 15, 9)])
    if props.get("east") == "true":
        boxes.extend([(8, 6, 7, 16, 9, 9), (8, 12, 7, 16, 15, 9)])
    return boxes


def _wall_boxes(props: Mapping[str, str]) -> list[Box16]:
    boxes: list[Box16] = []
    if props.get("up", "true") == "true":
        boxes.append((4, 0, 4, 12, 16, 12))
    side_heights = {"low": 14.0, "tall": 16.0}
    if props.get("north") in side_heights:
        boxes.append((5, 0, 0, 11, side_heights[props["north"]], 8))
    if props.get("south") in side_heights:
        boxes.append((5, 0, 8, 11, side_heights[props["south"]], 16))
    if props.get("west") in side_heights:
        boxes.append((0, 0, 5, 8, side_heights[props["west"]], 11))
    if props.get("east") in side_heights:
        boxes.append((8, 0, 5, 16, side_heights[props["east"]], 11))
    return boxes


def _door_boxes(facing: str, hinge: str, opened: bool) -> list[Box16]:
    # バニラ door_bottom_left: [0,0,0]..[3,16,16] が facing=east, open=false。
    base_y = _FACING_ROT_Y_FROM_EAST[facing]
    if opened:
        delta = 90 if hinge == "left" else 270
        rot_y = (base_y + delta) % 360
    else:
        rot_y = base_y
    return [_rotate_box((0, 0, 0, 3, 16, 16), rot_y=rot_y)]


def _wall_torch_boxes(facing: str) -> list[Box16]:
    # facing=east は西壁 (x=0) に取り付けられる。
    rot_y = _FACING_ROT_Y_FROM_EAST[facing]
    return [_rotate_box((0, 3, 7, 5, 13, 9), rot_y=rot_y)]


def _lantern_boxes(hanging: bool) -> list[Box16]:
    if hanging:
        return [(5, 1, 5, 11, 8, 11), (6, 8, 6, 10, 10, 10), (7, 10, 7, 9, 16, 9)]
    return [(5, 0, 5, 11, 7, 11), (6, 7, 6, 10, 9, 10)]


def _representative_visual_shape_for_state(parsed: BlockState) -> BlockVisualShape:
    """CI・ユニットテストおよびフォールバック用の代表 VisualShape 算出。"""
    name = parsed.id.partition(":")[2]
    props = dict(parsed.properties)
    key = parsed.to_string()

    if name in _AIR_BLOCKS:
        return _shape_from_boxes(key, ())
    if name in _FULL_BLOCKS:
        return _shape_from_boxes(key, [(0, 0, 0, 16, 16, 16)])
    if name.endswith("_stairs"):
        boxes = _stairs_boxes(
            facing=props.get("facing", "north"),
            half=props.get("half", "bottom"),
            shape=props.get("shape", "straight"),
        )
        return _shape_from_boxes(key, boxes)
    if name.endswith("_slab"):
        return _shape_from_boxes(key, _slab_boxes(props.get("type", "bottom")))
    if name.endswith("_trapdoor"):
        boxes = _trapdoor_boxes(
            facing=props.get("facing", "north"),
            half=props.get("half", "bottom"),
            opened=props.get("open", "false") == "true",
        )
        return _shape_from_boxes(key, boxes)
    if name == "glass_pane" or name.endswith("_stained_glass_pane") or name == "iron_bars":
        return _shape_from_boxes(key, _pane_boxes(props))
    if name.endswith("_fence"):
        return _shape_from_boxes(key, _fence_boxes(props))
    if name.endswith("_wall"):
        return _shape_from_boxes(key, _wall_boxes(props))
    if name.endswith("_door"):
        boxes = _door_boxes(
            facing=props.get("facing", "north"),
            hinge=props.get("hinge", "left"),
            opened=props.get("open", "false") == "true",
        )
        return _shape_from_boxes(key, boxes)
    if name in {"torch", "soul_torch", "redstone_torch"}:
        return _shape_from_boxes(key, [(7, 0, 7, 9, 10, 9)])
    if name in {"wall_torch", "soul_wall_torch", "redstone_wall_torch"}:
        return _shape_from_boxes(key, _wall_torch_boxes(props.get("facing", "north")))
    if name in {"lantern", "soul_lantern"}:
        return _shape_from_boxes(key, _lantern_boxes(props.get("hanging", "false") == "true"))
    if name in {"campfire", "soul_campfire"}:
        return _shape_from_boxes(key, [(0, 0, 0, 16, 7, 16)])
    if name.endswith("_carpet"):
        return _shape_from_boxes(key, [(0, 0, 0, 16, 1, 16)])

    raise WorldForgeError(f"代表 VisualShape 定義に未登録のブロック状態です: {key}")


def visual_shape_for_state(
    state: BlockState | str,
    *,
    version: str = DEFAULT_MINECRAFT_VERSION,
    require_full: bool = False,
) -> BlockVisualShape:
    """ブロック状態の ``BlockVisualShape`` を事前抽出済み完全版テーブルから既定解決する。

    指定バージョンの完全版バンドルが存在しない場合は ``FullBlockDataMissingWarning``
    （``require_full=True`` 時は ``FullBlockDataMissingError``）を発出したうえで、
    代表建築ブロック定義へフォールバックする。
    """
    parsed = BlockState.parse(state) if isinstance(state, str) else state
    store = load_full_visual_shapes(version, require_full=require_full)
    if store is not None:
        resolved = store.resolve(parsed)
        if resolved is not None:
            return resolved
    return _representative_visual_shape_for_state(parsed)


def representative_visual_shapes() -> dict[str, BlockVisualShape]:
    """CI・ユニットテスト専用の代表建築ブロック状態 ``VisualShape`` テーブルを返す。

    通常の生成・検証では完全版事前抽出テーブルを参照する ``visual_shape_for_state()`` を使用すること。
    """
    specs: list[str] = [
        # フルブロック群
        "minecraft:stone_bricks",
        "minecraft:cobblestone",
        "minecraft:oak_log[axis=x]",
        "minecraft:oak_log[axis=y]",
        "minecraft:oak_log[axis=z]",
        "minecraft:oak_planks",
        "minecraft:spruce_planks",
        "minecraft:andesite",
        "minecraft:deepslate_bricks",
        "minecraft:glass",
        # 階段（上下・全向き・直進 / inner / outer）
        *(
            f"minecraft:oak_stairs[facing={f},half={h},shape={s}]"
            for h in ("bottom", "top")
            for f in ("north", "south", "east", "west")
            for s in ("straight", "inner_left", "inner_right", "outer_left", "outer_right")
        ),
        "minecraft:spruce_stairs[facing=north,half=bottom,shape=straight]",
        "minecraft:spruce_stairs[facing=south,half=bottom,shape=straight]",
        "minecraft:spruce_stairs[facing=north,half=top,shape=straight]",
        "minecraft:spruce_stairs[facing=south,half=top,shape=straight]",
        "minecraft:stone_brick_stairs[facing=north,half=bottom,shape=straight]",
        # ハーフ（bottom / top / double）
        "minecraft:oak_slab[type=bottom]",
        "minecraft:oak_slab[type=top]",
        "minecraft:oak_slab[type=double]",
        "minecraft:spruce_slab[type=bottom]",
        "minecraft:stone_brick_slab[type=bottom]",
        # トラップドア（全向き・上下・開閉）
        *(
            f"minecraft:spruce_trapdoor[facing={f},half={h},open={o}]"
            for f in ("north", "south", "east", "west")
            for h in ("bottom", "top")
            for o in ("false", "true")
        ),
        # 板ガラス接続状態
        "minecraft:glass_pane[east=false,north=false,south=false,west=false]",
        "minecraft:glass_pane[east=true,north=false,south=false,west=true]",
        "minecraft:glass_pane[east=false,north=true,south=true,west=false]",
        "minecraft:glass_pane[east=true,north=true,south=false,west=false]",
        "minecraft:glass_pane[east=true,north=true,south=true,west=true]",
        # フェンス
        "minecraft:oak_fence[east=false,north=false,south=false,west=false]",
        "minecraft:oak_fence[east=true,north=false,south=false,west=true]",
        "minecraft:oak_fence[east=true,north=true,south=false,west=false]",
        # 塀
        "minecraft:cobblestone_wall[east=none,north=none,south=none,up=true,west=none]",
        "minecraft:cobblestone_wall[east=low,north=none,south=none,up=true,west=low]",
        "minecraft:cobblestone_wall[east=tall,north=none,south=none,up=false,west=tall]",
        # 開閉ドア
        *(
            f"minecraft:oak_door[facing={f},half={h},hinge={hg},open={o}]"
            for f in ("north", "south", "east", "west")
            for h in ("lower", "upper")
            for hg in ("left", "right")
            for o in ("false", "true")
        ),
        # 松明・ランタン・カーペット・空気
        "minecraft:torch",
        "minecraft:wall_torch[facing=north]",
        "minecraft:wall_torch[facing=south]",
        "minecraft:wall_torch[facing=east]",
        "minecraft:wall_torch[facing=west]",
        "minecraft:lantern[hanging=false]",
        "minecraft:lantern[hanging=true]",
        "minecraft:white_carpet",
        "minecraft:air",
    ]
    return {
        BlockState.parse(spec).to_string(): _representative_visual_shape_for_state(
            BlockState.parse(spec)
        )
        for spec in specs
    }
