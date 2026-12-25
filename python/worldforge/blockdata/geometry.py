"""16x16 境界占有ビットマスク（VisualShape）正本エンジンと代表建築ブロック形状テーブル。

Minecraft の ``models/block`` ``elements``（0..16 AABB 群＋x/y 回転・継承解決）から
6面 ``visFace16`` (``uint64[6, 4]`` = 256 bit/面) と ``visBoxes16`` を決定論的に算出する。
対向面同士は同一の世界軸 (u, v) を共有するため、厳密接触画素数 ``contact_pixels`` を
4回の uint64 ビット積＋popcount で O(1) 算出できる。
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from worldforge.blockdata.jars import read_client_entries
from worldforge.contracts.types import (
    FACE_INDEX,
    OPPOSITE_FACE_INDEX,
    BlockVisualShape,
)
from worldforge.model.block import BlockState
from worldforge.model.errors import WorldForgeError
from worldforge.model.transform import Transform

Box16 = tuple[float, float, float, float, float, float]

_EPS = 1e-6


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


def _rotate_box(box: Box16, rot_x: int = 0, rot_y: int = 0) -> Box16:
    if rot_x % 90 != 0 or rot_y % 90 != 0:
        raise WorldForgeError(f"ブロックモデル回転角は 90 度刻みである必要があります: x={rot_x}, y={rot_y}")
    x0, y0, z0, x1, y1, z1 = box
    p0 = _rotate_point_y(*_rotate_point_x(x0, y0, z0, rot_x), rot_y)
    p1 = _rotate_point_y(*_rotate_point_x(x1, y1, z1, rot_x), rot_y)
    return (
        min(p0[0], p1[0]),
        min(p0[1], p1[1]),
        min(p0[2], p1[2]),
        max(p0[0], p1[0]),
        max(p0[1], p1[1]),
        max(p0[2], p1[2]),
    )


def _clip_box16(box: Box16) -> Box16 | None:
    x0 = max(0.0, min(16.0, box[0]))
    y0 = max(0.0, min(16.0, box[1]))
    z0 = max(0.0, min(16.0, box[2]))
    x1 = max(0.0, min(16.0, box[3]))
    y1 = max(0.0, min(16.0, box[4]))
    z1 = max(0.0, min(16.0, box[5]))
    if x1 - x0 <= _EPS or y1 - y0 <= _EPS or z1 - z0 <= _EPS:
        return None
    return (x0, y0, z0, x1, y1, z1)


def _fill_rect(mask_words: np.ndarray, u0: float, u1: float, v0: float, v1: float) -> None:
    iu0 = max(0, min(16, int(math.floor(u0 + _EPS))))
    iu1 = max(0, min(16, int(math.ceil(u1 - _EPS))))
    iv0 = max(0, min(16, int(math.floor(v0 + _EPS))))
    iv1 = max(0, min(16, int(math.ceil(v1 - _EPS))))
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
) -> BlockVisualShape:
    """Minecraft ``models/block`` の ``elements`` 群と x/y 回転から ``BlockVisualShape`` を生成する。"""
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
        boxes.append(_rotate_box(box, rot_x=rot_x, rot_y=rot_y))
    return _shape_from_boxes(state_key, boxes)


def _match_when_clause(props: Mapping[str, str], when: Mapping[str, Any]) -> bool:
    if "OR" in when:
        return any(_match_when_clause(props, branch) for branch in when["OR"])
    if "AND" in when:
        return all(_match_when_clause(props, branch) for branch in when["AND"])
    for key, expected in when.items():
        actual = props.get(key)
        if actual is None:
            return False
        allowed = str(expected).split("|")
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


def extract_visual_shape_from_blockstate(
    state: BlockState | str,
    blockstate_json: Mapping[str, Any],
    models_by_id: Mapping[str, Mapping[str, Any]],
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
            elems = resolve_model_elements(str(matched["model"]), models_by_id)
            rx = int(matched.get("x", 0))
            ry = int(matched.get("y", 0))
            for elem in elems:
                lo, hi = elem["from"], elem["to"]
                boxes.append(
                    _rotate_box(
                        (float(lo[0]), float(lo[1]), float(lo[2]), float(hi[0]), float(hi[1]), float(hi[2])),
                        rot_x=rx,
                        rot_y=ry,
                    )
                )
    elif "multipart" in blockstate_json:
        for part in blockstate_json["multipart"]:
            when = part.get("when")
            if when is not None and not _match_when_clause(props, when):
                continue
            ref = _pick_model_ref(part["apply"])
            elems = resolve_model_elements(str(ref["model"]), models_by_id)
            rx = int(ref.get("x", 0))
            ry = int(ref.get("y", 0))
            for elem in elems:
                lo, hi = elem["from"], elem["to"]
                boxes.append(
                    _rotate_box(
                        (float(lo[0]), float(lo[1]), float(lo[2]), float(hi[0]), float(hi[1]), float(hi[2])),
                        rot_x=rx,
                        rot_y=ry,
                    )
                )

    return _shape_from_boxes(parsed.to_string(), boxes)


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


def visual_shape_for_state(state: BlockState | str) -> BlockVisualShape:
    """代表建築ブロック状態の ``BlockVisualShape`` を決定論的に算出する。"""
    parsed = BlockState.parse(state) if isinstance(state, str) else state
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


def representative_visual_shapes() -> dict[str, BlockVisualShape]:
    """基準版 26.4.1 準拠の代表 30 種以上の建築ブロック状態 ``VisualShape`` テーブルを返す。"""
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
        BlockState.parse(spec).to_string(): visual_shape_for_state(spec)
        for spec in specs
    }
