"""16x16 面接触面積算出・正規支持判定・辺/点のみ擬似浮遊検出 (EDGE_OR_POINT_ONLY_CONTACT)。

``BlockVisualShape.vis_face16`` (``uint64[6, 4]`` 正本) から 6 近傍対向面の厳密接触画素数
``0..256`` (``uint16``) を算出し、物理的に有効な構造接触および擬似浮遊セルを判定する。
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass

import numpy as np

from worldforge.blockdata.geometry import contact_pixels, visual_shape_for_state
from worldforge.contracts.types import (
    FACE_INDEX,
    FACE_ORDER,
    OPPOSITE_FACE,
    BlockVisualShape,
    ViolationItem,
)
from worldforge.model.block import BlockState
from worldforge.model.transform import DIRECTIONS
from worldforge.model.vec import AABB, Vec3
from worldforge.storage.volume import Volume

DEFAULT_CONTACT_PIXEL_THRESHOLD = 16
FENCE_RAIL_CONTACT_MIN_PIXELS = 12

_AIR_BLOCK_NAMES = frozenset({"air", "cave_air", "void_air"})
_HORIZONTAL_FACES = frozenset({"north", "south", "east", "west"})
_DIAGONAL_OFFSETS: tuple[Vec3, ...] = tuple(
    Vec3(dx, dy, dz)
    for dx in (-1, 0, 1)
    for dy in (-1, 0, 1)
    for dz in (-1, 0, 1)
    if abs(dx) + abs(dy) + abs(dz) >= 2
)

ShapeResolver = Callable[[BlockState], BlockVisualShape]


def is_air_state(state: BlockState | None) -> bool:
    """``None`` または空気系ブロック状態なら ``True`` を返す。"""
    if state is None:
        return True
    return state.id.partition(":")[2] in _AIR_BLOCK_NAMES


class VisualShapeCache:
    """``BlockState`` から ``BlockVisualShape`` へのキャッシュ付きリゾルバ。"""

    def __init__(self, resolver: ShapeResolver | None = None) -> None:
        self._resolver = resolver or visual_shape_for_state
        self._cache: dict[BlockState, BlockVisualShape] = {}

    def get(self, state: BlockState) -> BlockVisualShape:
        shape = self._cache.get(state)
        if shape is None:
            shape = self._resolver(state)
            self._cache[state] = shape
        return shape


def extract_non_air_cells(
    volume: Volume,
    shape_cache: VisualShapeCache | None = None,
) -> tuple[dict[Vec3, BlockState], dict[Vec3, BlockVisualShape]]:
    """Volume 内の全非空気セルと ``BlockVisualShape`` を決定論的辞書として抽出する。"""
    cache = shape_cache or VisualShapeCache()
    states: dict[Vec3, BlockState] = {}
    shapes: dict[Vec3, BlockVisualShape] = {}
    for pos, state in volume:
        if is_air_state(state):
            continue
        shape = cache.get(state)
        if not shape.vis_boxes16:
            continue
        states[pos] = state
        shapes[pos] = shape
    return states, shapes


def face_contact_pixels(
    shape_a: BlockVisualShape,
    face: str,
    shape_b: BlockVisualShape,
) -> int:
    """対向面間の厳密接触画素数 (0..256) を ``vis_face16`` 正本から算出する。"""
    return contact_pixels(shape_a, face, shape_b)


def has_canonical_support(state: BlockState, face: str, pixels: int) -> bool:
    """面積閾値未満でもバニラ物理として有効な正規支持（吊下げランタン・松明・フェンス横桟等）か判定する。

    対象条件:
    - ``lantern`` / ``soul_lantern`` (``hanging=true``): ``up`` 面（吊り鎖 2x2=4px）で ``pixels > 0``
    - ``torch`` / ``soul_torch`` / ``redstone_torch``: ``down`` 面（台座 2x2=4px）で ``pixels > 0``
    - ``wall_torch`` 系: 取り付け壁面（``facing`` の逆面）で ``pixels > 0``
    - ``*_fence``: 接続腕が伸びた水平面で ``pixels >= 12``（上下横桟 2x3px × 2 = 12px）
    """
    if pixels <= 0:
        return False
    name = state.id.partition(":")[2]
    if name in {"lantern", "soul_lantern"}:
        return state.get("hanging") == "true" and face == "up"
    if name in {"torch", "soul_torch", "redstone_torch"}:
        return face == "down"
    if name in {"wall_torch", "soul_wall_torch", "redstone_wall_torch"}:
        facing = state.get("facing")
        if facing in OPPOSITE_FACE:
            return face == OPPOSITE_FACE[facing]
        return False
    if name.endswith("_fence") and face in _HORIZONTAL_FACES:
        return state.get(face) == "true" and pixels >= FENCE_RAIL_CONTACT_MIN_PIXELS
    return False


_SURFACE_CLING_BLOCKS = frozenset({"vine", "glow_lichen", "sculk_vein", "resin_clump"})


def _has_surface_cling_support(
    state: BlockState,
    face: str,
    neighbor_state: BlockState,
    neighbor_shape: BlockVisualShape,
) -> bool:
    """ツタ・ヒカリゴケ等の Z-fighting 回避 0.8px オフセット張り付きブロックの正規支持判定。"""
    name = state.id.partition(":")[2]
    if name not in _SURFACE_CLING_BLOCKS:
        return False
    opp = OPPOSITE_FACE[face]
    if face in ("north", "south", "east", "west", "up", "down") and state.get(face) == "true":
        return neighbor_shape.face_pixel_count(opp) > 0
    if name == "vine" and face == "up":
        nbr_name = neighbor_state.id.partition(":")[2]
        if nbr_name == "vine":
            return True
        return neighbor_shape.face_pixel_count(opp) > 0
    return False


def is_valid_structural_contact(
    state_a: BlockState,
    shape_a: BlockVisualShape,
    face: str,
    state_b: BlockState,
    shape_b: BlockVisualShape,
    *,
    min_contact_pixels: int = DEFAULT_CONTACT_PIXEL_THRESHOLD,
) -> tuple[bool, int]:
    """隣接セル ``a`` と ``b`` の ``face`` 方向における構造結合の成否と厳密接触画素数 (0..256) を返す。

    ``pixels >= min_contact_pixels``（既定 16px: フル・ハーフ・階段・鎧戸小口 48px・板ガラス 32px 等）
    またはいずれかの正規支持条件を満たす場合に ``True`` となり、対称性を保証する。
    """
    px = contact_pixels(shape_a, face, shape_b)
    if px >= min_contact_pixels:
        return True, px
    opp = OPPOSITE_FACE[face]
    if has_canonical_support(state_a, face, px) or has_canonical_support(state_b, opp, px):
        return True, px
    if _has_surface_cling_support(state_a, face, state_b, shape_b) or _has_surface_cling_support(
        state_b, opp, state_a, shape_a
    ):
        return True, px
    return False, px


@dataclass(frozen=True, slots=True)
class ContactAnalysis:
    """全非空気セルの 6 近傍接触画素数 (``uint16``) と有効結合フラグ、擬似浮遊セル集合。"""

    positions: tuple[Vec3, ...]
    pos_to_index: Mapping[Vec3, int]
    contact_pixels6: np.ndarray  # shape=(N, 6), dtype=np.uint16
    valid_contact6: np.ndarray  # shape=(N, 6), dtype=np.bool_
    pseudo_floating: tuple[Vec3, ...]


def analyze_contacts(
    volume: Volume,
    *,
    ground_y: int | None = None,
    min_contact_pixels: int = DEFAULT_CONTACT_PIXEL_THRESHOLD,
    shape_cache: VisualShapeCache | None = None,
    cells: tuple[dict[Vec3, BlockState], dict[Vec3, BlockVisualShape]] | None = None,
) -> ContactAnalysis:
    """全非空気セルの 6 面厳密接触画素数 (``uint16``) と辺/点のみ擬似浮遊セルを算出する。"""
    if cells is None:
        states, shapes = extract_non_air_cells(volume, shape_cache)
    else:
        states, shapes = cells

    positions = tuple(sorted(states.keys(), key=lambda p: (p.y, p.z, p.x)))
    n = len(positions)
    pos_to_index = {pos: i for i, pos in enumerate(positions)}
    pixels_arr = np.zeros((n, 6), dtype=np.uint16)
    valid_arr = np.zeros((n, 6), dtype=np.bool_)

    if n == 0:
        return ContactAnalysis(
            positions=positions,
            pos_to_index=pos_to_index,
            contact_pixels6=pixels_arr,
            valid_contact6=valid_arr,
            pseudo_floating=(),
        )

    resolved_ground_y = ground_y if ground_y is not None else min(p.y for p in positions)

    # 対向ペアは重複計算を避けるため +X/+Y/+Z 側の 3 方向のみ評価し両側へ書き込む
    positive_faces = ("up", "south", "east")
    for idx, pos in enumerate(positions):
        state_a = states[pos]
        shape_a = shapes[pos]
        for face in positive_faces:
            nbr_pos = pos + DIRECTIONS[face]
            nbr_idx = pos_to_index.get(nbr_pos)
            if nbr_idx is None:
                continue
            valid, px = is_valid_structural_contact(
                state_a,
                shape_a,
                face,
                states[nbr_pos],
                shapes[nbr_pos],
                min_contact_pixels=min_contact_pixels,
            )
            f_idx = FACE_INDEX[face]
            opp_idx = FACE_INDEX[OPPOSITE_FACE[face]]
            pixels_arr[idx, f_idx] = px
            pixels_arr[nbr_idx, opp_idx] = px
            valid_arr[idx, f_idx] = valid
            valid_arr[nbr_idx, opp_idx] = valid

    pseudo_floating: list[Vec3] = []
    for idx, pos in enumerate(positions):
        if pos.y == resolved_ground_y:
            continue
        # 6近傍すべてで接触画素数 0（正規支持もなし）かつ 18/26 近傍に非空気セルが存在する
        if int(pixels_arr[idx].max()) > 0 or bool(valid_arr[idx].any()):
            continue
        if any((pos + offset) in pos_to_index for offset in _DIAGONAL_OFFSETS):
            pseudo_floating.append(pos)

    return ContactAnalysis(
        positions=positions,
        pos_to_index=pos_to_index,
        contact_pixels6=pixels_arr,
        valid_contact6=valid_arr,
        pseudo_floating=tuple(pseudo_floating),
    )


def detect_edge_or_point_only_contacts(
    volume: Volume,
    *,
    ground_y: int | None = None,
    min_contact_pixels: int = DEFAULT_CONTACT_PIXEL_THRESHOLD,
    shape_cache: VisualShapeCache | None = None,
    contact_analysis: ContactAnalysis | None = None,
) -> list[ViolationItem]:
    """辺/点のみの擬似浮遊セルを ``EDGE_OR_POINT_ONLY_CONTACT`` 違反一覧として返す。"""
    analysis = contact_analysis or analyze_contacts(
        volume,
        ground_y=ground_y,
        min_contact_pixels=min_contact_pixels,
        shape_cache=shape_cache,
    )
    violations: list[ViolationItem] = []
    for i, pos in enumerate(analysis.pseudo_floating, start=1):
        source_id = volume.source_id_at(pos)
        violations.append(
            ViolationItem(
                violation_id=f"edge_or_point_only_contact_{i}",
                badge=f"V{i}",
                code="EDGE_OR_POINT_ONLY_CONTACT",
                severity="error",
                source_id=source_id,
                bounds=AABB(pos, pos),
                cells=(pos,),
                message=(
                    f"座標 {pos} は 6 近傍の面接触画素数が 0 のまま斜め辺/頂点のみで隣接する"
                    "擬似浮遊ブロックです。"
                ),
            )
        )
    return violations
