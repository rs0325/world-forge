"""外皮ピンホール隙間の二段検査 (ENVELOPE_GAP)。

一次判定で ``vis_face16`` 正本を用いて未遮蔽の外皮境界・屋根段差候補を高速抽出し、
二次判定で候補セルとその局所近傍のみ ``vis_boxes16`` を ``16×16×16`` サブボクセル空間へ
展開して室内空気〜外気間の貫通・0厚シームを精査する。
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import generate_binary_structure, label as ndimage_label

from worldforge.contracts.types import BlockVisualShape, ViolationItem
from worldforge.model.block import BlockState
from worldforge.model.transform import DIRECTIONS
from worldforge.model.vec import AABB, Vec3
from worldforge.storage.volume import Volume
from worldforge.verify.contact import VisualShapeCache, extract_non_air_cells

_EPS = 1e-6
_STRUCT_6 = generate_binary_structure(3, 1)
_FULL_WORD = np.uint64(0xFFFFFFFFFFFFFFFF)

# 6 近傍の直交軸ペア（12 通りの 18 近傍エッジ対角）
_EDGE_AXIS_PAIRS: tuple[tuple[Vec3, Vec3, Vec3], ...] = (
    # (d1, d2, lateral_axis)
    (Vec3(0, 1, 0), Vec3(0, 0, 1), Vec3(1, 0, 0)),
    (Vec3(0, 1, 0), Vec3(0, 0, -1), Vec3(1, 0, 0)),
    (Vec3(0, -1, 0), Vec3(0, 0, 1), Vec3(1, 0, 0)),
    (Vec3(0, -1, 0), Vec3(0, 0, -1), Vec3(1, 0, 0)),
    (Vec3(0, 1, 0), Vec3(1, 0, 0), Vec3(0, 0, 1)),
    (Vec3(0, 1, 0), Vec3(-1, 0, 0), Vec3(0, 0, 1)),
    (Vec3(0, -1, 0), Vec3(1, 0, 0), Vec3(0, 0, 1)),
    (Vec3(0, -1, 0), Vec3(-1, 0, 0), Vec3(0, 0, 1)),
    (Vec3(1, 0, 0), Vec3(0, 0, 1), Vec3(0, 1, 0)),
    (Vec3(1, 0, 0), Vec3(0, 0, -1), Vec3(0, 1, 0)),
    (Vec3(-1, 0, 0), Vec3(0, 0, 1), Vec3(0, 1, 0)),
    (Vec3(-1, 0, 0), Vec3(0, 0, -1), Vec3(0, 1, 0)),
)


def _is_opening_plug(state: BlockState) -> bool:
    """扉・フェンスゲート等の意図的開口プラグ（閉状態の可動開口セル）か判定する。"""
    name = state.id.partition(":")[2]
    return name.endswith("_door") or name.endswith("_fence_gate")


def _is_full_cube(shape: BlockVisualShape) -> bool:
    """6面すべてが 256 bit 占有（完全フルブロック）か O(1) 判定する。"""
    return bool(np.all(shape.vis_face16 == _FULL_WORD))


def _rasterize_boxes16(
    grid: np.ndarray,
    oy: int,
    oz: int,
    ox: int,
    boxes: tuple[tuple[float, float, float, float, float, float], ...],
) -> None:
    """0..16 AABB 群を ``(Y, Z, X)`` 順のブール配列のオフセット ``(oy, oz, ox)`` へ展開する。"""
    for x0, y0, z0, x1, y1, z1 in boxes:
        ix0 = max(0, min(16, int(math.floor(x0 + _EPS))))
        ix1 = max(0, min(16, int(math.ceil(x1 - _EPS))))
        iy0 = max(0, min(16, int(math.floor(y0 + _EPS))))
        iy1 = max(0, min(16, int(math.ceil(y1 - _EPS))))
        iz0 = max(0, min(16, int(math.floor(z0 + _EPS))))
        iz1 = max(0, min(16, int(math.ceil(z1 - _EPS))))
        if ix1 > ix0 and iy1 > iy0 and iz1 > iz0:
            grid[oy + iy0 : oy + iy1, oz + iz0 : oz + iz1, ox + ix0 : ox + ix1] = True


def _infer_gap_source_id(
    volume: Volume,
    pos: Vec3,
    lateral_axis: Vec3 | None = None,
) -> str | None:
    """欠落セルの ``sourceId`` を同列隣接セル（次に 6 近傍）の多数決で決定論的に推定する。"""
    own = volume.source_id_at(pos)
    if own is not None:
        return own

    if lateral_axis is not None:
        lateral_counts: Counter[str] = Counter()
        for sign in (-1, 1):
            sid = volume.source_id_at(pos + lateral_axis * sign)
            if sid is not None:
                lateral_counts[sid] += 1
        if lateral_counts:
            return min(lateral_counts.items(), key=lambda kv: (-kv[1], kv[0]))[0]

    nbr_counts: Counter[str] = Counter()
    for delta in DIRECTIONS.values():
        sid = volume.source_id_at(pos + delta)
        if sid is not None:
            nbr_counts[sid] += 1
    if nbr_counts:
        return min(nbr_counts.items(), key=lambda kv: (-kv[1], kv[0]))[0]
    return None


@dataclass(frozen=True, slots=True)
class PinholeCandidate:
    """一次判定で抽出された未遮蔽境界候補。"""

    pos: Vec3
    kind: str  # "partial_block" | "unbacked_seam"
    d1: Vec3 | None = None
    d2: Vec3 | None = None
    lateral_axis: Vec3 | None = None


def _segment_air_spaces(
    bounds: AABB,
    non_air_positions: set[Vec3],
) -> tuple[Vec3, np.ndarray, np.ndarray, np.ndarray]:
    """パディング付き 3D グリッド上で ``occupied`` / ``exterior_air`` / ``interior_air`` を分離する。"""
    origin = bounds.min - Vec3(1, 1, 1)
    size = bounds.size + Vec3(2, 2, 2)
    occupied = np.zeros((size.y, size.z, size.x), dtype=np.bool_)
    for pos in non_air_positions:
        occupied[pos.y - origin.y, pos.z - origin.z, pos.x - origin.x] = True

    air_labels, _ = ndimage_label(~occupied, structure=_STRUCT_6)
    exterior_label = int(air_labels[0, 0, 0])
    exterior_air = air_labels == exterior_label
    interior_air = (~occupied) & (~exterior_air)
    return origin, occupied, exterior_air, interior_air


def _verify_partial_block_subvoxel(
    center: Vec3,
    origin: Vec3,
    exterior_air: np.ndarray,
    interior_air: np.ndarray,
    states: dict[Vec3, BlockState],
    shapes: dict[Vec3, BlockVisualShape],
) -> bool:
    """二次判定（局所 3×3×3 = 48³ サブボクセル展開）で部分ブロック貫通を精査する。"""
    solid = np.zeros((48, 48, 48), dtype=np.bool_)
    sy, sz, sx = exterior_air.shape

    interior_blocks: list[tuple[int, int, int]] = []
    exterior_blocks: list[tuple[int, int, int]] = []

    for dy in (-1, 0, 1):
        for dz in (-1, 0, 1):
            for dx in (-1, 0, 1):
                pos = center + Vec3(dx, dy, dz)
                oy, oz, ox = (dy + 1) * 16, (dz + 1) * 16, (dx + 1) * 16
                state = states.get(pos)
                if state is not None:
                    if _is_opening_plug(state):
                        solid[oy : oy + 16, oz : oz + 16, ox : ox + 16] = True
                    else:
                        _rasterize_boxes16(solid, oy, oz, ox, shapes[pos].vis_boxes16)
                else:
                    gy, gz, gx = pos.y - origin.y, pos.z - origin.z, pos.x - origin.x
                    if 0 <= gy < sy and 0 <= gz < sz and 0 <= gx < sx:
                        if interior_air[gy, gz, gx]:
                            interior_blocks.append((oy, oz, ox))
                        elif exterior_air[gy, gz, gx]:
                            exterior_blocks.append((oy, oz, ox))
                    else:
                        exterior_blocks.append((oy, oz, ox))

    if not interior_blocks or not exterior_blocks:
        return False

    sub_labels, _ = ndimage_label(~solid, structure=_STRUCT_6)

    center_labels = set(np.unique(sub_labels[16:32, 16:32, 16:32]).tolist())
    center_labels.discard(0)
    if not center_labels:
        return False

    int_labels: set[int] = set()
    for oy, oz, ox in interior_blocks:
        int_labels.update(np.unique(sub_labels[oy : oy + 16, oz : oz + 16, ox : ox + 16]).tolist())
    int_labels.discard(0)

    ext_labels: set[int] = set()
    for oy, oz, ox in exterior_blocks:
        ext_labels.update(np.unique(sub_labels[oy : oy + 16, oz : oz + 16, ox : ox + 16]).tolist())
    ext_labels.discard(0)

    return bool(int_labels & ext_labels & center_labels)


def _verify_unbacked_seam_subvoxel(
    p: Vec3,
    d1: Vec3,
    d2: Vec3,
    states: dict[Vec3, BlockState],
    shapes: dict[Vec3, BlockVisualShape],
) -> bool:
    """二次判定（局所 2×2×1 ブロック = 32×32×16 サブボクセル展開）で裏打ち欠落シームを精査する。

    室内空気セル ``p`` と外気セル ``q = p + d1 + d2`` の間を挟む 2 ブロック ``a = p + d1``、
    ``b = p + d2`` を 16³ 展開し、
    1. サブボクセル 6 連結で ``p`` から ``q`` へ空気が直接貫通する、または
    2. ``p`` と ``q`` の共有エッジ両側がサブボクセル空気のまま裏打ち厚み 0 で接している
    場合に ``True`` を返す。
    """
    a_pos = p + d1
    b_pos = p + d2
    q_pos = p + d1 + d2

    lo = Vec3(
        min(p.x, a_pos.x, b_pos.x, q_pos.x),
        min(p.y, a_pos.y, b_pos.y, q_pos.y),
        min(p.z, a_pos.z, b_pos.z, q_pos.z),
    )
    hi = Vec3(
        max(p.x, a_pos.x, b_pos.x, q_pos.x),
        max(p.y, a_pos.y, b_pos.y, q_pos.y),
        max(p.z, a_pos.z, b_pos.z, q_pos.z),
    )
    size = hi - lo + Vec3(1, 1, 1)
    solid = np.zeros((size.y * 16, size.z * 16, size.x * 16), dtype=np.bool_)

    for pos in (a_pos, b_pos):
        state = states.get(pos)
        if state is None:
            continue
        oy = (pos.y - lo.y) * 16
        oz = (pos.z - lo.z) * 16
        ox = (pos.x - lo.x) * 16
        if _is_opening_plug(state):
            solid[oy : oy + 16, oz : oz + 16, ox : ox + 16] = True
        else:
            _rasterize_boxes16(solid, oy, oz, ox, shapes[pos].vis_boxes16)

    p_oy, p_oz, p_ox = (p.y - lo.y) * 16, (p.z - lo.z) * 16, (p.x - lo.x) * 16
    q_oy, q_oz, q_ox = (q_pos.y - lo.y) * 16, (q_pos.z - lo.z) * 16, (q_pos.x - lo.x) * 16

    # 1. サブボクセル 6 連結貫通チェック
    sub_labels, _ = ndimage_label(~solid, structure=_STRUCT_6)
    p_labels = set(np.unique(sub_labels[p_oy : p_oy + 16, p_oz : p_oz + 16, p_ox : p_ox + 16]).tolist())
    p_labels.discard(0)
    q_labels = set(np.unique(sub_labels[q_oy : q_oy + 16, q_oz : q_oz + 16, q_ox : q_ox + 16]).tolist())
    q_labels.discard(0)
    if p_labels & q_labels:
        return True

    # 2. 共有エッジ（厚み 0 の対角シーム）チェック: p 側エッジと q 側エッジがともに空気
    # 各軸について d = d1 + d2 の符号が +1 なら p 側は 15 / q 側は 0、-1 なら p 側は 0 / q 側は 15、0 なら全 0..16
    delta = d1 + d2

    def _edge_slice(base: int, comp: int, is_p: bool) -> slice:
        if comp == 0:
            return slice(base, base + 16)
        if (comp > 0 and is_p) or (comp < 0 and not is_p):
            return slice(base + 15, base + 16)
        return slice(base, base + 1)

    p_edge = solid[
        _edge_slice(p_oy, delta.y, True),
        _edge_slice(p_oz, delta.z, True),
        _edge_slice(p_ox, delta.x, True),
    ]
    q_edge = solid[
        _edge_slice(q_oy, delta.y, False),
        _edge_slice(q_oz, delta.z, False),
        _edge_slice(q_ox, delta.x, False),
    ]
    return bool((~p_edge).any() and (~q_edge).any())


def detect_envelope_pinholes(
    volume: Volume,
    *,
    shape_cache: VisualShapeCache | None = None,
    cells: tuple[dict[Vec3, BlockState], dict[Vec3, BlockVisualShape]] | None = None,
) -> list[ViolationItem]:
    """二段検査（一次: ``vis_face16`` 候補抽出、二次: 局所 ``16×16×16`` 精査）で ``ENVELOPE_GAP`` を検出する。"""
    if cells is None:
        states, shapes = extract_non_air_cells(volume, shape_cache)
    else:
        states, shapes = cells

    if not states:
        return []

    bounds = AABB.from_points(states.keys())
    if bounds is None:
        return []

    origin, _occupied, exterior_air, interior_air = _segment_air_spaces(bounds, set(states.keys()))
    if not bool(interior_air.any()):
        return []

    sy, sz, sx = interior_air.shape
    candidates: list[PinholeCandidate] = []

    # 一次判定 A: 非空気の部分ブロック（6面 256bit 未満）で室内空気・外気の双方に近接する候補
    for pos in sorted(states.keys(), key=lambda p: (p.y, p.z, p.x)):
        state = states[pos]
        if _is_opening_plug(state):
            continue
        if _is_full_cube(shapes[pos]):
            continue
        gy, gz, gx = pos.y - origin.y, pos.z - origin.z, pos.x - origin.x
        has_int = False
        has_ext = False
        for delta in DIRECTIONS.values():
            ny, nz, nx = gy + delta.y, gz + delta.z, gx + delta.x
            if 0 <= ny < sy and 0 <= nz < sz and 0 <= nx < sx:
                if interior_air[ny, nz, nx]:
                    has_int = True
                elif exterior_air[ny, nz, nx]:
                    has_ext = True
        if has_int and has_ext:
            candidates.append(PinholeCandidate(pos=pos, kind="partial_block"))

    # 一次判定 B: 室内空気セルのうち、裏打ち欠落により外気セルとエッジ隣接する候補
    int_coords = np.argwhere(interior_air)
    seen_seam_positions: set[Vec3] = set()
    for gy_i, gz_i, gx_i in int_coords:
        gy, gz, gx = int(gy_i), int(gz_i), int(gx_i)
        p = Vec3(gx + origin.x, gy + origin.y, gz + origin.z)
        for d1, d2, lateral in _EDGE_AXIS_PAIRS:
            qy, qz, qx = gy + d1.y + d2.y, gz + d1.z + d2.z, gx + d1.x + d2.x
            if not (0 <= qy < sy and 0 <= qz < sz and 0 <= qx < sx):
                continue
            if not exterior_air[qy, qz, qx]:
                continue
            a_state = states.get(p + d1)
            b_state = states.get(p + d2)
            if a_state is None or b_state is None:
                continue
            if _is_opening_plug(a_state) or _is_opening_plug(b_state):
                continue
            if p not in seen_seam_positions:
                seen_seam_positions.add(p)
                candidates.append(
                    PinholeCandidate(
                        pos=p,
                        kind="unbacked_seam",
                        d1=d1,
                        d2=d2,
                        lateral_axis=lateral,
                    )
                )
                break

    # 二次判定: 候補セルのみ局所 16×16×16 サブボクセル空間へ展開して貫通・シーム精査
    violations: list[ViolationItem] = []
    idx = 0
    for cand in candidates:
        if cand.kind == "partial_block":
            is_gap = _verify_partial_block_subvoxel(
                cand.pos, origin, exterior_air, interior_air, states, shapes
            )
            if not is_gap:
                continue
            idx += 1
            source_id = volume.source_id_at(cand.pos)
            violations.append(
                ViolationItem(
                    violation_id=f"envelope_gap_{idx}",
                    badge=f"V{idx}",
                    code="ENVELOPE_GAP",
                    severity="error",
                    source_id=source_id,
                    bounds=AABB(cand.pos, cand.pos),
                    cells=(cand.pos,),
                    message=(
                        f"外皮セル {cand.pos} の局所 16×16×16 空間で室内空気と外気が"
                        "貫通するピンホール隙間が検出されました。"
                    ),
                )
            )
        else:
            assert cand.d1 is not None and cand.d2 is not None
            is_gap = _verify_unbacked_seam_subvoxel(
                cand.pos, cand.d1, cand.d2, states, shapes
            )
            if not is_gap:
                continue
            idx += 1
            source_id = _infer_gap_source_id(volume, cand.pos, cand.lateral_axis)
            violations.append(
                ViolationItem(
                    violation_id=f"envelope_gap_{idx}",
                    badge=f"V{idx}",
                    code="ENVELOPE_GAP",
                    severity="error",
                    source_id=source_id,
                    bounds=AABB(cand.pos, cand.pos),
                    cells=(cand.pos,),
                    message=(
                        f"座標 {cand.pos} の外皮/屋根裏打ち欠落により室内空間と外気が"
                        "接するピンホール隙間が検出されました。"
                    ),
                )
            )

    return violations
