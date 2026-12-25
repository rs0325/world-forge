"""重み付き最短経路 (Dijkstra) による片持ち・スパン検査および柱直下支持検査。

接地済みの基礎・柱・耐力壁を始点とし、鉛直支持 ``0.0``・Stage 1〜2 の構造持ち送り/柱頭/方杖
(``structural=true`` または対応 ``sourceId``) 経由 ``0.5``・水平隣接 ``1.0`` の有向疎グラフ上で
``scipy.sparse.csgraph.dijkstra`` を実行する。役割別上限を超過するセルを
``CANTILEVER_OVERLIMIT``、柱直下支持欠落を ``UNSUPPORTED_COLUMN`` として ``sourceId`` 集約報告する。
"""

from __future__ import annotations

import math
from collections import defaultdict, deque
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from worldforge.contracts.types import FACE_INDEX, ViolationItem
from worldforge.ir.schema import NormalizedIR
from worldforge.model.transform import DIRECTIONS
from worldforge.model.vec import AABB, Vec3
from worldforge.storage.volume import Volume
from worldforge.verify.contact import (
    DEFAULT_CONTACT_PIXEL_THRESHOLD,
    ContactAnalysis,
    VisualShapeCache,
    analyze_contacts,
)

DEFAULT_CANTILEVER_LIMIT = 3.0
DEFAULT_EAVE_CANTILEVER_LIMIT = 2.0

MAX_BILATERAL_ARCH_SPAN = 16
MAX_BILATERAL_ROOF_HALF_SPAN = 8
MAX_SPIRAL_RADIAL_CHEBYSHEV = 2

VERTICAL_SUPPORT_WEIGHT = 0.0
STRUCTURAL_CORBEL_WEIGHT = 0.5
HORIZONTAL_STEP_WEIGHT = 1.0
HANGING_SUPPORT_WEIGHT = 0.0

_EAVE_ID_TOKENS: tuple[str, ...] = (
    "eave",
    "bargeboard",
    "overhang",
)
_GROUNDED_SUPPORT_TOKENS: frozenset[str] = frozenset({
    "foundation",
    "plinth",
    "chimney",
    "mass",
    "frame",
})


@dataclass(frozen=True, slots=True)
class CantileverAnalysis:
    """重み付き最短経路による片持ち距離および柱直下支持の解析結果。"""

    ground_y: int | None
    positions: tuple[Vec3, ...]
    pos_to_index: Mapping[Vec3, int]
    distances: np.ndarray  # shape=(N,), dtype=np.float64
    structural_indices: frozenset[int]
    overlimit_cells: tuple[tuple[Vec3, float, float], ...]
    unsupported_columns: tuple[tuple[Vec3, ...], ...]


def _collect_structural_source_ids(
    normalized_ir: NormalizedIR | None,
    explicit_ids: Collection[str] | None,
) -> set[str]:
    result: set[str] = set(explicit_ids) if explicit_ids is not None else set()
    if explicit_ids is not None or normalized_ir is None:
        return result
    for building in normalized_ir.buildings:
        for story in building.stories:
            for part in story.parts:
                if part.structural and part.stage in ("structural_frame", "envelope_roof"):
                    result.add(part.source_id)
        if building.roof is not None:
            for part in building.roof.parts:
                if part.structural and part.stage in ("structural_frame", "envelope_roof"):
                    result.add(part.source_id)
    return result


def _is_column_source_id(source_id: str | None, column_ids: set[str]) -> bool:
    if source_id is None:
        return False
    if source_id in column_ids:
        return True
    role = source_id.rsplit(".", 1)[-1].lower().rstrip("_0123456789")
    return role.rsplit("_", 1)[-1] in ("pillar", "pillars", "column", "columns")


def _extract_building_footprints(
    normalized_ir: NormalizedIR | None,
) -> tuple[tuple[int, int, int, int], ...]:
    if normalized_ir is None:
        return ()
    footprints: list[tuple[int, int, int, int]] = []
    for b in normalized_ir.buildings:
        ox, oz = b.origin
        w, d = b.size
        footprints.append((ox, ox + w - 1, oz, oz + d - 1))
    return tuple(footprints)


def _resolve_cell_limit(
    pos: Vec3,
    source_id: str | None,
    role_limits: Mapping[str, float],
    footprints: tuple[tuple[int, int, int, int], ...],
) -> float:
    default_limit = float(role_limits.get("default", DEFAULT_CANTILEVER_LIMIT))
    eave_limit = float(role_limits.get("eave", DEFAULT_EAVE_CANTILEVER_LIMIT))

    if source_id is not None:
        if source_id in role_limits:
            return float(role_limits[source_id])
        lower = source_id.lower()
        if any(tok in lower for tok in _EAVE_ID_TOKENS):
            return eave_limit
        if "roof" in lower and footprints:
            in_any = any(
                x0 <= pos.x <= x1 and z0 <= pos.z <= z1
                for x0, x1, z0, z1 in footprints
            )
            if not in_any:
                return eave_limit
    return default_limit


def _is_grounded_support_source_id(
    source_id: str | None,
    supports: set[str],
    building_prefixes: tuple[str, ...],
) -> bool:
    if source_id is None:
        return False
    if source_id in supports:
        return True
    if not any(source_id.startswith(prefix) for prefix in building_prefixes):
        return False
    tokens = source_id.lower().split(".")
    return any(tok in _GROUNDED_SUPPORT_TOKENS for tok in tokens)


def _is_eave_or_outside_footprint(
    pos: Vec3,
    source_id: str | None,
    footprints: tuple[tuple[int, int, int, int], ...],
) -> bool:
    if source_id is not None:
        lower = source_id.lower()
        if any(tok in lower for tok in _EAVE_ID_TOKENS):
            return True
    if footprints:
        in_any = any(
            x0 <= pos.x <= x1 and z0 <= pos.z <= z1
            for x0, x1, z0, z1 in footprints
        )
        if not in_any:
            return True
    return False


def _is_unimodal_arch_curve(
    coords_sorted: list[int],
    col_min_y: Mapping[int, int],
    spring_y: int,
) -> bool:
    """両端起拱点から頂点へ単調非減少・頂点から右端へ単調非増加の真のアーチ曲線かを判定する。"""
    if not coords_sorted:
        return False
    ys = [col_min_y[c] for c in coords_sorted]
    if min(ys) < spring_y:
        return False
    peak_y = max(ys)
    if peak_y <= spring_y:
        return False
    peak_idx = ys.index(peak_y)
    for k in range(peak_idx):
        if ys[k + 1] < ys[k]:
            return False
    for k in range(peak_idx, len(ys) - 1):
        if ys[k + 1] > ys[k]:
            return False
    return True


def _collect_axial_bilateral_cells(
    positions: tuple[Vec3, ...],
    pos_to_index: Mapping[Vec3, int],
    valid_contact6: np.ndarray,
    distances: np.ndarray,
    source_ids_by_idx: Sequence[str | None],
    footprints: tuple[tuple[int, int, int, int], ...],
    *,
    axis: str,
) -> set[int]:
    """X または Z 断面上で両端の鉛直支持 (distances == 0.0) に挟まれた圧縮アーチ・屋根合掌スパンを抽出する。"""
    if axis == "x":
        neg_face, pos_face = "west", "east"
        get_coord = lambda p: p.x
    else:
        neg_face, pos_face = "north", "south"
        get_coord = lambda p: p.z

    neg_fi = FACE_INDEX[neg_face]
    pos_fi = FACE_INDEX[pos_face]
    up_fi = FACE_INDEX["up"]
    dn_fi = FACE_INDEX["down"]
    plane_moves = (
        (neg_fi, DIRECTIONS[neg_face]),
        (pos_fi, DIRECTIONS[pos_face]),
        (up_fi, DIRECTIONS["up"]),
        (dn_fi, DIRECTIONS["down"]),
    )
    max_span = max(MAX_BILATERAL_ARCH_SPAN, 2 * MAX_BILATERAL_ROOF_HALF_SPAN)

    n = len(positions)
    visited = [False] * n
    supported: set[int] = set()

    for start in range(n):
        if visited[start]:
            continue
        d0 = float(distances[start])
        if not math.isfinite(d0) or d0 <= 1e-9:
            continue

        # 同一断面 (固定 z または固定 x) 内で dist > 0 の連結成分を BFS で抽出
        comp: list[int] = []
        neg_supports: set[int] = set()
        pos_supports: set[int] = set()
        queue: deque[int] = deque([start])
        visited[start] = True

        while queue:
            cur = queue.popleft()
            comp.append(cur)
            cur_pos = positions[cur]
            for fi, delta in plane_moves:
                if not valid_contact6[cur, fi]:
                    continue
                nbr = pos_to_index.get(cur_pos + delta)
                if nbr is None:
                    continue
                nd = float(distances[nbr])
                if not math.isfinite(nd):
                    continue
                if nd <= 1e-9:
                    if fi == neg_fi:
                        neg_supports.add(nbr)
                    elif fi == pos_fi:
                        pos_supports.add(nbr)
                    continue
                if not visited[nbr]:
                    visited[nbr] = True
                    queue.append(nbr)

        if not neg_supports or not pos_supports:
            continue

        neg_coord = min(get_coord(positions[s]) for s in neg_supports)
        pos_coord = max(get_coord(positions[s]) for s in pos_supports)
        if pos_coord - neg_coord <= 1:
            continue
        if (pos_coord - neg_coord - 1) > max_span:
            continue

        inner = [i for i in comp if neg_coord < get_coord(positions[i]) < pos_coord]
        if not inner:
            continue

        min_spring_y = min(
            min(positions[s].y for s in neg_supports),
            min(positions[s].y for s in pos_supports),
        )
        min_inner_y = min(positions[i].y for i in inner)
        # 下垂ありは常に除外対象外
        if min_inner_y < min_spring_y:
            continue

        by_coord: dict[int, list[int]] = defaultdict(list)
        for i in inner:
            by_coord[get_coord(positions[i])].append(i)
        expected_coords = list(range(neg_coord + 1, pos_coord))
        col_min_y = {c: min(positions[i].y for i in idxs) for c, idxs in by_coord.items()}
        has_arch_rise = (
            len(by_coord) == len(expected_coords)
            and _is_unimodal_arch_curve(expected_coords, col_min_y, min_spring_y)
        )

        for i in inner:
            sid = source_ids_by_idx[i]
            sid_lower = sid.lower() if sid is not None else ""
            is_roof_cell = "roof" in sid_lower
            if not has_arch_rise and not is_roof_cell:
                # 屋根小屋梁/天井以外の平坦水平梁はアーチとして除外しない
                continue
            if _is_eave_or_outside_footprint(positions[i], sid, footprints):
                # 軒トークンまたはフットプリント外の屋根セルは絶対に除外しない
                if any(tok in sid_lower for tok in _EAVE_ID_TOKENS) or is_roof_cell:
                    continue
                # フットプリントが定義されていて屋根以外（独立アーチ等）ならスパン上限内のみ許容
                if (pos_coord - neg_coord - 1) > MAX_BILATERAL_ARCH_SPAN:
                    continue
            supported.add(i)

    return supported


_CW_CARDINAL_DIRS: tuple[tuple[int, int], ...] = (
    (0, -1),  # north
    (1, 0),   # east
    (0, 1),   # south
    (-1, 0),  # west
)
_CW_CARDINAL_INDEX: dict[tuple[int, int], int] = {
    d: idx for idx, d in enumerate(_CW_CARDINAL_DIRS)
}


def _collect_spiral_stair_cells(
    positions: tuple[Vec3, ...],
    pos_to_index: Mapping[Vec3, int],
    valid_contact6: np.ndarray,
    distances: np.ndarray,
    source_ids_by_idx: Sequence[str | None],
    block_ids_by_idx: Sequence[str] | None,
) -> set[int]:
    """連続した CW/CCW 周回順序と単調上昇を満たす中心柱螺旋階段（および直上手すり）のセルのみを抽出する。"""
    if block_ids_by_idx is None:
        return set()

    by_source: dict[str, list[int]] = defaultdict(list)
    for idx, sid in enumerate(source_ids_by_idx):
        if sid is not None:
            by_source[sid].append(idx)

    horiz_moves = (
        (FACE_INDEX["north"], DIRECTIONS["north"]),
        (FACE_INDEX["south"], DIRECTIONS["south"]),
        (FACE_INDEX["west"], DIRECTIONS["west"]),
        (FACE_INDEX["east"], DIRECTIONS["east"]),
    )
    down_fi = FACE_INDEX["down"]
    supported: set[int] = set()

    for _sid, idxs in by_source.items():
        # 1. 同一 sourceId 内の連続鉛直中心柱 (distances == 0.0 が2段以上連続) を探索
        zero_by_xz: dict[tuple[int, int], dict[int, int]] = defaultdict(dict)
        for idx in idxs:
            d = float(distances[idx])
            if math.isfinite(d) and d <= 1e-9:
                p = positions[idx]
                zero_by_xz[(p.x, p.z)][p.y] = idx

        pillar_candidates: list[tuple[int, int, dict[int, int]]] = []
        for (cx, cz), y_map in zero_by_xz.items():
            if len(y_map) < 2:
                continue
            ys_sorted = sorted(y_map)
            if any(ys_sorted[k + 1] == ys_sorted[k] + 1 for k in range(len(ys_sorted) - 1)):
                pillar_candidates.append((cx, cz, y_map))

        if not pillar_candidates:
            continue

        for cx, cz, pillar_y_map in pillar_candidates:
            # 2. 中心柱周囲 (チェビシェフ距離 1..2) のセルを高さ別に集約し階段方位を検証
            ring_by_y: dict[int, list[int]] = defaultdict(list)
            stair_dirs_by_y: dict[int, set[int]] = defaultdict(set)

            for idx in idxs:
                p = positions[idx]
                dx = p.x - cx
                dz = p.z - cz
                cheb = max(abs(dx), abs(dz))
                if 1 <= cheb <= MAX_SPIRAL_RADIAL_CHEBYSHEV:
                    ring_by_y[p.y].append(idx)
                    if block_ids_by_idx[idx].endswith("_stairs") and (dx == 0 or dz == 0):
                        sx = 0 if dx == 0 else (1 if dx > 0 else -1)
                        sz = 0 if dz == 0 else (1 if dz > 0 else -1)
                        dir_idx = _CW_CARDINAL_INDEX.get((sx, sz))
                        if dir_idx is not None:
                            stair_dirs_by_y[p.y].add(dir_idx)

            # 各段で単一基本方位に階段が並び、連続上昇しながら CW (+1) または CCW (+3) へ 90° 回転すること
            valid_dir_by_y: dict[int, int] = {
                y: next(iter(dirs))
                for y, dirs in stair_dirs_by_y.items()
                if len(dirs) == 1 and y in pillar_y_map
            }
            if len(valid_dir_by_y) < 2:
                continue

            ys_sorted = sorted(valid_dir_by_y)
            # 連続する最大ランのうち、CW (+1) または CCW (+3) の一貫回転を持つ区間のみ採用
            best_run: list[int] = []
            best_turn: int = 0
            for turn_delta in (1, 3):
                cur_run: list[int] = []
                for y in ys_sorted:
                    if not cur_run:
                        cur_run = [y]
                    elif (
                        y == cur_run[-1] + 1
                        and (valid_dir_by_y[y] - valid_dir_by_y[cur_run[-1]]) % 4 == turn_delta
                    ):
                        cur_run.append(y)
                    else:
                        if len(cur_run) > len(best_run):
                            best_run = cur_run
                            best_turn = turn_delta
                        cur_run = [y]
                if len(cur_run) > len(best_run):
                    best_run = cur_run
                    best_turn = turn_delta

            if len(best_run) < 2:
                continue

            # 3. 検証済み各高さについて、当該段の周回セクタ（階段方位＋隣接角象限）内の水平連結セルのみ採用
            verified_step_cells: set[int] = set()
            for y in best_run:
                pillar_idx = pillar_y_map[y]
                y_cells = ring_by_y[y]
                ring1_count = sum(
                    1
                    for i in y_cells
                    if max(abs(positions[i].x - cx), abs(positions[i].z - cz)) == 1
                )
                if ring1_count >= 6 or len(y_cells) > 12:
                    continue

                d0 = _CW_CARDINAL_DIRS[valid_dir_by_y[y]]
                d1 = _CW_CARDINAL_DIRS[(valid_dir_by_y[y] + best_turn) % 4]
                corner_sx = d0[0] + d1[0]
                corner_sz = d0[1] + d1[1]

                sector_cells: set[int] = set()
                for i in y_cells:
                    dx = positions[i].x - cx
                    dz = positions[i].z - cz
                    sx = 0 if dx == 0 else (1 if dx > 0 else -1)
                    sz = 0 if dz == 0 else (1 if dz > 0 else -1)
                    if (sx, sz) == d0 or (sx, sz) == (corner_sx, corner_sz):
                        sector_cells.add(i)

                queue: deque[int] = deque([pillar_idx])
                seen: set[int] = {pillar_idx}
                while queue:
                    cur = queue.popleft()
                    cur_pos = positions[cur]
                    for fi, delta in horiz_moves:
                        if not valid_contact6[cur, fi]:
                            continue
                        nbr = pos_to_index.get(cur_pos + delta)
                        if nbr is None or nbr in seen or nbr not in sector_cells:
                            continue
                        seen.add(nbr)
                        queue.append(nbr)
                        verified_step_cells.add(nbr)

            supported.update(verified_step_cells)

            # 4. 検証済み螺旋階段セルの直上に乗る手すりフェンス (*_fence) のみ付随免除
            for idx in idxs:
                if not block_ids_by_idx[idx].endswith("_fence"):
                    continue
                if not valid_contact6[idx, down_fi]:
                    continue
                below = pos_to_index.get(positions[idx] + DIRECTIONS["down"])
                if below is not None and below in verified_step_cells:
                    supported.add(idx)

    return supported


def _find_bilateral_supported_cells(
    positions: tuple[Vec3, ...],
    pos_to_index: Mapping[Vec3, int],
    valid_contact6: np.ndarray,
    distances: np.ndarray,
    source_ids_by_idx: Sequence[str | None],
    footprints: tuple[tuple[int, int, int, int], ...],
    *,
    block_ids_by_idx: Sequence[str] | None = None,
) -> set[int]:
    """両端支持アーチ・両壁支持屋根合掌スパン・中心柱放射螺旋階段に属する正当支持セルを返す。"""
    supported: set[int] = set()
    supported.update(
        _collect_axial_bilateral_cells(
            positions,
            pos_to_index,
            valid_contact6,
            distances,
            source_ids_by_idx,
            footprints,
            axis="x",
        )
    )
    supported.update(
        _collect_axial_bilateral_cells(
            positions,
            pos_to_index,
            valid_contact6,
            distances,
            source_ids_by_idx,
            footprints,
            axis="z",
        )
    )
    supported.update(
        _collect_spiral_stair_cells(
            positions,
            pos_to_index,
            valid_contact6,
            distances,
            source_ids_by_idx,
            block_ids_by_idx,
        )
    )
    return supported


def analyze_cantilever(
    volume: Volume,
    *,
    ground_y: int | None = None,
    min_contact_pixels: int = DEFAULT_CONTACT_PIXEL_THRESHOLD,
    shape_cache: VisualShapeCache | None = None,
    contact_analysis: ContactAnalysis | None = None,
    normalized_ir: NormalizedIR | None = None,
    structural_source_ids: Collection[str] | None = None,
    column_source_ids: Collection[str] | None = None,
    role_limits: Mapping[str, float] | None = None,
) -> CantileverAnalysis:
    """有効接触辺の有向疎グラフ上で Dijkstra を実行し、片持ち超過と柱直下支持欠落を解析する。"""
    c_analysis = contact_analysis or analyze_contacts(
        volume,
        ground_y=ground_y,
        min_contact_pixels=min_contact_pixels,
        shape_cache=shape_cache,
    )
    positions = c_analysis.positions
    n = len(positions)
    if n == 0:
        return CantileverAnalysis(
            ground_y=ground_y,
            positions=positions,
            pos_to_index=c_analysis.pos_to_index,
            distances=np.empty(0, dtype=np.float64),
            structural_indices=frozenset(),
            overlimit_cells=(),
            unsupported_columns=(),
        )

    if ground_y is None and normalized_ir is not None and normalized_ir.buildings:
        ground_y = min(b.base_y for b in normalized_ir.buildings)
    resolved_ground_y = ground_y if ground_y is not None else min(p.y for p in positions)
    pos_to_index = c_analysis.pos_to_index
    valid_contact6 = c_analysis.valid_contact6

    structural_ids = _collect_structural_source_ids(normalized_ir, structural_source_ids)
    column_ids = set(column_source_ids) if column_source_ids is not None else set()
    limits_map = dict(role_limits) if role_limits is not None else {}
    footprints = _extract_building_footprints(normalized_ir)

    source_ids_by_idx: list[str | None] = [volume.source_id_at(pos) for pos in positions]
    block_ids_by_idx: list[str] = [volume.get(pos).id for pos in positions]
    structural_indices: set[int] = {
        idx
        for idx, sid in enumerate(source_ids_by_idx)
        if sid in structural_ids
    }
    anchors = [idx for idx, pos in enumerate(positions) if pos.y == resolved_ground_y]
    if normalized_ir is not None:
        supports = structural_ids | column_ids
        building_prefixes: list[str] = []
        for building in normalized_ir.buildings:
            supports.add(f"{building.source_id}.foundation")
            building_prefixes.append(f"{building.source_id}.")
            for story in building.stories:
                supports.update(f"{story.source_id}.{role}" for role in (
                    "floor", "frame.pillars", "walls.north", "walls.south", "walls.east", "walls.west",
                ))
        prefix_tuple = tuple(building_prefixes)
        anchors = [
            idx
            for idx in anchors
            if _is_grounded_support_source_id(source_ids_by_idx[idx], supports, prefix_tuple)
        ]
    anchor_indices = np.array(anchors, dtype=np.int32)

    rows: list[int] = []
    cols: list[int] = []
    weights: list[float] = []

    horizontal_faces = ("north", "south", "west", "east")
    up_idx = FACE_INDEX["up"]
    down_idx = FACE_INDEX["down"]

    for idx, pos in enumerate(positions):
        # 鉛直上向き支持 (0.0): 下のセルから上のセルへ荷重を伝達
        if valid_contact6[idx, up_idx]:
            up_nbr = pos_to_index.get(pos + DIRECTIONS["up"])
            if up_nbr is not None:
                rows.append(idx)
                cols.append(up_nbr)
                weights.append(VERTICAL_SUPPORT_WEIGHT)

        # 鉛直下向き支持 (吊下げ・裏打ち): 0.5
        if valid_contact6[idx, down_idx]:
            dn_nbr = pos_to_index.get(pos + DIRECTIONS["down"])
            if dn_nbr is not None:
                rows.append(idx)
                cols.append(dn_nbr)
                weights.append(HANGING_SUPPORT_WEIGHT)

        # 水平隣接: 構造持ち送り/柱頭/方杖経由は 0.5、通常は 1.0
        idx_is_struct = idx in structural_indices
        for face in horizontal_faces:
            if not valid_contact6[idx, FACE_INDEX[face]]:
                continue
            nbr = pos_to_index.get(pos + DIRECTIONS[face])
            if nbr is None:
                continue
            w = (
                STRUCTURAL_CORBEL_WEIGHT
                if (idx_is_struct or nbr in structural_indices)
                else HORIZONTAL_STEP_WEIGHT
            )
            rows.append(idx)
            cols.append(nbr)
            weights.append(w)

    if rows:
        graph = csr_matrix(
            (np.array(weights, dtype=np.float64), (rows, cols)),
            shape=(n, n),
            dtype=np.float64,
        )
    else:
        graph = csr_matrix((n, n), dtype=np.float64)

    if anchor_indices.size > 0:
        distances = dijkstra(graph, directed=True, indices=anchor_indices, min_only=True)
    else:
        distances = np.full(n, np.inf, dtype=np.float64)

    # 1. 片持ち上限超過セルの抽出（非接地成分は UNGROUNDED_COMPONENT 側の責務のため除外）
    bilateral_supported: set[int] | None = None
    overlimit: list[tuple[Vec3, float, float]] = []
    for idx, pos in enumerate(positions):
        dist = float(distances[idx])
        if not math.isfinite(dist):
            continue
        limit = _resolve_cell_limit(pos, source_ids_by_idx[idx], limits_map, footprints)
        if dist > limit + 1e-9:
            if bilateral_supported is None:
                bilateral_supported = _find_bilateral_supported_cells(
                    positions,
                    pos_to_index,
                    valid_contact6,
                    distances,
                    source_ids_by_idx,
                    footprints,
                    block_ids_by_idx=block_ids_by_idx,
                )
            if idx in bilateral_supported:
                continue
            overlimit.append((pos, dist, limit))

    # 2. 柱直下支持欠落の検出（(x, z) ごとの連続垂直柱セグメント最下端を検査）
    columns_by_xz: dict[tuple[int, int], list[int]] = defaultdict(list)
    for idx, pos in enumerate(positions):
        if _is_column_source_id(source_ids_by_idx[idx], column_ids):
            columns_by_xz[(pos.x, pos.z)].append(idx)

    unsupported_columns: list[tuple[Vec3, ...]] = []
    for (_cx, _cz), idx_list in sorted(columns_by_xz.items()):
        idx_list.sort(key=lambda i: positions[i].y)
        segment: list[int] = []
        for idx in idx_list:
            if not segment or positions[idx].y == positions[segment[-1]].y + 1:
                segment.append(idx)
            else:
                if _is_column_segment_unsupported(
                    segment,
                    positions,
                    pos_to_index,
                    valid_contact6,
                    distances,
                    resolved_ground_y,
                ):
                    unsupported_columns.append(tuple(positions[i] for i in segment))
                segment = [idx]
        if segment and _is_column_segment_unsupported(
            segment,
            positions,
            pos_to_index,
            valid_contact6,
            distances,
            resolved_ground_y,
        ):
            unsupported_columns.append(tuple(positions[i] for i in segment))

    return CantileverAnalysis(
        ground_y=resolved_ground_y,
        positions=positions,
        pos_to_index=pos_to_index,
        distances=distances,
        structural_indices=frozenset(structural_indices),
        overlimit_cells=tuple(overlimit),
        unsupported_columns=tuple(unsupported_columns),
    )


def _is_column_segment_unsupported(
    segment: list[int],
    positions: tuple[Vec3, ...],
    pos_to_index: Mapping[Vec3, int],
    valid_contact6: np.ndarray,
    distances: np.ndarray,
    ground_y: int,
) -> bool:
    bottom_idx = segment[0]
    bottom_pos = positions[bottom_idx]
    if bottom_pos.y <= ground_y:
        return False
    if not valid_contact6[bottom_idx, FACE_INDEX["down"]]:
        return True
    below_idx = pos_to_index.get(bottom_pos + DIRECTIONS["down"])
    if below_idx is None:
        return True
    return not math.isfinite(float(distances[below_idx]))


def detect_cantilever_and_column_violations(
    volume: Volume,
    *,
    ground_y: int | None = None,
    min_contact_pixels: int = DEFAULT_CONTACT_PIXEL_THRESHOLD,
    shape_cache: VisualShapeCache | None = None,
    contact_analysis: ContactAnalysis | None = None,
    cantilever_analysis: CantileverAnalysis | None = None,
    normalized_ir: NormalizedIR | None = None,
    structural_source_ids: Collection[str] | None = None,
    column_source_ids: Collection[str] | None = None,
    role_limits: Mapping[str, float] | None = None,
    check_cantilever: bool = True,
    check_columns: bool = True,
) -> list[ViolationItem]:
    """``CANTILEVER_OVERLIMIT`` と ``UNSUPPORTED_COLUMN`` を ``sourceId`` 集約して返す。"""
    analysis = cantilever_analysis or analyze_cantilever(
        volume,
        ground_y=ground_y,
        min_contact_pixels=min_contact_pixels,
        shape_cache=shape_cache,
        contact_analysis=contact_analysis,
        normalized_ir=normalized_ir,
        structural_source_ids=structural_source_ids,
        column_source_ids=column_source_ids,
        role_limits=role_limits,
    )
    violations: list[ViolationItem] = []

    if check_columns and analysis.unsupported_columns:
        col_grouped: dict[str | None, list[Vec3]] = defaultdict(list)
        for seg in analysis.unsupported_columns:
            for cell in seg:
                col_grouped[volume.source_id_at(cell)].append(cell)

        ordered_cols = sorted(
            col_grouped.items(),
            key=lambda item: (
                item[0] is None,
                item[0] or "",
                item[1][0].y,
                item[1][0].z,
                item[1][0].x,
            ),
        )
        for idx, (source_id, cells) in enumerate(ordered_cols, start=1):
            ordered_cells = tuple(sorted(set(cells), key=lambda p: (p.y, p.z, p.x)))
            bounds = AABB.from_points(ordered_cells)
            assert bounds is not None
            violations.append(
                ViolationItem(
                    violation_id=f"unsupported_column_{idx}",
                    badge=f"V{idx}",
                    code="UNSUPPORTED_COLUMN",
                    severity="error",
                    source_id=source_id,
                    bounds=bounds,
                    cells=ordered_cells,
                    message=(
                        f"柱直下の鉛直支持が欠落しています（{len(ordered_cells)} セル）。"
                    ),
                )
            )

    if check_cantilever and analysis.overlimit_cells:
        over_grouped: dict[str | None, list[tuple[Vec3, float, float]]] = defaultdict(list)
        for pos, dist, limit in analysis.overlimit_cells:
            over_grouped[volume.source_id_at(pos)].append((pos, dist, limit))

        ordered_over = sorted(
            over_grouped.items(),
            key=lambda item: (
                item[0] is None,
                item[0] or "",
                item[1][0][0].y,
                item[1][0][0].z,
                item[1][0][0].x,
            ),
        )
        for idx, (source_id, entries) in enumerate(ordered_over, start=1):
            ordered_cells = tuple(sorted((e[0] for e in entries), key=lambda p: (p.y, p.z, p.x)))
            max_dist = max(e[1] for e in entries)
            min_limit = min(e[2] for e in entries)
            bounds = AABB.from_points(ordered_cells)
            assert bounds is not None
            violations.append(
                ViolationItem(
                    violation_id=f"cantilever_overlimit_{idx}",
                    badge=f"V{idx}",
                    code="CANTILEVER_OVERLIMIT",
                    severity="error",
                    source_id=source_id,
                    bounds=bounds,
                    cells=ordered_cells,
                    message=(
                        f"片持ち距離が上限を超過しています"
                        f"（最大距離 {max_dist:.1f} > 上限 {min_limit:.1f}、{len(ordered_cells)} セル）。"
                    ),
                )
            )

    return violations
