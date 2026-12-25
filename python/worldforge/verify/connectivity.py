"""接触疎グラフ上の ``scipy.sparse.csgraph.connected_components`` による接地連結性検証。

単純な非空気 6 近傍ラベリング（背中合わせ階段の誤連結）を排し、有効な面接触辺
（既定 ``>= 16px`` または正規吊下げ/壁付支持）のみを張った無向疎グラフで地盤連結性を判定する。
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from worldforge.contracts.types import FACE_INDEX, ViolationItem
from worldforge.model.transform import DIRECTIONS
from worldforge.model.vec import AABB, Vec3
from worldforge.storage.volume import Volume
from worldforge.verify.contact import (
    DEFAULT_CONTACT_PIXEL_THRESHOLD,
    ContactAnalysis,
    VisualShapeCache,
    analyze_contacts,
)


@dataclass(frozen=True, slots=True)
class ConnectivityAnalysis:
    """接触グラフの連結成分解析結果。"""

    ground_y: int | None
    num_components: int
    labels: np.ndarray  # shape=(N,), dtype=np.int32
    grounded_components: frozenset[int]
    ungrounded_components: tuple[tuple[Vec3, ...], ...]


def analyze_connectivity(
    volume: Volume,
    *,
    ground_y: int | None = None,
    min_contact_pixels: int = DEFAULT_CONTACT_PIXEL_THRESHOLD,
    shape_cache: VisualShapeCache | None = None,
    contact_analysis: ContactAnalysis | None = None,
) -> ConnectivityAnalysis:
    """有効接触辺のみの疎グラフで ``csgraph.connected_components`` を実行する。"""
    analysis = contact_analysis or analyze_contacts(
        volume,
        ground_y=ground_y,
        min_contact_pixels=min_contact_pixels,
        shape_cache=shape_cache,
    )
    positions = analysis.positions
    n = len(positions)
    if n == 0:
        return ConnectivityAnalysis(
            ground_y=ground_y,
            num_components=0,
            labels=np.empty(0, dtype=np.int32),
            grounded_components=frozenset(),
            ungrounded_components=(),
        )

    resolved_ground_y = ground_y if ground_y is not None else min(p.y for p in positions)
    pos_to_index = analysis.pos_to_index
    valid_contact6 = analysis.valid_contact6

    rows: list[int] = []
    cols: list[int] = []
    positive_faces = ("up", "south", "east")
    for idx, pos in enumerate(positions):
        for face in positive_faces:
            f_idx = FACE_INDEX[face]
            if not valid_contact6[idx, f_idx]:
                continue
            nbr_idx = pos_to_index.get(pos + DIRECTIONS[face])
            if nbr_idx is None:
                continue
            rows.append(idx)
            cols.append(nbr_idx)
            rows.append(nbr_idx)
            cols.append(idx)

    if rows:
        data = np.ones(len(rows), dtype=np.uint8)
        graph = csr_matrix((data, (rows, cols)), shape=(n, n), dtype=np.uint8)
    else:
        graph = csr_matrix((n, n), dtype=np.uint8)

    num_components, labels = connected_components(graph, directed=False, return_labels=True)

    grounded: set[int] = set()
    comp_cells: dict[int, list[Vec3]] = defaultdict(list)
    for idx, pos in enumerate(positions):
        comp_id = int(labels[idx])
        comp_cells[comp_id].append(pos)
        if pos.y == resolved_ground_y:
            grounded.add(comp_id)

    ungrounded_list = [
        tuple(comp_cells[cid])
        for cid in sorted(comp_cells.keys())
        if cid not in grounded
    ]
    ungrounded_list.sort(key=lambda cells: (cells[0].y, cells[0].z, cells[0].x))

    return ConnectivityAnalysis(
        ground_y=resolved_ground_y,
        num_components=int(num_components),
        labels=labels,
        grounded_components=frozenset(grounded),
        ungrounded_components=tuple(ungrounded_list),
    )


def detect_ungrounded_components(
    volume: Volume,
    *,
    ground_y: int | None = None,
    min_contact_pixels: int = DEFAULT_CONTACT_PIXEL_THRESHOLD,
    shape_cache: VisualShapeCache | None = None,
    contact_analysis: ContactAnalysis | None = None,
    connectivity_analysis: ConnectivityAnalysis | None = None,
    suppress_pseudo_floating_only: bool = True,
) -> list[ViolationItem]:
    """地盤アンカー非連結成分を ``sourceId`` ごとに集約して ``UNGROUNDED_COMPONENT`` として返す。

    ``suppress_pseudo_floating_only=True`` の場合、成分内の全セルが既に
    ``EDGE_OR_POINT_ONLY_CONTACT`` として報告対象となる単体・斜め隣接のみの成分は
    重複報告を抑止する。
    """
    c_analysis = contact_analysis or analyze_contacts(
        volume,
        ground_y=ground_y,
        min_contact_pixels=min_contact_pixels,
        shape_cache=shape_cache,
    )
    conn = connectivity_analysis or analyze_connectivity(
        volume,
        ground_y=ground_y,
        min_contact_pixels=min_contact_pixels,
        shape_cache=shape_cache,
        contact_analysis=c_analysis,
    )
    pseudo_set = frozenset(c_analysis.pseudo_floating)

    violations: list[ViolationItem] = []
    idx = 0
    for comp_cells in conn.ungrounded_components:
        if suppress_pseudo_floating_only and all(cell in pseudo_set for cell in comp_cells):
            continue

        grouped: dict[str | None, list[Vec3]] = defaultdict(list)
        for cell in comp_cells:
            grouped[volume.source_id_at(cell)].append(cell)

        ordered_groups = sorted(
            grouped.items(),
            key=lambda item: (
                item[0] is None,
                item[0] or "",
                item[1][0].y,
                item[1][0].z,
                item[1][0].x,
            ),
        )
        for source_id, cells in ordered_groups:
            idx += 1
            ordered_cells = tuple(sorted(cells, key=lambda p: (p.y, p.z, p.x)))
            bounds = AABB.from_points(ordered_cells)
            assert bounds is not None
            violations.append(
                ViolationItem(
                    violation_id=f"ungrounded_component_{idx}",
                    badge=f"V{idx}",
                    code="UNGROUNDED_COMPONENT",
                    severity="error",
                    source_id=source_id,
                    bounds=bounds,
                    cells=ordered_cells,
                    message=(
                        f"地盤アンカー (y={conn.ground_y}) へ有効な面接触で連結していない"
                        f"浮遊ブロック塊（{len(ordered_cells)} セル）が検出されました。"
                    ),
                )
            )
    return violations
