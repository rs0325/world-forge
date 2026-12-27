"""予約クリアランス箱と実配置ブロックの交差検査 (CLEARANCE_INTRUSION)。

``AABB`` または ``(owner_id, kind, AABB)`` / ``ClearanceReservation`` のリストを受け取り、
扉セル自身・空気を除く非空気セルとの交差を ``CLEARANCE_INTRUSION`` (``error``) として報告する。
M1後半で導入する開状態 ``BlockPhysicalShape`` 用の拡張点（``physical_shapes``）を保持する。
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from worldforge.contracts.types import BlockPhysicalShape, ViolationItem
from worldforge.ir.schema import ClearanceReservation as IRClearanceReservation
from worldforge.model.block import BlockState
from worldforge.model.vec import AABB, Vec3
from worldforge.storage.volume import Volume
from worldforge.verify.contact import is_air_state


@dataclass(frozen=True, slots=True)
class ClearanceReservation:
    """単一の予約クリアランス空間。"""

    bounds: AABB
    owner_id: str | None = None
    kind: str = "clearance"
    excluded_cells: frozenset[Vec3] = frozenset()


ClearanceInput = AABB | tuple[str | None, str, AABB] | ClearanceReservation | IRClearanceReservation


def _normalize_clearance(entry: ClearanceInput) -> ClearanceReservation:
    if isinstance(entry, ClearanceReservation):
        return entry
    if isinstance(entry, IRClearanceReservation):
        return ClearanceReservation(bounds=entry.bounds, owner_id=entry.owner_id, kind=entry.kind)
    if isinstance(entry, AABB):
        return ClearanceReservation(bounds=entry)
    owner_id, kind, bounds = entry
    return ClearanceReservation(bounds=bounds, owner_id=owner_id, kind=kind)


def _is_door_or_gate(state: BlockState) -> bool:
    name = state.id.partition(":")[2]
    return name.endswith("_door") or name.endswith("_fence_gate")


def _blocks_clearance_cell(
    state: BlockState,
    *,
    physical_shapes: Mapping[str, BlockPhysicalShape] | None = None,
) -> bool:
    """実配置ブロックがクリアランス空間を侵害するか判定する。

    空気および扉/フェンスゲートセル自身は除外する。将来 ``physical_shapes`` が渡された場合は
    開状態の衝突箱有無（``open_collision_boxes24``）による精査へ拡張可能なフックとする。
    """
    if is_air_state(state):
        return False
    if _is_door_or_gate(state):
        return False
    if physical_shapes is not None:
        phys = physical_shapes.get(state.to_string())
        if phys is not None:
            boxes = (
                phys.open_collision_boxes24
                if phys.open_collision_boxes24 is not None
                else phys.collision_boxes24
            )
            return len(boxes) > 0
    return True


def detect_clearance_intrusions(
    volume: Volume,
    clearances: Sequence[ClearanceInput],
    *,
    physical_shapes: Mapping[str, BlockPhysicalShape] | None = None,
) -> list[ViolationItem]:
    """予約クリアランス箱と非空気ブロックの交差を ``CLEARANCE_INTRUSION`` として報告する。"""
    if not clearances:
        return []

    reservations = [_normalize_clearance(item) for item in clearances]
    violations: list[ViolationItem] = []
    idx = 0

    for res in reservations:
        box = res.bounds
        intrusions_by_source: dict[str | None, list[Vec3]] = defaultdict(list)
        for y in range(box.min.y, box.max.y + 1):
            for z in range(box.min.z, box.max.z + 1):
                for x in range(box.min.x, box.max.x + 1):
                    pos = Vec3(x, y, z)
                    if pos in res.excluded_cells:
                        continue
                    state = volume.get(pos)
                    if state is None or not _blocks_clearance_cell(
                        state, physical_shapes=physical_shapes
                    ):
                        continue
                    intrusions_by_source[volume.source_id_at(pos)].append(pos)

        ordered = sorted(
            intrusions_by_source.items(),
            key=lambda item: (
                item[0] is None,
                item[0] or "",
                item[1][0].y,
                item[1][0].z,
                item[1][0].x,
            ),
        )
        for source_id, cells in ordered:
            idx += 1
            ordered_cells = tuple(sorted(cells, key=lambda p: (p.y, p.z, p.x)))
            bounds = AABB.from_points(ordered_cells)
            assert bounds is not None
            owner_note = f"（owner={res.owner_id}）" if res.owner_id else ""
            violations.append(
                ViolationItem(
                    violation_id=f"clearance_intrusion_{idx}",
                    badge=f"V{idx}",
                    code="CLEARANCE_INTRUSION",
                    severity="error",
                    source_id=source_id,
                    bounds=bounds,
                    cells=ordered_cells,
                    message=(
                        f"予約クリアランス領域（{res.kind}{owner_note}）へ"
                        f" {len(ordered_cells)} セルのブロックが侵入しています。"
                    ),
                )
            )

    return violations
