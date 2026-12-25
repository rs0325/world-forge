"""WorldForge 検証エンジン統合オーケストレータ (VerificationEngine)。

面接触・辺/点のみ擬似浮遊・``csgraph`` 接地連結・二段外皮ピンホール・クリアランス検査を
一括実行し、決定論的な ``V1, V2, ...`` バッジ番号と自動 ``SuggestedCamera`` を付与した
``ViolationReport`` を返す。
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

from worldforge.contracts.types import (
    BlockPhysicalShape,
    SuggestedCamera,
    ViolationItem,
    ViolationReport,
)
from worldforge.ir.schema import NormalizedIR
from worldforge.model.vec import AABB, Vec3
from worldforge.storage._export_utils import DEFAULT_MINECRAFT_VERSION
from worldforge.storage.volume import Volume
from worldforge.verify.clearance import ClearanceInput, detect_clearance_intrusions
from worldforge.verify.connectivity import analyze_connectivity, detect_ungrounded_components
from worldforge.verify.contact import (
    DEFAULT_CONTACT_PIXEL_THRESHOLD,
    ShapeResolver,
    VisualShapeCache,
    analyze_contacts,
    detect_edge_or_point_only_contacts,
    extract_non_air_cells,
)
from worldforge.verify.pinhole import detect_envelope_pinholes

_CODE_ORDER: dict[str, int] = {
    "UNGROUNDED_COMPONENT": 0,
    "EDGE_OR_POINT_ONLY_CONTACT": 1,
    "ENVELOPE_GAP": 2,
    "CLEARANCE_INTRUSION": 3,
}

# 自動カメラ候補方向（手前斜め俯瞰 → 四方斜め → 仰角の順で決定論的に優先）
_CAMERA_DIRECTIONS: tuple[tuple[float, float, float], ...] = (
    (0.7, 0.35, 0.7),
    (-0.7, 0.35, 0.7),
    (0.7, 0.35, -0.7),
    (-0.7, 0.35, -0.7),
    (0.0, 0.25, 1.0),
    (0.0, 0.25, -1.0),
    (1.0, 0.25, 0.0),
    (-1.0, 0.25, 0.0),
    (0.7, -0.25, 0.7),
    (-0.7, -0.25, 0.7),
    (0.7, -0.25, -0.7),
    (-0.7, -0.25, -0.7),
)


def _normalize3(dx: float, dy: float, dz: float) -> tuple[float, float, float]:
    length = math.sqrt(dx * dx + dy * dy + dz * dz)
    return (dx / length, dy / length, dz / length)


def _count_ray_occluders(
    origin: tuple[float, float, float],
    direction: tuple[float, float, float],
    distance: float,
    violation_bounds: AABB,
    occupied_positions: set[Vec3],
) -> int:
    """注視点からカメラ位置へ向かうレイ上で違反領域外にある遮蔽セル数を数える。"""
    visited: set[Vec3] = set()
    ox, oy, oz = origin
    dx, dy, dz = direction
    steps = max(4, int(math.ceil(distance * 2.0)))
    for step in range(1, steps + 1):
        t = distance * (step / steps)
        cell = Vec3(
            math.floor(ox + dx * t),
            math.floor(oy + dy * t),
            math.floor(oz + dz * t),
        )
        if violation_bounds.contains(cell):
            continue
        if cell in occupied_positions:
            visited.add(cell)
    return len(visited)


def suggest_camera_for_violation(
    violation_bounds: AABB,
    occupied_positions: set[Vec3],
    volume_bounds: AABB | None = None,
) -> SuggestedCamera:
    """違反 AABB に対し、周囲の遮蔽方向を避けた ``SuggestedCamera`` と必要時 ``clip_box`` を生成する。"""
    tx = (violation_bounds.min.x + violation_bounds.max.x + 1) / 2.0
    ty = (violation_bounds.min.y + violation_bounds.max.y + 1) / 2.0
    tz = (violation_bounds.min.z + violation_bounds.max.z + 1) / 2.0
    target = (round(tx, 3), round(ty, 3), round(tz, 3))

    span = max(violation_bounds.size.x, violation_bounds.size.y, violation_bounds.size.z)
    distance = max(5.5, span * 2.0 + 3.5)

    best_dir = _normalize3(*_CAMERA_DIRECTIONS[0])
    best_occluders: int | None = None
    for raw_dir in _CAMERA_DIRECTIONS:
        unit = _normalize3(*raw_dir)
        occ = _count_ray_occluders(target, unit, distance, violation_bounds, occupied_positions)
        if best_occluders is None or occ < best_occluders:
            best_occluders = occ
            best_dir = unit
            if occ == 0:
                break

    position = (
        round(tx + best_dir[0] * distance, 3),
        round(ty + best_dir[1] * distance, 3),
        round(tz + best_dir[2] * distance, 3),
    )

    clip_box: AABB | None = None
    if best_occluders is not None and best_occluders > 0:
        pad = Vec3(2, 2, 2)
        c_min = violation_bounds.min - pad
        c_max = violation_bounds.max + pad
        if volume_bounds is not None:
            c_min = Vec3.max(c_min, volume_bounds.min)
            c_max = Vec3.min(c_max, volume_bounds.max)
        clip_box = AABB(c_min, c_max)

    return SuggestedCamera(target=target, position=position, clip_box=clip_box)


class VerificationEngine:
    """M1前半（Track B1）統合幾何・連結・外皮・クリアランス検証エンジン。"""

    def __init__(
        self,
        *,
        min_contact_pixels: int = DEFAULT_CONTACT_PIXEL_THRESHOLD,
        minecraft_version: str = DEFAULT_MINECRAFT_VERSION,
        shape_resolver: ShapeResolver | None = None,
    ) -> None:
        self._min_contact_pixels = min_contact_pixels
        self._minecraft_version = minecraft_version
        self._shape_resolver = shape_resolver

    def verify(
        self,
        volume: Volume,
        *,
        build_id: str,
        revision: int,
        ground_y: int | None = None,
        clearances: Sequence[ClearanceInput] = (),
        physical_shapes: Mapping[str, BlockPhysicalShape] | None = None,
        normalized_ir: NormalizedIR | None = None,
        stage: str | None = None,
    ) -> ViolationReport:
        """全検証を実行し、決定論的バッジ ``V1..`` と自動 ``SuggestedCamera`` 付きレポートを返す。"""
        shape_cache = VisualShapeCache(self._shape_resolver)
        cells = extract_non_air_cells(volume, shape_cache)
        states, _shapes = cells

        contact_analysis = analyze_contacts(
            volume,
            ground_y=ground_y,
            min_contact_pixels=self._min_contact_pixels,
            shape_cache=shape_cache,
            cells=cells,
        )
        connectivity_analysis = analyze_connectivity(
            volume,
            ground_y=ground_y,
            min_contact_pixels=self._min_contact_pixels,
            shape_cache=shape_cache,
            contact_analysis=contact_analysis,
        )

        raw_violations: list[ViolationItem] = []
        raw_violations.extend(
            detect_ungrounded_components(
                volume,
                ground_y=ground_y,
                min_contact_pixels=self._min_contact_pixels,
                shape_cache=shape_cache,
                contact_analysis=contact_analysis,
                connectivity_analysis=connectivity_analysis,
                suppress_pseudo_floating_only=True,
            )
        )
        raw_violations.extend(
            detect_edge_or_point_only_contacts(
                volume,
                ground_y=ground_y,
                min_contact_pixels=self._min_contact_pixels,
                shape_cache=shape_cache,
                contact_analysis=contact_analysis,
            )
        )
        raw_violations.extend(
            detect_envelope_pinholes(
                volume,
                shape_cache=shape_cache,
                cells=cells,
                normalized_ir=normalized_ir,
                stage=stage,
            )
        )
        raw_violations.extend(
            detect_clearance_intrusions(
                volume,
                clearances,
                physical_shapes=physical_shapes,
            )
        )

        raw_violations.sort(
            key=lambda item: (
                _CODE_ORDER.get(item.code, 99),
                item.bounds.min.y,
                item.bounds.min.z,
                item.bounds.min.x,
                item.source_id is None,
                item.source_id or "",
            )
        )

        occupied_positions = set(states.keys())
        volume_bounds = AABB.from_points(occupied_positions) if occupied_positions else None

        final_violations: list[ViolationItem] = []
        for idx, item in enumerate(raw_violations, start=1):
            camera = suggest_camera_for_violation(
                item.bounds,
                occupied_positions,
                volume_bounds=volume_bounds,
            )
            final_violations.append(
                ViolationItem(
                    violation_id=f"v{idx}_{item.code.lower()}",
                    badge=f"V{idx}",
                    code=item.code,
                    severity=item.severity,
                    source_id=item.source_id,
                    bounds=item.bounds,
                    cells=item.cells,
                    message=item.message,
                    suggested_camera=camera,
                )
            )

        return ViolationReport(
            build_id=build_id,
            revision=revision,
            violations=tuple(final_violations),
            minecraft_version=self._minecraft_version,
        )
