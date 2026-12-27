"""WorldForge 検証エンジン統合オーケストレータ (VerificationEngine)。

WF-14a（面接触・擬似浮遊・``csgraph`` 接地連結・二段外皮ピンホール・クリアランス）に加え、
WF-14b（Dijkstra 片持ち・柱直下支持・スウィープ通行性・Stage 0 ``contextPolicy``・
Stage 4 バニラ生存条件・累積 Stage 0〜4 ゲート）を統合実行し、決定論的な ``V1, V2, ...``
バッジ番号と自動 ``SuggestedCamera`` を付与した ``ViolationReport`` を返す。
"""

from __future__ import annotations

import math
from collections.abc import Collection, Mapping, Sequence
from typing import TYPE_CHECKING

import numpy as np

from worldforge.blockdata.geometry import (
    extract_visual_shape_from_elements,
    visual_shape_for_state,
)
from worldforge.blockdata.physical import get_default_physical_shape_registry, physical_shape_for_state
from worldforge.contracts.types import (
    BlockPhysicalShape,
    BlockVisualShape,
    SuggestedCamera,
    ViolationItem,
    ViolationReport,
)
from worldforge.ir.schema import STAGE_INDEX, NormalizedIR
from worldforge.model.block import BlockState
from worldforge.model.errors import WorldForgeError
from worldforge.model.vec import AABB, Vec3
from worldforge.storage._export_utils import DEFAULT_MINECRAFT_VERSION
from worldforge.storage.volume import Volume
from worldforge.verify.cantilever import (
    analyze_cantilever,
    detect_cantilever_and_column_violations,
)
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
from worldforge.verify.semantic import (
    detect_forbidden_blocks,
    detect_vanilla_survival_violations,
)
from worldforge.verify.traversal import detect_traversal_unreachable

if TYPE_CHECKING:
    from worldforge.ir.grading import GradingResult, SurfaceHeightmap

_CODE_ORDER: dict[str, int] = {
    "UNGROUNDED_FOUNDATION": 0,
    "ARTIFICIAL_CLIFF_SEAM": 1,
    "RETAINING_WALL_GAP": 2,
    "STILT_PIER_UNGROUNDED": 3,
    "UNGROUNDED_COMPONENT": 4,
    "EDGE_OR_POINT_ONLY_CONTACT": 5,
    "ENVELOPE_GAP": 6,
    "CLEARANCE_INTRUSION": 7,
    "FORBIDDEN_BLOCK_POLICY": 8,
    "UNSUPPORTED_COLUMN": 9,
    "CANTILEVER_OVERLIMIT": 10,
    "TRAVERSAL_UNREACHABLE": 11,
    "VANILLA_SURVIVAL_VIOLATION": 12,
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


def _default_visual_shape_resolver(
    state: BlockState,
    physical_shapes: Mapping[str, BlockPhysicalShape],
    *,
    version: str = DEFAULT_MINECRAFT_VERSION,
) -> BlockVisualShape:
    """代表 VisualShape 未登録ブロック（禁止ブロック等）を PhysicalShape 由来でフォールバック解決する。"""
    try:
        return visual_shape_for_state(state, version=version)
    except WorldForgeError:
        phys = physical_shape_for_state(state, runtime_shapes=physical_shapes, version=version)
        boxes = [
            (
                float(min(16, x0)),
                float(min(16, y0)),
                float(min(16, z0)),
                float(min(16, x1)),
                float(min(16, y1)),
                float(min(16, z1)),
            )
            for x0, y0, z0, x1, y1, z1 in phys.collision_boxes24
            if min(16, x1) > min(16, x0)
            and min(16, y1) > min(16, y0)
            and min(16, z1) > min(16, z0)
        ]
        if not boxes:
            boxes = [(0.0, 0.0, 0.0, 16.0, 16.0, 16.0)]
        elements = [{"from": [b[0], b[1], b[2]], "to": [b[3], b[4], b[5]]} for b in boxes]
        return extract_visual_shape_from_elements(state.to_string(), elements)


class VerificationEngine:
    """M1 完成仕様（Track B1）統合幾何・連結・外皮・片持ち・通行・意味/生存・累積 Stage ゲート検証エンジン。"""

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
        structural_source_ids: Collection[str] | None = None,
        column_source_ids: Collection[str] | None = None,
        cantilever_limits: Mapping[str, float] | None = None,
        entry_anchor: Vec3 | None = None,
        traversal_targets: Sequence[Vec3] | None = None,
        exclude_tags: Collection[str] | None = None,
        allow_vertical_movement: bool = False,
        grading_result: GradingResult | None = None,
        natural_heightmap: np.ndarray | SurfaceHeightmap | None = None,
        grading_building_volume: Volume | None = None,
        grading_max_natural_step: int = 2,
    ) -> ViolationReport:
        """累積 Stage 0〜4 ゲートまたは全検証を実行し、決定論的バッジ ``V1..`` 付きレポートを返す。

        ``grading_result`` と ``natural_heightmap`` を指定すると Stage 0 造成ゲート
        （WF-31 ``verify_grading``）が有効化され、Stage 0〜4 のすべての累積検証で実行される。
        未指定時は M1/M2 平坦仮想地盤モードと 100% 後方互換で動作する。
        """
        if stage is not None and stage not in STAGE_INDEX:
            raise WorldForgeError(f"未対応の stage です: {stage!r}")

        if ground_y is None and normalized_ir is not None and any(
            building.envelope == "none" for building in normalized_ir.buildings
        ):
            ground_y = min(building.base_y for building in normalized_ir.buildings)

        if physical_shapes is None:
            physical_shapes = get_default_physical_shape_registry(version=self._minecraft_version)
        stage_idx: int | None = STAGE_INDEX[stage] if stage is not None else None
        run_stage0 = stage_idx is None or stage_idx >= 0
        run_stage1 = stage_idx is None or stage_idx >= 1
        run_stage2 = stage_idx is None or stage_idx >= 2
        run_stage3 = stage_idx is None or stage_idx >= 3
        run_stage4 = stage_idx is None or stage_idx >= 4

        shape_cache = VisualShapeCache(
            self._shape_resolver
            or (
                lambda state: _default_visual_shape_resolver(
                    state, physical_shapes, version=self._minecraft_version
                )
            )
        )
        occupied_positions: set[Vec3]
        cells: tuple[dict[Vec3, BlockState], dict[Vec3, BlockVisualShape]] | None = None
        if run_stage1:
            cells = extract_non_air_cells(volume, shape_cache)
            occupied_positions = set(cells[0].keys())
        else:
            occupied_positions = {pos for pos, st in volume if st.id.partition(":")[2] not in ("air", "cave_air", "void_air")}

        raw_violations: list[ViolationItem] = []

        # Stage 0: contextPolicy 検証 + 任意で WF-31 造成ゲート
        if run_stage0:
            raw_violations.extend(
                detect_forbidden_blocks(
                    volume,
                    exclude_tags=exclude_tags,
                    normalized_ir=normalized_ir,
                )
            )
            if grading_result is not None:
                if natural_heightmap is None:
                    raise WorldForgeError(
                        "grading_result を指定する場合は natural_heightmap も指定してください"
                    )
                from worldforge.verify.grading_verify import verify_grading

                effective_building_vol = (
                    grading_building_volume
                    if grading_building_volume is not None
                    else (None if volume is grading_result.volume else volume)
                )
                grading_report = verify_grading(
                    grading_result,
                    natural_heightmap=natural_heightmap,
                    building_volume=effective_building_vol,
                    max_natural_step=grading_max_natural_step,
                    physical_shapes=physical_shapes,
                    build_id=build_id,
                    revision=revision,
                    minecraft_version=self._minecraft_version,
                )
                raw_violations.extend(grading_report.violations)

        # Stage 1+: 面接触・擬似浮遊・接地連結性・柱直下支持 (Stage 2+ で片持ち上限も累積実行)
        if run_stage1:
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
            cantilever_analysis = analyze_cantilever(
                volume,
                ground_y=ground_y,
                min_contact_pixels=self._min_contact_pixels,
                shape_cache=shape_cache,
                contact_analysis=contact_analysis,
                normalized_ir=normalized_ir,
                structural_source_ids=structural_source_ids,
                column_source_ids=column_source_ids,
                role_limits=cantilever_limits,
            )
            raw_violations.extend(
                detect_cantilever_and_column_violations(
                    volume,
                    cantilever_analysis=cantilever_analysis,
                    check_cantilever=run_stage2,
                    check_columns=True,
                )
            )

        # Stage 2+: 二段外皮ピンホール検査
        if run_stage2:
            raw_violations.extend(
                detect_envelope_pinholes(
                    volume,
                    shape_cache=shape_cache,
                    cells=cells,
                    normalized_ir=normalized_ir,
                    stage=stage,
                    clearances=clearances,
                )
            )

        # Stage 3+: クリアランス侵入検査
        if run_stage3:
            raw_violations.extend(
                detect_clearance_intrusions(
                    volume,
                    clearances,
                    physical_shapes=physical_shapes,
                )
            )

        # Stage 2 では予定玄関だけを仮開口し、他の障害物は累積検査する。
        if run_stage1 and (normalized_ir is not None or entry_anchor is not None or traversal_targets is not None):
            raw_violations.extend(
                detect_traversal_unreachable(
                    volume,
                    entry_anchor=entry_anchor,
                    targets=traversal_targets,
                    planned_entry=stage == "envelope_roof",
                    physical_shapes=physical_shapes,
                    normalized_ir=normalized_ir,
                    allow_vertical_movement=allow_vertical_movement,
                )
            )

        # Stage 4: バニラ生存条件検査
        if run_stage4:
            raw_violations.extend(
                detect_vanilla_survival_violations(
                    volume,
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
