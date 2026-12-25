"""WF-23: 街区検証モジュール（棟間非干渉・セットバック・道路クリアランス・通行到達性・接地/生存統合）。

``DistrictCompileResult`` に対し以下を一括検証し、決定論的バッジ ``V1..`` と
``SuggestedCamera`` を付与した ``ViolationReport`` を返す:

- 棟間重複・軒先干渉（``BUILDING_OVERLAP``）
- 最小セットバック違反（``SETBACK_VIOLATION``）
- 道路/広場クリアランス侵入（``STREET_CLEARANCE_INTRUSION``）
- 街区道路起点から全棟 ``entryAnchor`` および各棟上階ターゲットへの到達性
  （``DISTRICT_ENTRY_UNREACHABLE``、``verify_traversal(..., allow_vertical_movement=...)`` 経由）
- 全棟・道路の接地・面接触・擬似浮遊・開口クリアランス・禁止ブロック・バニラ生存検証との統合
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING

from worldforge.blockdata.index import representative_block_index
from worldforge.blockdata.physical import get_default_physical_shape_registry
from worldforge.contracts.types import (
    BlockPhysicalShape,
    ViolationItem,
    ViolationReport,
)
from worldforge.ir.district import CompiledDistrictBuilding, DistrictCompileResult
from worldforge.ir.palette_resolver import validate_layer_group_mixing
from worldforge.model.vec import AABB, Vec3
from worldforge.storage._export_utils import DEFAULT_MINECRAFT_VERSION
from worldforge.verify.clearance import detect_clearance_intrusions
from worldforge.verify.connectivity import detect_ungrounded_components
from worldforge.verify.contact import (
    DEFAULT_CONTACT_PIXEL_THRESHOLD,
    VisualShapeCache,
    analyze_contacts,
    detect_edge_or_point_only_contacts,
    extract_non_air_cells,
)
from worldforge.verify.engine import (
    _default_visual_shape_resolver,
    suggest_camera_for_violation,
)
from worldforge.verify.semantic import (
    detect_forbidden_blocks,
    detect_vanilla_survival_violations,
)
from worldforge.verify.traversal import verify_traversal

if TYPE_CHECKING:
    from worldforge.ir.site_fusion import SiteFusionResult

_DISTRICT_CODE_ORDER: dict[str, int] = {
    "BUILDING_OVERLAP": 0,
    "SETBACK_VIOLATION": 1,
    "STREET_CLEARANCE_INTRUSION": 2,
    "DISTRICT_ENTRY_UNREACHABLE": 3,
    "UNGROUNDED_COMPONENT": 4,
    "EDGE_OR_POINT_ONLY_CONTACT": 5,
    "CLEARANCE_INTRUSION": 6,
    "FORBIDDEN_BLOCK_POLICY": 7,
    "VANILLA_SURVIVAL_VIOLATION": 8,
}


def _palette_error(building: CompiledDistrictBuilding, code: str, message: str) -> ViolationItem:
    return ViolationItem(
        violation_id=f"{building.plot_id}_{code}", badge="V", code=code, severity="error",
        source_id=building.source_id_prefix, bounds=building.envelope_bounds,
        cells=(building.entry_anchor,), message=f"区画 {building.plot_id}: {message}",
    )


def detect_district_hierarchy(buildings: tuple[CompiledDistrictBuilding, ...]) -> list[ViolationItem]:
    """主棟・背景棟の密度、規模、基礎と屋根の共通軸を確認する。"""
    errors = []
    ranked = [b for b in buildings if b.hierarchy_role != "standard"]
    largest_background = max(
        (len(b.occupied_cells) for b in ranked if b.hierarchy_role == "background"), default=0,
    )
    for b in ranked:
        low, high = (0.75, 0.90) if b.hierarchy_role == "landmark" else (0.25, 0.45)
        if b.decoration_density is None or not low <= b.decoration_density <= high:
            errors.append(_palette_error(b, "DISTRICT_HIERARCHY", "装飾密度が階層の範囲外です"))
        if any(
            b.applied_roles.get(k) != ranked[0].applied_roles.get(k)
            for k in ("foundation", "roof", "roof_stairs")
        ):
            errors.append(_palette_error(b, "DISTRICT_PALETTE_AXIS", "基礎または屋根が街区の共通材から外れています"))
        if b.hierarchy_role == "landmark" and len(b.occupied_cells) <= largest_background:
            errors.append(_palette_error(b, "DISTRICT_HIERARCHY", "主棟の占有規模が背景棟以下です"))
    return errors


def detect_environment_disharmony(result: SiteFusionResult) -> list[ViolationItem]:
    """現地石材、外壁と屋根の明度差、設計層と施工後の各混色層を検査する。"""
    env = result.environment
    harmony = result.harmonized_palette
    if env is None or harmony is None:
        return []
    errors = []
    index = representative_block_index()
    first = result.buildings[0].building
    masonry = env.local_masonry
    if result.road_palette["road_curb"] != masonry or any(
        (state := result.volume.get(p)) is None or state.id != masonry
        for seg in result.road_network.segments for p in seg.curb_cells
    ):
        errors.append(_palette_error(first, "TERRAIN_PALETTE_MISMATCH", "道路縁石と現地の岩種が一致しません"))

    resolved = harmony.resolved
    for slot in (resolved.foundation, resolved.wall, resolved.floor, resolved.roof):
        if not validate_layer_group_mixing(slot.all_layer_blocks, index).compatible:
            errors.append(_palette_error(first, "DISTRICT_LAYER_MIXING", f"{slot.slot} に混色不可の材質があります"))

    for rec in result.buildings:
        b = rec.building
        roles = b.applied_roles
        wall = index.get(roles["wall"])
        roof = index.get(roles["roof_stairs"])
        wall_lab = wall.face_oklab.get("side") if wall else None
        roof_lab = roof.face_oklab.get("side") if roof else None
        if (
            roles["foundation"] != masonry or not wall_lab or not roof_lab
            or not 0.10 <= abs(wall_lab[0] - roof_lab[0]) <= 0.60
        ):
            errors.append(_palette_error(b, "TERRAIN_PALETTE_MISMATCH", "基礎の岩種または外壁と屋根の明度差が不適切です"))

        layers = {name: {roles[name]} for name in ("foundation", "wall", "floor", "roof")}
        for pos in b.occupied_cells:
            attrs = rec.building_volume.attributes(pos)
            role = attrs.role
            state = result.volume.get(pos)
            if state is None:
                continue
            # 平棟の屋根面 (ridge_flat) も roof_ridge_beam を使うため、実際の梁だけを除く。
            if attrs.element in ("ridge_beam", "dormer_ridge") or (
                role == "roof" and state.id == roles.get("roof_ridge_beam")
                and (rec.building_volume.source_id_at(pos) or "").endswith(".ridge")
            ):
                continue
            if role and (role.startswith("roof_") or role == "bargeboard"):
                role = "roof"
            elif role == "gable_wall":
                role = "wall"
            if role in layers:
                material = index.get(state.id)
                layers[role].add(material.family_variants.get("full", state.id) if material else state.id)
        for role, blocks in layers.items():
            if not validate_layer_group_mixing(sorted(blocks), index).compatible:
                errors.append(_palette_error(b, "DISTRICT_LAYER_MIXING", f"{role} の混色が不適合です: {sorted(blocks)}"))
    return errors


def _aabb_intersects_3d(a: AABB, b: AABB) -> bool:
    return (
        a.min.x <= b.max.x
        and b.min.x <= a.max.x
        and a.min.y <= b.max.y
        and b.min.y <= a.max.y
        and a.min.z <= b.max.z
        and b.min.z <= a.max.z
    )


def _horizontal_gap_xz(a: AABB, b: AABB) -> int:
    """2 つの 3D AABB の水平 (XZ) チェビシェフ空きセル数（0 = 隣接または重複）を返す。"""
    if a.max.x < b.min.x:
        gap_x = b.min.x - a.max.x - 1
    elif b.max.x < a.min.x:
        gap_x = a.min.x - b.max.x - 1
    else:
        gap_x = 0

    if a.max.z < b.min.z:
        gap_z = b.min.z - a.max.z - 1
    elif b.max.z < a.min.z:
        gap_z = a.min.z - b.max.z - 1
    else:
        gap_z = 0

    return max(gap_x, gap_z)


def detect_building_overlap_and_setback(
    buildings: tuple[CompiledDistrictBuilding, ...],
    *,
    min_setback: int = 2,
) -> list[ViolationItem]:
    """棟間重複・軒先干渉 (``BUILDING_OVERLAP``) と最小セットバック違反 (``SETBACK_VIOLATION``) を検出する。"""
    violations: list[ViolationItem] = []
    overlap_idx = 0
    setback_idx = 0

    for i in range(len(buildings)):
        a = buildings[i]
        for j in range(i + 1, len(buildings)):
            b = buildings[j]
            shared_cells = (
                a.occupied_cells & b.occupied_cells
                if _aabb_intersects_3d(a.envelope_bounds, b.envelope_bounds) else ()
            )
            if shared_cells:
                overlap_idx += 1
                ordered_cells = tuple(sorted(shared_cells, key=lambda p: (p.y, p.z, p.x)))
                bounds = AABB.from_points(ordered_cells)
                assert bounds is not None
                detail = f"重複セル {len(ordered_cells)} 個"
                violations.append(
                    ViolationItem(
                        violation_id=f"building_overlap_{overlap_idx}",
                        badge=f"V{overlap_idx}",
                        code="BUILDING_OVERLAP",
                        severity="error",
                        source_id=a.source_id_prefix,
                        bounds=bounds,
                        cells=ordered_cells,
                        message=(
                            f"区画 {a.plot_id!r} ({a.building_id}) と区画 {b.plot_id!r} ({b.building_id}) が"
                            f"重複または軒先干渉しています（{detail}）。"
                        ),
                    )
                )
                continue

            gap_xz = _horizontal_gap_xz(a.envelope_bounds, b.envelope_bounds)
            if gap_xz >= min_setback:
                continue
            columns_a = {(p.x, p.z): p for p in a.occupied_cells}
            columns_b = {(p.x, p.z): p for p in b.occupied_cells}
            gap_xz, first, second = min(
                ((max(0, abs(x - u) - 1, abs(z - w) - 1), pa, pb)
                 for (x, z), pa in columns_a.items() for (u, w), pb in columns_b.items()),
                key=lambda pair: pair[0],
            )
            if gap_xz < min_setback:
                setback_idx += 1
                union_bounds = AABB(
                    Vec3(
                        min(a.envelope_bounds.min.x, b.envelope_bounds.min.x),
                        min(a.envelope_bounds.min.y, b.envelope_bounds.min.y),
                        min(a.envelope_bounds.min.z, b.envelope_bounds.min.z),
                    ),
                    Vec3(
                        max(a.envelope_bounds.max.x, b.envelope_bounds.max.x),
                        max(a.envelope_bounds.max.y, b.envelope_bounds.max.y),
                        max(a.envelope_bounds.max.z, b.envelope_bounds.max.z),
                    ),
                )
                violations.append(
                    ViolationItem(
                        violation_id=f"setback_violation_{setback_idx}",
                        badge=f"V{setback_idx}",
                        code="SETBACK_VIOLATION",
                        severity="error",
                        source_id=b.source_id_prefix,
                        bounds=union_bounds,
                        cells=(first, second),
                        message=(
                            f"区画 {a.plot_id!r} ({a.building_id}) と区画 {b.plot_id!r} ({b.building_id}) の"
                            f"水平セットバックが {gap_xz} マスで最小基準 {min_setback} マス未満です。"
                        ),
                    )
                )

    return violations


def detect_street_clearance_intrusions(
    result: DistrictCompileResult,
    *,
    physical_shapes: Mapping[str, BlockPhysicalShape] | None = None,
) -> list[ViolationItem]:
    """道路・広場の通行クリアランス予約箱への侵入を ``STREET_CLEARANCE_INTRUSION`` として検出する。"""
    if not result.street_clearances:
        return []
    raw = detect_clearance_intrusions(
        result.volume,
        [(c.owner_id, c.kind, c.bounds) for c in result.street_clearances],
        physical_shapes=physical_shapes,
    )
    return [
        ViolationItem(
            violation_id=f"street_clearance_intrusion_{idx}",
            badge=f"V{idx}",
            code="STREET_CLEARANCE_INTRUSION",
            severity="error",
            source_id=item.source_id,
            bounds=item.bounds,
            cells=item.cells,
            message=f"道路/広場通行クリアランス侵入: {item.message}",
        )
        for idx, item in enumerate(raw, start=1)
    ]


def detect_district_entry_unreachable(
    result: DistrictCompileResult,
    *,
    physical_shapes: Mapping[str, BlockPhysicalShape] | None = None,
    allow_vertical_movement: bool = True,
) -> list[ViolationItem]:
    """街区道路起点から全棟の ``entryAnchor`` および各棟上階ターゲットへの到達性を検証する。"""
    target_owner: dict[Vec3, tuple[CompiledDistrictBuilding, str]] = {}
    ordered_targets: list[Vec3] = []
    for b in result.buildings:
        for tgt in b.all_targets:
            if tgt not in target_owner:
                role = "entryAnchor" if tgt == b.entry_anchor else "上階/室内ターゲット"
                target_owner[tgt] = (b, role)
                ordered_targets.append(tgt)

    if not ordered_targets:
        return []

    raw = verify_traversal(
        result.volume,
        entry_anchor=result.road_origin,
        targets=ordered_targets,
        physical_shapes=physical_shapes,
        allow_vertical_movement=allow_vertical_movement,
    )
    violations: list[ViolationItem] = []
    for idx, item in enumerate(raw, start=1):
        tgt = item.cells[0]
        owner_info = target_owner.get(tgt)
        if owner_info is not None:
            b, role = owner_info
            sid = item.source_id or b.source_id_prefix
            msg = (
                f"街区道路起点 {result.road_origin} から区画 {b.plot_id!r} ({b.building_id}) の"
                f" {role} {tgt} へ通行到達できません。"
            )
        else:
            sid = item.source_id
            msg = f"街区道路起点 {result.road_origin} から目標座標 {tgt} へ通行到達できません。"
        violations.append(
            ViolationItem(
                violation_id=f"district_entry_unreachable_{idx}",
                badge=f"V{idx}",
                code="DISTRICT_ENTRY_UNREACHABLE",
                severity="error",
                source_id=sid,
                bounds=item.bounds,
                cells=item.cells,
                message=msg,
            )
        )
    return violations


def verify_district(
    result: DistrictCompileResult,
    *,
    min_setback: int = 2,
    allow_vertical_movement: bool = True,
    physical_shapes: Mapping[str, BlockPhysicalShape] | None = None,
    min_contact_pixels: int = DEFAULT_CONTACT_PIXEL_THRESHOLD,
    revision: int = 1,
    minecraft_version: str = DEFAULT_MINECRAFT_VERSION,
) -> ViolationReport:
    """街区コンパイル結果 ``DistrictCompileResult`` を総合検証し ``ViolationReport`` を返す。"""
    if physical_shapes is None:
        physical_shapes = get_default_physical_shape_registry()

    shape_cache = VisualShapeCache(
        lambda state: _default_visual_shape_resolver(state, physical_shapes)
    )
    cells = extract_non_air_cells(result.volume, shape_cache)
    occupied_positions = set(cells[0].keys())

    raw_violations: list[ViolationItem] = []
    raw_violations.extend(detect_district_hierarchy(result.buildings))

    # 1. 棟間重複・軒先干渉 & 最小セットバック
    raw_violations.extend(
        detect_building_overlap_and_setback(result.buildings, min_setback=min_setback)
    )

    # 2. 道路/広場クリアランス侵入
    raw_violations.extend(
        detect_street_clearance_intrusions(result, physical_shapes=physical_shapes)
    )

    # 3. 街区道路起点 -> 全棟 entryAnchor ＆ 上階ターゲット通行到達性（M2 垂直移動対応）
    raw_violations.extend(
        detect_district_entry_unreachable(
            result,
            physical_shapes=physical_shapes,
            allow_vertical_movement=allow_vertical_movement,
        )
    )

    # 4. 全棟・道路の接地・面接触・擬似浮遊・開口クリアランス・禁止ブロック・バニラ生存検証
    raw_violations.extend(detect_forbidden_blocks(result.volume))

    contact_analysis = analyze_contacts(
        result.volume,
        ground_y=result.ground_y,
        min_contact_pixels=min_contact_pixels,
        shape_cache=shape_cache,
        cells=cells,
    )
    raw_violations.extend(
        detect_ungrounded_components(
            result.volume,
            ground_y=result.ground_y,
            min_contact_pixels=min_contact_pixels,
            shape_cache=shape_cache,
            contact_analysis=contact_analysis,
            suppress_pseudo_floating_only=True,
        )
    )
    raw_violations.extend(
        detect_edge_or_point_only_contacts(
            result.volume,
            ground_y=result.ground_y,
            min_contact_pixels=min_contact_pixels,
            shape_cache=shape_cache,
            contact_analysis=contact_analysis,
        )
    )
    if result.building_clearances:
        raw_violations.extend(
            detect_clearance_intrusions(
                result.volume,
                [(c.owner_id, c.kind, c.bounds) for c in result.building_clearances],
                physical_shapes=physical_shapes,
            )
        )
    raw_violations.extend(
        detect_vanilla_survival_violations(
            result.volume,
            physical_shapes=physical_shapes,
        )
    )

    raw_violations.sort(
        key=lambda item: (
            _DISTRICT_CODE_ORDER.get(item.code, 99),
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
        build_id=f"district:{result.district_id}",
        revision=revision,
        violations=tuple(final_violations),
        minecraft_version=minecraft_version,
    )
