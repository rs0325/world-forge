"""WorldForge IR コンパイラと不変 sourceId 保持の部分パッチ API（patch_part）。"""

from __future__ import annotations

import copy
from collections.abc import Mapping
from typing import Any

from worldforge.ir.normalizer import (
    CARDINAL_HOSTS,
    HORIZONTAL_HOSTS,
    horizontal_host_span,
    make_horizontal_frame,
    make_wall_frame,
    normalize_authoring_ir,
    wall_host_span,
)
from worldforge.ir.parts import compile_part, resolve_role_block
from worldforge.ir.roof import compile_gable_roof, compile_roof_parts
from worldforge.ir.schema import (
    STAGE_INDEX,
    STAGES,
    ClearanceReservation,
    CompileNotice,
    CompileResult,
    NormalizedBuilding,
    NormalizedIR,
    NormalizedPart,
    NormalizedRoof,
    NormalizedStory,
    load_parts_catalog,
)
from worldforge.model.block import BlockState
from worldforge.model.errors import WorldForgeError
from worldforge.model.transform import DIRECTIONS
from worldforge.model.vec import Vec3
from worldforge.storage.volume import BlockVolume

_NON_CONNECTABLE_PREFIXES = (
    "minecraft:air",
    "minecraft:lantern",
    "minecraft:campfire",
    "minecraft:spruce_trapdoor",
    "minecraft:oak_trapdoor",
    "minecraft:oak_door",
)


def _should_stage_run(stage_name: str, target_stage: str) -> bool:
    return STAGE_INDEX[stage_name] <= STAGE_INDEX[target_stage]


def _build_structural_frame(volume: BlockVolume, building: NormalizedBuilding) -> None:
    """Stage 1: 基礎・各階床・四隅柱・各階桁梁を展開する。"""
    ox, oz = building.origin
    width, depth = building.size
    x_min, x_max = ox, ox + width - 1
    z_min, z_max = oz, oz + depth - 1

    foundation_block = resolve_role_block(building.roles, "foundation", "minecraft:stone_bricks")
    pillar_block = resolve_role_block(building.roles, "pillar", "minecraft:oak_log", axis="y")
    beam_x = resolve_role_block(building.roles, "beam", "minecraft:oak_log", axis="x")
    beam_z = resolve_role_block(building.roles, "beam", "minecraft:oak_log", axis="z")

    # 1. 石基礎（外周）
    sid_foundation = f"{building.source_id}.foundation"
    for x in range(x_min, x_max + 1):
        for z in range(z_min, z_max + 1):
            if x in (x_min, x_max) or z in (z_min, z_max):
                volume.set(Vec3(x, building.base_y, z), foundation_block, source_id=sid_foundation)

    # 2. 各階の床・柱・梁
    corners = ((x_min, z_min), (x_max, z_min), (x_min, z_max), (x_max, z_max))
    for story in building.stories:
        floor_block = resolve_role_block(story.roles, "floor", "minecraft:oak_planks")
        sid_floor = f"{story.source_id}.floor"
        sid_pillars = f"{story.source_id}.frame.pillars"
        sid_beams = f"{story.source_id}.frame.beams"

        for x in range(x_min + 1, x_max):
            for z in range(z_min + 1, z_max):
                volume.set(Vec3(x, story.base_y, z), floor_block, source_id=sid_floor)

        top_beam_y = story.base_y + story.height
        for cx, cz in corners:
            for y in range(story.base_y + 1, top_beam_y + 1):
                volume.set(Vec3(cx, y, cz), pillar_block, source_id=sid_pillars)

        for x in range(x_min + 1, x_max):
            volume.set(Vec3(x, top_beam_y, z_min), beam_x, source_id=sid_beams)
            volume.set(Vec3(x, top_beam_y, z_max), beam_x, source_id=sid_beams)
        for z in range(z_min + 1, z_max):
            volume.set(Vec3(x_min, top_beam_y, z), beam_z, source_id=sid_beams)
            volume.set(Vec3(x_max, top_beam_y, z), beam_z, source_id=sid_beams)


def _build_walls(volume: BlockVolume, building: NormalizedBuilding) -> None:
    """Stage 2: 各階の外壁（柱・梁の内側）を展開する。"""
    ox, oz = building.origin
    width, depth = building.size
    x_min, x_max = ox, ox + width - 1
    z_min, z_max = oz, oz + depth - 1

    for story in building.stories:
        wall_block = resolve_role_block(story.roles, "wall", "minecraft:oak_planks")
        y_lo = story.base_y + 1
        y_hi = story.base_y + story.height - 1
        for y in range(y_lo, y_hi + 1):
            for x in range(x_min + 1, x_max):
                volume.set(Vec3(x, y, z_max), wall_block, source_id=f"{story.source_id}.walls.south")
                volume.set(Vec3(x, y, z_min), wall_block, source_id=f"{story.source_id}.walls.north")
            for z in range(z_min + 1, z_max):
                volume.set(Vec3(x_min, y, z), wall_block, source_id=f"{story.source_id}.walls.west")
                volume.set(Vec3(x_max, y, z), wall_block, source_id=f"{story.source_id}.walls.east")


def _compile_story_parts(
    volume: BlockVolume,
    building: NormalizedBuilding,
    story: NormalizedStory,
    story_index: int,
    *,
    stage_filter: str,
    catalog: Mapping[str, Any],
) -> tuple[list[ClearanceReservation], list[CompileNotice]]:
    clearances: list[ClearanceReservation] = []
    notices: list[CompileNotice] = []
    is_top_story = story_index == len(building.stories) - 1
    wall_height = max(1, story.height - 1)

    for part in story.parts:
        if part.stage != stage_filter:
            continue
        if part.host in CARDINAL_HOSTS:
            frame = make_wall_frame(part.host, building.origin, building.size, story.base_y + 1)
            span = wall_host_span(part.host, building.size, wall_height)
            default_v = wall_height - 1 if part.structural else 0
            c, n = compile_part(volume, part, frame, span, catalog, default_v=default_v)
            clearances.extend(c)
            notices.extend(n)
        elif part.host in HORIZONTAL_HOSTS:
            surface_y = story.base_y + 1 if part.host == "floor" else story.base_y + story.height - 1
            frame = make_horizontal_frame(
                part.host, building.facing, building.origin, building.size, surface_y
            )
            span = horizontal_host_span(building.facing, building.size)
            c, n = compile_part(
                volume,
                part,
                frame,
                span,
                catalog,
                default_v=span[1] // 2,
                snap_ceiling_support=(part.host == "ceiling" and is_top_story and building.roof is not None),
            )
            clearances.extend(c)
            notices.extend(n)

    return clearances, notices


def _is_pane_connectable(state: BlockState | None) -> bool:
    if state is None:
        return False
    if state.id in _NON_CONNECTABLE_PREFIXES:
        return False
    if state.id.endswith("_trapdoor") or state.id.endswith("_door") or state.id.endswith("_slab"):
        return False
    return True


def _apply_auto_connections(volume: BlockVolume) -> None:
    """最小限の接続状態補完（ガラス板の4方位接続、扉上下ペア整合）。"""
    updates: list[tuple[Vec3, BlockState, str | None]] = []

    for pos, state in volume:
        sid = volume.source_id_at(pos)
        if state.id.endswith("_pane") or state.id == "minecraft:iron_bars":
            props = dict(state.properties)
            for direction in ("north", "south", "east", "west"):
                neighbor = volume.get(pos + DIRECTIONS[direction])
                props[direction] = "true" if _is_pane_connectable(neighbor) else "false"
            updated = BlockState(state.id, tuple(sorted(props.items())))
            if updated != state:
                updates.append((pos, updated, sid))
        elif state.id.endswith("_door") and state.get("half") == "lower":
            upper_pos = pos + Vec3(0, 1, 0)
            upper = volume.get(upper_pos)
            if upper is not None and upper.id == state.id:
                expected_upper = state.with_property("half", "upper")
                if upper != expected_upper:
                    updates.append((upper_pos, expected_upper, volume.source_id_at(upper_pos)))

    for pos, state, sid in updates:
        volume.set(pos, state, source_id=sid)


def compile_authoring_ir(
    ir_dict: Mapping[str, Any] | NormalizedIR,
    *,
    state_store: Any | None = None,
    target_stage: str | None = None,
    catalog: Mapping[str, Any] | None = None,
    existing_ir: NormalizedIR | Mapping[str, Any] | None = None,
) -> CompileResult:
    """Authoring IR または正規化 IR をコンパイルし、不変 sourceId 付き BlockVolume 等を返す。"""
    resolved_stage = target_stage if target_stage is not None else STAGES[-1]
    if resolved_stage not in STAGE_INDEX:
        raise WorldForgeError(f"未対応の target_stage です: {resolved_stage!r}")

    resolved_catalog = catalog if catalog is not None else load_parts_catalog()
    normalized = normalize_authoring_ir(
        ir_dict,
        state_store=state_store,
        catalog=resolved_catalog,
        existing_ir=existing_ir,
    )

    volume = BlockVolume()
    clearances: list[ClearanceReservation] = []
    notices: list[CompileNotice] = []

    for building in normalized.buildings:
        if _should_stage_run("structural_frame", resolved_stage):
            _build_structural_frame(volume, building)

        if _should_stage_run("envelope_roof", resolved_stage):
            _build_walls(volume, building)
            for idx, story in enumerate(building.stories):
                c, n = _compile_story_parts(
                    volume, building, story, idx,
                    stage_filter="envelope_roof",
                    catalog=resolved_catalog,
                )
                clearances.extend(c)
                notices.extend(n)
            c, n = compile_gable_roof(
                volume,
                building,
                resolved_catalog,
                stage_filter="envelope_roof",
            )
            clearances.extend(c)
            notices.extend(n)

        if _should_stage_run("openings_trims", resolved_stage):
            for idx, story in enumerate(building.stories):
                c, n = _compile_story_parts(
                    volume, building, story, idx,
                    stage_filter="openings_trims",
                    catalog=resolved_catalog,
                )
                clearances.extend(c)
                notices.extend(n)
            c, n = compile_roof_parts(
                volume,
                building,
                stage_filter="openings_trims",
                catalog=resolved_catalog,
            )
            clearances.extend(c)
            notices.extend(n)

        if _should_stage_run("props_weathering", resolved_stage):
            for idx, story in enumerate(building.stories):
                c, n = _compile_story_parts(
                    volume, building, story, idx,
                    stage_filter="props_weathering",
                    catalog=resolved_catalog,
                )
                clearances.extend(c)
                notices.extend(n)
            c, n = compile_roof_parts(
                volume,
                building,
                stage_filter="props_weathering",
                catalog=resolved_catalog,
            )
            clearances.extend(c)
            notices.extend(n)

    _apply_auto_connections(volume)

    primary_entry = normalized.buildings[0].entry_anchor if normalized.buildings else None
    return CompileResult(
        volume=volume,
        normalized_ir=normalized,
        clearances=tuple(clearances),
        notices=tuple(notices),
        entry_anchor=primary_entry,
        stage=resolved_stage,
    )


def _apply_part_patch(
    part: NormalizedPart,
    patch_fields: Mapping[str, Any],
    catalog: Mapping[str, Any],
) -> NormalizedPart:
    allowed = {"host", "type", "u", "v", "w", "size", "roles", "props"}
    extra = set(patch_fields) - allowed
    if extra:
        raise WorldForgeError(f"patch_part で変更できないフィールドが含まれています: {sorted(extra)}")

    new_type = str(patch_fields.get("type", part.part_type))
    parts_table = catalog.get("parts", {})
    spec = parts_table.get(new_type)
    if not isinstance(spec, Mapping):
        raise WorldForgeError(f"未知の建築部品タイプです: {new_type!r}")

    new_host = str(patch_fields.get("host", part.host))
    allowed_hosts = spec.get("allowedHosts", ())
    if allowed_hosts and new_host not in allowed_hosts:
        raise WorldForgeError(
            f"部品 {new_type!r} は host={new_host!r} に配置できません（許可: {list(allowed_hosts)}）"
        )

    new_size = part.size
    if "size" in patch_fields:
        raw_size = patch_fields["size"]
        if raw_size is None:
            new_size = None
        else:
            if len(raw_size) != 2 or int(raw_size[0]) < 1 or int(raw_size[1]) < 1:
                raise WorldForgeError(f"size は正整数2要素または None が必要です: {raw_size!r}")
            new_size = (int(raw_size[0]), int(raw_size[1]))

    new_roles = dict(part.roles)
    if "roles" in patch_fields and patch_fields["roles"] is not None:
        for k, v in patch_fields["roles"].items():
            val = str(v)
            new_roles[str(k)] = new_roles.get(val, val)

    new_props = dict(part.props)
    if "props" in patch_fields and patch_fields["props"] is not None:
        new_props.update(patch_fields["props"])

    return NormalizedPart(
        source_id=part.source_id,
        id=part.id,
        host=new_host,
        part_type=new_type,
        u=int(patch_fields["u"]) if "u" in patch_fields and patch_fields["u"] is not None else (
            None if "u" in patch_fields else part.u
        ),
        v=int(patch_fields["v"]) if "v" in patch_fields and patch_fields["v"] is not None else (
            None if "v" in patch_fields else part.v
        ),
        w=int(patch_fields.get("w", part.w)),
        size=new_size,
        roles=new_roles,
        props=new_props,
        structural=bool(spec.get("structural", False)),
        stage=str(spec.get("stage", "openings_trims")),
    )


def patch_part(
    normalized_ir: NormalizedIR | Mapping[str, Any],
    target_source_id: str,
    patch_fields: Mapping[str, Any] | None,
    *,
    catalog: Mapping[str, Any] | None = None,
) -> NormalizedIR:
    """指定した 1 部品だけを局所上書き（または削除）し、他の全 sourceId を不変に保つ。

    ``patch_fields`` に ``None`` または ``{"delete": True}`` を渡すと対象部品を削除する。
    """
    ir = normalized_ir if isinstance(normalized_ir, NormalizedIR) else NormalizedIR.from_dict(normalized_ir)
    resolved_catalog = catalog if catalog is not None else load_parts_catalog()
    is_delete = patch_fields is None or bool(patch_fields.get("delete") or patch_fields.get("deleted"))

    match_count = 0
    new_buildings: list[NormalizedBuilding] = []

    for building in ir.buildings:
        new_stories: list[NormalizedStory] = []
        for story in building.stories:
            new_parts: list[NormalizedPart] = []
            for part in story.parts:
                if part.source_id == target_source_id:
                    match_count += 1
                    if match_count > 1:
                        raise WorldForgeError(
                            f"パッチ対象の sourceId が重複して複数一致しました: {target_source_id!r}"
                        )
                    if not is_delete:
                        assert patch_fields is not None
                        new_parts.append(_apply_part_patch(part, patch_fields, resolved_catalog))
                else:
                    new_parts.append(part)
            new_stories.append(
                NormalizedStory(
                    id=story.id,
                    source_id=story.source_id,
                    base_y=story.base_y,
                    height=story.height,
                    roles=dict(story.roles),
                    parts=tuple(new_parts),
                )
            )

        new_roof: NormalizedRoof | None = None
        if building.roof is not None:
            new_roof_parts: list[NormalizedPart] = []
            for part in building.roof.parts:
                if part.source_id == target_source_id:
                    match_count += 1
                    if match_count > 1:
                        raise WorldForgeError(
                            f"パッチ対象の sourceId が重複して複数一致しました: {target_source_id!r}"
                        )
                    if not is_delete:
                        assert patch_fields is not None
                        new_roof_parts.append(_apply_part_patch(part, patch_fields, resolved_catalog))
                else:
                    new_roof_parts.append(part)
            new_roof = NormalizedRoof(
                source_id=building.roof.source_id,
                roof_type=building.roof.roof_type,
                axis=building.roof.axis,
                overhang=building.roof.overhang,
                backing=building.roof.backing,
                base_y=building.roof.base_y,
                roles=dict(building.roof.roles),
                parts=tuple(new_roof_parts),
            )

        new_buildings.append(
            NormalizedBuilding(
                id=building.id,
                source_id=building.source_id,
                origin=building.origin,
                base_y=building.base_y,
                size=building.size,
                facing=building.facing,
                entry_anchor=building.entry_anchor,
                roles=dict(building.roles),
                stories=tuple(new_stories),
                roof=new_roof,
            )
        )

    if match_count == 0:
        raise WorldForgeError(f"パッチ対象の sourceId が見つかりません: {target_source_id!r}")

    return NormalizedIR(
        ir_version=ir.ir_version,
        style=ir.style,
        site=copy.deepcopy(ir.site),
        district=copy.deepcopy(ir.district),
        roles=dict(ir.roles),
        buildings=tuple(new_buildings),
        next_part_seq=dict(ir.next_part_seq),
    )
