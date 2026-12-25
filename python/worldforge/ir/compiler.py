"""WorldForge IR コンパイラと不変 sourceId 保持の部分パッチ API（patch_part）。"""

from __future__ import annotations

import copy
from collections.abc import Mapping
from typing import Any

from worldforge.blockdata.physical import get_default_physical_shape_registry
from worldforge.contracts.types import BlockPhysicalShape
from worldforge.ir.auto_state import AutoStateLinker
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
from worldforge.ir.primitives import generate_spiral_stairs, generate_stairs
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
from worldforge.ir.shaders import (
    MaterialShader,
    apply_material_shader,
    load_building_shader_preset,
)
from worldforge.ir.weather import apply_weather
from worldforge.model.block import BlockState
from worldforge.model.errors import WorldForgeError
from worldforge.model.vec import Vec3
from worldforge.storage.volume import BlockVolume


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
        if part.stage == "structural_frame":
            if part.host != "floor" or is_top_story or part.u is None or part.v is None or part.w != 0:
                raise WorldForgeError("階段には次階と下階の床上の開始位置 (u, v, w=0) が必要です")
            frame = make_horizontal_frame("floor", building.facing, building.origin, building.size, story.base_y + 1)
            start = frame.to_world(part.u, part.v, 0)
            stair = resolve_role_block(part.roles, "stairs", "minecraft:oak_stairs")
            if part.part_type == "circulation.spiral_stairs":
                generate_spiral_stairs(volume, start, story.height, stair_block=stair, source_id=part.source_id)
            elif part.part_type == "circulation.stairs":
                generate_stairs(
                    volume, start, str(part.props.get("direction", "north")), story.height,
                    stair_block=stair, source_id=part.source_id,
                )
            else:
                raise WorldForgeError(f"未対応の構造部品です: {part.part_type}")
        elif part.host in CARDINAL_HOSTS:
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


def _sync_door_pairs(volume: BlockVolume) -> None:
    """扉の上下ペア整合を保ち、既存 sourceId / CellAttributes を保持する。"""
    updates: list[tuple[Vec3, BlockState, Any, str | None]] = []
    for pos, state in volume:
        if state.id.endswith("_door") and state.get("half") == "lower":
            upper_pos = pos + Vec3(0, 1, 0)
            upper = volume.get(upper_pos)
            if upper is not None and upper.id == state.id:
                expected_upper = state.with_property("half", "upper")
                if upper != expected_upper:
                    updates.append(
                        (
                            upper_pos,
                            expected_upper,
                            volume.attributes(upper_pos),
                            volume.source_id_at(upper_pos),
                        )
                    )
    for pos, state, attrs, sid in updates:
        volume.set(pos, state, attrs, source_id=sid)


def _apply_auto_connections(
    volume: BlockVolume, physical_shapes: Mapping[str, BlockPhysicalShape],
) -> None:
    """AutoStateLinker と扉上下ペア整合を適用する（sourceId・CellAttributes 完全保持）。"""
    _sync_door_pairs(volume)
    AutoStateLinker(runtime_shapes=physical_shapes).apply(volume)


def _apply_stage4_shader_and_weather(
    volume: BlockVolume,
    normalized: NormalizedIR,
    physical_shapes: Mapping[str, BlockPhysicalShape],
) -> None:
    """IR に materialShader / weathering 指定があれば Stage 4 で適用する。"""
    ground_y = min((b.base_y for b in normalized.buildings), default=0)

    if normalized.material_shader is not None:
        shader_spec = normalized.material_shader
        shader_seed = 0
        if isinstance(shader_spec, str):
            shader, _ = load_building_shader_preset(shader_spec)
        elif isinstance(shader_spec, Mapping):
            shader_seed = int(shader_spec.get("seed", 0))
            if "preset" in shader_spec:
                shader, _ = load_building_shader_preset(str(shader_spec["preset"]))
            else:
                shader = MaterialShader.from_dict(shader_spec)
        else:
            raise WorldForgeError(f"materialShader の形式が不正です: {type(shader_spec).__name__}")
        apply_material_shader(
            volume,
            shader,
            seed=shader_seed,
            ground_height=ground_y,
        )

    if normalized.weathering is not None:
        weather_cfg = normalized.weathering
        w_seed = int(weather_cfg.get("seed", 0))
        w_randomness = float(weather_cfg.get("randomness", 0.0))
        apply_weather(
            volume,
            seed=w_seed,
            config=weather_cfg,
            ground_height=ground_y,
            randomness=w_randomness,
            physical_shapes=physical_shapes,
        )


def _collect_structural_source_ids(
    normalized: NormalizedIR,
    resolved_stage: str,
) -> frozenset[str]:
    """当該ステージまでに展開された structural=True 部品の sourceId 集合を収集する。"""
    ids: set[str] = set()
    for building in normalized.buildings:
        for story in building.stories:
            for part in story.parts:
                if part.structural and part.stage in STAGES[1:3] and _should_stage_run(part.stage, resolved_stage):
                    ids.add(part.source_id)
        if building.roof is not None:
            for part in building.roof.parts:
                if part.structural and part.stage in STAGES[1:3] and _should_stage_run(part.stage, resolved_stage):
                    ids.add(part.source_id)
    return frozenset(ids)


def compile_authoring_ir(
    ir_dict: Mapping[str, Any] | NormalizedIR,
    *,
    state_store: Any | None = None,
    physical_shapes: Mapping[str, BlockPhysicalShape] | None = None,
    target_stage: str | None = None,
    catalog: Mapping[str, Any] | None = None,
    existing_ir: NormalizedIR | Mapping[str, Any] | None = None,
) -> CompileResult:
    """Authoring IR または正規化 IR をコンパイルし、不変 sourceId 付き BlockVolume 等を返す。"""
    from worldforge.verify.traversal import story_targets

    if physical_shapes is None:
        physical_shapes = get_default_physical_shape_registry()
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
            for idx, story in enumerate(building.stories):
                _compile_story_parts(
                    volume, building, story, idx, stage_filter="structural_frame", catalog=resolved_catalog,
                )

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

    if _should_stage_run("props_weathering", resolved_stage):
        _apply_stage4_shader_and_weather(volume, normalized, physical_shapes)

    _apply_auto_connections(volume, physical_shapes)

    primary_entry = normalized.buildings[0].entry_anchor if normalized.buildings else None
    structural_source_ids = _collect_structural_source_ids(normalized, resolved_stage)
    traversal_targets = (
        tuple(story_targets(volume, normalized, physical_shapes))
        if _should_stage_run("structural_frame", resolved_stage)
        else ()
    )
    return CompileResult(
        volume=volume,
        normalized_ir=normalized,
        clearances=tuple(clearances),
        notices=tuple(notices),
        entry_anchor=primary_entry,
        stage=resolved_stage,
        structural_source_ids=structural_source_ids,
        traversal_targets=traversal_targets,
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
        material_shader=copy.deepcopy(ir.material_shader),
        weathering=copy.deepcopy(ir.weathering),
    )
