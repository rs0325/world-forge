"""WorldForge IR コンパイラと不変 sourceId 保持の部分パッチ API（patch_part）。"""

from __future__ import annotations

import copy
from collections import defaultdict
from collections.abc import Collection, Mapping, Sequence
from dataclasses import fields, replace
from pathlib import Path
from typing import Any

from worldforge.blockdata.physical import get_default_physical_shape_registry
from worldforge.contracts.types import BlockPhysicalShape
from worldforge.ir.auto_state import AutoStateLinker, filter_locked_stair_positions
from worldforge.ir.compound_roof import (
    CompoundRoofSpec,
    DormerSpec,
    compile_compound_roof,
    wing_footprint,
)
from worldforge.ir.composition import (
    apply_and_check_proportions,
    build_layered_exterior_frame,
    check_material_contrast,
    compile_building_masses_and_chimneys,
    recommended_roof_overhang,
)
from worldforge.ir.constraints import PlacementConstraints, load_placement_constraints
from worldforge.ir.decoration import (
    COMPOUND_PROMOTION_DENSITY,
    ResolvedBuildingDecoration,
    apply_building_decorations,
    apply_building_density_shader_and_weather,
    evaluate_building_decoration,
    resolve_building_decoration_profile,
    resolve_effective_building_density,
    validate_decoration_density,
)
from worldforge.ir.normalizer import (
    CARDINAL_HOSTS,
    HORIZONTAL_HOSTS,
    building_wings,
    horizontal_host_span,
    make_horizontal_frame,
    make_wall_frame,
    normalize_authoring_ir,
    wall_host_span,
)
from worldforge.ir.palette_resolver import MaterialPaletteResolver
from worldforge.ir.parts import (
    _WriteTrackingVolume,
    compile_part,
    compile_spiral_part,
    resolve_part_template,
    resolve_role_block,
)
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
    basic_decor_spec,
    basic_shape_args,
    basic_shape_spec,
    load_parts_catalog,
    update_part_props,
    validate_basic_decor_props,
    validate_basic_shape_coordinates,
)
from worldforge.ir.shaders import (
    MaterialShader,
    apply_material_shader,
    load_building_shader_preset,
)
from worldforge.ir.symmetry_ops import derived_slot_path, is_derived_source_id, parent_source_id
from worldforge.ir.weather import apply_weather
from worldforge.model.block import BlockState
from worldforge.model.errors import WorldForgeError
from worldforge.model.vec import Vec3
from worldforge.storage._export_utils import DEFAULT_MINECRAFT_VERSION
from worldforge.storage.volume import BlockVolume, CellAttributes


class _AuthoringVolume(BlockVolume):
    """屋根と各階の部品展開で幾何ソルバーの施工条件を共有する。"""

    def __init__(self, constraints: PlacementConstraints | None) -> None:
        super().__init__()
        self.geometry_constraints = constraints
        self.geometry_clearances: tuple[ClearanceReservation, ...] = ()
        self.roof_host_sources: tuple[str, ...] = ()


def _roof_geometry_sources(building: NormalizedBuilding) -> tuple[str, ...]:
    roof = building.roof
    if roof is None:
        return ()
    return tuple(
        f"{roof.source_id}.{suffix}"
        for suffix in ("slope", "backing", "gable_wall", "gable", "bargeboard", "ridge", "hip", "valley")
    )


def _should_stage_run(stage_name: str, target_stage: str) -> bool:
    return STAGE_INDEX[stage_name] <= STAGE_INDEX[target_stage]


def _building_outline(building: NormalizedBuilding) -> dict[tuple[int, int], tuple[str, ...]]:
    mask = wing_footprint(building_wings(building))
    outline = {}
    for x, z in sorted(mask):
        faces = tuple(face for face, dx, dz in (
            ("north", 0, -1), ("south", 0, 1), ("west", -1, 0), ("east", 1, 0)
        ) if (x + dx, z + dz) not in mask)
        # 入隅では対角だけが外部になる。両側の壁を結ぶ柱で支える。
        if not faces:
            for dx, dz in ((-1, -1), (-1, 1), (1, -1), (1, 1)):
                if (x + dx, z + dz) not in mask:
                    faces = ("west" if dx < 0 else "east", "north" if dz < 0 else "south")
                    break
        outline[x, z] = faces
    return outline


def _propagate_roof_role_attributes(
    volume: BlockVolume,
    building: NormalizedBuilding,
) -> None:
    """屋根セルへ論理ロール属性 ``CellAttributes(role=...)`` を非破壊伝播する。

    ``roof.py`` の外壁真上密閉セル（``source_id == <roof>.gable`` かつ ``gable_wall_block`` 使用）も
    ``role='gable_wall'`` へ正確に分類する。
    """
    roof = building.roof
    if roof is None:
        return
    prefix_dot = f"{roof.source_id}."
    sid_gable = f"{roof.source_id}.gable"
    gable_wall_block = resolve_role_block(roof.roles, "gable_wall", "minecraft:oak_planks")
    roof_block = BlockState.parse(roof.roles["roof"]) if "roof" in roof.auto_axis_roles else None
    sid_ridge = f"{roof.source_id}.ridge"
    ox, oz = building.origin
    width, depth = building.size
    x_min, x_max = ox, ox + width - 1
    z_min, z_max = oz, oz + depth - 1

    updates: list[tuple[Vec3, BlockState, CellAttributes, str]] = []
    for pos, state in volume:
        sid = volume.source_id_at(pos)
        if sid is None or not sid.startswith(prefix_dot):
            continue
        attr = volume.attributes(pos)
        if attr.role is not None:
            role = attr.role
        elif sid.endswith(".gable_wall"):
            role = "gable_wall"
        elif sid == sid_gable and state == gable_wall_block and volume.source_id_at(pos + Vec3(0, 1, 0)) == sid_gable:
            on_eave_wall = (
                (pos.z in (z_min, z_max) and x_min < pos.x < x_max)
                if roof.axis == "x"
                else (pos.x in (x_min, x_max) and z_min < pos.z < z_max)
            )
            role = "gable_wall" if on_eave_wall else "roof"
        else:
            role = "roof"
        axis_auto = role == "gable_wall" and "gable_wall" in roof.auto_axis_roles and state == gable_wall_block
        if roof_block is not None and role in (
            "roof", "roof_stairs", "roof_backing", "roof_surface_full", "roof_slab", "roof_ridge_cap",
        ):
            # 屋根の派生形状がない主材は軸のない ID で配置される。
            axis_auto = (
                state.id == roof_block.id and state.get("axis") is None
                and (role == "roof_ridge_cap" or sid != sid_ridge)
            )
        if attr.role is None or axis_auto:
            new_attr = replace(attr, role=role, element=attr.element or "roof", axis_auto=axis_auto)
            updates.append((pos, state, new_attr, sid))
    for pos, state, new_attr, sid in updates:
        volume.set(pos, state, new_attr, source_id=sid)


def _propagate_exact_source_roles(
    volume: BlockVolume,
    role_by_source_id: Mapping[str, tuple[str, str]],
) -> None:
    """指定 sourceId 集合のセルへ一括で論理ロール属性を伝播する。"""
    if not role_by_source_id:
        return
    updates: list[tuple[Vec3, BlockState, CellAttributes, str]] = []
    for pos, state in volume:
        sid = volume.source_id_at(pos)
        if sid is None or sid not in role_by_source_id:
            continue
        attr = volume.attributes(pos)
        if attr.role is not None:
            continue
        role, element = role_by_source_id[sid]
        updates.append((pos, state, replace(attr, role=role, element=attr.element or element), sid))
    for pos, state, new_attr, sid in updates:
        volume.set(pos, state, new_attr, source_id=sid)


def _build_structural_frame(
    volume: BlockVolume, building: NormalizedBuilding, outline: Mapping[tuple[int, int], tuple[str, ...]]
) -> None:
    """外周に基礎と梁、角に柱、内部に各階床を置き、論理ロール属性を伝播する。"""
    foundation_block = resolve_role_block(building.roles, "foundation", "minecraft:stone_bricks")
    pillar_block = resolve_role_block(building.roles, "pillar", "minecraft:oak_log", axis="y")
    beam_x = resolve_role_block(building.roles, "beam", "minecraft:oak_log", axis="x")
    beam_z = resolve_role_block(building.roles, "beam", "minecraft:oak_log", axis="z")

    foundation_attr = CellAttributes(
        role="foundation", element="foundation", axis_auto="foundation" in building.auto_axis_roles,
    )
    pillar_attr = CellAttributes(role="pillar", element="pillar")
    beam_attr = CellAttributes(role="beam", element="beam")

    # 1. 石基礎（外周）
    sid_foundation = f"{building.source_id}.foundation"
    for (x, z), faces in outline.items():
        if faces:
            volume.set(Vec3(x, building.base_y, z), foundation_block, foundation_attr, source_id=sid_foundation)

    for story in building.stories:
        floor_block = resolve_role_block(story.roles, "floor", "minecraft:oak_planks")
        floor_attr = CellAttributes(
            role="floor", element="floor", axis_auto="floor" in story.auto_axis_roles,
        )
        sid_floor = f"{story.source_id}.floor"
        sid_pillars = f"{story.source_id}.frame.pillars"
        sid_beams = f"{story.source_id}.frame.beams"

        top = story.base_y + story.height
        for (x, z), faces in outline.items():
            if not faces:
                volume.set(Vec3(x, story.base_y, z), floor_block, floor_attr, source_id=sid_floor)
            elif len(faces) > 1:
                for y in range(story.base_y + 1, top + 1):
                    volume.set(Vec3(x, y, z), pillar_block, pillar_attr, source_id=sid_pillars)
            else:
                beam = beam_x if faces[0] in ("north", "south") else beam_z
                volume.set(Vec3(x, top, z), beam, beam_attr, source_id=sid_beams)


def _build_walls(
    volume: BlockVolume, building: NormalizedBuilding, outline: Mapping[tuple[int, int], tuple[str, ...]]
) -> None:
    """外壁セルを配置し、Stage 4 ロール基準シェーダ向けに ``role='wall'`` と面情報を伝播する。"""
    for story in building.stories:
        wall = resolve_role_block(story.roles, "wall", "minecraft:oak_planks")
        for (x, z), faces in outline.items():
            if len(faces) == 1:
                wall_attr = CellAttributes(
                    role="wall", element="wall", face=faces[0], axis_auto="wall" in story.auto_axis_roles,
                )
                for y in range(story.base_y + 1, story.base_y + story.height):
                    volume.set(
                        Vec3(x, y, z),
                        wall,
                        wall_attr,
                        source_id=f"{story.source_id}.walls.{faces[0]}",
                    )


def _should_skip_part_for_density(
    part: NormalizedPart,
    resolved_decor: ResolvedBuildingDecoration | None,
    catalog: Mapping[str, Any],
) -> bool:
    """装飾密度設定に基づき非必須部品をスキップするか判定する。"""
    if resolved_decor is None:
        return False
    if part.min_density is not None and resolved_decor.density + 1e-9 < part.min_density:
        return True
    if resolved_decor.density <= 0.0:
        spec = catalog.get("parts", {}).get(part.part_type, {})
        cat = spec.get("category")
        if not part.structural and cat != "opening":
            return True
    return False


def _is_air_or_empty(volume: BlockVolume, pos: Vec3) -> bool:
    st = volume.get(pos)
    return st is None or st.id in ("minecraft:air", "minecraft:cave_air", "minecraft:void_air")


def _can_promote_window_to_tri_depth(
    volume: BlockVolume,
    building: NormalizedBuilding,
    story: NormalizedStory,
    part: NormalizedPart,
    frame: Any,
    span: tuple[int, int],
    catalog: Mapping[str, Any],
    existing_clearances: Sequence[ClearanceReservation],
) -> bool:
    """高密度帯 (d >= 0.65) で標準窓を三段階奥行き窓枠へ安全昇格できるか判定する。"""
    _, (eff_w, eff_h), _ = resolve_part_template(part, span, catalog)
    if eff_w < 3 or eff_h < 3:
        return False

    perp_depth = building.size[1] if part.host in ("north", "south") else building.size[0]
    if perp_depth < 5:
        return False

    u0 = part.u if part.u is not None else max(0, (span[0] - eff_w) // 2)
    v0 = part.v if part.v is not None else 0
    w0 = part.w
    if u0 < 1 or u0 + eff_w > span[0] - 1 or v0 < 0 or v0 + eff_h > span[1]:
        return False

    # 同一壁面の他開口と重ならないこと
    for other in story.parts:
        if other.source_id == part.source_id or other.host != part.host:
            continue
        _, (ow, oh), _ = resolve_part_template(other, span, catalog)
        ou0 = other.u if other.u is not None else max(0, (span[0] - ow) // 2)
        ov0 = other.v if other.v is not None else 0
        if not (u0 + eff_w <= ou0 or ou0 + ow <= u0 or v0 + eff_h <= ov0 or ov0 + oh <= v0):
            return False

    clearance_boxes = tuple(c.bounds for c in existing_clearances)
    from worldforge.model.transform import DIRECTIONS

    # 室内 w=-1 / w=-2 の空き・階段/扉クリアランス非干渉・外側 w=+1（低軒下含む）非干渉を検証
    for du in range(eff_w):
        for dv in range(eff_h):
            front1 = frame.to_world(u0 + du, v0 + dv, w0 + 1)
            back1 = frame.to_world(u0 + du, v0 + dv, w0 - 1)
            back2 = frame.to_world(u0 + du, v0 + dv, w0 - 2)
            if not (_is_air_or_empty(volume, front1) and _is_air_or_empty(volume, back1) and _is_air_or_empty(volume, back2)):
                return False
            if any(box.contains(front1) or box.contains(back1) or box.contains(back2) for box in clearance_boxes):
                return False
            for hdir in CARDINAL_HOSTS:
                hdelta = DIRECTIONS[hdir]
                for dy in (-1, 0, 1):
                    nbr = volume.get(back1 + hdelta + Vec3(0, dy, 0))
                    if nbr is not None and (nbr.id.endswith("_stairs") or nbr.id.endswith("_door")):
                        return False
    return True


def _compile_story_parts(
    volume: BlockVolume,
    building: NormalizedBuilding,
    story: NormalizedStory,
    story_index: int,
    *,
    stage_filter: str,
    catalog: Mapping[str, Any],
    resolved_decor: ResolvedBuildingDecoration | None = None,
    pending_roles: dict[str, tuple[str, str]] | None = None,
    existing_clearances: Sequence[ClearanceReservation] = (),
    locked_stairs_out: set[Vec3] | None = None,
) -> tuple[list[ClearanceReservation], list[CompileNotice]]:
    clearances: list[ClearanceReservation] = []
    notices: list[CompileNotice] = []
    is_top_story = story_index == len(building.stories) - 1
    wall_height = max(1, story.height - 1)
    flush_openings = resolved_decor is not None and resolved_decor.density <= 0.0
    enable_shutters = True if resolved_decor is None else resolved_decor.enabled("shutter")
    enable_window_trim = True if resolved_decor is None else resolved_decor.enabled("windowTrim")
    promote_compound = (
        resolved_decor is not None
        and resolved_decor.density + 1e-9 >= COMPOUND_PROMOTION_DENSITY
    )

    for part in story.parts:
        if part.stage != stage_filter or part.part_type == "decor.spiral_wrap":
            continue
        if _should_skip_part_for_density(part, resolved_decor, catalog):
            continue
        if part.clearances:
            clearances.extend(part.clearances)
        if part.stage == "structural_frame" and basic_shape_spec(part.part_type) is None:
            if part.host != "floor" or is_top_story or part.u is None or part.v is None or part.w != 0:
                raise WorldForgeError("階段には次階と下階の床上の開始位置 (u, v, w=0) が必要です")
            frame = make_horizontal_frame("floor", building.facing, building.origin, building.size, story.base_y + 1)
            start = frame.to_world(part.u, part.v, 0)
            stair = resolve_role_block(part.roles, "stairs", "minecraft:oak_stairs")
            tracker = _WriteTrackingVolume(volume) if locked_stairs_out is not None else None
            target_vol: BlockVolume = tracker if tracker is not None else volume  # type: ignore[assignment]
            if part.part_type == "circulation.spiral_stairs":
                spiral_kwargs: dict[str, Any] = {
                    "stair_block": stair,
                    "source_id": part.source_id,
                }
                if "radius" in part.props:
                    spiral_kwargs["radius"] = int(part.props["radius"])
                if "clockwise" in part.props:
                    spiral_kwargs["clockwise"] = bool(part.props["clockwise"])
                if "handrail" in part.props:
                    spiral_kwargs["handrail"] = bool(part.props["handrail"])
                if "lightSteps" in part.props or "light_steps" in part.props:
                    spiral_kwargs["light_steps"] = bool(
                        part.props.get("lightSteps", part.props.get("light_steps", False))
                    )
                generate_spiral_stairs(target_vol, start, story.height, **spiral_kwargs)
                if pending_roles is not None:
                    pending_roles[part.source_id] = ("stairs", "stairs")
            elif part.part_type == "circulation.stairs":
                stairs_kwargs: dict[str, Any] = {
                    "stair_block": stair,
                    "source_id": part.source_id,
                }
                if "width" in part.props:
                    stairs_kwargs["width"] = int(part.props["width"])
                if "layout" in part.props:
                    stairs_kwargs["layout"] = str(part.props["layout"])
                if "turn" in part.props:
                    stairs_kwargs["turn"] = str(part.props["turn"])
                if "handrail" in part.props:
                    stairs_kwargs["handrail"] = bool(part.props["handrail"])
                if "openUnder" in part.props or "open_under" in part.props:
                    stairs_kwargs["open_under"] = bool(
                        part.props.get("openUnder", part.props.get("open_under", False))
                    )
                generate_stairs(
                    target_vol, start, str(part.props.get("direction", "north")), story.height,
                    **stairs_kwargs,
                )
                if pending_roles is not None:
                    pending_roles[part.source_id] = ("stairs", "stairs")
            else:
                raise WorldForgeError(f"未対応の構造部品です: {part.part_type}")
            if locked_stairs_out is not None and tracker is not None:
                locked_stairs_out.difference_update(tracker.written_positions)
        elif part.host in CARDINAL_HOSTS:
            frame = make_wall_frame(part.host, building.origin, building.size, story.base_y + 1)
            span = wall_host_span(part.host, building.size, wall_height)
            default_v = wall_height - 1 if part.structural else 0
            all_clearances = (*existing_clearances, *clearances)
            effective_part = part
            if promote_compound and not part.props and not part.explicit_instance:
                if (
                    part.part_type in ("opening.shuttered_window", "opening.recessed_window")
                    and _can_promote_window_to_tri_depth(
                        volume, building, story, part, frame, span, catalog, all_clearances
                    )
                ):
                    effective_part = replace(part, part_type="opening.tri_depth_window")
                elif part.part_type == "joint.column_capital" and story.height >= 4:
                    new_sz = (part.size[0], max(2, part.size[1])) if part.size is not None else (1, 2)
                    effective_part = replace(
                        part, part_type="joint.curved_column_capital", size=new_sz
                    )
            c, n = compile_part(
                volume,
                effective_part,
                frame,
                span,
                catalog,
                default_v=default_v,
                flush_openings=flush_openings,
                enable_shutters=enable_shutters,
                enable_window_trim=enable_window_trim,
                existing_clearances=all_clearances,
                locked_stairs_out=locked_stairs_out,
                geometry_host_source_ids=(f"{story.source_id}.walls.{part.host}",),
            )
            clearances.extend(c)
            notices.extend(n)
        elif part.host in HORIZONTAL_HOSTS:
            surface_y = story.base_y + 1 if part.host == "floor" else story.base_y + story.height - 1
            frame = make_horizontal_frame(
                part.host, building.facing, building.origin, building.size, surface_y
            )
            span = horizontal_host_span(building.facing, building.size)
            if part.host == "floor":
                geometry_sources = (f"{story.source_id}.floor",)
            elif not is_top_story:
                geometry_sources = (f"{building.stories[story_index + 1].source_id}.floor",)
            else:
                geometry_sources = _roof_geometry_sources(building)
            c, n = compile_part(
                volume,
                part,
                frame,
                span,
                catalog,
                default_v=span[1] // 2,
                snap_ceiling_support=(part.host == "ceiling" and is_top_story and building.roof is not None),
                existing_clearances=(*existing_clearances, *clearances),
                locked_stairs_out=locked_stairs_out,
                geometry_host_source_ids=geometry_sources,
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
    volume: BlockVolume,
    physical_shapes: Mapping[str, BlockPhysicalShape],
    *,
    locked_positions: Collection[Vec3] | None = None,
) -> None:
    """AutoStateLinker と扉上下ペア整合を適用する（sourceId・CellAttributes 完全保持）。"""
    _sync_door_pairs(volume)
    filtered_locked = (
        filter_locked_stair_positions(volume, locked_positions)
        if locked_positions
        else frozenset()
    )
    AutoStateLinker(runtime_shapes=physical_shapes).apply(
        volume,
        locked_positions=filtered_locked,
    )


def _apply_stage4_shader_and_weather(
    volume: BlockVolume,
    normalized: NormalizedIR,
    physical_shapes: Mapping[str, BlockPhysicalShape],
    clearances: Sequence[ClearanceReservation] = (),
    constraints: PlacementConstraints | None = None,
) -> None:
    """Stage 4 マテリアルシェーダ・風化を絶対世界座標ベースで適用する。

    適用優先順位（明文化・統一）:
    1. 明示 IR ``materialShader``（インライン定義またはプリセット名/辞書）: 最優先
    2. 明示 IR ``weathering``: 最優先
    3. ``decorationDensity`` 連動の既存プリセット（``materialShader`` / ``weathering`` 未指定項目のみ、
       呼び出し元の ``apply_building_density_shader_and_weather`` が補完）
    4. いずれも未指定: Stage 1〜3 のパレット（ロール解決）結果をそのまま維持

    Stage 1〜3 で完全対称に配置された構造セル（同一 ``role``・形状/向きプロパティ）に対し、
    Stage 4 は絶対世界座標 ``(wx, wy, wz)`` の空間相関ノイズで材質混合と苔・ひび・植生を適用するため、
    構造のみ対称／材質混合・風化・植生は非対称という対称クラス 4 分離を実現する。
    """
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
            clearances=clearances,
            constraints=constraints,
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
            constraints=constraints,
        )


def _compile_building_roof(
    volume: BlockVolume,
    building: NormalizedBuilding,
    catalog: Mapping[str, Any] | None = None,
    *,
    stage_filter: str | None = None,
    existing_clearances: Sequence[ClearanceReservation] = (),
    locked_stairs_out: set[Vec3] | None = None,
) -> tuple[list[ClearanceReservation], list[CompileNotice]]:
    """建物の屋根仕様に応じて通常切妻または 2D SDF 複合屋根を展開する。"""
    roof = building.roof
    if roof is None:
        return [], []

    effective_overhang = recommended_roof_overhang(building)
    if roof.roof_type == "gable" and not roof.wings and not roof.dormers:
        effective_building = (
            replace(building, roof=replace(roof, overhang=effective_overhang))
            if effective_overhang != roof.overhang
            else building
        )
        return compile_gable_roof(
            volume,
            effective_building,
            catalog,
            stage_filter=stage_filter,
            existing_clearances=existing_clearances,
            locked_stairs_out=locked_stairs_out,
        )

    wings = building_wings(building)
    dormers = tuple(
        DormerSpec(
            face=d["face"],
            center_u=int(d["centerU"]),
            width=int(d.get("width", 3)),
            window_height=int(d.get("windowHeight", 2)),
            front_coord=int(d["frontCoord"]) if d.get("frontCoord") is not None else None,
            base_y=int(d["baseY"]) if d.get("baseY") is not None else None,
            overhang=int(d.get("overhang", 1)),
            dormer_id=str(d.get("dormerId", f"dormer_{idx}")),
        )
        for idx, d in enumerate(roof.dormers, start=1)
    )

    compound_type = "gable_multi" if roof.roof_type == "gable" else roof.roof_type
    spec = CompoundRoofSpec(
        roof_type=compound_type,  # type: ignore[arg-type]
        wings=wings,
        base_y=roof.base_y,
        overhang=effective_overhang,
        backing=roof.backing,
        axis=roof.axis,  # type: ignore[arg-type]
        irimoya_hip_height=roof.irimoya_hip_height,
        dormers=dormers,
        roles=roof.roles,
        source_id=roof.source_id,
        pitch=roof.pitch,  # type: ignore[arg-type]
        profile=roof.profile,  # type: ignore[arg-type]
        ridge_style=roof.ridge_style,  # type: ignore[arg-type]
    )
    tracker = _WriteTrackingVolume(volume) if locked_stairs_out is not None else None
    target_vol: BlockVolume = tracker if tracker is not None else volume  # type: ignore[assignment]
    compound_res = compile_compound_roof(target_vol, spec, auto_link=False)
    if locked_stairs_out is not None and tracker is not None:
        locked_stairs_out.difference_update(tracker.written_positions)
    part_clearances, part_notices = compile_roof_parts(
        volume,
        building,
        stage_filter=stage_filter,
        catalog=catalog,
        existing_clearances=existing_clearances,
        locked_stairs_out=locked_stairs_out,
    )
    return [*compound_res.clearances, *part_clearances], part_notices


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


def _compile_spiral_parts(
    volume: BlockVolume,
    buildings: Sequence[NormalizedBuilding],
    clearances: list[ClearanceReservation],
    locked_stairs: set[Vec3],
) -> None:
    scopes = {
        part.source_id: (building, scope.source_id, part)
        for building in buildings
        for scope in (*building.stories, building.roof)
        if scope is not None
        for part in scope.parts
    }
    wraps = [sid for sid, (_, _, part) in scopes.items() if part.part_type == "decor.spiral_wrap"]
    if not wraps:
        return

    def resolve(sid: str) -> str | None:
        building, scope_id, part = scopes[sid]
        target = part.props.get("target")
        if target is None:
            return None
        if is_derived_source_id(target) and target in scopes:
            return target
        candidates = []
        path = derived_slot_path(sid)
        for candidate, (owner, candidate_scope, node) in scopes.items():
            base = parent_source_id(candidate)
            full = target in (candidate, base)
            short = owner is building and (
                node.id == target or base.removeprefix(candidate_scope + ".") == target
                or candidate.removeprefix(candidate_scope + ".") == target
            )
            if not (full or short):
                continue
            slot = derived_slot_path(candidate)
            matched = bool(slot) and path[:len(slot)] == slot
            rank = (full, candidate_scope == scope_id, matched, len(slot) if matched else 0, not slot)
            candidates.append((rank, candidate))
        if not candidates:
            raise WorldForgeError(f"{sid} の対象 {target!r} は未生成です")
        best = max(rank for rank, _ in candidates)
        matches = [candidate for rank, candidate in candidates if rank == best]
        if len(matches) != 1:
            raise WorldForgeError(f"{sid} の対象 {target!r} は曖昧です: {', '.join(matches)}")
        return matches[0]

    targets = {sid: resolve(sid) for sid in wraps}
    for sid, target in targets.items():
        chain = {sid}
        current = target
        while current in targets:
            if current in chain:
                raise WorldForgeError(f"{sid} の外殻参照が循環しています")
            chain.add(current)
            current = targets[current]
        if target in targets:
            raise WorldForgeError(f"{sid} の対象 {target!r} は外殻を生成しません")
        if target is not None and not _should_stage_run(scopes[target][2].stage, "openings_trims"):
            raise WorldForgeError(f"{sid} の対象 {target!r} は外殻装飾の時点で未生成です")

    source_groups = {
        building.source_id: {
            sid
            for story in building.stories
            for sid in (
                f"{story.source_id}.frame.pillars", f"{story.source_id}.frame.beams",
                *(f"{story.source_id}.walls.{face}" for face in CARDINAL_HOSTS),
            )
        }
        for building, _, _ in (scopes[sid] for sid in wraps if targets[sid] is None)
        if building.envelope == "box"
    }
    relevant = {sid for sid in targets.values() if sid is not None}
    for group in source_groups.values():
        relevant.update(group)
    positions: dict[str, list[Vec3]] = defaultdict(list)
    for pos in volume.positions():
        source = volume.source_id_at(pos)
        if source in relevant and not _is_air_or_empty(volume, pos):
            positions[source].append(pos)

    for sid in wraps:
        building, _, part = scopes[sid]
        target = targets[sid]
        sources = {target} if target is not None else source_groups.get(building.source_id, set())
        shell = [pos for source in sources for pos in positions[source]]
        if not shell:
            raise WorldForgeError(f"{sid} の対象 {target or building.source_id!r} に生成済み外壁がありません")
        outline = (
            {xz for xz, faces in _building_outline(building).items() if faces}
            if target is None else None
        )
        compile_spiral_part(volume, part, shell, sources, outline, clearances, locked_stairs)
        clearances.extend(part.clearances)


def compile_authoring_ir(
    ir_dict: Mapping[str, Any] | NormalizedIR,
    *,
    state_store: Any | None = None,
    physical_shapes: Mapping[str, BlockPhysicalShape] | None = None,
    target_stage: str | None = None,
    catalog: Mapping[str, Any] | None = None,
    existing_ir: NormalizedIR | Mapping[str, Any] | None = None,
    constraints: PlacementConstraints | Mapping[str, object] | None = None,
    constraints_path: Path | str | None = None,
    project_root: Path | str | None = None,
    discover_constraints: bool = True,
    decor_diagnostics: list[dict[str, Any]] | None = None,
) -> CompileResult:
    """IR をコンパイルし、配置制約と対象バージョンを結果に記録する。

    解決済みの constraints が未指定の場合はプロジェクトルート（既定は作業ディレクトリ）から
    TOML を検出する。constraints_path はその設定に対する明示上書き。
    """
    from worldforge.verify.traversal import first_traversal_entry, story_targets

    if constraints is not None and constraints_path is not None:
        raise WorldForgeError("constraints と constraints_path は同時に指定できません")
    root = Path(project_root) if project_root is not None else Path.cwd()
    if isinstance(constraints, Mapping):
        constraints = load_placement_constraints(root, constraints)
    elif constraints is None and (
        constraints_path is not None or (discover_constraints and (root / "worldforge.constraints.toml").exists())
    ):
        constraints = load_placement_constraints(root, constraints_path)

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
        constraints=constraints,
    )

    volume = _AuthoringVolume(constraints)
    volume.decor_diagnostics = decor_diagnostics
    clearances: list[ClearanceReservation] = []
    notices: list[CompileNotice] = []
    extra_structural_ids: set[str] = set()
    locked_stairs: set[Vec3] = set()

    resolved_buildings: list[NormalizedBuilding] = []
    buildings_changed = False
    for building in normalized.buildings:
        comp = building.composition
        if comp is not None and comp.enabled:
            updated_b, prop_notices = apply_and_check_proportions(building, comp, resolved_catalog)
            if updated_b is not building:
                buildings_changed = True
                building = updated_b
            notices.extend(prop_notices)
            notices.extend(check_material_contrast(building, comp))
        resolved_buildings.append(building)
    if buildings_changed:
        normalized = replace(normalized, buildings=tuple(resolved_buildings))

    resolved_decor_by_building: dict[str, ResolvedBuildingDecoration] = {}
    building_profile = resolve_building_decoration_profile(normalized.style, resolved_catalog)
    for building in normalized.buildings:
        eff_density = resolve_effective_building_density(normalized, building)
        if eff_density is not None:
            resolved_decor_by_building[building.id] = evaluate_building_decoration(
                building_profile, eff_density
            )

    volume.geometry_clearances = tuple(
        clearance
        for building in normalized.buildings
        for scope in (*building.stories, building.roof)
        if scope is not None
        for part in scope.parts
        for clearance in part.clearances
    )
    has_spiral = any(
        part.part_type == "decor.spiral_wrap"
        for building in normalized.buildings
        for scope in (*building.stories, building.roof)
        if scope is not None
        for part in scope.parts
    )
    deferred_props: list[tuple[NormalizedBuilding, NormalizedBuilding]] = []

    def compile_props(
        building: NormalizedBuilding, building_for_roof: NormalizedBuilding,
        outline: Mapping[tuple[int, int], tuple[str, ...]],
    ) -> None:
        resolved_decor = resolved_decor_by_building.get(building.id)
        for idx, story in enumerate(building.stories):
            c, n = _compile_story_parts(
                volume, building, story, idx, stage_filter="props_weathering", catalog=resolved_catalog,
                resolved_decor=resolved_decor, existing_clearances=clearances, locked_stairs_out=locked_stairs,
            )
            clearances.extend(c)
            notices.extend(n)
        c, n = compile_roof_parts(
            volume, building_for_roof, stage_filter="props_weathering", catalog=resolved_catalog,
            existing_clearances=clearances, locked_stairs_out=locked_stairs,
        )
        clearances.extend(c)
        notices.extend(n)
        if resolved_decor is not None and resolved_decor.density > 0.0:
            apply_building_decorations(
                volume, building, outline, resolved_decor, clearances,
                locked_stairs_out=locked_stairs, constraints=constraints,
            )

    for building in normalized.buildings:
        outline = _building_outline(building) if building.envelope == "box" else {}
        volume.roof_host_sources = _roof_geometry_sources(building)
        comp = building.composition
        resolved_decor = resolved_decor_by_building.get(building.id)
        promote_compound = (
            resolved_decor is not None
            and resolved_decor.density + 1e-9 >= COMPOUND_PROMOTION_DENSITY
        )
        building_for_roof = building
        if building.roof is not None and building.roof.parts:
            roof_parts_updated: list[NormalizedPart] = []
            roof_parts_changed = False
            for p in building.roof.parts:
                if p.part_type == "decor.spiral_wrap":
                    roof_parts_changed = True
                    continue
                if resolved_decor is not None and _should_skip_part_for_density(
                    p, resolved_decor, resolved_catalog
                ):
                    roof_parts_changed = True
                    continue
                if (
                    promote_compound
                    and p.part_type in ("eave.rafter_tails", "eave.backed_bargeboard")
                    and p.host in ("north", "south", "east", "west", "eaves")
                    and not p.props
                    and not p.explicit_instance
                ):
                    roof_parts_updated.append(
                        replace(p, part_type="eave.compound_cornice", stage="openings_trims")
                    )
                    roof_parts_changed = True
                else:
                    roof_parts_updated.append(p)
            if roof_parts_changed:
                building_for_roof = replace(
                    building, roof=replace(building.roof, parts=tuple(roof_parts_updated))
                )
        has_masses_or_chimneys = bool(
            building.plinth is not None or building.secondary_masses or building.chimneys
        )
        if _should_stage_run("structural_frame", resolved_stage):
            if building.envelope == "box":
                _build_structural_frame(volume, building, outline)
            if has_masses_or_chimneys:
                c, n = compile_building_masses_and_chimneys(
                    volume, building, stage_filter="structural_frame"
                )
                clearances.extend(c)
                notices.extend(n)
            if outline and comp is not None and comp.enabled and comp.depth_layering:
                extra_structural_ids.update(
                    build_layered_exterior_frame(volume, building, outline, comp)
                )
            pending_stair_roles: dict[str, tuple[str, str]] = {}
            for idx, story in enumerate(building.stories):
                c, n = _compile_story_parts(
                    volume,
                    building,
                    story,
                    idx,
                    stage_filter="structural_frame",
                    catalog=resolved_catalog,
                    resolved_decor=resolved_decor,
                    pending_roles=pending_stair_roles,
                    existing_clearances=clearances,
                    locked_stairs_out=locked_stairs,
                )
                clearances.extend(c)
                notices.extend(n)
            _propagate_exact_source_roles(volume, pending_stair_roles)
            c, n = compile_roof_parts(
                volume,
                building_for_roof,
                stage_filter="structural_frame",
                catalog=resolved_catalog,
                existing_clearances=clearances,
                locked_stairs_out=locked_stairs,
            )
            clearances.extend(c)
            notices.extend(n)

        if _should_stage_run("envelope_roof", resolved_stage):
            if building.envelope == "box":
                _build_walls(volume, building, outline)
            for idx, story in enumerate(building.stories):
                c, n = _compile_story_parts(
                    volume,
                    building,
                    story,
                    idx,
                    stage_filter="envelope_roof",
                    catalog=resolved_catalog,
                    resolved_decor=resolved_decor,
                    existing_clearances=clearances,
                    locked_stairs_out=locked_stairs,
                )
                clearances.extend(c)
                notices.extend(n)
            c, n = _compile_building_roof(
                volume,
                building_for_roof,
                resolved_catalog,
                stage_filter="envelope_roof",
                existing_clearances=clearances,
                locked_stairs_out=locked_stairs,
            )
            _propagate_roof_role_attributes(volume, building_for_roof)
            clearances.extend(c)
            notices.extend(n)
            if has_masses_or_chimneys:
                mass_tracker = _WriteTrackingVolume(volume)
                c, n = compile_building_masses_and_chimneys(
                    mass_tracker,  # type: ignore[arg-type]
                    building,
                    stage_filter="envelope_roof",
                )
                locked_stairs.difference_update(mass_tracker.written_positions)
                clearances.extend(c)
                notices.extend(n)

        if _should_stage_run("openings_trims", resolved_stage):
            for idx, story in enumerate(building.stories):
                c, n = _compile_story_parts(
                    volume,
                    building,
                    story,
                    idx,
                    stage_filter="openings_trims",
                    catalog=resolved_catalog,
                    resolved_decor=resolved_decor,
                    existing_clearances=clearances,
                    locked_stairs_out=locked_stairs,
                )
                clearances.extend(c)
                notices.extend(n)
            c, n = compile_roof_parts(
                volume,
                building_for_roof,
                stage_filter="openings_trims",
                catalog=resolved_catalog,
                existing_clearances=clearances,
                locked_stairs_out=locked_stairs,
            )
            clearances.extend(c)
            notices.extend(n)

        if _should_stage_run("props_weathering", resolved_stage):
            if has_spiral:
                deferred_props.append((building, building_for_roof))
            else:
                compile_props(building, building_for_roof, outline)

    if has_spiral and _should_stage_run("openings_trims", resolved_stage):
        _compile_spiral_parts(volume, normalized.buildings, clearances, locked_stairs)
        for building, building_for_roof in deferred_props:
            volume.roof_host_sources = _roof_geometry_sources(building)
            outline = _building_outline(building) if building.envelope == "box" else {}
            compile_props(building, building_for_roof, outline)

    if _should_stage_run("props_weathering", resolved_stage):
        _apply_stage4_shader_and_weather(
            volume, normalized, physical_shapes, clearances=clearances, constraints=constraints,
        )
        palette_shaders_by_building: dict[str, MaterialShader] = {}
        if normalized.material_shader is None:
            palette_resolver: MaterialPaletteResolver | None = None
            for building in normalized.buildings:
                eff_palette = building.palette if building.palette is not None else normalized.palette
                if eff_palette is not None:
                    if palette_resolver is None:
                        palette_resolver = MaterialPaletteResolver(constraints=constraints)
                    resolved_palette = palette_resolver.resolve(eff_palette, source_id=building.source_id)
                    palette_shaders_by_building[building.id] = resolved_palette.to_material_shader(
                        use_target_roles=True
                    )
        if resolved_decor_by_building or palette_shaders_by_building:
            apply_building_density_shader_and_weather(
                volume,
                normalized,
                resolved_decor_by_building,
                clearances,
                physical_shapes,
                palette_shaders_by_building=palette_shaders_by_building,
                constraints=constraints,
            )

    final_locked_stairs = filter_locked_stair_positions(volume, locked_stairs)
    _apply_auto_connections(volume, physical_shapes, locked_positions=final_locked_stairs)

    primary_entry = first_traversal_entry(normalized)
    structural_source_ids = _collect_structural_source_ids(normalized, resolved_stage) | frozenset(
        extra_structural_ids
    )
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
        locked_stair_positions=final_locked_stairs,
        metadata={
            "constraints": placement_constraints_metadata(constraints or PlacementConstraints()),
            "minecraftVersion": DEFAULT_MINECRAFT_VERSION,
        },
        placement_constraints=constraints,
    )


def placement_constraints_metadata(constraints: PlacementConstraints) -> dict[str, bool | list[str]]:
    """配置制約を TOML と同じキーの JSON 互換形式で返す。"""
    result = {}
    for field in fields(constraints):
        value = getattr(constraints, field.name)
        result[field.name] = sorted(value) if isinstance(value, frozenset) else value
    return result


def _apply_part_patch(
    part: NormalizedPart,
    patch_fields: Mapping[str, Any],
    catalog: Mapping[str, Any],
) -> NormalizedPart:
    allowed = {"host", "type", "u", "v", "w", "size", "roles", "props", "minDensity", "min_density"}
    extra = set(patch_fields) - allowed
    if extra:
        raise WorldForgeError(f"patch_part で変更できないフィールドが含まれています: {sorted(extra)}")

    new_type = str(patch_fields.get("type", part.part_type))
    shape = basic_shape_spec(new_type)
    decor = basic_decor_spec(new_type)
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
            if (shape or decor) and (
                not isinstance(raw_size, (list, tuple)) or any(type(v) is not int for v in raw_size)
            ):
                raise WorldForgeError(f"{part.source_id} の size は正の整数2要素が必要です")
            if len(raw_size) != 2 or int(raw_size[0]) < 1 or int(raw_size[1]) < 1:
                raise WorldForgeError(f"size は正整数2要素または None が必要です: {raw_size!r}")
            new_size = (int(raw_size[0]), int(raw_size[1]))

    new_roles = dict(part.roles)
    if "roles" in patch_fields and patch_fields["roles"] is not None:
        for k, v in patch_fields["roles"].items():
            val = str(v)
            new_roles[str(k)] = new_roles.get(val, val)

    new_props = dict(part.props)
    if new_type != part.part_type and (
        shape or decor or basic_shape_spec(part.part_type) or basic_decor_spec(part.part_type)
    ):
        new_props.clear()
    if "props" in patch_fields and patch_fields["props"] is not None:
        if (shape or decor) and not isinstance(patch_fields["props"], Mapping):
            raise WorldForgeError(f"{part.source_id} の props はオブジェクトが必要です")
        if new_type == "decor.compose":
            update_part_props(new_props, patch_fields["props"])
        else:
            new_props.update(patch_fields["props"])

    if shape or decor:
        validate_basic_shape_coordinates(patch_fields, part.source_id)
    if shape:
        basic_shape_args(new_type, new_props, new_size, new_host, part.source_id)
    elif decor:
        validate_basic_decor_props(new_type, new_props, part.source_id)

    new_min_density = part.min_density
    if "minDensity" in patch_fields or "min_density" in patch_fields:
        raw_md = patch_fields.get("minDensity", patch_fields.get("min_density"))
        new_min_density = validate_decoration_density(raw_md, "minDensity") if raw_md is not None else None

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
        min_density=new_min_density,
        clearances=part.clearances,
        mirrored=part.mirrored,
        explicit_instance=part.explicit_instance,
        geometry_pose=part.geometry_pose if new_type == part.part_type else None,
        decor_rotation=part.decor_rotation if decor else 0,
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
                    ops=story.ops,
                    auto_axis_roles=story.auto_axis_roles,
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
                irimoya_hip_height=building.roof.irimoya_hip_height,
                wings=building.roof.wings,
                dormers=building.roof.dormers,
                pitch=building.roof.pitch,
                profile=building.roof.profile,
                ridge_style=building.roof.ridge_style,
                ops=building.roof.ops,
                auto_axis_roles=building.roof.auto_axis_roles,
            )

        new_buildings.append(
            replace(
                building,
                roles=dict(building.roles),
                stories=tuple(new_stories),
                roof=new_roof,
                defs=copy.deepcopy(building.defs),
            )
        )

    if match_count == 0:
        derived_children = [
            p.source_id
            for b in ir.buildings
            for scope in (*b.stories, *([b.roof] if b.roof is not None else ()))
            for p in scope.parts
            if is_derived_source_id(p.source_id) and parent_source_id(p.source_id) == target_source_id
        ]
        if derived_children:
            raise WorldForgeError(
                f"patch_part は展開済み単一実体のみを対象とします（親 ID {target_source_id!r} ではなく "
                f"{derived_children[0]!r} 等の派生 sourceId を指定してください。"
                "再生成後も保持したい個別変更は IR の override / variation で管理してください）"
            )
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
        decoration_density=ir.decoration_density,
        defs=copy.deepcopy(ir.defs),
        palette=ir.palette,
    )
