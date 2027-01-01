"""装飾の材質解決と局所ステージングによる一括安全配置。"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Literal

from worldforge.blockdata.geometry import contact_pixels
from worldforge.blockdata.index import BlockIndex, default_block_index, is_functional_block
from worldforge.contracts.types import OPPOSITE_FACE, BlockVisualShape
from worldforge.ir.auto_state import DEFAULT_HALO_MARGIN, AutoStateLinker, expand_region_with_halo
from worldforge.ir.constraints import PlacementConstraints
from worldforge.ir.geometry_field import GeometryField
from worldforge.ir.micro_ops import _extract_clearance_boxes, _in_clearances
from worldforge.ir.orientation import OrientationContext, evaluate_axis_orientation, find_six_sided_sibling
from worldforge.ir.palette_resolver import (
    ResolvedDecorPalette,
    VisualProfile,
    compute_mixing_compatibility,
    is_non_architectural_palette_candidate,
    oriented_directionality_diff,
    resolve_visual_profile,
    validate_layer_group_mixing,
)
from worldforge.ir.primitives import _vec_to_direction
from worldforge.ir.schema import ClearanceReservation, LocalFrame
from worldforge.ir.shaders import derive_shape_variant_id
from worldforge.model.block import BlockState
from worldforge.model.errors import WorldForgeError
from worldforge.model.transform import DIRECTIONS
from worldforge.model.vec import AABB, Vec3
from worldforge.storage.volume import BlockVolume, CellAttributes, RegionVolume, Volume


_STRICT = PlacementConstraints(
    survival_obtainable_only=True,
    survival_constructible_only=True,
    normal_placement_only=True,
    survival_state_only=True,
    respect_physics=True,
    use_degrading_blocks=False,
)
_AIR = BlockState.of("air")
_AIR_IDS = {"minecraft:air", "minecraft:cave_air", "minecraft:void_air"}
_CONNECTORS = ("_wall", "_fence", "_bars", "_pane", "_chain")
_AXIS_FACES = {"x": ("east", "west"), "y": ("up", "down"), "z": ("north", "south")}
_MASONRY = {"stone", "terracotta", "brick"}


def _effective_rules(constraints: PlacementConstraints | None) -> PlacementConstraints:
    if constraints is None:
        return _STRICT
    return replace(
        _STRICT,
        denied_blocks=_STRICT.denied_blocks | constraints.denied_blocks,
        denied_tags=_STRICT.denied_tags | constraints.denied_tags,
    )


def _variant(state: BlockState, shape: str, index: BlockIndex) -> BlockState | None:
    if shape == "full":
        return state
    record = index.get(state.id)
    if record is None:
        return None
    if record.shape == shape:
        return state
    block_id = derive_shape_variant_id(state.id, shape, block_index=index)
    if block_id is None and state.id.endswith(("_wood", "_log", "_stem", "_hyphae")):
        species = state.id.removeprefix("minecraft:").removeprefix("stripped_").rsplit("_", 1)[0]
        block_id = derive_shape_variant_id(f"minecraft:{species}_planks", shape, block_index=index)
    return BlockState.of(block_id) if block_id else None


def _contrasts(wall: VisualProfile, candidate: VisualProfile) -> bool:
    return (
        (wall.target_oklab is not None and candidate.target_oklab is not None
         and math.dist(wall.target_oklab, candidate.target_oklab) >= 0.06)
        or abs(wall.pattern_regularity - candidate.pattern_regularity) >= 0.15
        or oriented_directionality_diff(wall, candidate) >= 0.15
    )


def resolve_ornament_palette(
    shapes_by_role: Mapping[str, Collection[str]],
    *,
    roles: Mapping[str, str | BlockState] | ResolvedDecorPalette | None = None,
    base: BlockState | str = "minecraft:stone_bricks",
    index: BlockIndex | None = None,
    constraints: PlacementConstraints | None = None,
) -> dict[tuple[str, str], BlockState]:
    """役割と形状ごとの材質を解決する。明示ロールの派生不足は ValueError とする。

    木目の向きと木口の保護は、隣接状態が揃う配置時に確定する。
    """
    from worldforge.bridge.diff import is_block_entity

    idx = index if index is not None else default_block_index()
    effective_rules = _effective_rules(constraints)
    raw_roles = {"trim": roles.trim, "accent": roles.accent} if isinstance(roles, ResolvedDecorPalette) else roles or {}
    explicit = {role: BlockState.parse(value) if isinstance(value, str) else value for role, value in raw_roles.items()}
    fallback = BlockState.parse(base) if isinstance(base, str) else base
    wall = explicit.get("wall", fallback)
    result: dict[tuple[str, str], BlockState] = {}
    selected = list(dict.fromkeys(explicit[r].id for r in ("trim", "secondary", "accent") if r in explicit))
    for role, shapes in sorted(shapes_by_role.items()):
        kinds = {"slab" if shape.startswith("slab_") else shape for shape in shapes}
        material = explicit.get(role, wall)
        contrasting = role in ("accent", "secondary") and role not in explicit
        if contrasting or (
            role != "wall" and role not in explicit and any(_variant(material, kind, idx) is None for kind in kinds)
        ):
            wall_record = idx.get(wall.id)
            wall_lab = wall_record.face_oklab.get("side") if wall_record else None
            wall_profile = resolve_visual_profile(wall, idx, face="south") if contrasting else None
            wall_material = wall_record.material if wall_record else None
            candidates = []
            for rec in idx._records:
                if rec.shape != "full" or is_functional_block(rec.block_id) or is_non_architectural_palette_candidate(rec):
                    continue
                if contrasting and rec.block_id.endswith(("_log", "_stem")):
                    continue
                base_candidate = effective_rules.copper_variant(BlockState.of(rec.block_id), idx)
                if is_block_entity(base_candidate) or any(
                    (variant := _variant(base_candidate, kind, idx)) is None
                    or not effective_rules.allows_candidate(effective_rules.copper_variant(variant, idx), idx)
                    for kind in kinds
                ):
                    continue
                mix = compute_mixing_compatibility(wall, base_candidate, idx, face="south")
                masonry = rec.material in {"stone", "brick"}
                terracotta_accent = role == "accent" and wall_material == "terracotta" and masonry
                if contrasting:
                    if wall_profile is None or not (mix.compatible or terracotta_accent):
                        continue
                    profile = resolve_visual_profile(base_candidate, idx, face="south")
                    if profile is None or not _contrasts(wall_profile, profile):
                        continue
                lab = rec.face_oklab.get("side")
                distance = sum((a - b) ** 2 for a, b in zip(wall_lab, lab)) if wall_lab and lab else float("inf")
                group = validate_layer_group_mixing((*selected, base_candidate), idx, face="south") if selected else None
                name = rec.block_id.partition(":")[2]
                flat_finish = name.endswith(("_concrete", "_wool"))
                copper = wall.id.endswith("cut_copper") and name.endswith("cut_copper")
                same_stone = (
                    wall_record is not None and wall_material == rec.material == "stone"
                    and wall_record.sub_material == rec.sub_material
                )
                worked = (
                    name.startswith(("chiseled_", "polished_", "cut_", "smooth_"))
                    or (name.endswith(("bricks", "_tiles")) and not name.startswith(("cracked_", "mossy_")))
                    or copper
                )
                rough = name.endswith(("cobblestone", "obsidian")) or name == "coal_block"
                prefer_masonry = terracotta_accent or (role == "trim" and wall_material in _MASONRY and masonry)
                rank = (
                    prefer_masonry,
                    contrasting and wall_material == rec.material == "wood",
                    not (role in ("trim", "accent") and flat_finish),
                    group.compatible if group else mix.compatible, mix.compatible,
                    contrasting and copper, contrasting and worked, contrasting and same_stone,
                    not (contrasting and (rough or flat_finish)),
                    mix.score, -distance,
                )
                candidates.append((rank, base_candidate.id))
            if candidates:
                _, selected_id = max(candidates)
                selected.append(selected_id)
                material = BlockState.of(selected_id)
            elif contrasting:
                raise ValueError(f"{role} に使える、壁材 {wall.id} と調和する対照色がありません")
        for shape in sorted(shapes):
            kind = "slab" if shape.startswith("slab_") else shape
            base_state = material
            if role == "trim" and isinstance(roles, ResolvedDecorPalette):
                variant_id = {"stairs": roles.trim_stairs, "slab": roles.trim_slab}.get(kind)
                if variant_id is not None:
                    base_state = BlockState.parse(variant_id)
            state = _variant(base_state, kind, idx)
            if state is None:
                raise ValueError(f"{role} の素材 {material.id} に {kind} の派生がありません")
            stable = effective_rules.copper_variant(state, idx)
            for candidate_id in (state.id, stable.id):
                if (candidate_id in effective_rules.denied_blocks
                        or effective_rules.denied_tags & idx.block_tags_for(candidate_id)):
                    raise ValueError(f"{role} の素材 {candidate_id} は配置制約で禁止されています")
            result[role, shape] = stable
    return result


def _opaque(state: BlockState | None, index: BlockIndex) -> bool:
    if state is None or state.id in _AIR_IDS:
        return False
    record = index.get(state.id)
    if record is None or record.translucent or record.has_cutout:
        return False
    shape = index.visual_shape(state)
    return all(shape.face_pixel_count(face) == 256 for face in DIRECTIONS)


def _is_air(state: BlockState | None) -> bool:
    return state is None or state.id in _AIR_IDS


def _first_nonopaque(
    get_block: Callable[[Vec3], BlockState | None], front: Vec3, inward: Vec3, depth: int, index: BlockIndex,
) -> Vec3 | None:
    for offset in range(depth):
        pos = front + inward * offset
        if not _opaque(get_block(pos), index):
            return pos
    return None


def _protected(volume: Volume, pos: Vec3, boxes: Sequence[AABB]) -> bool:
    return bool(volume.attributes(pos).reserved) or _in_clearances(pos, boxes)


def _copy_stage(volume: Volume, positions: Iterable[Vec3]) -> BlockVolume:
    stage = BlockVolume()
    for pos in positions:
        if (state := volume.get(pos)) is not None:
            stage.set(pos, state)
    return stage


def _neighbors(volume: Volume, pos: Vec3) -> dict[str, BlockState]:
    return {
        face: state for face, delta in DIRECTIONS.items()
        if (state := volume.get(pos + delta)) is not None and state.id not in _AIR_IDS
    }


def _cover_pixels(shape: BlockVisualShape, face: str, cover: BlockState | None, index: BlockIndex) -> int:
    if cover is None:
        return 0
    record = index.get(cover.id)
    if record is None or record.translucent or record.has_cutout:
        return 0
    return contact_pixels(shape, face, index.visual_shape(cover))


def _bark_cover(state: BlockState, index: BlockIndex) -> BlockState:
    sibling = find_six_sided_sibling(state.id, index)
    if sibling is None or not sibling.endswith(("_wood", "_hyphae")):
        raise ValueError(f"{state.id} の露出木口を覆う側面材がありません")
    return BlockState(sibling, state.properties)


def _newly_exposed_bark(
    baseline: Volume, get_block: Callable[[Vec3], BlockState | None], pos: Vec3, index: BlockIndex,
) -> BlockState | None:
    state = get_block(pos)
    if state is None or not state.id.endswith(("_log", "_stem")):
        return None
    shape = index.visual_shape(state)
    for face in _AXIS_FACES.get(state.get("axis") or "y", ()):
        adjacent = pos + DIRECTIONS[face]
        full = shape.face_pixel_count(face)
        if (_cover_pixels(shape, face, baseline.get(adjacent), index) == full
                and _cover_pixels(shape, face, get_block(adjacent), index) < full):
            return _bark_cover(state, index)
    return None


def _trapdoor_backed(state: BlockState, neighbors: Mapping[str, BlockState], index: BlockIndex) -> bool:
    from worldforge.ir.shape_solver import _trapdoor_backing_face

    face = _trapdoor_backing_face(state)
    backing = neighbors.get(face)
    if backing is None:
        return False
    record = index.get(backing.id)
    return (record is not None and not record.translucent and not record.has_cutout
            and index.visual_shape(backing).face_pixel_count(OPPOSITE_FACE[face]) == 256)


def _strict_rejection(
    state: BlockState, neighbors: Mapping[str, BlockState], index: BlockIndex,
    rules: PlacementConstraints, *, explicit: bool = True, check_double: bool = True,
) -> tuple[str, str] | None:
    record = index.get(state.id)
    if record is None:
        return "constraints", "未登録のブロックです"
    if not rules.allows_candidate(state, index, neighbors=neighbors):
        return "constraints", "接続後の状態が配置制約に違反しています"
    resolved = state.with_defaults(record.default_properties)
    if check_double and record.shape == "slab" and resolved.get("type") == "double":
        return "double_slab", "二重ハーフブロックは配置できません"
    if not explicit and (state.id.endswith(_CONNECTORS) or state.id == "minecraft:chain"):
        return "implicit_connector", "接続部品には明示の材質指定が必要です"
    if record.shape == "trapdoor" and record.has_cutout and not _trapdoor_backed(resolved, neighbors, index):
        return "trapdoor_backing", "切り抜きトラップドアに不透過の裏面が必要です"
    return None


def _orient_wood(
    state: BlockState, role: str, neighbors: Mapping[str, BlockState],
    frame: LocalFrame, index: BlockIndex,
) -> BlockState:
    if not state.id.endswith(("_log", "_stem", "_wood", "_hyphae")):
        return state
    shape = index.visual_shape(state)
    exposed = {
        face: pixels - _cover_pixels(shape, face, neighbors.get(face), index)
        for face in DIRECTIONS if (pixels := shape.face_pixel_count(face))
    }
    facing = _vec_to_direction(frame.w_axis)
    axis = state.get("axis")
    if axis is None:
        tangent = "z" if frame.u_axis.z else "x"
        context = OrientationContext(role, (facing,), exposed, long_horiz_axis=tangent, span_axis=tangent)
        axis = evaluate_axis_orientation(state, context, index).chosen_axis
    if axis not in _AXIS_FACES:
        return state
    state = state.with_property("axis", axis)
    if state.id.endswith(("_log", "_stem")) and any(exposed.get(face, 0) for face in _AXIS_FACES[axis]):
        return _bark_cover(state, index)
    return state



def strict_face_contact_support(
    volume: Volume,
    placed_coords: Iterable[Vec3],
    host_coords: Iterable[Vec3],
    index: BlockIndex,
    min_contact_pixels: int = 16,
) -> tuple[Vec3, ...]:
    """指定セル間の生の対向面積で支持体への到達を調べ、未到達座標を (y, z, x) 順で返す。

    配置セルと重複しない支持セルとの接触から探索を始め、非空気の配置セルをたどる。
    """
    from worldforge.verify.contact import VisualShapeCache

    placed = set(placed_coords)
    hosts = set(host_coords) - placed
    cache = VisualShapeCache(index.visual_shape)
    frontier: deque[Vec3] = deque()
    reached: set[Vec3] = set()
    for pos in placed:
        state = volume.get(pos)
        if _is_air(state):
            continue
        for face, offset in DIRECTIONS.items():
            neighbor = pos + offset
            if neighbor not in hosts:
                continue
            other = volume.get(neighbor)
            if not _is_air(other) and contact_pixels(
                cache.get(state), face, cache.get(other)
            ) >= min_contact_pixels:
                reached.add(pos)
                frontier.append(pos)
                break
    while frontier:
        pos = frontier.popleft()
        shape = cache.get(volume.get(pos))
        for face, offset in DIRECTIONS.items():
            neighbor = pos + offset
            if neighbor not in placed or neighbor in reached:
                continue
            state = volume.get(neighbor)
            if not _is_air(state) and contact_pixels(
                shape, face, cache.get(state)
            ) >= min_contact_pixels:
                reached.add(neighbor)
                frontier.append(neighbor)
    return tuple(sorted(placed - reached, key=lambda pos: (pos.y, pos.z, pos.x)))


type LocalUVW = tuple[int, int, int]


@dataclass(frozen=True, slots=True)
class StagingGeometry:
    """ワールド座標へ写した連続場と、この工程で使うソルバーの設定。"""

    field: GeometryField
    block: BlockState
    role: str
    role_blocks: Mapping[str, BlockState]
    carve_only: bool
    preserve_host: bool
    excluded_shapes: frozenset[str]
    family_connectors: frozenset[str]


@dataclass(frozen=True, slots=True)
class StagingStep:
    """局所座標ごとの配置。BlockState はワールド方向で指定する。

    carve は空気のみを置く。preserve_existing は既存材と先行ステップのセルを維持する。
    required は採用セルの消失と全セルのスキップを禁止する。
    lock_stairs は他のステップによる階段の上書きを防ぐ。
    階段で明示した shape・facing・half は実近傍から再計算した状態と一致する必要がある。
    require_backing は切削・壁面の部分置換に局所 -w 側の不透過裏打ちを要求する。
    backing_cells を指定すると、そのセルの裏打ちも後続ステップの終了まで検証する。
    backing_surfaces は、既存材の有無にかかわらず裏打ちが必要な表面セルを指定する。
    backing_block は、採用された backing_surfaces の背後に不足する裏打ちを補う。
    required_host_thickness が 2 以上なら、切削・部分置換を始める位置から既存の壁厚も検査する。
    geometry は共通の仮配置を読み、採用されたセルを同じ合成規則で書き込む。
    """

    step_id: str
    cells: Mapping[LocalUVW, BlockState]
    merge_mode: Literal["error", "replace", "carve", "preserve_existing"] = "error"
    required: bool = True
    lock_stairs: bool = False
    require_backing: bool = True
    backing_cells: Collection[LocalUVW] = ()
    required_host_thickness: int = 1
    backing_surfaces: Collection[LocalUVW] = ()
    backing_block: BlockState | None = None
    geometry: StagingGeometry | None = None


@dataclass(frozen=True, slots=True)
class StagingFailure:
    """失敗を引き起こしたステップと局所セル。セルに依らない失敗では座標は None。"""

    step_id: str
    local_uvw: LocalUVW | None
    code: str
    detail: str


@dataclass(frozen=True, slots=True)
class StagingResult:
    """反映したワールド座標。失敗時は changed が空になる。"""

    changed: tuple[Vec3, ...] = ()
    failure: StagingFailure | None = None
    locked_stair_positions: frozenset[Vec3] = frozenset()


class _RejectedCell(Exception):
    def __init__(self, result: StagingResult) -> None:
        self.result = result


def _local_uvw(frame: LocalFrame, pos: Vec3) -> LocalUVW:
    delta = pos - frame.origin
    u, v, w = (sum(a * b for a, b in zip(axis, delta, strict=True))
               for axis in (frame.u_axis, frame.v_axis, frame.w_axis))
    return u, v, w


def stage_decor(
    volume: Volume,
    frame: LocalFrame,
    steps: Sequence[StagingStep],
    *,
    ring_margin: int = DEFAULT_HALO_MARGIN,
    clearances: Sequence[ClearanceReservation | AABB] = (),
    constraints: PlacementConstraints | None = None,
    index: BlockIndex | None = None,
    host_coords: Iterable[Vec3] | None = None,
    source_id: str = "decor.staging",
    locked_positions: Iterable[Vec3] = (),
    on_staged: Callable[[Volume, Volume, AABB, Collection[Vec3]], None] | None = None,
) -> StagingResult:
    """局所 BlockVolume に合成し、全検査に通った差分だけを施工先に反映する。

    clearances と host_coords はワールド座標。支持体の省略時は隣接する既存材を使う。
    既存セルの属性と、接続・木口のみを直す周辺セルの source_id を維持する。
    locked_positions は先行する部品が固定した階段のワールド座標。
    on_staged には反映前に局所の施工前後、工程の範囲、明示配置座標を渡す。
    施工中に呼び出し元から volume を変更しないこと。
    """
    def fail(step_id: str, pos: Vec3 | None, code: str, detail: str) -> StagingResult:
        return StagingResult(failure=StagingFailure(
            step_id, _local_uvw(frame, pos) if pos is not None else None, code, detail,
        ))

    if not steps:
        return StagingResult()
    if not isinstance(source_id, str) or not source_id or ring_margin < 1:
        return fail(steps[0].step_id, None, "invalid_staging", "source_id と ring_margin の指定が無効です")

    def core_points() -> Iterable[Vec3]:
        for step in steps:
            yield from (frame.to_world(*uvw) for uvw in step.cells)
            if step.geometry is not None and (extent := step.geometry.field.bounds) is not None:
                yield extent.min
                yield extent.max

    core = AABB.from_points(core_points())
    if core is None:
        required = next((step for step in steps if step.required), None)
        if required is not None:
            return fail(required.step_id, None, "required_step_lost", "必須ステップの有効セルがありません")
        return StagingResult()

    ring = expand_region_with_halo(core, ring_margin)
    context = expand_region_with_halo(ring, DEFAULT_HALO_MARGIN)
    bounds = volume.region if isinstance(volume, RegionVolume) else volume._write_bounds
    if isinstance(volume, BlockVolume) and len(volume) < context.volume:
        positions = (pos for pos in volume.positions() if context.contains(pos))
    else:
        lo, hi = context.min, context.max
        if isinstance(volume, RegionVolume):
            lo = Vec3.max(lo, volume.region.min)
            hi = Vec3.min(hi, volume.region.max)
        positions = (
            Vec3(x, y, z)
            for y in range(lo.y, hi.y + 1)
            for z in range(lo.z, hi.z + 1)
            for x in range(lo.x, hi.x + 1)
        )
    stage = _copy_stage(volume, positions)
    idx = index if index is not None else default_block_index()
    rules = _effective_rules(constraints)
    boxes = _extract_clearance_boxes(clearances)
    inward = frame.w_axis * -1
    writers: dict[Vec3, str] = {}
    existing_locks = set(locked_positions)
    locks: set[Vec3] = set()
    adjustable_stairs: set[Vec3] = set()
    geometry_attrs: dict[Vec3, CellAttributes] = {}
    required_cells: list[tuple[str, Vec3, BlockState]] = []
    backings: dict[tuple[Vec3, bool], str] = {}
    backing_fills: list[tuple[str, Vec3, BlockState, BlockState]] = []

    for step in steps:
        if step.merge_mode not in ("error", "replace", "carve", "preserve_existing"):
            return fail(step.step_id, None, "invalid_merge_mode", "未定義の合成方法です")
        first_skipped = None
        accepted = False
        geometry = step.geometry

        def place_cell(pos: Vec3, state: BlockState, attrs: CellAttributes | None = None) -> None:
            nonlocal first_skipped, accepted
            uvw = _local_uvw(frame, pos)
            before = stage.get(pos)
            if step.merge_mode == "carve" and not _is_air(state):
                raise _RejectedCell(fail(step.step_id, pos, "invalid_carve", "切削ステップには空気を指定してください"))
            same = before == state
            if (step.merge_mode == "preserve_existing" and not same
                    and (pos in writers or not _is_air(before) or _protected(volume, pos, boxes))):
                if first_skipped is None:
                    first_skipped = pos
                return
            if not same and (pos in existing_locks or pos in locks or (pos in writers and step.merge_mode == "error")):
                raise _RejectedCell(fail(step.step_id, pos, "step_conflict", "先行ステップの状態と競合しています"))
            if bounds is not None and not bounds.contains(pos):
                raise _RejectedCell(fail(step.step_id, pos, "bounds", "装飾が施工範囲を超えています"))
            if not same and _protected(volume, pos, boxes):
                raise _RejectedCell(fail(step.step_id, pos, "clearance", "装飾が保護領域に重なっています"))

            accepted = True
            if step.required:
                required_cells.append((step.step_id, pos, state))
            if step.lock_stairs and state.id.endswith("_stairs"):
                locks.add(pos)
            if (geometry is not None and state.id.endswith("_stairs")
                    and pos not in locks and (not same or pos not in writers)):
                adjustable_stairs.add(pos)
            elif not same or geometry is None or pos in locks:
                adjustable_stairs.discard(pos)
            if step.require_backing:
                if step.backing_block is not None and uvw in step.backing_surfaces:
                    backing_fills.append((step.step_id, pos, state, step.backing_block))
                if uvw in step.backing_cells:
                    backings[pos, True] = step.step_id
                elif (uvw in step.backing_surfaces or _is_air(state)
                      or (geometry is not None and geometry.carve_only and not same)
                      or (_opaque(before, idx) and not _opaque(state, idx))):
                    if step.required_host_thickness > 1:
                        missing = _first_nonopaque(volume.get, pos, inward, step.required_host_thickness, idx)
                        if missing is not None:
                            raise _RejectedCell(fail(step.step_id, missing, "host_thickness", "彫り込みに必要な壁厚がありません"))
                    backings[pos, False] = step.step_id
            keep_existing = step.merge_mode == "preserve_existing" and not _is_air(before)
            if (attrs is not None and geometry is not None and not geometry.carve_only
                    and not keep_existing and pos not in existing_locks
                    and not _protected(volume, pos, boxes)):
                original_attrs = volume.attributes(pos)
                geometry_attrs[pos] = replace(original_attrs, role=attrs.role, element=attrs.element,
                                              face=attrs.face, axis_auto=attrs.axis_auto)
            elif geometry is None and not same:
                geometry_attrs.pop(pos, None)
            if not same or pos not in writers:
                stage.set(pos, state)
                writers[pos] = step.step_id

        try:
            if geometry is None:
                for uvw, state in step.cells.items():
                    place_cell(frame.to_world(*uvw), state)
            else:
                from worldforge.ir.shape_solver import VoxelShapeSolver

                VoxelShapeSolver(idx, constraints=rules).solve(
                    geometry.field, stage, geometry.block, source_id=source_id,
                    editable_source_ids=(None,), role=geometry.role, role_blocks=geometry.role_blocks,
                    face=_vec_to_direction(frame.w_axis), carve_only=geometry.carve_only,
                    preserve_host=geometry.preserve_host, require_placement=step.required,
                    excluded_shapes=geometry.excluded_shapes, family_connectors=geometry.family_connectors,
                    write_cell=place_cell,
                )
        except _RejectedCell as error:
            return error.result
        except WorldForgeError as error:
            return fail(step.step_id, None, "geometry", str(error))
        if step.required and not accepted:
            return fail(step.step_id, first_skipped, "required_step_lost", "必須ステップの有効セルがありません")

    if not writers:
        return StagingResult()
    for step_id, pos, surface, state in backing_fills:
        backing = pos + inward
        if stage.get(pos) != surface or backing in writers or _opaque(stage.get(backing), idx):
            continue
        if bounds is not None and not bounds.contains(backing):
            return fail(step_id, backing, "bounds", "自動裏打ちが施工範囲を超えています")
        if backing in existing_locks or _protected(volume, backing, boxes):
            return fail(step_id, backing, "clearance", "自動裏打ちが保護領域に重なっています")
        stage.set(backing, state)
        writers[backing] = step_id
    for pos, step_id in writers.items():
        state = stage.get(pos)
        assert state is not None
        record = idx.get(state.id)
        invalid = bool(state.properties) if _is_air(state) else record is None or any(
            value not in record.properties.get(key, ()) for key, value in state.properties
        )
        if invalid:
            return fail(step_id, pos, "constraints", "未登録のブロックまたは不正な状態です")

    merged = {pos: stage.get(pos) for pos in writers}
    for (pos, explicit), step_id in backings.items():
        if not explicit and _opaque(merged[pos], idx):
            continue
        backing = pos if explicit else pos + inward
        cause = step_id
        while backing in writers and _is_air(stage.get(backing)):
            cause = writers[backing]
            backing += inward
        if not _opaque(stage.get(backing) if context.contains(backing) else volume.get(backing), idx):
            return fail(writers.get(backing, cause), backing, "backing_breached",
                        f"{step_id} の彫り込みに不透過の裏打ちがありません")
    for step_id, pos, state in required_cells:
        if merged[pos] != state:
            return fail(step_id, pos, "required_step_lost", "必須セルが後続ステップで失われました")

    AutoStateLinker().apply(stage, target_bounds=ring)
    for pos, state in merged.items():
        if state is None or not state.id.endswith("_stairs"):
            continue
        resolved = stage.get(pos)
        assert resolved is not None
        keys = ("facing", "half") if pos in adjustable_stairs else ("shape", "facing", "half")
        if any(state.get(key) is not None and state.get(key) != resolved.get(key) for key in keys):
            return fail(writers[pos], pos, "stair_connection_mismatch", "要求した階段形状が実際の近傍で成立しません")

    direct_neighbors = {pos + delta: step_id for pos, step_id in writers.items() for delta in DIRECTIONS.values()}
    causes = {pos + delta: step_id for pos, step_id in direct_neighbors.items() for delta in DIRECTIONS.values()}
    causes.update(direct_neighbors)
    causes.update(writers)
    linked = {pos: causes.get(pos, steps[-1].step_id)
              for pos, state in stage if ring.contains(pos) and volume.get(pos) != state}
    linked.update(writers)
    affected = {pos + delta: step_id for pos, step_id in linked.items() for delta in DIRECTIONS.values()}
    affected.update(linked)
    for pos, step_id in affected.items():
        try:
            if pos in writers and not _is_air(state := stage.get(pos)):
                assert state is not None
                attrs = geometry_attrs.get(pos) or volume.attributes(pos)
                final = _orient_wood(state, attrs.role or "trim", _neighbors(stage, pos), frame, idx)
                if final != state:
                    stage.set(pos, final)
            elif (bark := _newly_exposed_bark(volume, stage.get, pos, idx)) is not None:
                if not ring.contains(pos):
                    return fail(step_id, pos, "wood_end", "ステージング領域外に露出する木口を保護できません")
                stage.set(pos, bark)
        except ValueError as error:
            return fail(step_id, pos, "wood_end", str(error))

    updates = {pos: state for pos, state in stage if ring.contains(pos) and (
        volume.get(pos) != state or (pos in geometry_attrs and geometry_attrs[pos] != volume.attributes(pos))
    )}
    for pos, state in updates.items():
        step_id = affected[pos]
        if pos in existing_locks:
            return fail(step_id, pos, "step_conflict", "先行部品の固定階段を更新できません")
        if bounds is not None and not bounds.contains(pos):
            return fail(step_id, pos, "bounds", "隣接セルの更新が施工範囲を超えています")
        if _protected(volume, pos, boxes):
            return fail(step_id, pos, "clearance", "隣接セルの更新が保護領域に重なっています")
    for pos, step_id in affected.items():
        state = stage.get(pos)
        if _is_air(state):
            continue
        assert state is not None
        rejection = _strict_rejection(state, _neighbors(stage, pos), idx, rules, check_double=pos in writers)
        if rejection is None:
            continue
        if pos not in updates and pos not in writers:
            before = _strict_rejection(state, _neighbors(volume, pos), idx, rules, check_double=False)
            if before == rejection:
                continue
        return fail(step_id, pos, *rejection)

    placed = {pos for pos in writers if not _is_air(stage.get(pos))}
    hosts = host_coords if host_coords is not None else (
        pos for pos in direct_neighbors.keys() - writers.keys() if not _is_air(volume.get(pos))
    )
    unsupported = strict_face_contact_support(stage, placed, hosts, idx)
    if unsupported:
        pos = unsupported[0]
        return fail(writers[pos], pos, "support", "16画素以上の接触で既存の支持体に到達できません")

    if on_staged is not None:
        baseline = _copy_stage(volume, stage.positions())
        on_staged(baseline, stage, core, writers.keys())

    for pos, state in updates.items():
        source = source_id if pos in writers else volume.source_id_at(pos)
        volume.set(pos, state, geometry_attrs.get(pos) or volume.attributes(pos), source_id=source)
    return StagingResult(tuple(updates), locked_stair_positions=frozenset(locks))
