"""装飾形状の生成、材質解決、アトミックな配置。"""

from __future__ import annotations

import hashlib
import math
import random
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Literal

from worldforge.blockdata.geometry import contact_pixels
from worldforge.blockdata.index import BlockIndex, default_block_index
from worldforge.contracts.types import OPPOSITE_FACE
from worldforge.ir.auto_state import AutoStateLinker
from worldforge.ir.constraints import PlacementConstraints
from worldforge.ir.micro_ops import MicroOpResult, _extract_clearance_boxes, _in_clearances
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
from worldforge.ir.shape_solver import _trapdoor_backing_face
from worldforge.model.block import BlockState
from worldforge.model.errors import WorldForgeError
from worldforge.model.transform import DIRECTIONS
from worldforge.model.vec import AABB, Vec3
from worldforge.storage.volume import BlockVolume, RegionVolume, Volume

Family = Literal["profile", "relief", "sculpt", "pattern"]
Offset = tuple[int, int, int]

_MOTIFS = {
    "profile": ("overhang", "plinth", "cyma", "torus_band"),
    "relief": ("recessed", "raised", "coffered", "fluted", "boss_niche"),
}
_SIZES = {"profile": (7, 2), "relief": (7, 5), "pattern": (7, 5), "sculpt": (5, 4)}
_STRICT = PlacementConstraints(
    survival_obtainable_only=True,
    survival_constructible_only=True,
    normal_placement_only=True,
    survival_state_only=True,
    respect_physics=True,
)
_AIR = BlockState.of("air")
_AIR_IDS = {"minecraft:air", "minecraft:cave_air", "minecraft:void_air"}
_CONNECTORS = ("_wall", "_fence", "_bars", "_pane", "_chain")
_FACINGS = {"front": "south", "back": "north", "left": "west", "right": "east"}
_AXIS_FACES = {"x": ("east", "west"), "y": ("up", "down"), "z": ("north", "south")}


@dataclass(frozen=True, slots=True)
class DecorIntent:
    """装飾単体の形状要求。寸法は局所平面上の幅と高さ。"""

    family: Family
    motif: str = "auto"
    density: float = 0.5
    depth: int | None = None
    symmetry: Literal["auto", "mirror", "rotational", "glide", "asymmetric_left", "asymmetric_right"] = "auto"
    rhythm: Literal["auto", "continuous", "dentil", "spaced"] = "auto"
    relief_mode: Literal["auto", "flat_inlay", "bas_relief", "carved"] = "auto"
    seed: int = 0
    size: tuple[int, int] | None = None


@dataclass(frozen=True, slots=True)
class OrnamentCell:
    """局所座標の形状と材質の役割。air は既存セルの切り抜きを指す。"""

    du: int
    dv: int
    dw: int
    shape: Literal["full", "stairs", "slab_bottom", "slab_top", "air"]
    role: Literal["wall", "secondary", "trim", "accent"]
    facing_local: Literal["front", "back", "left", "right"] | None = None
    half: Literal["bottom", "top"] | None = None
    is_backing: bool = False
    is_primary: bool = True


@dataclass(frozen=True, slots=True)
class OrnamentSpec:
    """配置前の装飾形状。支持アンカーは既存ホストを探す局所位置。"""

    intent: DecorIntent
    nominal_size: tuple[int, int]
    local_bounds: tuple[tuple[int, int], tuple[int, int], tuple[int, int]]
    mount_plane_w: int
    required_host_thickness: int
    support_anchors: tuple[Offset, ...]
    cells: tuple[OrnamentCell, ...]
    metadata: tuple[tuple[str, str | int], ...] = ()


@dataclass(frozen=True, slots=True)
class OrnamentFailure:
    code: str
    message: str
    position: Vec3 | None = None


@dataclass(frozen=True, slots=True)
class OrnamentPlacementResult(MicroOpResult):
    """仮配置が失敗した場合、失敗理由を保持し配置・切り抜き座標は空とする。"""

    failure: OrnamentFailure | None = None


def deterministic_rng(intent_or_tag: DecorIntent | str, seed: int) -> random.Random:
    """プロセスをまたいで再現できる乱数列を返す。"""
    digest = hashlib.sha256(f"{intent_or_tag!r}\0{seed}".encode("utf-8")).digest()
    return random.Random(int.from_bytes(digest, "big"))


def normalize_intent(intent: DecorIntent) -> DecorIntent:
    """利用できない指定を ValueError で拒否し、モチーフと基準寸法を確定する。"""
    if intent.family not in tuple(_SIZES):
        raise ValueError(f"不明な装飾系統です: {intent.family!r}")
    if not isinstance(intent.motif, str) or not intent.motif.strip():
        raise ValueError("motif には空でない名前が必要です")
    motifs = _MOTIFS[intent.family]
    inlay_alias = intent.family == "pattern" and intent.motif == "flat_inlay"
    if not inlay_alias and intent.motif not in ("auto", *motifs):
        raise ValueError(f"{intent.family} で使えないモチーフです: {intent.motif!r}")
    if type(intent.density) not in (int, float) or not 0 <= intent.density <= 1:
        raise ValueError("density は 0 以上 1 以下が必要です")
    if intent.depth is not None and (type(intent.depth) is not int or not 0 <= intent.depth <= 2):
        raise ValueError("depth は 0、1、2 または None が必要です")
    if type(intent.seed) is not int:
        raise ValueError("seed は整数が必要です")
    if intent.symmetry not in ("auto", "mirror", "rotational", "glide", "asymmetric_left", "asymmetric_right"):
        raise ValueError(f"不明な対称性です: {intent.symmetry!r}")
    if intent.rhythm not in ("auto", "continuous", "dentil", "spaced"):
        raise ValueError(f"不明なリズムです: {intent.rhythm!r}")
    if intent.relief_mode not in ("auto", "flat_inlay", "bas_relief", "carved"):
        raise ValueError(f"不明な彫り方です: {intent.relief_mode!r}")
    mode = intent.relief_mode
    if inlay_alias and mode == "auto":
        mode = "flat_inlay"
    if mode == "flat_inlay":
        if intent.family != "pattern" or intent.depth not in (None, 0):
            raise ValueError("flat_inlay は pattern の深さ 0 専用です")
    elif intent.depth == 0:
        raise ValueError("深さ 0 には pattern の flat_inlay が必要です")
    if intent.family in ("profile", "sculpt") and mode != "auto":
        raise ValueError(f"{intent.family} には relief_mode を指定できません")
    if inlay_alias and mode != "flat_inlay":
        raise ValueError("flat_inlay モチーフには flat_inlay の彫り方が必要です")
    motif = intent.motif
    if motif == "auto" or inlay_alias:
        choices = motifs
        if intent.family == "relief" and mode == "bas_relief":
            choices = ("raised", "coffered", "boss_niche")
        motif = deterministic_rng(f"{intent.family}.motif", intent.seed).choice(choices)
    if mode == "bas_relief" and intent.family == "relief" and motif == "recessed":
        raise ValueError("recessed には彫り込みが必要です")
    size = intent.size
    if size is None:
        size = _SIZES[intent.family]
        if intent.family == "sculpt" and intent.motif != "auto":
            if motif in ("corbel", "bracket"):
                size = (3, 3)
            else:
                size = (5, 5)
    elif not isinstance(size, tuple) or len(size) != 2 or any(type(n) is not int or n < 1 for n in size):
        raise ValueError("size は正の整数の組が必要です")
    return replace(intent, motif=motif, size=size, relief_mode=mode, depth=0 if mode == "flat_inlay" else intent.depth)


_GENERATORS: dict[Family, Callable[[DecorIntent], OrnamentSpec]] = {}


def register_ornament_generator(family: Family, fn: Callable[[DecorIntent], OrnamentSpec]) -> None:
    """系統の生成関数を登録する。同じ関数での再登録を許す。"""
    if family not in tuple(_SIZES) or not callable(fn):
        raise ValueError(f"無効な装飾生成器です: {family!r}")
    if family in _GENERATORS and _GENERATORS[family] is not fn:
        raise ValueError(f"装飾生成器は登録済みです: {family}")
    _GENERATORS[family] = fn


def get_ornament_generator(family: Family) -> Callable[[DecorIntent], OrnamentSpec]:
    """登録先を返す。未登録の系統は ValueError とする。"""
    if family not in _GENERATORS:
        raise ValueError(f"装飾生成器が登録されていません: {family!r}")
    return _GENERATORS[family]


def synthesize_ornament(intent: DecorIntent) -> OrnamentSpec:
    """正規化した要求から、配置先と独立した装飾形状を生成する。"""
    normalized = normalize_intent(intent)
    return get_ornament_generator(normalized.family)(normalized)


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
    spec: OrnamentSpec,
    *,
    roles: Mapping[str, str | BlockState] | ResolvedDecorPalette | None = None,
    base: BlockState | str = "minecraft:stone_bricks",
    index: BlockIndex | None = None,
    constraints: PlacementConstraints | None = None,
) -> dict[tuple[str, str], BlockState]:
    """役割と形状ごとの材質を解決する。明示ロールの派生不足は ValueError とする。

    木目の向きと木口の保護は、隣接状態が揃う配置時に確定する。
    """
    idx = index if index is not None else default_block_index()
    rules = constraints if constraints is not None else _STRICT
    raw_roles = {"trim": roles.trim, "accent": roles.accent} if isinstance(roles, ResolvedDecorPalette) else roles or {}
    explicit = {role: BlockState.parse(value) if isinstance(value, str) else value for role, value in raw_roles.items()}
    fallback = BlockState.parse(base) if isinstance(base, str) else base
    wall = explicit.get("wall", fallback)
    result: dict[tuple[str, str], BlockState] = {}
    shapes_by_role: dict[str, set[str]] = {}
    for cell in spec.cells:
        if cell.shape != "air":
            shapes_by_role.setdefault(cell.role, set()).add(cell.shape)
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
            candidates = []
            for rec in idx._records:
                if rec.shape != "full" or is_non_architectural_palette_candidate(rec):
                    continue
                if contrasting and rec.block_id.endswith(("_log", "_stem")):
                    continue
                base_candidate = _STRICT.copper_variant(BlockState.of(rec.block_id), idx)
                if any(
                    (variant := _variant(base_candidate, kind, idx)) is None
                    or not rules.allows_candidate(_STRICT.copper_variant(variant, idx), idx)
                    for kind in kinds
                ):
                    continue
                mix = compute_mixing_compatibility(wall, base_candidate, idx, face="south")
                if contrasting:
                    if not mix.compatible or wall_profile is None:
                        continue
                    profile = resolve_visual_profile(base_candidate, idx, face="south")
                    if profile is None or not _contrasts(wall_profile, profile):
                        continue
                lab = rec.face_oklab.get("side")
                distance = sum((a - b) ** 2 for a, b in zip(wall_lab, lab)) if wall_lab and lab else float("inf")
                group = validate_layer_group_mixing((*selected, base_candidate), idx, face="south") if selected else None
                rank = (group.compatible if group else mix.compatible, mix.compatible, mix.score, -distance)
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
            if state.id in rules.denied_blocks or rules.denied_tags & idx.block_tags_for(state.id):
                raise ValueError(f"{role} の素材 {state.id} は配置制約で禁止されています")
            result[role, shape] = _STRICT.copper_variant(state, idx)
    return result


def _opaque(state: BlockState | None, index: BlockIndex) -> bool:
    if state is None or state.id in _AIR_IDS:
        return False
    record = index.get(state.id)
    if record is None or record.translucent or record.has_cutout:
        return False
    shape = index.visual_shape(state)
    return all(shape.face_pixel_count(face) == 256 for face in DIRECTIONS)


def _neighbors(volume: Volume, pos: Vec3) -> dict[str, BlockState]:
    return {
        face: state for face, delta in DIRECTIONS.items()
        if (state := volume.get(pos + delta)) is not None and state.id not in _AIR_IDS
    }


def _orient_wood(
    state: BlockState, cell: OrnamentCell, neighbors: Mapping[str, BlockState],
    frame: LocalFrame, index: BlockIndex,
) -> BlockState:
    if not state.id.endswith(("_log", "_stem", "_wood", "_hyphae")):
        return state
    shape = index.visual_shape(state)
    exposed = {
        face: pixels - (contact_pixels(shape, face, index.visual_shape(neighbors[face])) if face in neighbors else 0)
        for face in DIRECTIONS if (pixels := shape.face_pixel_count(face))
    }
    facing = _vec_to_direction(frame.w_axis)
    axis = state.get("axis")
    if axis is None:
        tangent = "z" if frame.u_axis.z else "x"
        context = OrientationContext(cell.role, (facing,), exposed, long_horiz_axis=tangent, span_axis=tangent)
        axis = evaluate_axis_orientation(state, context, index).chosen_axis
    if axis not in _AXIS_FACES:
        return state
    if state.id.endswith(("_log", "_stem")) and any(exposed.get(face, 0) for face in _AXIS_FACES[axis]):
        sibling = find_six_sided_sibling(state.id, index)
        if sibling is None or not sibling.endswith(("_wood", "_hyphae")):
            raise ValueError(f"{state.id} の露出木口を覆える側面材がありません")
        state = BlockState(sibling, state.properties)
    return state.with_property("axis", axis)


def place_ornament(
    volume: Volume,
    frame: LocalFrame,
    spec_or_intent: OrnamentSpec | DecorIntent,
    *,
    roles: Mapping[str, str | BlockState] | ResolvedDecorPalette | None = None,
    clearances: Sequence[ClearanceReservation | AABB] | None = None,
    constraints: PlacementConstraints | None = None,
    index: BlockIndex | None = None,
    source_id: str = "decor.ornament",
) -> OrnamentPlacementResult:
    """局所仮配置を検証し、すべての検査が通った場合だけ元のボリュームへ反映する。"""
    def fail(code: str, message: str, pos: Vec3 | None = None) -> OrnamentPlacementResult:
        skipped = (pos,) if code == "clearance" and pos is not None else ()
        return OrnamentPlacementResult(source_id, (), skipped_clearance_cells=skipped,
                                       failure=OrnamentFailure(code, message, pos))

    spec = synthesize_ornament(spec_or_intent) if isinstance(spec_or_intent, DecorIntent) else spec_or_intent
    idx = index if index is not None else default_block_index()
    rules = constraints if constraints is not None else _STRICT
    boxes = _extract_clearance_boxes(clearances or ())
    cells = {frame.to_world(c.du, c.dv, c.dw): c for c in spec.cells}
    if not cells or len(cells) != len(spec.cells):
        return fail("invalid_geometry", "装飾セルが空か、座標が重複しています")
    plane = spec.mount_plane_w
    bounds = volume.region if isinstance(volume, RegionVolume) else volume._write_bounds
    columns: dict[tuple[int, int], dict[int, OrnamentCell]] = {}
    for cell in spec.cells:
        if cell.dw <= plane or cell.is_backing:
            columns.setdefault((cell.du, cell.dv), {})[cell.dw] = cell
    for (u, v), column in columns.items():
        if all(w == plane and c.shape != "air" and not c.is_backing for w, c in column.items()):
            continue
        backs = [w for w, c in column.items() if c.is_backing]
        if len(backs) != 1 or backs[0] >= plane or any(w < backs[0] for w in column):
            return fail("backing", "彫り込みの奥に裏打ちセルが必要です", frame.to_world(u, v, plane))
        depth = max(spec.required_host_thickness, plane - backs[0] + 1)
        for offset in range(depth):
            pos = frame.to_world(u, v, plane - offset)
            if not _opaque(volume.get(pos), idx):
                return fail("host_thickness", "彫り込みに必要な不透過の壁厚がありません", pos)

    for pos, cell in cells.items():
        if bounds is not None and not bounds.contains(pos):
            return fail("bounds", "装飾が施工範囲を越えています", pos)
        if _in_clearances(pos, boxes) or volume.attributes(pos).reserved:
            return fail("clearance", "装飾が保護領域に重なっています", pos)
        old = volume.get(pos)
        if cell.dw > plane and old is not None and old.id not in _AIR_IDS:
            return fail("occupied", "装飾の突出先が塞がっています", pos)

    base = next((state for anchor in spec.support_anchors
                 if (state := volume.get(frame.to_world(*anchor))) is not None and state.id not in _AIR_IDS), None)
    try:
        if isinstance(roles, Mapping) and "wall" in roles:
            wall = roles["wall"]
            wall = BlockState.parse(wall) if isinstance(wall, str) else wall
            if not _opaque(wall, idx) and any(cell.is_backing for cell in cells.values()):
                return fail("backing", "裏打ちには全6面が不透過のブロックが必要です")
        palette = resolve_ornament_palette(spec, roles=roles, base=base or "minecraft:stone_bricks",
                                           index=idx, constraints=rules)
    except (ValueError, WorldForgeError) as error:
        return fail("palette", str(error))

    near = set(cells)
    for _ in range(2):
        near.update({pos + delta for pos in near for delta in DIRECTIONS.values()})
    probe = BlockVolume()
    for pos in near - cells.keys():
        if (state := volume.get(pos)) is not None and state.id not in _AIR_IDS:
            probe.set(pos, state)
    for pos, cell in cells.items():
        state = _AIR
        if cell.shape != "air":
            state = palette[cell.role, cell.shape]
            if cell.shape == "stairs":
                state = state.with_defaults({
                    "half": cell.half or "bottom",
                    "facing": _FACINGS[cell.facing_local or "back"],
                    "shape": "straight",
                })
            elif cell.shape.startswith("slab_"):
                state = state.with_defaults({"type": cell.shape.removeprefix("slab_")})
            state = frame.transform_state(state)
        probe.set(pos, state)
    AutoStateLinker().apply(probe, target_positions=cells.keys())

    for pos, cell in cells.items():
        state = probe.get(pos)
        if state is not None and state.id.endswith(("_log", "_stem", "_wood", "_hyphae")):
            try:
                probe.set(pos, _orient_wood(state, cell, _neighbors(probe, pos), frame, idx))
            except ValueError as error:
                return fail("wood_end", str(error), pos)

    protected_ends: dict[Vec3, BlockState] = {}
    for pos in cells:
        previous = volume.get(pos)
        if previous is None or previous.id in _AIR_IDS:
            continue
        after = probe.get(pos)
        for face, delta in DIRECTIONS.items():
            neighbor_pos = pos + delta
            if neighbor_pos in cells or neighbor_pos in protected_ends:
                continue
            neighbor = probe.get(neighbor_pos)
            if neighbor is None or not neighbor.id.endswith(("_log", "_stem")):
                continue
            axis = neighbor.get("axis") or "y"
            opposite = OPPOSITE_FACE[face]
            if opposite not in _AXIS_FACES.get(axis, ()):
                continue
            shape = idx.visual_shape(neighbor)
            if (contact_pixels(shape, opposite, idx.visual_shape(previous)) != shape.face_pixel_count(opposite)
                    or contact_pixels(shape, opposite, idx.visual_shape(after)) == shape.face_pixel_count(opposite)):
                continue
            sibling = find_six_sided_sibling(neighbor.id, idx)
            if (sibling is None or (bounds is not None and not bounds.contains(neighbor_pos))
                    or _in_clearances(neighbor_pos, boxes)
                    or volume.attributes(neighbor_pos).reserved):
                return fail("wood_end", "彫り込みで露出する既存材の木口を保護できません", neighbor_pos)
            replacement = BlockState(sibling, neighbor.properties)
            if not rules.allows_candidate(replacement, idx, neighbors=_neighbors(probe, neighbor_pos)):
                return fail("wood_end", "既存材の木口を覆える側面材が配置制約に違反しています", neighbor_pos)
            protected_ends[neighbor_pos] = replacement

    placed: dict[Vec3, BlockState] = {}
    carved: list[Vec3] = []
    explicit_roles = {"trim", "accent"} if isinstance(roles, ResolvedDecorPalette) else set(roles or ())
    for pos, cell in cells.items():
        state = probe.get(pos)
        if state is None or state.id in _AIR_IDS:
            if cell.shape != "air" or cell.is_backing:
                return fail("missing_cell", "装飾形状のセルが欠けています", pos)
            carved.append(pos)
            continue
        neighbors = _neighbors(probe, pos)
        record = idx.get(state.id)
        if record is None:
            return fail("constraints", "未登録のブロックです", pos)
        resolved = state.with_defaults(record.default_properties)
        if record.shape == "slab" and resolved.get("type") == "double":
            return fail("double_slab", "二重ハーフブロックは配置できません", pos)
        if (state.id.endswith(_CONNECTORS) or state.id == "minecraft:chain") and cell.role not in explicit_roles:
            return fail("implicit_connector", "接続部品には明示の材質指定が必要です", pos)
        if record.shape == "trapdoor" and record.has_cutout:
            face = _trapdoor_backing_face(resolved)
            backing = neighbors.get(face)
            backing_record = idx.get(backing.id) if backing is not None else None
            if (backing_record is None or backing_record.translucent or backing_record.has_cutout
                    or idx.visual_shape(backing).face_pixel_count(OPPOSITE_FACE[face]) != 256):
                return fail("trapdoor_backing", "切り抜きトラップドアに不透過の裏面が必要です", pos)
        if not rules.allows_candidate(state, idx, neighbors=neighbors):
            return fail("constraints", "接続後の状態が配置制約に違反しています", pos)
        if cell.is_backing and not _opaque(state, idx):
            return fail("backing", "裏打ちには全6面が不透過のブロックが必要です", pos)
        placed[pos] = state

    # 既存ホストとの接触を起点に、配置セルだけをたどる。
    queue: deque[Vec3] = deque()
    plane_pos = frame.to_world(0, 0, plane)
    for pos, state in placed.items():
        for face, delta in DIRECTIONS.items():
            neighbor_pos = pos + delta
            offset = neighbor_pos - plane_pos
            w = offset.x * frame.w_axis.x + offset.y * frame.w_axis.y + offset.z * frame.w_axis.z
            neighbor = probe.get(neighbor_pos)
            if (w <= 0 and neighbor_pos not in cells and neighbor is not None
                    and contact_pixels(idx.visual_shape(state), face, idx.visual_shape(neighbor)) >= 16):
                queue.append(pos)
                break
    supported = set(queue)
    while queue:
        pos = queue.popleft()
        for face, delta in DIRECTIONS.items():
            adjacent = pos + delta
            if adjacent in placed and adjacent not in supported and contact_pixels(
                idx.visual_shape(placed[pos]), face, idx.visual_shape(placed[adjacent]),
            ) >= 16:
                supported.add(adjacent)
                queue.append(adjacent)
    for pos in placed:
        if pos not in supported:
            return fail("support", "16画素以上の接触を通じて既存のホストに到達できません", pos)

    face = _vec_to_direction(frame.w_axis)
    for pos, cell in cells.items():
        attrs = volume.attributes(pos)
        volume.set(pos, placed.get(pos, _AIR), replace(attrs, role=cell.role, face=face), source_id=source_id)
    for pos, state in protected_ends.items():
        volume.set(pos, state, volume.attributes(pos), source_id=volume.source_id_at(pos))
    return OrnamentPlacementResult(source_id, (*placed, *protected_ends), tuple(carved))


from worldforge.ir import ornament_pattern, ornament_sculpt  # noqa: E402
from worldforge.ir import ornament_profile as _ornament_profile  # noqa: E402, F401

_MOTIFS.update(sculpt=ornament_sculpt.SCULPT_MOTIFS, pattern=ornament_pattern.PATTERN_MOTIFS)
