"""装飾形状の生成、材質解決、アトミックな配置。"""

from __future__ import annotations

import hashlib
import random
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Literal

from worldforge.blockdata.index import BlockIndex, default_block_index
from worldforge.ir.auto_state import AutoStateLinker
from worldforge.ir.constraints import PlacementConstraints
from worldforge.ir.decor_staging import (
    _AIR,
    _AIR_IDS,
    _copy_stage,
    _effective_rules,
    _first_nonopaque,
    _neighbors,
    _newly_exposed_bark,
    _opaque,
    _orient_wood,
    _protected,
    _strict_rejection,
    resolve_ornament_palette as _resolve_staging_palette,
    strict_face_contact_support,
)
from worldforge.ir.micro_ops import MicroOpResult, _extract_clearance_boxes
from worldforge.ir.palette_resolver import ResolvedDecorPalette
from worldforge.ir.primitives import _vec_to_direction
from worldforge.ir.schema import ClearanceReservation, LocalFrame
from worldforge.model.block import BlockState
from worldforge.model.errors import WorldForgeError
from worldforge.model.transform import DIRECTIONS
from worldforge.model.vec import AABB, Vec3
from worldforge.storage.volume import RegionVolume, Volume

Family = Literal["profile", "relief", "sculpt", "pattern"]
Offset = tuple[int, int, int]

_MOTIFS = {
    "profile": ("overhang", "plinth", "cyma", "torus_band"),
    "relief": ("recessed", "raised", "coffered", "fluted", "boss_niche"),
}
_SIZES = {"profile": (7, 2), "relief": (7, 5), "pattern": (7, 5), "sculpt": (5, 4)}
_FACINGS = {"front": "south", "back": "north", "left": "west", "right": "east"}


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


def resolve_ornament_palette(
    spec: OrnamentSpec,
    *,
    roles: Mapping[str, str | BlockState] | ResolvedDecorPalette | None = None,
    base: BlockState | str = "minecraft:stone_bricks",
    index: BlockIndex | None = None,
    constraints: PlacementConstraints | None = None,
) -> dict[tuple[str, str], BlockState]:
    """装飾仕様に含まれる役割・形状ごとの材質を解決する。"""
    shapes: dict[str, set[str]] = {}
    for cell in spec.cells:
        if cell.shape != "air":
            shapes.setdefault(cell.role, set()).add(cell.shape)
    return _resolve_staging_palette(shapes, roles=roles, base=base, index=index, constraints=constraints)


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
    """局所仮配置を検証し、すべての検査が通った場合だけ元のボリュームへ反映する。

    状態が変わった隣接セルも配置結果に含め、その属性と source_id は保持する。
    """
    def fail(code: str, message: str, pos: Vec3 | None = None) -> OrnamentPlacementResult:
        skipped = (pos,) if code == "clearance" and pos is not None else ()
        return OrnamentPlacementResult(source_id, (), skipped_clearance_cells=skipped,
                                       failure=OrnamentFailure(code, message, pos))

    spec = synthesize_ornament(spec_or_intent) if isinstance(spec_or_intent, DecorIntent) else spec_or_intent
    idx = index if index is not None else default_block_index()
    effective_rules = _effective_rules(constraints)
    boxes = _extract_clearance_boxes(clearances or ())
    cells = {frame.to_world(c.du, c.dv, c.dw): c for c in spec.cells}
    if not cells or len(cells) != len(spec.cells):
        return fail("invalid_geometry", "装飾セルが空か、座標が重複しています")
    plane = spec.mount_plane_w
    bounds = volume.region if isinstance(volume, RegionVolume) else volume._write_bounds
    columns: dict[tuple[int, int], dict[int, OrnamentCell]] = {}
    unbacked_wall: set[Vec3] = set()
    for cell in spec.cells:
        if cell.dw <= plane or cell.is_backing:
            columns.setdefault((cell.du, cell.dv), {})[cell.dw] = cell
    for (u, v), column in columns.items():
        if all(w == plane and c.shape != "air" and not c.is_backing for w, c in column.items()):
            pos = frame.to_world(u, v, plane)
            if _opaque(volume.get(pos), idx):
                unbacked_wall.add(pos)
            continue
        backs = [w for w, c in column.items() if c.is_backing]
        if len(backs) != 1 or backs[0] >= plane or any(w < backs[0] for w in column):
            return fail("backing", "彫り込みの奥に裏打ちセルが必要です", frame.to_world(u, v, plane))
        depth = max(spec.required_host_thickness, plane - backs[0] + 1)
        front = frame.to_world(u, v, plane)
        missing = _first_nonopaque(volume.get, front, frame.w_axis * -1, depth, idx)
        if missing is not None:
            return fail("host_thickness", "彫り込みに必要な不透過の壁厚がありません", missing)

    for pos, cell in cells.items():
        if bounds is not None and not bounds.contains(pos):
            return fail("bounds", "装飾が施工範囲を越えています", pos)
        if _protected(volume, pos, boxes):
            return fail("clearance", "装飾が保護領域に重なっています", pos)
        old = volume.get(pos)
        if cell.dw > plane and old is not None and old.id not in _AIR_IDS:
            return fail("occupied", "装飾の突出先が塞がっています", pos)

    base = next((state for anchor in spec.support_anchors
                 if (state := volume.get(frame.to_world(*anchor))) is not None and state.id not in _AIR_IDS), None)
    if base is None:
        base = next((volume.get(pos) for pos in cells if pos in unbacked_wall), None)
    try:
        if isinstance(roles, Mapping) and "wall" in roles:
            wall = roles["wall"]
            wall = BlockState.parse(wall) if isinstance(wall, str) else wall
            if not _opaque(wall, idx) and any(cell.is_backing for cell in cells.values()):
                return fail("backing", "裏打ちには全6面が不透過のブロックが必要です")
        palette = resolve_ornament_palette(spec, roles=roles, base=base or "minecraft:stone_bricks",
                                           index=idx, constraints=effective_rules)
    except (ValueError, WorldForgeError) as error:
        return fail("palette", str(error))

    adjacent = {pos + delta for pos in cells for delta in DIRECTIONS.values()} - cells.keys()
    near = adjacent | {pos + delta for pos in adjacent for delta in DIRECTIONS.values()}
    probe = _copy_stage(volume, near - cells.keys())
    adjacent_existing = {pos: state for pos, state in probe if pos in adjacent and state.id not in _AIR_IDS}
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
    AutoStateLinker().apply(probe, target_positions=cells.keys() | adjacent_existing.keys())

    for pos, cell in cells.items():
        state = probe.get(pos)
        if state is not None and state.id.endswith(("_log", "_stem", "_wood", "_hyphae")):
            try:
                probe.set(pos, _orient_wood(state, cell.role, _neighbors(probe, pos), frame, idx))
            except ValueError as error:
                return fail("wood_end", str(error), pos)

    protected_ends: set[Vec3] = set()
    for pos in sorted(adjacent_existing, key=lambda point: (point.y, point.z, point.x)):
        try:
            state = _newly_exposed_bark(volume, probe.get, pos, idx)
        except ValueError as error:
            return fail("wood_end", str(error), pos)
        if state is not None:
            if (bounds is not None and not bounds.contains(pos)) or _protected(volume, pos, boxes):
                return fail("wood_end", "彫り込みで露出する既存材の木口を保護できません", pos)
            protected_ends.add(pos)
            probe.set(pos, state)

    adjacent_updates: dict[Vec3, BlockState] = {}
    for pos in sorted(adjacent_existing, key=lambda point: (point.y, point.z, point.x)):
        state = probe.get(pos)
        if state is None or state == adjacent_existing[pos]:
            continue
        if bounds is not None and not bounds.contains(pos):
            return fail("bounds", "隣接セルの接続更新が施工範囲を越えています", pos)
        if _protected(volume, pos, boxes):
            return fail("clearance", "隣接セルの接続更新が保護領域に重なっています", pos)
        if not effective_rules.allows_candidate(state, idx, neighbors=_neighbors(probe, pos)):
            if pos in protected_ends:
                return fail("wood_end", "既存材の木口を覆える側面材が配置制約に違反しています", pos)
            return fail("constraints", "隣接セルが接続後の配置制約に違反しています", pos)
        adjacent_updates[pos] = state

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
        rejection = _strict_rejection(state, _neighbors(probe, pos), idx, effective_rules,
                                      explicit=cell.role in explicit_roles)
        if rejection is not None:
            return fail(*rejection, pos)
        if cell.is_backing and not _opaque(state, idx):
            return fail("backing", "裏打ちには全6面が不透過のブロックが必要です", pos)
        if pos in unbacked_wall and not _opaque(state, idx):
            return fail("backing", "裏打ちのない壁面の置換には全6面が不透過のブロックが必要です", pos)
        placed[pos] = state

    plane_pos = frame.to_world(0, 0, plane)
    hosts = {pos for pos in adjacent_existing
             if sum(a * b for a, b in zip(pos - plane_pos, frame.w_axis, strict=True)) <= 0}
    unsupported = set(strict_face_contact_support(probe, placed, hosts, idx))
    for pos in placed:
        if pos in unsupported:
            return fail("support", "16画素以上の接触を通じて既設のホストに到達できません", pos)

    face = _vec_to_direction(frame.w_axis)
    for pos, cell in cells.items():
        attrs = volume.attributes(pos)
        volume.set(pos, placed.get(pos, _AIR), replace(attrs, role=cell.role, face=face), source_id=source_id)
    for pos, state in adjacent_updates.items():
        volume.set(pos, state, volume.attributes(pos), source_id=volume.source_id_at(pos))
    return OrnamentPlacementResult(source_id, (*placed, *adjacent_updates), tuple(carved))


from worldforge.ir import ornament_pattern, ornament_sculpt  # noqa: E402
from worldforge.ir import ornament_profile as _ornament_profile  # noqa: E402, F401

_MOTIFS.update(sculpt=ornament_sculpt.SCULPT_MOTIFS, pattern=ornament_pattern.PATTERN_MOTIFS)
