"""確定済みの外殻を水平輪郭に沿って装飾する。"""

from __future__ import annotations

import math
from bisect import bisect_left
from collections import defaultdict, deque
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import lru_cache
from typing import Any

from worldforge.blockdata.geometry import contact_pixels
from worldforge.blockdata.index import BlockIndex, default_block_index
from worldforge.ir.constraints import PlacementConstraints
from worldforge.ir.micro_ops import (
    MicroOpResult,
    ProfileElement,
    _is_full_opaque,
    _line_canonical_facing,
    _prepare_states,
    _resolve_shaped_block,
)
from worldforge.ir.normalizer import make_wall_frame
from worldforge.ir.palette_resolver import validate_layer_group_mixing
from worldforge.ir.parts import resolve_role_block
from worldforge.ir.schema import ClearanceReservation
from worldforge.model.block import BlockState
from worldforge.model.errors import WorldForgeError
from worldforge.model.transform import DIRECTIONS, Transform
from worldforge.model.vec import AABB, Vec3
from worldforge.storage.volume import BlockVolume, CellAttributes
from worldforge.verify.contact import is_air_state

_FACES = ("east", "south", "west", "north")
_XZ = ((1, 0), (0, 1), (-1, 0), (0, -1))
_VERTICES = ((1, 0), (1, 1), (0, 1), (0, 0))
_CONTACT_FACES = {delta: face for face, delta in DIRECTIONS.items()}
_AIR = BlockState.of("minecraft:air")
_ACCENT = "minecraft:chiseled_stone_bricks"
_BAND_DEFAULTS = (_ACCENT, "minecraft:spruce_planks", "minecraft:oak_wood")


@dataclass(frozen=True, slots=True)
class _Face:
    x: int
    z: int
    side: int

    def start(self) -> tuple[int, int]:
        dx, dz = _VERTICES[self.side]
        return self.x + dx, self.z + dz

    def end(self) -> tuple[int, int]:
        dx, dz = _VERTICES[(self.side + 1) % 4]
        return self.x + dx, self.z + dz

    def pos(self, y: int) -> Vec3:
        return Vec3(self.x, y, self.z)

    @property
    def normal(self) -> str:
        return _FACES[self.side]


def _outer_loops(cells: set[tuple[int, int]]) -> list[list[_Face]]:
    """各外周を時計回りに追跡する。穴は逆巻きになり、角では同じセルの面を区別する。"""
    starts: dict[tuple[int, int], dict[int, _Face]] = defaultdict(dict)
    remaining = {}
    for x, z in sorted(cells):
        for side, (dx, dz) in enumerate(_XZ):
            if (x + dx, z + dz) not in cells:
                face = _Face(x, z, side)
                starts[face.start()][side] = face
                remaining[face] = None

    loops = []
    while remaining:
        face = first = next(iter(remaining))
        loop = []
        area = 0
        while True:
            del remaining[face]
            loop.append(face)
            x0, z0 = face.start()
            x1, z1 = face.end()
            area += x0 * z1 - x1 * z0
            outgoing = starts[x1, z1]
            # 頂点だけで接する別の外周へ渡らないよう、右折を優先する。
            face = next(outgoing[side] for turn in (1, 0, -1)
                        if (side := (face.side + turn) % 4) in outgoing)
            if face == first:
                break
        if area > 0:
            loops.append(loop)
    return loops


def _footprint(loops: Sequence[Sequence[_Face]]) -> dict[int, tuple[tuple[int, int], ...]]:
    rows: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for loop in loops:
        crossings: dict[int, list[int]] = defaultdict(list)
        for face in loop:
            if face.side in (0, 2):
                crossings[face.z].append(face.start()[0])
        for z, cuts in crossings.items():
            cuts.sort()
            rows[z].extend(zip(cuts[::2], cuts[1::2], strict=True))
    return {z: tuple(spans) for z, spans in rows.items()}


def _inside(rows: Mapping[int, Sequence[tuple[int, int]]], pos: Vec3) -> bool:
    return any(left <= pos.x < right for left, right in rows.get(pos.z, ()))


def _overlap(a: Mapping[int, Sequence[tuple[int, int]]], b: Mapping[int, Sequence[tuple[int, int]]]) -> bool:
    return any(max(l, x) < min(r, y) for z, spans in a.items() for l, r in spans for x, y in b.get(z, ()))


def _missing_section_refs(
    cells: Mapping[int, set[tuple[int, int]]],
    footprints: Mapping[int, Mapping[int, Sequence[tuple[int, int]]]],
) -> dict[int, int]:
    """欠損で室内が外周の外に出た断面に、直近の閉じた同形断面を対応づける。"""
    levels: dict[frozenset[tuple[int, int]], list[int]] = defaultdict(list)
    for y, section in sorted(cells.items()):
        if section:
            levels[frozenset(section)].append(y)
    enclosed = {
        section: ys for section, ys in levels.items()
        if sum(r - l for spans in footprints[ys[0]].values() for l, r in spans) > len(section)
    }
    result = {}
    for section, ys in levels.items():
        rows = footprints[ys[0]]
        choices = []
        for reference, candidates in enclosed.items():
            if not section < reference:
                continue
            if any(
                (x, z) not in reference and not any(a <= x < b for a, b in rows.get(z, ()))
                for z, spans in footprints[candidates[0]].items() for l, r in spans for x in range(l, r)
            ):
                choices.append(candidates)
        for y in ys:
            closest = []
            for candidates in choices:
                i = bisect_left(candidates, y)
                closest.extend(candidates[max(0, i - 1):i + 1])
            if closest:
                result[y] = min(closest, key=lambda ref: (abs(ref - y), ref))
    return result


def _bearings(loop: Sequence[_Face]) -> list[tuple[float, float]]:
    # セル中心間で計算し、外殻形状が回転済みでも角度は常にワールド方位を使う。
    cx = (min(f.x for f in loop) + max(f.x for f in loop)) / 2
    cz = (min(f.z for f in loop) + max(f.z for f in loop)) / 2
    result = []
    for face in loop:
        dx, dz = _XZ[face.side]
        x, z = face.x - cx + dx / 2, face.z - cz + dz / 2
        result.append((math.degrees(math.atan2(z, x)), x * x + z * z))
    return result


def _at_angle(bearings: Sequence[tuple[float, float]], angle: float, direction: int) -> int:
    def key(i: int) -> tuple[float, float, float]:
        bearing, radius = bearings[i]
        diff = round((bearing - angle + 180) % 360 - 180, 10)
        return abs(diff), -radius, -direction * diff

    return min(range(len(bearings)), key=key)


@lru_cache(maxsize=128)
def _compatible(old: str, new: str, index: BlockIndex) -> bool:
    return validate_layer_group_mixing((old, new), index).compatible


def _band_state(
    old: BlockState, candidates: Sequence[BlockState], index: BlockIndex, constraints: PlacementConstraints,
    *, require_mixing: bool = True,
) -> BlockState | None:
    for candidate in candidates:
        state = constraints.copper_variant(candidate, index)
        if state.id == old.id or not _is_full_opaque(state, index):
            continue
        if require_mixing and not _compatible(old.id, state.id, index):
            continue
        record = index.get(state.id)
        if old.get("axis") is not None and "axis" in record.default_properties:
            state = state.with_property("axis", old.get("axis"))
        return state
    return None


def spiral_wrap(
    volume: BlockVolume,
    shell: Collection[Vec3],
    *,
    outline: set[tuple[int, int]] | None = None,
    target_sources: Collection[str] = (),
    clearances: Sequence[ClearanceReservation] = (),
    locked_positions: Collection[Vec3] = (),
    constraints: PlacementConstraints | None = None,
    roles: Mapping[str, str] | None = None,
    mirrored: bool = False,
    source_id: str = "decor.spiral_wrap",
    style: str = "band",
    direction: str = "cw",
    total_twist_deg: float | None = None,
    pitch: float | None = None,
    strands: int = 1,
    band_width: int = 1,
    start_angle_deg: float = 0.0,
    y_margin_bottom: int = 0,
    y_margin_top: int = 0,
    profile: Sequence[Mapping[str, Any]] | None = None,
) -> MicroOpResult:
    """検証済み入力で外殻を装飾する。候補全体の安全性を確認した後にボリュームへ反映する。"""
    index = default_block_index()
    constraints = replace(constraints or PlacementConstraints(), use_degrading_blocks=False)
    roles = roles or {}
    cells: dict[int, set[tuple[int, int]]] = defaultdict(set)
    for pos in shell:
        if not is_air_state(volume.get(pos)):
            cells[pos.y].add((pos.x, pos.z))
    if not cells:
        raise WorldForgeError(f"{source_id} に生成済み外壁がありません")
    y_min, y_max = min(cells), max(cells)
    bottom, top = y_min + y_margin_bottom, y_max - y_margin_top
    if bottom >= top:
        raise WorldForgeError(f"{source_id} の有効高さは2セル以上が必要です")

    if outline is None:
        # 呼び出し元が開口前の外殻を保持していれば、その座標で輪郭を復元する。
        for pos in shell:
            if y_min <= pos.y <= y_max:
                cells[pos.y].add((pos.x, pos.z))

    points: set[Vec3] = set()
    boxes: dict[int, list[AABB]] = defaultdict(list)
    columns = set().union(*cells.values()) if outline is None and clearances else set()
    for clearance in dict.fromkeys(clearances):
        bounds = clearance.bounds
        if bounds.min == bounds.max:
            p = bounds.min
            points.add(p)
            if (
                outline is None and y_min <= p.y <= y_max and clearance.kind in {"opening", "arch_opening"}
                and (clearance.owner_id in target_sources or (p.x, p.z) in columns)
            ):
                cells[p.y].add((p.x, p.z))
        else:
            for y in range(max(y_min - 1, bounds.min.y), min(y_max + 1, bounds.max.y) + 1):
                boxes[y].append(bounds)
                if columns and y_min <= y <= y_max and clearance.kind in {"opening", "arch_opening"}:
                    cells[y].update(
                        (x, z) for x, z in columns
                        if bounds.min.x <= x <= bounds.max.x and bounds.min.z <= z <= bounds.max.z
                    )

    def protected(pos: Vec3) -> bool:
        return pos in points or volume.attributes(pos).reserved or any(b.contains(pos) for b in boxes.get(pos.y, ()))

    def exposed(face: _Face, y: int) -> bool:
        pos = face.pos(y)
        outer = pos + DIRECTIONS[face.normal]
        return (
            (face.x, face.z) in cells[y] and not is_air_state(volume.get(pos))
            and not _inside(footprints.get(y, {}), outer)
            and not protected(pos) and not protected(outer) and is_air_state(volume.get(outer))
        )

    loops_by_y = {}
    footprints = {}
    for y, section in sorted(cells.items()):
        loops = _outer_loops(outline if outline is not None else section)
        loops_by_y[y] = loops
        footprints[y] = _footprint(loops)
    if outline is None:
        refs = _missing_section_refs(cells, footprints)
        loops_by_y.update({y: loops_by_y[ref] for y, ref in refs.items()})
        footprints.update({y: footprints[ref] for y, ref in refs.items()})
        for y in range(bottom, top + 1):
            if y in refs:
                continue
            for loop in loops_by_y.get(y, ()):
                # 同じ外周が空間を挟む場合は、内壁と外側のくぼみを区別できない。
                crossings: dict[tuple[int, int], int] = defaultdict(int)
                for face in loop:
                    axis = face.side % 2
                    key = (axis, face.x if axis else face.z)
                    crossings[key] += 1
                    if crossings[key] > 2:
                        raise WorldForgeError(f"{source_id} の開いた外殻で外周と内壁を区別できません (y={y})")

    sign = 1 if direction == "cw" else -1
    start = start_angle_deg % 360
    twist = 180.0 if total_twist_deg is None else total_twist_deg

    def phase(offset: float) -> float:
        if pitch is not None:
            return (offset % pitch) / pitch * 360
        return (offset / (top - bottom) * twist) % 360

    rib = style == "rib"
    if rib and (pitch is not None and pitch <= 1 or pitch is None and twist / (top - bottom) >= 360):
        raise WorldForgeError(f"{source_id} のリブが1段で外周を一周し、条が重なります")
    selected: dict[Vec3, tuple[tuple[int, int], _Face]] = {}
    paths: list[tuple[int, tuple[int, int], list[_Face]]] = []
    shifted = False
    prior: dict[int, dict[int, tuple[tuple[int, int], ...]]] = {}
    next_loop_id = 0
    for y in range(bottom, top + 1):
        loops = loops_by_y.get(y, ())
        current = [_footprint((loop,)) for loop in loops] if rib else []
        matches = [[key for key, old in prior.items() if _overlap(old, rows)] for rows in current]
        used_prior = [key for keys in matches for key in keys]
        prior = {}
        for i, loop in enumerate(loops):
            if not any(not _inside(footprints[y], f.pos(y) + DIRECTIONS[f.normal]) for f in loop):
                continue
            loop_id = i
            if rib:
                keys = matches[i]
                if len(keys) == 1 and used_prior.count(keys[0]) == 1:
                    loop_id = keys[0]
                else:
                    loop_id = next_loop_id
                    next_loop_id += 1
                prior[loop_id] = current[i]
            length = len(loop)
            if strands * band_width >= length:
                raise WorldForgeError(f"{source_id} の条が重なるか、ベース材が残りません (y={y})")
            bearings = _bearings(loop)
            visible = {face for face in loop if exposed(face, y)}
            visible_cells = {face.pos(y) for face in visible}
            nominal: set[Vec3] = set()
            baseline: set[Vec3] = set()
            layer: dict[Vec3, int] = {}
            for strand in range(strands):
                angle = start + strand * (360 / strands)
                center = _at_angle(bearings, angle + sign * phase(y - bottom), sign)
                static = _at_angle(bearings, angle, sign)
                for anchor, marks in ((center, nominal), (static, baseline)):
                    for step in range(band_width):
                        face = loop[(anchor + sign * step) % length]
                        if face in visible:
                            marks.add(face.pos(y))
                before = after = center
                if rib:
                    before = _at_angle(bearings, angle + sign * phase(max(0, y - bottom - 0.5)), sign)
                    after = _at_angle(bearings, angle + sign * phase(min(top - bottom, y - bottom + 0.5)), sign)
                count = ((after - before) * sign) % length + band_width
                if rib and before == after:
                    step_angle = 360 / pitch if pitch is not None else twist / (top - bottom)
                    if step_angle * (0.5 if y in (bottom, top) else 1) > 180:
                        count += length
                if count >= length:
                    raise WorldForgeError(f"{source_id} の条が重なるか、ベース材が残りません (y={y})")
                faces = [loop[(before + sign * step) % length] for step in range(count)]
                used = {face.pos(y) for face in faces}
                if used & layer.keys():
                    raise WorldForgeError(f"{source_id} の条が重なります (y={y})")
                layer.update(dict.fromkeys(used, strand))
                group = (loop_id, strand)
                for face in faces:
                    if face in visible:
                        selected.setdefault(face.pos(y), (group, face))
                if rib:
                    paths.append((y, group, faces))
            shifted |= nominal != baseline
            if visible_cells and visible_cells <= layer.keys():
                raise WorldForgeError(f"{source_id} の外周にベース材が1セル以上必要です (y={y})")
    if not shifted or not selected:
        raise WorldForgeError(f"{source_id} の角度変化は外周上で識別できません")

    states: dict[Vec3, BlockState] = {}
    attrs: dict[Vec3, CellAttributes] = {}
    supports: dict[Vec3, set[Vec3]] = defaultdict(set)
    explicit: set[Vec3] = set()
    connections: list[tuple[Vec3, Vec3]] = []
    candidates = [resolve_role_block(roles, role, _ACCENT) for role in ("accent", "secondary", "trim") if role in roles]
    defaults = [BlockState.parse(block) for block in _BAND_DEFAULTS]
    if style == "flute":
        for pos in selected:
            if pos in locked_positions or not _is_full_opaque(volume.get(pos), index):
                raise WorldForgeError(f"{source_id} の溝には削れるフル不透過外壁が必要です")
            for delta in DIRECTIONS.values():
                neighbor = pos + delta
                if (
                    neighbor not in selected and _inside(footprints.get(neighbor.y, {}), neighbor)
                    and not _is_full_opaque(volume.get(neighbor), index)
                ):
                    raise WorldForgeError(
                        f"{source_id} の溝は {pos} で内側へ貫通します。彫込み後にフル不透過の壁を1層以上残してください"
                    )
        for pos in selected:
            volume.set(pos, _AIR, source_id=source_id)
        return MicroOpResult(source_id, (), carved_cells=tuple(selected))
    if style == "band":
        for pos in selected:
            old = volume.get(pos)
            if not _is_full_opaque(old, index):
                raise WorldForgeError(f"{source_id} の帯にはフル不透過外壁が必要です")
            state = _band_state(old, candidates, index, constraints, require_mixing=False)
            if state is None:
                state = _band_state(old, defaults, index, constraints)
            if state is None:
                raise WorldForgeError(f"{source_id} の帯には {old} と調和する別のフル不透過材が必要です")
            states[pos] = state
            attrs[pos] = volume.attributes(pos)
    else:
        elements = []
        if profile is None:
            role = next((key for key in ("trim", "accent", "secondary") if key in roles), "accent")
            roles = {role: _ACCENT, **roles}
            elements.append(ProfileElement(0, 1, role=role))
        else:
            for entry in profile:
                shape = entry.get("block_shape", "full")
                elements.append(ProfileElement(**{**entry, "block_shape": BlockState.parse(shape) if ":" in shape else shape}))
        connections = _plan_ribs(
            volume, paths, elements, roles, mirrored, exposed, protected, cells, footprints, bottom, top,
            index, constraints, source_id, states, attrs, supports, explicit,
        )

    states = _prepare_states(volume, states, constraints, index, set(), explicit)
    if not states:
        raise WorldForgeError(f"{source_id} の装飾を配置できません。空き、支持面と配置制約を確認してください")
    for pos, walls in supports.items():
        if not any(
            contact_pixels(index.visual_shape(states[pos]), face, index.visual_shape(states.get(wall) or volume.get(wall))) >= 16
            for face, delta in DIRECTIONS.items() if (wall := pos + delta) in walls
        ):
            raise WorldForgeError(f"{source_id} のリブには16px以上の外殻支持面が必要です: {pos}")
    for a, b in connections:
        if not _rib_contact(a, b, states[a], states[b], index):
            raise WorldForgeError(f"{source_id} のリブを y={a.y} と y={b.y} の間で実面接触させられません")
    for pos, state in states.items():
        volume.set(pos, state, attrs[pos], source_id=source_id)
    return MicroOpResult(source_id, tuple(states))


def _rib_contact(a: Vec3, b: Vec3, first: BlockState, second: BlockState, index: BlockIndex) -> bool:
    return contact_pixels(index.visual_shape(first), _CONTACT_FACES[b - a], index.visual_shape(second)) >= 16


def _plan_ribs(
    volume: BlockVolume,
    paths: Sequence[tuple[int, tuple[int, int], list[_Face]]],
    elements: Sequence[ProfileElement],
    roles: Mapping[str, str],
    mirrored: bool,
    exposed: Callable[[_Face, int], bool],
    protected: Callable[[Vec3], bool],
    cells: Mapping[int, set[tuple[int, int]]],
    footprints: Mapping[int, Mapping[int, Sequence[tuple[int, int]]]],
    bottom: int,
    top: int,
    index: BlockIndex,
    constraints: PlacementConstraints,
    source_id: str,
    states: dict[Vec3, BlockState],
    attrs: dict[Vec3, CellAttributes],
    supports: dict[Vec3, set[Vec3]],
    explicit: set[Vec3],
) -> list[tuple[Vec3, Vec3]]:
    canonical = [
        _resolve_shaped_block(roles, elem.role, elem.block_shape, facing=_line_canonical_facing(elem.facing_mode))[0]
        for elem in elements
    ]
    frames = {face: make_wall_frame(face, (0, 0), (1, 1), 0) for face in _FACES}
    reflect = Transform.mirror("x", 0) if mirrored else Transform.identity()
    owners: dict[Vec3, tuple[int, int]] = {}
    ends: dict[tuple[int, tuple[int, int], int], Vec3] = {}
    connections: list[tuple[Vec3, Vec3]] = []

    for y, group, faces in paths:
        for i, (elem, state) in enumerate(zip(elements, canonical, strict=True)):
            level = y + elem.dv
            if not bottom <= level <= top:
                continue
            previous = None
            first = last = None
            for face in faces:
                if not exposed(face, y) or not exposed(face, level):
                    previous = None
                    continue
                wall = face.pos(level)
                pos = wall + DIRECTIONS[face.normal] * elem.dw
                if _inside(footprints.get(level, {}), pos):
                    previous = None
                    continue
                if not is_air_state(volume.get(pos)) or protected(pos):
                    previous = None
                    continue
                world_state = frames[face.normal].transform_state(reflect.apply_state(state))
                if pos in owners and owners[pos] != group:
                    raise WorldForgeError(f"{source_id} のリブが {pos} で重なります")
                owners[pos] = group
                if pos not in states:
                    states[pos] = world_state
                    attrs[pos] = CellAttributes(role=elem.role)
                    if isinstance(elem.block_shape, BlockState) or elem.block_shape in {
                        "wall", "fence", "slab_double", "trapdoor_bottom", "trapdoor_top", "trapdoor_open",
                    } or elem.role in roles:
                        explicit.add(pos)
                supports[pos].add(wall)
                if face == faces[0]:
                    first = pos
                if face == faces[-1]:
                    last = pos
                if previous is not None and previous.x == face.x and previous.z == face.z:
                    # 凸角の斜め外側には支持面がないので、外殻の角セルを継ぎ目に使う。
                    old = volume.get(wall)
                    if _is_full_opaque(old, index) and wall not in states:
                        full = resolve_role_block(roles, elem.role, _ACCENT)
                        states[wall] = _band_state(old, (full,), index, constraints) or old
                        attrs[wall] = volume.attributes(wall)
                previous = face
            earlier = ends.get((level - 1, group, i))
            if earlier is not None and first is not None:
                if (earlier.x, earlier.z) == (first.x, first.z):
                    connections.append((earlier, first))
                else:
                    connections.extend(_bridge_step(
                        earlier, first, group, elem, volume, cells, footprints, protected,
                        states, attrs, supports, owners, roles, index, constraints, source_id,
                    ))
            if last is not None:
                ends[level, group, i] = last
    return connections


def _bridge_step(
    lower: Vec3,
    upper: Vec3,
    group: tuple[int, int],
    elem: ProfileElement,
    volume: BlockVolume,
    cells: Mapping[int, set[tuple[int, int]]],
    footprints: Mapping[int, Mapping[int, Sequence[tuple[int, int]]]],
    protected: Callable[[Vec3], bool],
    states: dict[Vec3, BlockState],
    attrs: dict[Vec3, CellAttributes],
    supports: dict[Vec3, set[Vec3]],
    owners: dict[Vec3, tuple[int, int]],
    roles: Mapping[str, str],
    index: BlockIndex,
    constraints: PlacementConstraints,
    source_id: str,
) -> list[tuple[Vec3, Vec3]]:
    # 上下の外周を結べる支持付き経路を、両端の間で探す。
    queue = deque([lower])
    parents = {lower: lower}
    backing: dict[Vec3, set[Vec3]] = {}
    interrupted = False
    state = constraints.copper_variant(resolve_role_block(roles, elem.role, _ACCENT), index)
    while queue and upper not in parents:
        pos = queue.popleft()
        for axis in ("x", "z", "y"):
            diff = getattr(upper, axis) - getattr(pos, axis)
            if diff == 0:
                continue
            p = pos.with_axis(axis, getattr(pos, axis) + (1 if diff > 0 else -1))
            if protected(p):
                interrupted = True
                continue
            if p in parents or owners.get(p, group) != group:
                continue
            next_state = states.get(p)
            if next_state is None:
                old = volume.get(p)
                walls = {
                    q for delta in DIRECTIONS.values()
                    if (q := p + delta) not in (lower, upper) and (q.x, q.z) in cells.get(q.y, ())
                    and not protected(q) and not is_air_state(volume.get(q))
                }
                if not is_air_state(old):
                    surface = any(
                        is_air_state(volume.get(q)) and not _inside(footprints.get(q.y, {}), q)
                        for delta in DIRECTIONS.values() if not protected(q := p + delta)
                    )
                    if not surface or (p.x, p.z) not in cells.get(p.y, ()) or not _is_full_opaque(old, index):
                        continue
                elif not walls or _inside(footprints.get(p.y, {}), p):
                    continue
                backing[p] = walls
                next_state = state if is_air_state(old) else old
            prev_state = states.get(pos) or volume.get(pos)
            if is_air_state(prev_state):
                prev_state = state
            if not _rib_contact(pos, p, prev_state, next_state, index):
                continue
            parents[p] = pos
            queue.append(p)

    if upper not in parents:
        if interrupted:
            return []
        raise WorldForgeError(f"{source_id} のリブを y={lower.y} と y={upper.y} の間で支持面に沿って接続できません")
    connections = []
    pos = upper
    while pos != lower:
        parent = parents[pos]
        connections.append((parent, pos))
        if pos not in states:
            old = volume.get(pos)
            if is_air_state(old):
                states[pos] = state
                attrs[pos] = CellAttributes(role=elem.role)
                supports[pos].update(backing[pos])
                owners[pos] = group
            else:
                states[pos] = _band_state(old, (state,), index, constraints) or old
                attrs[pos] = volume.attributes(pos)
        pos = parent
    return connections
