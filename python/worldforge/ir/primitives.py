"""大型単体建築・円筒塔・ホール・階段向けの中間幾何プリミティブ群。

4連結以上の連続壁厚円筒、面接触円盤床、半円/尖頭/欠円アーチ、直線/L字階段、
および中心柱付き螺旋階段を決定論的に生成し、すべての配置・開口 carve セルへ
不変 ``sourceId`` を付与する。
"""

from __future__ import annotations

import math
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import cache
from itertools import product
from typing import Literal

import numpy as np

from worldforge.blockdata.geometry import visual_shape_for_state
from worldforge.blockdata.index import BlockIndex, default_block_index
from worldforge.contracts.types import OPPOSITE_FACE
from worldforge.ir.auto_state import AutoStateLinker
from worldforge.ir.constraints import PlacementConstraints
from worldforge.ir.geometry_field import BoxField, CylinderField, GeometryField, Point, TransformedField
from worldforge.ir.orientation import OrientationContext, evaluate_axis_orientation
from worldforge.ir.parts import (
    _compute_mullion_columns,
    _derive_variant_id,
    _is_empty_cell,
    _is_solid_cell,
    _make_glazing_state,
    _place_around_column,
    _resolve_derived_slab,
    _resolve_mullion_block,
    resolve_role_block,
)
from worldforge.ir.schema import ClearanceReservation, LocalFrame, NormalizedPart
from worldforge.model.block import BlockState
from worldforge.model.errors import WorldForgeError
from worldforge.model.transform import DIRECTIONS, HORIZONTAL, Transform
from worldforge.model.vec import AABB, Vec3
from worldforge.storage.volume import BlockVolume, Volume

_AIR = BlockState.of("minecraft:air")
_AIR_IDS = frozenset({"minecraft:air", "minecraft:cave_air", "minecraft:void_air"})
_FULL_FACE_WORD = 0xFFFFFFFFFFFFFFFF
_FULL_CUBE_CACHE: dict[BlockState, bool] = {}

_CW: dict[str, str] = {
    "north": "east",
    "east": "south",
    "south": "west",
    "west": "north",
}
_CCW: dict[str, str] = {
    "north": "west",
    "west": "south",
    "south": "east",
    "east": "north",
}
_DIRECTION_ANGLE_DEG: dict[str, float] = {
    "east": 0.0,
    "south": 90.0,
    "west": 180.0,
    "north": 270.0,
}

# 時計回りの中心柱周囲8ステップ: (dx, dz, facing_or_none)
# 辺位置（偶数番）は中心柱と直接面接触する階段、角位置（奇数番）は前段と面接触する踊り場
_SPIRAL_RING_CW: tuple[tuple[int, int, str | None], ...] = (
    (1, 0, "south"),
    (1, 1, None),
    (0, 1, "west"),
    (-1, 1, None),
    (-1, 0, "north"),
    (-1, -1, None),
    (0, -1, "east"),
    (1, -1, None),
)
_SPIRAL_RING_CCW: tuple[tuple[int, int, str | None], ...] = (
    (1, 0, "north"),
    (1, -1, None),
    (0, -1, "west"),
    (-1, -1, None),
    (-1, 0, "south"),
    (-1, 1, None),
    (0, 1, "east"),
    (1, 1, None),
)


@dataclass(frozen=True, slots=True)
class CylinderOpening:
    """円筒壁の開口指定（底面からの相対高さ範囲と方位または直接オフセット指定）。"""

    y_start: int
    y_end: int
    direction: str | None = None
    angle_deg: float | None = None
    width: int = 1
    cells: frozenset[tuple[int, int]] | None = None


@dataclass(frozen=True, slots=True)
class SectionContactNotice:
    """2D 断面で対向面が接触しない隣接セルの座標と理由。"""

    cells: tuple[tuple[int, int], tuple[int, int]]
    reason: str = "断面内の隣接セルに有効な面接触がない（0px）"


@dataclass(frozen=True, slots=True)
class PrimitiveResult:
    """幾何プリミティブの生成結果サマリ。"""

    source_id: str
    placed_cells: tuple[Vec3, ...]
    carved_cells: tuple[Vec3, ...]
    clearances: tuple[ClearanceReservation, ...] = ()
    landing_cells: tuple[Vec3, ...] = ()
    end_pos: Vec3 | None = None
    notices: tuple[SectionContactNotice, ...] = ()
    auto_axis_cells: frozenset[Vec3] = frozenset()
    locked_stair_positions: frozenset[Vec3] = frozenset()


def _to_block_state(block: BlockState | str) -> BlockState:
    return BlockState.parse(block) if isinstance(block, str) else block


def _uses_surface(solver: str) -> bool:
    if solver not in ("legacy", "surface"):
        raise WorldForgeError(f"solver は legacy / surface のいずれかが必要です: {solver!r}")
    return solver == "surface"


class _SurfaceField(GeometryField):
    def __init__(
        self, minimum: Point, maximum: Point, evaluate: Callable[[np.ndarray], np.ndarray], *,
        role_at: Callable[[np.ndarray], str] | None = None,
        cavity: Callable[[np.ndarray], np.ndarray] | None = None, seeds: tuple[Point, ...] = (),
    ) -> None:
        box = BoxField(minimum, maximum)
        self.bounds, self.extent = box.bounds, box.extent
        self._evaluate = evaluate
        self._role_at = role_at
        self._cavity = cavity
        self._seeds = seeds
        self.is_closed_shell = bool(seeds)

    def eval_signed(self, points: np.ndarray) -> np.ndarray:
        return self._evaluate(points)

    def material_roles(self, points: np.ndarray, default: str) -> np.ndarray:
        if self._role_at is None:
            return super().material_roles(points, default)
        return np.asarray([self._role_at(point) for point in points], dtype=object)

    def protected_interior_points(self) -> tuple[Point, ...]:
        return self._seeds

    def eval_interior_cavity(self, points: np.ndarray) -> np.ndarray | None:
        return self._cavity(points) if self._cavity is not None else None


def _local_surface(
    origin: Vec3, axes: tuple[Vec3, Vec3, Vec3], minimum: Point, maximum: Point,
    evaluate: Callable[[np.ndarray], np.ndarray], *, role_at: Callable[[np.ndarray], str] | None = None,
) -> GeometryField:
    matrix = np.asarray([tuple(axis) for axis in axes], dtype=float).T
    shift = np.asarray(tuple(origin)) + (1 - matrix.sum(axis=1)) / 2
    return TransformedField(
        _SurfaceField(minimum, maximum, evaluate, role_at=role_at), matrix, tuple(shift),
    )


def _box_distance(points: np.ndarray, minimum: Point, maximum: Point) -> np.ndarray:
    return np.maximum(np.asarray(minimum) - points, points - maximum).max(axis=1)


def _surface_material(
    state: BlockState | str, constraints: PlacementConstraints, index: BlockIndex, source_id: str,
) -> BlockState:
    material = replace(constraints, normal_placement_only=False, survival_state_only=False, respect_physics=False)
    try:
        return material.resolve_explicit(_to_block_state(state), index)
    except WorldForgeError as exc:
        raise WorldForgeError(f"{source_id}: {exc}") from exc


def _cell_surface(
    states: Mapping[Vec3, BlockState], *, connected: Mapping[Vec3, BlockState] | None = None,
) -> GeometryField:
    geometry = states if connected is None else connected

    @cache
    def boxes_for(state):
        return np.asarray(visual_shape_for_state(state).vis_boxes16, dtype=float).reshape(-1, 6) / 16

    def evaluate(points):
        cells = np.floor(points)
        local = points - cells
        distances = np.ones(len(points))
        for coords in np.unique(cells, axis=0):
            state = geometry.get(Vec3(*map(int, coords)))
            if state is None:
                continue
            selected = np.all(cells == coords, axis=1)
            for box in boxes_for(state):
                distances[selected] = np.minimum(
                    distances[selected], _box_distance(local[selected], box[:3], box[3:]),
                )
        return distances

    coords = np.asarray([tuple(pos) for pos in states])
    return _SurfaceField(
        coords.min(axis=0), coords.max(axis=0) + 1, evaluate,
        role_at=lambda point: str(state) if (state := states.get(Vec3(*map(math.floor, point)))) else "wall",
    )


def _solve_surface(
    volume: Volume, field: GeometryField, block: BlockState | str, source_id: str,
    constraints: PlacementConstraints | None, *,
    palette: Sequence[BlockState | str | None] = (),
    role_blocks: Mapping[str, BlockState | str] | None = None,
    excluded: Collection[Vec3] = (), carve: Sequence[Vec3] = (),
    clearances: Sequence[ClearanceReservation] = (), editable: Collection[str] = (),
    carve_only: bool = False, exact: bool = False, role: str = "wall", preserve_host: bool = False,
) -> PrimitiveResult:
    from worldforge.ir.shape_solver import VoxelShapeSolver, _is_protected_block

    class _PrimitiveSurfaceSolver(VoxelShapeSolver):
        def _palette(self, block, palette):
            if exact:
                return (_to_block_state(block),)
            candidates = super()._palette
            explicit = tuple(
                candidate for state in palette for candidate in candidates(state, ())
                if candidate.id == state.id
            )
            return tuple(dict.fromkeys((*explicit, *candidates(block, ()))))

    solver = _PrimitiveSurfaceSolver(constraints=constraints or PlacementConstraints())

    def material(state: BlockState | str) -> BlockState:
        return _surface_material(state, solver.constraints, solver.index, source_id)

    base = material(block)
    palette = tuple(material(state) for state in palette if state is not None)
    role_blocks = {name: material(state) for name, state in (role_blocks or {}).items()}
    protected = getattr(volume, "geometry_clearances", ())
    exclusions = tuple(ClearanceReservation(source_id, "opening", AABB(pos, pos)) for pos in excluded)
    result = solver.solve(
        field, volume, base, source_id=source_id, palette=palette, role=role, role_blocks=role_blocks,
        clearances=(*protected, *clearances, *exclusions),
        locked_positions=getattr(volume, "geometry_locked_positions", ()),
        editable_source_ids=editable, carve_only=carve_only, preserve_host=preserve_host,
        require_placement=not carve_only,
    )
    carved = list(result.carved_cells)
    carve_sources = {*editable, source_id}
    for pos in carve:
        existing = volume.get(pos)
        if (_is_protected_block(existing) or volume.attributes(pos).reserved
                or any(c.bounds.contains(pos) for c in protected)):
            continue
        if (preserve_host and existing is not None and existing.id not in _AIR_IDS
                and volume.source_id_at(pos) not in carve_sources):
            continue
        volume.set(pos, _AIR, source_id=source_id)
        carved.append(pos)
    positions = result.replaced_cells if carve_only else result.placed_cells
    placed = tuple(pos for pos in positions if carve_only or volume.source_id_at(pos) == source_id)
    return PrimitiveResult(
        source_id, placed, tuple(carved), tuple(clearances),
        auto_axis_cells=frozenset(pos for pos in placed if volume.attributes(pos).axis_auto),
        locked_stair_positions=result.locked_stair_positions,
    )


def _cross(a: Vec3, b: Vec3) -> Vec3:
    return Vec3(
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x,
    )


_OPPOSITE: dict[str, str] = {
    "north": "south",
    "south": "north",
    "east": "west",
    "west": "east",
}


def _vec_to_direction(vec: Vec3) -> str:
    for name, dvec in DIRECTIONS.items():
        if dvec == vec:
            return name
    raise WorldForgeError(f"単位方位ベクトルではありません: {vec}")


def _is_wood_block(block_id: str) -> bool:
    wood_tokens = (
        "oak", "spruce", "birch", "jungle", "acacia", "dark_oak",
        "mangrove", "cherry", "bamboo", "crimson", "warped", "pale_oak", "poplar",
        "_planks", "_log", "_wood", "_fence",
    )
    return any(tok in block_id for tok in wood_tokens)


def _disc_offsets(radius: float) -> set[tuple[int, int]]:
    """中心 (0, 0) からの距離が ``radius`` 以下の格子点集合を返す。"""
    r_lim = int(math.ceil(radius))
    r_sq = radius * radius + 1e-9
    return {
        (dx, dz)
        for dx in range(-r_lim, r_lim + 1)
        for dz in range(-r_lim, r_lim + 1)
        if dx * dx + dz * dz <= r_sq
    }


def _morphological_inner_disc(
    outer_set: set[tuple[int, int]],
    r_in: float,
) -> set[tuple[int, int]]:
    """8近傍すべてが ``outer_set`` に含まれる内側円板セル集合を返す（4連結気密保証）。"""
    if r_in <= 0.0:
        return set()
    r_in_sq = r_in * r_in - 1e-9
    raw_inner = {
        (dx, dz)
        for dx, dz in outer_set
        if dx * dx + dz * dz < r_in_sq
    }
    return {
        (dx, dz)
        for dx, dz in raw_inner
        if all(
            (dx + ox, dz + oz) in outer_set
            for ox in (-1, 0, 1)
            for oz in (-1, 0, 1)
        )
    }


def _radial_surface_offsets(outer: float, inner: float = 0) -> set[tuple[int, int]]:
    limit = math.ceil(outer + 0.5) - 1
    return {
        (x, z) for x, z in product(range(-limit, limit + 1), repeat=2)
        if math.hypot(max(0, abs(x) - 0.5), max(0, abs(z) - 0.5)) < outer
        and math.hypot(abs(x) + 0.5, abs(z) + 0.5) > inner
    }


def eval_curve_profile(
    t: float,
    profile: str = "semicircular",
    *,
    power: float = 2.0,
    sagitta: float = 0.45,
) -> float:
    """正規化距離 ``t in [0, 1]`` に対する 2D 曲線プロファイル比（``[0, 1]``）を決定論的に返す。

    ``t=0`` で最大 ``1.0``、``t=1`` で ``0.0`` となる単調非増加プロファイルを評価する。
    対応プロファイル: ``semicircular``（円弧）, ``pointed``（尖頭弧）, ``segmental``（欠円弧）,
    ``convex``（むくり）, ``concave``（反り）, ``linear``（直線）。
    """
    tc = min(1.0, max(0.0, float(t)))
    if profile == "semicircular":
        return math.sqrt(max(0.0, 1.0 - tc * tc))
    if profile == "pointed":
        s = (1.0 + tc) / 2.0
        return math.sqrt(max(0.0, 1.0 - s * s)) / math.sqrt(0.75)
    if profile == "segmental":
        k = float(sagitta)
        if k <= 0.0 or k > 1.0:
            raise WorldForgeError(f"sagitta は (0, 1] の範囲が必要です: {sagitta}")
        r_seg = (1.0 + k * k) / (2.0 * k)
        y_val = math.sqrt(max(0.0, r_seg * r_seg - tc * tc)) - (r_seg - k)
        return max(0.0, min(1.0, y_val / k))
    if profile == "convex":
        if power <= 0.0:
            raise WorldForgeError(f"power は正の値が必要です: {power}")
        return max(0.0, 1.0 - (tc ** power))
    if profile == "concave":
        if power <= 0.0:
            raise WorldForgeError(f"power は正の値が必要です: {power}")
        return max(0.0, (1.0 - tc) ** power)
    if profile == "linear":
        return 1.0 - tc
    raise WorldForgeError(
        "profile は semicircular / pointed / segmental / convex / concave / linear のいずれかが必要です: "
        f"{profile!r}"
    )


def sample_curve_profile_2d(
    span: int,
    rise: int,
    profile: str = "semicircular",
    *,
    symmetric: bool = True,
    power: float = 2.0,
    sagitta: float = 0.45,
) -> tuple[int, ...]:
    """離散 2D 曲線プロファイル高さ列（長さ ``span``）を決定論的に生成する。

    - ``symmetric=True``: 中央が最大 ``rise`` となる左右対称プロファイル（各要素 ``1..rise``）
    - ``symmetric=False``: ``0`` から ``rise`` へ単調非減少で登る片側プロファイル（各要素 ``0..rise``）
    """
    if span < 1:
        raise WorldForgeError(f"span は 1 以上が必要です: {span}")
    if rise < 1:
        raise WorldForgeError(f"rise は 1 以上が必要です: {rise}")

    if symmetric:
        u_mid = (span - 1) / 2.0
        half = span / 2.0
        out: list[int] = []
        for u in range(span):
            t = abs(u - u_mid) / half
            ratio = eval_curve_profile(t, profile, power=power, sagitta=sagitta)
            out.append(max(1, min(rise, int(math.floor(ratio * rise + 0.5)))))
        return tuple(out)

    # 非対称単調増加（軒先 -> 棟）
    if span == 1:
        return (rise,)
    out_mono: list[int] = []
    prev = 0
    for i in range(span):
        s = i / (span - 1)
        if profile == "convex":
            if power <= 0.0:
                raise WorldForgeError(f"power は正の値が必要です: {power}")
            ratio = 1.0 - ((1.0 - s) ** power)
        elif profile == "concave":
            if power <= 0.0:
                raise WorldForgeError(f"power は正の値が必要です: {power}")
            ratio = s ** power
        else:
            ratio = eval_curve_profile(1.0 - s, profile, power=power, sagitta=sagitta)
        val = max(prev, min(rise, int(math.floor(ratio * rise + 0.5))))
        out_mono.append(val)
        prev = val
    return tuple(out_mono)


def _wrap_angle_diff(a_deg: float, b_deg: float) -> float:
    diff = (a_deg - b_deg + 180.0) % 360.0 - 180.0
    return abs(diff)


def _resolve_opening_offsets(
    wall_offsets: set[tuple[int, int]],
    outer_radius: float,
    opening: CylinderOpening,
) -> set[tuple[int, int]]:
    if opening.cells is not None:
        return set(opening.cells) & wall_offsets

    if opening.direction is not None:
        if opening.direction not in _DIRECTION_ANGLE_DEG:
            raise WorldForgeError(
                f"CylinderOpening の direction は north/south/east/west が必要です: {opening.direction!r}"
            )
        target_angle = _DIRECTION_ANGLE_DEG[opening.direction]
    elif opening.angle_deg is not None:
        target_angle = float(opening.angle_deg) % 360.0
    else:
        raise WorldForgeError("CylinderOpening には direction, angle_deg, cells のいずれかが必要です")

    if opening.width < 1:
        raise WorldForgeError(f"CylinderOpening の width は 1 以上が必要です: {opening.width}")

    # 外周半径に基づく開口の半角（最低でも中心方位の1列を確実に含む）
    half_angle_deg = math.degrees(opening.width / max(1.0, 2.0 * outer_radius))
    selected: set[tuple[int, int]] = set()
    for dx, dz in wall_offsets:
        if dx == 0 and dz == 0:
            continue
        ang = math.degrees(math.atan2(dz, dx)) % 360.0
        if _wrap_angle_diff(ang, target_angle) <= half_angle_deg + 1e-6:
            selected.add((dx, dz))

    if not selected and wall_offsets:
        # 幅が狭く格子点に乗らなかった場合は最も近い壁セルを選出
        distances = {
            p: _wrap_angle_diff(math.degrees(math.atan2(p[1], p[0])) % 360.0, target_angle)
            for p in wall_offsets
        }
        nearest = min(distances.values())
        selected.update(p for p, distance in distances.items() if abs(distance - nearest) < 1e-6)
    return selected


def generate_cylinder_wall(
    volume: Volume,
    center: Vec3,
    outer_radius: float | int,
    *,
    thickness: int = 1,
    height: int = 1,
    block: BlockState | str = "minecraft:stone_bricks",
    source_id: str = "primitive.cylinder_wall",
    openings: Sequence[CylinderOpening] = (),
    carve_interior: bool = False,
    solver: Literal["legacy", "surface"] = "legacy",
    constraints: PlacementConstraints | None = None,
) -> PrimitiveResult:
    """ピンホール・対角のみ接触を生まない 4連結以上の連続壁厚円筒を生成する。

    内側領域の全セルについて 8近傍が外側円板に含まれることを強制するため、
    ``thickness=1`` でも斜め45度付近で自動的にコーナーが面接触で補強され、
    室内空気と外気が対角エッジで接するピンホールや擬似浮遊が発生しない。
    """
    r_out = float(outer_radius)
    if r_out < 2.0:
        raise WorldForgeError(f"outer_radius は 2 以上が必要です: {outer_radius}")
    if thickness < 1:
        raise WorldForgeError(f"thickness は 1 以上が必要です: {thickness}")
    if height < 1:
        raise WorldForgeError(f"height は 1 以上が必要です: {height}")

    surface = _uses_surface(solver)
    state = _to_block_state(block)
    outer_set = _disc_offsets(r_out)
    r_in = max(0.0, r_out - float(thickness))
    inner_set = _morphological_inner_disc(outer_set, r_in)
    wall_offsets = _radial_surface_offsets(r_out, r_in) if surface else outer_set - inner_set

    # 開口セル表: y_offset -> set[(dx, dz)]
    carve_by_y: dict[int, set[tuple[int, int]]] = {}
    for opening in openings:
        if opening.y_end < opening.y_start:
            raise WorldForgeError(
                f"CylinderOpening の y_end ({opening.y_end}) は y_start ({opening.y_start}) 以上が必要です"
            )
        op_offsets = _resolve_opening_offsets(wall_offsets, r_out, opening)
        for dy in range(max(0, opening.y_start), min(height - 1, opening.y_end) + 1):
            carve_by_y.setdefault(dy, set()).update(op_offsets)

    if surface:
        axis_center = (center.x + 0.5, center.y + height / 2, center.z + 0.5)
        field = CylinderField(axis_center, r_out, height, inner_radius=r_in)
        opened = tuple(
            Vec3(center.x + dx, center.y + dy, center.z + dz)
            for dy, offsets in carve_by_y.items() for dx, dz in sorted(offsets)
        )
        interior = tuple(
            Vec3(center.x + dx, center.y + dy, center.z + dz)
            for dy in range(height) for dx, dz in sorted(inner_set)
        ) if carve_interior else ()
        reservations = tuple(ClearanceReservation(source_id, "opening", AABB(pos, pos)) for pos in opened)
        return _solve_surface(
            volume, field, block, source_id, constraints, clearances=reservations,
            excluded=interior, carve=(*opened, *interior),
        )

    placed: list[Vec3] = []
    carved: list[Vec3] = []
    sorted_wall = sorted(wall_offsets, key=lambda p: (p[1], p[0]))
    sorted_inner = sorted(inner_set, key=lambda p: (p[1], p[0]))
    clearances: list[ClearanceReservation] = []

    for dy in range(height):
        y = center.y + dy
        opened_offsets = carve_by_y.get(dy, set())
        for dx, dz in sorted_wall:
            pos = Vec3(center.x + dx, y, center.z + dz)
            if (dx, dz) in opened_offsets:
                volume.set(pos, _AIR, source_id=source_id)
                carved.append(pos)
                clearances.append(ClearanceReservation(source_id, "opening", AABB(pos, pos)))
            else:
                volume.set(pos, state, source_id=source_id)
                placed.append(pos)
        if carve_interior:
            for dx, dz in sorted_inner:
                pos = Vec3(center.x + dx, y, center.z + dz)
                volume.set(pos, _AIR, source_id=source_id)
                carved.append(pos)

    return PrimitiveResult(
        source_id=source_id,
        placed_cells=tuple(placed),
        carved_cells=tuple(carved),
        clearances=tuple(clearances),
    )


def generate_disc_floor(
    volume: Volume,
    center: Vec3,
    radius: float | int,
    *,
    block: BlockState | str = "minecraft:oak_planks",
    source_id: str = "primitive.disc_floor",
    inner_hole_radius: float = 0.0,
    cutout_cells: Collection[Vec3 | tuple[int, int]] = (),
    carve_cutouts: bool = True,
    solver: Literal["legacy", "surface"] = "legacy",
    constraints: PlacementConstraints | None = None,
) -> PrimitiveResult:
    """円筒壁と完全面接触する充填円盤床を生成する（中央開口・階段吹抜け穴対応）。"""
    r_out = float(radius)
    if r_out < 1.0:
        raise WorldForgeError(f"radius は 1 以上が必要です: {radius}")
    if inner_hole_radius < 0.0:
        raise WorldForgeError(f"inner_hole_radius は 0 以上が必要です: {inner_hole_radius}")

    state = _to_block_state(block)
    disc = _disc_offsets(r_out)

    cutout_xz: set[tuple[int, int]] = set()
    for item in cutout_cells:
        if isinstance(item, Vec3):
            cutout_xz.add((item.x, item.z))
        else:
            cutout_xz.add((int(item[0]), int(item[1])))

    hole_sq = inner_hole_radius * inner_hole_radius - 1e-9
    if _uses_surface(solver):
        offsets = _radial_surface_offsets(r_out)
        hole_covers_floor = inner_hole_radius >= r_out
        cutouts = tuple(
            Vec3(center.x + dx, center.y, center.z + dz)
            for dx, dz in sorted(offsets)
            if hole_covers_floor or (center.x + dx, center.z + dz) in cutout_xz or dx * dx + dz * dz < hole_sq
        )
        field = CylinderField(
            tuple(v + 0.5 for v in center), r_out, 1,
            inner_radius=0.0 if hole_covers_floor else inner_hole_radius,
        )
        return _solve_surface(
            volume, field, block, source_id, constraints, excluded=cutouts,
            carve=cutouts if carve_cutouts else (), role="floor",
        )
    placed: list[Vec3] = []
    carved: list[Vec3] = []

    for dx, dz in sorted(disc, key=lambda p: (p[1], p[0])):
        wx, wz = center.x + dx, center.z + dz
        pos = Vec3(wx, center.y, wz)
        in_center_hole = inner_hole_radius > 0.0 and (dx * dx + dz * dz) < hole_sq
        if in_center_hole or (wx, wz) in cutout_xz:
            if carve_cutouts:
                volume.set(pos, _AIR, source_id=source_id)
                carved.append(pos)
        else:
            volume.set(pos, state, source_id=source_id)
            placed.append(pos)

    return PrimitiveResult(
        source_id=source_id,
        placed_cells=tuple(placed),
        carved_cells=tuple(carved),
    )


def generate_arch(
    volume: Volume,
    origin: Vec3,
    span: int,
    height: int,
    *,
    thickness: int = 1,
    arch_type: str = "semicircular",
    normal: str = "south",
    block: BlockState | str = "minecraft:stone_bricks",
    source_id: str = "primitive.arch",
    spring_height: int = 0,
    carve_opening: bool = True,
    include_spandrel: bool = False,
    smooth_intrados: bool = False,
    smooth_extrados: bool = False,
    stair_block: BlockState | str | None = None,
    slab_block: BlockState | str | None = None,
    keystone_block: BlockState | str | None = None,
    impost_block: BlockState | str | None = None,
    solver: Literal["legacy", "surface"] = "legacy",
    constraints: PlacementConstraints | None = None,
) -> PrimitiveResult:
    """半円・尖頭・欠円アーチを生成し、全アーチ部材の面接触と内側開口の自動 carve を保証する。

    ``origin`` は開口底面の左端前面（壁面局所座標 ``u=0, v=0, w=0``）とし、
    ``v=+Y``, ``w=normal``, ``u = v × w``、厚み方向は ``-w`` 方向へ ``thickness`` マス展開する。
    開口マスクの 8近傍境界をアーチリングとして配置するため、斜め上がり部でも必ず
    4連結（6近傍面接触）となり擬似浮遊が生じない。
    ``smooth_intrados`` は内周を逆さ階段とクラウンの上付きスラブで整える。
    ``smooth_extrados`` はスパンドレルのないアーチの外周に下付き材を付加する。
    通行予約は階段やスラブを含まない空気セルを対象とする。
    """
    if span < 3:
        raise WorldForgeError(f"arch の span は 3 以上が必要です: {span}")
    if height < 2:
        raise WorldForgeError(f"arch の height は 2 以上が必要です: {height}")
    if thickness < 1:
        raise WorldForgeError(f"arch の thickness は 1 以上が必要です: {thickness}")
    if spring_height < 0 or spring_height >= height:
        raise WorldForgeError(
            f"spring_height は 0 以上かつ height ({height}) 未満が必要です: {spring_height}"
        )
    if normal not in HORIZONTAL:
        raise WorldForgeError(f"normal は north/south/east/west のいずれかが必要です: {normal!r}")
    if arch_type not in ("semicircular", "pointed", "segmental", "convex", "concave"):
        raise WorldForgeError(
            "arch_type は semicircular / pointed / segmental / convex / concave のいずれかが必要です: "
            f"{arch_type!r}"
        )

    state = _to_block_state(block)
    keystone_state = _to_block_state(keystone_block) if keystone_block is not None else None
    impost_state = _to_block_state(impost_block) if impost_block is not None else None
    w_axis = DIRECTIONS[normal]
    v_axis = Vec3(0, 1, 0)
    u_axis = _cross(v_axis, w_axis)

    arch_rise = height - spring_height
    if _uses_surface(solver):
        ratio = np.vectorize(lambda t: eval_curve_profile(t, arch_type), otypes=[float])

        def opening(distance):
            return np.maximum(1, spring_height + arch_rise * ratio(distance / (span / 2)))

        minimum, maximum = (-1, 0, 1 - thickness), (span + 1, height + 1, 1)

        def evaluate(points):
            u, v, _ = points.T
            distance = np.abs(u - span / 2)
            inner = np.maximum(distance - span / 2, v - opening(distance))
            outer = _box_distance(points, minimum, maximum)
            if not include_spandrel:
                outer = np.maximum(outer, v - opening(np.maximum(0, distance - 1)) - 1)
            return np.maximum(outer, -inner)

        def role_at(point):
            u, v, _ = np.floor(point)
            if keystone_state is not None and v == height and abs(u - (span - 1) / 2) <= 0.5:
                return "keystone"
            if impost_state is not None and u in (-1, span) and v == max(0, spring_height - 1):
                return "impost"
            return "wall"

        field = _local_surface(origin, (u_axis, v_axis, w_axis), minimum, maximum, evaluate, role_at=role_at)
        field.symmetry_transforms = ("mirror_x" if u_axis.x else "mirror_z",)
        reservations = []
        carved = []
        if carve_opening:
            frame = LocalFrame(normal, origin, u_axis, v_axis, w_axis, Transform.identity())
            tops = [math.floor(opening(max(abs(u - span / 2), abs(u + 1 - span / 2)))) for u in range(span)]
            core = min(tops)
            bounds = frame.to_world_aabb((0, span - 1), (0, core - 1), (1 - thickness, 0))
            reservations.append(ClearanceReservation(source_id, "arch_opening", bounds))
            for u, top in enumerate(tops):
                if top > core:
                    bounds = frame.to_world_aabb((u, u), (core, top - 1), (1 - thickness, 0))
                    reservations.append(ClearanceReservation(source_id, "arch_opening", bounds))
                carved.extend(frame.to_world(u, v, w) for v in range(top) for w in range(1 - thickness, 1))
        return _solve_surface(
            volume, field, state, source_id, constraints, clearances=reservations, carve=carved,
            palette=(stair_block, slab_block),
            role_blocks={key: value for key, value in (("keystone", keystone_state), ("impost", impost_state))
                         if value is not None},
            editable=getattr(volume, "geometry_host_sources", None) or (), preserve_host=True,
        )
    intrados_cells: dict[tuple[int, int], BlockState] = {}
    extrados_cells: dict[tuple[int, int], BlockState] = {}
    smooth_extrados = smooth_extrados and not include_spandrel
    if smooth_intrados or smooth_extrados:
        resolved_stair = (
            _to_block_state(stair_block)
            if stair_block is not None
            else BlockState.of(_derive_variant_id(state.id, "stairs", "minecraft:stone_brick_stairs"))
        ).with_property("shape", "straight")
        resolved_slab = (
            _to_block_state(slab_block)
            if slab_block is not None
            else BlockState.of(_derive_variant_id(state.id, "slab", "minecraft:stone_brick_slab"))
        )
        dir_neg_u = _vec_to_direction(u_axis * -1)
        dir_pos_u = _vec_to_direction(u_axis)

    mid = (span - 1) / 2
    if smooth_intrados:
        # 各列の左右半マスの中心で曲線を評価する。
        min_open = max(1, spring_height)
        samples = [
            max(min_open, spring_height + arch_rise * eval_curve_profile((span - i - 0.5) / span, arch_type))
            for i in range(span)
        ]
        heights = [0] * span
        previous = min_open
        for u in range((span + 1) // 2):
            mirror = span - 1 - u
            low = samples[2 * u]
            high = samples[min(2 * u + 1, span - 1)]
            mean = (low + high) / 2
            # 直前列の内側半マスより低い候補を除き、反対側へ鏡映する。
            inner_height = max(math.ceil(previous), math.floor(mean + 0.5))
            base = math.floor(mean)
            half_step = base + 0.5
            if mirror - u <= 1 and height - low <= 0.5:
                if half_step >= previous and abs(mean - half_step) < abs(mean - inner_height):
                    inner_height = half_step
                    intrados_cells[(u, base)] = intrados_cells[(mirror, base)] = (
                        resolved_slab.with_property("type", "top")
                    )
            elif base >= previous and high >= half_step and (low < half_step or high - low >= 0.5):
                inner_height = half_step
                stair = resolved_stair.with_property("half", "top")
                intrados_cells[(u, base)] = stair.with_property("facing", dir_neg_u)
                intrados_cells[(mirror, base)] = stair.with_property("facing", dir_pos_u)
            heights[u] = heights[mirror] = math.ceil(inner_height)
            previous = inner_height
    else:
        heights = [spring_height + value for value in sample_curve_profile_2d(span, arch_rise, arch_type)]

    opening_2d = {(u, v) for u, col_h in enumerate(heights) for v in range(col_h)}
    crown_v = max(heights)

    # 8近傍境界をアーチリングとすることで全アーチ部材が必ず 4連結（面接触）になる
    ring_2d: set[tuple[int, int]] = set()
    for u, v in opening_2d:
        for du in (-1, 0, 1):
            for dv in (-1, 0, 1):
                cand = (u + du, v + dv)
                if cand[1] >= 0 and cand not in opening_2d:
                    ring_2d.add(cand)

    if include_spandrel:
        for u in range(-1, span + 1):
            for v in range(crown_v + 1):
                if (u, v) not in opening_2d:
                    ring_2d.add((u, v))

    if smooth_extrados:
        tops: dict[int, int] = {}
        for u, v in ring_2d:
            tops[u] = max(tops.get(u, 0), v + 1)
        for u, top in tops.items():
            toward_center = 1 if u < mid else -1
            if (u + toward_center, top) in ring_2d:
                facing = dir_pos_u if toward_center == 1 else dir_neg_u
                extrados_cells[(u, top)] = (
                    resolved_stair.with_property("facing", facing).with_property("half", "bottom")
                )
            elif abs(u - mid) <= 0.5:
                extrados_cells[(u, top)] = resolved_slab.with_property("type", "bottom")

    # 要石（クラウン頂点）と起拱受け（spring_height - 1 の左右脚部）座標集合
    keystone_coords: set[tuple[int, int]] = set()
    if keystone_state is not None:
        if span % 2 == 1:
            keystone_coords.add((span // 2, crown_v))
        else:
            keystone_coords.add((span // 2 - 1, crown_v))
            keystone_coords.add((span // 2, crown_v))
    impost_coords: set[tuple[int, int]] = set()
    if impost_state is not None:
        impost_v = max(0, spring_height - 1)
        impost_coords.add((-1, impost_v))
        impost_coords.add((span, impost_v))

    smooth_cells = intrados_cells | extrados_cells

    placed: list[Vec3] = []
    carved: list[Vec3] = []

    for depth_idx in range(thickness):
        w_offset = w_axis * (-depth_idx)
        for u, v in sorted(ring_2d, key=lambda p: (p[1], p[0])):
            pos = origin + (u_axis * u) + (v_axis * v) + w_offset
            cell_state = state
            if keystone_state is not None and (u, v) in keystone_coords:
                cell_state = keystone_state
            elif impost_state is not None and (u, v) in impost_coords:
                cell_state = impost_state
            volume.set(pos, cell_state, source_id=source_id)
            placed.append(pos)
        for (u, v), smooth_state in sorted(smooth_cells.items(), key=lambda item: (item[0][1], item[0][0])):
            pos = origin + (u_axis * u) + (v_axis * v) + w_offset
            volume.set(pos, smooth_state, source_id=source_id)
            placed.append(pos)
        if carve_opening:
            for u, v in sorted(opening_2d, key=lambda p: (p[1], p[0])):
                if (u, v) in intrados_cells:
                    continue
                pos = origin + (u_axis * u) + (v_axis * v) + w_offset
                volume.set(pos, _AIR, source_id=source_id)
                carved.append(pos)

    clearances: tuple[ClearanceReservation, ...] = ()
    if carved:
        frame = LocalFrame(normal, origin, u_axis, v_axis, w_axis, Transform.identity())
        back = w_axis * (1 - thickness)
        if smooth_intrados:
            front = _compute_archway_clearance_aabb(frame, 0, 0, 0, span, height, set(carved))
        else:
            front = frame.to_world_aabb((0, span - 1), (0, min(heights) - 1), (0, 0))
        clearances = (
            ClearanceReservation(
                owner_id=source_id,
                kind="arch_opening",
                bounds=front.union(AABB(front.min + back, front.max + back)),
            ),
        )

    return PrimitiveResult(
        source_id=source_id,
        placed_cells=tuple(placed),
        carved_cells=tuple(carved),
        clearances=clearances,
    )


def generate_stairs(
    volume: Volume,
    start: Vec3,
    direction: str,
    height: int,
    *,
    width: int = 1,
    layout: str = "straight",
    turn: str = "right",
    landing_step: int | None = None,
    stair_block: BlockState | str = "minecraft:oak_stairs",
    landing_block: BlockState | str = "minecraft:oak_planks",
    support_block: BlockState | str | None = None,
    source_id: str = "primitive.stairs",
    headroom: int = 3,
    fill_under: bool = True,
    handrail: bool = False,
    handrail_block: BlockState | str = "minecraft:oak_fence",
    open_under: bool = False,
) -> PrimitiveResult:
    """直線階段および踊り場付き L字階段を生成し、全段・踊り場の頭上 ``headroom`` マスを自動 carve する。"""
    if direction not in HORIZONTAL:
        raise WorldForgeError(f"direction は north/south/east/west のいずれかが必要です: {direction!r}")
    if height < 1:
        raise WorldForgeError(f"height は 1 以上が必要です: {height}")
    if width < 1:
        raise WorldForgeError(f"width は 1 以上が必要です: {width}")
    if layout not in ("straight", "l_shaped"):
        raise WorldForgeError(f"layout は straight / l_shaped のいずれかが必要です: {layout!r}")
    if turn not in ("left", "right"):
        raise WorldForgeError(f"turn は left / right のいずれかが必要です: {turn!r}")
    if headroom < 1:
        raise WorldForgeError(f"headroom は 1 以上が必要です: {headroom}")

    base_stair = _to_block_state(stair_block)
    landing_state = _to_block_state(landing_block)
    support_state = _to_block_state(support_block) if support_block is not None else landing_state
    handrail_state = _to_block_state(handrail_block)

    placed: list[Vec3] = []
    carved: list[Vec3] = []
    landings: list[Vec3] = []
    carved_set: set[Vec3] = set()
    placed_set: set[Vec3] = set()
    handrail_candidates: list[tuple[Vec3, BlockState]] = []

    def _carve_above(pos: Vec3) -> None:
        for dy in range(1, headroom + 1):
            cpos = Vec3(pos.x, pos.y + dy, pos.z)
            if cpos not in placed_set:
                volume.set(cpos, _AIR, source_id=source_id)
                if cpos not in carved_set:
                    carved_set.add(cpos)
                    carved.append(cpos)

    def _place_support(pos: Vec3, step_dir: str | None = None) -> None:
        if open_under:
            if pos.y > start.y and step_dir is not None:
                spos = Vec3(pos.x, pos.y - 1, pos.z)
                if spos not in placed_set:
                    stringer = (
                        base_stair.with_property("facing", _OPPOSITE[step_dir])
                        .with_property("half", "top")
                        .with_property("shape", "straight")
                    )
                    volume.set(spos, stringer, source_id=source_id)
                    placed_set.add(spos)
                    placed.append(spos)
            return
        if not fill_under:
            return
        for y in range(start.y, pos.y):
            spos = Vec3(pos.x, y, pos.z)
            if spos not in placed_set:
                volume.set(spos, support_state, source_id=source_id)
                placed_set.add(spos)
                placed.append(spos)

    def _flush_handrails() -> None:
        if not handrail:
            return
        for hpos, hstate in handrail_candidates:
            if hpos not in placed_set and hpos not in carved_set:
                volume.set(hpos, hstate, source_id=source_id)
                placed_set.add(hpos)
                placed.append(hpos)

    fwd1 = DIRECTIONS[direction]
    lat1 = DIRECTIONS[_CW[direction]]

    if layout == "straight" or height == 1:
        stair_state = base_stair.with_property("facing", direction).with_property("half", "bottom").with_property("shape", "straight")
        end_pos = start
        for step in range(height):
            for w in range(width):
                pos = start + (fwd1 * step) + (lat1 * w) + Vec3(0, step, 0)
                _place_support(pos, direction)
                volume.set(pos, stair_state, source_id=source_id)
                placed_set.add(pos)
                placed.append(pos)
                _carve_above(pos)
                if handrail and w == width - 1:
                    outer = pos + lat1
                    handrail_candidates.append((outer, landing_state))
                    handrail_candidates.append((Vec3(outer.x, outer.y + 1, outer.z), handrail_state))
                if step == height - 1 and w == 0:
                    end_pos = pos
        _flush_handrails()
        clearances = (
            (
                ClearanceReservation(
                    owner_id=source_id,
                    kind="stair_headroom",
                    bounds=AABB.from_points(carved),
                ),
            )
            if carved
            else ()
        )
        return PrimitiveResult(
            source_id=source_id,
            placed_cells=tuple(placed),
            carved_cells=tuple(carved),
            clearances=clearances,
            landing_cells=(),
            end_pos=end_pos,
        )

    # L字階段: 第1区間 -> 踊り場 (width × width) -> 90度転回した第2区間
    split = landing_step if landing_step is not None else max(1, height // 2)
    split = max(1, min(height - 1, split))

    stair_state1 = base_stair.with_property("facing", direction).with_property("half", "bottom").with_property("shape", "straight")
    for step in range(split):
        for w in range(width):
            pos = start + (fwd1 * step) + (lat1 * w) + Vec3(0, step, 0)
            _place_support(pos, direction)
            volume.set(pos, stair_state1, source_id=source_id)
            placed_set.add(pos)
            placed.append(pos)
            _carve_above(pos)
            if handrail and w == width - 1:
                outer = pos + lat1
                handrail_candidates.append((outer, landing_state))
                handrail_candidates.append((Vec3(outer.x, outer.y + 1, outer.z), handrail_state))

    # 踊り場（高さ = start.y + split - 1 の水平面を width × width で配置）
    landing_y = start.y + split - 1
    landing_origin = start + (fwd1 * split)
    landing_origin = Vec3(landing_origin.x, landing_y, landing_origin.z)
    for dl in range(width):
        for w in range(width):
            lpos = landing_origin + (fwd1 * dl) + (lat1 * w)
            _place_support(lpos, None)
            volume.set(lpos, landing_state, source_id=source_id)
            placed_set.add(lpos)
            placed.append(lpos)
            landings.append(lpos)
            _carve_above(lpos)

    dir2 = _CW[direction] if turn == "right" else _CCW[direction]
    fwd2 = DIRECTIONS[dir2]
    # 第2区間の幅軸は踊り場の辺に沿わせる
    lat2 = fwd1
    if turn == "right":
        second_origin = landing_origin + (lat1 * width)
    else:
        second_origin = landing_origin - lat1

    stair_state2 = base_stair.with_property("facing", dir2).with_property("half", "bottom").with_property("shape", "straight")
    end_pos = landing_origin
    for idx, step in enumerate(range(split, height)):
        for w in range(width):
            pos = second_origin + (fwd2 * idx) + (lat2 * w) + Vec3(0, idx + 1, 0)
            _place_support(pos, dir2)
            volume.set(pos, stair_state2, source_id=source_id)
            placed_set.add(pos)
            placed.append(pos)
            _carve_above(pos)
            if handrail and w == width - 1:
                outer = pos + lat2
                handrail_candidates.append((outer, landing_state))
                handrail_candidates.append((Vec3(outer.x, outer.y + 1, outer.z), handrail_state))
            if step == height - 1 and w == 0:
                end_pos = pos

    _flush_handrails()
    clearances = (
        (
            ClearanceReservation(
                owner_id=source_id,
                kind="stair_headroom",
                bounds=AABB.from_points(carved),
            ),
        )
        if carved
        else ()
    )
    return PrimitiveResult(
        source_id=source_id,
        placed_cells=tuple(placed),
        carved_cells=tuple(carved),
        clearances=clearances,
        landing_cells=tuple(landings),
        end_pos=end_pos,
    )


def generate_spiral_stairs(
    volume: Volume,
    center: Vec3,
    height: int,
    *,
    radius: int = 1,
    clockwise: bool = True,
    pillar_block: BlockState | str = "minecraft:stone_bricks",
    stair_block: BlockState | str = "minecraft:oak_stairs",
    landing_block: BlockState | str = "minecraft:oak_planks",
    source_id: str = "primitive.spiral_stairs",
    headroom: int = 3,
    start_step: int = 0,
    handrail: bool = False,
    handrail_block: BlockState | str = "minecraft:oak_fence",
    light_steps: bool = False,
) -> PrimitiveResult:
    """中心柱付き螺旋階段を生成し、全段・踊り場の頭上 ``headroom`` マスを自動 carve する。

    1周（8ステップ）でちょうど4マス上昇（4辺が階段・4角が踊り場）する構造のため、
    同じ ``(x, z)`` の上段は必ず ``y + 4`` に配置され、``headroom=3`` の頭上クリアランスが
    上周回の踏面と干渉せず完全に確保される。また全段が中心柱または隣接段と6近傍面接触する。
    """
    if height < 1:
        raise WorldForgeError(f"height は 1 以上が必要です: {height}")
    if radius < 1:
        raise WorldForgeError(f"radius は 1 以上が必要です: {radius}")
    if headroom < 1:
        raise WorldForgeError(f"headroom は 1 以上が必要です: {headroom}")

    pillar_state = _to_block_state(pillar_block)
    base_stair = _to_block_state(stair_block)
    raw_landing = _to_block_state(landing_block)
    if light_steps:
        slab_id = (
            raw_landing.id
            if raw_landing.id.endswith("_slab")
            else _derive_variant_id(raw_landing.id, "slab", "minecraft:oak_slab")
        )
        landing_state = BlockState.of(slab_id, type="top")
    else:
        landing_state = raw_landing
    handrail_state = _to_block_state(handrail_block)
    ring = _SPIRAL_RING_CW if clockwise else _SPIRAL_RING_CCW

    placed: list[Vec3] = []
    carved: list[Vec3] = []
    landings: list[Vec3] = []
    step_cells: list[tuple[Vec3, BlockState, bool]] = []
    handrail_positions: list[Vec3] = []

    # 1. 中心柱を底面から最上段+headroom まで連続構築（接地連結のアンカー）
    pillar_top_y = center.y + height + headroom - 1
    pillar_positions: set[Vec3] = set()
    for y in range(center.y, pillar_top_y + 1):
        ppos = Vec3(center.x, y, center.z)
        volume.set(ppos, pillar_state, source_id=source_id)
        pillar_positions.add(ppos)
        placed.append(ppos)

    # 2. 各段（辺=階段、角=踊り場）を 1周8ステップ・4段上昇で決定
    #    height 段上がるには 2 * height ステップ（各上昇ごとに辺+角のペア）
    total_steps = height * 2
    end_pos = center
    for idx in range(total_steps):
        ring_idx = (start_step + idx) % 8
        dx, dz, facing = ring[ring_idx]
        dy = idx // 2
        y = center.y + dy
        is_landing = facing is None
        if is_landing:
            state = landing_state
        else:
            state = (
                base_stair.with_property("facing", facing)
                .with_property("half", "bottom")
                .with_property("shape", "straight")
            )

        # 内周 (r=1) から指定 radius まで踏面を張る（角踊り場は radius x radius で面接触保証）
        if is_landing:
            for rx in range(1, radius + 1):
                for rz in range(1, radius + 1):
                    pos = Vec3(center.x + dx * rx, y, center.z + dz * rz)
                    step_cells.append((pos, state, True))
                    if handrail and radius >= 2 and rx == radius and rz == radius:
                        handrail_positions.append(Vec3(pos.x, pos.y + 1, pos.z))
                    if idx == total_steps - 1 and rx == 1 and rz == 1:
                        end_pos = pos
        else:
            for r in range(1, radius + 1):
                pos = Vec3(center.x + dx * r, y, center.z + dz * r)
                step_cells.append((pos, state, False))
                if idx == total_steps - 1 and r == 1:
                    end_pos = pos

    occupied_steps = {pos for pos, _, _ in step_cells} | pillar_positions
    valid_handrails = [p for p in handrail_positions if p not in occupied_steps]
    occupied_all = occupied_steps | set(valid_handrails)

    # 3. 頭上 headroom マスを carve（ただし他段・中心柱・手すりは保護）
    carved_set: set[Vec3] = set()
    for pos, _, _ in step_cells:
        for h in range(1, headroom + 1):
            cpos = Vec3(pos.x, pos.y + h, pos.z)
            if cpos not in occupied_all:
                volume.set(cpos, _AIR, source_id=source_id)
                if cpos not in carved_set:
                    carved_set.add(cpos)
                    carved.append(cpos)

    # 4. 階段・踊り場・手すりを配置
    for pos, state, is_landing in step_cells:
        volume.set(pos, state, source_id=source_id)
        placed.append(pos)
        if is_landing:
            landings.append(pos)
    for hpos in valid_handrails:
        volume.set(hpos, handrail_state, source_id=source_id)
        placed.append(hpos)

    clearances = (
        (
            ClearanceReservation(
                owner_id=source_id,
                kind="spiral_stair_headroom",
                bounds=AABB.from_points(carved),
            ),
        )
        if carved
        else ()
    )
    return PrimitiveResult(
        source_id=source_id,
        placed_cells=tuple(placed),
        carved_cells=tuple(carved),
        clearances=clearances,
        landing_cells=tuple(landings),
        end_pos=end_pos,
    )


def _arch_origin_for_frame(
    frame: LocalFrame,
    u_start: int,
    v0: int,
    w0: int,
    span: int,
) -> Vec3:
    """``generate_arch`` の標準 ``u = v × w`` 座標系へ鏡映フレームを整合させた起点を返す。"""
    std_u = _cross(Vec3(0, 1, 0), frame.w_axis)
    if frame.u_axis == std_u:
        return frame.to_world(u_start, v0, w0)
    if frame.u_axis == Vec3(-std_u.x, -std_u.y, -std_u.z):
        return frame.to_world(u_start + span - 1, v0, w0)
    return frame.to_world(u_start, v0, w0)


def _compute_archway_clearance_aabb(
    frame: LocalFrame,
    u0: int,
    v0: int,
    w0: int,
    width: int,
    height: int,
    carved_set: set[Vec3],
) -> AABB:
    """実際に carve された空気セル集合から最大の中心対称通行矩形 AABB を算出する。"""
    def _is_rect_air(u_lo: int, u_hi: int, h_req: int) -> bool:
        for u in range(u_lo, u_hi + 1):
            for dv in range(h_req):
                if frame.to_world(u, v0 + dv, w0) not in carved_set:
                    return False
        return True

    # まず高さ >= 2 の通行クリアランスを最大幅で確保
    target_h = min(height, 2)
    best: tuple[int, int, int] | None = None
    for inset in range((width + 1) // 2):
        u_lo = u0 + inset
        u_hi = u0 + width - 1 - inset
        if u_lo > u_hi:
            break
        if _is_rect_air(u_lo, u_hi, target_h):
            h_max = target_h
            while h_max < height and _is_rect_air(u_lo, u_hi, h_max + 1):
                h_max += 1
            best = (u_lo, u_hi, h_max)
            break

    if best is None:
        # フォールバック: 全幅または中央列で空いている最大高さ
        h_max = 1
        while h_max < height and _is_rect_air(u0, u0 + width - 1, h_max + 1):
            h_max += 1
        best = (u0, u0 + width - 1, h_max)

    u_lo, u_hi, h_clear = best
    return frame.to_world_aabb((u_lo, u_hi), (v0, v0 + h_clear - 1), (w0, w0))


def expand_large_building_part(
    volume: Volume,
    part: NormalizedPart,
    frame: LocalFrame,
    size: tuple[int, int],
    *,
    u0: int = 0,
    v0: int = 0,
    w0: int = 0,
    roles_override: Mapping[str, str] | None = None,
    flush: bool = False,
    locked_stairs_out: set[Vec3] | None = None,
) -> list[ClearanceReservation]:
    """``data/parts/large_building.json`` の大型建築・和風・内装部品を専用プリミティブで展開する。"""
    roles = dict(part.roles)
    if roles_override:
        roles.update(roles_override)
    sid = part.source_id
    width, height = size

    def _put(u: int, v: int, w: int, state: BlockState) -> Vec3:
        pos = frame.to_world(u, v, w)
        volume.set(pos, frame.transform_state(state), source_id=sid)
        return pos

    ptype = part.part_type

    if ptype == "opening.arch_window":
        arch_type = str(part.props.get("archType", "semicircular"))
        smooth_intrados = bool(part.props.get("smoothIntrados", True))
        arch_block = resolve_role_block(roles, "arch_stone", "minecraft:stone_bricks")
        glazing = _make_glazing_state(roles)
        normal = frame.host if frame.host in HORIZONTAL else "south"
        u_inner_start = u0 + 1
        inner_span = max(3, width - 2)
        inner_h = max(2, height - 1)
        origin = _arch_origin_for_frame(frame, u_inner_start, v0, w0, inner_span)
        # 壁内 w0 はフルブロックリング＋全面ガラス（広幅時はマリオン分割）で気密 (ENVELOPE_GAP=0) を確保
        res = generate_arch(
            volume,
            origin,
            span=inner_span,
            height=inner_h,
            thickness=1,
            arch_type=arch_type,
            normal=normal,
            block=arch_block,
            source_id=sid,
            carve_opening=True,
            smooth_intrados=False,
        )
        mullion_prop = part.props.get("mullion")
        mullion_cols = _compute_mullion_columns(
            u_inner_start,
            u_inner_start + inner_span - 1,
            total_width=width,
            mullion_prop=mullion_prop,
            auto_min_width=7,
        )
        mullion_block = (
            _resolve_mullion_block(roles, arch_block, mullion_prop=mullion_prop)
            if mullion_cols
            else None
        )
        mullion_world_xs_zs: set[tuple[int, int]] = set()
        for mu in mullion_cols:
            mp = frame.to_world(mu, v0, w0)
            mullion_world_xs_zs.add((mp.x, mp.z))

        for pos in res.carved_cells:
            if mullion_block is not None and (pos.x, pos.z) in mullion_world_xs_zs:
                volume.set(pos, frame.transform_state(mullion_block), source_id=sid)
            else:
                volume.set(pos, frame.transform_state(glazing), source_id=sid)

        # 外周 w0+1 に平滑アーチ額縁（逆さ階段内周・要石・起拱受け）と突出窓台を重ねる
        if smooth_intrados:
            keystone = (
                resolve_role_block(roles, "keystone", "minecraft:chiseled_stone_bricks")
                if "keystone" in roles
                else None
            )
            impost = (
                resolve_role_block(roles, "impost", "minecraft:polished_andesite")
                if "impost" in roles
                else None
            )
            stair_block = (
                resolve_role_block(roles, "trim_stairs", "minecraft:stone_brick_stairs")
                if "trim_stairs" in roles
                else None
            )
            origin_front = _arch_origin_for_frame(frame, u_inner_start, v0, w0 + 1, inner_span)
            front_res = generate_arch(
                volume,
                origin_front,
                span=inner_span,
                height=inner_h,
                thickness=1,
                arch_type=arch_type,
                normal=normal,
                block=arch_block,
                source_id=sid,
                carve_opening=False,
                smooth_intrados=True,
                stair_block=stair_block,
                keystone_block=keystone,
                impost_block=impost,
            )
            if locked_stairs_out is not None:
                for p in front_res.placed_cells:
                    st = volume.get(p)
                    if st is not None and st.id.endswith("_stairs"):
                        locked_stairs_out.add(p)

        sill_slab = _resolve_derived_slab(
            roles, "window_sill_slab", "arch_stone", "minecraft:stone_brick_slab", slab_type="top",
        )
        for u in range(u0, u0 + width):
            sill_pos = frame.to_world(u, v0 - 1, w0 + 1)
            if _is_empty_cell(volume, sill_pos):
                _put(u, v0 - 1, w0 + 1, sill_slab)

        clear_w = w0 + 2 if smooth_intrados else w0 + 1
        return [
            ClearanceReservation(
                owner_id=sid,
                kind="daylight",
                bounds=frame.to_world_aabb(
                    (u_inner_start, u_inner_start + inner_span - 1),
                    (v0, v0 + inner_h - 1),
                    (clear_w, clear_w),
                ),
            )
        ]

    if ptype == "opening.archway":
        arch_type = str(part.props.get("archType", "semicircular"))
        smooth_intrados = False if flush else (bool(part.props.get("smoothIntrados", True)) and height >= 3)
        arch_block = resolve_role_block(
            roles, "arch_stone", roles.get("pillar", "minecraft:stone_bricks"),
        )
        col_base = resolve_role_block(roles, "column_base", arch_block.id)
        impost = resolve_role_block(roles, "impost", arch_block.id)
        keystone = (
            None
            if flush
            else (
                resolve_role_block(roles, "keystone", "minecraft:chiseled_stone_bricks")
                if "keystone" in roles
                else None
            )
        )
        stair_block = (
            resolve_role_block(roles, "trim_stairs", "minecraft:stone_brick_stairs")
            if "trim_stairs" in roles
            else None
        )
        normal = frame.host if frame.host in HORIZONTAL else "south"
        spring_height = 0 if height <= 2 else min(height - 2, max(1, height // 3))
        origin = _arch_origin_for_frame(frame, u0, v0, w0, width)

        res = generate_arch(
            volume,
            origin,
            span=width,
            height=height,
            thickness=1,
            arch_type=arch_type,
            normal=normal,
            block=arch_block,
            source_id=sid,
            spring_height=spring_height,
            carve_opening=True,
            include_spandrel=True,
            smooth_intrados=smooth_intrados,
            stair_block=stair_block,
            keystone_block=keystone,
            impost_block=impost,
        )

        # 両端アーチ脚部（礎石 -> ピア -> 起拱受け impost -> スパンドレル）の鉛直圧縮支持連続接地を確定
        impost_v = v0 if height <= 2 else (v0 + spring_height)
        for u_pier in (u0 - 1, u0 + width):
            for v in range(v0, v0 + height + 1):
                if v == impost_v:
                    cell = impost
                elif v == v0 and height >= 3:
                    cell = col_base
                else:
                    cell = arch_block
                _put(u_pier, v, w0, cell)

        if locked_stairs_out is not None and smooth_intrados:
            for p in res.placed_cells:
                st = volume.get(p)
                if st is not None and st.id.endswith("_stairs"):
                    locked_stairs_out.add(p)

        carved_set = set(res.carved_cells)
        clearance_aabb = _compute_archway_clearance_aabb(
            frame, u0, v0, w0, width, height, carved_set
        )
        return [
            ClearanceReservation(
                owner_id=sid,
                kind="arch_opening",
                bounds=clearance_aabb,
            )
        ]

    if ptype == "opening.portico_entry":
        pillar_ref = resolve_role_block(roles, "pillar", "minecraft:stone_bricks")
        foundation = resolve_role_block(roles, "foundation", roles.get("column_base", "minecraft:stone_bricks"))
        col_base = resolve_role_block(roles, "column_base", foundation.id)
        if "portico_post" in roles:
            post = resolve_role_block(roles, "portico_post", "minecraft:stone_brick_wall")
        elif _is_wood_block(pillar_ref.id):
            post = BlockState.of(_derive_variant_id(pillar_ref.id, "fence", "minecraft:oak_fence"))
        else:
            post = BlockState.of(_derive_variant_id(pillar_ref.id, "wall", "minecraft:stone_brick_wall"))
        capital = resolve_role_block(
            roles, "capital_stairs", roles.get("trim_stairs", "minecraft:stone_brick_stairs"),
            facing="north", half="top", shape="straight",
        )
        roof_slab = resolve_role_block(roles, "portico_slab", "minecraft:stone_brick_slab", type="bottom")
        eave_left = resolve_role_block(
            roles, "trim_stairs", "minecraft:stone_brick_stairs",
            facing="east", half="bottom", shape="straight",
        )
        eave_right = resolve_role_block(
            roles, "trim_stairs", "minecraft:stone_brick_stairs",
            facing="west", half="bottom", shape="straight",
        )
        lintel = resolve_role_block(
            roles, "trim_stairs", "minecraft:stone_brick_stairs",
            facing="north", half="top", shape="straight",
        )
        door_lo = resolve_role_block(roles, "door", "minecraft:oak_door", facing="north", half="lower", hinge="left", open="false")
        door_hi = resolve_role_block(roles, "door", "minecraft:oak_door", facing="north", half="upper", hinge="left", open="false")

        mid = u0 + width // 2
        _put(mid, v0, w0, door_lo)
        _put(mid, v0 + 1, w0, door_hi)
        _put(mid, v0 + 2, w0, lintel)

        # 奥行 w0+1..w0+2 のポーチ石床接地（v0-1）
        for u in range(u0, u0 + width):
            _put(u, v0 - 1, w0 + 1, foundation)
            _put(u, v0 - 1, w0 + 2, foundation)

        # 前縁 w0+2 の両端にのみ細身3段柱（礎石 -> 細身ポスト -> 逆さ階段柱頭）を配置し w0+1 側面を開放
        for u_side in (u0, u0 + width - 1):
            _put(u_side, v0, w0 + 2, col_base)
            for v in range(v0 + 1, v0 + height - 1):
                _put(u_side, v, w0 + 2, post)
            _put(u_side, v0 + height - 1, w0 + 2, capital)

        # 切妻ペディメント庇 (w0+1..w0+2, v0+height)
        for dw in (1, 2):
            for u in range(u0, u0 + width):
                if u == u0:
                    _put(u, v0 + height, w0 + dw, eave_left)
                elif u == u0 + width - 1:
                    _put(u, v0 + height, w0 + dw, eave_right)
                else:
                    _put(u, v0 + height, w0 + dw, roof_slab)

        # height >= 4 時は天井裏 (mid, v0+height-1, w0+1) に吊りランタン
        if height >= 4:
            lantern = resolve_role_block(roles, "lantern", "minecraft:lantern", hanging="true")
            _put(mid, v0 + height - 1, w0 + 1, lantern)

        return [
            ClearanceReservation(
                owner_id=sid,
                kind="portico_passage",
                bounds=frame.to_world_aabb((mid, mid), (v0, v0 + 1), (w0 + 1, w0 + 2)),
            )
        ]

    if ptype == "opening.engawa_bay":
        deck = resolve_role_block(roles, "engawa_deck", "minecraft:spruce_planks")
        rail = resolve_role_block(roles, "engawa_rail", "minecraft:spruce_fence")
        shoji = resolve_role_block(roles, "shoji", "minecraft:white_stained_glass_pane")
        for u in range(u0, u0 + width):
            _put(u, v0 - 1, w0 + 1, deck)
            _put(u, v0 - 1, w0 + 2, deck)
            _put(u, v0, w0 + 2, rail)
            for v in range(v0, v0 + max(2, height - 1)):
                _put(u, v, w0, shoji)
        return [
            ClearanceReservation(
                owner_id=sid,
                kind="engawa_walkway",
                bounds=frame.to_world_aabb((u0, u0 + width - 1), (v0, v0 + 1), (w0 + 1, w0 + 1)),
            )
        ]

    if ptype == "joint.column_base":
        corner_slab = _resolve_derived_slab(
            roles, "column_base_slab", "column_base", "minecraft:stone_brick_slab", slab_type="bottom",
        )
        plinth = resolve_role_block(roles, "column_base", "minecraft:polished_andesite")
        for u in range(u0, u0 + width):
            _place_around_column(
                volume,
                frame,
                u,
                v0,
                w0,
                roles,
                "capital_stairs",
                "minecraft:stone_brick_stairs",
                is_base=True,
                source_id=sid,
                corner_slab=corner_slab,
            )
            under_front = frame.to_world(u, v0 - 1, w0 + 1)
            if _is_empty_cell(volume, under_front):
                _put(u, v0 - 1, w0 + 1, plinth)
        return []

    if ptype == "joint.knee_brace":
        brace = resolve_role_block(
            roles, "brace_stairs", "minecraft:spruce_stairs",
            facing="north", half="top", shape="straight",
        )
        if "knee_brace_post" in roles:
            post = resolve_role_block(roles, "knee_brace_post", "minecraft:spruce_fence")
        elif _is_wood_block(brace.id):
            post = BlockState.of(_derive_variant_id(brace.id, "fence", "minecraft:spruce_fence"))
        else:
            post = BlockState.of(_derive_variant_id(brace.id, "wall", "minecraft:stone_brick_wall"))
        top_slab = _resolve_derived_slab(
            roles, "rafter_slab", "brace_stairs", "minecraft:spruce_slab", slab_type="top",
        )
        for u in range(u0, u0 + width):
            # 垂直受け材 (v0-1, w0+1)
            if _is_empty_cell(volume, frame.to_world(u, v0 - 1, w0 + 1)):
                _put(u, v0 - 1, w0 + 1, post)
            # 斜め方杖 (v0, w0+1)
            _put(u, v0, w0 + 1, brace)
            # 上段受けスラブ: 軒裏 (v0+1, w0+1) がソリッドなら先端 (v0+1, w0+2)、空きなら直上 (v0+1, w0+1) へ面接触配置
            if _is_solid_cell(volume, frame.to_world(u, v0 + 1, w0 + 1)):
                if _is_empty_cell(volume, frame.to_world(u, v0 + 1, w0 + 2)):
                    _put(u, v0 + 1, w0 + 2, top_slab)
            else:
                _put(u, v0 + 1, w0 + 1, top_slab)
        return []

    if ptype == "eave.rafter_tails":
        rafter_stair = resolve_role_block(
            roles, "roof_backing", "minecraft:spruce_stairs",
            facing="north", half="top", shape="straight",
        )
        rafter_slab = resolve_role_block(roles, "rafter_slab", "minecraft:spruce_slab", type="top")
        for idx, u in enumerate(range(u0, u0 + width)):
            if idx % 2 == 0:
                _put(u, v0, w0 + 1, rafter_stair)
                _put(u, v0, w0 + 2, rafter_slab)
            else:
                _put(u, v0, w0 + 1, rafter_slab)
        return []

    if ptype == "trim.belt_course_mitered":
        belt = resolve_role_block(roles, "belt_stairs", "minecraft:stone_brick_stairs", facing="north", half="top", shape="straight")
        for u in range(u0, u0 + width):
            _put(u, v0, w0 + 1, belt)
        return []

    if ptype == "prop.bookshelf_wall":
        shelf = resolve_role_block(roles, "bookshelf", "minecraft:bookshelf")
        pilaster = resolve_role_block(roles, "pillar", "minecraft:spruce_log")
        if pilaster.id.endswith("_log") or pilaster.id.endswith("_wood"):
            pilaster = pilaster.with_defaults({"axis": "y"})
        cornice_stair = resolve_role_block(
            roles, "trim_stairs", "minecraft:spruce_stairs",
            facing="north", half="top", shape="straight",
        )
        cornice_slab = _resolve_derived_slab(
            roles, "table_top", "trim_stairs", "minecraft:spruce_slab", slab_type="bottom",
        )
        baseboard = _resolve_derived_slab(
            roles, "table_top", "trim_stairs", "minecraft:spruce_slab", slab_type="bottom",
        )

        if frame.host in HORIZONTAL:
            for u in range(u0, u0 + width):
                is_edge = width >= 3 and u in (u0, u0 + width - 1)
                for v in range(v0, v0 + height):
                    _put(u, v, w0, pilaster if is_edge else shelf)
                # 上冠コーニス (v0 + height が空きのとき)
                if _is_empty_cell(volume, frame.to_world(u, v0 + height, w0)):
                    _put(u, v0 + height, w0, cornice_stair if is_edge else cornice_slab)
                # 下部巾木トリム (v0, w0+1 が空きのとき)
                if _is_empty_cell(volume, frame.to_world(u, v0, w0 + 1)):
                    _put(u, v0, w0 + 1, baseboard)
        else:
            # floor ホスト時: w0 に本棚＋両端ピラスター、w0+1 に上冠スラブ
            for u in range(u0, u0 + width):
                is_edge = width >= 3 and u in (u0, u0 + width - 1)
                for v in range(v0, v0 + height):
                    _put(u, v, w0, pilaster if is_edge else shelf)
                    if _is_empty_cell(volume, frame.to_world(u, v, w0 + 1)):
                        _put(u, v, w0 + 1, cornice_slab)
        return []

    if ptype == "prop.dining_table_set":
        table_slab = resolve_role_block(roles, "table_top", "minecraft:spruce_slab", type="double")
        leg = resolve_role_block(roles, "table_leg", "minecraft:spruce_fence")
        cap = resolve_role_block(
            roles, "shutter", "minecraft:spruce_trapdoor",
            facing="south", half="bottom", open="false",
        )
        # floor フレーム (facing="south" 基準): v 軸は北 (-Z)、w 軸は上 (+Y)
        # v_table の北側 (v_table + 1) の椅子は背もたれ北 (facing="north") でテーブル向き
        # v_table の南側 (v_table - 1) の椅子は背もたれ南 (facing="south") でテーブル向き
        chair_north_side = resolve_role_block(
            roles, "chair_stairs", "minecraft:oak_stairs",
            facing="north", half="bottom", shape="straight",
        )
        chair_south_side = resolve_role_block(
            roles, "chair_stairs", "minecraft:oak_stairs",
            facing="south", half="bottom", shape="straight",
        )

        depth = height
        v_table = v0 + 1 if depth >= 3 else v0

        # 全幅連続天板: 両端に脚 (w0) + 脚上フラット天板キャップ (w0+1)、中間に上付きスラブ (w0)
        for u in range(u0, u0 + width):
            if u in (u0, u0 + width - 1):
                _put(u, v_table, w0, leg)
                _put(u, v_table, w0 + 1, cap)
            else:
                _put(u, v_table, w0, table_slab)

        # 椅子は必ず床上 w0 のテーブル側面へテーブル向きで配置
        chair_us = (
            list(range(u0 + 1, u0 + width - 1))
            if width >= 3
            else [u0 + width // 2]
        )
        if depth >= 3:
            for u in chair_us:
                _put(u, v0, w0, chair_south_side)
                _put(u, v0 + 2, w0, chair_north_side)
        elif depth == 2:
            for u in chair_us:
                _put(u, v0 + 1, w0, chair_north_side)
        return []

    if ptype == "prop.wall_lantern":
        bracket = resolve_role_block(roles, "lantern_bracket", "minecraft:oak_fence")
        lantern = resolve_role_block(roles, "lantern", "minecraft:lantern", hanging="true")
        _put(u0, v0 + 1, w0 + 1, bracket)
        _put(u0, v0, w0 + 1, lantern)
        return []

    if ptype == "prop.planter_box":
        soil = resolve_role_block(roles, "planter_soil", "minecraft:dirt")
        trim = resolve_role_block(roles, "planter_trim", "minecraft:spruce_trapdoor", facing="south", half="bottom", open="true")
        plant = resolve_role_block(roles, "planter_plant", "minecraft:oak_leaves", persistent="true")
        for u in range(u0, u0 + width):
            _put(u, v0, w0 + 1, soil)
            _put(u, v0, w0 + 2, trim)
            _put(u, v0 + 1, w0 + 1, plant)
        return []

    if ptype == "prop.lantern_chandelier":
        chain = resolve_role_block(roles, "chandelier_chain", "minecraft:iron_bars")
        arm = resolve_role_block(roles, "chandelier_arm", "minecraft:spruce_fence")
        lantern = resolve_role_block(roles, "lantern", "minecraft:lantern", hanging="true")
        _put(u0, v0, w0, chain)
        _put(u0, v0, w0 + 1, arm)
        _put(u0, v0, w0 + 2, lantern)
        if width >= 3:
            _put(u0 - 1, v0, w0 + 1, arm)
            _put(u0 + 1, v0, w0 + 1, arm)
            _put(u0 - 1, v0, w0 + 2, lantern)
            _put(u0 + 1, v0, w0 + 2, lantern)
        return []

    raise WorldForgeError(f"未対応の大型建築部品タイプです: {ptype!r}")


# ---------------------------------------------------------------------------
# 段階 1 基本形状プリミティブ群（回転体シェル・斜面・凹凸・断面押し出し）
# ---------------------------------------------------------------------------


def _inward_direction(
    dx: int, dz: int, target_set: set[tuple[int, int]], handedness: int,
) -> str | None:
    """外周段差セル ``(dx, dz)`` から ``target_set`` へ 4近傍面接触する内向き方位を返す。"""
    candidates = []
    for name in HORIZONTAL:
        delta = DIRECTIONS[name]
        nx, nz = dx + delta.x, dz + delta.z
        if (nx, nz) in target_set:
            # 距離が等しいときは半径ベクトルとの外積で選び、90° 回転後も同じ側を優先する。
            candidates.append((nx * nx + nz * nz, handedness * (dx * delta.z - dz * delta.x), name))
    return min(candidates)[2] if candidates else None


def _revolved_step_states(
    step: set[tuple[int, int]],
    inner_shell: set[tuple[int, int]],
    stair: BlockState,
    slab: BlockState,
    half: str,
    handedness: int,
) -> dict[tuple[int, int], BlockState]:
    facings: dict[tuple[int, int], str] = {}
    for dx, dz in step:
        facing = _inward_direction(dx, dz, inner_shell, handedness)
        if facing is not None:
            facings[(dx, dz)] = facing

    states: dict[tuple[int, int], BlockState] = {}
    for dx, dz in step:
        facing = facings.get((dx, dz))
        if facing is not None:
            # 背後の階段と直交接続できる場合は、凹角に沿う内向きを優先する。
            inner_corner = set()
            for direction in HORIZONTAL:
                delta = DIRECTIONS[direction]
                forward = (dx + delta.x, dz + delta.z)
                behind = facings.get((dx - delta.x, dz - delta.z))
                if forward in inner_shell and behind in (_CW[direction], _CCW[direction]):
                    inner_corner.add(forward)
            facing = _inward_direction(dx, dz, inner_corner, handedness) or facing
        else:
            neighbors = {
                direction: facings.get((dx + DIRECTIONS[direction].x, dz + DIRECTIONS[direction].z))
                for direction in HORIZONTAL
            }
            # 凸外角の両側の階段が、共通する対角の殻セルへ向く。
            corner = {
                direction for direction, other in neighbors.items()
                if other is not None and neighbors[other] == direction
            }
            if corner:
                facing = min(
                    corner, key=lambda name: handedness * (dx * DIRECTIONS[name].z - dz * DIRECTIONS[name].x),
                )

        if facing is not None:
            states[(dx, dz)] = stair.with_property("facing", facing).with_property("half", half)
        elif any((dx + ox, dz + oz) in inner_shell for ox in (-1, 1) for oz in (-1, 1)):
            states[(dx, dz)] = slab.with_property("type", half)
    return states


def _axis_cavity_intervals(
    wall: np.ndarray, thickness: float, bottom: float, top: float,
) -> list[tuple[float, float]]:
    # 壁の各線分を中心とするカプセルと軸との交差区間を除く。
    blocked = []
    for a, b in zip(wall[:-1], wall[1:], strict=True):
        hits = []
        for radius, y in (a, b):
            if radius <= thickness:
                half = math.sqrt((thickness - radius) * (thickness + radius))
                hits.extend((y - half, y + half))
        dr, dy = b - a
        if dr:
            normal = thickness * np.array((dy, -dr)) / math.hypot(dr, dy)
            for start in (a + normal, a - normal):
                t = -start[0] / dr
                if 0 <= t <= 1:
                    hits.append(float(start[1] + t * dy))
        if hits:
            blocked.append((min(hits), max(hits)))
    cavities = []
    cursor = bottom
    for lo, hi in sorted(blocked):
        if cursor < min(lo, top):
            cavities.append((cursor, min(lo, top)))
        cursor = max(cursor, hi)
    if cursor < top:
        cavities.append((cursor, top))
    return cavities


def _revolved_surface_field(
    center: Vec3, radii: Sequence[float], thickness: float, cap_bottom: bool, cap_top: bool,
    *, interpolation: Literal["linear", "pchip"] = "linear",
) -> GeometryField:
    x, y, z = center.x + 0.5, center.y, center.z + 0.5
    height = len(radii)
    top = y + height
    samples = np.asarray(radii)
    max_radius = float(samples.max())
    if not np.isfinite(samples).all() or max_radius <= 0:
        raise ValueError("回転体の最大半径は有限の正数でなければなりません")
    knots = y + np.arange(height) + 0.5
    if interpolation == "pchip" and height > 1:
        from scipy.interpolate import PchipInterpolator

        profile = PchipInterpolator(knots, samples)
        knots = np.linspace(knots[0], knots[-1], 32 * (height - 1) + 1)
        samples = profile(knots)
    heights = np.r_[y, knots, top]
    profile_radii = np.r_[samples[0], samples, samples[-1]]
    wall = np.column_stack((profile_radii, heights))
    if cap_bottom:
        wall = np.vstack(((0, y), wall))
    if cap_top:
        wall = np.vstack((wall, (0, top)))
    starts = wall[:-1]
    edges = np.diff(wall, axis=0)
    lengths = np.sum(edges**2, axis=1)
    segments = tuple((*a, *edge, length) for a, edge, length in zip(starts, edges, lengths, strict=True) if length > 0)

    def distance(points: np.ndarray) -> np.ndarray:
        xx, yy, zz = points.T
        radial = np.hypot(xx - x, zz - z)
        radius = np.interp(yy, heights, profile_radii)
        nearest = np.full(len(points), np.inf)
        for r, h, dr, dy, squared in segments:
            a, b = radial - r, yy - h
            t = np.clip((a * dr + b * dy) / squared, 0, 1)
            np.minimum(nearest, (a - dr * t)**2 + (b - dy * t)**2, out=nearest)
        # 開口端では側面を延長してから侵食し、端面で殻の外周だけを切る。
        if not cap_bottom:
            nearest = np.where(yy < y, np.minimum(nearest, (radial - profile_radii[0])**2), nearest)
        if not cap_top:
            nearest = np.where(yy > top, np.minimum(nearest, (radial - profile_radii[-1])**2), nearest)
        inside = radial < radius
        if cap_bottom:
            inside &= yy >= y
        if cap_top:
            inside &= yy <= top
        distance = np.sqrt(nearest)
        return np.where(inside, -distance, distance)

    def evaluate(points: np.ndarray) -> np.ndarray:
        outer = distance(points)
        yy = points[:, 1]
        return np.maximum(np.maximum(outer, np.maximum(y - yy, yy - top)), -outer - thickness)

    bottom_open = not cap_bottom and radii[0] > thickness
    top_open = not cap_top and radii[-1] > thickness
    seeds = tuple(
        (x, (lo + hi) / 2, z) for lo, hi in _axis_cavity_intervals(wall, thickness, y, top)
        if not ((lo == y and bottom_open) or (hi == top and top_open))
    )
    field = _SurfaceField(
        (x - max_radius, y, z - max_radius), (x + max_radius, top, z + max_radius),
        evaluate, cavity=lambda points: distance(points) + thickness, seeds=seeds,
    )
    field.symmetry_transforms = ("mirror_x", "mirror_z", "rot90_y")
    if cap_bottom == cap_top and np.array_equal(radii, np.asarray(radii)[::-1]):
        field.symmetry_transforms += ("mirror_y",)
        if cap_bottom and seeds and height % 2 == 1 and field.bounds.size.x == height and radii[0] > 0:
            # 同心球の間隔で、方位角も含めた軸交換後の境界のずれを上から抑える。
            relative = wall - (0, y + height / 2)
            t = np.clip(np.divide(
                -np.sum(relative[:-1] * edges, axis=1), lengths,
                out=np.zeros_like(lengths), where=lengths > 0,
            ), 0, 1)
            inner = np.linalg.norm(relative[:-1] + t[:, None] * edges, axis=1).min()
            outer = np.linalg.norm(relative, axis=1).max()
            if outer - inner <= 0.5:
                field.symmetry_transforms += ("rot90_x", "rot90_z")
    return field


def generate_revolved_shell(
    volume: Volume,
    center: Vec3,
    height: int,
    radius_fn: Callable[[float], float] | Sequence[float],
    *,
    thickness: float = 1,
    block: BlockState | str = "minecraft:stone_bricks",
    stair_block: BlockState | str | None = None,
    slab_block: BlockState | str | None = None,
    smooth_profile: bool = True,
    backing: bool = True,
    cap_top: bool = False,
    cap_bottom: bool = False,
    auto_connect: bool = True,
    mirrored: bool = False,
    source_id: str = "primitive.revolved_shell",
    solver: Literal["legacy", "surface"] = "legacy",
    constraints: PlacementConstraints | None = None,
) -> PrimitiveResult:
    """半径関数 ``r(t)``（``t in [0, 1]``）または半径列から 8 セクタ連続の回転体シェルを生成する。

    各段で ``_disc_offsets`` と ``_morphological_inner_disc`` を共用し、さらに隣接段との
    垂直・斜め段差を裏打ち保護（``backing=True``）することで 4連結気密ラスタライズを保証する。
    ``smooth_profile=True`` では気密殻の外側段差に面接触する階段/スラブを付加して輪郭を平滑化する。
    ``auto_connect=True`` は周囲の状態を参照し、配置したセルの接続状態を更新する。
    """
    if height < 1:
        raise WorldForgeError(f"height は 1 以上が必要です: {height}")
    if thickness < 1:
        raise WorldForgeError(f"thickness は 1 以上が必要です: {thickness}")

    radii: list[float] = []
    if callable(radius_fn):
        denom = max(1, height - 1)
        for dy in range(height):
            t = dy / denom if height > 1 else 0.0
            r_val = float(radius_fn(t))
            if r_val < 0.0:
                raise WorldForgeError(f"半径は 0 以上が必要です (dy={dy}): {r_val}")
            radii.append(r_val)
    else:
        if len(radius_fn) != height:
            raise WorldForgeError(
                f"radius_fn の長さ ({len(radius_fn)}) は height ({height}) と一致する必要があります"
            )
        for dy, r_raw in enumerate(radius_fn):
            r_val = float(r_raw)
            if r_val < 0.0:
                raise WorldForgeError(f"半径は 0 以上が必要です (dy={dy}): {r_val}")
            radii.append(r_val)

    state = _to_block_state(block)
    if _uses_surface(solver):
        field = _revolved_surface_field(center, radii, thickness, cap_bottom, cap_top)
        return _solve_surface(
            volume, field, state, source_id, constraints,
            palette=(stair_block, slab_block) if smooth_profile else (), exact=not smooth_profile,
        )
    outer_layers: list[set[tuple[int, int]]] = [_disc_offsets(r) for r in radii]
    inner_layers: list[set[tuple[int, int]]] = [
        _morphological_inner_disc(outer_layers[dy], max(0.0, radii[dy] - float(thickness)))
        for dy in range(height)
    ]

    if backing:
        # 上下段との共有面・共有辺に外気が来ないセルだけを空洞にする。
        # 同一段は内側円板の 8 近傍条件で保護される。
        neighbors = tuple((DIRECTIONS[d].x, DIRECTIONS[d].z) for d in HORIZONTAL)
        backing_layers = [
            {
                (x, z)
                for x, z in outer
                if math.hypot(x, z) < radius - thickness + 1
                and all((x + dx, z + dz) in outer for dx, dz in neighbors)
            }
            for outer, radius in zip(outer_layers, radii, strict=True)
        ]
        for dy in range(height):
            if dy > 0:
                inner_layers[dy] &= backing_layers[dy - 1]
            if dy + 1 < height:
                inner_layers[dy] &= backing_layers[dy + 1]

    if cap_bottom:
        inner_layers[0] = set()
    if cap_top:
        inner_layers[height - 1] = set()

    shell_layers: list[set[tuple[int, int]]] = [
        outer_layers[dy] - inner_layers[dy] for dy in range(height)
    ]

    placed_map: dict[Vec3, BlockState] = {}
    for dy in range(height):
        y = center.y + dy
        for dx, dz in sorted(shell_layers[dy], key=lambda p: (p[1], p[0])):
            placed_map[Vec3(center.x + dx, y, center.z + dz)] = state

    if smooth_profile and height >= 2:
        handedness = -1 if mirrored else 1
        resolved_stair = (
            _to_block_state(stair_block)
            if stair_block is not None
            else BlockState.of(_derive_variant_id(state.id, "stairs", "minecraft:stone_brick_stairs"))
        ).with_property("shape", "straight")
        resolved_slab = (
            _to_block_state(slab_block)
            if slab_block is not None
            else BlockState.of(_derive_variant_id(state.id, "slab", "minecraft:stone_brick_slab"))
        )
        for dy in range(height - 1):
            for support, trim, half in ((dy, dy + 1, "bottom"), (dy + 1, dy, "top")):
                step = shell_layers[support] - outer_layers[trim]
                states = _revolved_step_states(
                    step, shell_layers[trim], resolved_stair, resolved_slab, half, handedness,
                )
                for (dx, dz), trim_state in states.items():
                    pos = Vec3(center.x + dx, center.y + trim, center.z + dz)
                    placed_map.setdefault(pos, trim_state)

    placed_cells = tuple(sorted(placed_map.keys(), key=lambda p: (p.y, p.z, p.x)))
    for pos in placed_cells:
        volume.set(pos, placed_map[pos], source_id=source_id)
    if auto_connect:
        AutoStateLinker().apply(volume, target_positions=placed_cells)

    return PrimitiveResult(
        source_id=source_id,
        placed_cells=placed_cells,
        carved_cells=(),
    )


def _resolve_slope_ratio(slope_ratio: tuple[int, int] | float | int) -> float:
    if isinstance(slope_ratio, tuple):
        if len(slope_ratio) != 2:
            raise WorldForgeError(f"slope_ratio タプルは (rise, run) の2要素が必要です: {slope_ratio}")
        num, den = slope_ratio
        if den <= 0 or num <= 0:
            raise WorldForgeError(f"slope_ratio の分子・分母は正の値が必要です: {slope_ratio}")
        ratio = float(num) / float(den)
    else:
        ratio = float(slope_ratio)
    if ratio < (1.0 / 3.0) - 1e-9 or ratio > 3.0 + 1e-9:
        raise WorldForgeError(f"slope_ratio は 1:3 (0.333..) 〜 3:1 (3.0) の範囲が必要です: {slope_ratio}")
    return ratio


def _pitched_profile(
    run: int,
    slope_ratio: tuple[int, int] | float | int,
    curve: str,
    curve_strength: float,
) -> list[tuple[int, int]]:
    if run < 1:
        raise WorldForgeError(f"斜面方向の列数は 1 以上が必要です: {run}")
    if curve not in ("linear", "convex", "concave"):
        raise WorldForgeError(f"curve は linear / convex / concave のいずれかが必要です: {curve!r}")
    if not 0.0 <= curve_strength <= 0.8:
        raise WorldForgeError(f"curve_strength は 0.0〜0.8 の範囲が必要です: {curve_strength}")

    ratio = _resolve_slope_ratio(slope_ratio)
    strength = {"linear": 0.0, "convex": curve_strength, "concave": -curve_strength}[curve]
    heights = [2]
    for r in range(1, run):
        s = r / (run - 1)
        rise = ratio * r * (1.0 + strength * (1.0 - s))
        heights.append(2 + math.floor(2.0 * rise + 0.5))

    # 始点だけは次の列との差で、以降は手前の列との差で表面形状を選ぶ。
    return [
        (height, height - heights[r - 1] if r else heights[min(1, run - 1)] - height)
        for r, height in enumerate(heights)
    ]


def _straight_stair(state: BlockState, facing: str, half: str = "bottom") -> BlockState:
    return state.with_property("facing", facing).with_property("half", half).with_property("shape", "straight")


def _place_pitched_surface(
    volume: Volume,
    columns: Mapping[Vec3, tuple[int, int, str]],
    faces: tuple[str, ...],
    *,
    block: BlockState | str,
    stair_block: BlockState | str | None,
    slab_block: BlockState | str | None,
    backing: bool,
    backing_block: BlockState | str | None,
    base_y: int | None,
    auto_connect: bool,
    source_id: str,
) -> tuple[Vec3, ...]:
    full = _to_block_state(block)
    back = _to_block_state(backing_block) if backing_block is not None else full
    stair = (
        _to_block_state(stair_block)
        if stair_block is not None
        else BlockState.of(_derive_variant_id(full.id, "stairs", "minecraft:spruce_stairs"))
    )
    slab = (
        _to_block_state(slab_block)
        if slab_block is not None
        else BlockState.of(_derive_variant_id(full.id, "slab", "minecraft:spruce_slab"))
    ).with_property("type", "bottom")
    stairs = {face: _straight_stair(stair, _OPPOSITE[face]) for face in faces}
    offsets = tuple(DIRECTIONS[face] for face in faces)

    surface: dict[Vec3, BlockState] = {}
    supports: set[Vec3] = set()
    for column, (height, delta, face) in columns.items():
        top_y = column.y + (height - 1) // 2
        top = Vec3(column.x, top_y, column.z)
        state = slab if height % 2 else stairs[face] if delta >= 2 else full
        surface[top] = state

        bottom_y = top_y
        if backing:
            for offset in offsets:
                neighbor = columns.get(column + offset)
                if neighbor is None:
                    continue
                neighbor_y = column.y + (neighbor[0] - 1) // 2
                if neighbor_y == top_y and state != full and top_y > column.y:
                    neighbor_y -= 1
                bottom_y = min(bottom_y, neighbor_y)
        if base_y is not None:
            bottom_y = min(bottom_y, base_y)
        supports.update(Vec3(column.x, y, column.z) for y in range(bottom_y, top_y))

    placed_cells = tuple(sorted(surface.keys() | supports, key=lambda p: (p.y, p.z, p.x)))
    for pos in placed_cells:
        if pos in surface:
            state = surface[pos]
        else:
            # 登り向きの階段は正面が支持セルに接するため、その面を欠く出隅にはならない。
            hidden = all(
                pos + offset in supports or surface.get(pos + offset) in (full, stairs[face])
                for face, offset in zip(faces, offsets, strict=True)
            )
            state = back if backing and hidden else full
        volume.set(pos, state, source_id=source_id)
    if auto_connect:
        AutoStateLinker().apply(volume, target_positions=placed_cells)
    return placed_cells


def _pitched_surface_field(
    origin, across, up, width, run, slope_ratio, curve, curve_strength, backing,
    *, base_y=None, join_type=None, backing_block=None,
):
    ratio = _resolve_slope_ratio(slope_ratio)
    strength = {"linear": 0.0, "convex": curve_strength, "concave": -curve_strength}[curve]
    thin_linear_plane = join_type is None and not backing and base_y is None and curve == "linear"

    def rise(coordinate, length):
        if length == 1:
            return np.zeros_like(coordinate)
        if thin_linear_plane:
            return ratio * (coordinate - 0.5)
        distance = np.clip(coordinate - 0.5, 0, length - 1)
        return ratio * distance * (1 + strength * (1 - distance / (length - 1)))

    def roof(u, r):
        primary = rise(r, run) + 1
        if join_type is None:
            return primary
        cross = rise(u, width) + 1
        return np.minimum(primary, cross) if join_type == "hip" else np.maximum(primary, cross)

    thickness = 1 + ratio * (1 + abs(strength)) if backing else 0.5
    bottom = base_y - origin.y if base_y is not None else 0
    if thin_linear_plane:
        bottom = min(bottom, float(roof(0, 0)) - thickness)
    minimum = (0, bottom, 0)
    maximum = (width, float(roof(width, run)), run)

    def evaluate(points):
        u, v, r = points.T
        top = roof(u, r)
        distance = np.maximum(_box_distance(points, minimum, maximum), v - top)
        return distance if base_y is not None else np.maximum(distance, top - thickness - v)

    def role_at(point):
        u, v, r = np.floor(point)
        covered = roof(u - 0.5 if join_type is not None else u + 0.5, r - 0.5)
        return "backing" if r > 0 and v + 1 <= covered and v + 1 < roof(u + 0.5, r + 0.5) else "roof"

    field = _local_surface(
        origin, (across, Vec3(0, 1, 0), up), minimum, maximum, evaluate,
        role_at=role_at if backing and backing_block is not None else None,
    )
    if join_type is None:
        field.symmetry_transforms = ("mirror_x" if across.x else "mirror_z",)
    return field


def generate_pitched_plane(
    volume: Volume,
    origin: Vec3,
    width: int,
    run: int,
    *,
    facing: str = "south",
    slope_ratio: tuple[int, int] | float | int = (1, 1),
    curve: str = "linear",
    curve_strength: float = 0.35,
    block: BlockState | str = "minecraft:spruce_planks",
    stair_block: BlockState | str | None = None,
    slab_block: BlockState | str | None = None,
    backing: bool = True,
    backing_block: BlockState | str | None = None,
    fill_under: bool = False,
    base_y: int | None = None,
    source_id: str = "primitive.pitched_plane",
    solver: Literal["legacy", "surface"] = "legacy",
    constraints: PlacementConstraints | None = None,
) -> PrimitiveResult:
    """軒先の左端から登る斜面を、半ブロック精度で volume に配置する。

    facing は下り方向、幅はその時計回り方向。backing は段差間を塞ぎ、
    backing_block は下り方向の隣接セルに隠れる支持部だけに用いる。
    fill_under=True なら下面をワールド座標の base_y（省略時は origin.y）まで充填する。
    solver="surface" で裏打ちも下埋めもない直線斜面は、垂直厚 0.5 ブロックの薄板とする。
    戻り値の end_pos は幅方向の始点側にある最終列の表面セル。
    """
    if width < 1:
        raise WorldForgeError(f"width は 1 以上が必要です: {width}")
    if facing not in HORIZONTAL:
        raise WorldForgeError(f"facing は north/south/east/west のいずれかが必要です: {facing!r}")
    if fill_under and base_y is not None and base_y > origin.y:
        raise WorldForgeError(f"base_y は origin.y 以下が必要です: {base_y}")

    profile = _pitched_profile(run, slope_ratio, curve, curve_strength)
    up = DIRECTIONS[_OPPOSITE[facing]]
    lateral = DIRECTIONS[_CW[facing]]
    if _uses_surface(solver):
        field = _pitched_surface_field(
            origin, lateral, up, width, run, slope_ratio, curve, curve_strength, backing,
            base_y=(origin.y if base_y is None else base_y) if fill_under else None, backing_block=backing_block,
        )
        result = _solve_surface(
            volume, field, block, source_id, constraints, palette=(stair_block, slab_block),
            role_blocks={"backing": backing_block} if backing_block is not None else None, role="roof",
        )
        end_pos = origin + up * (run - 1) + Vec3(0, (profile[-1][0] - 1) // 2, 0)
        return replace(result, end_pos=end_pos)
    columns = {
        origin + up * r + lateral * u: (height, delta, facing)
        for r, (height, delta) in enumerate(profile)
        for u in range(width)
    }
    placed_cells = _place_pitched_surface(
        volume, columns, (facing,),
        block=block, stair_block=stair_block, slab_block=slab_block,
        backing=backing, backing_block=backing_block,
        base_y=(origin.y if base_y is None else base_y) if fill_under else None,
        auto_connect=False, source_id=source_id,
    )
    end_pos = origin + up * (run - 1) + Vec3(0, (profile[-1][0] - 1) // 2, 0)
    return PrimitiveResult(source_id=source_id, placed_cells=placed_cells, carved_cells=(), end_pos=end_pos)


def generate_pitched_join(
    volume: Volume,
    origin: Vec3,
    run: int,
    cross_run: int,
    *,
    facing: str = "south",
    cross_facing: str = "east",
    join_type: Literal["hip", "valley"] = "hip",
    slope_ratio: tuple[int, int] | float | int = (1, 1),
    curve: str = "linear",
    curve_strength: float = 0.35,
    block: BlockState | str = "minecraft:spruce_planks",
    stair_block: BlockState | str | None = None,
    slab_block: BlockState | str | None = None,
    backing: bool = True,
    backing_block: BlockState | str | None = None,
    auto_connect: bool = True,
    source_id: str = "primitive.pitched_join",
    solver: Literal["legacy", "surface"] = "legacy",
    constraints: PlacementConstraints | None = None,
) -> PrimitiveResult:
    """共通の軒先 origin から直交する二方向に登る矩形の接合斜面を配置する。

    run と cross_run はそれぞれ facing と cross_facing の逆方向への列数。
    hip は二斜面の低い方、valley は高い方の高さを採用する。
    backing は段差間を塞ぎ、auto_connect は配置したセルに階段接続を適用する。
    """
    if facing not in HORIZONTAL or cross_facing not in (_CW[facing], _CCW[facing]):
        raise WorldForgeError("facing と cross_facing には直交する水平方位が必要です")
    if join_type not in ("hip", "valley"):
        raise WorldForgeError(f"join_type は hip / valley のいずれかが必要です: {join_type!r}")

    profile = _pitched_profile(run, slope_ratio, curve, curve_strength)
    cross_profile = _pitched_profile(cross_run, slope_ratio, curve, curve_strength)
    up = DIRECTIONS[_OPPOSITE[facing]]
    cross_up = DIRECTIONS[_OPPOSITE[cross_facing]]
    if _uses_surface(solver):
        field = _pitched_surface_field(
            origin, cross_up, up, cross_run, run, slope_ratio, curve, curve_strength, backing,
            join_type=join_type, backing_block=backing_block,
        )
        return _solve_surface(
            volume, field, block, source_id, constraints, palette=(stair_block, slab_block),
            role_blocks={"backing": backing_block} if backing_block is not None else None, role="roof",
        )
    choose = min if join_type == "hip" else max
    columns: dict[Vec3, tuple[int, int, str]] = {}
    for r, (height, delta) in enumerate(profile):
        for u, (cross_height, cross_delta) in enumerate(cross_profile):
            column = origin + up * r + cross_up * u
            # 稜線末端では、登り方向に接続相手が残る方へ階段を向ける。
            cross_at_hip_end = (
                join_type == "hip" and height == cross_height
                and 0 < r == run - 1 and u < cross_run - 1
            )
            if choose(height, cross_height) == height and not cross_at_hip_end:
                columns[column] = (height, delta, facing)
            else:
                columns[column] = (cross_height, cross_delta, cross_facing)

    placed_cells = _place_pitched_surface(
        volume, columns, (facing, cross_facing),
        block=block, stair_block=stair_block, slab_block=slab_block,
        backing=backing, backing_block=backing_block, base_y=None,
        auto_connect=auto_connect, source_id=source_id,
    )
    return PrimitiveResult(source_id=source_id, placed_cells=placed_cells, carved_cells=())


def _is_full_opaque_cell(volume: Volume, pos: Vec3) -> bool:
    """セルが 6 面すべて 256px 占有の完全フルブロックであるか VisualShape 正本から判定する。"""
    state = volume.get(pos)
    if state is None or state.id in _AIR_IDS:
        return False
    cached = _FULL_CUBE_CACHE.get(state)
    if cached is not None:
        return cached
    try:
        shape = visual_shape_for_state(state)
        is_full = bool(all(int(word) == _FULL_FACE_WORD for word in shape.vis_face16.flat))
    except WorldForgeError:
        is_full = False
    _FULL_CUBE_CACHE[state] = is_full
    return is_full


def generate_depth_relief(
    volume: Volume,
    origin: Vec3,
    width: int,
    height: int,
    depth: int,
    *,
    normal: str = "south",
    block: BlockState | str = "minecraft:stone_bricks",
    stepped: bool = True,
    auto_backing: bool = True,
    backing_block: BlockState | str | None = None,
    insets: Sequence[tuple[int, int]] | None = None,
    edge_profile: Literal["square", "bevel"] = "square",
    auto_connect: bool = True,
    source_id: str = "primitive.depth_relief",
    solver: Literal["legacy", "surface"] = "legacy",
    constraints: PlacementConstraints | None = None,
) -> PrimitiveResult:
    """壁の左下の origin を基準に、正の depth で張り出し、負の depth で彫り込む。

    insets は壁面に近い段から順に、左右・上下それぞれの端から縮めるセル数を指定する。
    段数は abs(depth) と一致させる。省略すると stepped に従って段形状を決める。
    bevel は露出した上下縁を階段で面取りし、auto_connect は配置セルの接続状態を解決する。
    auto_backing は彫込みの周囲と、張り出しの面取りの背後にフルブロックを補う。
    """
    if width < 1:
        raise WorldForgeError(f"width は 1 以上が必要です: {width}")
    if height < 1:
        raise WorldForgeError(f"height は 1 以上が必要です: {height}")
    if depth == 0:
        raise WorldForgeError("depth は 0 以外（正=張り出し / 負=彫込み）が必要です")
    if normal not in HORIZONTAL:
        raise WorldForgeError(f"normal は north/south/east/west のいずれかが必要です: {normal!r}")
    if edge_profile not in ("square", "bevel"):
        raise WorldForgeError(f"edge_profile は square / bevel のいずれかが必要です: {edge_profile!r}")

    max_u, max_v = (width - 1) // 2, (height - 1) // 2
    if insets is None:
        insets = [
            (min(layer, max_u), min(layer, max_v)) for layer in range(abs(depth))
        ] if stepped else [(0, 0)] * abs(depth)
    elif len(insets) != abs(depth) or any(not (0 <= u <= max_u and 0 <= v <= max_v) for u, v in insets):
        raise WorldForgeError("insets は深さ段ごとに領域が残る横・縦縮小量を指定してください")

    state = _to_block_state(block)
    back_state = _to_block_state(backing_block) if backing_block is not None else state
    w_axis = DIRECTIONS[normal]
    v_axis = Vec3(0, 1, 0)
    u_axis = _cross(v_axis, w_axis)

    def _to_world(u: int, v: int, w: int) -> Vec3:
        return origin + u_axis * u + v_axis * v + w_axis * w

    bevel = edge_profile == "bevel"
    stairs: dict[tuple[str, str], BlockState] = {}
    if bevel:
        stair = BlockState.of(_derive_variant_id(state.id, "stairs", "minecraft:stone_brick_stairs"))
        left, right = _CCW[normal], _CW[normal]
        if depth < 0:
            left, right = right, left
        stairs = {
            (face, half): _straight_stair(stair, face, half)
            for face in (_OPPOSITE[normal], left, right)
            for half in ("bottom", "top")
        }

    placed: list[Vec3] = []
    carved: list[Vec3] = []
    backing_local: set[tuple[int, int, int]] = set()
    layers: dict[tuple[int, int, int], BlockState | None] = {}
    for layer, (inset_u, inset_v) in enumerate(insets):
        w = layer + 1 if depth > 0 else -layer
        u_min, u_max = inset_u, width - inset_u - 1
        v_min, v_max = inset_v, height - inset_v - 1
        front_insets = insets[layer + 1] if depth > 0 and layer + 1 < len(insets) else None
        for v in range(v_min, v_max + 1):
            for u in range(u_min, u_max + 1):
                layers[u, v, w] = state if depth > 0 else None
                if not bevel or v_min == v_max or v not in (v_min, v_max):
                    continue
                if front_insets is not None:
                    front_u, front_v = front_insets
                    if front_u <= u < width - front_u and front_v <= v < height - front_v:
                        continue
                half = "bottom" if (v == v_max) == (depth > 0) else "top"
                face = _OPPOSITE[normal]
                if u_max - u_min >= 2:
                    if u == u_min:
                        face = left
                    elif u == u_max:
                        face = right
                layers[u, v, w] = stairs[face, half]
                if auto_backing and w == 1:
                    backing_local.add((u, v, 0))

    if auto_backing and depth < 0:
        for u, v, w in layers:
            for du in (-1, 0, 1):
                for dv in (-1, 0, 1):
                    for dw in (-1, 0):
                        neighbor = (u + du, v + dv, w + dw)
                        if neighbor not in layers:
                            backing_local.add(neighbor)

    if _uses_surface(solver):
        if backing_block is not None:
            back_state = _surface_material(back_state, constraints or PlacementConstraints(),
                                           default_block_index(), source_id)
        if (skipped := getattr(volume, "geometry_skipped_positions", None)) is not None:
            reservations = getattr(volume, "geometry_clearances", ())
            for local in layers.keys() | backing_local:
                pos = _to_world(*local)
                if any(clearance.bounds.contains(pos) for clearance in reservations):
                    skipped.add(pos)
        w_min, w_max = (1, depth + 1) if depth > 0 else (depth + 1, 1)

        def evaluate(points):
            _, v, w = points.T
            distance = np.full(len(points), np.inf)
            for layer, (u0, v0) in enumerate(insets):
                front = layer + 1 if depth > 0 else -layer
                lo, hi = (u0, v0, front), (width - u0, height - v0, front + 1)
                edge = _box_distance(points, lo, hi)
                if bevel and height - 2 * v0 > 1:
                    taper = (w - front) / 2 if depth > 0 else (front + 1 - w) / 2
                    edge = np.maximum(edge, np.maximum(v0 - v, v - (height - v0)) + taper)
                distance = np.minimum(distance, edge)
            return distance

        field = _local_surface(
            origin, (u_axis, v_axis, w_axis), (0, 0, w_min), (width, height, w_max), evaluate,
        )
        editable = ()
        if depth < 0:
            editable = getattr(volume, "geometry_host_sources", None)
            if editable is None:
                editable = {volume.source_id_at(_to_world(*cell)) for cell in layers}
        result = _solve_surface(
            volume, field, state, source_id, constraints, editable=editable, carve_only=depth < 0,
        )
        backing_cells = {
            pos: back_state for local in backing_local
            if not _is_full_opaque_cell(volume, pos := _to_world(*local))
        }
        if backing_cells:
            backing_result = _solve_surface(
                volume, _cell_surface(backing_cells), back_state, source_id, constraints,
                role_blocks={str(back_state): back_state}, exact=True,
            )
            result = replace(
                result, placed_cells=(*result.placed_cells, *backing_result.placed_cells),
                locked_stair_positions=result.locked_stair_positions | backing_result.locked_stair_positions,
            )
        return replace(result, clearances=tuple(
            ClearanceReservation(source_id, "opening", AABB(pos, pos)) for pos in result.carved_cells
        ))

    order = sorted(layers, key=lambda c: (c[2], c[1], c[0])) if depth < 0 else layers
    for u, v, w in order:
        pos = _to_world(u, v, w)
        cell = layers[u, v, w]
        if cell is None:
            volume.set(pos, _AIR, source_id=source_id)
            carved.append(pos)
        else:
            volume.set(pos, cell, source_id=source_id)
            placed.append(pos)

    for u, v, w in sorted(backing_local, key=lambda c: (c[2], c[1], c[0])):
        pos = _to_world(u, v, w)
        if not _is_full_opaque_cell(volume, pos):
            volume.set(pos, back_state, source_id=source_id)
            placed.append(pos)

    if bevel and auto_connect:
        AutoStateLinker().apply(volume, target_positions=placed)
    return PrimitiveResult(source_id=source_id, placed_cells=tuple(placed), carved_cells=tuple(carved))


_SECTION_ROTATION_TRANSFORMS: dict[str, Transform] = {
    "east": Transform.identity(),
    "south": Transform.rotation(90, Vec3(0, 0, 0)),
    "west": Transform.rotation(180, Vec3(0, 0, 0)),
    "north": Transform.rotation(270, Vec3(0, 0, 0)),
}


def _orient_section_state(state: BlockState, seg_dir: str) -> BlockState:
    if state.id.endswith("_stairs") and state.get("facing") is None:
        state = state.with_property("facing", "north")
    rotated = _SECTION_ROTATION_TRANSFORMS[seg_dir].apply_state(state)
    axis = state.get("axis")
    return rotated if axis is None else rotated.with_property("axis", axis)


def _section_miter_shift(direction: str, adjacent: str | None) -> int:
    if adjacent == _CW[direction]:
        return -1
    if adjacent == _CCW[direction]:
        return 1
    return 0


def _diagnose_section_contacts(
    section: Mapping[tuple[int, int], BlockState],
    linker: AutoStateLinker,
) -> tuple[SectionContactNotice, ...]:
    from worldforge.verify.contact import VisualShapeCache, is_valid_structural_contact

    sample = BlockVolume()
    for (s, v), state in section.items():
        if state.id not in _AIR_IDS:
            sample.set(Vec3(0, v, s), state)
            sample.set(Vec3(1, v, s), state)
    linker.apply(sample)
    shapes = VisualShapeCache()
    notices: list[SectionContactNotice] = []
    for s, v in sorted(section):
        state = sample.get(Vec3(0, v, s))
        if state is None:
            continue
        for (ns, nv), face in (((s + 1, v), "south"), ((s, v + 1), "up")):
            neighbor = sample.get(Vec3(0, nv, ns))
            if neighbor is None:
                continue
            try:
                shape, neighbor_shape = shapes.get(state), shapes.get(neighbor)
            except WorldForgeError:
                # 形状データがないブロックの接触画素数は判定できない。
                continue
            valid, pixels = is_valid_structural_contact(state, shape, face, neighbor, neighbor_shape)
            if not valid and pixels == 0:
                notices.append(SectionContactNotice(((s, v), (ns, nv))))
    return tuple(notices)


def _resolve_section_axes(
    volume: Volume,
    placed: dict[Vec3, BlockState],
    directions: Mapping[Vec3, str],
    index: BlockIndex,
) -> None:
    from worldforge.verify.contact import VisualShapeCache

    shapes = VisualShapeCache()
    resolved: dict[Vec3, BlockState] = {}
    for pos, seg_dir in directions.items():
        state = placed[pos]
        span_axis = "x" if seg_dir in ("east", "west") else "z"
        exposed_areas: dict[str, float] = {}
        neighbor_axes: list[str] = []
        for face, offset in DIRECTIONS.items():
            neighbor_pos = pos + offset
            neighbor = placed[neighbor_pos] if neighbor_pos in placed else volume.get(neighbor_pos)
            exposed = 256
            if neighbor is not None and neighbor.id not in _AIR_IDS:
                try:
                    exposed -= shapes.get(neighbor).face_pixel_count(OPPOSITE_FACE[face])
                except WorldForgeError:
                    # 形状データがない隣接ブロックには端面の被覆を仮定しない。
                    pass
                axis = neighbor.get("axis")
                if axis is not None:
                    neighbor_axes.append(axis)
                elif (neighbor_dir := directions.get(neighbor_pos)) is not None:
                    neighbor_axes.append("x" if neighbor_dir in ("east", "west") else "z")
            if exposed:
                exposed_areas[face] = exposed

        context = OrientationContext(
            role="beam",
            primary_faces=tuple(face for face in (_CW[seg_dir], _CCW[seg_dir]) if face in exposed_areas),
            exposed_areas=exposed_areas,
            long_horiz_axis=span_axis,
            span_axis=span_axis,
            neighbor_axes=tuple(neighbor_axes),
        )
        resolved[pos] = evaluate_axis_orientation(state, context, index).resolved_state
    placed.update(resolved)


def extrude_profile_section(
    volume: Volume,
    section_cells: Sequence[tuple[int, int] | tuple[int, int, BlockState | str]],
    *,
    origin: Vec3 | None = None,
    direction: str = "east",
    length: int | None = None,
    path: Sequence[Vec3] | None = None,
    block: BlockState | str = "minecraft:stone_bricks",
    corner_mode: str = "miter",
    closed_loop: bool = False,
    auto_connect: bool = True,
    source_id: str = "primitive.section_extrusion",
    solver: Literal["legacy", "surface"] = "legacy",
    constraints: PlacementConstraints | None = None,
) -> PrimitiveResult:
    """2D 断面セル列 ``(s, v[, block])`` を指定軸または直交折れ線パスに沿って押し出す。

    - ``s``: パス進行方向に対する右方向（``_CW[dir]``）オフセット
    - ``v``: 鉛直 ``+Y`` オフセット
    - ``corner_mode="miter"``: 90度折れ曲がりコーナーで外角の自動連続充填・内角の重複トリミングを行う。
    - ``auto_connect=True``: 周囲を参照し、この呼び出しで配置したセルの状態を自動接続する。
      コンパイラで一括接続する場合は ``False`` を指定する。
    - 明示軸はワールド座標の指定として保持し、軸未指定の軸ブロックは周囲の露出から評価する。
    - 断面内の 0px 非接触は生成結果の ``notices`` に記録する。
    """
    if not section_cells:
        raise WorldForgeError("section_cells は 1 セル以上が必要です")
    if corner_mode not in ("miter", "none"):
        raise WorldForgeError(f"corner_mode は miter / none のいずれかが必要です: {corner_mode!r}")

    surface = _uses_surface(solver)
    default_state = _to_block_state(block)
    parsed_section: dict[tuple[int, int], BlockState] = {}
    for item in section_cells:
        if len(item) == 2:
            s_off, v_off = item
            parsed_section[int(s_off), int(v_off)] = default_state
        elif len(item) == 3:
            s_off, v_off, cell_blk = item
            parsed_section[int(s_off), int(v_off)] = _to_block_state(cell_blk)
        else:
            raise WorldForgeError(f"section_cells の要素は (s, v) または (s, v, block) が必要です: {item!r}")

    # パス頂点列を正規化
    if path is not None:
        if origin is not None or length is not None:
            raise WorldForgeError("path と origin/length は同時に指定できません")
        if len(path) < 2:
            raise WorldForgeError("path には 2 点以上が必要です")
        pts = list(path)
        if closed_loop and pts[-1] != pts[0]:
            pts.append(pts[0])
    else:
        if origin is None or length is None:
            raise WorldForgeError("path 未指定時は origin と length の双方が必要です")
        if direction not in HORIZONTAL:
            raise WorldForgeError(f"direction は north/south/east/west のいずれかが必要です: {direction!r}")
        if length < 1:
            raise WorldForgeError(f"length は 1 以上が必要です: {length}")
        pts = [origin, origin + DIRECTIONS[direction] * (length - 1)]

    # 頂点列 -> 水平直交セグメント列へ圧縮正規化
    segments: list[tuple[Vec3, Vec3, str, int]] = []
    for i in range(len(pts) - 1):
        p0, p1 = pts[i], pts[i + 1]
        if p0 == p1:
            continue
        dx, dy, dz = p1.x - p0.x, p1.y - p0.y, p1.z - p0.z
        if dy != 0 or ((dx != 0) and (dz != 0)):
            raise WorldForgeError(f"path の各区間は水平直交である必要があります: {p0} -> {p1}")
        seg_len = abs(dx) + abs(dz)
        unit = Vec3(dx // seg_len, 0, dz // seg_len)
        seg_dir = _vec_to_direction(unit)
        if segments and segments[-1][2] == seg_dir:
            prev_p0, _, _, prev_len = segments[-1]
            segments[-1] = (prev_p0, p1, seg_dir, prev_len + seg_len)
        else:
            segments.append((p0, p1, seg_dir, seg_len))

    if path is None and length == 1:
        segments.append((pts[0], pts[0], direction, 0))
    elif not segments:
        raise WorldForgeError("有効な押し出し区間がありません")

    linker = AutoStateLinker()
    notices = _diagnose_section_contacts(parsed_section, linker)
    index = default_block_index()
    auto_axis_blocks = {
        state.id
        for state in parsed_section.values()
        if state.get("axis") is None
        and (record := index.get(state.id)) is not None
        and ("axis" in record.properties or "axis" in record.default_properties)
    }
    n_seg = len(segments)
    placed_map: dict[Vec3, BlockState] = {}
    axis_directions: dict[Vec3, str] = {}
    shifts: list[tuple[int, int]] = []
    for idx, (_, _, seg_dir, _) in enumerate(segments):
        prev_dir = segments[idx - 1][2] if idx > 0 or closed_loop else None
        next_dir = segments[(idx + 1) % n_seg][2] if idx + 1 < n_seg or closed_loop else None
        shifts.append(
            (_section_miter_shift(seg_dir, prev_dir), _section_miter_shift(seg_dir, next_dir))
            if corner_mode == "miter" else (0, 0)
        )

    for idx, (p0, _p1, seg_dir, seg_len) in enumerate(segments):
        d_vec = DIRECTIONS[seg_dir]
        r_vec = DIRECTIONS[_CW[seg_dir]]
        start_shift, end_shift = shifts[idx]
        prev_start_shift, prev_end_shift = shifts[idx - 1]
        _, _, prev_dir, prev_len = segments[idx - 1]

        for (s_off, v_off), raw_state in parsed_section.items():
            t_start = s_off * start_shift
            t_end = seg_len + s_off * end_shift
            if t_start > t_end:
                continue
            cell_state = _orient_section_state(raw_state, seg_dir)
            start_state = cell_state
            prev_run = prev_len + s_off * (prev_end_shift - prev_start_shift)
            if start_shift and prev_run > 0 and raw_state.id.endswith("_stairs"):
                # 退出側が折点の 1 セルだけでも、進入側の向きを保持する。
                start_state = _orient_section_state(raw_state, prev_dir)
            for t in range(t_start, t_end + 1):
                pos = p0 + (d_vec * t) + (r_vec * s_off) + Vec3(0, v_off, 0)
                placed_map[pos] = start_state if t == t_start else cell_state
                if raw_state.id in auto_axis_blocks and raw_state.get("axis") is None:
                    axis_directions[pos] = seg_dir
                else:
                    axis_directions.pop(pos, None)

    _resolve_section_axes(volume, placed_map, axis_directions, index)
    placed_cells = tuple(sorted(placed_map.keys(), key=lambda p: (p.y, p.z, p.x)))
    locked_stairs = frozenset(
        pos for pos, state in placed_map.items()
        if state.id.endswith("_stairs") and state.get("shape") in (
            "outer_left", "outer_right", "inner_left", "inner_right",
        )
    )
    if surface:
        if not placed_map:
            return PrimitiveResult(source_id, (), (), end_pos=segments[-1][1], notices=notices)

        def read(pos: Vec3) -> BlockState | None:
            return placed_map[pos] if pos in placed_map else volume.get(pos)

        fixed = locked_stairs if not constraints or not (
            constraints.normal_placement_only or constraints.survival_state_only
        ) else frozenset()
        connected = {
            pos: linker.resolve_local_state(pos, state, read, locked_positions=fixed)
            for pos, state in placed_map.items()
        }
        result = _solve_surface(
            volume, _cell_surface(placed_map, connected=connected), default_state, source_id, constraints,
            role_blocks={str(state): state for state in placed_map.values()}, exact=True,
        )
        auto_axes = frozenset(axis_directions.keys() & set(result.placed_cells))
        for pos in auto_axes:
            volume.set(pos, volume.get(pos), replace(volume.attributes(pos), axis_auto=True), source_id=source_id)
        return replace(result, end_pos=segments[-1][1], notices=notices, auto_axis_cells=auto_axes)
    for pos in placed_cells:
        volume.set(pos, placed_map[pos], source_id=source_id)
    if auto_connect:
        linker.apply(volume, target_positions=placed_cells, locked_positions=locked_stairs)

    return PrimitiveResult(
        source_id=source_id,
        placed_cells=placed_cells,
        carved_cells=(),
        end_pos=segments[-1][1],
        notices=notices,
        auto_axis_cells=frozenset(axis_directions),
        locked_stair_positions=locked_stairs,
    )
