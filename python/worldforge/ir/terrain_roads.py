"""WF-32: 地形追従街路・アプローチ階段・河川橋ルータ＆ネットワークビルダー。

2D 標高マップ・水面マスク・建物占有/クリアランス除外マスク上で、標高差・急勾配・
水面横断に重み付けした決定論的 A* ルータ ``route_contour_road`` と、ルートに沿って
平坦舗装・アプローチ階段・河川/渓谷橋・縁石・街灯・頭上自動伐開（``carve``）を
構築する ``build_terrain_road_network`` を提供する。

すべての出力セルへ階層 ``sourceId``
（``site.road.<id>.paving``, ``site.road.<id>.stairs``, ``site.road.<id>.bridge``,
``site.road.<id>.lantern``）および道路クリアランス予約箱を記録する。
"""

from __future__ import annotations

import heapq
import math
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Literal

import numpy as np

from worldforge.blockdata.physical import get_default_physical_shape_registry
from worldforge.contracts.types import BlockPhysicalShape
from worldforge.ir.auto_state import AutoStateLinker, AutoStateResult
from worldforge.ir.grading import (
    SurfaceHeightmap,
    extract_surface_heightmap,
    is_solid_ground_block,
    is_structural_solid_block,
)
from worldforge.ir.parts import resolve_role_block
from worldforge.ir.schema import ClearanceReservation
from worldforge.model.block import BlockState
from worldforge.model.errors import WorldForgeError
from worldforge.model.vec import AABB, Vec3
from worldforge.storage.volume import BlockVolume, CellAttributes, Volume

_AIR = BlockState.parse("minecraft:air")
_WATER = BlockState.parse("minecraft:water")
_DIRT = BlockState.parse("minecraft:dirt")
_STONE = BlockState.parse("minecraft:stone")

_AIR_NAMES = frozenset({"air", "cave_air", "void_air"})
_FLUID_NAMES = frozenset({"water", "lava", "bubble_column"})

# 4 方向移動ベクトルと対応する階段 facing（高い側の向き）
_DIRS: tuple[tuple[int, int, str], ...] = (
    (1, 0, "east"),
    (-1, 0, "west"),
    (0, 1, "south"),
    (0, -1, "north"),
)
_DELTA_TO_FACING: dict[tuple[int, int], str] = {
    (1, 0): "east",
    (-1, 0): "west",
    (0, 1): "south",
    (0, -1): "north",
}
_OPPOSITE_FACING: dict[str, str] = {
    "east": "west",
    "west": "east",
    "south": "north",
    "north": "south",
}

DEFAULT_TERRAIN_ROAD_PALETTE: dict[str, str] = {
    "road_paving_primary": "minecraft:cobblestone",
    "road_paving_secondary": "minecraft:dirt_path",
    "road_paving_tertiary": "minecraft:gravel",
    "road_curb": "minecraft:stone_bricks",
    "road_stairs": "minecraft:stone_brick_stairs",
    "road_slab": "minecraft:stone_brick_slab",
    "road_subbase": "minecraft:cobblestone",
    "bridge_deck": "minecraft:oak_planks",
    "bridge_beam": "minecraft:stone_bricks",
    "bridge_pier": "minecraft:stone_bricks",
    "bridge_pier_mossy": "minecraft:mossy_stone_bricks",
    "bridge_arch_stairs": "minecraft:stone_brick_stairs",
    "bridge_railing": "minecraft:stone_brick_wall",
    "road_lantern_base": "minecraft:cobblestone_wall",
    "road_lantern_post": "minecraft:oak_fence",
    "road_lantern": "minecraft:lantern",
}


def _block_name(state: BlockState | None) -> str:
    if state is None:
        return "air"
    return state.id.partition(":")[2]


def _is_air(state: BlockState | None) -> bool:
    return state is None or _block_name(state) in _AIR_NAMES


def _is_tree_block(state: BlockState | None, source_id: str | None) -> bool:
    if state is None:
        return False
    name = _block_name(state)
    if source_id and (".tree" in source_id or source_id.startswith("terrain.tree")):
        return True
    return name.endswith("_leaves") or name.endswith("_log") or name.endswith("_wood")


def _hash2(seed: int, x: int, z: int) -> int:
    h = (int(seed) + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    h = ((h ^ (x * 0xBF58476D1CE4E5B9)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    h = ((h ^ (z * 0x9E3779B97F4A7C15)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    return (h ^ (h >> 31)) & 0xFFFFFFFFFFFFFFFF


def _low_freq_blend_value(seed: int, x: int, z: int, wavelength: float = 6.0) -> float:
    """2D バイリニア補間による低周波空間相関ノイズ [0, 1]（ゴマ塩混色防止）。"""
    fx = x / wavelength
    fz = z / wavelength
    ix = math.floor(fx)
    iz = math.floor(fz)
    tx = fx - ix
    tz = fz - iz
    # smoothstep
    ux = tx * tx * (3.0 - 2.0 * tx)
    uz = tz * tz * (3.0 - 2.0 * tz)

    def _grid(gx: int, gz: int) -> float:
        return (_hash2(seed, gx, gz) & 0xFFFF) / 65535.0

    v00 = _grid(ix, iz)
    v10 = _grid(ix + 1, iz)
    v01 = _grid(ix, iz + 1)
    v11 = _grid(ix + 1, iz + 1)
    vx0 = v00 + (v10 - v00) * ux
    vx1 = v01 + (v11 - v01) * ux
    return vx0 + (vx1 - vx0) * uz


@dataclass(frozen=True, slots=True)
class RoadRouteSpec:
    """1 本の地形追従街路・アプローチ経路の仕様。"""

    road_id: str
    start: tuple[int, int]
    goal: tuple[int, int]
    width: int = 3
    start_y: int | None = None
    goal_y: int | None = None
    clearance_height: int = 4
    lantern_spacing: int = 8
    place_curbs: bool = True
    place_lanterns: bool = True

    def __post_init__(self) -> None:
        if not self.road_id:
            raise WorldForgeError("RoadRouteSpec.road_id は空でない文字列である必要があります")
        if self.width < 1:
            raise WorldForgeError(f"RoadRouteSpec.width は 1 以上である必要があります: {self.width}")
        if self.clearance_height < 3:
            raise WorldForgeError(
                f"RoadRouteSpec.clearance_height は 3 以上である必要があります: {self.clearance_height}"
            )
        if self.lantern_spacing < 0:
            raise WorldForgeError(
                f"RoadRouteSpec.lantern_spacing は 0 以上である必要があります: {self.lantern_spacing}"
            )


@dataclass(frozen=True, slots=True)
class ContourRoadPath:
    """``route_contour_road`` が返す決定論的経路と標高・橋区間プロファイル。"""

    cells: tuple[tuple[int, int], ...]
    elevations: tuple[int, ...]
    is_bridge: tuple[bool, ...]
    total_cost: float


@dataclass(frozen=True, slots=True)
class BuiltRoadSegment:
    """構築済み 1 道路区間のメタデータとセル集合。"""

    road_id: str
    path: ContourRoadPath
    paving_cells: frozenset[Vec3]
    stair_cells: frozenset[Vec3]
    bridge_cells: frozenset[Vec3]
    bridge_pier_cells: frozenset[Vec3]
    railing_cells: frozenset[Vec3]
    curb_cells: frozenset[Vec3]
    lantern_positions: tuple[Vec3, ...]
    cleared_cells: frozenset[Vec3]
    clearances: tuple[ClearanceReservation, ...]
    source_ids: frozenset[str]
    bridge_pier_columns: tuple[tuple[int, int, int], ...] = ()


@dataclass(frozen=True, slots=True)
class TerrainRoadNetworkResult:
    """``build_terrain_road_network`` の統合結果。"""

    volume: BlockVolume
    heightmap: np.ndarray
    origin_x: int
    origin_z: int
    min_y: int
    segments: tuple[BuiltRoadSegment, ...]
    road_origin: Vec3
    paving_cells: frozenset[Vec3]
    stair_cells: frozenset[Vec3]
    bridge_cells: frozenset[Vec3]
    bridge_pier_cells: frozenset[Vec3]
    railing_cells: frozenset[Vec3]
    lantern_positions: tuple[Vec3, ...]
    cleared_cells: frozenset[Vec3]
    clearances: tuple[ClearanceReservation, ...]
    source_ids: frozenset[str]
    auto_state_result: AutoStateResult | None = None
    bridge_pier_columns: tuple[tuple[int, int, int], ...] = ()


def _normalize_blocked_mask(
    blocked_mask: np.ndarray | Collection[tuple[int, int]] | None,
    sz: int,
    sx: int,
    origin_x: int,
    origin_z: int,
) -> np.ndarray:
    if blocked_mask is None:
        return np.zeros((sz, sx), dtype=bool)
    if isinstance(blocked_mask, np.ndarray):
        arr = np.asarray(blocked_mask, dtype=bool)
        if arr.shape != (sz, sx):
            raise WorldForgeError(
                f"blocked_mask の形状 {arr.shape} が地形形状 {(sz, sx)} と一致しません"
            )
        return arr.copy()
    arr = np.zeros((sz, sx), dtype=bool)
    for x, z in blocked_mask:
        lx, lz = int(x) - origin_x, int(z) - origin_z
        if 0 <= lx < sx and 0 <= lz < sz:
            arr[lz, lx] = True
    return arr


def _plan_elevations_and_bridges(
    cells: Sequence[tuple[int, int]],
    *,
    hmap: np.ndarray,
    wmask: np.ndarray,
    wlevel: np.ndarray,
    origin_x: int,
    origin_z: int,
    min_y: int,
    start_y: int | None = None,
    goal_y: int | None = None,
    fixed_elevations: Mapping[tuple[int, int], int] | None = None,
) -> tuple[tuple[int, ...], tuple[bool, ...]]:
    """経路上の各セルの路面標高 ``elevs``（隣接差 ``<= 1`` 保証）と橋区間フラグを決定する。"""
    n = len(cells)
    if n == 0:
        return (), ()

    nat_h = [int(hmap[z - origin_z, x - origin_x]) for x, z in cells]
    is_water = [bool(wmask[z - origin_z, x - origin_x]) for x, z in cells]
    water_y = [int(wlevel[z - origin_z, x - origin_x]) for x, z in cells]

    # 各セルの最小許容標高（水面セルは水面 + 1 以上）
    min_allowed = [
        max(min_y + 1, (water_y[i] + 1) if is_water[i] else (min_y + 1))
        for i in range(n)
    ]

    # 初期標高: 陸地は自然標高、水面は water_level + 1
    elevs = [
        max(nat_h[i], water_y[i] + 1) if is_water[i] else max(min_y + 1, nat_h[i])
        for i in range(n)
    ]

    # 固定標高マスク（始点・終点・既存合流道路）
    fixed: dict[int, int] = {}
    if fixed_elevations:
        for i, xz in enumerate(cells):
            if xz in fixed_elevations:
                fixed[i] = max(min_allowed[i], int(fixed_elevations[xz]))
    if start_y is not None:
        fixed[0] = max(min_allowed[0], int(start_y))
    if goal_y is not None:
        fixed[n - 1] = max(min_allowed[n - 1], int(goal_y))

    for idx, val in fixed.items():
        elevs[idx] = val

    # 連続する水面区間は水平な橋床標高へ揃える（両岸の高さと水面+1 の最大値）
    i = 0
    while i < n:
        if not is_water[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and is_water[j + 1]:
            j += 1
        deck_y = max(water_y[k] + 1 for k in range(i, j + 1))
        # 両岸の自然な高さとも整合させる（水面+1 以上で岸より極端に沈まない高さ）
        bank_heights: list[int] = []
        if i > 0:
            bank_heights.append(elevs[i - 1])
        if j + 1 < n:
            bank_heights.append(elevs[j + 1])
        if bank_heights:
            # 岸が水面+1より高い場合、橋床を水面+1〜min(岸) に寄せると階段が少なくなる
            deck_y = max(deck_y, min(bank_heights))
        for k in range(i, j + 1):
            if k not in fixed:
                elevs[k] = max(min_allowed[k], deck_y)
        i = j + 1

    # 固定点間の到達可能性クランプ（|elevs[k] - fixed[f]| <= |k - f|）
    for f_idx, f_val in fixed.items():
        for k in range(n):
            if k in fixed:
                continue
            dist = abs(k - f_idx)
            lo = max(min_allowed[k], f_val - dist)
            hi = f_val + dist
            if elevs[k] < lo:
                elevs[k] = lo
            elif elevs[k] > hi:
                elevs[k] = hi

    # 反復リラクゼーションで隣接標高差 |elevs[k+1] - elevs[k]| <= 1 を厳密に満たす
    for _ in range(n * 2 + 4):
        changed = False
        # 前方パス
        for k in range(n - 1):
            diff = elevs[k + 1] - elevs[k]
            if diff > 1:
                if (k + 1) not in fixed and not is_water[k + 1] and elevs[k + 1] - 1 >= min_allowed[k + 1]:
                    elevs[k + 1] -= 1
                    changed = True
                elif k not in fixed:
                    elevs[k] += 1
                    changed = True
            elif diff < -1:
                if (k + 1) not in fixed:
                    elevs[k + 1] += 1
                    changed = True
                elif k not in fixed and not is_water[k] and elevs[k] - 1 >= min_allowed[k]:
                    elevs[k] -= 1
                    changed = True
        # 後方パス
        for k in range(n - 1, 0, -1):
            diff = elevs[k - 1] - elevs[k]
            if diff > 1:
                if (k - 1) not in fixed and not is_water[k - 1] and elevs[k - 1] - 1 >= min_allowed[k - 1]:
                    elevs[k - 1] -= 1
                    changed = True
                elif k not in fixed:
                    elevs[k] += 1
                    changed = True
            elif diff < -1:
                if (k - 1) not in fixed:
                    elevs[k - 1] += 1
                    changed = True
                elif k not in fixed and not is_water[k] and elevs[k] - 1 >= min_allowed[k]:
                    elevs[k] -= 1
                    changed = True
        if not changed:
            break

    # 幅 1 の孤立凸ピーク/凹谷を除去（階段が 1 マスで昇降反転するのを防ぐ）
    for _ in range(3):
        smoothed = False
        for k in range(1, n - 1):
            if k in fixed or is_water[k]:
                continue
            prev_y, cur_y, next_y = elevs[k - 1], elevs[k], elevs[k + 1]
            if prev_y == next_y and abs(cur_y - prev_y) == 1 and prev_y >= min_allowed[k]:
                elevs[k] = prev_y
                smoothed = True
        if not smoothed:
            break

    # 橋区間判定: 水面セル、または自然地盤が路面より 3 マス以上低い急谷セル
    is_bridge = [
        is_water[k] or (elevs[k] - nat_h[k] >= 3)
        for k in range(n)
    ]

    return tuple(elevs), tuple(is_bridge)


def route_contour_road(
    start: tuple[int, int],
    goal: tuple[int, int],
    heightmap: np.ndarray | SurfaceHeightmap,
    *,
    water_mask: np.ndarray | None = None,
    water_level: np.ndarray | int | None = None,
    blocked_mask: np.ndarray | Collection[tuple[int, int]] | None = None,
    existing_road_mask: Collection[tuple[int, int]] | None = None,
    origin_x: int = 0,
    origin_z: int = 0,
    min_y: int = 0,
    start_y: int | None = None,
    goal_y: int | None = None,
    fixed_elevations: Mapping[tuple[int, int], int] | None = None,
    step_cost: float = 1.0,
    slope_weight: float = 3.0,
    steep_penalty: float = 18.0,
    water_penalty: float = 6.0,
    turn_penalty: float = 0.35,
    turn_on_slope_penalty: float = 4.0,
    reuse_discount: float = 0.35,
) -> ContourRoadPath:
    """2D 標高マップ・水面・障害物マスク上で等高線追従の決定論的 A* 経路を探索する。

    急勾配（``Δy >= 2``）へ大きなペナルティを課して等高線沿いに迂回させ、水面横断は
    最小コスト幅で渡河する。曲がり角と同時の標高変化にもペナルティを課して階段を直進区間へ揃える。
    """
    if isinstance(heightmap, SurfaceHeightmap):
        hmap = heightmap.heights
        wmask = heightmap.water_mask if water_mask is None else np.asarray(water_mask, dtype=bool)
        wlevel = heightmap.water_level
        ox, oz = heightmap.origin_x, heightmap.origin_z
        resolved_min_y = heightmap.min_y
    else:
        hmap = np.asarray(heightmap, dtype=np.int32)
        if hmap.ndim != 2:
            raise WorldForgeError(f"heightmap は 2D 配列である必要があります: shape={hmap.shape}")
        ox, oz = origin_x, origin_z
        resolved_min_y = min_y
        wmask = (
            np.zeros(hmap.shape, dtype=bool)
            if water_mask is None
            else np.asarray(water_mask, dtype=bool)
        )
        if isinstance(water_level, np.ndarray):
            wlevel = water_level.astype(np.int32)
        elif isinstance(water_level, int):
            wlevel = np.where(wmask, int(water_level), resolved_min_y - 1).astype(np.int32)
        else:
            wlevel = np.where(wmask, hmap + 1, resolved_min_y - 1).astype(np.int32)

    sz, sx = hmap.shape
    sx0, sz0 = int(start[0]) - ox, int(start[1]) - oz
    gx0, gz0 = int(goal[0]) - ox, int(goal[1]) - oz
    if not (0 <= sx0 < sx and 0 <= sz0 < sz):
        raise WorldForgeError(f"始点 {start} が地形範囲外です")
    if not (0 <= gx0 < sx and 0 <= gz0 < sz):
        raise WorldForgeError(f"終点 {goal} が地形範囲外です")

    blocked = _normalize_blocked_mask(blocked_mask, sz, sx, ox, oz)
    # 始点・終点自体は常に探索許可（玄関前や道路起点）
    blocked[sz0, sx0] = False
    blocked[gz0, gx0] = False

    existing_set: set[tuple[int, int]] = set()
    if existing_road_mask:
        for ex, ez in existing_road_mask:
            lx, lz = int(ex) - ox, int(ez) - oz
            if 0 <= lx < sx and 0 <= lz < sz:
                existing_set.add((lx, lz))

    if (sx0, sz0) == (gx0, gz0):
        world_cells = ((int(start[0]), int(start[1])),)
        elevs, bridges = _plan_elevations_and_bridges(
            world_cells,
            hmap=hmap,
            wmask=wmask,
            wlevel=wlevel,
            origin_x=ox,
            origin_z=oz,
            min_y=resolved_min_y,
            start_y=start_y,
            goal_y=goal_y,
            fixed_elevations=fixed_elevations,
        )
        return ContourRoadPath(
            cells=world_cells,
            elevations=elevs,
            is_bridge=bridges,
            total_cost=0.0,
        )

    # 橋想定の有効標高マップ（水面では water_level + 1）
    eff_h = np.where(wmask, np.maximum(hmap, wlevel + 1), hmap).astype(np.int32)
    min_step = min(step_cost, step_cost * reuse_discount) if existing_set else step_cost

    # A* 探索: 状態 = (lx, lz, dir_idx), dir_idx = -1 は始点
    start_state = (sx0, sz0, -1)
    g_score: dict[tuple[int, int, int], float] = {start_state: 0.0}
    came_from: dict[tuple[int, int, int], tuple[int, int, int]] = {}
    heap: list[tuple[float, float, int, int, int]] = [
        (float(abs(gx0 - sx0) + abs(gz0 - sz0)) * min_step, 0.0, sz0, sx0, -1)
    ]

    best_goal_state: tuple[int, int, int] | None = None
    best_goal_cost = float("inf")

    while heap:
        f_cur, g_cur, cz, cx, cdir = heapq.heappop(heap)
        state = (cx, cz, cdir)
        if g_cur > g_score.get(state, float("inf")) + 1e-9:
            continue
        if cx == gx0 and cz == gz0:
            best_goal_state = state
            best_goal_cost = g_cur
            break

        cur_h = int(eff_h[cz, cx])
        cur_water = bool(wmask[cz, cx])

        for ndir, (dx, dz, _face) in enumerate(_DIRS):
            nx, nz = cx + dx, cz + dz
            if not (0 <= nx < sx and 0 <= nz < sz):
                continue
            if blocked[nz, nx]:
                continue

            nxt_h = int(eff_h[nz, nx])
            nxt_water = bool(wmask[nz, nx])
            dy = abs(nxt_h - cur_h)

            move_cost = step_cost
            if dy == 1:
                move_cost += slope_weight
            elif dy >= 2:
                move_cost += slope_weight * dy + steep_penalty * (dy - 1)

            if nxt_water:
                move_cost += water_penalty
                # 水上での方向転換を強く抑制し、川を最短直線で横断させる
                if cdir != -1 and cdir != ndir and cur_water:
                    move_cost += water_penalty * 1.5

            if cdir != -1 and cdir != ndir:
                move_cost += turn_penalty
                if dy > 0:
                    move_cost += turn_on_slope_penalty

            if (nx, nz) in existing_set:
                move_cost *= reuse_discount

            ng = g_cur + move_cost
            nstate = (nx, nz, ndir)
            if ng + 1e-9 < g_score.get(nstate, float("inf")):
                g_score[nstate] = ng
                came_from[nstate] = state
                h_est = float(abs(gx0 - nx) + abs(gz0 - nz)) * min_step
                heapq.heappush(heap, (ng + h_est, ng, nz, nx, ndir))

    if best_goal_state is None:
        raise WorldForgeError(
            f"地形追従街路の経路が見つかりません: start={start}, goal={goal}"
        )

    # 経路復元
    rev_cells: list[tuple[int, int]] = []
    cur_state = best_goal_state
    while True:
        cx, cz, _ = cur_state
        rev_cells.append((cx + ox, cz + oz))
        if cur_state == start_state:
            break
        cur_state = came_from[cur_state]
    rev_cells.reverse()
    world_cells = tuple(rev_cells)

    elevs, bridges = _plan_elevations_and_bridges(
        world_cells,
        hmap=hmap,
        wmask=wmask,
        wlevel=wlevel,
        origin_x=ox,
        origin_z=oz,
        min_y=resolved_min_y,
        start_y=start_y,
        goal_y=goal_y,
        fixed_elevations=fixed_elevations,
    )
    return ContourRoadPath(
        cells=world_cells,
        elevations=elevs,
        is_bridge=bridges,
        total_cost=best_goal_cost,
    )


def _clone_volume(volume: Volume) -> BlockVolume:
    out = BlockVolume()
    for pos, state in volume:
        out.set(pos, state, volume.attributes(pos), source_id=volume.source_id_at(pos))
    return out


def _choose_paving_block(
    palette: Mapping[str, str],
    seed: int,
    x: int,
    z: int,
    *,
    allow_dirt_path: bool = True,
) -> BlockState:
    """低周波ノイズで石畳 / 道ブロック / 砂利を空間クラスタブレンドする。"""
    v = _low_freq_blend_value(seed, x, z, wavelength=6.5)
    if v < 0.50:
        return resolve_role_block(palette, "road_paving_primary", "minecraft:cobblestone")
    if v < 0.80:
        if allow_dirt_path:
            return resolve_role_block(palette, "road_paving_secondary", "minecraft:dirt_path")
        return resolve_role_block(palette, "road_paving_primary", "minecraft:cobblestone")
    return resolve_role_block(palette, "road_paving_tertiary", "minecraft:gravel")


def _fill_support_to_ground(
    volume: BlockVolume,
    x: int,
    z: int,
    top_y: int,
    *,
    natural_y: int,
    min_y: int,
    block: BlockState,
    source_id: str,
    role: str,
    element: str,
    protected_cells: frozenset[Vec3],
    recorded_cells: set[Vec3] | None = None,
) -> None:
    """``top_y`` から自然固体地盤（および直下の空洞）まで隙間なく支持構造を充填する。"""
    y = top_y
    floor_limit = max(min_y, min(natural_y, top_y))
    while y >= min_y:
        pos = Vec3(x, y, z)
        if pos in protected_cells:
            break
        cur = volume.get(pos)
        if y < floor_limit and is_structural_solid_block(cur):
            break
        if y <= natural_y and is_solid_ground_block(cur):
            break
        volume.set(
            pos,
            block,
            CellAttributes(role=role, element=element, source=source_id),
            source_id=source_id,
        )
        if recorded_cells is not None:
            recorded_cells.add(pos)
        y -= 1


def _carve_headroom_column(
    volume: BlockVolume,
    x: int,
    z: int,
    y_from: int,
    y_to: int,
    *,
    max_y: int,
    source_id: str,
    protected_cells: frozenset[Vec3],
    cleared_cells: set[Vec3],
) -> None:
    """路面上の頭上クリアランス（``y_from..y_to``）を伐開し、上方に浮遊する樹木残骸も除去する。"""
    carved_tree = False
    for y in range(y_from, y_to + 1):
        pos = Vec3(x, y, z)
        if pos in protected_cells:
            continue
        cur = volume.get(pos)
        if _is_air(cur):
            continue
        if _is_tree_block(cur, volume.source_id_at(pos)):
            carved_tree = True
        volume.set(pos, _AIR, source_id=source_id)
        cleared_cells.add(pos)

    # 頭上で樹木を伐開した場合、同列の上方に残る樹冠・幹の浮遊断片も伐開する
    if carved_tree:
        for y in range(y_to + 1, max_y + 1):
            pos = Vec3(x, y, z)
            if pos in protected_cells:
                break
            cur = volume.get(pos)
            if _is_air(cur):
                continue
            if _is_tree_block(cur, volume.source_id_at(pos)):
                volume.set(pos, _AIR, source_id=source_id)
                cleared_cells.add(pos)
            else:
                break


def _prune_floating_tree_fragments(
    volume: BlockVolume,
    cleared_cells: set[Vec3],
    *,
    protected_cells: frozenset[Vec3],
    source_id: str,
) -> None:
    """頭上伐開により幹・地盤から切り離された浮遊樹木断片（葉・幹）を連結成分検査で除去する。"""
    if not cleared_cells:
        return
    deltas_6 = (
        Vec3(1, 0, 0),
        Vec3(-1, 0, 0),
        Vec3(0, 1, 0),
        Vec3(0, -1, 0),
        Vec3(0, 0, 1),
        Vec3(0, 0, -1),
    )
    seed_trees: set[Vec3] = set()
    for cpos in cleared_cells:
        for d in deltas_6:
            nb = cpos + d
            if nb in protected_cells:
                continue
            st = volume.get(nb)
            if _is_tree_block(st, volume.source_id_at(nb)):
                seed_trees.add(nb)

    visited: set[Vec3] = set()
    for start in sorted(seed_trees, key=lambda p: (p.y, p.z, p.x)):
        if start in visited:
            continue
        comp: list[Vec3] = []
        queue: list[Vec3] = [start]
        visited.add(start)
        grounded = False
        while queue:
            cur = queue.pop()
            comp.append(cur)
            for d in deltas_6:
                nb = cur + d
                if nb in protected_cells:
                    continue
                st = volume.get(nb)
                if _is_air(st):
                    continue
                if _is_tree_block(st, volume.source_id_at(nb)):
                    if nb not in visited:
                        visited.add(nb)
                        queue.append(nb)
                elif is_solid_ground_block(st) or is_structural_solid_block(st):
                    grounded = True
        if not grounded:
            for p in comp:
                volume.set(p, _AIR, source_id=source_id)
                cleared_cells.add(p)


def _place_road_lantern(
    volume: BlockVolume,
    x: int,
    base_y: int,
    z: int,
    *,
    source_id: str,
    palette: Mapping[str, str],
    protected_cells: frozenset[Vec3],
) -> Vec3 | None:
    """縁石上の堅固面支持による街灯柱（基礎壁＋フェンス×2＋ランタン）を配置する。"""
    positions = [Vec3(x, base_y + dy, z) for dy in range(1, 5)]
    if any(p in protected_cells for p in positions):
        return None
    # 上空が建物や障害物で塞がれていないか確認
    for p in positions:
        cur = volume.get(p)
        if not _is_air(cur) and not _is_tree_block(cur, volume.source_id_at(p)):
            return None

    base_wall = resolve_role_block(palette, "road_lantern_base", "minecraft:cobblestone_wall")
    post_fence = resolve_role_block(palette, "road_lantern_post", "minecraft:oak_fence")
    lantern_block = resolve_role_block(
        palette, "road_lantern", "minecraft:lantern", hanging="false"
    )

    volume.set(
        Vec3(x, base_y + 1, z),
        base_wall,
        CellAttributes(role="road_lantern", element="lantern_base", source=source_id),
        source_id=source_id,
    )
    volume.set(
        Vec3(x, base_y + 2, z),
        post_fence,
        CellAttributes(role="road_lantern", element="lantern_post", source=source_id),
        source_id=source_id,
    )
    volume.set(
        Vec3(x, base_y + 3, z),
        post_fence,
        CellAttributes(role="road_lantern", element="lantern_post", source=source_id),
        source_id=source_id,
    )
    head_pos = Vec3(x, base_y + 4, z)
    volume.set(
        head_pos,
        lantern_block,
        CellAttributes(role="road_lantern", element="lantern_head", source=source_id),
        source_id=source_id,
    )
    return head_pos


def _classify_stair_facing(
    cells: Sequence[tuple[int, int]],
    elevs: Sequence[int],
    idx: int,
) -> str | None:
    """経路インデックス ``idx`` が階段セルであれば上り方向の ``facing`` を返す。"""
    n = len(cells)
    cur_y = elevs[idx]
    # 前のセルから +1 登ってきた場合 -> 進行方向が高い側
    if idx > 0 and elevs[idx - 1] == cur_y - 1:
        dx = cells[idx][0] - cells[idx - 1][0]
        dz = cells[idx][1] - cells[idx - 1][1]
        return _DELTA_TO_FACING.get((dx, dz))
    # 次のセルへ -1 降りる場合 -> 次のセルと逆方向が高い側
    if idx + 1 < n and elevs[idx + 1] == cur_y - 1:
        dx = cells[idx][0] - cells[idx + 1][0]
        dz = cells[idx][1] - cells[idx + 1][1]
        return _DELTA_TO_FACING.get((dx, dz))
    return None


def _perpendicular_offsets(
    cells: Sequence[tuple[int, int]],
    idx: int,
) -> tuple[tuple[int, int], tuple[int, int]]:
    """経路進行方向に対する左右（垂直）単位ベクトル対を返す。"""
    n = len(cells)
    if n <= 1:
        return (0, -1), (0, 1)
    if idx == 0:
        dx = cells[1][0] - cells[0][0]
        dz = cells[1][1] - cells[0][1]
    elif idx == n - 1:
        dx = cells[n - 1][0] - cells[n - 2][0]
        dz = cells[n - 1][1] - cells[n - 2][1]
    else:
        dx = cells[idx + 1][0] - cells[idx][0]
        dz = cells[idx + 1][1] - cells[idx][1]
    if dx != 0:
        return (0, -1), (0, 1)
    return (-1, 0), (1, 0)


def build_terrain_road_network(
    volume: Volume,
    routes: Sequence[RoadRouteSpec],
    *,
    heightmap: np.ndarray | SurfaceHeightmap | None = None,
    water_mask: np.ndarray | None = None,
    water_level: np.ndarray | int | None = None,
    blocked_mask: np.ndarray | Collection[tuple[int, int]] | None = None,
    building_occupied: Collection[Vec3] | None = None,
    palette: Mapping[str, str] | None = None,
    seed: int = 0,
    apply_auto_state: bool = True,
    physical_shapes: Mapping[str, BlockPhysicalShape] | None = None,
) -> TerrainRoadNetworkResult:
    """複数ルートを等高線追従ルーティングし、舗装・階段・橋・縁石・街灯・頭上伐開を一括構築する。"""
    if not routes:
        raise WorldForgeError("routes は 1 件以上指定する必要があります")

    seen_ids: set[str] = set()
    for r in routes:
        if r.road_id in seen_ids:
            raise WorldForgeError(f"重複する road_id です: {r.road_id!r}")
        seen_ids.add(r.road_id)

    work_vol = _clone_volume(volume)
    if heightmap is None:
        surface = extract_surface_heightmap(work_vol)
        hmap = surface.heights.copy()
        wmask = surface.water_mask.copy() if water_mask is None else np.asarray(water_mask, dtype=bool)
        wlevel = surface.water_level.copy()
        ox, oz, min_y, max_y = surface.origin_x, surface.origin_z, surface.min_y, surface.max_y
    elif isinstance(heightmap, SurfaceHeightmap):
        hmap = heightmap.heights.copy()
        wmask = heightmap.water_mask.copy() if water_mask is None else np.asarray(water_mask, dtype=bool)
        wlevel = heightmap.water_level.copy()
        ox, oz, min_y, max_y = heightmap.origin_x, heightmap.origin_z, heightmap.min_y, heightmap.max_y
    else:
        hmap = np.asarray(heightmap, dtype=np.int32).copy()
        vol_bounds = work_vol.bounds()
        ox = vol_bounds.min.x if vol_bounds is not None else 0
        oz = vol_bounds.min.z if vol_bounds is not None else 0
        min_y = vol_bounds.min.y if vol_bounds is not None else 0
        max_y = vol_bounds.max.y if vol_bounds is not None else int(hmap.max()) + 12
        wmask = (
            np.zeros(hmap.shape, dtype=bool)
            if water_mask is None
            else np.asarray(water_mask, dtype=bool)
        )
        if isinstance(water_level, np.ndarray):
            wlevel = water_level.astype(np.int32)
        elif isinstance(water_level, int):
            wlevel = np.where(wmask, int(water_level), min_y - 1).astype(np.int32)
        else:
            wlevel = np.where(wmask, hmap + 1, min_y - 1).astype(np.int32)

    sz, sx = hmap.shape
    blocked = _normalize_blocked_mask(blocked_mask, sz, sx, ox, oz)
    protected_cells = frozenset(building_occupied) if building_occupied else frozenset()
    merged_palette = {**DEFAULT_TERRAIN_ROAD_PALETTE, **(dict(palette) if palette else {})}

    curb_block = resolve_role_block(merged_palette, "road_curb", "minecraft:stone_bricks")
    subbase_block = resolve_role_block(merged_palette, "road_subbase", "minecraft:cobblestone")
    bridge_deck_block = resolve_role_block(merged_palette, "bridge_deck", "minecraft:oak_planks")
    bridge_beam_block = resolve_role_block(merged_palette, "bridge_beam", "minecraft:stone_bricks")
    bridge_pier_block = resolve_role_block(merged_palette, "bridge_pier", "minecraft:stone_bricks")
    bridge_pier_mossy = resolve_role_block(
        merged_palette, "bridge_pier_mossy", "minecraft:mossy_stone_bricks"
    )
    bridge_railing_block = resolve_role_block(
        merged_palette, "bridge_railing", "minecraft:stone_brick_wall"
    )
    stairs_id = resolve_role_block(merged_palette, "road_stairs", "minecraft:stone_brick_stairs").id
    arch_stairs_id = resolve_role_block(
        merged_palette, "bridge_arch_stairs", "minecraft:stone_brick_stairs"
    ).id

    # 1. 全ルートを決定論的に順次ルーティング（既設ルートを割引再利用して自然分岐）
    planned_paths: list[tuple[RoadRouteSpec, ContourRoadPath]] = []
    existing_road_xz: set[tuple[int, int]] = set()
    fixed_road_elevs: dict[tuple[int, int], int] = {}

    for spec in routes:
        path = route_contour_road(
            spec.start,
            spec.goal,
            hmap,
            water_mask=wmask,
            water_level=wlevel,
            blocked_mask=blocked,
            existing_road_mask=existing_road_xz,
            origin_x=ox,
            origin_z=oz,
            min_y=min_y,
            start_y=spec.start_y,
            goal_y=spec.goal_y,
            fixed_elevations=fixed_road_elevs,
        )
        planned_paths.append((spec, path))
        for xz, ey in zip(path.cells, path.elevations, strict=True):
            existing_road_xz.add(xz)
            fixed_road_elevs.setdefault(xz, ey)

    # 2. 全路面の占有 (x, z) -> (road_y, is_bridge, stair_facing, road_id, clearance_height) を確定
    # 中心線セルを最優先で登録し、その後幅展開セルを非競合範囲で追加する
    center_xz: set[tuple[int, int]] = set()
    road_surface_info: dict[tuple[int, int], tuple[int, bool, str | None, str, int]] = {}
    segment_surface_xz: dict[str, list[tuple[int, int]]] = {s.road_id: [] for s in routes}

    for spec, path in planned_paths:
        for idx, (xz, ey, is_br) in enumerate(
            zip(path.cells, path.elevations, path.is_bridge, strict=True)
        ):
            center_xz.add(xz)
            facing = _classify_stair_facing(path.cells, path.elevations, idx)
            if xz not in road_surface_info:
                road_surface_info[xz] = (ey, is_br, facing, spec.road_id, spec.clearance_height)
            segment_surface_xz[spec.road_id].append(xz)

    # 幅展開（width >= 2 のとき中心線から左右へ拡張、建物/ブロック領域へは展開しない）
    for spec, path in planned_paths:
        half_w = spec.width // 2
        if half_w <= 0:
            continue
        for idx, (xz, ey, is_br) in enumerate(
            zip(path.cells, path.elevations, path.is_bridge, strict=True)
        ):
            facing = _classify_stair_facing(path.cells, path.elevations, idx)
            left_d, right_d = _perpendicular_offsets(path.cells, idx)
            for side_d in (left_d, right_d):
                for step in range(1, half_w + 1):
                    nx = xz[0] + side_d[0] * step
                    nz = xz[1] + side_d[1] * step
                    lx, lz = nx - ox, nz - oz
                    if not (0 <= lx < sx and 0 <= lz < sz):
                        continue
                    if blocked[lz, lx]:
                        continue
                    if (nx, nz) in road_surface_info:
                        continue
                    road_surface_info[(nx, nz)] = (
                        ey,
                        is_br,
                        facing,
                        spec.road_id,
                        spec.clearance_height,
                    )
                    segment_surface_xz[spec.road_id].append((nx, nz))

    all_road_xz = frozenset(road_surface_info.keys())
    stair_xz = frozenset(
        xz for xz, (_ey, _br, st_face, _rid, _ch) in road_surface_info.items() if st_face is not None
    )

    # 3. 路面・階段・橋床・橋脚・欄干・縁石・街灯・頭上伐開を順次構築
    updated_hmap = hmap.copy()
    all_paving: set[Vec3] = set()
    all_stairs: set[Vec3] = set()
    all_bridge: set[Vec3] = set()
    all_piers: set[Vec3] = set()
    all_pier_columns: set[tuple[int, int, int]] = set()
    all_railings: set[Vec3] = set()
    all_cleared: set[Vec3] = set()
    all_clearances: list[ClearanceReservation] = []
    all_lanterns: list[Vec3] = []
    placed_lantern_xz: set[tuple[int, int]] = set()
    built_segments: list[BuiltRoadSegment] = []

    for spec, path in planned_paths:
        rid = spec.road_id
        sid_paving = f"site.road.{rid}.paving"
        sid_stairs = f"site.road.{rid}.stairs"
        sid_bridge = f"site.road.{rid}.bridge"
        sid_lantern = f"site.road.{rid}.lantern"

        seg_paving: set[Vec3] = set()
        seg_stairs: set[Vec3] = set()
        seg_bridge: set[Vec3] = set()
        seg_piers: set[Vec3] = set()
        seg_pier_columns: set[tuple[int, int, int]] = set()
        seg_railings: set[Vec3] = set()
        seg_curbs: set[Vec3] = set()
        seg_cleared: set[Vec3] = set()
        seg_lanterns: list[Vec3] = []
        seg_clearances: list[ClearanceReservation] = []
        seg_sids: set[str] = set()

        # 3a. このセグメントが所有する全路面セルを配置
        owned_xz = [
            xz for xz in dict.fromkeys(segment_surface_xz[rid])
            if road_surface_info[xz][3] == rid
        ]
        for x, z in owned_xz:
            ey, is_br, stair_facing, _owner, clr_h = road_surface_info[(x, z)]
            lx, lz = x - ox, z - oz
            nat_y = int(hmap[lz, lx])
            pos = Vec3(x, ey, z)
            if pos in protected_cells:
                continue

            if is_br:
                # 橋床（階段スロープ接続または平坦桁床）
                if stair_facing is not None:
                    blk = BlockState.of(
                        stairs_id,
                        facing=stair_facing,
                        half="bottom",
                        shape="straight",
                    )
                    # 階段直下に桁ブロックを配置
                    below = Vec3(x, ey - 1, z)
                    if below not in protected_cells:
                        work_vol.set(
                            below,
                            bridge_beam_block,
                            CellAttributes(role="bridge", element="bridge_beam", source=sid_bridge),
                            source_id=sid_bridge,
                        )
                        seg_bridge.add(below)
                    seg_stairs.add(pos)
                else:
                    is_center = (x, z) in center_xz
                    blk = bridge_deck_block if is_center else bridge_beam_block
                work_vol.set(
                    pos,
                    blk,
                    CellAttributes(role="bridge", element="bridge_deck", source=sid_bridge),
                    source_id=sid_bridge,
                )
                seg_bridge.add(pos)
                seg_sids.add(sid_bridge)
            elif stair_facing is not None:
                # アプローチ階段セル + 直下の石積み支持
                stair_blk = BlockState.of(
                    stairs_id,
                    facing=stair_facing,
                    half="bottom",
                    shape="straight",
                )
                work_vol.set(
                    pos,
                    stair_blk,
                    CellAttributes(role="road_stairs", element="stairs", source=sid_stairs),
                    source_id=sid_stairs,
                )
                seg_stairs.add(pos)
                seg_sids.add(sid_stairs)
                _fill_support_to_ground(
                    work_vol,
                    x,
                    z,
                    ey - 1,
                    natural_y=nat_y,
                    min_y=min_y,
                    block=curb_block,
                    source_id=sid_stairs,
                    role="road_stairs",
                    element="stair_support",
                    protected_cells=protected_cells,
                )
                updated_hmap[lz, lx] = ey
            else:
                # 平坦/緩斜面舗装（低周波ブレンド）+ 路床支持充填
                # 階段に隣接する踏み切りセルは段差 15/16->+8/16 (>0.5) を避けるためフル 16/16 ブロックを使用
                adj_stair = any(
                    (x + dx, z + dz) in stair_xz
                    for dx, dz, _ in _DIRS
                )
                pave_blk = _choose_paving_block(
                    merged_palette, seed, x, z, allow_dirt_path=not adj_stair
                )
                work_vol.set(
                    pos,
                    pave_blk,
                    CellAttributes(role="road_paving", element="paving", source=sid_paving),
                    source_id=sid_paving,
                )
                seg_paving.add(pos)
                seg_sids.add(sid_paving)
                _fill_support_to_ground(
                    work_vol,
                    x,
                    z,
                    ey - 1,
                    natural_y=nat_y,
                    min_y=min_y,
                    block=subbase_block,
                    source_id=sid_paving,
                    role="road_paving",
                    element="road_subbase",
                    protected_cells=protected_cells,
                )
                updated_hmap[lz, lx] = ey

            # 頭上クリアランス自動 carve（>= 3 マス）
            _carve_headroom_column(
                work_vol,
                x,
                z,
                ey + 1,
                ey + clr_h,
                max_y=max(max_y, ey + clr_h + 12),
                source_id=sid_bridge if is_br else (sid_stairs if stair_facing else sid_paving),
                protected_cells=protected_cells,
                cleared_cells=seg_cleared,
            )

            # 道路クリアランス予約箱を記録（路面直上 1..clr_h）
            seg_clearances.append(
                ClearanceReservation(
                    owner_id=f"site.road.{rid}.clearance",
                    kind="road_clearance",
                    bounds=AABB(Vec3(x, ey + 1, z), Vec3(x, ey + clr_h, z)),
                )
            )

        # 3b. 橋台・橋脚・アーチハンチ・両側欄干を構築
        n_path = len(path.cells)
        half_w = spec.width // 2
        i = 0
        while i < n_path:
            if not path.is_bridge[i]:
                i += 1
                continue
            j = i
            while j + 1 < n_path and path.is_bridge[j + 1]:
                j += 1

            # 橋区間 [i..j] の橋脚配置インデックスを決定（両端 + 最大スパン 3 マス間隔）
            pier_indices: set[int] = {i, j}
            span_len = j - i
            if span_len >= 4:
                step = 3
                for k in range(i + step, j, step):
                    pier_indices.add(k)

            for k in range(i, j + 1):
                cx, cz = path.cells[k]
                ey = path.elevations[k]
                left_d, right_d = _perpendicular_offsets(path.cells, k)

                # 橋台・橋脚を河床/自然固体地盤へ根入れ構築（幅全体または両端桁位置）
                if k in pier_indices:
                    pier_offsets = [0]
                    if half_w >= 1:
                        pier_offsets = [-half_w, half_w]
                        if k == i or k == j:
                            pier_offsets = list(range(-half_w, half_w + 1))
                    for off in pier_offsets:
                        px = cx + right_d[0] * off
                        pz = cz + right_d[1] * off
                        plx, plz = px - ox, pz - oz
                        if not (0 <= plx < sx and 0 <= plz < sz):
                            continue
                        if blocked[plz, plx]:
                            continue
                        nat_y = int(hmap[plz, plx])
                        # 河床の 1 マス下まで根入れして浮遊橋ゼロを保証
                        root_y = max(min_y + 1, nat_y - 1)
                        pier_placed = False
                        for py in range(ey - 1, root_y - 1, -1):
                            ppos = Vec3(px, py, pz)
                            if ppos in protected_cells:
                                continue
                            is_wet_level = bool(wmask[plz, plx]) and py <= int(wlevel[plz, plx]) + 1
                            pblk = bridge_pier_mossy if is_wet_level else bridge_pier_block
                            work_vol.set(
                                ppos,
                                pblk,
                                CellAttributes(role="bridge", element="bridge_pier", source=sid_bridge),
                                source_id=sid_bridge,
                            )
                            seg_piers.add(ppos)
                            seg_bridge.add(ppos)
                            pier_placed = True
                        if pier_placed:
                            seg_pier_columns.add((px, pz, ey))
                    seg_sids.add(sid_bridge)

                    # アーチハンチ（逆さ階段）を橋脚上端の両隣（水面より上）へ配置
                    if k < j and (k + 1) not in pier_indices:
                        nx, nz = path.cells[k + 1]
                        ney = path.elevations[k + 1]
                        arch_y = min(ey, ney) - 1
                        nlx, nlz = nx - ox, nz - oz
                        nwy = int(wlevel[nlz, nlx]) if wmask[nlz, nlx] else (min_y - 1)
                        if arch_y > max(int(hmap[nlz, nlx]), nwy):
                            dx_a, dz_a = cx - nx, cz - nz
                            afacing = _DELTA_TO_FACING.get((dx_a, dz_a))
                            if afacing is not None:
                                arch_blk = BlockState.of(
                                    arch_stairs_id,
                                    facing=afacing,
                                    half="top",
                                    shape="straight",
                                )
                                apos = Vec3(nx, arch_y, nz)
                                if apos not in protected_cells:
                                    work_vol.set(
                                        apos,
                                        arch_blk,
                                        CellAttributes(role="bridge", element="bridge_arch", source=sid_bridge),
                                        source_id=sid_bridge,
                                    )
                                    seg_bridge.add(apos)

                # 橋の両側桁 + 欄干（路面外側 ±(half_w + 1)）
                for side_d in (left_d, right_d):
                    rx = cx + side_d[0] * (half_w + 1)
                    rz = cz + side_d[1] * (half_w + 1)
                    rlx, rlz = rx - ox, rz - oz
                    if not (0 <= rlx < sx and 0 <= rlz < sz):
                        continue
                    if blocked[rlz, rlx] or (rx, rz) in all_road_xz:
                        continue
                    beam_pos = Vec3(rx, ey, rz)
                    rail_pos = Vec3(rx, ey + 1, rz)
                    if beam_pos in protected_cells or rail_pos in protected_cells:
                        continue
                    work_vol.set(
                        beam_pos,
                        bridge_beam_block,
                        CellAttributes(role="bridge", element="bridge_side_beam", source=sid_bridge),
                        source_id=sid_bridge,
                    )
                    seg_bridge.add(beam_pos)
                    # 橋脚列の外側桁直下にも橋脚を下ろして欄干桁の片持ちを防止
                    if k in pier_indices:
                        nat_y = int(hmap[rlz, rlx])
                        root_y = max(min_y + 1, nat_y - 1)
                        outer_pier_placed = False
                        for py in range(ey - 1, root_y - 1, -1):
                            ppos = Vec3(rx, py, rz)
                            if ppos in protected_cells:
                                continue
                            work_vol.set(
                                ppos,
                                bridge_pier_block,
                                CellAttributes(role="bridge", element="bridge_pier", source=sid_bridge),
                                source_id=sid_bridge,
                            )
                            seg_piers.add(ppos)
                            seg_bridge.add(ppos)
                            outer_pier_placed = True
                        if outer_pier_placed:
                            seg_pier_columns.add((rx, rz, ey))
                    work_vol.set(
                        rail_pos,
                        bridge_railing_block,
                        CellAttributes(role="bridge", element="bridge_railing", source=sid_bridge),
                        source_id=sid_bridge,
                    )
                    seg_railings.add(rail_pos)
                    seg_bridge.add(rail_pos)
                    seg_sids.add(sid_bridge)
                    # 欄干直上の樹木等を軽くクリア（ランタン設置や視認性確保）
                    above_rail = Vec3(rx, ey + 2, rz)
                    if above_rail not in protected_cells and _is_tree_block(
                        work_vol.get(above_rail), work_vol.source_id_at(above_rail)
                    ):
                        work_vol.set(above_rail, _AIR, source_id=sid_bridge)
                        seg_cleared.add(above_rail)

            i = j + 1

        # 3c. 非橋区間の縁石・路肩すり付け・街灯を配置
        if spec.place_curbs:
            curb_candidates: list[tuple[int, int, int, str]] = []
            for idx, (xz, ey, is_br) in enumerate(
                zip(path.cells, path.elevations, path.is_bridge, strict=True)
            ):
                if is_br:
                    continue
                stair_facing = _classify_stair_facing(path.cells, path.elevations, idx)
                curb_sid = sid_stairs if stair_facing is not None else sid_paving
                left_d, right_d = _perpendicular_offsets(path.cells, idx)
                for side_d in (left_d, right_d):
                    kx = xz[0] + side_d[0] * (half_w + 1)
                    kz = xz[1] + side_d[1] * (half_w + 1)
                    klx, klz = kx - ox, kz - oz
                    if not (0 <= klx < sx and 0 <= klz < sz):
                        continue
                    if blocked[klz, klx] or (kx, kz) in all_road_xz or wmask[klz, klx]:
                        continue
                    kpos = Vec3(kx, ey, kz)
                    if kpos in protected_cells:
                        continue
                    work_vol.set(
                        kpos,
                        curb_block,
                        CellAttributes(role="road_curb", element="curb", source=curb_sid),
                        source_id=curb_sid,
                    )
                    seg_curbs.add(kpos)
                    seg_sids.add(curb_sid)
                    _fill_support_to_ground(
                        work_vol,
                        kx,
                        kz,
                        ey - 1,
                        natural_y=int(hmap[klz, klx]),
                        min_y=min_y,
                        block=subbase_block,
                        source_id=curb_sid,
                        role="road_curb",
                        element="curb_support",
                        protected_cells=protected_cells,
                    )
                    # 縁石直上 1..2 マスの法面土石・草花をクリア（街灯・通行視認性）
                    for cy in (ey + 1, ey + 2):
                        cpos = Vec3(kx, cy, kz)
                        if cpos in protected_cells:
                            continue
                        existing = work_vol.get(cpos)
                        if existing is not None and not _is_air(existing):
                            if _block_name(existing) in ("short_grass", "fern", "tall_grass", "snow") or _is_tree_block(
                                existing, work_vol.source_id_at(cpos)
                            ):
                                work_vol.set(cpos, _AIR, source_id=curb_sid)
                                seg_cleared.add(cpos)
                    updated_hmap[klz, klx] = max(int(updated_hmap[klz, klx]), ey)
                    if stair_facing is None:
                        curb_candidates.append((kx, ey, kz, curb_sid))

            # 街灯配置（一定間隔で縁石上へ堅固面支持配置）
            if spec.place_lanterns and spec.lantern_spacing > 0:
                step_l = max(2, spec.lantern_spacing * 2)
                for idx_c in range(2, len(curb_candidates), step_l):
                    lx_w, ly_w, lz_w, _csid = curb_candidates[idx_c]
                    if any(
                        abs(px - lx_w) <= 3 and abs(pz - lz_w) <= 3
                        for px, pz in placed_lantern_xz
                    ):
                        continue
                    head = _place_road_lantern(
                        work_vol,
                        lx_w,
                        ly_w,
                        lz_w,
                        source_id=sid_lantern,
                        palette=merged_palette,
                        protected_cells=protected_cells,
                    )
                    if head is not None:
                        placed_lantern_xz.add((lx_w, lz_w))
                        seg_lanterns.append(head)
                        all_lanterns.append(head)
                        seg_sids.add(sid_lantern)

        all_paving |= seg_paving
        all_stairs |= seg_stairs
        all_bridge |= seg_bridge
        all_piers |= seg_piers
        all_pier_columns |= seg_pier_columns
        all_railings |= seg_railings
        all_cleared |= seg_cleared
        all_clearances.extend(seg_clearances)

        built_segments.append(
            BuiltRoadSegment(
                road_id=rid,
                path=path,
                paving_cells=frozenset(seg_paving),
                stair_cells=frozenset(seg_stairs),
                bridge_cells=frozenset(seg_bridge),
                bridge_pier_cells=frozenset(seg_piers),
                railing_cells=frozenset(seg_railings),
                curb_cells=frozenset(seg_curbs),
                lantern_positions=tuple(seg_lanterns),
                cleared_cells=frozenset(seg_cleared),
                clearances=tuple(seg_clearances),
                source_ids=frozenset(seg_sids),
                bridge_pier_columns=tuple(sorted(seg_pier_columns)),
            )
        )

    # 3d. 樹木伐開で幹・地盤から切り離された浮遊枝葉をクリーンアップ
    if all_cleared:
        _prune_floating_tree_fragments(
            work_vol,
            all_cleared,
            protected_cells=protected_cells,
            source_id=f"site.road.{routes[0].road_id}.paving",
        )

    # 4. AutoStateLinker 適用（橋欄干・街灯壁/フェンス接続、sourceId 保持）
    auto_res: AutoStateResult | None = None
    if apply_auto_state:
        shapes = (
            physical_shapes
            if physical_shapes is not None
            else get_default_physical_shape_registry()
        )
        auto_res = AutoStateLinker(runtime_shapes=shapes).apply(work_vol)

    first_path = planned_paths[0][1]
    start_xz = first_path.cells[0]
    start_elev = first_path.elevations[0]
    road_origin = Vec3(start_xz[0], start_elev + 1, start_xz[1])

    all_sids = frozenset().union(*(s.source_ids for s in built_segments))

    return TerrainRoadNetworkResult(
        volume=work_vol,
        heightmap=updated_hmap,
        origin_x=ox,
        origin_z=oz,
        min_y=min_y,
        segments=tuple(built_segments),
        road_origin=road_origin,
        paving_cells=frozenset(all_paving),
        stair_cells=frozenset(all_stairs),
        bridge_cells=frozenset(all_bridge),
        bridge_pier_cells=frozenset(all_piers),
        railing_cells=frozenset(all_railings),
        lantern_positions=tuple(all_lanterns),
        cleared_cells=frozenset(all_cleared),
        clearances=tuple(all_clearances),
        source_ids=all_sids,
        auto_state_result=auto_res,
        bridge_pier_columns=tuple(sorted(all_pier_columns)),
    )
