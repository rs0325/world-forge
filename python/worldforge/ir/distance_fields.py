"""MaterialShader・weather.py 共通の距離場・露出マスク・グラデーションポテンシャル基盤。

L1 3軸分離 DP による有界距離場、6近傍露出マスク、9種 ``gradient_direction`` と
3D fBm 波変調付き正規化勾配ポテンシャル ``G(x)`` を提供する。
すべての計算は純 NumPy / 標準ライブラリ・O(N) かつ世界座標決定論で動作し、
``RegionTile`` 分割時のタイル境界ビット完全一致を保証する。
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from worldforge.ir.terrain import fbm_3d
from worldforge.ir.texturing_types import GradientDirectionSpec, TexturingParams
from worldforge.model.vec import AABB, Vec3
from worldforge.storage.volume import RegionVolume

if TYPE_CHECKING:
    from worldforge.ir.schema import ClearanceReservation

__all__ = [
    "AIR_IDS",
    "NEIGHBORS",
    "WATER_IDS",
    "DistanceMetric",
    "compute_boundary_distances",
    "compute_euclidean_distance_field",
    "compute_exposure_mask",
    "compute_gradient_potential",
    "compute_ground_distance_factor",
    "compute_l1_distance_field",
    "compute_opening_distances",
    "compute_pillar_distances",
    "compute_squared_edt_3d",
    "compute_water_distances",
    "compute_water_proximity_factor",
    "hash_grid_3d_unit",
    "required_gradient_halo",
]

DistanceMetric = Literal["l1", "euclidean"]

AIR_IDS: frozenset[str] = frozenset({"minecraft:air", "minecraft:cave_air", "minecraft:void_air"})
WATER_IDS: frozenset[str] = frozenset({"minecraft:water", "minecraft:flowing_water"})

# 6 近傍（bit 番号順: east=0, west=1, up=2, down=3, south=4, north=5）
NEIGHBORS: tuple[tuple[Vec3, str], ...] = (
    (Vec3(1, 0, 0), "east"),
    (Vec3(-1, 0, 0), "west"),
    (Vec3(0, 1, 0), "up"),
    (Vec3(0, -1, 0), "down"),
    (Vec3(0, 0, 1), "south"),
    (Vec3(0, 0, -1), "north"),
)

_VOXEL_SEED_GRADIENTS: frozenset[str] = frozenset(
    {"water_distance", "opening_distance", "pillar_distance", "boundary_distance"}
)
_OPENING_ROLES: frozenset[str] = frozenset({"window", "door", "opening"})
_WAVE_SALT = 0x7A3D1F


def hash_grid_3d_unit(
    wx: np.ndarray,
    wy: np.ndarray,
    wz: np.ndarray,
    seed: int,
    salt: int,
) -> np.ndarray:
    """絶対世界座標配列 ``(wx, wy, wz)`` から決定論的 ``[0, 1)`` float32 配列を算出する。

    ``decoration.py`` の SplitMix64 系座標ハッシュと整合する純 NumPy 実装。
    """
    mask64 = np.uint64(0xFFFFFFFFFFFFFFFF)
    c1 = np.uint64(0x9E3779B97F4A7C15)
    c2 = np.uint64(0xBF58476D1CE4E5B9)
    c3 = np.uint64(0x94D049BB133111EB)

    def _mix(v: np.ndarray) -> np.ndarray:
        z = (v + c1) & mask64
        z = ((z ^ (z >> np.uint64(30))) * c2) & mask64
        z = ((z ^ (z >> np.uint64(27))) * c3) & mask64
        return (z ^ (z >> np.uint64(31))) & mask64

    b_wx, b_wy, b_wz = np.broadcast_arrays(wx, wy, wz)
    base = np.uint64((int(seed) ^ int(salt)) & 0xFFFFFFFFFFFFFFFF)
    h = _mix(np.full(b_wx.shape, base, dtype=np.uint64))
    h = _mix(h ^ b_wx.astype(np.int64).astype(np.uint64))
    h = _mix(h ^ b_wy.astype(np.int64).astype(np.uint64))
    h = _mix(h ^ b_wz.astype(np.int64).astype(np.uint64))
    return ((h & np.uint64(0xFFFFFF)).astype(np.float32) / np.float32(0x1000000)).astype(
        np.float32, copy=False
    )


def compute_l1_distance_field(sources: np.ndarray, radius: int) -> np.ndarray | None:
    """3D ブールシード配列から 6 近傍 L1 距離場を 3 軸分離 DP（O(N)）で算出する。

    ``radius <= 0`` またはシードが存在しない場合は ``None`` を返す。
    シードから ``radius`` より遠いセルは ``limit + 1`` にクランプされる。
    """
    if radius <= 0:
        return None
    if not np.any(sources):
        return None
    limit = min(int(radius), sum(n - 1 for n in sources.shape))
    distances = np.full(
        sources.shape,
        limit + 1,
        dtype=np.min_scalar_type(limit + 2),
    )
    distances[sources] = 0
    for axis in range(3):
        rows = np.moveaxis(distances, axis, 0)
        for i in range(1, len(rows)):
            np.minimum(rows[i], rows[i - 1] + 1, out=rows[i])
        for i in range(len(rows) - 2, -1, -1):
            np.minimum(rows[i], rows[i + 1] + 1, out=rows[i])
    return distances


def _edt_1d_parabola_envelope(g: np.ndarray, sq_limit: int) -> np.ndarray:
    """1 次元放物線下側包絡線（Meijster/Felzenszwalb 法、整数床除算・誤差 0）を列並列実行する。"""
    length, cols = g.shape
    if length <= 1:
        return np.minimum(g, sq_limit)

    v = np.empty((length, cols), dtype=np.int64)
    t = np.empty((length, cols), dtype=np.int64)
    k = np.full(cols, -1, dtype=np.int64)

    for q in range(length):
        gq = g[q]
        cand = np.flatnonzero(gq < sq_limit)
        if cand.size == 0:
            continue

        active = cand
        while active.size > 0:
            ka = k[active]
            non_empty = ka >= 0
            if not np.any(non_empty):
                break
            sub = active[non_empty]
            ks = ka[non_empty]
            p = v[ks, sub]
            gp = g[p, sub]
            sep = ((q * q - p * p) + (gq[sub] - gp)) // (2 * (q - p))
            pop = sep < t[ks, sub]
            if not np.any(pop):
                break
            pop_cols = sub[pop]
            k[pop_cols] -= 1
            active = pop_cols

        kc = k[cand]
        empty_mask = kc < 0
        if np.any(empty_mask):
            empty_cols = cand[empty_mask]
            k[empty_cols] = 0
            v[0, empty_cols] = q
            t[0, empty_cols] = 0

        if not np.all(empty_mask):
            ne_cols = cand[~empty_mask]
            kne = kc[~empty_mask]
            p = v[kne, ne_cols]
            gp = g[p, ne_cols]
            w = ((q * q - p * p) + (gq[ne_cols] - gp)) // (2 * (q - p)) + 1
            keep = w < length
            if np.any(keep):
                keep_cols = ne_cols[keep]
                nk = kne[keep] + 1
                k[keep_cols] = nk
                v[nk, keep_cols] = q
                t[nk, keep_cols] = w[keep]

    out = np.full((length, cols), sq_limit, dtype=np.int64)
    valid = np.flatnonzero(k >= 0)
    if valid.size == 0:
        return out
    kv = k[valid]
    for x in range(length - 1, -1, -1):
        p = v[kv, valid]
        dx = x - p
        out[x, valid] = np.minimum(dx * dx + g[p, valid], sq_limit)
        dec = (kv > 0) & (t[kv, valid] == x)
        if np.any(dec):
            kv[dec] -= 1
    return out


def compute_squared_edt_3d(sources: np.ndarray, radius: int) -> np.ndarray | None:
    """3D ブールシード配列から 3 軸分離 O(N) 厳密二乗ユークリッド距離場を算出する。

    Meijster/Felzenszwalb 放物線下側包絡線（整数床除算・誤差 0）を用い、
    ``radius`` より遠いセルは ``sq_limit = (limit + 1) ** 2`` にクランプする。
    ``radius <= 0`` またはシードが存在しない場合は ``None`` を返す。
    """
    if radius <= 0:
        return None
    if not np.any(sources):
        return None
    max_diag = math.isqrt(sum((n - 1) * (n - 1) for n in sources.shape)) + 1
    limit = min(int(radius), max_diag)
    sq_limit = (limit + 1) * (limit + 1)

    # 軸 0: ブールシードの 1D 距離は前後線形走査で厳密かつ高速に得られる
    d0 = np.full(sources.shape, limit + 1, dtype=np.int64)
    d0[sources] = 0
    for i in range(1, d0.shape[0]):
        np.minimum(d0[i], d0[i - 1] + 1, out=d0[i])
    for i in range(d0.shape[0] - 2, -1, -1):
        np.minimum(d0[i], d0[i + 1] + 1, out=d0[i])
    sq = np.minimum(d0 * d0, sq_limit)

    # 軸 1・軸 2: 放物線下側包絡線
    for axis in (1, 2):
        moved = np.moveaxis(sq, axis, 0)
        orig_shape = moved.shape
        flat = np.ascontiguousarray(moved.reshape(orig_shape[0], -1))
        solved = _edt_1d_parabola_envelope(flat, sq_limit).reshape(orig_shape)
        sq = np.moveaxis(solved, 0, axis)
    return sq


def compute_euclidean_distance_field(sources: np.ndarray, radius: int) -> np.ndarray | None:
    """3D ブールシード配列から有界ユークリッド距離場（float32）を算出する。"""
    sq = compute_squared_edt_3d(sources, radius)
    if sq is None:
        return None
    return np.sqrt(sq.astype(np.float64)).astype(np.float32)


def _compute_distance_field(
    sources: np.ndarray,
    radius: int,
    *,
    metric: DistanceMetric = "l1",
) -> np.ndarray | None:
    if metric == "l1":
        return compute_l1_distance_field(sources, radius)
    if metric == "euclidean":
        return compute_euclidean_distance_field(sources, radius)
    raise ValueError(f"未対応の距離メトリックです: {metric!r}")


def compute_exposure_mask(volume: RegionVolume, world_bounds: AABB) -> np.ndarray:
    """6 方向の空気露出ビットマスク（``NEIGHBORS`` 順）を算出する。"""
    blocks = volume._blocks
    air = np.array(
        [state is None or state.id in AIR_IDS for state in volume._palette],
        dtype=bool,
    )[blocks]
    exposure = np.zeros(blocks.shape, dtype=np.uint8)
    bounds = volume.region
    coords = (
        np.arange(bounds.min.x, bounds.max.x + 1)[None, None, :],
        np.arange(bounds.min.y, bounds.max.y + 1)[:, None, None],
        np.arange(bounds.min.z, bounds.max.z + 1)[None, :, None],
    )
    for bit, (offset, _) in enumerate(NEIGHBORS):
        axis = 2 if offset.x else 0 if offset.y else 1
        step = offset.x or offset.y or offset.z
        cur: list[slice] = [slice(None)] * 3
        adj: list[slice] = [slice(None)] * 3
        cur[axis] = slice(None, -1) if step > 0 else slice(1, None)
        adj[axis] = slice(1, None) if step > 0 else slice(None, -1)
        exposure[tuple(cur)] |= air[tuple(adj)].astype(np.uint8) << bit

        inside = np.ones(blocks.shape, dtype=bool)
        for i, vals in enumerate(coords):
            inside &= (vals + offset[i] >= world_bounds.min[i]) & (
                vals + offset[i] <= world_bounds.max[i]
            )
        exposure[~inside] |= np.uint8(1 << bit)
    return exposure


def compute_water_distances(
    volume: RegionVolume,
    radius: int,
    *,
    metric: DistanceMetric = "l1",
) -> np.ndarray | None:
    """水距離場を計算する（半径上限 ``radius``、``shaders.py``・``weather.py`` 共用）。"""
    if radius <= 0:
        return None
    water_mask = np.array(
        [state is not None and state.id in WATER_IDS for state in volume._palette],
        dtype=bool,
    )
    sources = water_mask[volume._blocks]
    return _compute_distance_field(sources, radius, metric=metric)


def compute_ground_distance_factor(wy: int, base_y: int, height: int) -> float:
    """接地高さ ``height`` に基づく正規化近接係数 ``[0, 1]`` を返す（``shaders.py``・``weather.py`` 共用）。"""
    if height <= 0:
        return 0.0
    return max(0.0, 1.0 - max(0, wy - base_y) / float(height))


def compute_water_proximity_factor(distance: int | float, radius: int) -> float:
    """水距離 ``distance`` と半径 ``radius`` に基づく正規化近接係数 ``[0, 1]`` を返す（共用）。"""
    if radius <= 0 or float(distance) > float(radius):
        return 0.0
    return max(0.0, 1.0 - float(distance) / float(radius))


def _is_opening_block_id(block_id: str) -> bool:
    path = block_id.partition(":")[2] if ":" in block_id else block_id
    return (
        path == "glass"
        or path == "tinted_glass"
        or path == "glass_pane"
        or path.endswith(("_door", "_glass", "_glass_pane"))
    )


def compute_opening_distances(
    volume: RegionVolume,
    radius: int,
    *,
    clearances: Sequence[ClearanceReservation] = (),
    metric: DistanceMetric = "l1",
) -> np.ndarray | None:
    """開口部（``ClearanceReservation(kind="opening")``、フォールバックで扉・窓・ガラス）からの距離場。"""
    if radius <= 0:
        return None
    shape = volume._blocks.shape
    bounds = volume.region
    sources = np.zeros(shape, dtype=bool)
    has_opening_clearances = False

    for clr in clearances:
        if clr.kind != "opening" and not clr.kind.startswith(("door_", "window_")):
            continue
        has_opening_clearances = True
        lo = Vec3.max(clr.bounds.min, bounds.min)
        hi = Vec3.min(clr.bounds.max, bounds.max)
        if lo.x <= hi.x and lo.y <= hi.y and lo.z <= hi.z:
            sy = slice(lo.y - bounds.min.y, hi.y - bounds.min.y + 1)
            sz = slice(lo.z - bounds.min.z, hi.z - bounds.min.z + 1)
            sx = slice(lo.x - bounds.min.x, hi.x - bounds.min.x + 1)
            sources[sy, sz, sx] = True

    if not has_opening_clearances:
        opening_palette = np.array(
            [state is not None and _is_opening_block_id(state.id) for state in volume._palette],
            dtype=bool,
        )
        sources |= opening_palette[volume._blocks]
        attr_opening = np.array(
            [
                (attr.role in _OPENING_ROLES) or (attr.element in _OPENING_ROLES)
                for attr in volume._attribute_palette
            ],
            dtype=bool,
        )
        sources |= attr_opening[volume._attrs]

    return _compute_distance_field(sources, radius, metric=metric)


def compute_pillar_distances(
    volume: RegionVolume,
    radius: int,
    *,
    metric: DistanceMetric = "l1",
) -> np.ndarray | None:
    """``attr.role == "pillar"`` または ``attr.element == "pillar"`` セルからの距離場。"""
    if radius <= 0:
        return None
    pillar_palette = np.array(
        [
            (attr.role == "pillar") or (attr.element == "pillar")
            for attr in volume._attribute_palette
        ],
        dtype=bool,
    )
    sources = pillar_palette[volume._attrs]
    return _compute_distance_field(sources, radius, metric=metric)


def compute_boundary_distances(
    volume: RegionVolume,
    radius: int,
    *,
    world_bounds: AABB,
    exposure: np.ndarray | None = None,
    metric: DistanceMetric = "l1",
) -> np.ndarray | None:
    """露出面上で隣接異ロールまたは空気端部に接する外周境界セルからの L1 距離場。

    シード判定が隣接 1 セルを参照するため、タイル分割時は ``radius + 1`` の halo が必要。
    """
    if radius <= 0:
        return None
    blocks = volume._blocks
    exp = exposure if exposure is not None else compute_exposure_mask(volume, world_bounds)

    solid = np.array(
        [
            state is not None and state.id not in AIR_IDS and state.id not in WATER_IDS
            for state in volume._palette
        ],
        dtype=bool,
    )[blocks]
    exposed_solid = solid & (exp != 0)
    if not np.any(exposed_solid):
        return None

    # ロール ID を整数配列化（None は 0）
    role_names: list[str | None] = [attr.role for attr in volume._attribute_palette]
    unique_roles: dict[str | None, int] = {None: 0}
    role_table = np.zeros(len(role_names), dtype=np.int32)
    for idx, rname in enumerate(role_names):
        if rname not in unique_roles:
            unique_roles[rname] = len(unique_roles)
        role_table[idx] = unique_roles[rname]
    roles = role_table[volume._attrs]

    # face 別の接線判定用コード: 0=未設定/その他, 1=north/south(接線X,Y), 2=east/west(接線Z,Y), 3=up/down(接線X,Z)
    face_code_table = np.zeros(len(volume._attribute_palette), dtype=np.uint8)
    for idx, attr in enumerate(volume._attribute_palette):
        if attr.face in ("north", "south"):
            face_code_table[idx] = 1
        elif attr.face in ("east", "west"):
            face_code_table[idx] = 2
        elif attr.face in ("up", "down"):
            face_code_table[idx] = 3
    face_code = face_code_table[volume._attrs]

    # 軸ごとの空気露出ビット: X=(bit 0|1), Y=(bit 2|3), Z=(bit 4|5)
    exp_x = (exp & np.uint8((1 << 0) | (1 << 1))) != 0
    exp_y = (exp & np.uint8((1 << 2) | (1 << 3))) != 0
    exp_z = (exp & np.uint8((1 << 4) | (1 << 5))) != 0

    # 空気端部シード:
    # - face 明示時: その面の接線2軸のいずれかが空気露出
    # - face 未設定時: 2軸以上で空気露出（平面内部は法線1軸のみ露出、外周/角は2軸以上露出）
    air_edge = np.zeros(blocks.shape, dtype=bool)
    air_edge |= (face_code == 1) & (exp_x | exp_y)
    air_edge |= (face_code == 2) & (exp_z | exp_y)
    air_edge |= (face_code == 3) & (exp_x | exp_z)
    exposed_axes_count = exp_x.astype(np.uint8) + exp_y.astype(np.uint8) + exp_z.astype(np.uint8)
    air_edge |= (face_code == 0) & (exposed_axes_count >= 2)

    # 隣接異ロールシード（face 明示時は接線4近傍のみ、未設定時は6近傍）
    diff_role = np.zeros(blocks.shape, dtype=bool)
    for offset, _ in NEIGHBORS:
        axis = 2 if offset.x else 0 if offset.y else 1
        step = offset.x or offset.y or offset.z
        cur: list[slice] = [slice(None)] * 3
        adj: list[slice] = [slice(None)] * 3
        cur[axis] = slice(None, -1) if step > 0 else slice(1, None)
        adj[axis] = slice(1, None) if step > 0 else slice(None, -1)
        t_cur = tuple(cur)
        t_adj = tuple(adj)

        nbr_diff = solid[t_adj] & (roles[t_cur] != roles[t_adj])
        fc = face_code[t_cur]
        if offset.x:
            # X 方向は north/south(1), up/down(3), 未設定(0) の接線
            valid_dir = (fc == 0) | (fc == 1) | (fc == 3)
        elif offset.y:
            # Y 方向は north/south(1), east/west(2), 未設定(0) の接線
            valid_dir = (fc == 0) | (fc == 1) | (fc == 2)
        else:
            # Z 方向は east/west(2), up/down(3), 未設定(0) の接線
            valid_dir = (fc == 0) | (fc == 2) | (fc == 3)
        diff_role[t_cur] |= nbr_diff & valid_dir

    sources = exposed_solid & (air_edge | diff_role)
    return _compute_distance_field(sources, radius, metric=metric)


def required_gradient_halo(params: TexturingParams) -> int:
    """``TexturingParams`` のグラデーション距離場が要求する最小 halo 半径を返す。

    - 座標純関数型（``vertical``, ``horizontal``, ``radial``, ``vector``, ``ground_distance``）: ``0``
    - ボクセルシード距離場（``water_distance``, ``opening_distance``, ``pillar_distance``）:
      ``R = ceil(gradient_length * (1 + gradient_wave_strength))``
    - ``boundary_distance``: 隣接セルシード判定 1 セル分を含み ``R + 1``
    """
    if params.gradient_strength <= 0.0:
        return 0
    kind = params.gradient_direction.kind
    if kind not in _VOXEL_SEED_GRADIENTS:
        return 0
    radius = max(1, math.ceil(params.gradient_length * (1.0 + params.gradient_wave_strength)))
    if kind == "boundary_distance":
        return radius + 1
    return radius


def compute_gradient_potential(
    spec: GradientDirectionSpec,
    volume: RegionVolume,
    core: AABB,
    world_bounds: AABB,
    *,
    gradient_length: float,
    wave_strength: float = 0.0,
    wave_length: float = 8.0,
    seed: int = 0,
    ground_height: int | Mapping[tuple[int, int], int] | None = None,
    clearances: Sequence[ClearanceReservation] = (),
    exposure: np.ndarray | None = None,
    water_distances: np.ndarray | None = None,
) -> np.ndarray:
    """9 種 ``gradient_direction`` と波変調から正規化勾配ポテンシャル ``G(x) ∈ [0, 1]`` を算出する。

    Returns:
        ``core.size`` 形状 ``(cy, cz, cx)`` の float32 配列。
        シード近傍で ``1.0``、遠方で ``0.0``（``spec.invert=True`` で反転）。
    """
    if gradient_length <= 0.0:
        raise ValueError(f"gradient_length は正である必要があります: {gradient_length}")

    bounds = volume.region
    core_lo = core.min - bounds.min
    core_size = core.size
    core_slice = (
        slice(core_lo.y, core_lo.y + core_size.y),
        slice(core_lo.z, core_lo.z + core_size.z),
        slice(core_lo.x, core_lo.x + core_size.x),
    )

    wy = (np.arange(core_size.y, dtype=np.float32) + float(core.min.y))[:, None, None]
    wz = (np.arange(core_size.z, dtype=np.float32) + float(core.min.z))[None, :, None]
    wx = (np.arange(core_size.x, dtype=np.float32) + float(core.min.x))[None, None, :]
    shape = (core_size.y, core_size.z, core_size.x)

    kind = spec.kind
    radius = max(1, math.ceil(gradient_length * (1.0 + wave_strength)))

    if kind == "vertical":
        dist = np.broadcast_to(wy - float(world_bounds.min.y), shape).astype(np.float32, copy=True)

    elif kind == "horizontal":
        # 壁面 face の接線軸: north/south -> wx - x_min, east/west -> wz - z_min, フォールバック wx - x_min
        ew_table = np.array(
            [attr.face in ("east", "west") for attr in volume._attribute_palette],
            dtype=bool,
        )
        is_ew = ew_table[volume._attrs[core_slice]]
        dx = np.broadcast_to(wx - float(world_bounds.min.x), shape)
        dz = np.broadcast_to(wz - float(world_bounds.min.z), shape)
        dist = np.where(is_ew, dz, dx).astype(np.float32, copy=False)

    elif kind == "radial":
        if spec.center is not None:
            cx, cy, cz = spec.center
        else:
            cx = 0.5 * (world_bounds.min.x + world_bounds.max.x)
            cy = 0.5 * (world_bounds.min.y + world_bounds.max.y)
            cz = 0.5 * (world_bounds.min.z + world_bounds.max.z)
        dist = np.sqrt(
            (wx - np.float32(cx)) ** 2
            + (wy - np.float32(cy)) ** 2
            + (wz - np.float32(cz)) ** 2
        ).astype(np.float32, copy=False)

    elif kind == "vector":
        raw_vec = spec.vector if spec.vector is not None else (0.0, 1.0, 0.0)
        norm = math.sqrt(raw_vec[0] ** 2 + raw_vec[1] ** 2 + raw_vec[2] ** 2)
        vx, vy, vz = raw_vec[0] / norm, raw_vec[1] / norm, raw_vec[2] / norm
        x0, y0, z0 = float(world_bounds.min.x), float(world_bounds.min.y), float(world_bounds.min.z)
        sx = float(world_bounds.max.x - world_bounds.min.x)
        sy = float(world_bounds.max.y - world_bounds.min.y)
        sz = float(world_bounds.max.z - world_bounds.min.z)
        # world_bounds の 8 頂点投影の最小値 p_min を引いて全域非負＆タイル不変にする
        p_min = min(
            dx * vx + dy * vy + dz * vz
            for dx in (0.0, sx)
            for dy in (0.0, sy)
            for dz in (0.0, sz)
        )
        proj = (
            (wx - np.float32(x0)) * np.float32(vx)
            + (wy - np.float32(y0)) * np.float32(vy)
            + (wz - np.float32(z0)) * np.float32(vz)
        )
        dist = (proj - np.float32(p_min)).astype(np.float32, copy=False)

    elif kind == "ground_distance":
        if ground_height is None:
            gy = np.float32(world_bounds.min.y)
            dist = np.maximum(np.float32(0.0), np.broadcast_to(wy - gy, shape)).astype(
                np.float32, copy=False
            )
        elif isinstance(ground_height, Mapping):
            fallback_y = int(world_bounds.min.y)
            gy_grid = np.empty((1, core_size.z, core_size.x), dtype=np.float32)
            for lz in range(core_size.z):
                z_val = core.min.z + lz
                for lx in range(core_size.x):
                    x_val = core.min.x + lx
                    gy_grid[0, lz, lx] = float(ground_height.get((x_val, z_val), fallback_y))
            dist = np.maximum(np.float32(0.0), wy - gy_grid).astype(np.float32, copy=False)
        else:
            gy = np.float32(int(ground_height))
            dist = np.maximum(np.float32(0.0), np.broadcast_to(wy - gy, shape)).astype(
                np.float32, copy=False
            )

    elif kind == "water_distance":
        full_d = water_distances
        if full_d is None or float(full_d.max()) < float(radius):
            full_d = compute_water_distances(volume, radius, metric="euclidean")
        if full_d is None:
            dist = np.full(shape, float(radius + 1), dtype=np.float32)
        else:
            dist = full_d[core_slice].astype(np.float32, copy=False)

    elif kind == "opening_distance":
        full_d = compute_opening_distances(volume, radius, clearances=clearances, metric="euclidean")
        if full_d is None:
            dist = np.full(shape, float(radius + 1), dtype=np.float32)
        else:
            dist = full_d[core_slice].astype(np.float32, copy=False)

    elif kind == "pillar_distance":
        full_d = compute_pillar_distances(volume, radius, metric="euclidean")
        if full_d is None:
            dist = np.full(shape, float(radius + 1), dtype=np.float32)
        else:
            dist = full_d[core_slice].astype(np.float32, copy=False)

    elif kind == "boundary_distance":
        full_d = compute_boundary_distances(
            volume,
            radius,
            world_bounds=world_bounds,
            exposure=exposure,
            metric="euclidean",
        )
        if full_d is None:
            dist = np.full(shape, float(radius + 1), dtype=np.float32)
        else:
            dist = full_d[core_slice].astype(np.float32, copy=False)

    else:
        raise ValueError(f"未対応の gradient_direction.kind です: {kind!r}")

    if wave_strength > 0.0:
        wave = fbm_3d(
            wx,
            wy,
            wz,
            seed=seed + _WAVE_SALT,
            octaves=2,
            wavelength=float(wave_length),
        )
        d_warped = dist + np.float32(wave_strength * gradient_length) * wave
    else:
        d_warped = dist

    potential = np.clip(
        np.float32(1.0) - d_warped / np.float32(gradient_length),
        np.float32(0.0),
        np.float32(1.0),
    )
    if spec.invert:
        potential = np.float32(1.0) - potential
    return potential.astype(np.float32, copy=False)
