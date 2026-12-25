"""Poisson-disk サンプリングおよび有機手続き型樹木生成（WF-11b）。

決定論的 Bridson 2D Poisson-disk サンプリングによる非格子配置と、
5樹種（oak / spruce / birch / pine / cedar）の有機的な幹・張り根・枝・
非対称層状樹冠・垂れ葉（全葉 persistent=true）を提供する。
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import numpy as np

from worldforge.model.block import BlockState
from worldforge.model.errors import WorldForgeError
from worldforge.model.vec import AABB, Vec3
from worldforge.storage.volume import BlockVolume

if TYPE_CHECKING:
    from worldforge.ir.terrain import TerrainField

TreeSpecies = Literal["oak", "spruce", "birch", "pine", "cedar"]

VALID_TREE_SPECIES: tuple[TreeSpecies, ...] = (
    "oak",
    "spruce",
    "birch",
    "pine",
    "cedar",
)


@dataclass(frozen=True, slots=True)
class _SpeciesMaterial:
    """樹種ごとのバニラブロック構成（全葉 persistent=true）。"""

    log_y: BlockState
    log_x: BlockState
    log_z: BlockState
    wood: BlockState
    leaves: BlockState


def _make_material(log_name: str, wood_name: str, leaves_name: str) -> _SpeciesMaterial:
    return _SpeciesMaterial(
        log_y=BlockState.of(f"minecraft:{log_name}", axis="y"),
        log_x=BlockState.of(f"minecraft:{log_name}", axis="x"),
        log_z=BlockState.of(f"minecraft:{log_name}", axis="z"),
        wood=BlockState.of(f"minecraft:{wood_name}", axis="y"),
        leaves=BlockState.of(f"minecraft:{leaves_name}", persistent="true"),
    )


_SPECIES_MATERIALS: dict[TreeSpecies, _SpeciesMaterial] = {
    "oak": _make_material("oak_log", "oak_wood", "oak_leaves"),
    "spruce": _make_material("spruce_log", "spruce_wood", "spruce_leaves"),
    "birch": _make_material("birch_log", "birch_wood", "birch_leaves"),
    "pine": _make_material("spruce_log", "spruce_wood", "spruce_leaves"),
    "cedar": _make_material("dark_oak_log", "dark_oak_wood", "dark_oak_leaves"),
}


@dataclass(frozen=True, slots=True)
class VegetationSpec:
    """地形上への Poisson-disk 樹木配置仕様。"""

    min_distance: float = 7.0
    max_slope: float = 0.85
    min_elevation_above_water: int = 1
    min_y: int | None = None
    max_y: int | None = None
    edge_margin: int = 2
    exclusion_mask: np.ndarray | None = None
    species_weights: tuple[tuple[TreeSpecies, float], ...] | None = None
    seed: int | None = None
    max_trees: int | None = None

    def __post_init__(self) -> None:
        if self.min_distance < 2.0:
            raise WorldForgeError(f"min_distance は 2.0 以上である必要があります: {self.min_distance}")
        if self.max_slope < 0.0:
            raise WorldForgeError(f"max_slope は 0 以上である必要があります: {self.max_slope}")
        if self.edge_margin < 0:
            raise WorldForgeError(f"edge_margin は 0 以上である必要があります: {self.edge_margin}")
        if self.max_trees is not None and self.max_trees < 0:
            raise WorldForgeError(f"max_trees は 0 以上である必要があります: {self.max_trees}")
        if self.species_weights is not None:
            if not self.species_weights:
                raise WorldForgeError("species_weights は空にできません")
            for sp, w in self.species_weights:
                if sp not in VALID_TREE_SPECIES:
                    raise WorldForgeError(f"未対応の樹種です: {sp!r}")
                if w <= 0.0:
                    raise WorldForgeError(f"樹種の重みは正である必要があります: {(sp, w)!r}")


@dataclass(frozen=True, slots=True)
class TreePlacement:
    """生成された1本の樹木メタデータと構成セル一覧。"""

    species: TreeSpecies
    base_pos: Vec3
    seed: int
    height: int
    source_prefix: str
    trunk_cells: tuple[Vec3, ...]
    root_cells: tuple[Vec3, ...]
    branch_cells: tuple[Vec3, ...]
    leaf_cells: tuple[Vec3, ...]


def poisson_disk_sample_2d(
    width: int,
    depth: int,
    min_distance: float,
    seed: int,
    *,
    valid_mask: np.ndarray | None = None,
    k: int = 30,
    max_points: int | None = None,
) -> list[tuple[int, int]]:
    """決定論的 Bridson 2D Poisson-disk サンプリング。

    返却されるすべての整数座標対 ``(x, z)`` について、
    ユークリッド距離が ``min_distance`` 以上であること、および
    ``valid_mask[z, x]`` が True であることを厳密に保証する。
    """
    if width <= 0 or depth <= 0:
        return []
    if min_distance <= 0.0:
        raise WorldForgeError(f"min_distance は正である必要があります: {min_distance}")
    if k < 1:
        raise WorldForgeError(f"k は 1 以上である必要があります: {k}")
    if max_points is not None and max_points == 0:
        return []

    if valid_mask is not None:
        mask = np.asarray(valid_mask, dtype=bool)
        if mask.shape != (depth, width):
            raise WorldForgeError(
                f"valid_mask の形状が領域 ({depth}, {width}) と一致しません: {mask.shape}"
            )
    else:
        mask = np.ones((depth, width), dtype=bool)

    valid_zs, valid_xs = np.nonzero(mask)
    if len(valid_xs) == 0:
        return []

    rng = np.random.Generator(np.random.PCG64(int(seed) & 0xFFFFFFFFFFFFFFFF))
    r = float(min_distance)
    r2 = r * r
    cell_size = r / math.sqrt(2.0)
    grid_w = int(math.ceil(width / cell_size))
    grid_h = int(math.ceil(depth / cell_size))
    grid = np.full((grid_h, grid_w), -1, dtype=np.int32)

    points_f: list[tuple[float, float]] = []
    points_i: list[tuple[int, int]] = []
    active: list[int] = []

    def _fits(ix: int, iz: int) -> bool:
        if ix < 0 or ix >= width or iz < 0 or iz >= depth:
            return False
        if not mask[iz, ix]:
            return False
        gx = int(ix / cell_size)
        gz = int(iz / cell_size)
        x0 = max(0, gx - 2)
        x1 = min(grid_w - 1, gx + 2)
        z0 = max(0, gz - 2)
        z1 = min(grid_h - 1, gz + 2)
        for nz in range(z0, z1 + 1):
            for nx in range(x0, x1 + 1):
                pidx = int(grid[nz, nx])
                if pidx >= 0:
                    px, pz = points_i[pidx]
                    dx = ix - px
                    dz = iz - pz
                    if dx * dx + dz * dz < r2:
                        return False
        return True

    def _accept(fx: float, fz: float, ix: int, iz: int) -> None:
        idx = len(points_i)
        points_f.append((fx, fz))
        points_i.append((ix, iz))
        active.append(idx)
        gx = int(ix / cell_size)
        gz = int(iz / cell_size)
        grid[gz, gx] = idx

    # 有効セルをシャッフルして孤立領域にも漏れなく再シードできるようにする
    order = rng.permutation(len(valid_xs))
    cursor = 0

    def _seed_next() -> bool:
        nonlocal cursor
        while cursor < len(order):
            oi = int(order[cursor])
            cursor += 1
            ix = int(valid_xs[oi])
            iz = int(valid_zs[oi])
            if _fits(ix, iz):
                _accept(ix + 0.5, iz + 0.5, ix, iz)
                return True
        return False

    while True:
        if max_points is not None and len(points_i) >= max_points:
            break
        if not active:
            if not _seed_next():
                break
            continue

        a_idx = int(rng.integers(0, len(active)))
        base_idx = active[a_idx]
        bx, bz = points_f[base_idx]
        found = False

        angles = rng.uniform(0.0, 2.0 * math.pi, size=k)
        radii = np.sqrt(rng.uniform(r2, 4.0 * r2, size=k))
        for ang, rad in zip(angles, radii):
            fx = bx + float(rad) * math.cos(float(ang))
            fz = bz + float(rad) * math.sin(float(ang))
            ix = int(math.floor(fx))
            iz = int(math.floor(fz))
            if _fits(ix, iz):
                _accept(fx, fz, ix, iz)
                found = True
                if max_points is not None and len(points_i) >= max_points:
                    break
        if not found:
            active[a_idx] = active[-1]
            active.pop()

    return points_i


def build_vegetation_mask(
    field: TerrainField,
    spec: VegetationSpec,
) -> np.ndarray:
    """傾斜・標高・水面・境界マージン・除外領域マスクから配置可能 2D マスクを構築する。"""
    sz, sx = field.heights.shape
    mask = np.ones((sz, sx), dtype=bool)

    # 傾斜制限
    mask &= field.slope <= spec.max_slope

    # 水面下・水際除外
    if field.water_level is not None:
        mask &= field.heights >= (field.water_level + spec.min_elevation_above_water)

    # 標高制限
    if spec.min_y is not None:
        mask &= field.heights >= spec.min_y
    if spec.max_y is not None:
        mask &= field.heights <= spec.max_y

    # 樹冠が地形ボリューム上限に収まる最低余裕（6マス以上）
    max_world_y = field.spec.origin.y + field.spec.size_y - 1
    mask &= field.heights <= (max_world_y - 6)

    # 境界マージン
    m = spec.edge_margin
    if m > 0:
        if 2 * m >= sx or 2 * m >= sz:
            mask[:, :] = False
        else:
            mask[:m, :] = False
            mask[-m:, :] = False
            mask[:, :m] = False
            mask[:, -m:] = False

    # 除外領域マスク（True=除外）
    if spec.exclusion_mask is not None:
        excl = np.asarray(spec.exclusion_mask, dtype=bool)
        if excl.shape != (sz, sx):
            raise WorldForgeError(
                f"exclusion_mask の形状が地形 ({sz}, {sx}) と一致しません: {excl.shape}"
            )
        mask &= ~excl

    return mask


def _choose_species(
    rng: np.random.Generator,
    spec: VegetationSpec,
    norm_y: float,
    cold_biome: bool,
) -> TreeSpecies:
    """標高・寒冷度または明示重みから樹種を決定論的に選択する。"""
    if spec.species_weights is not None:
        species_list = [s for s, _ in spec.species_weights]
        weights = np.array([w for _, w in spec.species_weights], dtype=np.float64)
        weights /= weights.sum()
        idx = int(rng.choice(len(species_list), p=weights))
        return species_list[idx]

    if cold_biome or norm_y >= 0.58:
        candidates: tuple[TreeSpecies, ...] = ("spruce", "pine", "cedar")
        probs = np.array([0.45, 0.35, 0.20], dtype=np.float64)
    elif norm_y >= 0.40:
        candidates = ("oak", "pine", "spruce", "cedar", "birch")
        probs = np.array([0.24, 0.22, 0.20, 0.18, 0.16], dtype=np.float64)
    else:
        candidates = ("oak", "birch", "cedar", "pine", "spruce")
        probs = np.array([0.40, 0.28, 0.14, 0.10, 0.08], dtype=np.float64)
    return candidates[int(rng.choice(len(candidates), p=probs))]


def _add_ellipsoid_cluster(
    leaves: set[Vec3],
    cx: float,
    cy: float,
    cz: float,
    rx: float,
    ry: float,
    rz: float,
    rng: np.random.Generator,
    *,
    asymmetry_dir: tuple[float, float] = (0.0, 0.0),
    density: float = 0.88,
    droop_prob: float = 0.25,
    droop_max: int = 2,
) -> None:
    """非対称な楕円体クラスタ＋外周の垂れ葉を生成する。"""
    ix0 = int(math.floor(cx - rx - 1.0))
    ix1 = int(math.ceil(cx + rx + 1.0))
    iy0 = int(math.floor(cy - ry - 1.0))
    iy1 = int(math.ceil(cy + ry + 1.0))
    iz0 = int(math.floor(cz - rz - 1.0))
    iz1 = int(math.ceil(cz + rz + 1.0))

    adx, adz = asymmetry_dir
    phase = float(rng.uniform(0.0, 2.0 * math.pi))
    lobe_freq = int(rng.integers(2, 5))

    perimeter_bottom: list[Vec3] = []

    for y in range(iy0, iy1 + 1):
        dy = (y - cy) / max(ry, 0.5)
        for z in range(iz0, iz1 + 1):
            for x in range(ix0, ix1 + 1):
                dx_raw = x - cx
                dz_raw = z - cz
                # 方位角に応じた非対称な輪郭揺らぎ
                ang = math.atan2(dz_raw, dx_raw)
                radial_mod = 1.0 + 0.18 * math.sin(ang * lobe_freq + phase) + 0.14 * (
                    adx * math.cos(ang) + adz * math.sin(ang)
                )
                dx = dx_raw / max(rx * radial_mod, 0.5)
                dz = dz_raw / max(rz * radial_mod, 0.5)
                dist2 = dx * dx + dy * dy + dz * dz
                if dist2 <= 1.0:
                    # 外周部はわずかに透け感を持たせて豆腐感を排除
                    if dist2 > 0.72 and float(rng.random()) > density:
                        continue
                    pos = Vec3(x, y, z)
                    leaves.add(pos)
                    if dy <= 0.05 and dist2 >= 0.45:
                        perimeter_bottom.append(pos)

    # 外周下面からの垂れ葉（1..droop_max マス）
    if droop_prob > 0.0 and droop_max > 0:
        for p in perimeter_bottom:
            if float(rng.random()) < droop_prob:
                drop_len = int(rng.integers(1, droop_max + 1))
                for d in range(1, drop_len + 1):
                    leaves.add(Vec3(p.x, p.y - d, p.z))


def _trace_branch(
    start: tuple[float, float, float],
    end: tuple[float, float, float],
    mat: _SpeciesMaterial,
) -> list[tuple[Vec3, BlockState]]:
    """始点から終点へ枝ブロック列をステップ生成し、主軸方向に応じた log axis を設定する。"""
    sx, sy, sz = start
    ex, ey, ez = end
    dx, dy, dz = ex - sx, ey - sy, ez - sz
    steps = max(1, int(math.ceil(max(abs(dx), abs(dy), abs(dz)) * 1.4)))

    adx, ady, adz = abs(dx), abs(dy), abs(dz)
    if adx >= ady and adx >= adz:
        state = mat.log_x
    elif adz >= ady and adz >= adx:
        state = mat.log_z
    else:
        state = mat.log_y

    out: list[tuple[Vec3, BlockState]] = []
    seen: set[Vec3] = set()
    for i in range(1, steps + 1):
        t = i / steps
        p = Vec3(
            int(round(sx + dx * t)),
            int(round(sy + dy * t)),
            int(round(sz + dz * t)),
        )
        if p not in seen:
            seen.add(p)
            out.append((p, state))
    return out


def generate_tree(
    volume: BlockVolume,
    base_pos: Vec3,
    species: TreeSpecies,
    seed: int,
    *,
    ground_height_fn: Callable[[int, int], int] | None = None,
    source_prefix: str | None = None,
    clip_bounds: AABB | None = None,
) -> TreePlacement:
    """指定位置に有機手続き型樹木を1本生成して ``volume`` へ書き込む（独立呼び出し可）。

    ``base_pos`` は幹中心の地表位置 ``(wx, ground_y, wz)`` とし、
    幹は ``base_pos.y + 1`` から上方へ伸び、張り根は ``ground_height_fn`` で取得した
    各座標の斜面地表まで垂直に接地する（浮遊幹ゼロ）。
    """
    if species not in VALID_TREE_SPECIES:
        raise WorldForgeError(f"未対応の樹種です: {species!r}（許可: {VALID_TREE_SPECIES}）")

    mat = _SPECIES_MATERIALS[species]
    rng = np.random.Generator(np.random.PCG64((int(seed) ^ 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF))
    prefix = source_prefix or f"vegetation.tree.{species}.{int(seed) & 0xFFFF}"

    def _ground_y(wx: int, wz: int) -> int:
        if ground_height_fn is None:
            return base_pos.y
        return int(ground_height_fn(wx, wz))

    # 樹種ごとの基本寸法・曲がり・枝分かれ・樹冠パラメータ
    if species == "oak":
        height = int(rng.integers(7, 11))
        lean_mag = float(rng.uniform(0.6, 1.5))
        taper_height = 2
        root_count = int(rng.integers(3, 5))
    elif species == "spruce":
        height = int(rng.integers(10, 15))
        lean_mag = float(rng.uniform(0.2, 0.7))
        taper_height = 2
        root_count = int(rng.integers(3, 5))
    elif species == "birch":
        height = int(rng.integers(8, 12))
        lean_mag = float(rng.uniform(0.7, 1.7))
        taper_height = 1
        root_count = int(rng.integers(2, 4))
    elif species == "pine":
        height = int(rng.integers(10, 15))
        lean_mag = float(rng.uniform(0.8, 1.9))
        taper_height = 2
        root_count = int(rng.integers(3, 5))
    else:  # cedar
        height = int(rng.integers(11, 16))
        lean_mag = float(rng.uniform(0.4, 1.1))
        taper_height = 3
        root_count = 4

    lean_ang = float(rng.uniform(0.0, 2.0 * math.pi))
    lean_dx = math.cos(lean_ang) * lean_mag
    lean_dz = math.sin(lean_ang) * lean_mag
    asym_dir = (math.cos(lean_ang + 0.6), math.sin(lean_ang + 0.6))

    trunk_map: dict[Vec3, BlockState] = {}
    root_map: dict[Vec3, BlockState] = {}
    branch_map: dict[Vec3, BlockState] = {}
    leaves_set: set[Vec3] = set()

    # 1. 幹（base_pos.y + 1 .. base_pos.y + height、緩やかな S 字/弧状の曲がり）
    center_spine: list[tuple[float, float, float]] = []
    base_gy = _ground_y(base_pos.x, base_pos.z)
    for step in range(1, height + 1):
        t = step / float(height)
        curve = t * t * (3.0 - 2.0 * t)
        fx = base_pos.x + lean_dx * curve
        fz = base_pos.z + lean_dz * curve
        fy = float(base_gy + step)
        center_spine.append((fx, fy, fz))
        p = Vec3(int(round(fx)), base_gy + step, int(round(fz)))
        trunk_map[p] = mat.log_y
        # 幹が曲がって横移動した段で斜め途切れしないよう直下に接続ブロックを補う
        if step > 1:
            prev_x, _, prev_z = center_spine[step - 2]
            px_i, pz_i = int(round(prev_x)), int(round(prev_z))
            if (p.x != px_i or p.z != pz_i) and Vec3(p.x, p.y - 1, p.z) not in trunk_map:
                trunk_map[Vec3(px_i, p.y, pz_i)] = mat.wood

    # 2. 斜面接地する張り根＋下部テーパー（すべての張り根を各地表 ground_y まで垂直接地）
    root_angles = sorted(
        (float(rng.uniform(0.0, 2.0 * math.pi)) + i * (2.0 * math.pi / root_count)) % (2.0 * math.pi)
        for i in range(root_count)
    )
    for r_ang in root_angles:
        rdx = math.cos(r_ang)
        rdz = math.sin(r_ang)
        max_reach = 2 if species in ("oak", "cedar") else 1
        for dist in range(1, max_reach + 1):
            rx = base_pos.x + int(round(rdx * dist))
            rz = base_pos.z + int(round(rdz * dist))
            if rx == base_pos.x and rz == base_pos.z:
                continue
            r_gy = _ground_y(rx, rz)
            # 急崖（段差4マス超）には張り根を出さないことで浮遊や極端な柱化を防ぐ
            if base_gy - r_gy > 4 or r_gy - base_gy > 2:
                break
            root_top = max(base_gy + max(1, taper_height - dist + 1), r_gy + 1)
            for y in range(r_gy + 1, root_top + 1):
                rp = Vec3(rx, y, rz)
                if rp not in trunk_map:
                    root_map[rp] = mat.wood

    # 3. 樹種別の枝分かれ＋非対称層状樹冠＋垂れ葉
    top_x, top_y, top_z = center_spine[-1]

    if species == "oak":
        branch_start_idx = max(2, int(height * 0.48))
        n_branches = int(rng.integers(4, 6))
        base_ang = float(rng.uniform(0.0, 2.0 * math.pi))
        for i in range(n_branches):
            b_idx = min(height - 2, branch_start_idx + (i * (height - branch_start_idx)) // n_branches)
            sx, sy, sz = center_spine[b_idx]
            ang = base_ang + i * (2.0 * math.pi / n_branches) + float(rng.uniform(-0.35, 0.35))
            blen = float(rng.uniform(2.4, 3.9))
            b_rise = float(rng.uniform(1.2, 2.4))
            ex = sx + math.cos(ang) * blen
            ey = sy + b_rise
            ez = sz + math.sin(ang) * blen
            for bp, bst in _trace_branch((sx, sy, sz), (ex, ey, ez), mat):
                if bp not in trunk_map:
                    branch_map[bp] = bst
            _add_ellipsoid_cluster(
                leaves_set,
                ex,
                ey + 0.6,
                ez,
                rx=float(rng.uniform(2.1, 2.9)),
                ry=float(rng.uniform(1.4, 2.1)),
                rz=float(rng.uniform(2.1, 2.9)),
                rng=rng,
                asymmetry_dir=asym_dir,
                density=0.86,
                droop_prob=0.28,
                droop_max=2,
            )
        # 樹頂クラウン
        _add_ellipsoid_cluster(
            leaves_set,
            top_x + asym_dir[0] * 0.5,
            top_y + 0.8,
            top_z + asym_dir[1] * 0.5,
            rx=float(rng.uniform(2.5, 3.3)),
            ry=float(rng.uniform(1.7, 2.3)),
            rz=float(rng.uniform(2.4, 3.2)),
            rng=rng,
            asymmetry_dir=asym_dir,
            density=0.88,
            droop_prob=0.22,
            droop_max=2,
        )

    elif species == "spruce":
        # 下から上へ細くなる非対称な輪生層状樹冠＋短い枝
        start_tier = max(2, int(height * 0.25))
        tier_y = start_tier
        tier_num = 0
        while tier_y < height:
            progress = (tier_y - start_tier) / max(float(height - start_tier), 1.0)
            sx, sy, sz = center_spine[tier_y]
            radius = max(1.3, (1.0 - progress * 0.72) * float(rng.uniform(3.1, 3.8)))
            # 各段に2〜3本の短い枝
            if radius >= 2.0:
                b_cnt = 3 if progress < 0.5 else 2
                phase = tier_num * 1.1 + float(rng.uniform(-0.3, 0.3))
                for bi in range(b_cnt):
                    ang = phase + bi * (2.0 * math.pi / b_cnt)
                    ex = sx + math.cos(ang) * (radius * 0.6)
                    ez = sz + math.sin(ang) * (radius * 0.6)
                    for bp, bst in _trace_branch((sx, sy, sz), (ex, sy - 0.3, ez), mat):
                        if bp not in trunk_map:
                            branch_map[bp] = bst
            _add_ellipsoid_cluster(
                leaves_set,
                sx + asym_dir[0] * 0.35 * (1.0 - progress),
                sy,
                sz + asym_dir[1] * 0.35 * (1.0 - progress),
                rx=radius,
                ry=1.15,
                rz=radius * float(rng.uniform(0.88, 1.12)),
                rng=rng,
                asymmetry_dir=asym_dir,
                density=0.84,
                droop_prob=0.35,
                droop_max=1,
            )
            tier_y += 2
            tier_num += 1
        # 尖った樹頂
        tx, ty, tz = int(round(top_x)), int(round(top_y)), int(round(top_z))
        for dy in (1, 2):
            leaves_set.add(Vec3(tx, ty + dy, tz))
        for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            if float(rng.random()) < 0.75:
                leaves_set.add(Vec3(tx + dx, ty + 1, tz + dz))

    elif species == "birch":
        branch_start_idx = max(3, int(height * 0.52))
        n_branches = int(rng.integers(3, 5))
        base_ang = float(rng.uniform(0.0, 2.0 * math.pi))
        for i in range(n_branches):
            b_idx = min(height - 2, branch_start_idx + (i * (height - branch_start_idx)) // n_branches)
            sx, sy, sz = center_spine[b_idx]
            ang = base_ang + i * (2.0 * math.pi / n_branches) + float(rng.uniform(-0.4, 0.4))
            blen = float(rng.uniform(1.8, 2.8))
            ex = sx + math.cos(ang) * blen
            ey = sy + float(rng.uniform(1.4, 2.3))
            ez = sz + math.sin(ang) * blen
            for bp, bst in _trace_branch((sx, sy, sz), (ex, ey, ez), mat):
                if bp not in trunk_map:
                    branch_map[bp] = bst
            _add_ellipsoid_cluster(
                leaves_set,
                ex,
                ey + 0.5,
                ez,
                rx=float(rng.uniform(1.7, 2.4)),
                ry=float(rng.uniform(1.5, 2.1)),
                rz=float(rng.uniform(1.7, 2.4)),
                rng=rng,
                asymmetry_dir=asym_dir,
                density=0.78,
                droop_prob=0.32,
                droop_max=2,
            )
        _add_ellipsoid_cluster(
            leaves_set,
            top_x,
            top_y + 1.0,
            top_z,
            rx=float(rng.uniform(1.9, 2.5)),
            ry=float(rng.uniform(1.8, 2.4)),
            rz=float(rng.uniform(1.9, 2.5)),
            rng=rng,
            asymmetry_dir=asym_dir,
            density=0.80,
            droop_prob=0.25,
            droop_max=2,
        )

    elif species == "pine":
        # 高幹で下枝が少なく、上部で横〜斜めに張る傘状・雲状プレート樹冠
        branch_start_idx = max(4, int(height * 0.58))
        n_branches = int(rng.integers(4, 6))
        base_ang = float(rng.uniform(0.0, 2.0 * math.pi))
        for i in range(n_branches):
            b_idx = min(height - 1, branch_start_idx + (i * (height - branch_start_idx)) // n_branches)
            sx, sy, sz = center_spine[b_idx]
            ang = base_ang + i * (2.0 * math.pi / n_branches) + float(rng.uniform(-0.35, 0.35))
            blen = float(rng.uniform(2.6, 4.2))
            ex = sx + math.cos(ang) * blen
            ey = sy + float(rng.uniform(0.4, 1.5))
            ez = sz + math.sin(ang) * blen
            for bp, bst in _trace_branch((sx, sy, sz), (ex, ey, ez), mat):
                if bp not in trunk_map:
                    branch_map[bp] = bst
            _add_ellipsoid_cluster(
                leaves_set,
                ex,
                ey + 0.5,
                ez,
                rx=float(rng.uniform(2.2, 3.0)),
                ry=float(rng.uniform(1.0, 1.4)),
                rz=float(rng.uniform(2.2, 3.0)),
                rng=rng,
                asymmetry_dir=asym_dir,
                density=0.85,
                droop_prob=0.22,
                droop_max=1,
            )
        _add_ellipsoid_cluster(
            leaves_set,
            top_x + asym_dir[0] * 0.6,
            top_y + 0.7,
            top_z + asym_dir[1] * 0.6,
            rx=float(rng.uniform(2.8, 3.6)),
            ry=float(rng.uniform(1.2, 1.6)),
            rz=float(rng.uniform(2.6, 3.4)),
            rng=rng,
            asymmetry_dir=asym_dir,
            density=0.87,
            droop_prob=0.20,
            droop_max=1,
        )

    else:  # cedar
        # 力強い幹と水平に広がる多段プレート状枝葉＋垂れ葉
        start_tier = max(3, int(height * 0.32))
        tier_indices = list(range(start_tier, height, 3))
        if (height - 1) not in tier_indices:
            tier_indices.append(height - 1)
        for t_i, idx in enumerate(tier_indices):
            progress = (idx - start_tier) / max(float(height - start_tier), 1.0)
            sx, sy, sz = center_spine[idx]
            n_b = 4 if progress < 0.65 else 3
            phase = t_i * 0.9 + float(rng.uniform(-0.25, 0.25))
            spread = max(1.8, (1.0 - progress * 0.55) * float(rng.uniform(3.4, 4.3)))
            for bi in range(n_b):
                ang = phase + bi * (2.0 * math.pi / n_b) + float(rng.uniform(-0.25, 0.25))
                ex = sx + math.cos(ang) * spread
                ey = sy + float(rng.uniform(-0.4, 0.6))
                ez = sz + math.sin(ang) * spread
                for bp, bst in _trace_branch((sx, sy, sz), (ex, ey, ez), mat):
                    if bp not in trunk_map:
                        branch_map[bp] = bst
                _add_ellipsoid_cluster(
                    leaves_set,
                    ex,
                    ey + 0.4,
                    ez,
                    rx=float(rng.uniform(1.8, 2.5)),
                    ry=float(rng.uniform(0.95, 1.35)),
                    rz=float(rng.uniform(1.8, 2.5)),
                    rng=rng,
                    asymmetry_dir=asym_dir,
                    density=0.85,
                    droop_prob=0.35,
                    droop_max=2,
                )
        _add_ellipsoid_cluster(
            leaves_set,
            top_x,
            top_y + 0.8,
            top_z,
            rx=float(rng.uniform(2.2, 2.9)),
            ry=float(rng.uniform(1.1, 1.5)),
            rz=float(rng.uniform(2.2, 2.9)),
            rng=rng,
            asymmetry_dir=asym_dir,
            density=0.88,
            droop_prob=0.25,
            droop_max=1,
        )

    # 4. BlockVolume への書き込み（葉は幹・根・枝・既存固体を上書きしない）
    wood_positions = set(trunk_map.keys()) | set(root_map.keys()) | set(branch_map.keys())
    leaves_set.difference_update(wood_positions)

    def _in_clip(p: Vec3) -> bool:
        return clip_bounds is None or clip_bounds.contains(p)

    placed_trunk: list[Vec3] = []
    placed_roots: list[Vec3] = []
    placed_branches: list[Vec3] = []
    placed_leaves: list[Vec3] = []

    src_trunk = f"{prefix}.trunk"
    src_root = f"{prefix}.root"
    src_branch = f"{prefix}.branch"
    src_leaves = f"{prefix}.leaves"

    for p, st in trunk_map.items():
        if _in_clip(p):
            volume.set(p, st, source_id=src_trunk)
            placed_trunk.append(p)

    for p, st in root_map.items():
        if _in_clip(p):
            volume.set(p, st, source_id=src_root)
            placed_roots.append(p)

    for p, st in branch_map.items():
        if _in_clip(p):
            existing = volume.get(p)
            if existing is None or existing.id.endswith("_leaves") or existing.id == "minecraft:snow":
                volume.set(p, st, source_id=src_branch)
                placed_branches.append(p)

    for p in sorted(leaves_set, key=lambda v: (v.y, v.z, v.x)):
        if not _in_clip(p):
            continue
        if volume.get(p) is None:
            volume.set(p, mat.leaves, source_id=src_leaves)
            placed_leaves.append(p)

    return TreePlacement(
        species=species,
        base_pos=Vec3(base_pos.x, base_gy, base_pos.z),
        seed=seed,
        height=height,
        source_prefix=prefix,
        trunk_cells=tuple(placed_trunk),
        root_cells=tuple(placed_roots),
        branch_cells=tuple(placed_branches),
        leaf_cells=tuple(placed_leaves),
    )


def populate_vegetation(
    field: TerrainField,
    spec: VegetationSpec | None = None,
) -> tuple[TreePlacement, ...]:
    """生成済み ``TerrainField`` へ Poisson-disk 有機手続き型樹木を配置して返す。"""
    vspec = VegetationSpec() if spec is None else spec
    t_spec = field.spec
    ox, oy, oz = t_spec.origin.x, t_spec.origin.y, t_spec.origin.z
    sx, sy, sz = t_spec.size_x, t_spec.size_y, t_spec.size_z

    valid_mask = build_vegetation_mask(field, vspec)
    base_seed = (
        int(vspec.seed)
        if vspec.seed is not None
        else ((int(t_spec.seed) * 0x9E3779B9 + 0x517CC1B7) & 0xFFFFFFFFFFFFFFFF)
    )
    sample_points = poisson_disk_sample_2d(
        sx,
        sz,
        vspec.min_distance,
        base_seed,
        valid_mask=valid_mask,
        max_points=vspec.max_trees,
    )
    if not sample_points:
        return ()

    clip_bounds = AABB(t_spec.origin, Vec3(ox + sx - 1, oy + sy - 1, oz + sz - 1))
    heights = field.heights

    def _ground_height_fn(wx: int, wz: int) -> int:
        lx = max(0, min(sx - 1, wx - ox))
        lz = max(0, min(sz - 1, wz - oz))
        return int(heights[lz, lx])

    rng = np.random.Generator(np.random.PCG64((base_seed ^ 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF))
    placements: list[TreePlacement] = []

    for idx, (lx, lz) in enumerate(sample_points):
        wx = ox + lx
        wz = oz + lz
        wy = int(heights[lz, lx])
        norm_y = (wy - oy) / max(float(sy - 1), 1.0)
        species = _choose_species(rng, vspec, norm_y, t_spec.cold_biome)
        tree_seed = int(rng.integers(0, 1 << 62))
        placement = generate_tree(
            field.volume,
            Vec3(wx, wy, wz),
            species,
            tree_seed,
            ground_height_fn=_ground_height_fn,
            source_prefix=f"vegetation.tree.{species}.{idx}",
            clip_bounds=clip_bounds,
        )
        placements.append(placement)

    return tuple(placements)
