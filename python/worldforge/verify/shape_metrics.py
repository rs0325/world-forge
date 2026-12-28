"""連続幾何とブロックの視覚占有を共通の 16³ 格子で比較する。"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from itertools import product
from os import cpu_count
from time import perf_counter
from typing import TYPE_CHECKING

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.spatial import cKDTree

from worldforge.blockdata.geometry import (
    occupancy_xor_counts,
    pack_occupancy16,
    rasterize_boxes16,
    unpack_occupancy16,
)
from worldforge.verify.contact import ShapeResolver, VisualShapeCache, is_air_state

if TYPE_CHECKING:
    from worldforge.ir.geometry_field import GeometryField, Point
    from worldforge.storage.volume import Volume

_SIDE = 16
_CELL_VOLUME = _SIDE**3
_SIGNIFICANT_VOXELS = _CELL_VOLUME // 16
_TILE_SIDE = 8
_DENSE_CELL_RATIO = 8
_FULL = np.full(64, np.iinfo(np.uint64).max, dtype=np.uint64)
_EMPTY = np.zeros(64, dtype=np.uint64)
_CENTERS = (np.indices((_SIDE,) * 3).reshape(3, -1)[[2, 0, 1]].T + 0.5) / _SIDE
_CELL_RADIUS = math.sqrt(3) * (_SIDE - 1) / (2 * _SIDE)
_QUARTERS = np.indices((4,) * 3).reshape(3, -1)[[2, 0, 1]].T
_QUARTER_CENTERS = (_QUARTERS + 0.5) / 4
_QUARTER_OFFSETS = (_QUARTERS - 1.5) / _SIDE
_QUARTER_RADIUS = math.sqrt(3) * 1.5 / _SIDE
_DIRECTIONS = tuple(
    d for d in product((-1, 0, 1), repeat=3) if next((v for v in d if v), 0) == 1
)
_MACRO_STEP = 4  # サブボクセル単位
_MACRO_SIGMA = 0.5  # ブロック単位
_MACRO_PAD = 8  # 粗格子単位
_DISTANCE_WORKERS = min(12, cpu_count() or 1)

_Cell = tuple[int, int, int]
_Projection = tuple[np.ndarray, np.ndarray, tuple[_Cell, ...]]


@dataclass(frozen=True)
class ShapeMetricsReport:
    """9 指標と計測診断。距離・体積・曲率の単位はブロック・ブロック³・ブロック⁻¹。"""

    volumetric_iou: float
    chamfer_distance: float
    hausdorff_distance: float
    normal_consistency: float
    curvature_error: float
    silhouette_similarity: float
    surface_continuity: float
    symmetry_error: float
    block_efficiency: float
    excess_volume: float
    deficit_volume: float
    target_volume: float
    actual_volume: float
    matched_volume: float
    target_to_actual: float
    actual_to_target: float
    hausdorff_p95: float
    normal_cosine_mean: float
    silhouette_min: float
    silhouette_breakdown: dict[str, float]
    normal_bend_mean: float
    symmetry_transform_count: int
    symmetry_breakdown: dict[str, float]
    placed_blocks: int
    target_cell_count: int
    matched_volume_per_block: float
    redundant_backing_ratio: float
    elapsed_ms: float
    boundary_cell_count: int
    target_surface_point_count: int
    actual_surface_point_count: int

    def to_dict(self) -> dict[str, object]:
        """JSON に変換できる計測結果の辞書を返す。"""
        return asdict(self)


def _target_masks(field: GeometryField) -> dict[_Cell, np.ndarray]:
    lo, hi = np.asarray(tuple(field.bounds.min)), np.asarray(tuple(field.bounds.max))
    cells = np.indices(tuple(hi - lo + 1)).reshape(3, -1).T + lo
    masks = {}
    bound = field.lipschitz_bound
    if bound is not None:
        signed = field.eval_signed(cells + 0.5)
        radius = bound * _CELL_RADIUS
        masks.update((tuple(cell), _FULL) for cell in cells[signed < -radius])
        cells = cells[(signed >= -radius) & (signed < radius)]
    for start in range(0, len(cells), 32):
        batch = cells[start : start + 32]
        if bound is None:
            points = (batch[:, None, :] + _CENTERS).reshape(-1, 3)
            occupied = (field.eval_signed(points) < 0).reshape(-1, _CELL_VOLUME)
        else:
            centers = (batch[:, None, :] + _QUARTER_CENTERS).reshape(-1, 3)
            signed = field.eval_signed(centers)
            radius = bound * _QUARTER_RADIUS
            boundary = (signed >= -radius) & (signed < radius)
            inside = np.repeat((signed < -radius)[:, None], len(_QUARTER_OFFSETS), axis=1)
            points = centers[boundary, None, :] + _QUARTER_OFFSETS
            if len(points):
                inside[boundary] = (field.eval_signed(points.reshape(-1, 3)) < 0).reshape(-1, 64)
            occupied = inside.reshape(-1, 4, 4, 4, 4, 4, 4).transpose(
                0, 1, 4, 2, 5, 3, 6,
            ).reshape(-1, _CELL_VOLUME)
        counts = np.count_nonzero(occupied, axis=1)
        for i in np.flatnonzero(counts):
            masks[tuple(batch[i])] = (
                _FULL if counts[i] == _CELL_VOLUME else pack_occupancy16(occupied[i])
            )
    return masks


def _actual_masks(
    volume: Volume, resolver: ShapeResolver | None,
) -> tuple[dict[_Cell, np.ndarray], int]:
    shapes = VisualShapeCache(resolver)
    state_masks = {}
    masks = {}
    placed = 0
    for pos, state in volume:
        if is_air_state(state):
            continue
        placed += 1
        if state not in state_masks:
            grid = np.zeros((_SIDE,) * 3, dtype=bool)
            rasterize_boxes16(grid, 0, 0, 0, shapes.get(state).vis_boxes16)
            state_masks[state] = pack_occupancy16(grid)
        mask = state_masks[state]
        if mask.any():
            masks[tuple(pos)] = mask
    return masks, placed


def _volume_counts(
    target: dict[_Cell, np.ndarray], actual: dict[_Cell, np.ndarray],
) -> tuple[int, int, int, int, int]:
    cells = sorted(target.keys() | actual.keys())
    if not cells:
        return 0, 0, 0, 0, 0
    t = np.stack([target.get(cell, _EMPTY) for cell in cells])
    a = np.stack([actual.get(cell, _EMPTY) for cell in cells])
    target_counts = occupancy_xor_counts(_EMPTY, t)
    matched_counts = occupancy_xor_counts(_EMPTY, t & a)
    return (
        int(target_counts.sum()),
        int(occupancy_xor_counts(_EMPTY, a).sum()),
        int(matched_counts.sum()),
        int(np.count_nonzero(target_counts >= _SIGNIFICANT_VOXELS)),
        int(np.count_nonzero(matched_counts >= _SIGNIFICANT_VOXELS)),
    )


@dataclass
class _Surface:
    regions: dict[_Cell, tuple[np.ndarray, np.ndarray]]
    points: np.ndarray
    voxels: np.ndarray
    boundary_cells: dict[_Cell, np.ndarray]
    macro_points: np.ndarray
    macro_areas: np.ndarray
    normals: np.ndarray
    curvatures: np.ndarray


def _density(grid: np.ndarray) -> np.ndarray:
    x, y, z = (n // _MACRO_STEP for n in grid.shape)
    groups = grid.reshape(x, _MACRO_STEP, y, _MACRO_STEP, z, _MACRO_STEP)
    density = groups.sum(axis=5, dtype=np.uint8).sum(axis=(1, 3), dtype=np.uint8)
    return density.astype(np.float32) / _MACRO_STEP**3


def _macro_geometry(
    density: np.ndarray, points: np.ndarray, pad: int,
) -> tuple[np.ndarray, np.ndarray]:
    """共通の粗格子でガウス平滑化した占有場から外向き法線と平均曲率を求める。"""
    step = _MACRO_STEP / _SIDE
    density = gaussian_filter(density, _MACRO_SIGMA / step)
    normal = -np.stack(np.gradient(density, step))
    magnitude = np.linalg.norm(normal, axis=0)
    np.divide(normal, magnitude, out=normal, where=magnitude > 0)
    curvature = sum(np.gradient(normal[i], step, axis=i) for i in range(3)) / 2
    coords = points.T / step + (pad - 0.5)
    sampled = np.column_stack([map_coordinates(n, coords, order=1) for n in normal])
    sampled = sampled.astype(np.float64)
    norm = np.linalg.norm(sampled, axis=1, keepdims=True)
    np.divide(sampled, norm, out=sampled, where=norm > 0)
    return sampled, map_coordinates(curvature, coords, order=1)


def _surface_region(
    masks: dict[_Cell, np.ndarray], neighbors: dict[_Cell, np.ndarray],
) -> _Surface:
    positions = np.asarray(list(masks))
    lo, hi = positions.min(axis=0), positions.max(axis=0)
    cell_shape = tuple(hi - lo + 1)
    grid = np.zeros(tuple(n * _SIDE for n in cell_shape), dtype=bool)
    cells = grid.reshape(
        cell_shape[0], _SIDE, cell_shape[1], _SIDE, cell_shape[2], _SIDE,
    ).transpose(0, 2, 4, 1, 3, 5)
    for pos, mask in zip(positions - lo, masks.values(), strict=True):
        cells[tuple(pos)] = True if mask is _FULL else unpack_occupancy16(mask).transpose(2, 0, 1)

    boundary = np.zeros_like(grid)
    point_parts = []
    macro_shape = tuple(n // _MACRO_STEP for n in grid.shape)
    macro_count = math.prod(macro_shape)
    areas = np.zeros(macro_count)
    moments = np.zeros((3, macro_count))
    side_areas = np.zeros((6, macro_count), dtype=np.int32)
    for axis in range(3):
        lines = np.moveaxis(grid, axis, 0)
        shape = list(grid.shape)
        shape[axis] += 1
        transitions = np.empty(shape, dtype=bool)
        planes = np.moveaxis(transitions, axis, 0)
        planes[0], planes[-1] = lines[0], lines[-1]
        other = [i for i in range(3) if i != axis]
        if neighbors:
            for pos in positions:
                for side, sign in enumerate((-1, 1)):
                    if pos[axis] != (lo if side == 0 else hi)[axis]:
                        continue
                    adjacent = pos.copy()
                    adjacent[axis] += sign
                    mask = neighbors.get(tuple(adjacent))
                    if mask is not None:
                        u, v = (int(pos[i] - lo[i]) * _SIDE for i in other)
                        xyz_grid = unpack_occupancy16(mask).transpose(2, 0, 1)
                        face = np.take(xyz_grid, -1 if side == 0 else 0, axis=axis)
                        planes[0 if side == 0 else -1, u:u + _SIDE, v:v + _SIDE] &= ~face
        np.not_equal(lines[:-1], lines[1:], out=planes[1:-1])
        xyz = np.unravel_index(np.flatnonzero(transitions), shape)
        del planes, transitions
        k, u, v = xyz[axis], xyz[other[0]], xyz[other[1]]
        inside = k - (k == len(lines))
        negative = ~lines[inside, u, v]
        inside[negative] -= 1
        negative |= k == len(lines)
        np.moveaxis(boundary, axis, 0)[inside, u, v] = True
        points = np.empty((len(k), 3), dtype=np.float64)
        points[:, axis] = k / _SIDE
        points[:, other[0]] = (u + 0.5) / _SIDE
        points[:, other[1]] = (v + 0.5) / _SIDE
        point_parts.append(points)
        coords = [inside // _MACRO_STEP, u // _MACRO_STEP, v // _MACRO_STEP]
        coords.insert(axis, coords.pop(0))
        ids = np.ravel_multi_index(tuple(coords), macro_shape)
        areas += np.bincount(ids, minlength=macro_count)
        for side, selected in enumerate((~negative, negative)):
            side_areas[axis * 2 + side] = np.bincount(ids[selected], minlength=macro_count)
        for i in range(3):
            moments[i] += np.bincount(ids, weights=points[:, i], minlength=macro_count)
        del xyz, k, u, v, inside, negative, coords, ids, selected

    points = np.concatenate(point_parts)
    del point_parts
    occupied = np.flatnonzero(areas)
    areas = areas[occupied]
    macro_points = moments[:, occupied].T / areas[:, None]
    del moments
    density = _density(grid)
    pad = 3 * (_SIDE // _MACRO_STEP) if neighbors else _MACRO_PAD
    density = np.pad(density, pad)
    if neighbors:
        step = _SIDE // _MACRO_STEP
        # 8 格子分の平滑化と差分・補間に必要な近傍をタイルの外側から補う。
        for pos, mask in neighbors.items():
            offset = (np.asarray(pos) - lo) * step + pad
            density[tuple(slice(i, i + step) for i in offset)] = (
                1.0 if mask is _FULL else _density(unpack_occupancy16(mask).transpose(2, 0, 1))
            )
    normals, curvatures = _macro_geometry(density, macro_points, pad)
    cell_coords = tuple(axis // (_SIDE // _MACRO_STEP) for axis in np.unravel_index(occupied, macro_shape))
    ids = np.ravel_multi_index(cell_coords, cell_shape)
    count = math.prod(cell_shape)
    exposed = np.unique(ids)
    cell_normals = np.empty((count, 6, 3))
    for side, weights in enumerate(side_areas[:, occupied]):
        for axis in range(3):
            cell_normals[:, side, axis] = np.bincount(ids, weights=normals[:, axis] * weights, minlength=count)
    boundary_cells = dict(zip(
        map(tuple, np.column_stack(np.unravel_index(exposed, cell_shape)) + lo),
        cell_normals[exposed], strict=True,
    ))
    voxels = np.column_stack(np.unravel_index(np.flatnonzero(boundary), boundary.shape))
    points += lo
    return _Surface(
        {(0, 0, 0): (lo * _SIDE, grid)}, points, voxels + lo * _SIDE,
        boundary_cells, macro_points + lo, areas, normals, curvatures,
    )


def _surface(masks: dict[_Cell, np.ndarray]) -> _Surface:
    if not masks:
        empty = np.empty((0, 3))
        return _Surface({}, empty, empty.astype(int), {}, empty, np.empty(0), empty, np.empty(0))
    positions = np.asarray(list(masks))
    if math.prod(positions.max(axis=0) - positions.min(axis=0) + 1) <= _DENSE_CELL_RATIO * len(masks):
        return _surface_region(masks, {})

    tiles: dict[_Cell, dict[_Cell, np.ndarray]] = {}
    for pos, mask in masks.items():
        tile = tuple(p // _TILE_SIDE for p in pos)
        tiles.setdefault(tile, {})[pos] = mask
    parts = []
    regions = {}
    boundary_cells = {}
    for tile, local in tiles.items():
        positions = np.asarray(list(local))
        lo, hi = positions.min(axis=0) - 3, positions.max(axis=0) + 3
        neighbors = {}
        for key in product(*(range(a // _TILE_SIDE, b // _TILE_SIDE + 1) for a, b in zip(lo, hi))):
            if key == tile or key not in tiles:
                continue
            for pos, mask in tiles[key].items():
                if all(a <= p <= b for p, a, b in zip(pos, lo, hi, strict=True)):
                    neighbors[pos] = mask
        part = _surface_region(local, neighbors)
        regions[tile] = part.regions[0, 0, 0]
        boundary_cells.update(part.boundary_cells)
        parts.append(part)
    return _Surface(
        regions, np.concatenate([p.points for p in parts]), np.concatenate([p.voxels for p in parts]),
        boundary_cells, np.concatenate([p.macro_points for p in parts]),
        np.concatenate([p.macro_areas for p in parts]), np.concatenate([p.normals for p in parts]),
        np.concatenate([p.curvatures for p in parts]),
    )


def _macro_direction(source: _Surface, dest: _Surface) -> tuple[float, float]:
    tree = cKDTree(dest.macro_points)
    workers = min(4, _DISTANCE_WORKERS)
    distances, indices = tree.query(source.macro_points, k=2, workers=workers)
    nearest = indices[:, 0]
    cosines = np.einsum("ij,ij->i", source.normals, dest.normals[nearest])
    errors = np.abs(source.curvatures - dest.curvatures[nearest])
    ties = np.flatnonzero(np.abs(distances[:, 0] - distances[:, 1]) <= 1e-12)
    if len(ties):
        # 等距離の面はすべて等しく扱い、KD 木の探索順への依存をなくす。
        neighbors = tree.query_ball_point(
            source.macro_points[ties], distances[ties, 0] + 1e-12,
            return_sorted=False, workers=workers,
        )
        lengths = np.fromiter(map(len, neighbors), dtype=int, count=len(ties))
        rows = np.repeat(ties, lengths)
        columns = np.concatenate(neighbors)
        groups = np.repeat(np.arange(len(ties)), lengths)
        cosines[ties] = np.bincount(groups, weights=np.einsum(
            "ij,ij->i", source.normals[rows], dest.normals[columns],
        )) / lengths
        errors[ties] = np.bincount(
            groups, weights=np.abs(source.curvatures[rows] - dest.curvatures[columns]),
        ) / lengths
    return (
        float(np.average(cosines, weights=source.macro_areas)),
        float(np.average(errors, weights=source.macro_areas)),
    )


def _surface_metrics(target: _Surface, actual: _Surface) -> tuple[float, ...]:
    if np.array_equal(target.points, actual.points):
        return 0.0, 0.0, 0.0, 0.0, 1.0, 0.0
    if not len(target.points) or not len(actual.points):
        points = target.points if len(target.points) else actual.points
        distance = float(np.linalg.norm(np.ptp(points, axis=0)))
        return distance, distance, distance, distance, -1.0, 0.0
    t = cKDTree(actual.points, leafsize=24, balanced_tree=False).query(
        target.points, workers=_DISTANCE_WORKERS,
    )[0]
    a = cKDTree(target.points, leafsize=24, balanced_tree=False).query(
        actual.points, workers=_DISTANCE_WORKERS,
    )[0]
    tn, tc = _macro_direction(target, actual)
    an, ac = _macro_direction(actual, target)
    return (
        float(t.mean()), float(a.mean()), float(max(t.max(), a.max())),
        float(np.percentile(np.concatenate((t, a)), 95, overwrite_input=True)),
        float(np.clip((tn + an) / 2, -1, 1)), (tc + ac) / 2,
    )


def _projection(voxels: np.ndarray, direction: _Cell) -> _Projection:
    axes = [i for i, d in enumerate(direction) if d]
    if len(axes) == 1:
        u, v = (voxels[:, i] for i in range(3) if i not in axes)
        offsets = ((0, 0, 0),)
    elif len(axes) == 2:
        a, b = axes
        u = voxels[:, a] * direction[a] - voxels[:, b] * direction[b]
        v = voxels[:, 3 - a - b]
        offsets = ((-1, 0, 0), (0, 0, 0))
    else:
        x, y, z = (coord * sign for coord, sign in zip(voxels.T, direction, strict=True))
        u, v = x - z, y - z
        # 頂点対角から見た立方体の六角形は、等面積の格子三角形 6 枚で被覆できる。
        offsets = ((-1, -1, 0), (-1, -1, 1), (-1, 0, 0), (0, -1, 1), (0, 0, 0), (0, 0, 1))
    return u, v, offsets


def _projection_image(
    u: np.ndarray, v: np.ndarray, offsets: tuple[_Cell, ...],
) -> tuple[np.ndarray, np.ndarray]:
    pu, pv = -min(offset[0] for offset in offsets), -min(offset[1] for offset in offsets)
    u0, v0 = u.min(), v.min()
    centers = np.zeros((u.max() - u0 + 1, v.max() - v0 + 1), dtype=bool)
    centers[u - u0, v - v0] = True
    nu, nv = centers.shape
    image = np.zeros((nu + pu, nv + pv, 2 if pv else 1), dtype=bool)
    for du, dv, triangle in offsets:
        i, j = pu + du, pv + dv
        image[i : i + nu, j : j + nv, triangle] |= centers
    return np.array((u0 - pu, v0 - pv)), image


def _projection_pixels(u: np.ndarray, v: np.ndarray, offsets: tuple[_Cell, ...]) -> np.ndarray:
    centers = np.unique(np.column_stack((u, v)), axis=0)
    pixels = np.concatenate([
        np.column_stack((centers + (du, dv), np.full(len(centers), triangle, dtype=np.int64)))
        for du, dv, triangle in offsets
    ])
    # 連続した座標タプルを比較して、離れた投影の間に空画素を確保しない。
    return np.unique(pixels.view([("u", np.int64), ("v", np.int64), ("t", np.int64)]).ravel())


def _overlap(
    a: np.ndarray, a_origin: np.ndarray, b: np.ndarray, b_origin: np.ndarray,
) -> tuple[tuple[slice, ...], tuple[slice, ...]]:
    lo = np.maximum(a_origin, b_origin)
    hi = np.minimum(a_origin + a.shape[:len(lo)], b_origin + b.shape[:len(lo)])
    hi = np.maximum(hi, lo)
    slices = tuple(
        tuple(slice(int(i), int(j)) for i, j in zip(lo - origin, hi - origin, strict=True))
        for origin in (a_origin, b_origin)
    )
    return slices[0], slices[1]


def _silhouettes(target: _Surface, actual: _Surface) -> dict[str, float]:
    result = {}
    for direction in _DIRECTIONS:
        if not len(target.voxels) or not len(actual.voxels):
            iou = float(len(target.voxels) == len(actual.voxels))
        else:
            t_proj = _projection(target.voxels, direction)
            a_proj = _projection(actual.voxels, direction)
            if all((int(np.ptp(u)) + 2) * (int(np.ptp(v)) + 2) <= 4 * len(u)
                   for u, v, _ in (t_proj, a_proj)):
                t_origin, t = _projection_image(*t_proj)
                a_origin, a = _projection_image(*a_proj)
                ts, as_ = _overlap(t, t_origin, a, a_origin)
                matched = np.count_nonzero(t[ts] & a[as_])
                union = np.count_nonzero(t) + np.count_nonzero(a) - matched
            else:
                t_pixels = _projection_pixels(*t_proj)
                a_pixels = _projection_pixels(*a_proj)
                matched = len(np.intersect1d(t_pixels, a_pixels, assume_unique=True))
                union = len(t_pixels) + len(a_pixels) - matched
            iou = matched / union
        result[",".join(map(str, direction))] = iou
    return result


def _continuity(
    target: _Surface, actual: _Surface,
    t_masks: dict[_Cell, np.ndarray], a_masks: dict[_Cell, np.ndarray],
) -> tuple[float, float]:
    edges = kept = 0
    bends = []
    face_cache = {}
    profile_cache = {}

    def face(mask: np.ndarray, axis: int, side: int) -> np.ndarray:
        key = id(mask), axis, side
        if key not in face_cache:
            face_cache[key] = np.take(unpack_occupancy16(mask), side, axis=(2, 0, 1)[axis])
        return face_cache[key]

    def extruded(mask: np.ndarray, axis: int) -> bool:
        key = id(mask), axis
        if key not in profile_cache:
            grid = np.moveaxis(unpack_occupancy16(mask), (2, 0, 1)[axis], 0)
            profile_cache[key] = bool(np.all(grid == grid[0]))
        return profile_cache[key]

    for axis, offset in enumerate(((1, 0, 0), (0, 1, 0), (0, 0, 1))):
        directions = [i for i in range(6) if i // 2 != axis]
        first, second, steps, straight_profiles = [], [], [], []
        for pos in target.boundary_cells:
            other = tuple(a + b for a, b in zip(pos, offset, strict=True))
            if other not in target.boundary_cells:
                continue
            if not np.any(face(t_masks[pos], axis, -1) & face(t_masks[other], axis, 0)):
                continue
            edges += 1
            if pos not in actual.boundary_cells or other not in actual.boundary_cells:
                continue
            a, b = face(a_masks[pos], axis, -1), face(a_masks[other], axis, 0)
            contact = np.count_nonzero(a & b)
            if contact:
                first.append(actual.boundary_cells[pos])
                second.append(actual.boundary_cells[other])
                steps.append(math.atan2(np.count_nonzero(a ^ b), contact))
                straight_profiles.append(extruded(a_masks[pos], axis) and extruded(a_masks[other], axis))
        kept += len(steps)
        if steps:
            a = np.asarray(first)[:, directions]
            b = np.asarray(second)[:, directions]
            # 押し出し断面が一定なら、側面法線から両端面の影響を除く。
            a[straight_profiles, :, axis] = 0
            b[straight_profiles, :, axis] = 0
            norms = np.linalg.norm(a, axis=2) * np.linalg.norm(b, axis=2)
            dot = np.einsum("ijk,ijk->ij", a, b)
            cross = np.linalg.norm(np.cross(a, b), axis=2)
            valid = norms > 1e-10
            angles = np.where(valid, np.arctan2(cross, dot), 0.0)
            angles = angles.sum(axis=1) / np.maximum(1, valid.sum(axis=1))
            bends.append(np.maximum(np.where(angles < 1e-10, 0.0, angles), steps))
    return kept / edges if edges else 1.0, float(np.concatenate(bends).mean()) if bends else 0.0


def _symmetries(
    field: GeometryField, target: _Surface, actual: _Surface,
    actual_count: int, center: Point | None,
) -> dict[str, float]:
    result = {}
    if center is None:
        center = getattr(field, "_center", None)
    if center is None:
        lo, hi = tuple(field.bounds.min), tuple(field.bounds.max)
        center = (np.asarray(lo) + hi + 1) / 2
        if len(target.voxels):
            center = (target.voxels.min(axis=0) + target.voxels.max(axis=0) + 1) / (2 * _SIDE)
        axis_center = getattr(field, "_axis_center", None)
        if axis_center is not None:
            center[[0, 2]] = axis_center
    pivot = np.asarray(center) * _SIDE
    for name in field.symmetry_transforms:
        if name == "identity":
            continue
        kind, axis = name.split("_")
        axis = "xyz".index(axis)
        order = np.arange(3)
        signs = np.ones(3, dtype=int)
        if kind == "mirror":
            signs[axis] = -1
        elif kind == "rot90":
            u, v = (axis + 1) % 3, (axis + 2) % 3
            order[[u, v]] = [v, u]
            signs[u] = -1
        else:
            raise ValueError(f"未対応の対称変換です: {name}")
        if not actual_count:
            result[name] = 0.0
            continue
        axes = tuple(np.flatnonzero(signs < 0))
        shift = pivot - signs * pivot[order]
        base = np.floor(shift).astype(int)
        fraction = shift - base
        matched = 0.0
        # 格子外の中心でも、平行移動したサブボクセル立方体の交差体積を積算する。
        for delta in product((0, 1), repeat=3):
            weight = float(np.prod(np.where(delta, fraction, 1 - fraction)))
            if weight:
                for origin, source in actual.regions.values():
                    grid = np.flip(source.transpose(tuple(order)), axis=axes)
                    low = np.where(signs > 0, origin[order], -(origin + source.shape)[order])
                    shifted = low + base + delta
                    if len(actual.regions) == 1:
                        candidates = actual.regions.values()
                    else:
                        stride = _SIDE * _TILE_SIDE
                        first, last = shifted // stride, (shifted + grid.shape - 1) // stride
                        keys = product(*(range(a, b + 1) for a, b in zip(first, last, strict=True)))
                        candidates = (actual.regions[key] for key in keys if key in actual.regions)
                    for dest_origin, dest in candidates:
                        a, b = _overlap(dest, dest_origin, grid, shifted)
                        matched += weight * np.count_nonzero(dest[a] & grid[b])
        result[name] = float(np.clip(1 - matched / actual_count, 0, 1))
    return result


def evaluate_shape_fidelity(
    target: GeometryField,
    volume: Volume,
    *,
    shape_resolver: ShapeResolver | None = None,
    symmetry_center: Point | None = None,
) -> ShapeMetricsReport:
    """形状忠実度の 9 指標を計測する。入力は共通のワールド座標を用いる。

    目標は符号が負の 16³ セル内中心で占有を決める。配置数には非空気セルを数え、
    視覚形状は既定のブロック形状リゾルバーで解決する。独自の占有場で対称中心が
    占有範囲の中点と異なる場合は symmetry_center を指定する。

    露出面の全中心を面積等重みで評価し、両方向の平均を等しく扱う。
    hausdorff_p95 は両方向の距離をまとめた 95 パーセンタイル。
    法線と曲率は 1/4 ブロック格子内の面積重心を同じ幅で平滑化した占有場で評価し、
    重心同士の双方向最近傍を面積で重み付けする。法線スコアは
    (1 + 平均 cosine) / 2。曲率誤差は平均曲率の絶対差。
    片側だけ表面が空の場合は、距離に他方の外接箱の対角長、法線スコアに 0、
    対応点が定義できない曲率誤差に 0 を返す。両側が空なら一致とする。
    対称誤差は (1 - 変換後との一致体積 / 出力体積) の宣言変換平均。
    boundary_cell_count は目標の露出面を持つセル数。目標セル数にはセル体積の
    1/16 以上を占有するセルを数える。裏打ち比率は目標との交差体積が同じ閾値を
    下回る非空気セルの割合。
    接続の折れ曲がり量は共通する露出方向の法線差を用いる。接続軸に沿って断面が
    一定なら法線を接続面に投影する。段差では非接触面積と接触面積の比の逆正接も
    考慮する。単位はラジアン。
    """
    start = perf_counter()
    t_masks = _target_masks(target)
    a_masks, placed = _actual_masks(volume, shape_resolver)
    tv, av, matched, target_cells, matched_cells = _volume_counts(t_masks, a_masks)
    union = tv + av - matched
    iou = matched / union if union else 1.0

    t = _surface(t_masks)
    # 占有格子を参照する対称性計測には配置結果の格子だけが必要。
    t.regions.clear()
    a = _surface(a_masks)
    ta, at, hausdorff, p95, cosine, curvature = _surface_metrics(t, a)
    silhouette = _silhouettes(t, a)
    continuity, bend = _continuity(t, a, t_masks, a_masks)
    symmetry = _symmetries(target, t, a, av, symmetry_center)
    return ShapeMetricsReport(
        volumetric_iou=iou,
        chamfer_distance=(ta + at) / 2,
        hausdorff_distance=hausdorff,
        normal_consistency=(1 + cosine) / 2,
        curvature_error=curvature,
        silhouette_similarity=math.fsum(silhouette.values()) / len(silhouette),
        surface_continuity=continuity,
        symmetry_error=math.fsum(symmetry.values()) / max(1, len(symmetry)),
        block_efficiency=iou * min(1, max(1, target_cells) / max(1, placed)),
        excess_volume=(av - matched) / _CELL_VOLUME,
        deficit_volume=(tv - matched) / _CELL_VOLUME,
        target_volume=tv / _CELL_VOLUME,
        actual_volume=av / _CELL_VOLUME,
        matched_volume=matched / _CELL_VOLUME,
        target_to_actual=ta,
        actual_to_target=at,
        hausdorff_p95=p95,
        normal_cosine_mean=cosine,
        silhouette_min=min(silhouette.values()),
        silhouette_breakdown=silhouette,
        normal_bend_mean=bend,
        symmetry_transform_count=len(symmetry),
        symmetry_breakdown=symmetry,
        placed_blocks=placed,
        target_cell_count=target_cells,
        matched_volume_per_block=matched / (_CELL_VOLUME * max(1, placed)),
        redundant_backing_ratio=(placed - matched_cells) / max(1, placed),
        elapsed_ms=(perf_counter() - start) * 1000,
        boundary_cell_count=len(t.boundary_cells),
        target_surface_point_count=len(t.points),
        actual_surface_point_count=len(a.points),
    )
