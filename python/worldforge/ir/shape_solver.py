"""連続占有場を BlockState の視覚形状で近似する。"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from functools import cache, lru_cache
from itertools import islice, product
from math import floor, fsum, sqrt
from typing import Literal

import numpy as np
from scipy.ndimage import gaussian_filter, label

from worldforge.blockdata.geometry import (
    occupancy_xor_counts,
    pack_occupancy16,
    rasterize_boxes16,
    unpack_occupancy16,
)
from worldforge.blockdata.index import BlockIndex, default_block_index
from worldforge.blockdata.store import load_full_visual_shapes
from worldforge.contracts.types import FACE_INDEX, OPPOSITE_FACE, BlockPhysicalShape
from worldforge.ir.auto_state import AutoStateLinker, _auto_kind, _is_air
from worldforge.ir.constraints import PlacementConstraints, _has_support
from worldforge.ir.geometry_field import GeometryField, LoftField, _CELL_CENTERS, sample_cell_occupancy_mask
from worldforge.ir.schema import ClearanceReservation
from worldforge.model.block import BlockState
from worldforge.model.errors import WorldForgeError
from worldforge.model.transform import DIRECTIONS, HORIZONTAL, Transform
from worldforge.model.vec import AABB, Vec3
from worldforge.storage.volume import BlockVolume, CellAttributes, RegionVolume, Volume
from worldforge.verify.connectivity import analyze_connectivity
from worldforge.verify.contact import VisualShapeCache, analyze_contacts, is_valid_structural_contact
from worldforge.verify.pinhole import (
    _EDGE_AXIS_PAIRS,
    _intentional_openings,
    _is_air_cell,
    _segment_air_spaces,
    _verify_partial_block_subvoxel,
    _verify_unbacked_seam_subvoxel,
    detect_envelope_pinholes,
)

AIR = BlockState.of("air")
_EMPTY = np.zeros(64, dtype=np.uint64)
_FULL = np.full(64, np.iinfo(np.uint64).max, dtype=np.uint64)
_AIR_KEY = _EMPTY.tobytes()
_FULL_KEY = _FULL.tobytes()
_CORNER_STAIRS = ("outer_left", "outer_right", "inner_left", "inner_right")
_ATTRIBUTES = CellAttributes(element="basic_shape")
_PASSES = 8
_COORDINATE_PASSES = 3
_PAIR_PASSES = 2
_CONNECTION_KINDS = frozenset({"stairs", "fence", "pane", "wall", "fence_gate"})
_HORIZONTAL_STEPS = (Vec3(0, 0, 0), *(DIRECTIONS[face] for face in HORIZONTAL))
# 塀は上段の水平接続も参照し、各水平接続は隣の階段の解決済み状態を読む。
_CONNECTION_OFFSETS = frozenset(
    a + b + vertical for a in _HORIZONTAL_STEPS for b in _HORIZONTAL_STEPS
    for vertical in (Vec3(0, 0, 0), DIRECTIONS["down"])
)
_CONNECTION_READERS = tuple(sorted(_CONNECTION_OFFSETS, key=tuple))
_REPAIR_NEIGHBORS = _CONNECTION_OFFSETS | {offset * -1 for offset in _CONNECTION_OFFSETS} | set(DIRECTIONS.values())
_STATE_AXES = {
    "slab": ("type",),
    "stairs": ("facing", "half", "shape"),
    "trapdoor": ("facing", "half", "open"),
    "fence_gate": ("facing", "open"),
}
_FAMILY_SHAPES = frozenset({"full", "slab", "stairs", "trapdoor"})
_WINDOW_CUTOUT_ROLES = frozenset({"window", "glazing", "shutter", "grille", "lattice", "screen", "louver"})
_FULL_FACE = (1 << 256) - 1
_SUBCELLS = np.arange(4096).reshape(16, 16, 16)
_COARSE = _SUBCELLS[np.ix_((1, 5, 10, 14), (1, 5, 10, 14), (1, 5, 10, 14))].ravel()
_MEDIUM_AXES = (1, 2, 5, 6, 9, 10, 13, 14)
_MEDIUM = _SUBCELLS[np.ix_(_MEDIUM_AXES, _MEDIUM_AXES, _MEDIUM_AXES)].ravel()
_FACE_SLICES = {
    "up": (15, slice(None), slice(None)), "down": (0, slice(None), slice(None)),
    "south": (slice(None), 15, slice(None)), "north": (slice(None), 0, slice(None)),
    "east": (slice(None), slice(None), 15), "west": (slice(None), slice(None), 0),
}
_FACES = tuple(sorted(FACE_INDEX, key=FACE_INDEX.__getitem__))
_STEPS = tuple(DIRECTIONS[face] for face in _FACES)
_DOWN, _UP = FACE_INDEX["down"], FACE_INDEX["up"]
_HALO = tuple((Vec3(x, y, z), (slice(4 + 4*y, 8 + 4*y), slice(4 + 4*z, 8 + 4*z),
                              slice(4 + 4*x, 8 + 4*x)))
              for x, y, z in product(range(-1, 2), repeat=3))
_CENTER = (slice(4, 8),) * 3
_AXES = (0, 1, 2)  # Y、Z、X
_INV_ALL = 0b111
_LOOKAHEAD_KINDS = ("wall", "pane", "fence", "stairs")
_TOP_K = 8
# 半セルの近似幅に、4³ の距離標本の半ピッチを加えた突出の上限。
_MAX_OUTWARD_DISTANCE = 0.5 + 0.125

QualityProfile = Literal["precision", "balanced", "smoothness"]


def _trapdoor_backing_face(state: BlockState) -> str:
    if state.get("open") == "true":
        return OPPOSITE_FACE[state.get("facing") or "north"]
    return "up" if state.get("half") == "top" else "down"


def _automatic_powered(block_id: str, opened: str) -> str:
    return opened if block_id == "minecraft:iron_trapdoor" else "false"


@dataclass(frozen=True, slots=True)
class SolverRules:
    """造形用途に応じて個別に無効化できる自動建築ルール。

    preserve_invariant_axes: まっすぐな壁や同じ断面の屋根に余計な段差を作らない。
    require_cutout_trapdoor_backing: 隙間のあるトラップドアの裏に基礎を確保する。
    """

    preserve_invariant_axes: bool = True
    require_cutout_trapdoor_backing: bool = True


@dataclass(frozen=True, slots=True)
class SolverWeights:
    iou_loss: float
    distance: float
    normal: float
    curvature: float
    continuity: float
    thickness: float


_WEIGHTS = {
    "precision": SolverWeights(0.005, 6, 1, 0.25, 1, 0.75),
    "balanced": SolverWeights(0.020, 3, 2, 0.5, 2, 1.5),
    "smoothness": SolverWeights(0.050, 2, 3, 1, 3, 2),
}


class _AirConnectivity:
    """16³ のセル内空気成分を節点とし、共有面の画素一致を辺とする 6 近傍 BFS。"""

    def __init__(self, masks: _VisualMasks) -> None:
        self.masks = masks
        self.labels: dict[bytes, np.ndarray] = {}
        self.links: dict[tuple[bytes, int, str, bytes], tuple[int, ...]] = {}

    def components(self, key: bytes) -> np.ndarray:
        if key not in self.labels:
            self.labels[key] = label(~unpack_occupancy16(self.masks.masks[key]))[0]
        return self.labels[key]

    def face(self, key: bytes, face: str) -> np.ndarray:
        return self.components(key)[_FACE_SLICES[face]]

    def across(self, key: bytes, region: int, face: str, other: bytes) -> tuple[int, ...]:
        edge = key, region, face, other
        if edge not in self.links:
            reached = np.unique(self.face(other, OPPOSITE_FACE[face])[self.face(key, face) == region])
            self.links[edge] = tuple(int(value) for value in reached if value)
        return self.links[edge]

    def leak_path(
        self, bounds: AABB, seeds: Collection[Vec3], keys: Mapping[Vec3, bytes],
    ) -> list[tuple[Vec3, int, str | None]]:
        # 経路は無向なので保護空洞から探索する。境界外への到達が外気との連結を証明する。
        queue = deque((pos, 1) for pos in sorted(seeds, key=tuple))
        previous = dict.fromkeys(queue)
        while queue:
            node = queue.popleft()
            pos, region = node
            key = keys.get(pos, _AIR_KEY)
            for face, step in DIRECTIONS.items():
                other = pos + step
                if not bounds.contains(other) and self.across(key, region, face, _AIR_KEY):
                    path = [(other, 1, None), (pos, region, face)]
                    while (parent := previous[node]) is not None:
                        node, parent_face = parent
                        path.append((*node, parent_face))
                    path.reverse()
                    return path
                for adjacent in self.across(key, region, face, keys.get(other, _AIR_KEY)):
                    next_node = other, adjacent
                    if next_node not in previous:
                        previous[next_node] = node, face
                        queue.append(next_node)
        return []


def _is_protected_block(state: BlockState | None) -> bool:
    from worldforge.bridge.diff import is_block_entity

    # Java 版 26.2 以降のベッドも、既存の家具として配置を保護する。
    return state is not None and (state.id.endswith("_bed") or is_block_entity(state))


@dataclass(frozen=True, slots=True)
class ShapeSolveResult:
    """操作別の座標、階段ロック、各巡の検証後に残った近傍更新の実績。"""

    maintained_cells: tuple[Vec3, ...]
    replaced_cells: tuple[Vec3, ...]
    added_cells: tuple[Vec3, ...]
    carved_cells: tuple[Vec3, ...]
    locked_stair_positions: frozenset[Vec3]
    orbit_updates: int = 0
    pair_updates: int = 0
    neighborhood_pass_limit_reached: bool = False
    neighborhood_energy_delta: float = 0.0

    @property
    def placed_cells(self) -> tuple[Vec3, ...]:
        return self.maintained_cells + self.replaced_cells + self.added_cells


class _VisualMasks:
    def __init__(self, index: BlockIndex) -> None:
        self.index = index
        self.store = load_full_visual_shapes(index.version)
        self.by_id: dict[int, bytes] = {}
        self.by_state: dict[BlockState, bytes] = {}
        self.masks = {_AIR_KEY: _EMPTY}
        self.volumes = {_AIR_KEY: 0}
        self.faces: dict[bytes, tuple[int, ...]] = {}
        self.symmetries: dict[bytes, tuple[bytes, ...]] = {}
        self._invariants = {_AIR_KEY: _INV_ALL, _FULL_KEY: _INV_ALL}

    def invariant_axes(self, key: bytes) -> int:
        if key not in self._invariants:
            self._invariants[key] = _invariant_axes(self.masks[key])
        return self._invariants[key]

    def key(self, state: BlockState) -> bytes:
        if _is_air(state):
            return _AIR_KEY
        if state in self.by_state:
            return self.by_state[state]
        shape_id = self.store.resolve_shape_id(state) if self.store is not None else None
        if shape_id is not None:
            assert self.store is not None
            if shape_id not in self.by_id:
                mask = self.store.mask_index.masks[shape_id]
                self.by_id[shape_id] = mask.tobytes()
                key = self.by_id[shape_id]
                self.masks[key] = mask
                self.volumes[key] = int(self.store.mask_index.counts[shape_id])
                self.faces[key] = _visual_boundaries(mask, self.store.mask_index.faces[shape_id])
            key = self.by_id[shape_id]
        else:
            grid = np.zeros((16, 16, 16), dtype=np.bool_)
            shape = self.index.visual_shape(state)
            rasterize_boxes16(grid, 0, 0, 0, shape.vis_boxes16)
            mask = pack_occupancy16(grid)
            key = mask.tobytes()
            if key not in self.masks:
                self.masks[key] = mask
                self.volumes[key] = int(np.count_nonzero(grid))
                self.faces[key] = _visual_boundaries(mask, shape.vis_face16)
        self.by_state[state] = key
        return key

    def views(self, key: bytes) -> tuple[bytes, ...]:
        if key not in self.symmetries:
            self.symmetries[key] = _symmetry_views(self.masks[key])
        return self.symmetries[key]


def _symmetry_views(mask: np.ndarray) -> tuple[bytes, ...]:
    grid = unpack_occupancy16(mask)
    return tuple(
        pack_occupancy16(np.rot90(reflected, turn, axes=(1, 2))).tobytes()
        for vertical in (grid, grid[::-1, :, :])
        for reflected in (vertical, vertical[:, :, ::-1])
        for turn in range(4)
    )


def _symmetry_generators(field: GeometryField) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    bounds = field.bounds
    lo, hi = field.extent if field.extent is not None else (tuple(bounds.min), np.asarray(tuple(bounds.max)) + 1)
    center = (np.asarray(lo) + hi - 1) / 2
    for name in field.symmetry_transforms:
        if name == "identity":
            continue
        kind, axis = name.split("_")
        a = "xyz".index(axis)
        matrix = np.eye(3, dtype=int)
        if kind == "mirror":
            matrix[a, a] = -1
        elif kind == "rot90":
            u, v = (a + 1) % 3, (a + 2) % 3
            matrix[u, u] = matrix[v, v] = 0
            matrix[u, v], matrix[v, u] = -1, 1
        else:
            continue
        yield matrix, center - matrix @ center


def _repair_symmetry_group(field: GeometryField) -> tuple[Transform, ...]:
    identity = Transform.identity()
    generators = []
    for matrix, offset in _symmetry_generators(field):
        if np.allclose(offset, np.rint(offset), rtol=0, atol=1e-9):
            generators.append(Transform(tuple(map(tuple, matrix.tolist())), Vec3(*map(round, offset))))
    group = [identity]
    seen = {identity}
    for step in group:
        for generator in generators:
            transformed = step.then(generator)
            if transformed not in seen:
                seen.add(transformed)
                group.append(transformed)
    return tuple(group)


def _transform_mask(mask: np.ndarray, transform: Transform) -> bytes:
    axes = (1, 2, 0)
    rows = tuple(transform.rows[axis] for axis in axes)
    order = tuple(axes.index(next(i for i, value in enumerate(row) if value)) for row in rows)
    flipped = tuple(i for i, row in enumerate(rows) if -1 in row)
    return pack_occupancy16(np.flip(unpack_occupancy16(mask).transpose(order), axis=flipped)).tobytes()


def _invariant_axes(mask: np.ndarray) -> int:
    if mask is _EMPTY or mask is _FULL:
        return _INV_ALL
    grid = unpack_occupancy16(mask)
    result = 0
    for axis in _AXES:
        planes = np.moveaxis(grid, axis, 0)
        if np.array_equal(planes[1:], planes[:-1]):
            result |= 1 << axis
    return result


class _Target:
    def __init__(self, mask: np.ndarray, count: int | None = None, distance: np.ndarray | None = None,
                 smooth: bool = False) -> None:
        self.mask = mask
        self.count = int(occupancy_xor_counts(_EMPTY, mask[None, :])[0]) if count is None else count
        self.invariant_axes = _INV_ALL if self.count in (0, 4096) else _invariant_axes(mask)
        self.distance = distance
        self.smooth = smooth
        self.errors: dict[bytes, int] = {}
        self.frames: tuple[int, ...] = ()
        self.ranks: dict[bytes, tuple[int, tuple[int, ...]]] = {}
        self.symmetry_costs: dict[bytes, int] = {}

    def best(
        self, candidates: dict[bytes, BlockState], masks: _VisualMasks,
        rotation_penalty: Callable[[bytes], int] | None = None,
        *,
        prefer_symmetry: bool = False,
        prefer_coverage: bool = False,
    ) -> BlockState:
        missing = candidates.keys() - self.errors.keys()
        if missing:
            keys = tuple(missing)
            errors = occupancy_xor_counts(self.mask, np.stack([masks.masks[key] for key in keys]))
            self.errors.update(zip(keys, map(int, errors), strict=True))
        if prefer_symmetry:
            self._find_frames()
            for key in candidates.keys() - self.symmetry_costs.keys():
                views = masks.views(key)
                first = int.from_bytes(views[self.frames[0]])
                self.symmetry_costs[key] = max(
                    (first ^ int.from_bytes(views[frame])).bit_count() for frame in self.frames
                ) // 2
        costs = {key: self.errors[key] + (self.symmetry_costs.get(key, 0) if prefer_symmetry else 0)
                 + (rotation_penalty(key) if rotation_penalty else 0) for key in candidates}
        minimum = min(costs.values())
        tied = [key for key in candidates if costs[key] == minimum]
        if len(tied) == 1:
            return candidates[tied[0]]
        self._find_frames()

        selected = min(tied, key=lambda key: (
            *self.frame_rank(key, masks),
            candidates[key].get("half") == "top" or candidates[key].get("type") == "top",
            candidates[key].to_string(),
        ))
        # 欠損と突出の合計が同じなら、全占有の方が目標と重なる体積は大きい。
        if (prefer_coverage and selected == _AIR_KEY and _FULL_KEY in tied
                and self.errors[_AIR_KEY] == self.errors[_FULL_KEY]):
            selected = _FULL_KEY
        return candidates[selected]

    def frame_rank(self, key: bytes, masks: _VisualMasks) -> tuple[int, tuple[int, ...]]:
        if key not in self.ranks:
            self._find_frames()
            views = masks.views(key)
            orbit = {views[i] for i in self.frames}
            profiles = []
            for view in orbit:
                grid = unpack_occupancy16(np.frombuffer(view, dtype=np.uint64))
                profiles.append(tuple(int(n) for axis in _AXES
                                      for n in np.moveaxis(grid, axis, 0).sum(axis=(1, 2))))
            self.ranks[key] = len(orbit), min(profiles)
        return self.ranks[key]

    def _find_frames(self) -> None:
        if not self.frames:
            views = _symmetry_views(self.mask)
            canonical = min(views)
            self.frames = tuple(i for i, view in enumerate(views) if view == canonical)


def _sample_target(field: GeometryField, pos: Vec3, *, probe: bool) -> _Target:
    points = _CELL_CENTERS + tuple(pos)
    if probe:
        values = np.empty(4096)
        sampled = np.zeros(4096, dtype=bool)
        for level in (_COARSE, _MEDIUM):
            pending = level[~sampled[level]]
            values[pending] = field.eval_signed(points[pending])
            sampled[pending] = True
            signs = values[level] < 0
            if signs.any() and not signs.all():
                break
        values[~sampled] = field.eval_signed(points[~sampled])
    else:
        values = field.eval_signed(points)
    grid = values.reshape(16, 16, 16)
    occupied = grid < 0
    count = int(np.count_nonzero(occupied))
    if count in (0, 4096):
        return _Target(_FULL if count else _EMPTY, count)
    gradient = np.stack(np.gradient(grid, 1 / 16))
    magnitude = np.maximum(np.linalg.norm(gradient, axis=0), 1e-8)
    distance = np.minimum(np.abs(grid) / magnitude, 1)
    near = distance <= 1 / 8
    directions = gradient[:, near] / magnitude[near]
    # 符号場の法線が急に切り替わる稜線・端面では曲率を評価しない。
    smooth = False
    if directions.size:
        axis = directions.mean(axis=1)
        strength = np.linalg.norm(axis)
        smooth = bool(strength >= 0.92 and (axis @ directions).min() >= 0.8 * strength)
    return _Target(pack_occupancy16(occupied), count, _macro_mean(distance).ravel(), smooth)


def _targets(
    field: GeometryField, cells: Iterator[tuple[Vec3, BlockState]],
) -> Iterator[tuple[Vec3, BlockState, _Target]]:
    bound = field.lipschitz_bound
    uniform = (_Target(_EMPTY, 0), _Target(_FULL, 4096))
    while batch := list(islice(cells, 4096)):
        if bound is None:
            interior = exterior = np.zeros(len(batch), dtype=np.bool_)
        else:
            centers = np.array([tuple(pos) for pos, _ in batch], dtype=np.float64) + 0.5
            values = field.eval_signed(centers)
            threshold = bound * sqrt(3) / 2
            interior, exterior = values < -threshold, values > threshold
        for (pos, old), inside, outside in zip(batch, interior, exterior, strict=True):
            if inside or outside:
                target = uniform[int(inside)]
            else:
                target = _sample_target(field, pos, probe=bound is None)
                if target.count in (0, 4096):
                    target = uniform[int(target.count == 4096)]
            if target.mask is not _EMPTY or old != AIR:
                yield pos, old, target


def _thin_layer(column: Sequence[Vec3], targets: Mapping[Vec3, _Target]) -> tuple[float, bool, float] | None:
    bottom = column[0].y
    if len(column) > 3 or column[-1].y - bottom != len(column) - 1:
        return None
    if any(targets[pos].count == 4096 for pos in column):
        return None
    grid = np.concatenate([unpack_occupancy16(targets[pos].mask) for pos in column])
    thickness = grid.sum(axis=0)
    # 各鉛直線が一続きで、厚みがほぼ一定の板だけを対象にする。
    mean_thickness = float(thickness.mean() / 16)
    if not 0.20 <= mean_thickness <= 0.85 or thickness.min() < 3 or np.ptp(thickness) > 2:
        return None
    first = grid.argmax(axis=0)
    last = len(grid) - 1 - grid[::-1].argmax(axis=0)
    if np.any(last - first + 1 != thickness):
        return None
    middle = (first + last + 1) / 32
    center = float(np.average(middle, weights=thickness))
    slopes = (middle[-1, :].mean() - middle[0, :].mean(), middle[:, -1].mean() - middle[:, 0].mean())
    if np.hypot(*slopes) > (15 / 16) * sqrt(1 / 0.78**2 - 1):
        return None
    coordinates = (np.arange(16) - 7.5) / 15
    plane = middle.mean() + slopes[0] * coordinates[:, None] + slopes[1] * coordinates
    if np.max(np.abs(middle - plane)) > 3 / 32:
        return None
    return bottom + center, bool(np.ptp(middle) == 0), mean_thickness


def _macro_mean(grid: np.ndarray) -> np.ndarray:
    return grid.reshape(4, 4, 4, 4, 4, 4).mean(axis=(1, 3, 5), dtype=np.float32)


def _face_bits(grid: np.ndarray) -> tuple[int, ...]:
    return tuple(int.from_bytes(np.packbits(grid[_FACE_SLICES[face]], bitorder="little"), "little")
                 for face in _FACES)


def _visual_boundaries(mask: np.ndarray, stored: np.ndarray) -> tuple[int, ...]:
    visual = tuple(int.from_bytes(row.astype("<u8", copy=False).tobytes(), "little") for row in stored)
    occupied = _face_bits(unpack_occupancy16(mask))
    # 小数座標の箱は端面に届かなくても、占有格子では端のボクセルに入る。
    return visual if visual == occupied else occupied


def _internal_areas(grid: np.ndarray) -> tuple[int, ...]:
    areas = []
    for axis in _AXES:
        lines = np.moveaxis(grid, axis, 0)
        before, after = lines[:-1], lines[1:]
        areas.extend((int(np.count_nonzero(~before & after)), int(np.count_nonzero(before & ~after))))
    return tuple(areas)


class _FaceTable:
    def __init__(self, masks: _VisualMasks) -> None:
        self.masks = masks
        self.rows: dict[bytes, int] = {}
        self.boundaries: list[tuple[int, ...]] = []
        self.internal: list[tuple[int, ...]] = []
        self.exposed = np.empty((6, 0, 0), dtype=np.uint16)
        self.xor = np.empty((3, 0, 0), dtype=np.uint16)

    def include(self, keys: Collection[bytes]) -> None:
        start = len(self.rows)
        for key in dict.fromkeys(keys):
            if key in self.rows:
                continue
            self.rows[key] = len(self.rows)
            grid = unpack_occupancy16(self.masks.masks[key])
            self.boundaries.append(self.masks.faces.get(key, (0,) * 6))
            self.internal.append(_internal_areas(grid))
        size = len(self.rows)
        if size == start:
            return
        exposed = np.empty((6, size, size), dtype=np.uint16)
        xor = np.empty((3, size, size), dtype=np.uint16)
        exposed[:, :start, :start] = self.exposed
        xor[:, :start, :start] = self.xor
        for i in range(start, size):
            for j in range(size):
                a, b = self.boundaries[i], self.boundaries[j]
                for face in range(6):
                    exposed[face, i, j] = (a[face] & ~b[face ^ 1]).bit_count()
                    exposed[face, j, i] = (b[face] & ~a[face ^ 1]).bit_count()
                for axis in _AXES:
                    negative, positive = 2 * axis, 2 * axis + 1
                    xor[axis, i, j] = (a[positive] ^ b[negative]).bit_count()
                    xor[axis, j, i] = (b[positive] ^ a[negative]).bit_count()
        self.exposed, self.xor = exposed, xor

    def areas(self, row: int, neighbors: Sequence[int]) -> np.ndarray:
        return self.exposed[np.arange(6), row, neighbors].astype(np.float64) + self.internal[row]


@dataclass(frozen=True, slots=True)
class _Features:
    normal: np.ndarray
    coherence: float
    curvature: float | None


def _features(pos: Vec3, density_at: Callable[[Vec3], np.ndarray], smooth: bool) -> _Features:
    density = np.empty((12, 12, 12), dtype=np.float32)
    for offset, region in _HALO:
        density[region] = density_at(pos + offset)
    smoothed = gaussian_filter(density, 2, mode="nearest")
    gradient = -np.stack(np.gradient(smoothed, 0.25))
    local = gradient[(slice(None), *_CENTER)].reshape(3, 64)
    mean = local.mean(axis=1)
    strength = np.linalg.norm(mean)
    coherence = float(strength / max(np.linalg.norm(local, axis=0).mean(), 1e-8))
    if coherence < 0.5:
        # 表裏が打ち消し合う場合は符号に依存しない主方向を使う。
        _, axes = np.linalg.eigh(local @ local.T)
        return _Features(axes[:, -1] if np.any(local) else mean, coherence, None)
    curvature = None
    if smooth:
        unit = gradient / np.maximum(np.linalg.norm(gradient, axis=0), 1e-8)
        curvature = float(sum(np.gradient(unit[axis], 0.25, axis=axis)[_CENTER].mean()
                              for axis in _AXES) / 2)
    return _Features(mean / strength, coherence, curvature)


def _thickness_rays(normal: np.ndarray) -> tuple[tuple[np.ndarray, ...], np.ndarray, float]:
    axis = int(np.argmax(np.abs(normal)))
    transverse = tuple(i for i in _AXES if i != axis)
    slope = normal / normal[axis]
    depth = np.arange(16)[:, None]
    origins = np.indices((32, 32)).reshape(2, -1) - 8
    points = [depth] * 3
    for i, origin in zip(transverse, origins, strict=True):
        points[i] = origin + np.rint((depth - 7.5) * slope[i]).astype(int)
    valid = ((0 <= points[0]) & (points[0] < 16) & (0 <= points[1]) & (points[1] < 16)
             & (0 <= points[2]) & (points[2] < 16))
    return tuple(np.clip(p, 0, 15) for p in points), valid, 1 / (16 * abs(normal[axis]))


def _thickness(grid: np.ndarray, rays: tuple[tuple[np.ndarray, ...], np.ndarray, float]) -> float:
    points, valid, step = rays
    occupied = grid[points] & valid
    depths = np.arange(1, 17)[:, None]
    last_empty = np.maximum.accumulate(np.where(occupied, 0, depths), axis=0)
    longest = np.where(occupied, depths - last_empty, 0).max(axis=0)
    return float(longest.sum() * step / max(1, np.count_nonzero(longest)))


def _volume_errors(target: _Target, keys: Sequence[bytes], masks: _VisualMasks) -> tuple[np.ndarray, np.ndarray]:
    candidates = np.stack([masks.masks[key] for key in keys])
    xor = occupancy_xor_counts(target.mask, candidates).astype(np.int32)
    size = np.array([masks.volumes[key] for key in keys])
    deficit = (xor + target.count - size) // 2
    return deficit, xor - deficit


def _distant_mask(target: _Target) -> np.ndarray:
    if target.distance is None:
        return ~target.mask if target.count == 0 else _EMPTY
    far = target.distance.reshape(4, 4, 4) >= _MAX_OUTWARD_DISTANCE
    return pack_occupancy16(far.repeat(4, 0).repeat(4, 1).repeat(4, 2)) & ~target.mask


def _top_candidates(
    candidates: Mapping[BlockState, bytes], target: _Target, masks: _VisualMasks,
    original: BlockState | None, current: BlockState, virtual: Mapping[BlockState, bytes],
    actual_allows: Callable[[BlockState, bytes], bool],
) -> tuple[BlockState, ...]:
    actual = {state: key for state, key in candidates.items() if actual_allows(state, key)}
    keys = tuple(dict.fromkeys(actual.values()))
    missing, excess = _volume_errors(target, keys, masks)
    counts = dict(zip(keys, zip(missing, excess, strict=True), strict=True))

    def rank(key: bytes) -> tuple[int, int]:
        miss, extra = counts[key]
        return 100 * miss + 115 * extra, miss + extra

    labels = {}
    for state, key in actual.items():
        name = state.to_string()
        labels[key] = min(labels.get(key, name), name)
    ranked = sorted(keys, key=lambda key: (*rank(key), labels[key]))
    selected = set(ranked[:_TOP_K]) | {_AIR_KEY, _FULL_KEY}
    kept = {original, current}
    for kind in _LOOKAHEAD_KINDS:
        states = [state for state in virtual if _auto_kind(state) == kind]
        if states:
            missing, excess = _volume_errors(target, [virtual[state] for state in states], masks)
            scores = 100 * missing + 115 * excess
            minimum = scores.min()
            kept.update(state for state, score in zip(states, scores, strict=True) if score == minimum)
    return tuple(state for state in candidates if actual.get(state) in selected or state in kept)


def _quality_scores(
    target: _Target, features: _Features, keys: Sequence[bytes], neighbor_keys: Sequence[bytes],
    neighbor_targets: Sequence[_Target | None], faces: _FaceTable, weights: SolverWeights,
    neighbor_normals: Sequence[np.ndarray | tuple[float, ...] | None],
) -> np.ndarray:
    faces.include((*keys, *neighbor_keys))
    neighbors = tuple(faces.rows[key] for key in neighbor_keys)
    grid = unpack_occupancy16(target.mask)
    distance = target.distance
    normal = features.normal
    thin = features.coherence < 0.5 and np.any(normal)
    target_faces = _face_bits(grid)
    target_areas = np.array(_internal_areas(grid))
    edges = []
    for i, other in enumerate(neighbor_targets):
        other_face = 0 if other is None else _face_bits(unpack_occupancy16(other.mask))[i ^ 1]
        target_areas[i] += (target_faces[i] & ~other_face).bit_count()
        if other is not None and other.count:
            edges.append((i, (target_faces[i] ^ other_face).bit_count()))
    use_curvature = features.curvature is not None and any(n is not None for n in neighbor_normals)
    weight_sum = (weights.distance * (distance is not None) + weights.normal * bool(np.any(normal))
                  + weights.continuity * bool(edges) + weights.thickness * thin
                  + weights.curvature * use_curvature)
    rays = _thickness_rays(normal) if thin else None
    target_thickness = _thickness(grid, rays) if rays is not None else 0
    thin_neighbors = []
    if rays is not None:
        for face, other in enumerate(neighbor_targets):
            if other is None or abs(normal[face // 2]) >= 0.5 or not 0 < other.count < 4096:
                continue
            actual = unpack_occupancy16(faces.masks.masks[neighbor_keys[face]])
            expected = unpack_occupancy16(other.mask)
            volume_jump = (faces.masks.volumes[neighbor_keys[face]] - other.count) / 4096
            length_jump = _thickness(actual, rays) - _thickness(expected, rays)
            thin_neighbors.append((volume_jump, length_jump))
    missing, excess = _volume_errors(target, keys, faces.masks)
    scores = np.zeros(len(keys))
    if not weight_sum:
        return scores
    for i, key in enumerate(keys):
        row = faces.rows[key]
        candidate = unpack_occupancy16(faces.masks.masks[key])
        cost = 0.0
        if distance is not None:
            error = _macro_mean(grid ^ candidate) + 0.15 * _macro_mean(candidate & ~grid)
            cost += weights.distance * float(error.ravel() @ distance) / max(1.15 * float(distance.sum()), 1e-8)
        areas = faces.areas(row, neighbors)
        total = areas.sum()
        vector = (areas[1::2] - areas[::2]) / max(total, 1)
        if np.any(normal):
            if not total:
                normal_error = target.count / 4096
            elif thin:
                normal_error = 1 - float((areas[::2] + areas[1::2]) @ np.abs(normal)) / total
            else:
                alignment = (1 - float(vector @ normal)) / 2
                folded = np.minimum(areas[::2], areas[1::2])
                unwanted = np.maximum(0, areas - target_areas)
                across = (unwanted[::2] + unwanted[1::2]) @ (1 - np.abs(normal))
                normal_error = (alignment + 2 * float(folded.sum()) / total
                                + min(1.0, float(across) / 256)) / 3
            cost += weights.normal * normal_error
        if edges:
            jumps = []
            for face, expected in edges:
                axis = face // 2
                a, b = (row, neighbors[face]) if face % 2 else (neighbors[face], row)
                actual = int(faces.xor[axis, a, b])
                jumps.append(max(0, actual - expected) / 256)
            cost += weights.continuity * sum(jumps) / len(jumps)
        if rays is not None:
            volume_delta = int(excess[i] - missing[i]) / 4096
            jump = abs(volume_delta)
            length_delta = _thickness(candidate, rays) - target_thickness
            error = abs(length_delta)
            if thin_neighbors:
                jump = (jump + sum(abs(volume_delta - v) / 2 for v, _ in thin_neighbors)
                        / len(thin_neighbors)) / 2
                error = (error + sum(abs(length_delta - t) for _, t in thin_neighbors) / len(thin_neighbors)) / 2
            relative = error / max(target_thickness, 1 / 16)
            cost += weights.thickness * (jump + relative / (1 + relative)) / 2
        if features.curvature is not None and use_curvature:
            direction = vector / max(np.linalg.norm(vector), 1e-8)
            divergence = 0.0
            # セル間隔は 1。両側があれば中心差分、片側だけなら片側差分を使う。
            for axis in _AXES:
                lower, upper = neighbor_normals[2 * axis:2 * axis + 2]
                if lower is not None and upper is not None:
                    divergence += (upper[axis] - lower[axis]) / 2
                elif upper is not None:
                    divergence += upper[axis] - direction[axis]
                elif lower is not None:
                    divergence += direction[axis] - lower[axis]
            residual = abs(divergence / 2 - features.curvature)
            cost += weights.curvature * residual / (1 + residual)
        scores[i] = cost / weight_sum
    return scores


def _resolve_trial(
    updates: Mapping[Vec3, BlockState], states: Mapping[Vec3, BlockState],
    read: Callable[[Vec3], BlockState | None],
    resolve: Callable[[Vec3, BlockState, Callable[[Vec3], BlockState | None]], BlockState],
) -> dict[Vec3, BlockState] | None:
    """配置差分上で接続を確定する。収束しない候補には差分を返さない。"""
    trial = {pos: state for pos, state in updates.items() if state != states[pos]}

    def proposed(pos: Vec3) -> BlockState | None:
        return trial[pos] if pos in trial else read(pos)

    frontier = trial.keys()
    for _ in range(_PASSES):
        changes = {}
        readers = {point for pos in frontier for point in _connection_readers(pos)}
        for pos in sorted(readers & states.keys(), key=tuple):
            state = proposed(pos)
            if (_auto_kind(state) in _CONNECTION_KINDS
                    and (resolved := resolve(pos, state, proposed)) != state):
                changes[pos] = resolved
        if not changes:
            return {pos: state for pos, state in trial.items() if state != states[pos]}
        trial.update(changes)
        frontier = changes
    return None


@lru_cache(maxsize=2048)
def _connection_readers(pos: Vec3) -> tuple[Vec3, ...]:
    return tuple(pos + offset for offset in _CONNECTION_READERS)


class VoxelShapeSolver:
    """材質ファミリーと明示パレットから候補を選び、指定 Volume の編集可能セルへ書き込む。"""

    def __init__(
        self,
        index: BlockIndex | None = None,
        *,
        constraints: PlacementConstraints = PlacementConstraints(),
        allow_strict_states: bool | None = None,
        runtime_shapes: Mapping[str, BlockPhysicalShape] | None = None,
        quality_profile: QualityProfile = "balanced",
        rules: SolverRules = SolverRules(),
    ) -> None:
        self.index = index if index is not None else default_block_index()
        self.constraints = constraints
        self.fixed_corners = (
            allow_strict_states is not False
            and not constraints.normal_placement_only
            and not constraints.survival_state_only
        )
        self.linker = AutoStateLinker(runtime_shapes=runtime_shapes)
        self.masks = _VisualMasks(self.index)
        self.quality_profile = quality_profile
        self.rules = rules

    def _palette(
        self, block: BlockState | str, palette: Sequence[BlockState | str], *,
        excluded_shapes: Collection[str] = (), family_connectors: Collection[str] = (),
    ) -> tuple[BlockState, ...]:
        base = BlockState.parse(block) if isinstance(block, str) else block
        record = self.index.get(base.id)
        family = () if record is None else tuple(
            variant for shape, variant in record.family_variants.items()
            if shape in _FAMILY_SHAPES or shape in family_connectors
        )
        supplied = (base, *(BlockState.parse(entry) if isinstance(entry, str) else entry for entry in palette))
        slab_types: dict[str, set[str | None]] = {}
        for state in supplied:
            record = self.index.get(state.id)
            if record is not None and record.shape == "slab":
                variant = self.constraints.copper_variant(state, self.index)
                slab_types.setdefault(variant.id, set()).add(variant.get("type"))
        states: dict[BlockState, None] = {}
        for entry in (base, *family, *supplied[1:]):
            state = BlockState.parse(entry) if isinstance(entry, str) else entry
            if _is_protected_block(state) or _is_air(state) or self.index.get(state.id) is None:
                continue
            variant = self.constraints.copper_variant(state, self.index)
            block_ids = (state.id,) if state.id == variant.id else (state.id, variant.id)
            if any(
                block_id in self.constraints.denied_blocks
                or self.constraints.denied_tags & self.index.block_tags_for(block_id)
                for block_id in block_ids
            ):
                continue
            rec = self.index.get(variant.id)
            assert rec is not None
            if rec.shape in excluded_shapes:
                continue
            varying = _STATE_AXES.get(rec.shape, ())
            axes = tuple(key for key in varying if key in rec.properties)
            values = [
                ("straight",) if key == "shape" and not self.fixed_corners else rec.properties[key]
                for key in axes
            ]
            if rec.shape == "slab" and variant.id in slab_types and "type" in axes:
                allowed = slab_types[variant.id]
                if allowed == {"double"}:
                    values[axes.index("type")] = ("double",)
                elif "double" not in allowed:
                    values[axes.index("type")] = tuple(value for value in rec.properties["type"] if value != "double")
            for combination in product(*values):
                props = dict(rec.default_properties) | dict(variant.properties) | dict(zip(axes, combination))
                if rec.shape in ("trapdoor", "fence_gate"):
                    props["powered"] = _automatic_powered(variant.id, props["open"])
                states[BlockState(variant.id, tuple(sorted(props.items())))] = None
        return tuple(states)

    def _connected(
        self, pos: Vec3, state: BlockState, read: Callable[[Vec3], BlockState | None],
        locks: Collection[Vec3],
    ) -> BlockState:
        if self.fixed_corners and state.id.endswith("_stairs") and state.get("shape") in _CORNER_STAIRS:
            return state
        return self.linker.resolve_local_state(pos, state, read, locked_positions=locks)

    def _allows(
        self, state: BlockState, neighbors: Mapping[str, BlockState],
    ) -> bool:
        return _is_air(state) or self.constraints.allows_candidate(state, self.index, neighbors=neighbors)

    def _has_trapdoor_backing(self, state: BlockState, adjacent: Mapping[str, BlockState]) -> bool:
        face = _trapdoor_backing_face(state)
        backing = adjacent.get(face)
        if backing is None or _is_air(backing):
            return False
        record = self.index.get(backing.id)
        return (
            record is not None and not record.translucent and not record.has_cutout
            and self.masks.faces[self.masks.key(backing)][FACE_INDEX[OPPOSITE_FACE[face]]] == _FULL_FACE
        )

    def solve(
        self,
        field: GeometryField,
        volume: Volume,
        block: BlockState | str,
        *,
        source_id: str,
        palette: Sequence[BlockState | str] = (),
        editable_source_ids: Collection[str | None] = (),
        clearances: Sequence[ClearanceReservation] = (),
        block_entity_positions: Collection[Vec3] = (),
        locked_positions: Collection[Vec3] = (),
        require_airtight: bool = False,
        role: str | None = None,
        role_blocks: Mapping[str, BlockState | str] | None = None,
        face: str | None = None,
        carve_only: bool = False,
        preserve_host: bool = False,
        require_placement: bool = False,
        quality_profile: QualityProfile | None = None,
        rules: SolverRules | None = None,
        excluded_shapes: Collection[str] = (),
        family_connectors: Collection[str] = (),
        write_cell: Callable[[Vec3, BlockState, CellAttributes], None] | None = None,
    ) -> ShapeSolveResult:
        """範囲内の候補を選定し、空気と指定の出典に属するセルだけを更新する。

        予約、ベッド、BlockEntity は出典にかかわらず保護する。呼び出し元が保持する
        BlockEntity 座標と、範囲外の既存階段ロックは引数で渡せる。
        維持を選んだセルの属性と出典は保持し、追加・置換の出典は source_id とする。
        閉鎖殻または require_airtight 指定時は、保護空洞への漏洩が残る場合に
        WorldForgeError を送出し、Volume への書き込みは行わない。
        閉鎖殻の各成分は有効な面接触で底層に接続し、修復できない場合も書き込まない。
        role_blocks は場のロールごとの候補材。carve_only では既存の占有形状から
        field を削り、残るセルの出典と属性を保持する。
        preserve_host は他の出典の編集可能セルを空気に置換しない。
        require_placement は制約で全候補が脱落した場合に、書き込み前にエラーを返す。
        quality_profile を指定すると、この呼び出しの IoU 許容幅と品質項の重みを上書きする。
        rules を指定すると、この呼び出しの自動建築ルールを上書きする。
        excluded_shapes は新規候補から除く形状、family_connectors はファミリーから追加する接続形状。
        write_cell は合成時に確定セルの書き込みを引き受ける。省略時は volume へ直接書き込む。
        """
        weights = _WEIGHTS[self.quality_profile if quality_profile is None else quality_profile]
        active_rules = self.rules if rules is None else rules
        if field.bounds is None:
            return ShapeSolveResult((), (), (), (), frozenset())
        editable = set(editable_source_ids) | {source_id}
        entities = set(block_entity_positions)
        write_bounds = volume.region if isinstance(volume, RegionVolume) else getattr(volume, "_write_bounds", None)
        lo, hi = field.bounds.min, field.bounds.max
        if write_bounds is not None:
            lo = Vec3.max(lo, write_bounds.min)
            hi = Vec3.min(hi, write_bounds.max)

        def editable_at(pos: Vec3) -> BlockState | None:
            if not all(lo[i] <= pos[i] <= hi[i] for i in range(3)):
                return None
            state = volume.get(pos)
            if (pos in entities or pos in locked_positions or _is_protected_block(state)
                    or volume.attributes(pos).reserved):
                return None
            if any(clearance.bounds.contains(pos) for clearance in clearances):
                return None
            if state is None or _is_air(state):
                return None if carve_only else AIR
            return state if volume.source_id_at(pos) in editable else None

        def editable_cells() -> Iterator[tuple[Vec3, BlockState]]:
            for x, y, z in product(*(range(lo[i], hi[i] + 1) for i in range(3))):
                pos = Vec3(x, y, z)
                if (state := editable_at(pos)) is not None:
                    yield pos, state

        original: dict[Vec3, BlockState] = {}
        targets: dict[Vec3, _Target] = {}
        host_cells: set[Vec3] = set()
        for pos, state, target in _targets(field, editable_cells()):
            if preserve_host and not _is_air(state) and volume.source_id_at(pos) != source_id:
                if target.mask is _EMPTY:
                    continue
                host_cells.add(pos)
            if carve_only:
                old_mask = self.masks.masks[self.masks.key(state)]
                remaining = old_mask & ~target.mask
                if np.array_equal(remaining, old_mask):
                    continue
                target = _Target(remaining if np.any(remaining) else _EMPTY)
            original[pos] = state
            targets[pos] = target
        closed = not carve_only and (field.is_closed_shell or require_airtight)
        seeds = {
            Vec3(*(floor(coordinate) for coordinate in point))
            for point in field.protected_interior_points()
        } if closed else set()
        if closed and not seeds:
            raise WorldForgeError(f"{source_id} の閉鎖殻には保護する内部空洞の代表点が必要です")
        for pos in seeds & targets.keys():
            targets[pos] = _Target(_EMPTY)

        def palette_for(base: BlockState | str, extra: Sequence[BlockState | str] = ()) -> tuple[BlockState, ...]:
            if family_connectors or excluded_shapes:
                return self._palette(base, extra, excluded_shapes=excluded_shapes, family_connectors=family_connectors)
            return self._palette(base, extra)

        pool = palette_for(block, palette)

        @cache
        def cell_role(pos: Vec3) -> str | None:
            if role is None:
                return None
            center = np.array(tuple(pos), dtype=float) + 0.5
            if field.eval_signed(center[None, :])[0] >= 0:
                grid = unpack_occupancy16(targets[pos].mask).ravel()
                if np.any(grid):
                    points = _CELL_CENTERS[grid]
                    center = points[np.argmin(np.sum((points - 0.5) ** 2, axis=1))] + tuple(pos)
            return field.material_roles(center[None, :], role)[0]

        @cache
        def material_pool(selected: str) -> tuple[BlockState, ...]:
            return palette_for(role_blocks[selected]) if role_blocks and selected in role_blocks else pool

        @cache
        def original_pool(state: BlockState) -> tuple[BlockState, ...]:
            return palette_for(state)

        def pool_at(pos: Vec3) -> tuple[BlockState, ...]:
            if carve_only:
                return original_pool(original[pos])
            selected = cell_role(pos)
            return material_pool(selected) if selected is not None else pool

        def explicit_state(entry: BlockState | str) -> BlockState:
            state = BlockState.parse(entry) if isinstance(entry, str) else entry
            return self.constraints.copper_variant(state, self.index)

        supplied = tuple(map(explicit_state, (block, *palette)))
        role_supplied = {name: explicit_state(entry) for name, entry in (role_blocks or {}).items()}
        explicit_ids = frozenset(state.id for state in supplied)
        role_explicit_ids = {name: frozenset({state.id}) for name, state in role_supplied.items()}
        explicit_doubles = frozenset(state.id for state in supplied if state.get("type") == "double")
        role_doubles = {
            name: frozenset({state.id}) if state.get("type") == "double" else frozenset()
            for name, state in role_supplied.items()
        }

        def explicit_ids_at(pos: Vec3) -> frozenset[str]:
            return frozenset() if carve_only else role_explicit_ids.get(cell_role(pos), explicit_ids)

        def automatic_double(pos: Vec3, state: BlockState) -> bool:
            return state.get("type") == "double" and (
                carve_only or state.id not in role_doubles.get(cell_role(pos), explicit_doubles)
            )

        up = DIRECTIONS["up"]
        bodies: set[Vec3] = set()
        caps: set[Vec3] = set()
        ridge_tips: set[Vec3] = set()
        ridge_caps: set[Vec3] = set()
        if not carve_only:
            for pos, target in targets.items():
                if not target.count or cell_role(pos) in _WINDOW_CUTOUT_ROLES:
                    continue
                below, above = pos - up, pos + up
                lower = targets.get(below)
                upper = targets.get(above)
                if target.invariant_axes & 1:
                    if any(
                        other is not None and np.array_equal(target.mask, other.mask)
                        for other in (lower, upper)
                    ):
                        bodies.add(pos)
                    continue
                if upper is not None and upper.count:
                    continue
                if lower is None and field.bounds.contains(below):
                    lower = _Target(sample_cell_occupancy_mask(field, below)[0])
                if lower is None or not lower.count:
                    continue
                grid = unpack_occupancy16(target.mask)
                lower_grid = unpack_occupancy16(lower.mask)
                height = int(grid.any(axis=(1, 2)).sum())
                if (active_rules.preserve_invariant_axes and target.invariant_axes & 0b110
                        and height < 12 and grid[0].any() and not np.any(grid[0] & ~lower_grid[-1])):
                    # 奇数幅の棟では、中央に向かって高くなる左右対称な断面だけを扱う。
                    for axis in (1, 2):
                        if not target.invariant_axes & (1 << axis):
                            continue
                        profile = np.take(grid, 0, axis=axis).sum(axis=0)
                        if (profile[0] < profile[7] and np.array_equal(profile, profile[::-1])
                                and np.all(np.diff(profile[:8]) >= 0)):
                            if height >= 4 and target.count >= 256:
                                ridge_caps.add(pos)
                                caps.add(pos)
                            else:
                                ridge_tips.add(pos)
                            break
                if not lower.invariant_axes & 1:
                    continue
                footprint = lower_grid[0]
                if (4 <= height < 12
                        and np.all(grid[:height] == footprint) and not grid[height:].any()
                        and (upper is not None or not field.bounds.contains(above)
                             or not sample_cell_occupancy_mask(field, above)[1])):
                    caps.add(pos)
                    if below in targets and cell_role(below) not in _WINDOW_CUTOUT_ROLES:
                        bodies.add(below)

        @cache
        def cutout_trapdoor(block_id: str) -> bool:
            record = self.index.get(block_id)
            return record is not None and record.shape == "trapdoor" and record.has_cutout

        def requires_backing(pos: Vec3, state: BlockState) -> bool:
            if (not active_rules.require_cutout_trapdoor_backing or not cutout_trapdoor(state.id)
                    or state == original[pos]):
                return False
            return cell_role(pos) not in _WINDOW_CUTOUT_ROLES and state.id not in explicit_ids_at(pos)

        def backing_allows(pos: Vec3, state: BlockState, adjacent: Mapping[str, BlockState]) -> bool:
            return not requires_backing(pos, state) or self._has_trapdoor_backing(state, adjacent)

        def invariant_allows(pos: Vec3, state: BlockState, key: bytes | None = None) -> bool:
            if _is_air(state) or state == original[pos] or state.id in explicit_ids_at(pos):
                return True
            axes = targets[pos].invariant_axes if active_rules.preserve_invariant_axes else 0
            if pos in bodies:
                return (self.masks.key(state) if key is None else key) == _FULL_KEY
            if pos in caps and self.index.get(state.id).shape in ("trapdoor", "wall", "fence"):
                return False
            return not axes or self.masks.invariant_axes(self.masks.key(state) if key is None else key) & axes == axes

        @cache
        def target_faces(pos: Vec3) -> tuple[int, ...]:
            return _face_bits(unpack_occupancy16(targets[pos].mask))

        cross_axes = [axes for name, axes in (("rot90_x", (0, 1)), ("rot90_z", (2, 0)))
                      if name in field.symmetry_transforms]
        rotation_penalty = None
        if closed and cross_axes:
            # 鉛直軸を交換すると再現しにくい部分形状は、回転後の最小 XOR も適合度に加える。
            keys = {self.masks.key(state) for pos in targets for state in pool_at(pos)} | {_AIR_KEY}
            masks = np.stack([self.masks.masks[key] for key in keys])

            @cache
            def rotation_penalty(key: bytes) -> int:
                if key in (_AIR_KEY, _FULL_KEY):
                    return 0
                grid = unpack_occupancy16(self.masks.masks[key])
                rotation_loss = sum(
                    int(occupancy_xor_counts(pack_occupancy16(np.rot90(grid, axes=axes)), masks).min())
                    for axes in cross_axes
                )
                return rotation_loss // 2
        states = original.copy()
        external_locks = set(locked_positions) - original.keys()

        def fixed_corner(state: BlockState) -> bool:
            return self.fixed_corners and state.id.endswith("_stairs") and state.get("shape") in _CORNER_STAIRS

        locks = external_locks | {pos for pos, state in states.items() if fixed_corner(state)}

        def read(pos: Vec3) -> BlockState | None:
            return states[pos] if pos in states else volume.get(pos)

        def neighbors_at(
            pos: Vec3, get_block: Callable[[Vec3], BlockState | None] = read,
        ) -> dict[str, BlockState]:
            return {
                face: neighbor for face, direction in DIRECTIONS.items()
                if (neighbor := get_block(pos + direction)) is not None
            }

        @cache
        def protected_connections(pos: Vec3) -> tuple[tuple[Vec3, BlockState, BlockState], ...]:
            neighbors = []
            for offset in _CONNECTION_OFFSETS:
                other = pos + offset
                if other in original or other in external_locks:
                    continue
                state = volume.get(other)
                if state is not None and _auto_kind(state) in _CONNECTION_KINDS:
                    expected = self.linker.resolve_local_state(
                        other, state, volume.get, locked_positions=locked_positions,
                    )
                    neighbors.append((other, state, expected))
            return tuple(neighbors)

        @cache
        def protected_support(pos: Vec3) -> tuple[tuple[Vec3, BlockState, bool], ...]:
            neighbors = []
            if self.constraints.respect_physics:
                for direction in DIRECTIONS.values():
                    other = pos + direction
                    if other in original:
                        continue
                    state = volume.get(other)
                    if state is None or _is_air(state) or (record := self.index.get(state.id)) is None:
                        continue
                    adjacent = neighbors_at(other, volume.get)
                    allowed = self._allows(state, adjacent)
                    if allowed or _has_support(
                        state.with_defaults(record.default_properties), record, self.index, adjacent,
                    ):
                        neighbors.append((other, state, allowed))
            return tuple(neighbors)

        def preserves_neighbors(
            pos: Vec3, state: BlockState, proposed: Callable[[Vec3], BlockState | None] | None = None,
            proposed_locks: Collection[Vec3] | None = None,
        ) -> bool:
            if state == states[pos]:
                return True
            connections = protected_connections(pos)
            support = protected_support(pos)
            if not connections and not support:
                return True

            def get_candidate(point: Vec3) -> BlockState | None:
                return proposed(point) if proposed is not None else state if point == pos else read(point)

            candidate_locks = proposed_locks if proposed_locks is not None else (
                locks if (pos in locks) == fixed_corner(state) else locks ^ {pos}
            )
            for other, existing, expected in connections:
                if self.linker.resolve_local_state(
                    other, existing, get_candidate, locked_positions=candidate_locks,
                ) != expected:
                    return False
            for other, existing, allowed in support:
                adjacent = neighbors_at(other, get_candidate)
                if allowed:
                    if not self._allows(existing, adjacent):
                        return False
                else:
                    record = self.index.get(existing.id)
                    assert record is not None
                    if not _has_support(
                        existing.with_defaults(record.default_properties), record, self.index, adjacent,
                    ):
                        return False
            return True

        def set_state(pos: Vec3, state: BlockState) -> None:
            states[pos] = state
            if fixed_corner(state):
                locks.add(pos)
            else:
                locks.discard(pos)

        def apply_updates(updates: Mapping[Vec3, BlockState]) -> bool:
            changed = False
            for pos, state in updates.items():
                if pos in host_cells and _is_air(state):
                    state = original[pos]
                if active_rules.preserve_invariant_axes and not _is_air(state):
                    state = self._connected(pos, state, read, locks)
                    if not invariant_allows(pos, state):
                        continue
                if (state == states[pos] or not preserves_neighbors(pos, state)
                        or not double_allows(pos, state, read, locks)):
                    continue
                if requires_backing(pos, state) and not self._has_trapdoor_backing(state, neighbors_at(pos)):
                    continue
                set_state(pos, state)
                changed = True
            return changed

        rejection: WorldForgeError | None = None

        def record_rejection(pos: Vec3, state: BlockState, adjacent: Mapping[str, BlockState]) -> None:
            nonlocal rejection
            if not require_placement or rejection is not None:
                return
            mask = targets[pos].mask
            try:
                key = self.masks.key(state)
            except WorldForgeError:
                return
            air_error, candidate_error = occupancy_xor_counts(
                mask, np.stack((_EMPTY, self.masks.masks[key])),
            )
            if candidate_error >= air_error:
                return
            try:
                self.constraints.resolve_explicit(state, self.index, neighbors=adjacent)
            except WorldForgeError as exc:
                rejection = exc
            else:
                rejection = WorldForgeError(f"{state}: 配置制約を満たす候補状態がありません")

        def bases_with_original(pos: Vec3, bases: Sequence[BlockState]) -> Sequence[BlockState]:
            previous = original[pos]
            if carve_only or role is None:
                return (previous, *bases)
            pool_here = pool_at(pos)
            if previous in pool_here:
                return (previous, *bases)
            if (opened := previous.get("open")) is not None and previous.get("powered") is not None:
                record = self.index.get(previous.id)
                if record is not None and record.shape in ("trapdoor", "fence_gate"):
                    powered = _automatic_powered(previous.id, opened)
                    if previous.with_property("powered", powered) in pool_here:
                        return (previous, *bases)
            return bases

        def legal_candidates(
            pos: Vec3, bases: Iterable[BlockState], get_block: Callable[[Vec3], BlockState | None],
            candidate_locks: Collection[Vec3], *, report_rejection: bool = False,
        ) -> Iterator[tuple[bytes, BlockState]]:
            adjacent = neighbors_at(pos, get_block)
            for base in bases:
                resolved = self._connected(pos, base, get_block, candidate_locks)
                if not backing_allows(pos, resolved, adjacent):
                    continue
                if not self._allows(resolved, adjacent):
                    if report_rejection:
                        record_rejection(pos, resolved, adjacent)
                    continue
                try:
                    key = self.masks.key(resolved)
                except WorldForgeError:
                    if base != original[pos] or base in pool:
                        raise
                    continue
                if not invariant_allows(pos, resolved, key):
                    continue
                if carve_only and np.any(self.masks.masks[key] & ~self.masks.masks[self.masks.key(original[pos])]):
                    continue

                def proposed(point: Vec3) -> BlockState | None:
                    return resolved if point == pos else get_block(point)

                proposed_locks = candidate_locks
                if (pos in candidate_locks) != fixed_corner(resolved):
                    proposed_locks = set(candidate_locks) ^ {pos}
                if preserves_neighbors(pos, resolved, proposed, proposed_locks):
                    yield key, resolved

        @cache
        def full_pool(bases: tuple[BlockState, ...]) -> tuple[BlockState, ...]:
            return tuple(state for state in bases if self.masks.key(state) == _FULL_KEY)

        def double_allows(
            pos: Vec3, state: BlockState, get_block: Callable[[Vec3], BlockState | None],
            candidate_locks: Collection[Vec3],
        ) -> bool:
            if not automatic_double(pos, state):
                return True
            bases = bases_with_original(pos, full_pool(pool_at(pos)))
            full = (base for base in bases if not _is_air(base) and base.get("type") != "double")
            return not any(key == _FULL_KEY for key, _ in legal_candidates(pos, full, get_block, candidate_locks))

        @cache
        def cap_pool(bases: tuple[BlockState, ...]) -> tuple[BlockState, ...]:
            return tuple(state for state in bases if state.get("type") == "bottom"
                         or self.masks.key(state) == _FULL_KEY)

        def cap_choice(
            pos: Vec3, get_block: Callable[[Vec3], BlockState | None], candidate_locks: Collection[Vec3],
        ) -> BlockState | None:
            below = get_block(pos - up)
            if _is_air(below):
                air = legal_candidates(pos, (AIR,), get_block, candidate_locks)
                return AIR if pos not in host_cells and next(air, None) is not None else None
            if self.index.get(below.id) is None:
                return None
            below_key = self.masks.key(below)
            if below_key != _FULL_KEY and (pos not in ridge_caps or not occupied_faces(below_key)[_UP]):
                return None
            fallback = None
            for key, state in legal_candidates(pos, cap_pool(pool_at(pos)), get_block, candidate_locks):
                if state.get("type") == "bottom":
                    return state
                if fallback is None and key == _FULL_KEY and double_allows(pos, state, get_block, candidate_locks):
                    fallback = state
            return fallback

        def caps_allow(
            updates: Mapping[Vec3, BlockState], proposed: Callable[[Vec3], BlockState | None],
            proposed_locks: Collection[Vec3],
        ) -> bool:
            if not caps:
                return True
            for pos in caps & (updates.keys() | {point + up for point in updates}):
                if (choice := cap_choice(pos, proposed, proposed_locks)) is None:
                    continue
                state = proposed(pos)
                if (state is None or self.masks.key(state) != self.masks.key(choice)
                        or (choice.get("type") == "bottom" and state.get("type") != "bottom")):
                    return False
            return True

        @cache
        def occupied_faces(key: bytes) -> tuple[int, ...]:
            return _face_bits(unpack_occupancy16(self.masks.masks[key]))

        @cache
        def shell_faces(pos: Vec3) -> tuple[tuple[int, ...], tuple[int, ...]]:
            target = unpack_occupancy16(targets[pos].mask)
            cavity = field.eval_interior_cavity(_CELL_CENTERS + tuple(pos))
            if cavity is None:
                return target_faces(pos), (0,) * 6
            cavity_grid = (cavity < 0).reshape(target.shape)
            return _face_bits(target | cavity_grid), _face_bits(cavity_grid)

        @cache
        def follows_surface(pos: Vec3) -> bool:
            above = pos + up
            return not (shell_faces(above)[0][_DOWN] & ~shell_faces(pos)[0][_UP])

        def stair_inset(pos: Vec3, state: BlockState | None, above: BlockState | None) -> bool:
            if not closed or _is_air(state) or _is_air(above) or pos + up not in targets:
                return False
            low_key = self.masks.key(state)
            if low_key == _FULL_KEY:
                return False
            over = occupied_faces(self.masks.key(above))[_DOWN] & ~occupied_faces(low_key)[_UP]
            return bool(over and follows_surface(pos)
                        and not (over & (shell_faces(pos)[1][_UP] | shell_faces(pos + up)[1][_DOWN])))

        def self_overhang(pos: Vec3, key: bytes) -> bool:
            if not closed or not 0 < targets[pos].count < 4096:
                return False
            faces = occupied_faces(key)
            over = faces[_UP] & ~faces[_DOWN]
            if not over:
                return False
            outer, cavity = shell_faces(pos)
            return not (outer[_UP] & ~outer[_DOWN] or over & cavity[_DOWN])

        def solid_choice(
            pos: Vec3, get_block: Callable[[Vec3], BlockState | None], candidate_locks: Collection[Vec3],
        ) -> BlockState | None:
            return next((state for key, state in legal_candidates(pos, full_pool(pool_at(pos)), get_block,
                                                                   candidate_locks)
                         if key == _FULL_KEY and double_allows(pos, state, get_block, candidate_locks)), None)

        def stairs_allow(
            updates: Mapping[Vec3, BlockState], proposed: Callable[[Vec3], BlockState | None],
            proposed_locks: Collection[Vec3],
        ) -> bool:
            if not closed:
                return True
            # 上段の提案によっても、既存の下段に逆向きの段差が生じる。
            for pos in updates.keys() | {point - up for point in updates}:
                if pos not in states or (states[pos] == original[pos] and pos not in updates):
                    continue
                state = proposed(pos)
                if pos in updates and not _is_air(state) and self_overhang(pos, self.masks.key(state)):
                    return False
                if (stair_inset(pos, state, proposed(pos + up))
                        and solid_choice(pos, proposed, proposed_locks) is not None):
                    return False
            return True

        def choices_at(
            pos: Vec3, bases: Sequence[BlockState], *, report_rejection: bool = False,
        ) -> dict[bytes, BlockState]:
            candidates = {_AIR_KEY: AIR} if preserves_neighbors(pos, AIR) else {}
            for key, resolved in legal_candidates(
                pos, bases_with_original(pos, bases), read, locks, report_rejection=report_rejection,
            ):
                if double_allows(pos, resolved, read, locks):
                    candidates.setdefault(key, resolved)
            return candidates

        def best_state(pos: Vec3, bases: Sequence[BlockState]) -> BlockState:
            target = targets[pos]
            if (target.mask is _EMPTY or pos in ridge_tips) and preserves_neighbors(pos, AIR):
                return AIR
            # 真下が覆う範囲は、境界の突出や XOR 誤差で下付きハーフを除外しない。
            if pos in caps and (choice := cap_choice(pos, read, locks)) is not None:
                return choice
            candidates = choices_at(pos, bases, report_rejection=True)
            if closed:
                choices = {key: state for key, state in candidates.items() if not self_overhang(pos, key)}
                candidates = choices or candidates
            state = target.best(
                candidates, self.masks, rotation_penalty, prefer_symmetry=closed,
                prefer_coverage=not carve_only,
            ) if candidates else states[pos]
            if stair_inset(pos, state, read(pos + up)) and _FULL_KEY in candidates:
                return candidates[_FULL_KEY]
            return state

        # 一様な深部には全占有候補を先に置き、境界の接続評価から参照できるようにする。
        for pos, target in targets.items():
            if target.mask is _EMPTY:
                apply_updates({pos: best_state(pos, pool_at(pos))})
        for pos, target in targets.items():
            if target.mask is _FULL:
                apply_updates({pos: best_state(pos, full_pool(pool_at(pos)))})

        for _ in range(_PASSES):
            updated = {
                pos: best_state(pos, pool_at(pos))
                for pos, target in targets.items()
                if target.mask is not _FULL or states[pos] not in full_pool(pool_at(pos))
                or self.constraints.respect_physics
            }
            if not apply_updates(updated):
                break

        columns = {}
        segments = []
        if active_rules.preserve_invariant_axes:
            for pos, target in targets.items():
                if pos in columns or not target.count or not target.invariant_axes & 1:
                    continue
                column = [pos]
                point = pos + up
                while point in targets and np.array_equal(target.mask, targets[point].mask):
                    column.append(point)
                    point += up
                if len(column) > 1:
                    segment = tuple(column)
                    columns.update(dict.fromkeys(segment, segment))
                    segments.append(segment)

        def column_key(pos: Vec3, state: BlockState) -> bytes | None:
            if not _is_air(state) and state == original[pos]:
                return None
            key = self.masks.key(state)
            # 基準材から選んだ全占有は、部分形状の明示指定とは異なり共通断面の候補になる。
            if key not in (_AIR_KEY, _FULL_KEY) and state.id in explicit_ids_at(pos):
                return None
            return key

        def columns_allow(updates: Mapping[Vec3, BlockState], proposed: Callable[[Vec3], BlockState | None]) -> bool:
            if not columns:
                return True
            for pos in updates.keys() & columns.keys():
                key = column_key(pos, proposed(pos))
                if key is None:
                    continue
                for other in (pos + up, pos - up):
                    if columns.get(other) is columns[pos] and column_key(other, proposed(other)) not in (None, key):
                        return False
            return True

        def settle_columns() -> bool:
            changed = False
            for column in segments:
                run = []
                for pos in (*column, None):
                    if pos is not None and (key := column_key(pos, states[pos])) is not None:
                        run.append((pos, key))
                        continue
                    if len({key for _, key in run}) > 1:
                        changed |= unify_column(tuple(point for point, _ in run))
                    run.clear()
            return changed

        def unify_column(column: tuple[Vec3, ...]) -> bool:
            choices = [choices_at(pos, pool_at(pos)) for pos in column]
            for pos, row in zip(column, choices, strict=True):
                if pos in host_cells:
                    row.pop(_AIR_KEY, None)
            common = set.intersection(*(set(row) for row in choices))
            ranked = {key: choices[-1][key] for key in choices[-1] if key in common}
            while ranked:
                state = targets[column[-1]].best(ranked, self.masks, rotation_penalty, prefer_symmetry=closed)
                key = self.masks.key(state)
                del ranked[key]
                updates = {pos: row[key] for pos, row in zip(column, choices, strict=True)}

                def proposed(pos: Vec3) -> BlockState | None:
                    return updates[pos] if pos in updates else read(pos)

                if any(self._connected(pos, state, proposed, locks) != state
                       or not backing_allows(pos, state, adjacent := neighbors_at(pos, proposed))
                       or not self._allows(state, adjacent)
                       or not preserves_neighbors(pos, state, proposed, locks)
                       or not double_allows(pos, state, proposed, locks)
                       for pos, state in updates.items()):
                    continue
                for pos, state in updates.items():
                    set_state(pos, state)
                return True
            return False

        # 候補の入れ替えを止めた後、接続と支持を現在の配置に対して確定する。
        # 循環箇所を接続に依存しない候補に絞り、再試行ごとに未確定セルを減らす。
        cycle_cells: set[Vec3] = set()
        while True:
            for _ in range(_PASSES):
                changes: dict[Vec3, BlockState] = {}
                for pos, state in states.items():
                    if pos in caps and pos not in cycle_cells:
                        choice = cap_choice(pos, read, locks)
                        if choice is not None and choice != state:
                            changes[pos] = choice
                            continue
                    if _is_air(state):
                        continue
                    resolved = self._connected(pos, state, read, locks)
                    adjacent = neighbors_at(pos)
                    if not backing_allows(pos, resolved, adjacent):
                        resolved = AIR
                    elif not self._allows(resolved, adjacent):
                        record_rejection(pos, resolved, adjacent)
                        resolved = AIR
                    elif not invariant_allows(pos, resolved) or not double_allows(pos, resolved, read, locks):
                        resolved = best_state(pos, pool_at(pos)) if pos not in cycle_cells else AIR
                    if resolved != state:
                        changes[pos] = resolved
                changed = apply_updates(changes)
                if not (settle_columns() or changed):
                    break
            if not changes:
                break
            fallback = {}
            for pos in changes:
                state = AIR
                if pos not in cycle_cells and pos in host_cells:
                    full = tuple(state for state in full_pool(pool_at(pos))
                                 if state != original[pos] and _auto_kind(state) not in _CONNECTION_KINDS)
                    state = next((candidate for key, candidate in legal_candidates(pos, full, read, locks)
                                  if key == _FULL_KEY), AIR)
                if pos in host_cells and _is_air(state):
                    break
                fallback[pos] = state
            cycle_cells.update(changes)
            if len(fallback) != len(changes) or not apply_updates(fallback):
                # 保護セルを崩さずに安定化できない場合は、今回の変更を確定しない。
                states = original.copy()
                locks = external_locks | {pos for pos, state in states.items() if fixed_corner(state)}
                break

        if not columns_allow(states, read):
            # 共通断面を作れない列が残れば、不整合な施工結果を確定しない。
            states = original.copy()
            locks = external_locks | {pos for pos, state in states.items() if fixed_corner(state)}

        # 上段から確定し、最後の接続解決によって生じた逆段差も閉じる。
        if closed:
            for pos in sorted(states, key=lambda point: -point.y):
                if states[pos] != original[pos] and stair_inset(pos, states[pos], read(pos + up)):
                    if (solid := solid_choice(pos, read, locks)) is not None:
                        apply_updates({pos: solid})

        plate_keys: dict[Vec3, bytes] = {}

        def plate_allows(pos: Vec3, state: BlockState) -> bool:
            return pos not in plate_keys or self.masks.key(state) == plate_keys[pos]

        def plate_placement_allows(updates: Mapping[Vec3, BlockState]) -> bool:
            def proposed(pos: Vec3) -> BlockState | None:
                return updates[pos] if pos in updates else read(pos)

            if not all(preserves_neighbors(pos, state, proposed, locks) for pos, state in updates.items()):
                return False
            affected = {pos + offset for pos in updates for offset in _REPAIR_NEIGHBORS} & states.keys()
            for pos in affected:
                state = proposed(pos)
                if _is_air(state):
                    continue
                adjacent = neighbors_at(pos, proposed)
                if (not self._allows(state, adjacent) or not backing_allows(pos, state, adjacent)
                        or self._connected(pos, state, proposed, locks) != state):
                    return False
            return True

        def place_plates() -> None:
            columns_xz: dict[tuple[int, int], list[Vec3]] = {}
            for pos, target in targets.items():
                if target.count:
                    columns_xz.setdefault((pos.x, pos.z), []).append(pos)

            layers = {}
            levels_xz = {}
            for xz, column in columns_xz.items():
                if (any(pos in locks or pos in host_cells or pos in caps or pos in ridge_tips
                        or requires_backing(pos, states[pos])
                        or cell_role(pos) in _WINDOW_CUTOUT_ROLES for pos in column)
                        or len({cell_role(pos) for pos in column}) != 1):
                    continue
                layer = _thin_layer(column, targets)
                if layer is None:
                    continue
                # 保護セルで途中を切り取られた列を薄板とみなさない。
                if any(point not in targets and field.bounds.contains(point) and editable_at(point) is None
                       and sample_cell_occupancy_mask(field, point)[1]
                       for point in (column[0] - up, column[-1] + up)):
                    continue
                center, horizontal, thickness = layer
                level = round(2 * center - 0.5)
                pos = Vec3(xz[0], level // 2, xz[1])
                if pos not in column:
                    continue
                layers[pos] = (horizontal, thickness, column, level % 2)
                if not horizontal:
                    levels_xz[xz] = level

            pitched = set()
            for pos, (horizontal, thickness, column, half) in layers.items():
                desired = "top" if half else "bottom"
                need_full = False
                if horizontal:
                    adjacent = []
                    for offset, face in ((-1, _UP), (1, _DOWN)):
                        point = pos + up * offset
                        other = read(point)
                        adjacent.append(point not in column and not _is_air(other) and self.index.get(other.id) is not None
                                        and bool(occupied_faces(self.masks.key(other))[face]))
                    below, above = adjacent
                    need_full = thickness >= 0.75 or below and above
                    if below != above:
                        desired = "bottom" if below else "top"
                candidates = choices_at(pos, pool_at(pos))
                slab = next((state for state in candidates.values() if state.get("type") == desired), None)
                selected = candidates.get(_FULL_KEY) if need_full or slab is None else slab
                if not horizontal:
                    level = levels_xz[pos.x, pos.z]
                    uphill = next((
                        face if not half else OPPOSITE_FACE[face]
                        for face in HORIZONTAL for step in (DIRECTIONS[face],)
                        if levels_xz.get((pos.x + step.x, pos.z + step.z)) == level + (2 if not half else -2)
                    ), None)
                    if uphill is not None:
                        selected = next((
                            state for state in candidates.values() if _auto_kind(state) == "stairs"
                            and state.get("facing") == uphill and state.get("half") == "bottom"
                            and state.get("shape") == "straight"
                        ), candidates.get(_FULL_KEY))
                if selected is None and horizontal:
                    selected = slab
                if selected is None:
                    continue
                updates = {point: selected if point == pos else AIR for point in column}
                if not plate_placement_allows(updates):
                    continue
                for point, state in updates.items():
                    set_state(point, state)
                    plate_keys[point] = self.masks.key(state)
                if not horizontal:
                    pitched.add(pos)
            if pitched:
                connect_plates(pitched, columns_xz)

        def connect_plates(pitched: set[Vec3], columns_xz: Mapping[tuple[int, int], list[Vec3]]) -> None:
            # 既存の支持壁を含め、最下層へ面接触でつながる部分を調べる。
            placed = {pos for pos, _ in volume if not _is_air(read(pos))}
            placed.update(pos for pos, state in states.items() if not _is_air(state))
            ground = min(pos.y for pos in placed)
            shape_cache = VisualShapeCache(self.index.visual_shape)

            @cache
            def contact(a: BlockState, face: str, b: BlockState) -> bool:
                if self.index.get(a.id) is None or self.index.get(b.id) is None:
                    return False
                return is_valid_structural_contact(a, shape_cache.get(a), face, b, shape_cache.get(b))[0]

            def touches(pos: Vec3, state: BlockState, face: str) -> bool:
                other = read(pos + DIRECTIONS[face])
                return not _is_air(other) and contact(state, face, other)

            def touches_ground(state: BlockState | None) -> bool:
                return (state is not None and self.index.get(state.id) is not None
                        and any(box[1] == 0 for box in shape_cache.get(state).vis_boxes16))

            lowest = {point for point in placed if point.y == ground}
            reached = {point for point in lowest if touches_ground(read(point))} or lowest

            def spread(points: Iterable[Vec3]) -> None:
                pending = deque(points)
                while pending:
                    point = pending.popleft()
                    state = read(point)
                    assert state is not None
                    for face, step in DIRECTIONS.items():
                        other = point + step
                        if other not in reached and touches(point, state, face):
                            reached.add(other)
                            pending.append(other)

            spread(reached)
            if pitched <= reached:
                return
            sections: dict[tuple[tuple[int, bytes], ...], list[Vec3]] = {}
            for pos in sorted(pitched, key=tuple):
                column = columns_xz[pos.x, pos.z]
                signature = tuple((point.y, targets[point].mask.tobytes()) for point in column)
                sections.setdefault(signature, []).append(pos)
            sites = []
            empty = _Target(_EMPTY)
            horizontal_steps = tuple(DIRECTIONS[face] for face in HORIZONTAL)
            for matching in sections.values():
                remaining = set(matching)
                for first in matching:
                    if first not in remaining:
                        continue
                    remaining.remove(first)
                    section = [first]
                    for pos in section:
                        for step in horizontal_steps:
                            other = pos + step
                            if other in remaining:
                                remaining.remove(other)
                                section.append(other)
                    heights = {point.y for point in columns_xz[first.x, first.z]}
                    below = tuple(pos - up for pos in section)
                    if all(_is_air(read(pos)) and editable_at(pos) == AIR for pos in below):
                        heights.add(first.y - 1)
                        for pos in below:
                            if pos not in targets:
                                original[pos] = states[pos] = AIR
                                targets[pos] = empty
                    for y in sorted(heights):
                        sites.append((tuple(Vec3(pos.x, y, pos.z) for pos in section), first.y))

            def top(pos: Vec3, state: BlockState) -> float:
                boxes = shape_cache.get(state).vis_boxes16
                return pos.y + max(box[4] for box in boxes) / 16 if boxes else -float("inf")

            while pitched - reached:
                best = None
                for section, plate_y in sites:
                    pos = section[0]
                    if all(self.masks.key(states[point]) == _FULL_KEY for point in section):
                        continue
                    empty_site = all(_is_air(states[point]) for point in section)
                    choices = {point: choices_at(point, pool_at(point)) for point in section}
                    for key, state in choices[pos].items():
                        if key != _FULL_KEY and (not empty_site or state.get("type") not in ("top", "bottom")):
                            continue
                        if any(key not in candidates for candidates in choices.values()):
                            continue
                        updates = {point: candidates[key] for point, candidates in choices.items()}
                        contacts = {
                            point: {point + step for face, step in DIRECTIONS.items()
                                    if point + step not in updates and touches(point, state, face)}
                            for point, state in updates.items()
                        }
                        anchors = {point for point, others in contacts.items() if point in reached or others & reached}
                        new_anchor = not anchors
                        if new_anchor:
                            anchors = {point for point, state in updates.items() if point.y == ground
                                       and touches_ground(state)}
                        neighbors = set().union(*contacts.values())
                        if not anchors or not neighbors - reached and (updates.keys() <= reached or empty_site):
                            continue
                        raises_top = any(top(point, state) > top(plate, states[plate]) + 1e-9
                                         for point, state in updates.items()
                                         for plate in (Vec3(point.x, plate_y, point.z),))
                        rank = (new_anchor, raises_top, key == _FULL_KEY, -len(neighbors - reached),
                                -targets[pos].count, tuple(pos))
                        if (best is None or rank < best[0]) and plate_placement_allows(updates):
                            best = rank, updates, anchors
                if best is None:
                    break
                _, updates, anchors = best
                for pos, state in updates.items():
                    set_state(pos, state)
                    plate_keys[pos] = self.masks.key(state)
                reached.update(anchors)
                spread(anchors)

        if not carve_only and not closed:
            place_plates()

        extrusions = {}
        if active_rules.preserve_invariant_axes and not carve_only:
            for pos, target in targets.items():
                if not 0 < target.count < 4096 or not target.invariant_axes & 0b110:
                    continue
                for face, axis in (("south", 1), ("east", 2)):
                    other = pos + DIRECTIONS[face]
                    if (target.invariant_axes & (1 << axis) and other in targets
                            and np.array_equal(target.mask, targets[other].mask)
                            and (key := column_key(pos, states[pos])) is not None
                            and key == column_key(other, states[other])):
                        extrusions.setdefault(pos, []).append(other)
                        extrusions.setdefault(other, []).append(pos)

        def extrusions_allow(updates: Mapping[Vec3, BlockState], proposed: Callable[[Vec3], BlockState | None]) -> bool:
            for pos in updates.keys() & extrusions.keys():
                key = column_key(pos, proposed(pos))
                if key is not None and any(
                    column_key(other, proposed(other)) not in (None, key) for other in extrusions[pos]
                ):
                    return False
            return True

        ground_y = None
        if closed:
            repair_locks: Collection[Vec3] = ()
            box = field.bounds
            shape_cache = VisualShapeCache(self.index.visual_shape)

            @cache
            def floor_cells(y: int) -> tuple[Vec3, ...]:
                return tuple(Vec3(x, y, z) for x, z in product(
                    range(box.min.x, box.max.x + 1), range(box.min.z, box.max.z + 1),
                ))

            def has_anchor(y: int, get_block: Callable[[Vec3], BlockState | None]) -> bool:
                return any(not _is_air(state := get_block(pos)) and shape_cache.get(state).vis_boxes16
                           for pos in floor_cells(y))

            def ground_level(get_block: Callable[[Vec3], BlockState | None] = read) -> int | None:
                return next((y for y in range(box.min.y, box.max.y + 1) if has_anchor(y, get_block)), None)

            def repair_site(pos: Vec3) -> bool:
                if pos in seeds or pos in repair_locks:
                    return False
                if pos not in states:
                    old = editable_at(pos)
                    if old is None or not _is_air(old):
                        return False
                    original[pos] = states[pos] = old
                    targets[pos] = _Target(sample_cell_occupancy_mask(field, pos)[0])
                return True

            def repair_candidates(pos: Vec3) -> Iterator[tuple[bytes, BlockState]]:
                if not repair_site(pos):
                    return
                for base in pool_at(pos):
                    resolved = self._connected(pos, base, read, locks)
                    if resolved != states[pos] and invariant_allows(pos, resolved):
                        yield self.masks.key(resolved), resolved

            def apply_repair(updates: Mapping[Vec3, BlockState], *, commit: bool) -> bool:
                for pos, state in updates.items():
                    if not repair_site(pos) or not any(base.id == state.id for base in pool_at(pos)):
                        return False

                def proposed(pos: Vec3) -> BlockState | None:
                    return updates[pos] if pos in updates else read(pos)

                proposed_locks = (locks - updates.keys()) | {pos for pos, state in updates.items() if fixed_corner(state)}
                for pos, state in updates.items():
                    if not preserves_neighbors(pos, state, proposed, proposed_locks):
                        return False
                affected = {pos + offset for pos in updates for offset in _REPAIR_NEIGHBORS}
                for pos in affected & states.keys():
                    state = proposed(pos)
                    if not _is_air(state):
                        adjacent = neighbors_at(pos, proposed)
                        if (not backing_allows(pos, state, adjacent) or not self._allows(state, adjacent)
                                or not invariant_allows(pos, state)
                                or self._connected(pos, state, proposed, proposed_locks) != state):
                            return False
                if (not columns_allow(updates, proposed) or not caps_allow(updates, proposed, proposed_locks)
                        or not extrusions_allow(updates, proposed) or not stairs_allow(updates, proposed, proposed_locks)
                        or not all(double_allows(pos, proposed(pos), proposed, proposed_locks)
                                   for pos in affected & states.keys())):
                    return False
                if commit:
                    states.update(updates)
                    locks.difference_update(updates)
                    locks.update(proposed_locks)
                return True

            def seal(preserve_locks: bool = False) -> None:
                nonlocal repair_locks
                repair_locks = locks.copy() if preserve_locks else ()
                self._seal_shell(
                    field, volume, source_id, clearances, seeds, read, targets,
                    repair_candidates, apply_repair,
                )

            seal()
            # 先行単セル更新から、初回修復で確定した接地層を維持する。
            ground_y = ground_level()

        orbit_updates = pair_updates = 0
        pass_limit_reached = False
        neighborhood_delta = 0.0
        if not carve_only:
            faces = _FaceTable(self.masks)
            symmetry = _repair_symmetry_group(field)[1:]
            fractional_symmetry = []
            for matrix, offset in _symmetry_generators(field):
                if not np.allclose(offset, np.rint(offset), rtol=0, atol=1e-9):
                    transform = Transform(tuple(map(tuple, matrix.tolist())), Vec3(0, 0, 0))
                    start, shift = np.divmod(np.rint(offset * 16).astype(int), 16)
                    fractional_symmetry.append((transform, Vec3(*map(int, start)), shift))
            @cache
            def visual_key(state: BlockState) -> bytes | None:
                try:
                    return self.masks.key(state)
                except WorldForgeError:
                    return None

            def read_key(pos: Vec3, get_block: Callable[[Vec3], BlockState | None] = read) -> bytes | None:
                state = get_block(pos)
                return _AIR_KEY if _is_air(state) else visual_key(state)

            @lru_cache(maxsize=512)
            def density_at(pos: Vec3) -> np.ndarray:
                target = targets.get(pos)
                if target is None:
                    if field.bounds.contains(pos) and editable_at(pos) is None:
                        return _macro_mean(unpack_occupancy16(sample_cell_occupancy_mask(field, pos)[0]))
                    return np.zeros((4, 4, 4), dtype=np.float32)
                return _macro_mean(unpack_occupancy16(target.mask))

            @cache
            def transformed_key(key: bytes, transform: Transform) -> bytes:
                return _transform_mask(self.masks.masks[key], transform)

            @lru_cache(maxsize=8192)
            def lattice_error(key: bytes, transform: Transform, other: bytes) -> int:
                return (int.from_bytes(transformed_key(key, transform)) ^ int.from_bytes(other)).bit_count()

            identity = Transform.identity()
            inverse = {step: next(other for other in symmetry if step.then(other) == identity)
                       for step in symmetry}

            @lru_cache(maxsize=4096)
            def symmetry_endpoints(pos: Vec3) -> tuple[tuple[Vec3 | None, Vec3], ...]:
                return tuple(
                    (point if field.bounds.contains(point := step.apply(pos)) else None, inverse[step].apply(pos))
                    for step in symmetry
                )

            def lattice_delta(
                changed: Collection[Vec3], before: Callable[[Vec3], bytes | None],
                after: Callable[[Vec3], bytes | None],
            ) -> int | None:
                changed_set = set(changed)
                endpoints = [(before(pos), after(pos), symmetry_endpoints(pos)) for pos in changed]
                delta = 0
                for i, transform in enumerate(symmetry):
                    old_error = new_error = 0
                    for old, new, points in endpoints:
                        dest, source = points[i]
                        if dest is not None:
                            if old is not None and (other := before(dest)) is not None:
                                old_error += lattice_error(old, transform, other)
                            if new is not None and (other := after(dest)) is not None:
                                new_error += lattice_error(new, transform, other)
                        if source not in changed_set and source in targets:
                            other = before(source)
                            if other is not None and old is not None:
                                old_error += lattice_error(other, transform, old)
                            if other is not None and new is not None:
                                new_error += lattice_error(other, transform, new)
                    if old_error == 0 and new_error > 0:
                        return None
                    delta += new_error - old_error
                return delta

            def fractional_cost(
                pos: Vec3, key: bytes, get_key: Callable[[Vec3], bytes | None],
            ) -> int:
                error = 0
                for transform, offset, shift in fractional_symmetry:
                    base = transform.apply(pos) + offset
                    actual = np.empty((16, 16, 16), dtype=bool)
                    steps = tuple(Vec3(*coords) for coords in product(*(range(1 + int(v != 0)) for v in shift)))
                    keys = tuple(key if base + step == pos else get_key(base + step) for step in steps)
                    if None in keys:
                        continue
                    for step, other_key in zip(steps, keys, strict=True):
                        source, dest = [], []
                        for axis in (1, 2, 0):
                            begin = max(0, 16 * step[axis] - shift[axis])
                            end = min(16, 16 * (step[axis] + 1) - shift[axis])
                            start = begin + shift[axis] - 16 * step[axis]
                            source.append(slice(start, start + end - begin))
                            dest.append(slice(begin, end))
                        actual[tuple(dest)] = unpack_occupancy16(self.masks.masks[other_key])[tuple(source)]
                    expected = np.frombuffer(transformed_key(key, transform), dtype=np.uint64)
                    error += int(occupancy_xor_counts(expected, pack_occupancy16(actual)[None, :])[0])
                return error

            def symmetry_cost(pos: Vec3, key: bytes) -> int:
                return sum(
                    lattice_error(key, transform, other_key)
                    for transform in symmetry if field.bounds.contains(other := transform.apply(pos))
                    if (other_key := key if other == pos else read_key(other)) is not None
                ) + fractional_cost(pos, key, read_key)

            def can_update(pos: Vec3, candidate: BlockState) -> bool:
                if not invariant_allows(pos, candidate) or not preserves_neighbors(pos, candidate):
                    return False

                def proposed(point: Vec3) -> BlockState | None:
                    return candidate if point == pos else read(point)

                candidate_locks = locks if (pos in locks) == fixed_corner(candidate) else locks ^ {pos}
                updates = {pos: candidate}
                if (not columns_allow(updates, proposed) or not caps_allow(updates, proposed, candidate_locks)
                        or not extrusions_allow(updates, proposed) or not stairs_allow(updates, proposed, candidate_locks)
                        or (pos in ridge_tips and not _is_air(candidate)) or not plate_allows(pos, candidate)
                        or not double_allows(pos, candidate, proposed, candidate_locks)):
                    return False
                for offset in _REPAIR_NEIGHBORS:
                    other = pos + offset
                    if other == pos or other not in states or _is_air(state := states[other]):
                        continue
                    if offset in _STEPS:
                        backing_required = requires_backing(other, state)
                        if backing_required or self.constraints.respect_physics:
                            adjacent = neighbors_at(other, proposed)
                            if ((backing_required and not self._has_trapdoor_backing(state, adjacent))
                                    or (self.constraints.respect_physics and not self._allows(state, adjacent))):
                                return False
                    if (offset in _CONNECTION_OFFSETS and _auto_kind(state) in _CONNECTION_KINDS
                            and self._connected(other, state, proposed, candidate_locks) != state):
                        return False
                return True

            def preserves_shell(pos: Vec3, candidate: BlockState) -> bool:
                if not closed:
                    return True

                def proposed(point: Vec3) -> BlockState | None:
                    return candidate if point == pos else read(point)

                if ground_y is not None and pos.y <= ground_y and ground_level(proposed) != ground_y:
                    return False
                try:
                    self._seal_shell(field, volume, source_id, clearances, seeds, proposed, targets,
                                     lambda point: (), lambda updates, commit: False)
                except WorldForgeError:
                    return False
                return True

            @lru_cache(maxsize=8192)
            def errors(pos: Vec3, key: bytes) -> tuple[int, int]:
                missing, excess = _volume_errors(targets[pos], (key,), self.masks)
                return int(missing[0]), int(excess[0])

            def candidate_sources(pos: Vec3, check_placement: bool):
                current = states[pos]
                actual = {current: self.masks.key(current)}
                sources = []
                original_state = None
                adjacent = neighbors_at(pos) if check_placement else {}
                for base in bases_with_original(pos, (AIR, *pool_at(pos))):
                    state = self._connected(pos, base, read, locks)
                    if (pos in host_cells and _is_air(state)) or (
                        check_placement and (not backing_allows(pos, state, adjacent)
                                             or not self._allows(state, adjacent)
                                             or not double_allows(pos, state, read, locks))
                    ):
                        continue
                    try:
                        actual[state] = self.masks.key(state)
                    except WorldForgeError:
                        if base != original[pos] or base in pool:
                            raise
                        continue
                    if base == original[pos]:
                        original_state = state
                    kind = _auto_kind(base)
                    if kind not in _LOOKAHEAD_KINDS or fixed_corner(base):
                        continue

                    def virtual_read(point: Vec3) -> BlockState | None:
                        neighbor = read(point)
                        target = targets.get(point)
                        if neighbor is not None and _auto_kind(neighbor) == kind:
                            return neighbor
                        if not _is_air(neighbor) or (target is not None and target.count >= 256):
                            return assumed
                        return neighbor

                    if kind == "stairs":
                        # 仮の直交階段は、左右どちらからでも接続できるか調べる。
                        directions = ("east", "west") if base.get("facing") in ("north", "south") else (
                            "north", "south",
                        )
                        assumptions = tuple(base.with_property("facing", face) for face in directions)
                    else:
                        assumptions = (base,)
                    lookahead = []
                    for assumed in assumptions:
                        connected = self.linker.resolve_local_state(pos, base, virtual_read, locked_positions=locks)
                        lookahead.append((assumed, self.masks.key(connected)))
                    sources.append((base, state, lookahead))
                return actual, sources, original_state

            pair_sources = {}

            def candidate_table(
                pos: Vec3, partner: Vec3 | None = None,
            ) -> tuple[dict[BlockState, bytes], dict[BlockState, bytes], BlockState | None]:
                if partner is None:
                    actual, sources, original_state = candidate_sources(pos, check_placement=True)
                else:
                    if pos not in pair_sources:
                        pair_sources[pos] = candidate_sources(pos, check_placement=False)
                    actual, sources, original_state = pair_sources[pos]

                def rank(key: bytes) -> int:
                    missing, excess = errors(pos, key)
                    return 100 * missing + 115 * excess

                virtual = {}
                for base, state, lookahead in sources:
                    keys = [virtual.get(state, actual[state])]
                    for assumed, key in lookahead:
                        keys.append(key)
                        if partner is not None:
                            connected = self.linker.resolve_local_state(
                                pos, base, lambda point: assumed if point == partner else read(point),
                                locked_positions=locks,
                            )
                            keys.append(self.masks.key(connected))
                    legal = [key for key in keys if invariant_allows(pos, state, key)]
                    if legal:
                        virtual[state] = min(legal, key=rank)
                return actual, virtual, original_state

            def top_candidates(pos: Vec3, actual: Mapping[BlockState, bytes],
                               virtual: Mapping[BlockState, bytes], old: BlockState | None) -> tuple[BlockState, ...]:
                return _top_candidates(actual, targets[pos], self.masks, old, states[pos], virtual,
                                       lambda state, key: invariant_allows(pos, state, key))

            @lru_cache(maxsize=4096)
            def normal_from_keys(keys: tuple[bytes | None, ...]) -> tuple[float, ...] | None:
                if None in keys:
                    return None
                faces.include(keys)
                areas = faces.areas(faces.rows[keys[0]], [faces.rows[key] for key in keys[1:]])
                normal = areas[1::2] - areas[::2]
                magnitude = np.linalg.norm(normal)
                return tuple(normal / magnitude) if magnitude else None

            def boundary_normal(pos: Vec3) -> tuple[float, ...] | None:
                return normal_from_keys(tuple(read_key(point) for point in (pos, *(pos + s for s in _STEPS))))

            boundary = []
            target_volume = missing_total = excess_total = 0
            for pos, target in targets.items():
                current_key = read_key(pos)
                if current_key is None:
                    continue
                target_volume += target.count
                if (target.mask is _FULL and current_key == _FULL_KEY
                        or target.mask is _EMPTY and current_key == _AIR_KEY):
                    continue
                misses, extras = _volume_errors(target, (current_key,), self.masks)
                missing, excess = int(misses[0]), int(extras[0])
                missing_total += missing
                excess_total += excess
                if target.distance is not None and missing + excess:
                    boundary.append(pos)
            minimum_iou = ((target_volume - missing_total) / max(1, target_volume + excess_total)
                           - weights.iou_loss)

            for pos in boundary:
                target = targets[pos]
                current = states[pos]
                points = tuple(pos + step for step in _STEPS)
                neighbor_keys = tuple(map(read_key, points))
                if None in neighbor_keys:
                    continue
                actual, virtual, original_state = candidate_table(pos)
                candidates = top_candidates(pos, actual, virtual, original_state)
                keys = tuple(dict.fromkeys(actual[state] for state in candidates))
                missing, excess = _volume_errors(target, keys, self.masks)
                volumes = dict(zip(keys, zip(map(int, missing), map(int, excess), strict=True), strict=True))
                old_key = actual[current]
                old_missing, old_excess = volumes[old_key]
                far = target.distance.reshape(4, 4, 4) >= _MAX_OUTWARD_DISTANCE
                distant = (
                    pack_occupancy16(far.repeat(4, axis=0).repeat(4, axis=1).repeat(4, axis=2))
                    & ~target.mask & ~self.masks.masks[old_key]
                    if far.any() else _EMPTY
                )
                allowed = [current]
                for candidate in candidates:
                    key = actual[candidate]
                    if key == old_key:
                        continue
                    miss, extra = volumes[key]
                    iou = (target_volume - missing_total + old_missing - miss) / max(
                        1, target_volume + excess_total - old_excess + extra,
                    )
                    if (iou >= minimum_iou and not np.any(self.masks.masks[key] & distant)
                            and can_update(pos, candidate)):
                        allowed.append(candidate)
                if len(allowed) == 1:
                    continue
                # 単セル更新で既存の対称関係を崩す候補は、軌道を扱う後段へ残す。
                symmetry_costs = {actual[state]: symmetry_cost(pos, actual[state]) for state in allowed}
                allowed = [state for state in allowed
                           if symmetry_costs[actual[state]] <= symmetry_costs[old_key]]
                if fractional_symmetry and symmetry:
                    allowed = [
                        state for state in allowed if state == current or lattice_delta(
                            (pos,), read_key, lambda point: actual[state] if point == pos else read_key(point),
                        ) is not None
                    ]
                if len(allowed) == 1:
                    continue
                features = _features(pos, density_at, target.smooth)
                adjacent_targets = tuple(
                    targets[other] if other in targets and cell_role(other) == cell_role(pos) else None
                    for other in points
                )
                normals = tuple(
                    boundary_normal(other) if features.curvature is not None and other_target is not None
                    and other_target.smooth else None
                    for other, other_target in zip(points, adjacent_targets, strict=True)
                )
                keys = tuple(dict.fromkeys(actual[state] for state in allowed))
                quality = _quality_scores(
                    target, features, keys, neighbor_keys, adjacent_targets, faces, weights, normals,
                )
                energy = dict(zip(keys, quality, strict=True))
                target._find_frames()

                def rank(state: BlockState) -> tuple[float, int, bool, int, tuple[int, tuple[int, ...]], bool, str]:
                    key = actual[state]
                    return (round(energy[key] - energy[old_key], 9), sum(volumes[key]), state != current,
                            symmetry_costs[key], target.frame_rank(key, self.masks),
                            state.get("half") == "top" or state.get("type") == "top", state.to_string())

                for selected in sorted(allowed, key=rank):
                    if selected == current:
                        break
                    if preserves_shell(pos, selected) and apply_updates({pos: selected}):
                        miss, extra = volumes[actual[selected]]
                        missing_total += miss - old_missing
                        excess_total += extra - old_excess
                        break

            def optimize_neighborhood() -> tuple[int, int, bool, float]:
                authored_open = not closed and role is not None
                stepped_prism = (not closed and not carve_only and isinstance(field, LoftField)
                                 and field._twist_layers is not None)
                current_keys = {pos: read_key(pos) for pos in states}

                @lru_cache(maxsize=4096)
                def outside_key(pos: Vec3) -> bytes | None:
                    return read_key(pos, volume.get)

                def key_at(pos: Vec3) -> bytes | None:
                    return current_keys[pos] if pos in current_keys else outside_key(pos)

                def volume_error(
                    positions: Collection[Vec3], get_key: Callable[[Vec3], bytes | None],
                ) -> tuple[int, int]:
                    counts = [errors(pos, key) for pos in positions if (key := get_key(pos)) is not None]
                    return sum(missing for missing, _ in counts), sum(excess for _, excess in counts)

                @lru_cache(maxsize=1024)
                def neighbors(pos: Vec3) -> tuple[Vec3, ...]:
                    return tuple(pos + step for step in _STEPS)

                @cache
                def feature_at(pos: Vec3) -> _Features:
                    return _features(pos, density_at, targets[pos].smooth)

                def adjacent_targets(pos: Vec3) -> tuple[_Target | None, ...]:
                    return tuple(targets.get(other) if other in targets and cell_role(other) == cell_role(pos)
                                 else None for other in neighbors(pos))

                @lru_cache(maxsize=8192)
                def quality(
                    pos: Vec3, key: bytes, adjacent: tuple[bytes, ...],
                    normals: tuple[tuple[float, ...] | None, ...],
                ) -> float:
                    return float(_quality_scores(
                        targets[pos], feature_at(pos), (key,), adjacent, adjacent_targets(pos),
                        faces, weights, normals,
                    )[0])

                def local_quality(pos: Vec3, get_key: Callable[[Vec3], bytes | None]) -> float:
                    key = get_key(pos)
                    points = neighbors(pos)
                    adjacent = tuple(get_key(point) for point in points)
                    if key is None or None in adjacent:
                        return 0.0
                    normals = (None,) * 6
                    if feature_at(pos).curvature is not None:
                        normals = tuple(
                            normal_from_keys((get_key(point), *map(get_key, neighbors(point))))
                            if target is not None and target.smooth else None
                            for point, target in zip(points, adjacent_targets(pos), strict=True)
                        )
                    return quality(pos, key, adjacent, normals)

                @lru_cache(maxsize=512)
                def geometry_readers(pos: Vec3) -> frozenset[Vec3]:
                    first = neighbors(pos)
                    return frozenset((pos, *first, *(other for point in first for other in neighbors(point))))

                # 部分セル位相では変換先の複数セルから元セルを逆引きする。
                fractional_readers: dict[Vec3, set[Vec3]] = {}
                for pos in targets:
                    for transform, offset, shift in fractional_symmetry:
                        base = transform.apply(pos) + offset
                        for step in product(*(range(1 + int(v != 0)) for v in shift)):
                            fractional_readers.setdefault(base + Vec3(*step), set()).add(pos)

                @lru_cache(maxsize=1024)
                def symmetry_readers(pos: Vec3) -> frozenset[Vec3]:
                    return frozenset((pos, *fractional_readers.get(pos, ())))

                @lru_cache(maxsize=4096)
                def lattice_partners(pos: Vec3) -> tuple[tuple[Transform, Vec3], ...]:
                    return tuple((transform, point) for transform in symmetry
                                 if field.bounds.contains(point := transform.apply(pos)))

                def fractional_quality(pos: Vec3, get_key: Callable[[Vec3], bytes | None]) -> int:
                    key = get_key(pos)
                    return 0 if key is None else fractional_cost(pos, key, get_key)

                @cache
                def planar_column(pos: Vec3) -> bool:
                    target = targets[pos]
                    return target.distance is not None and all(
                        point in targets and np.array_equal(target.mask, targets[point].mask)
                        for point in neighbors(pos)[:2]
                    )

                def horizontal_exposure(pos: Vec3, get_key: Callable[[Vec3], bytes | None]) -> tuple[int, int]:
                    keys = (get_key(pos), *map(get_key, neighbors(pos)[:2]))
                    if None in keys:
                        return 0, 0
                    faces.include(keys)
                    row, below, above = map(faces.rows.__getitem__, keys)
                    down = int(faces.internal[row][0] + faces.exposed[0, row, below])
                    up = int(faces.internal[row][1] + faces.exposed[1, row, above])
                    return down + up, min(down, up)

                def energy_delta(
                    changed: Collection[Vec3], before: Callable[[Vec3], bytes | None],
                    after: Callable[[Vec3], bytes | None],
                ) -> float:
                    first_ring = {point for pos in changed for point in (pos, *neighbors(pos))} & targets.keys()
                    # 鉛直に一定な断面では、中央層に新しい水平露出面を増やさない。
                    exposure = folds = 0
                    for pos in first_ring:
                        if planar_column(pos):
                            old_exposure, old_folds = horizontal_exposure(pos, before)
                            new_exposure, new_folds = horizontal_exposure(pos, after)
                            exposure += new_exposure - old_exposure
                            folds += new_folds - old_folds
                    if exposure > 0 or folds > 0:
                        return float("inf")
                    symmetry_delta = lattice_delta(changed, before, after) if symmetry else 0
                    if symmetry_delta is None:
                        return float("inf")
                    if fractional_symmetry:
                        symmetric = {point for pos in changed for point in symmetry_readers(pos)} & targets.keys()
                        symmetry_delta += sum(fractional_quality(pos, after) - fractional_quality(pos, before)
                                              for pos in sorted(symmetric, key=tuple))
                    geometry = first_ring | {
                        point for pos in changed for point in geometry_readers(pos)
                        if point in targets and point not in first_ring and feature_at(point).curvature is not None
                    }
                    return fsum((
                        fsum(local_quality(pos, after) - local_quality(pos, before)
                             for pos in sorted(geometry, key=tuple)),
                        0.15 * symmetry_delta / (4096 * max(1, len(symmetry) + len(fractional_symmetry))),
                        0.005 * sum(int(after(pos) != _AIR_KEY) - int(before(pos) != _AIR_KEY) for pos in changed),
                    ))

                @cache
                def distant_mask(pos: Vec3) -> np.ndarray:
                    return _distant_mask(targets[pos])

                def precision_allows(
                    changed: Collection[Vec3], before: Callable[[Vec3], bytes | None],
                    after: Callable[[Vec3], bytes | None], missing: int, excess: int,
                ) -> bool:
                    for pos in changed:
                        new = self.masks.masks[after(pos)]
                        old = self.masks.masks.get(before(pos), _EMPTY)
                        if authored_open and np.any((new ^ old) & (new ^ targets[pos].mask)):
                            return False
                        if np.any(new & ~old & distant_mask(pos)):
                            return False
                    return (target_volume - missing) / max(1, target_volume + excess) >= minimum_iou

                @cache
                def placement_key(state: BlockState) -> BlockState:
                    kind = _auto_kind(state)
                    automatic = {
                        "wall": (*HORIZONTAL, "up"), "fence": HORIZONTAL, "pane": HORIZONTAL,
                        "fence_gate": ("in_wall",), "leaves": ("persistent",),
                        "stairs": () if self.fixed_corners else ("shape",),
                    }.get(kind, ())
                    record = self.index.get(state.id)
                    if record is not None:
                        state = state.with_defaults(record.default_properties)
                    return BlockState(state.id, tuple(item for item in state.properties if item[0] not in automatic))

                @cache
                def placements_at(pos: Vec3) -> frozenset[BlockState]:
                    return frozenset(placement_key(state) for state in bases_with_original(pos, pool_at(pos)))

                @cache
                def has_cutout_trapdoor(bases: tuple[BlockState, ...], excluded_ids: frozenset[str]) -> bool:
                    return any(cutout_trapdoor(state.id) and state.id not in excluded_ids for state in bases)

                neighbor_sensitive = (self.constraints.respect_physics or self.constraints.normal_placement_only
                                      or self.constraints.survival_state_only
                                      or (active_rules.require_cutout_trapdoor_backing and any(
                                          has_cutout_trapdoor(pool_at(pos), explicit_ids_at(pos)) for pos in states
                                      )))

                @lru_cache(maxsize=8192)
                def allowed_with_neighbors(
                    state: BlockState, adjacent: tuple[BlockState | None, ...], requires_backing: bool,
                ) -> bool:
                    blocks = {face: other for face, other in zip(_FACES, adjacent) if other is not None}
                    return ((not requires_backing or self._has_trapdoor_backing(state, blocks))
                            and self._allows(state, blocks))

                def hard_allows(
                    updates: Mapping[Vec3, BlockState], proposed: Callable[[Vec3], BlockState | None],
                    proposed_locks: Collection[Vec3],
                ) -> bool:
                    for pos, state in updates.items():
                        # 開いた役割付き形状では、基準配置の占有範囲を維持する。
                        if authored_open and _is_air(state) != _is_air(states[pos]):
                            return False
                        # 段階回転の輪郭を、目標が半分を超える全ブロックの削除で丸めない。
                        if (stepped_prism and _is_air(state) and targets[pos].count > 2048
                                and key_at(pos) == _FULL_KEY):
                            return False
                        if (pos in locks or pos in seeds or (pos in host_cells and _is_air(state))
                                or (pos in ridge_tips and not _is_air(state)) or not plate_allows(pos, state)
                                or not invariant_allows(pos, state)
                                or (not _is_air(state) and placement_key(state) not in placements_at(pos))):
                            return False
                    affected = set(updates)
                    if neighbor_sensitive:
                        affected.update(point for pos in updates for point in neighbors(pos) if point in states)
                    return (
                        all(_is_air(state := proposed(pos)) or allowed_with_neighbors(
                            state, tuple(map(proposed, neighbors(pos))) if neighbor_sensitive else (),
                            requires_backing(pos, state),
                        ) for pos in affected)
                        and all(preserves_neighbors(pos, state, proposed, proposed_locks)
                                for pos, state in updates.items())
                        and columns_allow(updates, proposed)
                        and extrusions_allow(updates, proposed)
                        and stairs_allow(updates, proposed, proposed_locks)
                        and caps_allow(updates, proposed, proposed_locks)
                        and all(double_allows(pos, proposed(pos), proposed, proposed_locks)
                                for pos in affected)
                    )

                total_missing, total_excess = volume_error(states.keys(), key_at)
                sweep_delta = 0.0

                def choose(
                    plans: Iterable[dict[Vec3, BlockState]], orbit_pos: Vec3 | None = None, *, pair: bool = False,
                ) -> bool:
                    nonlocal total_missing, total_excess, sweep_delta
                    best_delta = -1e-9
                    best = None
                    for plan in plans:
                        if not plan or any(pos in locks for pos in plan):
                            continue
                        proposed_locks = locks | {pos for pos, state in plan.items() if fixed_corner(state)}
                        trial = _resolve_trial(
                            plan, states, read, lambda pos, state, proposed:
                            state if pos in proposed_locks else self._connected(pos, state, proposed, proposed_locks),
                        )
                        if not trial or (pair and not plan.keys() <= trial.keys()):
                            continue

                        def proposed(pos: Vec3) -> BlockState | None:
                            return trial[pos] if pos in trial else read(pos)

                        if not hard_allows(trial, proposed, proposed_locks):
                            continue
                        if (ground_y is not None and any(pos.y == ground_y for pos in trial)
                                and not has_anchor(ground_y, proposed)):
                            continue
                        keys = {pos: self.masks.key(state) for pos, state in trial.items()}

                        def after(pos: Vec3) -> bytes | None:
                            return keys[pos] if pos in keys else key_at(pos)

                        if orbit_pos is not None and any(
                            after(point) != transformed_key(after(orbit_pos), transform)
                            for transform, point in lattice_partners(orbit_pos)
                        ):
                            continue
                        changed = tuple(pos for pos in keys if keys[pos] != key_at(pos))
                        if not changed:
                            continue
                        old_missing, old_excess = volume_error(changed, key_at)
                        new_missing, new_excess = volume_error(changed, after)
                        missing = total_missing - old_missing + new_missing
                        excess = total_excess - old_excess + new_excess
                        if not precision_allows(changed, key_at, after, missing, excess):
                            continue
                        delta = energy_delta(changed, key_at, after)
                        if delta < best_delta:
                            best_delta, best = delta, (trial, missing, excess)
                    if best is None:
                        return False
                    updates, total_missing, total_excess = best
                    states.update(updates)
                    current_keys.update((pos, self.masks.key(state)) for pos, state in updates.items())
                    locks.update(pos for pos, state in updates.items() if fixed_corner(state))
                    # 仮想接続の読み取り範囲が変わった候補表だけを破棄する。
                    if pair_sources:
                        for pos in updates:
                            for reader in _connection_readers(pos):
                                pair_sources.pop(reader, None)
                    sweep_delta += best_delta
                    return True

                def orbit_plan(pos: Vec3, state: BlockState) -> dict[Vec3, BlockState]:
                    members = {pos: state}
                    record = None if _is_air(state) else self.index.get(state.id)
                    for transform, point in lattice_partners(pos):
                        if point not in states or point in locks or point in seeds:
                            return {}
                        proposed = transform.apply_state(state)
                        if point in members and members[point] != proposed:
                            return {}
                        if not _is_air(proposed) and placement_key(proposed) not in placements_at(point):
                            return {}
                        if record is not None and any(
                            value not in record.properties.get(name, ()) for name, value in proposed.properties
                        ):
                            return {}
                        members[point] = proposed
                    return members

                def finish_pass(previous: dict[Vec3, BlockState], previous_locks: set[Vec3]) -> bool:
                    nonlocal total_missing, total_excess, target_volume, sweep_delta
                    if not closed:
                        return True

                    try:
                        seal(preserve_locks=True)
                        current_keys.update((pos, read_key(pos)) for pos in states)
                        target_volume = sum(target.count for target in targets.values())
                        total_missing, total_excess = volume_error(states.keys(), key_at)

                        @cache
                        def before(pos: Vec3) -> bytes | None:
                            if pos in previous:
                                return visual_key(previous[pos])
                            return outside_key(pos)

                        changed = tuple(pos for pos in states if key_at(pos) != before(pos))
                        if (ground_level() == ground_y
                                and precision_allows(changed, before, key_at, total_missing, total_excess)):
                            sweep_delta = energy_delta(changed, before, key_at)
                            if sweep_delta < -1e-9:
                                return True
                    except WorldForgeError:
                        pass
                    states.update(previous)
                    for pos in states.keys() - previous.keys():
                        del states[pos], original[pos], targets[pos]
                    current_keys.clear()
                    current_keys.update((pos, read_key(pos)) for pos in states)
                    target_volume = sum(target.count for target in targets.values())
                    locks.clear()
                    locks.update(previous_locks)
                    total_missing, total_excess = volume_error(states.keys(), key_at)
                    return False

                def candidates_at(pos: Vec3, partner: Vec3 | None = None) -> tuple[BlockState, ...]:
                    actual, virtual, old = candidate_table(pos, partner)
                    current = states[pos]
                    candidates = top_candidates(pos, actual, virtual, old)

                    def rank(state: BlockState) -> tuple[int, int, bool, str]:
                        key = actual[state] if active_rules.preserve_invariant_axes else virtual.get(state, actual[state])
                        missing, excess = errors(pos, key)
                        return 100 * missing + 115 * excess, missing + excess, state != current, state.to_string()

                    ranked = sorted(candidates, key=rank)
                    if partner is None:
                        return tuple(ranked)
                    unique, doubles = {}, {}
                    for state in ranked:
                        if state == current:
                            continue
                        signature = actual[state], virtual.get(state), _auto_kind(state)
                        if automatic_double(pos, state):
                            doubles.setdefault(signature, state)
                        if signature not in unique or (automatic_double(pos, unique[signature])
                                                       and not automatic_double(pos, state)):
                            unique[signature] = state
                    shortlist = list(islice(
                        (state for state in unique.values() if invariant_allows(pos, state, actual[state])), 3,
                    ))
                    connections = (state for state in unique.values()
                                   if state in virtual and virtual[state] != actual[state])
                    def connection_rank(state: BlockState) -> tuple[int, str]:
                        missing, excess = errors(pos, virtual[state])
                        return 100 * missing + 115 * excess, state.to_string()

                    connection = (
                        min(connections, key=connection_rank, default=None)
                        if active_rules.preserve_invariant_axes else next(connections, None)
                    )
                    if connection is not None and connection not in shortlist:
                        if len(shortlist) == 3:
                            shortlist.pop()
                        shortlist.append(connection)
                    # 同時更新でフルブロックが置けなくなる場合を仮配置で判定する。
                    shortlist.extend(state for (key, _, _), state in doubles.items()
                                     if state not in shortlist and any(actual[other] == key for other in shortlist))
                    return tuple(shortlist)

                ordered = tuple(sorted(boundary, key=lambda pos: (pos.y, pos.x, pos.z)))
                accepted_orbits = accepted_pairs = 0
                limit = False
                total_delta = 0.0
                for sweep in range(_COORDINATE_PASSES):
                    previous, previous_locks = states.copy(), locks.copy()
                    sweep_delta = 0.0
                    orbits = singles = 0
                    visited = set()
                    tested_orbits = set()
                    for pos in ordered:
                        if pos in visited or pos in locks:
                            continue
                        candidates = candidates_at(pos)
                        if symmetry and not fractional_symmetry and pos not in tested_orbits:
                            tested_orbits.update(point for _, point in lattice_partners(pos))
                            plans = tuple(plan for state in candidates if len(plan := orbit_plan(pos, state)) > 1)
                            if plans and choose(plans, orbit_pos=pos):
                                visited.update(plans[0])
                                orbits += 1
                                continue
                        singles += choose({pos: state} for state in candidates)
                    if not (orbits or singles) or not finish_pass(previous, previous_locks):
                        break
                    accepted_orbits += orbits
                    total_delta += sweep_delta
                    limit |= sweep == _COORDINATE_PASSES - 1

                active = set(ordered)

                for sweep in range(_PAIR_PASSES):
                    pair_sources.clear()
                    edges = []
                    for pos in ordered:
                        if pos in locks:
                            continue
                        for face, step in enumerate(_STEPS):
                            other = pos + step
                            if (other not in targets or other in locks or not targets[other].count
                                    or (other in active and face % 2 == 0) or cell_role(pos) != cell_role(other)):
                                continue
                            left, right = (pos, other) if face % 2 else (other, pos)
                            a, b = key_at(left), key_at(right)
                            if a is None or b is None:
                                continue
                            faces.include((a, b))
                            axis = face // 2
                            expected = (target_faces(left)[axis * 2 + 1]
                                        ^ target_faces(right)[axis * 2]).bit_count()
                            jump = max(0, int(faces.xor[axis, faces.rows[a], faces.rows[b]]) - expected) / 256
                            if not jump and other not in active:
                                continue
                            cost = jump + local_quality(pos, key_at) + local_quality(other, key_at)
                            if cost > 1e-9:
                                edges.append((cost, left, right))
                    previous, previous_locks = states.copy(), locks.copy()
                    sweep_delta = 0.0
                    pairs = 0
                    for _, pos, other in sorted(edges, key=lambda edge: (-edge[0], tuple(edge[1]), tuple(edge[2]))):
                        if pos in locks or other in locks:
                            continue
                        pairs += choose(
                            ({pos: a, other: b}
                             for a, b in product(candidates_at(pos, other), candidates_at(other, pos))),
                            pair=True,
                        )
                    if not pairs or not finish_pass(previous, previous_locks):
                        break
                    accepted_pairs += pairs
                    total_delta += sweep_delta
                    limit |= sweep == _PAIR_PASSES - 1
                return accepted_orbits, accepted_pairs, limit, total_delta

            if any((weights.distance, weights.normal, weights.curvature, weights.continuity, weights.thickness)):
                orbit_updates, pair_updates, pass_limit_reached, neighborhood_delta = optimize_neighborhood()

        if rejection is not None and not any(
            not _is_air(state) and (state != original[pos] or state in pool_at(pos))
            for pos, state in states.items()
        ):
            raise WorldForgeError(f"{source_id} の明示材を配置できません: {rejection}") from rejection

        if self.constraints.normal_placement_only and not carve_only:
            trial_volume = BlockVolume(write_bounds=write_bounds)
            for pos, state in volume:
                if pos not in states:
                    trial_volume.set(pos, state)
            for pos, state in states.items():
                if not _is_air(state):
                    trial_volume.set(pos, state)
            if self.linker.apply(trial_volume, locked_positions=locked_positions).modified_cells:
                # 全体を照合し、既存配置で既に生じる解決差分を除く。
                baseline = BlockVolume(write_bounds=write_bounds)
                for pos, state in volume:
                    baseline.set(pos, state)
                self.linker.apply(baseline, locked_positions=locked_positions)
                if any(state != read(pos) and (read(pos) != volume.get(pos) or state != baseline.get(pos))
                       for pos, state in trial_volume):
                    raise WorldForgeError(f"{source_id} の通常配置で接続状態が安定しません")

        maintained, replaced, added, carved = [], [], [], []
        for pos, state in states.items():
            old = original[pos]
            if state == old:
                if not _is_air(state):
                    maintained.append(pos)
                if role is None or carve_only or _is_air(state) or state not in pool_at(pos):
                    continue
            elif _is_air(state):
                carved.append(pos)
            elif _is_air(old):
                added.append(pos)
            else:
                replaced.append(pos)
            if carve_only:
                attrs, owner = volume.attributes(pos), volume.source_id_at(pos)
            else:
                selected = cell_role(pos)
                base = role_blocks.get(selected, block) if role_blocks and selected is not None else block
                base = BlockState.parse(base) if isinstance(base, str) else base
                axis_auto = state.get("axis") is not None and base.get("axis") is None
                attrs = (
                    CellAttributes(role=selected, element="basic_shape", face=face, axis_auto=axis_auto)
                    if role is not None else _ATTRIBUTES
                )
                owner = source_id
            if write_cell is not None:
                write_cell(pos, state, attrs)
                continue
            if state == old and attrs == volume.attributes(pos) and owner == volume.source_id_at(pos):
                continue
            volume.set(pos, state, attrs, source_id=owner)
        return ShapeSolveResult(
            tuple(maintained), tuple(replaced), tuple(added), tuple(carved), frozenset(locks - external_locks),
            orbit_updates, pair_updates, pass_limit_reached, neighborhood_delta,
        )

    def _seal_shell(
        self,
        field: GeometryField,
        volume: Volume,
        source_id: str,
        clearances: Sequence[ClearanceReservation],
        seeds: set[Vec3],
        read: Callable[[Vec3], BlockState | None],
        targets: Mapping[Vec3, _Target],
        candidates: Callable[[Vec3], Iterator[tuple[bytes, BlockState]]],
        apply: Callable[..., bool],
    ) -> None:
        bounds = field.bounds
        seals = _intentional_openings((), clearances, bounds)
        if any(not bounds.contains(pos) or pos in seals or not _is_air(read(pos)) for pos in seeds):
            raise WorldForgeError(f"{source_id} の閉鎖殻で保護空洞を空気として確保できません")
        shape_cache = VisualShapeCache(self.index.visual_shape)
        states = {}
        shapes = {}
        keys = dict.fromkeys(seals, _FULL_KEY)
        for x, y, z in product(*(range(bounds.min[i], bounds.max[i] + 1) for i in range(3))):
            pos = Vec3(x, y, z)
            state = read(pos)
            if state is not None and not _is_air(state) and (shape := shape_cache.get(state)).vis_boxes16:
                states[pos], shapes[pos] = state, shape
                if pos not in seals:
                    keys[pos] = self.masks.key(state)
        air = _AirConnectivity(self.masks)
        repaired: set[Vec3] = set()
        symmetry = _repair_symmetry_group(field)

        @cache
        def transformed_key(key: bytes, transform: Transform) -> bytes:
            if key == _FULL_KEY or transform == symmetry[0]:
                return key
            return _transform_mask(self.masks.masks[key], transform)

        def orbit(pos: Vec3, state: BlockState, key: bytes) -> dict[Vec3, BlockState] | None:
            members: dict[Vec3, BlockState] = {}
            for transform in symmetry:
                point = transform.apply(pos)
                if point in seeds or not bounds.contains(point):
                    return None
                if point in seals:
                    if key != _FULL_KEY:
                        return None
                    continue
                proposed = transform.apply_state(state)
                if point in members and members[point] != proposed:
                    return None
                try:
                    if self.masks.key(proposed) != transformed_key(key, transform):
                        return None
                except WorldForgeError:
                    return None
                members[point] = proposed
            return {point: state for point, state in members.items() if states.get(point) != state}

        def repair(
            positions: Collection[Vec3], acceptable: Callable[[Vec3, bytes, BlockState], bool], *,
            backing: bool | None = False,
            preserves_orbit: Callable[[Mapping[Vec3, BlockState]], bool] | None = None,
        ) -> bool:
            ranked = []
            for pos in sorted(set(positions) - seals - seeds, key=tuple):
                old_key = keys.get(pos, _AIR_KEY)
                if old_key == _FULL_KEY or (backing is not None and (old_key == _AIR_KEY) != backing):
                    continue
                choices, plans, losses = {}, {}, {}
                for key, state in candidates(pos):
                    if key == _AIR_KEY or key in choices or (backing and key != _FULL_KEY):
                        continue
                    updates = orbit(pos, state, key)
                    if not updates or (key != _FULL_KEY and updates.keys() & repaired):
                        continue
                    if not apply(updates, commit=False):
                        continue
                    previous = {point: states.get(point) for point in updates}
                    for point, proposed in updates.items():
                        states[point], shapes[point] = proposed, shape_cache.get(proposed)
                    try:
                        valid = acceptable(pos, key, state) and (preserves_orbit is None or preserves_orbit(updates))
                    finally:
                        for point, old in previous.items():
                            if old is None:
                                del states[point], shapes[point]
                            else:
                                states[point], shapes[point] = old, shape_cache.get(old)
                    if not valid:
                        continue
                    loss = 0
                    for point, proposed in updates.items():
                        before, after = keys.get(point, _AIR_KEY), self.masks.key(proposed)
                        errors = occupancy_xor_counts(
                            targets[point].mask, np.stack((self.masks.masks[before], self.masks.masks[after])),
                        )
                        loss += int(errors[1]) - int(errors[0])
                    choices[key], plans[key], losses[key] = state, updates, loss
                if choices:
                    minimum = min(losses.values())
                    selected = targets[pos].best(
                        {key: state for key, state in choices.items() if losses[key] == minimum}, self.masks,
                    )
                    key = self.masks.key(selected)
                    ranked.append((backing is not None and key == _FULL_KEY, minimum, tuple(pos), plans[key]))
            if not ranked:
                return False
            _, _, _, updates = min(ranked, key=lambda plan: plan[:3])
            if not apply(updates, commit=True):
                return False
            for pos, state in updates.items():
                keys[pos], states[pos], shapes[pos] = self.masks.key(state), state, shape_cache.get(state)
            repaired.update(updates)
            return True

        def touches(pos: Vec3, face: str, other: Vec3) -> bool:
            return is_valid_structural_contact(states[pos], shapes[pos], face, states[other], shapes[other])[0]

        while True:
            if path := air.leak_path(bounds, seeds, keys):
                indices = {pos: i for i, (pos, _, _) in enumerate(path[1:-1], 1)}

                def blocks_path(pos: Vec3, key: bytes, state: BlockState) -> bool:
                    i = indices[pos]
                    before, in_label, incoming = path[i - 1]
                    _, _, outgoing = path[i]
                    after, out_label, _ = path[i + 1]
                    incoming_face = OPPOSITE_FACE[incoming]
                    entry = air.face(keys.get(before, _AIR_KEY), incoming) == in_label
                    exit = air.face(keys.get(after, _AIR_KEY), OPPOSITE_FACE[outgoing]) == out_label
                    labels_in = set(air.face(key, incoming_face)[entry])
                    labels_out = set(air.face(key, outgoing)[exit])
                    return not ((labels_in & labels_out) - {0})

                if repair(indices, blocks_path):
                    continue
                # 完全開口では、目標殻が通る経路セルだけを裏打ち対象とする。
                if repair(
                    [pos for pos in indices if pos in targets and np.any(targets[pos].mask)],
                    blocks_path, backing=True,
                ):
                    continue
                raise WorldForgeError(f"{source_id} の保護空洞へ外気が到達します。漏洩経路を修復できません")

            gaps = detect_envelope_pinholes(volume, cells=(states, shapes), clearances=clearances)
            if gaps:
                origin, _, exterior, interior = _segment_air_spaces(bounds, set(states) | seals)
                changed = False
                for gap in gaps:
                    pos = gap.cells[0]
                    if pos in states:
                        def is_gap() -> bool:
                            return _verify_partial_block_subvoxel(pos, origin, exterior, interior, states, shapes, seals)

                        sites = (pos,)
                        backing_sites = tuple(pos + step for step in DIRECTIONS.values())
                    else:
                        pair = next(
                            ((a, b) for a, b, _ in _EDGE_AXIS_PAIRS
                             if _is_air_cell(pos + a + b, origin, exterior)
                             and {pos + a, pos + b} <= states.keys()
                             and not ({pos + a, pos + b} & seals)
                             and _verify_unbacked_seam_subvoxel(pos, a, b, states, shapes)),
                            None,
                        )
                        if pair is None:
                            continue
                        a, b = pair

                        def is_gap() -> bool:
                            return _verify_unbacked_seam_subvoxel(pos, a, b, states, shapes)

                        sites, backing_sites = (pos + a, pos + b), (pos, pos + a + b)
                    if not is_gap():
                        continue

                    was_partial = pos in states

                    def closes_gap(point: Vec3, key: bytes, state: BlockState) -> bool:
                        return (not was_partial and point in backing_sites) or not is_gap()

                    if repair(sites, closes_gap) or repair(backing_sites, closes_gap, backing=True):
                        changed = True
                        continue
                    raise WorldForgeError(f"{source_id} の漏洩シーム {pos} を修復できません")
                if not changed:
                    raise WorldForgeError(f"{source_id} の漏洩シームを再現して修復できません")
                continue

            contact = analyze_contacts(volume, ground_y=bounds.min.y - 1, cells=(states, shapes))
            floating = contact.pseudo_floating
            if not floating:
                if not field.is_closed_shell:
                    return
                connectivity = analyze_connectivity(volume, contact_analysis=contact)
                if not connectivity.ungrounded_components:
                    return
                labels = dict(zip(contact.positions, map(int, connectivity.labels), strict=True))
                detached = {pos for component in connectivity.ungrounded_components for pos in component}
                sites = set()
                for pos in detached:
                    for step in DIRECTIONS.values():
                        other = pos + step
                        if labels.get(other) == labels[pos]:
                            continue
                        sites.add(other)
                        if other in labels:
                            sites.add(pos)

                def bridges(pos: Vec3, key: bytes, candidate: BlockState) -> bool:
                    joined = {labels[pos]} if pos in labels else set()
                    for face, step in DIRECTIONS.items():
                        other = pos + step
                        if other in labels and touches(pos, face, other):
                            joined.add(labels[other])
                    return len(joined) > 1 and bool(joined - connectivity.grounded_components)

                def keeps_contacts(updates: Mapping[Vec3, BlockState]) -> bool:
                    for pos in updates:
                        idx = contact.pos_to_index.get(pos)
                        if idx is None:
                            if not any(
                                (other := pos + step) in labels and touches(pos, face, other)
                                for face, step in DIRECTIONS.items()
                            ):
                                return False
                        elif any(
                            contact.valid_contact6[idx, FACE_INDEX[face]] and not touches(pos, face, pos + step)
                            for face, step in DIRECTIONS.items()
                        ):
                            return False
                    return True

                if repair(sites, bridges, backing=None, preserves_orbit=keeps_contacts):
                    continue
                first = connectivity.ungrounded_components[0]
                raise WorldForgeError(f"{source_id} の非接地成分 {first[0]}（{len(first)} セル）を修復できません")
            for pos in floating:
                def contacts(point: Vec3, key: bytes, candidate: BlockState) -> bool:
                    return any(
                        is_valid_structural_contact(candidate, shape_cache.get(candidate), face, states[other], shapes[other])[0]
                        for face, step in DIRECTIONS.items() if (other := point + step) in states
                    )

                def backing_contact(point: Vec3, key: bytes, candidate: BlockState) -> bool:
                    return contacts(point, key, candidate) and any(
                        point + step in states and point + step != pos for step in DIRECTIONS.values()
                    ) and any(
                        is_valid_structural_contact(candidate, shape_cache.get(candidate), face, states[pos], shapes[pos])[0]
                        for face, step in DIRECTIONS.items() if point + step == pos
                    )

                if contacts(pos, keys[pos], states[pos]) or repair((pos,), contacts):
                    continue
                if not repair(
                    tuple(pos + step for step in DIRECTIONS.values()), backing_contact, backing=True,
                ):
                    raise WorldForgeError(f"{source_id} の点・辺接触セル {pos} を修復できません")
