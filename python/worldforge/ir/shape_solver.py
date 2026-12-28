"""連続占有場を BlockState の視覚形状で近似する。"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from dataclasses import dataclass
from functools import cache
from itertools import islice, product
from math import floor, sqrt

import numpy as np
from scipy.ndimage import label

from worldforge.blockdata.geometry import (
    occupancy_xor_counts,
    pack_occupancy16,
    rasterize_boxes16,
    unpack_occupancy16,
)
from worldforge.blockdata.index import BlockIndex, default_block_index
from worldforge.blockdata.store import load_full_visual_shapes
from worldforge.bridge.diff import AIR, is_block_entity
from worldforge.contracts.types import FACE_INDEX, OPPOSITE_FACE, BlockPhysicalShape
from worldforge.ir.auto_state import AutoStateLinker, _auto_kind, _is_air
from worldforge.ir.constraints import PlacementConstraints, _has_support
from worldforge.ir.geometry_field import GeometryField, _CELL_CENTERS, sample_cell_occupancy_mask
from worldforge.ir.schema import ClearanceReservation
from worldforge.model.block import BlockState
from worldforge.model.errors import WorldForgeError
from worldforge.model.transform import DIRECTIONS, HORIZONTAL, Transform
from worldforge.model.vec import AABB, Vec3
from worldforge.storage.volume import CellAttributes, RegionVolume, Volume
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

_EMPTY = np.zeros(64, dtype=np.uint64)
_FULL = np.full(64, np.iinfo(np.uint64).max, dtype=np.uint64)
_AIR_KEY = _EMPTY.tobytes()
_FULL_KEY = _FULL.tobytes()
_CORNER_STAIRS = ("outer_left", "outer_right", "inner_left", "inner_right")
_ATTRIBUTES = CellAttributes(element="basic_shape")
_PASSES = 8
_CONNECTION_KINDS = frozenset({"stairs", "fence", "pane", "wall", "fence_gate"})
_HORIZONTAL_STEPS = (Vec3(0, 0, 0), *(DIRECTIONS[face] for face in HORIZONTAL))
# 塀は上段の水平接続も参照し、各水平接続は隣の階段の解決済み状態を読む。
_CONNECTION_OFFSETS = frozenset(
    a + b + vertical for a in _HORIZONTAL_STEPS for b in _HORIZONTAL_STEPS
    for vertical in (Vec3(0, 0, 0), DIRECTIONS["down"])
)
_REPAIR_NEIGHBORS = _CONNECTION_OFFSETS | {offset * -1 for offset in _CONNECTION_OFFSETS} | set(DIRECTIONS.values())
_STATE_AXES = {
    "slab": ("type",),
    "stairs": ("facing", "half", "shape"),
    "trapdoor": ("facing", "half", "open", "powered"),
    "fence_gate": ("facing", "open"),
}
_FAMILY_SHAPES = frozenset({"full", "slab", "stairs", "wall", "trapdoor", "fence", "pane", "fence_gate"})
_SUBCELLS = np.arange(4096).reshape(16, 16, 16)
_COARSE = _SUBCELLS[np.ix_((1, 5, 10, 14), (1, 5, 10, 14), (1, 5, 10, 14))].ravel()
_MEDIUM_AXES = (1, 2, 5, 6, 9, 10, 13, 14)
_MEDIUM = _SUBCELLS[np.ix_(_MEDIUM_AXES, _MEDIUM_AXES, _MEDIUM_AXES)].ravel()
_FINE = _SUBCELLS.ravel()
_FACE_SLICES = {
    "up": (15, slice(None), slice(None)), "down": (0, slice(None), slice(None)),
    "south": (slice(None), 15, slice(None)), "north": (slice(None), 0, slice(None)),
    "east": (slice(None), slice(None), 15), "west": (slice(None), slice(None), 0),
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
    # Java 版 26.2 以降のベッドも、既存の家具として配置を保護する。
    return state is not None and (state.id.endswith("_bed") or is_block_entity(state))


@dataclass(frozen=True, slots=True)
class ShapeSolveResult:
    """書き込み対象セルの操作別座標と、固定するコーナー階段の座標。"""

    maintained_cells: tuple[Vec3, ...]
    replaced_cells: tuple[Vec3, ...]
    added_cells: tuple[Vec3, ...]
    carved_cells: tuple[Vec3, ...]
    locked_stair_positions: frozenset[Vec3]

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
        self.symmetries: dict[bytes, tuple[bytes, ...]] = {}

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
                self.masks[self.by_id[shape_id]] = mask
            key = self.by_id[shape_id]
        else:
            grid = np.zeros((16, 16, 16), dtype=np.bool_)
            rasterize_boxes16(grid, 0, 0, 0, self.index.visual_shape(state).vis_boxes16)
            mask = pack_occupancy16(grid)
            key = mask.tobytes()
            self.masks.setdefault(key, mask)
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


def _repair_symmetry_group(field: GeometryField) -> tuple[Transform, ...]:
    bounds = field.bounds
    lo, hi = field.extent if field.extent is not None else (tuple(bounds.min), np.asarray(tuple(bounds.max)) + 1)
    center = (np.asarray(lo) + hi - 1) / 2
    identity = Transform.identity()
    generators = []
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
        offset = center - matrix @ center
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


class _Target:
    def __init__(self, mask: np.ndarray) -> None:
        self.mask = mask
        self.errors: dict[bytes, int] = {}
        self.frames: tuple[int, ...] = ()
        self.ranks: dict[bytes, tuple[int, bytes]] = {}
        self.symmetry_costs: dict[bytes, int] = {}

    def best(
        self, candidates: dict[bytes, BlockState], masks: _VisualMasks,
        rotation_penalty: Callable[[bytes], int] | None = None,
        *,
        prefer_symmetry: bool = False,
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

        # 最小誤差の中では、目標の対称変換で変わる形状が少ない候補を優先する。
        def rank(key: bytes) -> tuple[int, bytes]:
            if key not in self.ranks:
                views = masks.views(key)
                orbit = {views[i] for i in self.frames}
                self.ranks[key] = len(orbit), min(orbit)
            return self.ranks[key]

        return candidates[min(tied, key=rank)]

    def _find_frames(self) -> None:
        if not self.frames:
            views = _symmetry_views(self.mask)
            canonical = min(views)
            self.frames = tuple(i for i, view in enumerate(views) if view == canonical)


def _probe_cell_without_bound(field: GeometryField, pos: Vec3) -> tuple[np.ndarray, int]:
    points = _CELL_CENTERS + tuple(pos)
    occupied = np.zeros(4096, dtype=np.bool_)
    sampled = np.zeros(4096, dtype=np.bool_)
    for level in (_COARSE, _MEDIUM, _FINE):
        pending = level[~sampled[level]]
        occupied[pending] = field.eval_signed(points[pending]) < 0.0
        sampled[pending] = True
        count = np.count_nonzero(occupied[level])
        if level is not _FINE and 0 < count < len(level):
            # 符号が混在するセルは境界と確定できるので、残りを一括で評価する。
            occupied[~sampled] = field.eval_signed(points[~sampled]) < 0.0
            break
    return pack_occupancy16(occupied.reshape(16, 16, 16)), int(np.count_nonzero(occupied))


def _targets(
    field: GeometryField, cells: Iterator[tuple[Vec3, BlockState]],
) -> Iterator[tuple[Vec3, BlockState, _Target]]:
    bound = field.lipschitz_bound
    uniform = (_Target(_EMPTY), _Target(_FULL))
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
                mask, count = (
                    _probe_cell_without_bound(field, pos)
                    if bound is None else sample_cell_occupancy_mask(field, pos)
                )
                target = _Target(mask) if 0 < count < 4096 else uniform[int(count == 4096)]
            if target.mask is not _EMPTY or old != AIR:
                yield pos, old, target


class VoxelShapeSolver:
    """材質ファミリーと明示パレットから候補を選び、指定 Volume の編集可能セルへ書き込む。"""

    def __init__(
        self,
        index: BlockIndex | None = None,
        *,
        constraints: PlacementConstraints = PlacementConstraints(),
        allow_strict_states: bool | None = None,
        runtime_shapes: Mapping[str, BlockPhysicalShape] | None = None,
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

    def _palette(self, block: BlockState | str, palette: Sequence[BlockState | str]) -> tuple[BlockState, ...]:
        base = BlockState.parse(block) if isinstance(block, str) else block
        record = self.index.get(base.id)
        family = () if record is None else tuple(
            variant for shape, variant in record.family_variants.items() if shape in _FAMILY_SHAPES
        )
        states: dict[BlockState, None] = {}
        for entry in (base, *family, *palette):
            state = BlockState.parse(entry) if isinstance(entry, str) else entry
            if _is_protected_block(state) or _is_air(state) or self.index.get(state.id) is None:
                continue
            if state.id in self.constraints.denied_blocks or (
                self.constraints.denied_tags & self.index.block_tags_for(state.id)
            ):
                continue
            variant = self.constraints.copper_variant(state, self.index)
            rec = self.index.get(variant.id)
            assert rec is not None
            varying = _STATE_AXES.get(rec.shape, ())
            axes = tuple(key for key in varying if key in rec.properties)
            values = [
                ("straight",) if key == "shape" and not self.fixed_corners else rec.properties[key]
                for key in axes
            ]
            for combination in product(*values):
                props = dict(rec.default_properties) | dict(variant.properties) | dict(zip(axes, combination))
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

    def solve(
        self,
        field: GeometryField,
        volume: Volume,
        block: BlockState | str,
        *,
        source_id: str,
        palette: Sequence[BlockState | str] = (),
        editable_source_ids: Collection[str] = (),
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
        """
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
            if pos in entities or _is_protected_block(state) or volume.attributes(pos).reserved:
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
        pool = self._palette(block, palette)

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
            return self._palette(role_blocks[selected], ()) if role_blocks and selected in role_blocks else pool

        @cache
        def original_pool(state: BlockState) -> tuple[BlockState, ...]:
            return self._palette(state, ())

        def pool_at(pos: Vec3) -> tuple[BlockState, ...]:
            if carve_only:
                return original_pool(original[pos])
            selected = cell_role(pos)
            return material_pool(selected) if selected is not None else pool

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

        def apply_updates(updates: Mapping[Vec3, BlockState]) -> bool:
            changed = False
            for pos, state in updates.items():
                if pos in host_cells and _is_air(state):
                    state = original[pos]
                if state == states[pos] or not preserves_neighbors(pos, state):
                    continue
                states[pos] = state
                if fixed_corner(state):
                    locks.add(pos)
                else:
                    locks.discard(pos)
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

        def best_state(pos: Vec3, bases: Sequence[BlockState]) -> BlockState:
            target = targets[pos]
            if target.mask is _EMPTY and preserves_neighbors(pos, AIR):
                return AIR
            adjacent = neighbors_at(pos)
            candidates = {_AIR_KEY: AIR} if preserves_neighbors(pos, AIR) else {}
            previous = original[pos]
            if carve_only or role is None or previous in pool_at(pos):
                bases = (previous, *bases)
            for base in bases:
                resolved = self._connected(pos, base, read, locks)
                if not self._allows(resolved, adjacent):
                    record_rejection(pos, resolved, adjacent)
                    continue
                if not preserves_neighbors(pos, resolved):
                    continue
                try:
                    key = self.masks.key(resolved)
                except WorldForgeError:
                    if base != original[pos] or base in pool:
                        raise
                    continue
                if carve_only and np.any(self.masks.masks[key] & ~self.masks.masks[self.masks.key(original[pos])]):
                    continue
                candidates.setdefault(key, resolved)
            return target.best(
                candidates, self.masks, rotation_penalty, prefer_symmetry=closed,
            ) if candidates else states[pos]

        # 一様な深部には全占有候補を先に置き、境界の接続評価から参照できるようにする。
        @cache
        def full_pool(bases: tuple[BlockState, ...]) -> tuple[BlockState, ...]:
            return tuple(state for state in bases if self.masks.key(state) == _FULL_KEY)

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

        # 候補の入れ替えを止めた後、接続と支持を現在の配置に対して確定する。
        # 接続状態が循環するセルは空気に戻すため、各再試行で未確定セルが減る。
        while True:
            for _ in range(_PASSES):
                changes: dict[Vec3, BlockState] = {}
                for pos, state in states.items():
                    if _is_air(state):
                        continue
                    resolved = self._connected(pos, state, read, locks)
                    adjacent = neighbors_at(pos)
                    if not self._allows(resolved, adjacent):
                        record_rejection(pos, resolved, adjacent)
                        resolved = AIR
                    if resolved != state:
                        changes[pos] = resolved
                if not apply_updates(changes):
                    break
            if not changes:
                break
            if not apply_updates(dict.fromkeys(changes, AIR)):
                # 保護セルを崩さずに安定化できない場合は、今回の変更を確定しない。
                states = original.copy()
                locks = external_locks | {pos for pos, state in states.items() if fixed_corner(state)}
                break

        if closed:
            def repair_site(pos: Vec3) -> bool:
                if pos in seeds:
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
                    if resolved != states[pos]:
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
                    if not _is_air(state) and (
                        not self._allows(state, neighbors_at(pos, proposed))
                        or self._connected(pos, state, proposed, proposed_locks) != state
                    ):
                        return False
                if commit:
                    states.update(updates)
                    locks.difference_update(updates)
                    locks.update(proposed_locks)
                return True

            self._seal_shell(
                field, volume, source_id, clearances, seeds, read, targets,
                repair_candidates, apply_repair,
            )

        if rejection is not None and not any(
            not _is_air(state) and (state != original[pos] or state in pool_at(pos))
            for pos, state in states.items()
        ):
            raise WorldForgeError(f"{source_id} の明示材を配置できません: {rejection}") from rejection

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
            if state == old and attrs == volume.attributes(pos) and owner == volume.source_id_at(pos):
                continue
            volume.set(pos, state, attrs, source_id=owner)
        return ShapeSolveResult(
            tuple(maintained), tuple(replaced), tuple(added), tuple(carved), frozenset(locks - external_locks),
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
            axes = (1, 2, 0)
            rows = tuple(transform.rows[axis] for axis in axes)
            order = tuple(axes.index(next(i for i, value in enumerate(row) if value)) for row in rows)
            flipped = tuple(i for i, row in enumerate(rows) if -1 in row)
            grid = unpack_occupancy16(self.masks.masks[key]).transpose(order)
            return pack_occupancy16(np.flip(grid, axis=flipped)).tobytes()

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
