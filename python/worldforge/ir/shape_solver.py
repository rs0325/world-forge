"""連続占有場を BlockState の視覚形状で近似する。"""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from dataclasses import dataclass
from functools import cache
from itertools import islice, product
from math import sqrt

import numpy as np

from worldforge.blockdata.geometry import (
    occupancy_xor_counts,
    pack_occupancy16,
    rasterize_boxes16,
    unpack_occupancy16,
)
from worldforge.blockdata.index import BlockIndex, default_block_index
from worldforge.blockdata.store import load_full_visual_shapes
from worldforge.bridge.diff import AIR, is_block_entity
from worldforge.contracts.types import BlockPhysicalShape
from worldforge.ir.auto_state import AutoStateLinker, _auto_kind, _is_air
from worldforge.ir.constraints import PlacementConstraints, _has_support
from worldforge.ir.geometry_field import GeometryField, _CELL_CENTERS, sample_cell_occupancy_mask
from worldforge.ir.schema import ClearanceReservation
from worldforge.model.block import BlockState
from worldforge.model.errors import WorldForgeError
from worldforge.model.transform import DIRECTIONS, HORIZONTAL
from worldforge.model.vec import Vec3
from worldforge.storage.volume import CellAttributes, RegionVolume, Volume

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


class _Target:
    def __init__(self, mask: np.ndarray) -> None:
        self.mask = mask
        self.errors: dict[bytes, int] = {}
        self.frames: tuple[int, ...] = ()
        self.ranks: dict[bytes, tuple[int, bytes]] = {}

    def best(self, candidates: dict[bytes, BlockState], masks: _VisualMasks) -> BlockState:
        missing = candidates.keys() - self.errors.keys()
        if missing:
            keys = tuple(missing)
            errors = occupancy_xor_counts(self.mask, np.stack([masks.masks[key] for key in keys]))
            self.errors.update(zip(keys, map(int, errors), strict=True))
        minimum = min(self.errors[key] for key in candidates)
        tied = [key for key in candidates if self.errors[key] == minimum]
        if len(tied) == 1:
            return candidates[tied[0]]
        if not self.frames:
            views = _symmetry_views(self.mask)
            canonical = min(views)
            self.frames = tuple(i for i, view in enumerate(views) if view == canonical)

        # 最小誤差の中では、目標の対称変換で変わる形状が少ない候補を優先する。
        def rank(key: bytes) -> tuple[int, bytes]:
            if key not in self.ranks:
                views = masks.views(key)
                orbit = {views[i] for i in self.frames}
                self.ranks[key] = len(orbit), min(orbit)
            return self.ranks[key]

        return candidates[min(tied, key=rank)]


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
    ) -> ShapeSolveResult:
        """範囲内の候補を選定し、空気と指定の出典に属するセルだけを更新する。

        予約、ベッド、BlockEntity は出典にかかわらず保護する。呼び出し元が保持する
        BlockEntity 座標と、範囲外の既存階段ロックは引数で渡せる。
        維持を選んだセルの属性と出典は保持し、追加・置換の出典は source_id とする。
        """
        editable = set(editable_source_ids) | {source_id}
        entities = set(block_entity_positions)
        write_bounds = volume.region if isinstance(volume, RegionVolume) else getattr(volume, "_write_bounds", None)
        lo, hi = field.bounds.min, field.bounds.max
        if write_bounds is not None:
            lo = Vec3.max(lo, write_bounds.min)
            hi = Vec3.min(hi, write_bounds.max)

        def editable_cells() -> Iterator[tuple[Vec3, BlockState]]:
            for x, y, z in product(*(range(lo[i], hi[i] + 1) for i in range(3))):
                pos = Vec3(x, y, z)
                state = volume.get(pos)
                if pos in entities or _is_protected_block(state) or volume.attributes(pos).reserved:
                    continue
                if any(clearance.bounds.contains(pos) for clearance in clearances):
                    continue
                if state is None or _is_air(state):
                    yield pos, AIR
                elif volume.source_id_at(pos) in editable:
                    yield pos, state

        original: dict[Vec3, BlockState] = {}
        targets: dict[Vec3, _Target] = {}
        for pos, state, target in _targets(field, editable_cells()):
            original[pos] = state
            targets[pos] = target
        pool = self._palette(block, palette)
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

        def preserves_neighbors(pos: Vec3, state: BlockState) -> bool:
            if state == states[pos]:
                return True
            connections = protected_connections(pos)
            support = protected_support(pos)
            if not connections and not support:
                return True

            def get_candidate(point: Vec3) -> BlockState | None:
                return state if point == pos else read(point)

            candidate_locks = locks
            if (pos in locks) != fixed_corner(state):
                candidate_locks = locks ^ {pos}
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
                if state == states[pos] or not preserves_neighbors(pos, state):
                    continue
                states[pos] = state
                if fixed_corner(state):
                    locks.add(pos)
                else:
                    locks.discard(pos)
                changed = True
            return changed

        def best_state(pos: Vec3, bases: Sequence[BlockState]) -> BlockState:
            target = targets[pos]
            if target.mask is _EMPTY and preserves_neighbors(pos, AIR):
                return AIR
            adjacent = neighbors_at(pos)
            candidates = {_AIR_KEY: AIR} if preserves_neighbors(pos, AIR) else {}
            for base in bases:
                resolved = self._connected(pos, base, read, locks)
                if not self._allows(resolved, adjacent) or not preserves_neighbors(pos, resolved):
                    continue
                try:
                    key = self.masks.key(resolved)
                except WorldForgeError:
                    if base != original[pos] or base in pool:
                        raise
                    continue
                candidates.setdefault(key, resolved)
            return target.best(candidates, self.masks) if candidates else states[pos]

        # 一様な深部には全占有候補を先に置き、境界の接続評価から参照できるようにする。
        full_pool = tuple(
            state for state in pool if self.masks.key(state) == _FULL_KEY
        )
        for pos, target in targets.items():
            if target.mask is _EMPTY:
                apply_updates({pos: best_state(pos, (original[pos], *pool))})
        for pos, target in targets.items():
            if target.mask is _FULL:
                apply_updates({pos: best_state(pos, (original[pos], *full_pool))})

        for _ in range(_PASSES):
            updated = {
                pos: best_state(pos, (original[pos], *pool))
                for pos, target in targets.items()
                if target.mask is not _FULL or states[pos] not in full_pool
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
                    if not self._allows(resolved, neighbors_at(pos)):
                        resolved = AIR
                    if resolved != state:
                        changes[pos] = resolved
                if not apply_updates(changes):
                    break
            if not changes:
                break
            if not apply_updates(dict.fromkeys(changes, AIR)):
                # 保護セルを崩さずに安定化できない場合は、今回の変更を確定しない。
                states = original
                locks = external_locks | {pos for pos, state in states.items() if fixed_corner(state)}
                break

        maintained, replaced, added, carved = [], [], [], []
        for pos, state in states.items():
            old = original[pos]
            if state == old:
                if not _is_air(state):
                    maintained.append(pos)
                continue
            if _is_air(state):
                carved.append(pos)
            elif _is_air(old):
                added.append(pos)
            else:
                replaced.append(pos)
            volume.set(pos, state, _ATTRIBUTES, source_id=source_id)
        return ShapeSolveResult(
            tuple(maintained), tuple(replaced), tuple(added), tuple(carved), frozenset(locks - external_locks),
        )
