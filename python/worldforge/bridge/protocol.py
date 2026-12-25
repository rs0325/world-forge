"""LiveWorldBridge プロトコルとテスト用厳密物理シミュレータ。"""

from __future__ import annotations

import copy
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from worldforge.bridge.diff import (
    AIR,
    BlockCategory,
    BlockOp,
    classify_block,
    is_air,
    support_positions,
)
from worldforge.model.block import BlockState
from worldforge.model.errors import WorldForgeError
from worldforge.model.vec import AABB, Vec3
from worldforge.storage.volume import BlockVolume


class BridgeConnectionError(WorldForgeError):
    """ライブブリッジとの通信失敗・タイムアウトを表す例外。"""


@dataclass(frozen=True, slots=True)
class TargetCapabilities:
    """接続先ライブブリッジの対応バージョンおよび機能宣言。"""

    adapter_name: str
    mc_version: str
    supports_block_entity_read: bool
    supports_block_entity_write: bool
    supports_suppress_updates: bool
    supports_chunk_batch: bool = True
    notes: str = ""

    @property
    def can_safely_roundtrip_block_entities(self) -> bool:
        """既存 BlockEntity の NBT を欠損なく読取・復元できるか。"""
        return self.supports_block_entity_read and self.supports_block_entity_write


@dataclass(slots=True)
class WorldSnapshot:
    """指定 AABB のブロック状態と BlockEntity NBT のスナップショット。"""

    bounds: AABB
    volume: BlockVolume
    nbt: dict[Vec3, dict[str, Any]] = field(default_factory=dict)

    def state_at(self, pos: Vec3) -> BlockState:
        state = self.volume.get(pos)
        return AIR if state is None else state

    def nbt_at(self, pos: Vec3) -> dict[str, Any] | None:
        return self.nbt.get(pos)


@dataclass(frozen=True, slots=True)
class ApplyPhaseResult:
    """単一フェーズ適用結果。"""

    applied_count: int
    failed_ops: tuple[tuple[Vec3, str], ...] = ()
    dropped_items: tuple[tuple[Vec3, BlockState], ...] = ()

    @property
    def ok(self) -> bool:
        return len(self.failed_ops) == 0


@runtime_checkable
class LiveWorldBridge(Protocol):
    """リアルタイム Minecraft ワールドとの読み書き境界プロトコル。"""

    def get_capabilities(self) -> TargetCapabilities:
        """接続先アダプタの能力宣言を返す。"""
        ...

    def read_region(self, bounds: AABB) -> WorldSnapshot:
        """``bounds`` 内のブロック状態（および対応時は BlockEntity NBT）を読み取る。"""
        ...

    def apply_phase_ops(
        self,
        ops: Sequence[BlockOp],
        *,
        suppress_updates: bool = True,
    ) -> ApplyPhaseResult:
        """単一フェーズの操作列を順序通りに適用する。"""
        ...


class SimulatedMinecraftBridge:
    """支持脱落・重力落下・NBT保持・途中手修正・通信断を模擬するテスト用ブリッジ。"""

    def __init__(
        self,
        *,
        mc_version: str = "26.4.1-sim",
        supports_block_entity_read: bool = True,
        supports_block_entity_write: bool = True,
        min_y: int = -64,
        strict_physics: bool = True,
    ) -> None:
        self._mc_version = mc_version
        self._supports_be_read = supports_block_entity_read
        self._supports_be_write = supports_block_entity_write
        self._min_y = min_y
        self._strict_physics = strict_physics

        self._blocks: dict[Vec3, BlockState] = {}
        self._nbt: dict[Vec3, dict[str, Any]] = {}
        self.dropped_items: list[tuple[Vec3, BlockState]] = []
        self.fallen_blocks: list[tuple[Vec3, Vec3, BlockState]] = []

        self._fail_after_ops: int | None = None
        self._fail_positions: set[Vec3] = set()
        self._applied_op_counter = 0

    def configure_failure(
        self,
        *,
        fail_after_ops: int | None = None,
        fail_positions: Sequence[Vec3] = (),
    ) -> None:
        """通信断・部分失敗テスト用に失敗条件を設定する。"""
        self._fail_after_ops = fail_after_ops
        self._fail_positions = set(fail_positions)
        self._applied_op_counter = 0

    def clear_failure(self) -> None:
        self._fail_after_ops = None
        self._fail_positions.clear()
        self._applied_op_counter = 0

    def reset_physics_events(self) -> None:
        self.dropped_items.clear()
        self.fallen_blocks.clear()

    def set_block_direct(
        self,
        pos: Vec3,
        state: BlockState,
        nbt: Mapping[str, Any] | None = None,
    ) -> None:
        """初期ワールド構築やプレイヤーによる途中手修正を直接反映する。"""
        if is_air(state):
            self._blocks.pop(pos, None)
            self._nbt.pop(pos, None)
        else:
            self._blocks[pos] = state
            if nbt is not None:
                self._nbt[pos] = copy.deepcopy(dict(nbt))
            else:
                self._nbt.pop(pos, None)

    def get_block(self, pos: Vec3) -> BlockState:
        return self._blocks.get(pos, AIR)

    def get_nbt(self, pos: Vec3) -> dict[str, Any] | None:
        raw = self._nbt.get(pos)
        return copy.deepcopy(raw) if raw is not None else None

    def get_capabilities(self) -> TargetCapabilities:
        return TargetCapabilities(
            adapter_name="simulated-minecraft",
            mc_version=self._mc_version,
            supports_block_entity_read=self._supports_be_read,
            supports_block_entity_write=self._supports_be_write,
            supports_suppress_updates=True,
            supports_chunk_batch=True,
            notes="テスト用厳密物理シミュレータ",
        )

    def read_region(self, bounds: AABB) -> WorldSnapshot:
        vol = BlockVolume()
        nbt_out: dict[Vec3, dict[str, Any]] = {}
        for pos, state in self._blocks.items():
            if bounds.contains(pos) and not is_air(state):
                vol.set(pos, state)
                if self._supports_be_read and pos in self._nbt:
                    nbt_out[pos] = copy.deepcopy(self._nbt[pos])
        return WorldSnapshot(bounds=bounds, volume=vol, nbt=nbt_out)

    def _has_valid_support(self, pos: Vec3, state: BlockState) -> bool:
        supports = support_positions(pos, state)
        if not supports:
            return True
        name = state.id.rpartition(":")[2]
        if name in ("water", "lava"):
            return True
        if name in ("vine", "glow_lichen", "sculk_vein"):
            return any(not is_air(self.get_block(s)) for s in supports)
        if name.endswith("_door") and state.get("half") == "upper":
            lower = self.get_block(pos + Vec3(0, -1, 0))
            return lower.id == state.id and lower.get("half") == "lower"
        return all(not is_air(self.get_block(s)) for s in supports)

    def _settle_gravity(self, pos: Vec3) -> None:
        state = self.get_block(pos)
        if is_air(state) or classify_block(state) != BlockCategory.GRAVITY:
            return
        cur = pos
        while cur.y > self._min_y and is_air(self.get_block(cur + Vec3(0, -1, 0))):
            cur = cur + Vec3(0, -1, 0)
        if cur != pos:
            nbt = self._nbt.pop(pos, None)
            self._blocks.pop(pos, None)
            self._blocks[cur] = state
            if nbt is not None:
                self._nbt[cur] = nbt
            self.fallen_blocks.append((pos, cur, state))

    def _check_neighbors_after_mutation(
        self,
        mutated_pos: Vec3,
        phase_drops: list[tuple[Vec3, BlockState]],
    ) -> None:
        """支持セルの変更・撤去による隣接 DEPENDENT 脱落および GRAVITY 落下を厳密評価する。"""
        queue: list[Vec3] = [mutated_pos]
        visited_mutated: set[Vec3] = set()
        neighbors_6 = (
            Vec3(1, 0, 0),
            Vec3(-1, 0, 0),
            Vec3(0, 1, 0),
            Vec3(0, -1, 0),
            Vec3(0, 0, 1),
            Vec3(0, 0, -1),
        )
        while queue:
            src = queue.pop(0)
            if src in visited_mutated:
                continue
            visited_mutated.add(src)
            src_is_air = is_air(self.get_block(src))

            for delta in neighbors_6:
                nb = src + delta
                nb_state = self.get_block(nb)
                if is_air(nb_state):
                    continue
                cat = classify_block(nb_state)
                if cat == BlockCategory.DEPENDENT:
                    if nb_state.id.rpartition(":")[2] in ("water", "lava"):
                        continue
                    deps = support_positions(nb, nb_state)
                    if src in deps:
                        # strict_physics では、先行撤去せず支持体を直接変更・撤去した場合も脱落させる。
                        if self._strict_physics or not self._has_valid_support(nb, nb_state):
                            self._blocks.pop(nb, None)
                            self._nbt.pop(nb, None)
                            self.dropped_items.append((nb, nb_state))
                            phase_drops.append((nb, nb_state))
                            queue.append(nb)
                elif cat == BlockCategory.GRAVITY and delta == Vec3(0, 1, 0):
                    if src_is_air:
                        self._settle_gravity(nb)
                        queue.append(nb)

    def apply_phase_ops(
        self,
        ops: Sequence[BlockOp],
        *,
        suppress_updates: bool = True,
    ) -> ApplyPhaseResult:
        applied = 0
        failed: list[tuple[Vec3, str]] = []
        phase_drops: list[tuple[Vec3, BlockState]] = []

        for op in ops:
            if (
                self._fail_after_ops is not None
                and self._applied_op_counter >= self._fail_after_ops
            ):
                failed.append((op.pos, "simulated connection drop"))
                continue
            if op.pos in self._fail_positions:
                failed.append((op.pos, "simulated write failure"))
                continue

            self._applied_op_counter += 1
            if is_air(op.state):
                self._blocks.pop(op.pos, None)
                self._nbt.pop(op.pos, None)
            else:
                self._blocks[op.pos] = op.state
                if self._supports_be_write and op.nbt is not None:
                    self._nbt[op.pos] = copy.deepcopy(dict(op.nbt))
                else:
                    self._nbt.pop(op.pos, None)

            applied += 1

            # 設置直後の自己支持・重力チェック
            placed = self.get_block(op.pos)
            if not is_air(placed):
                cat = classify_block(placed)
                if cat == BlockCategory.DEPENDENT and not self._has_valid_support(op.pos, placed):
                    self._blocks.pop(op.pos, None)
                    self._nbt.pop(op.pos, None)
                    self.dropped_items.append((op.pos, placed))
                    phase_drops.append((op.pos, placed))
                elif cat == BlockCategory.GRAVITY:
                    self._settle_gravity(op.pos)

            # 隣接セルへの物理影響評価
            if self._strict_physics or not suppress_updates:
                self._check_neighbors_after_mutation(op.pos, phase_drops)

        return ApplyPhaseResult(
            applied_count=applied,
            failed_ops=tuple(failed),
            dropped_items=tuple(phase_drops),
        )
