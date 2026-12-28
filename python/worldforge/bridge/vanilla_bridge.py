"""MC 26.4.1（protocol 779）バニラ専用サーバー向け ``LiveWorldBridge`` 実装。

Mod を一切使わず、ローカル公式バニラサーバー（127.0.0.1・online-mode=false）へ
``MinecraftProtocolClient`` で直接接続し、以下を提供する:
- チャンク配信（``LevelChunkWithLight``）＋個別 ``BlockEntityTagQuery`` による完全 NBT 読取
- ``ForceLoadCommand`` 256 チャンク制限を考慮した 8×8 タイル分割＋既存 forceload 保全
- Phase 1/2/3 の順序契約を 100% 維持する X 方向連続 ``/fill`` 合体
- 32,767 文字上限超過の大容量 BE NBT 分割（``/setblock ... {}`` + ``/data merge`` / ``/data modify``）
  および復元不能既存 BE の事前保護（``UnsafeBlockEntityOverwriteError``）
- 同一コマンド経路上の ``tellraw @s`` センチネルによるサーバーメインスレッド完了同期バリア
- 実キャッシュ＋BE NBT 照合に基づく厳密な失敗判定と ``tick_budget_ms`` クライアント側送信量制御
"""

from __future__ import annotations

import re
import time
from collections import defaultdict
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from heapq import heapify, heappop, heappush
from pathlib import Path
from typing import Any

from worldforge.bridge.diff import AIR, BlockOp, is_air, is_block_entity, support_positions
from worldforge.bridge.mc_protocol_26_4_1 import (
    MC_DATA_VERSION,
    MC_PROTOCOL_VERSION,
    MC_VERSION,
    BlockStateRegistry,
    MinecraftProtocolClient,
    SystemChatMessage,
    validate_loopback_host,
)
from worldforge.bridge.nbt_codec import (
    MAX_CHAT_COMMAND_UTF16_LEN,
    build_setblock_commands,
    can_restore_be_via_commands,
    normalize_be_nbt,
    utf16_len,
)
from worldforge.bridge.protocol import (
    ApplyPhaseResult,
    BridgeConnectionError,
    TargetCapabilities,
    WorldSnapshot,
)
from worldforge.bridge.undo_journal import UnsafeBlockEntityOverwriteError
from worldforge.ir.auto_state import AutoStateLinker
from worldforge.model.block import BlockState
from worldforge.model.transform import DIRECTIONS, HORIZONTAL
from worldforge.model.vec import AABB, Vec3
from worldforge.storage.volume import BlockVolume

DEFAULT_VANILLA_HOST = "127.0.0.1"
DEFAULT_VANILLA_PORT = 25565
DEFAULT_TICK_BUDGET_MS = 15
DEFAULT_BOT_USERNAME = "WorldForgeBot"
MAX_FILL_CELLS = 32_768
MAX_FORCELOAD_TILE_SIDE = 8  # 最大 8x8 = 64 チャンク（ForceLoadCommand 上限 256 未満）

_CHUNK_PAIR_RE = re.compile(r"\[(-?\d+),\s*(-?\d+)\]")


@dataclass(frozen=True, slots=True)
class FillRun:
    """元操作列で連続する同一 Y/Z・連続 X・同一状態・非 BE 操作の ``/fill`` 合体単位。"""

    start_x: int
    end_x: int
    y: int
    z: int
    state: BlockState
    phase: int
    reason: str
    ops: tuple[BlockOp, ...]

    @property
    def count(self) -> int:
        return self.end_x - self.start_x + 1

    def to_command(self, *, suppress_updates: bool = True) -> str:
        mode = "strict" if suppress_updates else "replace"
        return (
            f"fill {self.start_x} {self.y} {self.z} "
            f"{self.end_x} {self.y} {self.z} {self.state.to_string()} {mode}"
        )


def coalesce_x_runs(
    ops: Sequence[BlockOp],
    *,
    max_fill_cells: int = MAX_FILL_CELLS,
    max_chunk_span: int = MAX_FORCELOAD_TILE_SIDE,
) -> list[BlockOp | FillRun]:
    """順序破壊リスクゼロの X 方向連続 ``/fill`` 合体を行う。

    合体条件（すべて必須）:
    - 元操作列で隣接していること（Phase 1/2/3 の順序契約を 100% 維持）
    - ``nbt is None`` かつ ``not is_block_entity(op.state)``
    - 同一 ``y``・同一 ``z``・連続 ``x``（``prev.x + 1 == cur.x``）
    - 同一 ``state``・同一 ``phase``・同一 ``reason``
    - 合体後セル数 ``<= max_fill_cells``（既定 32,768）
    - チャンク/タイル X 境界を跨がず、1 回の ``/fill`` が ``max_chunk_span`` チャンク幅
      （既定 8 チャンク、配信タイル上限および ForceLoad 256 チャンク制限未満）を超えないこと
    """
    if not ops:
        return []
    limit = max(1, min(MAX_FILL_CELLS, int(max_fill_cells)))
    chunk_span = max(1, min(16, int(max_chunk_span)))
    result: list[BlockOp | FillRun] = []

    i = 0
    n = len(ops)
    while i < n:
        first = ops[i]
        if first.nbt is not None or is_block_entity(first.state):
            result.append(first)
            i += 1
            continue

        first_cx = first.pos.x >> 4
        first_tile_x = first_cx // chunk_span
        run: list[BlockOp] = [first]
        j = i + 1
        while j < n and len(run) < limit:
            nxt = ops[j]
            prev = run[-1]
            nxt_cx = nxt.pos.x >> 4
            if (
                nxt.nbt is None
                and not is_block_entity(nxt.state)
                and nxt.pos.y == prev.pos.y
                and nxt.pos.z == prev.pos.z
                and nxt.pos.x == prev.pos.x + 1
                and nxt_cx // chunk_span == first_tile_x
                and (nxt_cx - first_cx + 1) <= chunk_span
                and nxt.state == prev.state
                and nxt.phase == prev.phase
                and nxt.reason == prev.reason
            ):
                run.append(nxt)
                j += 1
            else:
                break

        if len(run) == 1:
            result.append(first)
        else:
            result.append(
                FillRun(
                    start_x=run[0].pos.x,
                    end_x=run[-1].pos.x,
                    y=first.pos.y,
                    z=first.pos.z,
                    state=first.state,
                    phase=first.phase,
                    reason=first.reason,
                    ops=tuple(run),
                )
            )
        i = j

    return result


def _support_first(ops: Sequence[BlockOp]) -> list[BlockOp]:
    placements = {op.pos: op for op in ops if not is_air(op.state)}
    if not placements or len(placements) != len(ops):
        return list(ops)

    pending = {}
    dependents: dict[Vec3, list[Vec3]] = defaultdict(list)
    for pos, op in placements.items():
        supports = set(support_positions(pos, op.state)) & placements.keys()
        pending[pos] = len(supports)
        for support in supports:
            dependents[support].append(pos)
    ready = [(pos.y, pos.z, pos.x) for pos, count in pending.items() if count == 0]
    heapify(ready)
    ordered = []
    while ready:
        y, z, x = heappop(ready)
        pos = Vec3(x, y, z)
        ordered.append(placements.pop(pos))
        for dependent in dependents[pos]:
            pending[dependent] -= 1
            if pending[dependent] == 0:
                heappush(ready, (dependent.y, dependent.z, dependent.x))
    # 流体など相互依存するセルは元の相内順序で配置する。
    ordered.extend(op for op in ops if op.pos in placements)
    return ordered


def iter_chunk_tiles(
    min_cx: int,
    max_cx: int,
    min_cz: int,
    max_cz: int,
    *,
    tile_side: int = MAX_FORCELOAD_TILE_SIDE,
) -> list[tuple[int, int, int, int]]:
    """チャンク範囲を ``tile_side × tile_side`` 以下の矩形タイル列へ分割する。"""
    side = max(1, min(16, int(tile_side)))
    tiles: list[tuple[int, int, int, int]] = []
    cz = min_cz
    while cz <= max_cz:
        tz_end = min(max_cz, cz + side - 1)
        cx = min_cx
        while cx <= max_cx:
            tx_end = min(max_cx, cx + side - 1)
            tiles.append((cx, tx_end, cz, tz_end))
            cx = tx_end + 1
        cz = tz_end + 1
    return tiles


def parse_forceload_query_messages(messages: Sequence[SystemChatMessage]) -> set[tuple[int, int]]:
    """``/forceload query`` の SystemChat 応答群から既存 forceload 済みチャンク座標集合を抽出する。

    応答欠落や解析不能な場合は「既存登録ゼロ」と誤認せず ``BridgeConnectionError`` を送出する。
    """
    chunks: set[tuple[int, int]] = set()
    recognized = False
    for msg in messages:
        if _is_command_failure_message(msg):
            raise BridgeConnectionError(
                f"forceload query が失敗しました: {msg.translate or 'error'}: {msg.text}"
            )
        if msg.translate == "commands.forceload.added.none":
            recognized = True
            continue
        if msg.translate in ("commands.forceload.list.single", "commands.forceload.list.multiple"):
            pairs = [(int(m.group(1)), int(m.group(2))) for m in _CHUNK_PAIR_RE.finditer(msg.text)]
            if not pairs:
                raise BridgeConnectionError(
                    f"forceload query 応答からチャンク座標を解析できませんでした: {msg.text!r}"
                )
            chunks.update(pairs)
            recognized = True
            continue
    if not recognized:
        raw_summary = "; ".join(f"{m.translate}:{m.text}" for m in messages) or "<no messages>"
        raise BridgeConnectionError(
            f"forceload query の有効な応答が欠落しているため既存 forceload を判別できません: {raw_summary}"
        )
    return chunks


_EMPTY_LIST_DEFAULT_KEYS = frozenset({"Items", "bees", "cursors"})
_EMPTY_COMPOUND_DEFAULT_KEYS = frozenset({"components", "RecipesUsed"})
_ZERO_BYTE_DEFAULT_KEYS = frozenset({"is_waxed", "align_items_to_bottom"})
_ZERO_INT_DEFAULT_KEYS = frozenset(
    {
        "lit_time_remaining",
        "lit_total_time",
        "cooking_time_spent",
        "cooking_total_time",
        "TransferCooldown",
        "BrewTime",
        "Fuel",
        "Levels",
        "crafting_ticks_remaining",
        "triggered",
        "OutputSignal",
        "last_vibration_frequency",
        "warning_level",
    }
)
_FIXED_INT_DEFAULT_VALUES: dict[str, int] = {
    "last_interacted_slot": -1,
    "total_brew_time": 400,
    "total_fuel": 20,
}


def _is_empty_server_default_entry(key: str, val: Any) -> bool:
    """MC 26.4.1 が空 BE へ自動生成する既定値エントリかどうかを判定する。"""
    from nbtlib import Byte, Compound, Float, Int, IntArray, List, Long, Short, String

    if key in _EMPTY_COMPOUND_DEFAULT_KEYS:
        return isinstance(val, Compound) and len(val) == 0
    if key in _EMPTY_LIST_DEFAULT_KEYS:
        return isinstance(val, List) and len(val) == 0
    if key in _ZERO_BYTE_DEFAULT_KEYS:
        return isinstance(val, Byte) and int(val) == 0
    if key in _ZERO_INT_DEFAULT_KEYS:
        return isinstance(val, (Byte, Short, Int)) and int(val) == 0
    if key in _FIXED_INT_DEFAULT_VALUES:
        return isinstance(val, Int) and int(val) == _FIXED_INT_DEFAULT_VALUES[key]
    if key == "speed_multiplier":
        return isinstance(val, Float) and float(val) == 1.0
    if key in ("CookingTimes", "CookingTotalTimes"):
        return isinstance(val, IntArray) and all(int(v) == 0 for v in val)
    if key == "disabled_slots":
        return isinstance(val, IntArray) and len(val) == 0
    if key in ("front_text", "back_text") and isinstance(val, Compound):
        msgs = val.get("messages")
        return (
            set(val.keys()) <= {"messages", "color", "has_glowing_text"}
            and isinstance(msgs, List)
            and all(isinstance(m, String) and str(m) == "" for m in msgs)
            and int(val.get("has_glowing_text", 0)) == 0
            and str(val.get("color", "black")) == "black"
        )
    if key == "listener" and isinstance(val, Compound):
        selector = val.get("selector")
        return (
            set(val.keys()) <= {"event_delay", "selector"}
            and isinstance(val.get("event_delay"), Int)
            and int(val["event_delay"]) == 0
            and isinstance(selector, Compound)
            and set(selector.keys()) == {"tick"}
            and isinstance(selector["tick"], Long)
            and int(selector["tick"]) == -1
        )
    return False


def _be_nbt_matches_expected(
    actual: Mapping[str, Any] | None,
    expected: Mapping[str, Any] | None,
) -> bool:
    """実サーバーから読戻した BE NBT（``actual``）が目標 NBT（``expected``）と一致するか判定する。

    - ``expected`` に含まれる全キーは ``actual`` に同一型・同一値で完全一致することを要求する。
    - ``actual`` 側に追加で存在するキーは MC 26.4.1 の空既定値（``components:{}`` / ``Items:[]`` /
      ``CookingTimes:[I;0,0,0,0]`` / ``RecipesUsed:{}`` / ``is_waxed:0b`` / 空の ``front_text``・
      ``back_text`` 等）のみ許容し、残留アイテムや非ゼロ調理時間等は不一致として検出する。
    """
    from worldforge.bridge.nbt_codec import coerce_to_be_compound, serialize_canonical_snbt

    actual_comp = coerce_to_be_compound(actual, strip_metadata=True)
    expected_comp = coerce_to_be_compound(expected, strip_metadata=True)

    if expected_comp is None:
        if actual_comp is None:
            return True
        return all(_is_empty_server_default_entry(k, v) for k, v in actual_comp.items())

    if actual_comp is None:
        return False

    for key, exp_val in expected_comp.items():
        if (
            key not in actual_comp
            or serialize_canonical_snbt(actual_comp[key]) != serialize_canonical_snbt(exp_val)
        ):
            return False

    for key, act_val in actual_comp.items():
        if key not in expected_comp and not _is_empty_server_default_entry(key, act_val):
            return False

    return True


def _is_command_failure_message(msg: SystemChatMessage) -> bool:
    """``SystemChatMessage`` がコマンド失敗応答かどうかを判定する。"""
    tr = msg.translate or ""
    if tr in (
        "commands.setblock.failed",
        "commands.fill.failed",
        "commands.fill.toobig",
        "commands.forceload.toobig",
        "commands.forceload.added.failure",
        "commands.data.block.invalid",
        "commands.data.merge.failed",
        "commands.data.modify.expected_list",
        "commands.data.modify.expected_object",
        "commands.data.modify.invalid_index",
        "command.unknown.command",
        "command.unknown.argument",
        "command.failed",
        "permissions.requires.entity",
    ):
        return True
    if tr.startswith("argument.") or tr.startswith("parsing."):
        return True
    if tr.startswith("commands.") and (tr.endswith(".failed") or tr.endswith(".invalid")):
        return True
    return False


class VanillaProtocolBridge:
    """MC 26.4.1 公式バニラ専用サーバー直接接続の ``LiveWorldBridge`` 実装。"""

    def __init__(
        self,
        host: str = DEFAULT_VANILLA_HOST,
        port: int = DEFAULT_VANILLA_PORT,
        *,
        username: str = DEFAULT_BOT_USERNAME,
        tick_budget_ms: int = DEFAULT_TICK_BUDGET_MS,
        timeout_seconds: float = 30.0,
        view_distance: int = 10,
        max_tile_chunks_side: int = MAX_FORCELOAD_TILE_SIDE,
        max_commands_per_batch: int = 256,
        blocks_json: str | Path | None = None,
        registry: BlockStateRegistry | None = None,
        client: MinecraftProtocolClient | None = None,
    ) -> None:
        self.host = validate_loopback_host(host)
        self.port = int(port)
        if not (1 <= self.port <= 65535):
            raise ValueError(f"ポート番号が範囲外です: {self.port}")
        if tick_budget_ms <= 0:
            raise ValueError(f"tick_budget_ms は正の整数である必要があります: {tick_budget_ms}")
        self.username = username
        self.tick_budget_ms = int(tick_budget_ms)
        self.timeout_seconds = float(timeout_seconds)
        self.view_distance = max(2, min(32, int(view_distance)))
        self.max_tile_chunks_side = max(1, min(16, int(max_tile_chunks_side)))
        self.max_commands_per_batch = max(1, int(max_commands_per_batch))

        self._blocks_json = Path(blocks_json) if blocks_json is not None else None
        self._registry = registry
        self._client = client or MinecraftProtocolClient(
            host=self.host,
            port=self.port,
            username=self.username,
            view_distance=self.view_distance,
            timeout_seconds=self.timeout_seconds,
        )
        self._unrestorable_be_positions: dict[Vec3, str] = {}
        self._initialized_bot_mode = False

    def __repr__(self) -> str:
        return (
            f"VanillaProtocolBridge(host={self.host!r}, port={self.port}, "
            f"username={self.username!r}, tick_budget_ms={self.tick_budget_ms})"
        )

    @property
    def client(self) -> MinecraftProtocolClient:
        return self._client

    def _get_registry(self) -> BlockStateRegistry:
        if self._registry is None:
            if self._blocks_json is not None:
                self._registry = BlockStateRegistry.from_blocks_json(self._blocks_json)
            else:
                self._registry = BlockStateRegistry.load_default(MC_VERSION)
        return self._registry

    def connect(self) -> None:
        if not self._client.is_connected:
            self._client.connect()
            self._initialized_bot_mode = False
        if not self._initialized_bot_mode:
            # ブロック衝突・落下・感圧板干渉を避けるためボットをスペクテイターへ切替
            self._client.execute_commands_with_barrier(["gamemode spectator @s"])
            self._initialized_bot_mode = True

    def close(self) -> None:
        self._client.close()
        self._initialized_bot_mode = False

    def __enter__(self) -> VanillaProtocolBridge:
        self.connect()
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def get_capabilities(self) -> TargetCapabilities:
        return TargetCapabilities(
            adapter_name="vanilla-protocol-26.4.1",
            mc_version=MC_VERSION,
            supports_block_entity_read=True,
            supports_block_entity_write=True,
            supports_suppress_updates=True,
            supports_chunk_batch=True,
            notes=(
                f"pure-python protocol={MC_PROTOCOL_VERSION}, "
                f"dataVersion={MC_DATA_VERSION}, tickBudgetMs={self.tick_budget_ms}"
            ),
        )

    def canonicalize_state(self, state: BlockState) -> BlockState:
        """省略プロパティを MC 26.4.1 既定値で補完し、実サーバーの BlockState 表現と揃える。"""
        return self._get_registry().canonicalize(state)

    def prepare_placement(
        self, volume: BlockVolume, bounds: AABB, positions: Collection[Vec3] | None,
        *, allow_strict_states: bool,
    ) -> None:
        """通常配置時の階段形状を、適用範囲と周囲の最終状態から解決する。"""
        if allow_strict_states:
            return
        linker = AutoStateLinker(runtime_shapes={})
        for pos, state in volume:
            if not state.id.endswith("_stairs") or not bounds.contains(pos):
                continue
            if positions is not None and pos not in positions:
                continue
            shape = linker.stair_shape(pos, state, volume.get)
            if shape != state.get("shape"):
                volume.set(pos, state.with_property("shape", shape), volume.attributes(pos),
                           source_id=volume.source_id_at(pos))

    def placement_side_effects(
        self, volume: BlockVolume, touched: Collection[Vec3],
    ) -> dict[Vec3, BlockState]:
        """通常更新で形状が変わる、直接操作の対象外にある既存階段を求める。"""
        neighbors = {pos + DIRECTIONS[face] for pos in touched for face in HORIZONTAL}
        linker = AutoStateLinker(runtime_shapes={})
        expected = {}
        for pos in neighbors.difference(touched):
            state = volume.get(pos)
            if state is not None and state.id.endswith("_stairs"):
                shape = linker.stair_shape(pos, state, volume.get)
                if shape != state.get("shape"):
                    expected[pos] = state.with_property("shape", shape)
        return expected

    def nbt_matches(
        self,
        actual: Mapping[str, Any] | None,
        expected: Mapping[str, Any] | None,
    ) -> bool:
        """実サーバーの BlockEntity NBT と期待 NBT が一致するか判定する。"""
        return _be_nbt_matches_expected(actual, expected)

    def validate_safe_block_entity_overwrites(
        self,
        snapshot: WorldSnapshot,
        touched_positions: Collection[Vec3],
    ) -> None:
        """32,767 文字超過でコマンド復元不能な既存 BlockEntity への上書きを変更前に拒否する。"""
        unsafe: dict[Vec3, str] = {}
        for pos in touched_positions:
            if pos in self._unrestorable_be_positions:
                unsafe[pos] = self._unrestorable_be_positions[pos]
                continue
            state = snapshot.state_at(pos)
            if not is_block_entity(state):
                continue
            nbt = snapshot.nbt_at(pos)
            if nbt is not None and not can_restore_be_via_commands(pos, state, nbt):
                unsafe[pos] = state.id
        if unsafe:
            raise UnsafeBlockEntityOverwriteError(unsafe.keys(), unsafe)

    def _effective_tile_side(self) -> int:
        # プレイヤーのチャンク配信半径内に全タイルチャンクが確実に収まる幅を選ぶ
        radius_bound = max(2, min(self._client.chunk_radius, self.view_distance))
        return max(1, min(self.max_tile_chunks_side, radius_bound))

    def _ensure_tile_loaded(
        self,
        tcx0: int,
        tcx1: int,
        tcz0: int,
        tcz1: int,
        *,
        safe_y: int,
    ) -> tuple[set[tuple[int, int]], set[tuple[int, int]]]:
        """対象チャンクタイルを一時 forceload + 必要時 /tp で読み込み、
        ``(tile_chunks, pre_existing_forceloads)`` を返す。
        """
        tile_chunks = {
            (cx, cz)
            for cx in range(tcx0, tcx1 + 1)
            for cz in range(tcz0, tcz1 + 1)
        }
        # 既存の forceload 済みチャンクを取得して保全する（応答欠落時は例外で中止）
        q_msgs = self._client.execute_commands_with_barrier(["forceload query"])
        pre_existing = parse_forceload_query_messages(q_msgs)

        bx0, bz0 = tcx0 * 16, tcz0 * 16
        bx1, bz1 = tcx1 * 16 + 15, tcz1 * 16 + 15
        need_add = tile_chunks - pre_existing
        added_by_us = False
        if need_add:
            add_msgs = self._client.execute_commands_with_barrier(
                [f"forceload add {bx0} {bz0} {bx1} {bz1}"]
            )
            for msg in add_msgs:
                if _is_command_failure_message(msg) and msg.translate != "commands.forceload.added.failure":
                    raise BridgeConnectionError(
                        f"forceload add に失敗しました: {msg.translate or 'error'}: {msg.text}"
                    )
            added_by_us = True

        # forceload add 成功後の全経路で例外時は必ず今回一時追加分のみを解放する
        try:
            missing = self._client.chunk_cache.missing_chunks(list(tile_chunks))
            if missing:
                center_x = (bx0 + bx1) / 2.0
                center_z = (bz0 + bz1) / 2.0
                clamped_y = max(
                    self._client.min_y + 2,
                    min(self._client.min_y + self._client.height - 4, safe_y),
                )
                prev_tp = self._client.get_teleport_count()
                self._client.execute_commands_with_barrier(
                    [f"tp @s {center_x:.2f} {clamped_y:.2f} {center_z:.2f}"]
                )
                self._client.wait_for_teleport(prev_tp, timeout=min(5.0, self.timeout_seconds))
                still_missing = self._client.chunk_cache.wait_for_chunks(
                    list(tile_chunks),
                    timeout=self.timeout_seconds,
                    is_disconnected=lambda: not self._client.is_connected,
                )
                if still_missing:
                    raise BridgeConnectionError(
                        f"チャンク配信がタイムアウトしました（未受信 {len(still_missing)} 件: "
                        f"{still_missing[:4]}）"
                    )
        except BaseException:
            if added_by_us:
                self._release_temp_forceloads(tile_chunks, pre_existing)
            raise
        return tile_chunks, pre_existing

    def _release_temp_forceloads(
        self,
        tile_chunks: set[tuple[int, int]],
        pre_existing: set[tuple[int, int]],
    ) -> None:
        """一時的に追加したチャンクのみ ``/forceload remove`` で解放し、既存 forceload を保全する。"""
        if not self._client.is_connected:
            return
        to_remove = tile_chunks - pre_existing
        if not to_remove:
            return
        if len(to_remove) == len(tile_chunks):
            min_cx = min(c[0] for c in to_remove)
            max_cx = max(c[0] for c in to_remove)
            min_cz = min(c[1] for c in to_remove)
            max_cz = max(c[1] for c in to_remove)
            if len(to_remove) == (max_cx - min_cx + 1) * (max_cz - min_cz + 1):
                cmds = [
                    f"forceload remove {min_cx * 16} {min_cz * 16} "
                    f"{max_cx * 16 + 15} {max_cz * 16 + 15}"
                ]
            else:
                cmds = [f"forceload remove {cx * 16} {cz * 16}" for cx, cz in sorted(to_remove)]
        else:
            cmds = [f"forceload remove {cx * 16} {cz * 16}" for cx, cz in sorted(to_remove)]
        try:
            self._client.execute_commands_with_barrier(cmds)
        except BridgeConnectionError:
            pass

    def read_region(self, bounds: AABB) -> WorldSnapshot:
        """指定 AABB のブロック状態と全 BlockEntity の完全サーバー側 NBT を読み取る。"""
        self.connect()
        registry = self._get_registry()

        min_cx = bounds.min.x >> 4
        max_cx = bounds.max.x >> 4
        min_cz = bounds.min.z >> 4
        max_cz = bounds.max.z >> 4
        y_lo = max(bounds.min.y, self._client.min_y)
        y_hi = min(bounds.max.y, self._client.min_y + self._client.height - 1)
        safe_y = max(y_hi + 4, self._client.min_y + 16)

        volume = BlockVolume()
        nbt_map: dict[Vec3, dict[str, Any]] = {}

        if y_lo > y_hi:
            return WorldSnapshot(bounds=bounds, volume=volume, nbt=nbt_map)

        tiles = iter_chunk_tiles(
            min_cx,
            max_cx,
            min_cz,
            max_cz,
            tile_side=self._effective_tile_side(),
        )

        for tcx0, tcx1, tcz0, tcz1 in tiles:
            tile_chunks, pre_existing = self._ensure_tile_loaded(
                tcx0, tcx1, tcz0, tcz1, safe_y=safe_y
            )
            try:
                be_positions: list[tuple[Vec3, BlockState]] = []
                for cx in range(tcx0, tcx1 + 1):
                    x_start = max(bounds.min.x, cx * 16)
                    x_end = min(bounds.max.x, cx * 16 + 15)
                    for cz in range(tcz0, tcz1 + 1):
                        z_start = max(bounds.min.z, cz * 16)
                        z_end = min(bounds.max.z, cz * 16 + 15)
                        col = self._client.chunk_cache.get_chunk(cx, cz)
                        if col is None:
                            raise BridgeConnectionError(f"チャンク ({cx}, {cz}) がキャッシュにありません")
                        for y in range(y_lo, y_hi + 1):
                            for z in range(z_start, z_end + 1):
                                lz = z & 0xF
                                for x in range(x_start, x_end + 1):
                                    sid = col.get_state_id(x & 0xF, y, lz)
                                    if sid == 0:
                                        continue
                                    state = registry.get_state(sid)
                                    if is_air(state):
                                        continue
                                    pos = Vec3(x, y, z)
                                    volume.set(pos, state)
                                    if is_block_entity(state):
                                        be_positions.append((pos, state))

                # チャンク配信の部分 NBT に依存せず、全 BE へ個別 TagQuery を発行する
                if be_positions:
                    queried = self._client.query_block_entity_tags([p for p, _ in be_positions])
                    for pos, state in be_positions:
                        raw_tag = queried.get(pos)
                        norm = normalize_be_nbt(raw_tag, strip_metadata=True)
                        if norm is not None:
                            nbt_map[pos] = norm
                            if not can_restore_be_via_commands(pos, state, norm):
                                self._unrestorable_be_positions[pos] = state.id
                            else:
                                self._unrestorable_be_positions.pop(pos, None)
                        else:
                            self._unrestorable_be_positions.pop(pos, None)
            finally:
                self._release_temp_forceloads(tile_chunks, pre_existing)

        return WorldSnapshot(bounds=bounds, volume=volume, nbt=nbt_map)

    def _build_phase_plan(
        self,
        ops: Sequence[BlockOp],
        *,
        suppress_updates: bool,
    ) -> list[tuple[tuple[BlockOp, ...], list[str]]]:
        """全操作の X 連続 ``/fill`` 合体および 32,767 文字検査・コマンド分割を事前完了する。

        復元不能な既存 BE への上書きや単一要素 32,767 超過がある場合は
        1 コマンドも送信する前に ``UnsafeBlockEntityOverwriteError`` を送出する。
        """
        # 1. 事前保護: 読取時に検出済みの復元不能既存 BE を上書き前に拒否
        unsafe_existing: dict[Vec3, str] = {}
        for op in ops:
            if op.pos in self._unrestorable_be_positions:
                unsafe_existing[op.pos] = self._unrestorable_be_positions[op.pos]
        if unsafe_existing:
            raise UnsafeBlockEntityOverwriteError(unsafe_existing.keys(), unsafe_existing)

        # 2. X 方向連続 /fill 合体（順序厳守・タイルチャンク幅上限内）＋全コマンドの UTF-16 長検証
        ordered = ops if suppress_updates else _support_first(ops)
        units = coalesce_x_runs(ordered, max_chunk_span=self._effective_tile_side())
        plan: list[tuple[tuple[BlockOp, ...], list[str]]] = []
        for unit in units:
            if isinstance(unit, FillRun):
                cmd = unit.to_command(suppress_updates=suppress_updates)
                if utf16_len(cmd) <= MAX_CHAT_COMMAND_UTF16_LEN:
                    plan.append((unit.ops, [cmd]))
                else:
                    for sub_op in unit.ops:
                        cmds = build_setblock_commands(
                            sub_op.pos,
                            sub_op.state,
                            sub_op.nbt,
                            suppress_updates=suppress_updates,
                        )
                        plan.append(((sub_op,), cmds))
            else:
                cmds = build_setblock_commands(
                    unit.pos,
                    unit.state,
                    unit.nbt,
                    suppress_updates=suppress_updates,
                )
                plan.append(((unit,), cmds))
        return plan

    def _split_plan_by_chunk_tile(
        self,
        plan: Sequence[tuple[tuple[BlockOp, ...], list[str]]],
    ) -> list[tuple[tuple[int, int, int, int], int, list[tuple[tuple[BlockOp, ...], list[str]]]]]:
        """元操作順を完全に保ったまま、1 タイル（最大 ``tile_side × tile_side`` チャンク）収容単位へ分割する。"""
        max_side = self._effective_tile_side()
        groups: list[tuple[tuple[int, int, int, int], int, list[tuple[tuple[BlockOp, ...], list[str]]]]] = []
        cur_items: list[tuple[tuple[BlockOp, ...], list[str]]] = []
        cur_min_cx = cur_max_cx = cur_min_cz = cur_max_cz = 0
        cur_max_y = 0

        for item in plan:
            item_ops = item[0]
            cxs = [op.pos.x >> 4 for op in item_ops]
            czs = [op.pos.z >> 4 for op in item_ops]
            ys = [op.pos.y for op in item_ops]
            i_min_cx, i_max_cx = min(cxs), max(cxs)
            i_min_cz, i_max_cz = min(czs), max(czs)
            i_max_y = max(ys)

            if not cur_items:
                cur_min_cx, cur_max_cx = i_min_cx, i_max_cx
                cur_min_cz, cur_max_cz = i_min_cz, i_max_cz
                cur_max_y = i_max_y
                cur_items.append(item)
                continue

            new_min_cx = min(cur_min_cx, i_min_cx)
            new_max_cx = max(cur_max_cx, i_max_cx)
            new_min_cz = min(cur_min_cz, i_min_cz)
            new_max_cz = max(cur_max_cz, i_max_cz)
            if (new_max_cx - new_min_cx + 1) <= max_side and (new_max_cz - new_min_cz + 1) <= max_side:
                cur_min_cx, cur_max_cx = new_min_cx, new_max_cx
                cur_min_cz, cur_max_cz = new_min_cz, new_max_cz
                cur_max_y = max(cur_max_y, i_max_y)
                cur_items.append(item)
            else:
                groups.append(((cur_min_cx, cur_max_cx, cur_min_cz, cur_max_cz), cur_max_y, cur_items))
                cur_min_cx, cur_max_cx = i_min_cx, i_max_cx
                cur_min_cz, cur_max_cz = i_min_cz, i_max_cz
                cur_max_y = i_max_y
                cur_items = [item]

        if cur_items:
            groups.append(((cur_min_cx, cur_max_cx, cur_min_cz, cur_max_cz), cur_max_y, cur_items))
        return groups

    def _verify_batch_ops(
        self,
        batch_ops: Sequence[BlockOp],
        failure_messages: Sequence[str],
    ) -> tuple[int, list[tuple[Vec3, str]]]:
        """バッチ内操作の最終結果（ChunkCache の実ブロック状態＋BE NBT）を照合する。

        ``commands.setblock.failed`` / ``commands.fill.failed`` 等が発生した場合でも、
        実際のワールド状態と BE NBT が目標値と完全一致した場合のみ冪等成功と判定する。
        """
        registry = self._get_registry()
        # 同一座標が同バッチ内に複数回出た場合は最後の操作を期待値とする
        expected_ids: dict[Vec3, int] = {}
        for op in batch_ops:
            sid = registry.get_id(op.state)
            if sid is not None:
                expected_ids[op.pos] = sid

        # ServerLevel.broadcastChanges の反映を最大 350ms 条件変数待機（即時到着なら 0ms）
        self._client.chunk_cache.wait_for_expected_states(
            expected_ids,
            timeout=0.35,
            is_disconnected=lambda: not self._client.is_connected,
        )

        # BE 操作は実 TagQuery で NBT も照合する
        be_ops = [op for op in batch_ops if is_block_entity(op.state)]
        queried_be: dict[Vec3, Any] = {}
        if be_ops and self._client.is_connected:
            try:
                queried_be = self._client.query_block_entity_tags(
                    list(dict.fromkeys(op.pos for op in be_ops))
                )
            except BridgeConnectionError as exc:
                reason = f"BE 照合通信失敗: {exc}"
                return 0, [(op.pos, reason) for op in batch_ops]

        reason_summary = "; ".join(failure_messages) if failure_messages else "block state verification mismatch"
        ok_count = 0
        failed: list[tuple[Vec3, str]] = []
        # 同一座標の最終操作のみを現在状態と比較（中間操作は最終状態に影響しない）
        last_idx_by_pos: dict[Vec3, int] = {}
        for idx, op in enumerate(batch_ops):
            last_idx_by_pos[op.pos] = idx

        for idx, op in enumerate(batch_ops):
            if last_idx_by_pos[op.pos] != idx:
                ok_count += 1
                continue
            actual_sid = self._client.chunk_cache.get_state_id(op.pos)
            actual_state = registry.get_state(actual_sid) if actual_sid is not None else None
            expected_state = registry.canonicalize(op.state)
            if actual_state != expected_state:
                failed.append(
                    (
                        op.pos,
                        f"{reason_summary} (expected={expected_state}, actual={actual_state})",
                    )
                )
                continue
            if is_block_entity(op.state):
                expected_nbt = normalize_be_nbt(op.nbt, strip_metadata=True)
                actual_nbt = normalize_be_nbt(queried_be.get(op.pos), strip_metadata=True)
                if not _be_nbt_matches_expected(actual_nbt, expected_nbt):
                    failed.append(
                        (
                            op.pos,
                            f"{reason_summary} (BE NBT mismatch: expected={expected_nbt}, actual={actual_nbt})",
                        )
                    )
                    continue
            ok_count += 1

        return ok_count, failed

    def apply_phase_ops(
        self,
        ops: Sequence[BlockOp],
        *,
        suppress_updates: bool = True,
    ) -> ApplyPhaseResult:
        """単一フェーズの操作列を順序厳守・X 連続 ``/fill`` 合体・``tellraw`` バリア同期で適用する。"""
        if not ops:
            return ApplyPhaseResult(applied_count=0)

        # 変更前に全コマンドの 32,767 文字検査および復元不能既存 BE 保護を完了する
        plan = self._build_phase_plan(ops, suppress_updates=suppress_updates)

        try:
            self.connect()
        except BridgeConnectionError as exc:
            # 結果不明（接続不能）時は無条件復元せず全操作を failed_ops として報告する
            return ApplyPhaseResult(
                applied_count=0,
                failed_ops=tuple((op.pos, str(exc)) for op in ops),
            )

        batch_cmd_limit = min(self.max_commands_per_batch, max(16, self.tick_budget_ms * 16))
        groups = self._split_plan_by_chunk_tile(plan)
        applied_count = 0
        failed_ops: list[tuple[Vec3, str]] = []

        for g_idx, ((tcx0, tcx1, tcz0, tcz1), max_y, group_items) in enumerate(groups):
            safe_y = max(max_y + 4, self._client.min_y + 16)
            try:
                tile_chunks, pre_existing = self._ensure_tile_loaded(
                    tcx0, tcx1, tcz0, tcz1, safe_y=safe_y
                )
            except BridgeConnectionError as exc:
                for rem_group in groups[g_idx:]:
                    for item_ops, _ in rem_group[2]:
                        for op in item_ops:
                            failed_ops.append((op.pos, str(exc)))
                break

            try:
                # グループ内アイテムを batch_cmd_limit 単位のバッチへまとめ、順序厳守で送信
                cur_cmds: list[str] = []
                cur_ops: list[BlockOp] = []
                batches: list[tuple[list[BlockOp], list[str]]] = []
                for item_ops, item_cmds in group_items:
                    if cur_cmds and len(cur_cmds) + len(item_cmds) > batch_cmd_limit:
                        batches.append((cur_ops, cur_cmds))
                        cur_ops = []
                        cur_cmds = []
                    cur_ops.extend(item_ops)
                    cur_cmds.extend(item_cmds)
                if cur_cmds:
                    batches.append((cur_ops, cur_cmds))

                aborted_due_to_disconnect = False
                for b_idx, (batch_ops, batch_cmds) in enumerate(batches):
                    t0 = time.monotonic()
                    try:
                        chat_msgs = self._client.execute_commands_with_barrier(batch_cmds)
                    except BridgeConnectionError as exc:
                        # 通信断など結果不明時は無条件復元せず未確定・残り操作を failed_ops に報告
                        for op in batch_ops:
                            failed_ops.append((op.pos, f"通信断/タイムアウト（結果不明）: {exc}"))
                        for rem_ops, _ in batches[b_idx + 1 :]:
                            for op in rem_ops:
                                failed_ops.append((op.pos, f"前段通信断のため未実行: {exc}"))
                        for rem_group in groups[g_idx + 1 :]:
                            for item_ops, _ in rem_group[2]:
                                for op in item_ops:
                                    failed_ops.append((op.pos, f"前段通信断のため未実行: {exc}"))
                        aborted_due_to_disconnect = True
                        break

                    elapsed_ms = (time.monotonic() - t0) * 1000.0
                    fail_msgs = [
                        f"{m.translate or 'error'}: {m.text}"
                        for m in chat_msgs
                        if _is_command_failure_message(m)
                    ]

                    has_be_ops = any(is_block_entity(op.state) for op in batch_ops)
                    if fail_msgs or has_be_ops:
                        # 失敗応答あり、または BE 操作を含むバッチは実キャッシュ＋BE NBT と厳密照合する
                        ok_n, batch_failed = self._verify_batch_ops(batch_ops, fail_msgs)
                        applied_count += ok_n
                        failed_ops.extend(batch_failed)
                    else:
                        # 非 BE 正常応答時も broadcastChanges のチャンクキャッシュ更新を待機する
                        registry = self._get_registry()
                        expected_ids = {
                            op.pos: sid
                            for op in batch_ops
                            if (sid := registry.get_id(op.state)) is not None
                        }
                        self._client.chunk_cache.wait_for_expected_states(
                            expected_ids,
                            timeout=0.35,
                            is_disconnected=lambda: not self._client.is_connected,
                        )
                        applied_count += len(batch_ops)

                    # tick_budget_ms に基づくクライアント側送信量ペース制御
                    if b_idx + 1 < len(batches) and elapsed_ms > self.tick_budget_ms:
                        pause_sec = min(0.05, (elapsed_ms - self.tick_budget_ms) / 1000.0)
                        time.sleep(pause_sec)

                if aborted_due_to_disconnect:
                    break
            finally:
                self._release_temp_forceloads(tile_chunks, pre_existing)

        return ApplyPhaseResult(
            applied_count=applied_count,
            failed_ops=tuple(failed_ops),
        )
