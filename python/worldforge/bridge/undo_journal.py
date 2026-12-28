"""SQLite 永続トランザクションジャーナルと競合検知付き安全 Undo 管理。

事前保護（未検証 BlockEntity の上書き拒否）、3相混在差分適用後の読戻し確定記録、
および Undo 時の現在状態照合による競合スキップ・座標報告を提供する。
"""

from __future__ import annotations

import copy
import json
import sqlite3
import uuid
from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from worldforge.bridge.diff import (
    AIR,
    BlockCategory,
    ThreePhaseDiff,
    classify_block,
    coupled_positions,
    is_air,
    is_block_entity,
    plan_three_phase_diff,
    support_positions,
)
from worldforge.bridge.protocol import LiveWorldBridge, WorldSnapshot
from worldforge.model.block import BlockState
from worldforge.model.errors import WorldForgeError
from worldforge.model.vec import AABB, Vec3
from worldforge.storage.volume import BlockVolume, Volume


class UnsafeBlockEntityOverwriteError(WorldForgeError):
    """完全な NBT 取得・復元が未確認な既存 BlockEntity の上書きを拒否する例外。"""

    code = "UNSAFE_BLOCK_ENTITY_OVERWRITE"

    def __init__(self, positions: Iterable[Vec3], block_ids: Mapping[Vec3, str]) -> None:
        self.positions = tuple(sorted(positions, key=lambda p: (p.y, p.z, p.x)))
        self.block_ids = dict(block_ids)
        detail = ", ".join(f"{pos}({self.block_ids.get(pos, '?')})" for pos in self.positions)
        super().__init__(
            f"{self.code}: NBT 復元未確認の既存 BlockEntity を上書きできません: {detail}"
        )


@dataclass(frozen=True, slots=True)
class CellRecord:
    """ジャーナルへ記録する1セルの状態（BlockState + 任意 NBT）。"""

    state: BlockState
    nbt: dict[str, Any] | None = None


@dataclass(frozen=True, slots=True)
class TransactionRecord:
    """1回の適用トランザクション記録。"""

    tx_id: str
    build_id: str
    bounds: AABB
    before_cells: dict[Vec3, CellRecord]
    applied_cells: dict[Vec3, CellRecord]
    partial_failures: tuple[tuple[Vec3, str], ...]
    timestamp: str
    status: str = "applied"
    uncertain_cells: frozenset[Vec3] = frozenset()


@dataclass(frozen=True, slots=True)
class ApplyResult:
    """``LiveSessionManager.apply_volume`` の実行結果。"""

    tx_id: str
    bounds: AABB
    diff: ThreePhaseDiff
    applied_count: int
    partial_failures: tuple[tuple[Vec3, str], ...]
    status: str


@dataclass(frozen=True, slots=True)
class UndoResult:
    """``LiveSessionManager.undo`` の実行結果。"""

    tx_id: str
    restored_count: int
    conflict_cells: tuple[Vec3, ...]
    partial_failures: tuple[tuple[Vec3, str], ...]
    forced: bool
    status: str
    deferred_cells: tuple[Vec3, ...] = ()


def _pos_to_key(pos: Vec3) -> str:
    return f"{pos.x},{pos.y},{pos.z}"


def _key_to_pos(key: str) -> Vec3:
    x_s, y_s, z_s = key.split(",")
    return Vec3(int(x_s), int(y_s), int(z_s))


def _serialize_cells(cells: Mapping[Vec3, CellRecord]) -> str:
    payload = {
        _pos_to_key(pos): {"state": rec.state.to_string(), "nbt": rec.nbt}
        for pos, rec in cells.items()
    }
    return json.dumps(payload, ensure_ascii=False, sort_keys=True)


def _deserialize_cells(raw: str) -> dict[Vec3, CellRecord]:
    data = json.loads(raw)
    result: dict[Vec3, CellRecord] = {}
    for key, entry in data.items():
        result[_key_to_pos(key)] = CellRecord(
            state=BlockState.parse(entry["state"]),
            nbt=entry.get("nbt"),
        )
    return result


def _serialize_bounds(bounds: AABB) -> str:
    return json.dumps({"min": bounds.min.to_list(), "max": bounds.max.to_list()})


def _deserialize_bounds(raw: str) -> AABB:
    data = json.loads(raw)
    return AABB(Vec3.from_seq(data["min"]), Vec3.from_seq(data["max"]))


def _serialize_failures(failures: Iterable[tuple[Vec3, str]]) -> str:
    return json.dumps(
        [{"pos": pos.to_list(), "error": err} for pos, err in failures],
        ensure_ascii=False,
    )


def _deserialize_failures(raw: str) -> tuple[tuple[Vec3, str], ...]:
    data = json.loads(raw)
    return tuple((Vec3.from_seq(item["pos"]), str(item["error"])) for item in data)


def _serialize_positions(positions: Iterable[Vec3]) -> str:
    ordered = sorted(set(positions), key=lambda p: (p.y, p.z, p.x))
    return json.dumps([pos.to_list() for pos in ordered], ensure_ascii=False)


def _deserialize_positions(raw: str | None) -> frozenset[Vec3]:
    if not raw:
        return frozenset()
    data = json.loads(raw)
    return frozenset(Vec3.from_seq(item) for item in data)


class UndoJournal:
    """SQLite ベースの永続トランザクションジャーナル。"""

    def __init__(self, db_path: str | Path) -> None:
        self._db_path = str(db_path)
        if self._db_path != ":memory:":
            Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self._db_path)
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS transactions (
                tx_id TEXT PRIMARY KEY,
                build_id TEXT NOT NULL,
                bounds TEXT NOT NULL,
                before_cells TEXT NOT NULL,
                applied_cells TEXT NOT NULL,
                partial_failures TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                status TEXT NOT NULL,
                uncertain_cells TEXT NOT NULL DEFAULT '[]'
            )
            """
        )
        cols = {
            row[1]
            for row in self._conn.execute("PRAGMA table_info(transactions)").fetchall()
        }
        if "uncertain_cells" not in cols:
            self._conn.execute(
                "ALTER TABLE transactions ADD COLUMN uncertain_cells TEXT NOT NULL DEFAULT '[]'"
            )
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> UndoJournal:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def record_transaction(self, record: TransactionRecord) -> None:
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO transactions (
                    tx_id, build_id, bounds, before_cells, applied_cells,
                    partial_failures, timestamp, status, uncertain_cells
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.tx_id,
                    record.build_id,
                    _serialize_bounds(record.bounds),
                    _serialize_cells(record.before_cells),
                    _serialize_cells(record.applied_cells),
                    _serialize_failures(record.partial_failures),
                    record.timestamp,
                    record.status,
                    _serialize_positions(record.uncertain_cells),
                ),
            )

    def get_transaction(self, tx_id: str) -> TransactionRecord | None:
        row = self._conn.execute(
            """
            SELECT tx_id, build_id, bounds, before_cells, applied_cells,
                   partial_failures, timestamp, status, uncertain_cells
            FROM transactions
            WHERE tx_id = ?
            """,
            (tx_id,),
        ).fetchone()
        if row is None:
            return None
        return TransactionRecord(
            tx_id=row[0],
            build_id=row[1],
            bounds=_deserialize_bounds(row[2]),
            before_cells=_deserialize_cells(row[3]),
            applied_cells=_deserialize_cells(row[4]),
            partial_failures=_deserialize_failures(row[5]),
            timestamp=row[6],
            status=row[7],
            uncertain_cells=_deserialize_positions(row[8]),
        )

    def list_transactions(self, build_id: str | None = None) -> list[TransactionRecord]:
        if build_id is None:
            rows = self._conn.execute(
                """
                SELECT tx_id, build_id, bounds, before_cells, applied_cells,
                       partial_failures, timestamp, status, uncertain_cells
                FROM transactions
                ORDER BY timestamp ASC, tx_id ASC
                """
            ).fetchall()
        else:
            rows = self._conn.execute(
                """
                SELECT tx_id, build_id, bounds, before_cells, applied_cells,
                       partial_failures, timestamp, status, uncertain_cells
                FROM transactions
                WHERE build_id = ?
                ORDER BY timestamp ASC, tx_id ASC
                """,
                (build_id,),
            ).fetchall()
        return [
            TransactionRecord(
                tx_id=row[0],
                build_id=row[1],
                bounds=_deserialize_bounds(row[2]),
                before_cells=_deserialize_cells(row[3]),
                applied_cells=_deserialize_cells(row[4]),
                partial_failures=_deserialize_failures(row[5]),
                timestamp=row[6],
                status=row[7],
                uncertain_cells=_deserialize_positions(row[8]),
            )
            for row in rows
        ]

    def update_status(self, tx_id: str, status: str) -> None:
        with self._conn:
            self._conn.execute(
                "UPDATE transactions SET status = ? WHERE tx_id = ?",
                (status, tx_id),
            )


_MAX_DYNAMIC_CHAIN_STEPS = 64


def _expand_bounds_for_neighbors(bounds: AABB) -> AABB:
    """隣接依存ブロック（壁付松明・二段扉・直上砂等）を含めて読み取る拡張境界を返す。"""
    return AABB(bounds.min - Vec3(1, 1, 1), bounds.max + Vec3(1, 2, 1))


def _read_region_with_dynamic_chains(
    bridge: LiveWorldBridge,
    base_bounds: AABB,
    *,
    max_chain_steps: int = _MAX_DYNAMIC_CHAIN_STEPS,
) -> tuple[AABB, WorldSnapshot]:
    """重力・支持連鎖が読取境界に到達した場合のみ該当方向へ取得範囲を動的延長する。"""
    read_bounds = _expand_bounds_for_neighbors(base_bounds)
    snapshot = bridge.read_region(read_bounds)

    for _ in range(max_chain_steps):
        # base_bounds から連鎖到達する GRAVITY / DEPENDENT セルを抽出する。
        affected: set[Vec3] = set()
        candidates = [
            (pos, state)
            for pos, state in snapshot.volume
            if not is_air(state)
            and classify_block(state) in (BlockCategory.GRAVITY, BlockCategory.DEPENDENT)
        ]
        while True:
            added = False
            for pos, state in candidates:
                if pos in affected:
                    continue
                if base_bounds.contains(pos):
                    affected.add(pos)
                    added = True
                    continue
                deps = support_positions(pos, state) + coupled_positions(pos, state)
                if any(base_bounds.contains(dep) or dep in affected for dep in deps):
                    affected.add(pos)
                    added = True
            if not added:
                break

        grow_neg_x = False
        grow_pos_x = False
        grow_neg_y = False
        grow_pos_y = False
        grow_neg_z = False
        grow_pos_z = False
        for pos in affected:
            cat = classify_block(snapshot.state_at(pos))
            if pos.y == read_bounds.max.y:
                grow_pos_y = True
            if cat == BlockCategory.DEPENDENT:
                if pos.y == read_bounds.min.y:
                    grow_neg_y = True
                if pos.x == read_bounds.min.x:
                    grow_neg_x = True
                if pos.x == read_bounds.max.x:
                    grow_pos_x = True
                if pos.z == read_bounds.min.z:
                    grow_neg_z = True
                if pos.z == read_bounds.max.z:
                    grow_pos_z = True

        if not (grow_neg_x or grow_pos_x or grow_neg_y or grow_pos_y or grow_neg_z or grow_pos_z):
            break

        read_bounds = AABB(
            Vec3(
                read_bounds.min.x - (1 if grow_neg_x else 0),
                read_bounds.min.y - (1 if grow_neg_y else 0),
                read_bounds.min.z - (1 if grow_neg_z else 0),
            ),
            Vec3(
                read_bounds.max.x + (1 if grow_pos_x else 0),
                read_bounds.max.y + (1 if grow_pos_y else 0),
                read_bounds.max.z + (1 if grow_pos_z else 0),
            ),
        )
        snapshot = bridge.read_region(read_bounds)

    return read_bounds, snapshot


def _copy_snapshot_as_volume(
    snapshot: WorldSnapshot,
) -> tuple[BlockVolume, dict[Vec3, dict[str, Any]]]:
    vol = BlockVolume()
    for pos, state in snapshot.volume:
        if not is_air(state):
            vol.set(pos, state)
    nbt_copy = {pos: copy.deepcopy(data) for pos, data in snapshot.nbt.items()}
    return vol, nbt_copy


class LiveSessionManager:
    """事前保護・3相適用・読戻し確定・競合検知安全 Undo を統括するセッション管理。"""

    def __init__(
        self,
        bridge: LiveWorldBridge,
        journal: UndoJournal,
        *,
        build_id: str = "default",
    ) -> None:
        self.bridge = bridge
        self.journal = journal
        self.build_id = build_id

    def _ensure_safe_block_entity_overwrites(
        self,
        snapshot: WorldSnapshot,
        diff: ThreePhaseDiff,
        *,
        allow_unsafe_block_entity_overwrite: bool,
    ) -> None:
        """NBT 復元未確認の既存 BlockEntity を変更・撤去対象に含む場合は拒否する。"""
        if allow_unsafe_block_entity_overwrite:
            return
        caps = self.bridge.get_capabilities()
        if not caps.can_safely_roundtrip_block_entities:
            unsafe: dict[Vec3, str] = {}
            for pos in diff.touched_positions:
                state = snapshot.state_at(pos)
                if is_block_entity(state):
                    unsafe[pos] = state.id
            if unsafe:
                raise UnsafeBlockEntityOverwriteError(unsafe.keys(), unsafe)
            return

        validator = getattr(self.bridge, "validate_safe_block_entity_overwrites", None)
        if callable(validator):
            validator(snapshot, diff.touched_positions)

    def apply_volume(
        self,
        target_volume: Volume,
        *,
        bounds: AABB | None = None,
        only_positions: Collection[Vec3] | None = None,
        target_nbt: Mapping[Vec3, dict[str, Any]] | None = None,
        allow_unsafe_block_entity_overwrite: bool = False,
        suppress_updates: bool = True,
    ) -> ApplyResult:
        """``target_volume`` を3相混在差分で安全適用し、読戻し結果をジャーナルへ記録する。

        ``only_positions`` を指定した場合は最新ライブスナップショットを基準に、そのセル集合のみを
        ``target_volume`` で上書きする（同一外接箱内のプレイヤー手修正セルや他部品を保全する）。
        通常更新で形状が変わる隣接階段も読戻しとジャーナルの対象に含める。
        """
        pos_filter: frozenset[Vec3] | None = (
            frozenset(only_positions) if only_positions is not None else None
        )
        if pos_filter is not None and not pos_filter:
            empty_bounds = bounds or target_volume.bounds() or AABB(Vec3(0, 0, 0), Vec3(0, 0, 0))
            return ApplyResult(
                tx_id="",
                bounds=empty_bounds,
                diff=ThreePhaseDiff(
                    phase1_remove=(),
                    phase2_rigid=(),
                    phase3_place=(),
                    changed_positions=frozenset(),
                    evacuated_positions=frozenset(),
                ),
                applied_count=0,
                partial_failures=(),
                status="no_op",
            )

        target_bounds = bounds or (
            AABB.from_points(pos_filter) if pos_filter is not None else target_volume.bounds()
        )
        if target_bounds is None:
            raise WorldForgeError("空の Volume には明示的な bounds を指定してください")

        placement_side_effects = getattr(self.bridge, "placement_side_effects", None)
        observe_neighbors = not suppress_updates and callable(placement_side_effects)
        read_target = target_bounds
        if observe_neighbors:
            # 隣接階段の形状判定には、さらにその水平隣接セルが必要になる。
            margin = Vec3(1, 0, 1)
            read_target = AABB(target_bounds.min - margin, target_bounds.max + margin)
        read_bounds, before_snapshot = _read_region_with_dynamic_chains(self.bridge, read_target)

        canonicalize = getattr(self.bridge, "canonicalize_state", None)
        after_volume, after_nbt = _copy_snapshot_as_volume(before_snapshot)
        if pos_filter is not None:
            # 指定セル集合のみ最新スナップショットへ上書きし、対象外セルは一切巻き戻さない。
            for pos in pos_filter:
                if not target_bounds.contains(pos):
                    continue
                target_state = target_volume.get(pos)
                if target_state is None or is_air(target_state):
                    after_volume.set(pos, AIR)
                    after_nbt.pop(pos, None)
                else:
                    norm_state = canonicalize(target_state) if callable(canonicalize) else target_state
                    after_volume.set(pos, norm_state)
                    if target_nbt and pos in target_nbt:
                        after_nbt[pos] = copy.deepcopy(target_nbt[pos])
                    else:
                        after_nbt.pop(pos, None)
        else:
            # target_bounds 内は target_volume の内容で置き換える（未設定セルは空気）。
            for pos, _ in list(before_snapshot.volume):
                if target_bounds.contains(pos):
                    after_volume.set(pos, AIR)
                    after_nbt.pop(pos, None)
            for pos, state in target_volume:
                if target_bounds.contains(pos):
                    norm_state = canonicalize(state) if callable(canonicalize) else state
                    after_volume.set(pos, norm_state)
                    if target_nbt and pos in target_nbt:
                        after_nbt[pos] = copy.deepcopy(target_nbt[pos])
                    else:
                        after_nbt.pop(pos, None)

        prepare_placement = getattr(self.bridge, "prepare_placement", None)
        if callable(prepare_placement):
            prepare_placement(after_volume, target_bounds, pos_filter, allow_strict_states=suppress_updates)

        diff = plan_three_phase_diff(
            before_snapshot.volume,
            after_volume,
            before_nbt=before_snapshot.nbt,
            after_nbt=after_nbt,
        )
        touched = diff.touched_positions
        side_effects = placement_side_effects(after_volume, touched) if observe_neighbors else {}
        side_effect_bounds = AABB.from_points(side_effects)
        applied_bounds = target_bounds.union(side_effect_bounds) if side_effect_bounds is not None else target_bounds
        observed_positions = sorted(touched | side_effects.keys(), key=lambda p: (p.y, p.z, p.x))

        self._ensure_safe_block_entity_overwrites(
            before_snapshot,
            diff,
            allow_unsafe_block_entity_overwrite=allow_unsafe_block_entity_overwrite,
        )

        applied_count = 0
        failures: list[tuple[Vec3, str]] = []
        failed_pos_set: set[Vec3] = set()
        uncertain_exec_pos_set: set[Vec3] = set()
        confirmed_ops: dict[Vec3, Any] = {}
        phases = (diff.phase1_remove, diff.phase2_rigid, diff.phase3_place)

        for phase_idx, phase_ops in enumerate(phases):
            if not phase_ops:
                continue
            try:
                res = self.bridge.apply_phase_ops(phase_ops, suppress_updates=suppress_updates)
            except Exception as exc:
                for op in phase_ops:
                    failures.append((op.pos, f"phase {phase_idx + 1} error: {exc}"))
                    failed_pos_set.add(op.pos)
                    uncertain_exec_pos_set.add(op.pos)
                    confirmed_ops.pop(op.pos, None)
                for rem_ops in phases[phase_idx + 1 :]:
                    for op in rem_ops:
                        failures.append((op.pos, f"aborted after phase {phase_idx + 1} error: {exc}"))
                        failed_pos_set.add(op.pos)
                break

            applied_count += res.applied_count
            phase_failed = {pos for pos, _ in res.failed_ops}
            for op in phase_ops:
                if op.pos not in phase_failed:
                    confirmed_ops[op.pos] = op
                else:
                    uncertain_exec_pos_set.add(op.pos)
                    confirmed_ops.pop(op.pos, None)

            if res.failed_ops:
                failures.extend(res.failed_ops)
                failed_pos_set.update(phase_failed)
                # フェーズ途中失敗時は後続フェーズを中止し、前段確認済みセルは保全する
                for rem_ops in phases[phase_idx + 1 :]:
                    for op in rem_ops:
                        failures.append((op.pos, f"aborted after phase {phase_idx + 1} failure"))
                        failed_pos_set.add(op.pos)
                break

        # 適用後読戻し（Readback）。通信断で読戻しに失敗しても途中変更済み分の Undo 記録は必ず保存する。
        readback_snapshot: WorldSnapshot | None = None
        try:
            readback_snapshot = self.bridge.read_region(read_bounds)
        except Exception as exc:
            readback_err = f"readback failed: {exc}"
            for pos in observed_positions:
                if pos not in failed_pos_set and pos not in confirmed_ops:
                    failures.append((pos, readback_err))
                    failed_pos_set.add(pos)
            if not failures:
                failures.append((target_bounds.min, readback_err))

        caps = self.bridge.get_capabilities()
        nbt_matcher = getattr(self.bridge, "nbt_matches", None)

        def _nbt_eq(actual: dict[str, Any] | None, expected: dict[str, Any] | None) -> bool:
            if callable(nbt_matcher):
                return bool(nbt_matcher(actual, expected))
            return actual == expected

        before_cells: dict[Vec3, CellRecord] = {}
        applied_cells: dict[Vec3, CellRecord] = {}
        uncertain_cells: set[Vec3] = set()
        for pos in observed_positions:
            b_state = before_snapshot.state_at(pos)
            b_nbt = before_snapshot.nbt_at(pos)
            before_cells[pos] = CellRecord(state=b_state, nbt=b_nbt)
            expected_state = side_effects.get(pos) or after_volume.get(pos) or AIR
            expected_nbt = after_nbt.get(pos)

            if readback_snapshot is not None:
                r_state = readback_snapshot.state_at(pos)
                r_nbt = readback_snapshot.nbt_at(pos)
                if pos in uncertain_exec_pos_set:
                    # 実行失敗セルが変更前状態と完全一致（未変更）の場合のみ記録し、
                    # 変更前と異なる場合（部分書込・第三者変更の可能性）は結果不明として通常 Undo から除外する
                    if r_state == b_state and (
                        not caps.supports_block_entity_read or _nbt_eq(r_nbt, b_nbt)
                    ):
                        applied_cells[pos] = CellRecord(state=r_state, nbt=r_nbt)
                    else:
                        uncertain_cells.add(pos)
                else:
                    if pos in side_effects and r_state not in (b_state, expected_state):
                        uncertain_cells.add(pos)
                    else:
                        applied_cells[pos] = CellRecord(state=r_state, nbt=r_nbt)
                    if pos not in failed_pos_set:
                        if r_state != expected_state:
                            failures.append(
                                (
                                    pos,
                                    f"readback mismatch: expected {expected_state}, actual {r_state}",
                                )
                            )
                        elif (
                            caps.can_safely_roundtrip_block_entities
                            and is_block_entity(expected_state)
                            and not _nbt_eq(r_nbt, expected_nbt)
                        ):
                            failures.append(
                                (
                                    pos,
                                    f"readback nbt mismatch: expected {expected_nbt}, actual {r_nbt}",
                                )
                            )
            else:
                # 読戻し不能（通信断）: 実行失敗/未確認セルは通常 Undo から除外し、
                # 前段フェーズで確認済みのセルのみ最終確認済み状態を記録する
                if pos in uncertain_exec_pos_set:
                    uncertain_cells.add(pos)
                elif pos in confirmed_ops:
                    conf_op = confirmed_ops[pos]
                    applied_cells[pos] = CellRecord(
                        state=conf_op.state,
                        nbt=copy.deepcopy(conf_op.nbt) if conf_op.nbt is not None else None,
                    )
                else:
                    uncertain_cells.add(pos)

        tx_id = uuid.uuid4().hex
        status = "partial_failure" if failures else "applied"
        record = TransactionRecord(
            tx_id=tx_id,
            build_id=self.build_id,
            bounds=applied_bounds,
            before_cells=before_cells,
            applied_cells=applied_cells,
            partial_failures=tuple(failures),
            timestamp=datetime.now(timezone.utc).isoformat(),
            status=status,
            uncertain_cells=frozenset(uncertain_cells),
        )
        self.journal.record_transaction(record)

        return ApplyResult(
            tx_id=tx_id,
            bounds=applied_bounds,
            diff=diff,
            applied_count=applied_count,
            partial_failures=tuple(failures),
            status=status,
        )

    def undo(
        self,
        tx_id: str,
        *,
        force_overwrite_conflicts: bool = False,
        allow_unsafe_block_entity_overwrite: bool = False,
        suppress_updates: bool = True,
    ) -> UndoResult:
        """指定トランザクションを現在状態と照合し、安全な逆3相差分で復元する。"""
        record = self.journal.get_transaction(tx_id)
        if record is None:
            raise WorldForgeError(f"未登録の tx_id です: {tx_id}")

        if not record.before_cells:
            self.journal.update_status(tx_id, "undone")
            return UndoResult(
                tx_id=tx_id,
                restored_count=0,
                conflict_cells=(),
                partial_failures=(),
                forced=force_overwrite_conflicts,
                status="no_op",
                deferred_cells=(),
            )

        all_recorded_bounds = AABB.from_points(record.before_cells.keys())
        assert all_recorded_bounds is not None
        base_bounds = record.bounds.union(all_recorded_bounds)
        read_bounds, current_snapshot = _read_region_with_dynamic_chains(
            self.bridge, base_bounds
        )
        caps = self.bridge.get_capabilities()
        nbt_matcher = getattr(self.bridge, "nbt_matches", None)

        def _nbt_eq(actual: dict[str, Any] | None, expected: dict[str, Any] | None) -> bool:
            if callable(nbt_matcher):
                return bool(nbt_matcher(actual, expected))
            return actual == expected

        # 競合検知: 適用確認済み状態（applied_cells）と現在のワールド状態を照合する。
        conflicts: list[Vec3] = []
        conflict_set: set[Vec3] = set()
        for pos, applied_rec in record.applied_cells.items():
            cur_state = current_snapshot.state_at(pos)
            cur_nbt = current_snapshot.nbt_at(pos)
            state_changed = cur_state != applied_rec.state
            nbt_changed = caps.supports_block_entity_read and (not _nbt_eq(cur_nbt, applied_rec.nbt))
            if state_changed or nbt_changed:
                conflicts.append(pos)
                conflict_set.add(pos)

        conflicts.sort(key=lambda p: (p.y, p.z, p.x))

        # 逆差分ターゲット（current -> before）を構築。
        # 既定では競合セル・結果不明/失敗セル（uncertain_cells）・およびそれらに退避で触れる支持体を
        # 不動点まで保留・除外し、第三者変更の上書きを防ぐ。
        excluded_set: set[Vec3] = (
            set() if force_overwrite_conflicts else (set(conflict_set) | set(record.uncertain_cells))
        )
        deferred_set: set[Vec3] = (
            set() if force_overwrite_conflicts else set(record.uncertain_cells)
        )

        while True:
            target_volume, target_nbt = _copy_snapshot_as_volume(current_snapshot)
            restorable_positions: list[Vec3] = []
            for pos, before_rec in record.before_cells.items():
                if pos in excluded_set:
                    continue
                restorable_positions.append(pos)
                target_volume.set(pos, before_rec.state)
                if before_rec.nbt is not None:
                    target_nbt[pos] = copy.deepcopy(before_rec.nbt)
                else:
                    target_nbt.pop(pos, None)

            reverse_diff = plan_three_phase_diff(
                current_snapshot.volume,
                target_volume,
                before_nbt=current_snapshot.nbt,
                after_nbt=target_nbt,
            )

            if force_overwrite_conflicts:
                break

            touched_protected = reverse_diff.touched_positions & excluded_set
            if not touched_protected:
                break

            # 保護対象セルを退避させる原因となった支持体（changed_positions）を連鎖逆辿りで特定する。
            newly_deferred: set[Vec3] = set()
            queue = list(touched_protected)
            visited = set(touched_protected)
            while queue:
                cur_pos = queue.pop(0)
                cur_state = current_snapshot.state_at(cur_pos)
                deps = support_positions(cur_pos, cur_state) + coupled_positions(cur_pos, cur_state)
                for dep in deps:
                    if dep in reverse_diff.changed_positions and dep not in excluded_set:
                        newly_deferred.add(dep)
                    elif dep in reverse_diff.evacuated_positions and dep not in visited:
                        visited.add(dep)
                        queue.append(dep)

            if not newly_deferred:
                break
            deferred_set.update(newly_deferred)
            excluded_set.update(newly_deferred)

        deferred_cells = tuple(sorted(deferred_set, key=lambda p: (p.y, p.z, p.x)))

        # 通常適用と同一の事前保護: 未検証 BlockEntity の撤去・上書きを既定で拒否する。
        self._ensure_safe_block_entity_overwrites(
            current_snapshot,
            reverse_diff,
            allow_unsafe_block_entity_overwrite=allow_unsafe_block_entity_overwrite,
        )

        failures: list[tuple[Vec3, str]] = []
        undo_phases = (
            reverse_diff.phase1_remove,
            reverse_diff.phase2_rigid,
            reverse_diff.phase3_place,
        )
        for phase_idx, phase_ops in enumerate(undo_phases):
            if not phase_ops:
                continue
            try:
                res = self.bridge.apply_phase_ops(phase_ops, suppress_updates=suppress_updates)
            except Exception as exc:
                for op in phase_ops:
                    failures.append((op.pos, f"undo phase {phase_idx + 1} error: {exc}"))
                for rem_ops in undo_phases[phase_idx + 1 :]:
                    for op in rem_ops:
                        failures.append((op.pos, f"undo aborted after phase {phase_idx + 1} error: {exc}"))
                break
            if res.failed_ops:
                failures.extend(res.failed_ops)
                for rem_ops in undo_phases[phase_idx + 1 :]:
                    for op in rem_ops:
                        failures.append((op.pos, f"undo aborted after phase {phase_idx + 1} failure"))
                break

        # 最終読戻し照合
        final_snapshot = self.bridge.read_region(read_bounds)
        failed_pos_set = {pos for pos, _ in failures}
        restored_count = 0
        for pos in restorable_positions:
            expected_rec = record.before_cells[pos]
            actual_state = final_snapshot.state_at(pos)
            actual_nbt = final_snapshot.nbt_at(pos)
            nbt_ok = (not caps.supports_block_entity_read) or _nbt_eq(actual_nbt, expected_rec.nbt)
            if actual_state == expected_rec.state and nbt_ok:
                restored_count += 1
            elif pos not in failed_pos_set:
                failures.append(
                    (
                        pos,
                        f"undo readback mismatch: expected {expected_rec.state}, actual {actual_state}",
                    )
                )

        if failures or ((conflicts or deferred_cells) and not force_overwrite_conflicts):
            status = "partial_undo"
        else:
            status = "undone"
        self.journal.update_status(tx_id, status)

        return UndoResult(
            tx_id=tx_id,
            restored_count=restored_count,
            conflict_cells=tuple(conflicts),
            partial_failures=tuple(failures),
            forced=force_overwrite_conflicts,
            status=status,
            deferred_cells=deferred_cells,
        )
