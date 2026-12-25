"""WF-16a 単体テスト: 統一3相混在差分・物理モック・安全 Undo ジャーナル・GDMC-HTTP アダプタ。"""

from __future__ import annotations

import json
import threading
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from worldforge.bridge import (
    AIR,
    BlockCategory,
    BlockOp,
    BridgeConnectionError,
    GdmcHttpBridge,
    LiveSessionManager,
    LiveWorldBridge,
    SimulatedMinecraftBridge,
    UndoJournal,
    UnsafeBlockEntityOverwriteError,
    classify_block,
    plan_three_phase_diff,
)
from worldforge.model.block import BlockState
from worldforge.model.vec import AABB, Vec3
from worldforge.storage.volume import BlockVolume


def _make_wall_torch_door_sand_world() -> SimulatedMinecraftBridge:
    """壁・床・壁付松明・二段扉・壁上の砂を含む初期ワールドを構築する。"""
    sim = SimulatedMinecraftBridge()
    stone = BlockState.of("minecraft:stone")
    # 床 (y=0)
    for x in range(4):
        sim.set_block_direct(Vec3(x, 0, 0), stone)
    # 壁 (x=0, y=1..2)
    sim.set_block_direct(Vec3(0, 1, 0), stone)
    sim.set_block_direct(Vec3(0, 2, 0), stone)
    # 壁付松明 (x=1, y=1, z=0): facing=east -> 西側 (0,1,0) の壁に付着
    sim.set_block_direct(Vec3(1, 1, 0), BlockState.of("minecraft:wall_torch", facing="east"))
    # 二段扉 (x=2, y=1..2, z=0): 床 (2,0,0) の上に立つ
    sim.set_block_direct(
        Vec3(2, 1, 0),
        BlockState.of("minecraft:oak_door", facing="north", half="lower"),
    )
    sim.set_block_direct(
        Vec3(2, 2, 0),
        BlockState.of("minecraft:oak_door", facing="north", half="upper"),
    )
    # 壁上の砂 (x=0, y=3..4, z=0): 壁 (0,2,0) の上に積まれた2段の砂
    sim.set_block_direct(Vec3(0, 3, 0), BlockState.of("minecraft:sand"))
    sim.set_block_direct(Vec3(0, 4, 0), BlockState.of("minecraft:sand"))
    return sim


def test_block_classification_categories() -> None:
    assert classify_block(BlockState.of("minecraft:wall_torch", facing="east")) == BlockCategory.DEPENDENT
    assert classify_block(BlockState.of("minecraft:oak_door", half="lower")) == BlockCategory.DEPENDENT
    assert classify_block(BlockState.of("minecraft:oak_sign")) == BlockCategory.DEPENDENT
    assert classify_block(BlockState.of("minecraft:white_carpet")) == BlockCategory.DEPENDENT
    assert classify_block(BlockState.of("minecraft:water")) == BlockCategory.DEPENDENT
    assert classify_block(BlockState.of("minecraft:stone_button", face="wall", facing="north")) == BlockCategory.DEPENDENT

    assert classify_block(BlockState.of("minecraft:sand")) == BlockCategory.GRAVITY
    assert classify_block(BlockState.of("minecraft:gravel")) == BlockCategory.GRAVITY
    assert classify_block(BlockState.of("minecraft:white_concrete_powder")) == BlockCategory.GRAVITY
    assert classify_block(BlockState.of("minecraft:anvil")) == BlockCategory.GRAVITY
    assert classify_block(BlockState.of("minecraft:scaffolding")) == BlockCategory.GRAVITY
    assert classify_block(BlockState.of("minecraft:dragon_egg")) == BlockCategory.GRAVITY

    assert classify_block(BlockState.of("minecraft:stone_bricks")) == BlockCategory.RIGID
    assert classify_block(BlockState.of("minecraft:oak_stairs", facing="north")) == BlockCategory.RIGID
    assert classify_block(BlockState.of("minecraft:oak_leaves", persistent="true")) == BlockCategory.RIGID


def test_mixed_diff_wall_swap_preserves_torch_door_sand_and_roundtrips_undo(tmp_path: Path) -> None:
    """壁ブロック交換（混在差分）で壁付松明・ドア・砂が1個も脱落/落下せず、Undo後も完全復元される。"""
    # まず反証: 3相差分なしで壁を直接書き換えると物理シミュレータ上で脱落が発生することを確認
    naive_sim = _make_wall_torch_door_sand_world()
    naive_sim.apply_phase_ops(
        [BlockOp(pos=Vec3(0, 1, 0), state=BlockState.of("minecraft:oak_planks"))]
    )
    assert len(naive_sim.dropped_items) == 1
    assert naive_sim.dropped_items[0][0] == Vec3(1, 1, 0)

    # 本番テスト: LiveSessionManager + 統一3相混在差分
    sim = _make_wall_torch_door_sand_world()
    assert isinstance(sim, LiveWorldBridge)
    journal = UndoJournal(tmp_path / "undo.sqlite")
    mgr = LiveSessionManager(sim, journal, build_id="house-1")

    # 対象: 壁 (0,1,0), (0,2,0) を oak_planks へ、扉下の床 (2,0,0) を cobblestone へ交換
    # （松明・扉・砂自体は target に含めない混在差分！）
    target = BlockVolume()
    target.set(Vec3(0, 0, 0), BlockState.of("minecraft:stone"))
    target.set(Vec3(1, 0, 0), BlockState.of("minecraft:stone"))
    target.set(Vec3(2, 0, 0), BlockState.of("minecraft:cobblestone"))
    target.set(Vec3(0, 1, 0), BlockState.of("minecraft:oak_planks"))
    target.set(Vec3(0, 2, 0), BlockState.of("minecraft:oak_planks"))
    # 松明と扉の位置は target_bounds (0..2, 0..2, 0..0) 内なので現行状態を維持指定
    target.set(Vec3(1, 1, 0), BlockState.of("minecraft:wall_torch", facing="east"))
    target.set(Vec3(2, 1, 0), BlockState.of("minecraft:oak_door", facing="north", half="lower"))
    target.set(Vec3(2, 2, 0), BlockState.of("minecraft:oak_door", facing="north", half="upper"))

    apply_res = mgr.apply_volume(target)
    assert apply_res.status == "applied"
    assert apply_res.partial_failures == ()
    assert sim.dropped_items == []
    assert sim.fallen_blocks == []

    # 壁・床が交換され、壁付松明・二段扉・2段の砂（範囲外だが支持連鎖）も全て健全
    assert sim.get_block(Vec3(0, 1, 0)) == BlockState.of("minecraft:oak_planks")
    assert sim.get_block(Vec3(0, 2, 0)) == BlockState.of("minecraft:oak_planks")
    assert sim.get_block(Vec3(2, 0, 0)) == BlockState.of("minecraft:cobblestone")
    assert sim.get_block(Vec3(1, 1, 0)) == BlockState.of("minecraft:wall_torch", facing="east")
    assert sim.get_block(Vec3(2, 1, 0)) == BlockState.of("minecraft:oak_door", facing="north", half="lower")
    assert sim.get_block(Vec3(2, 2, 0)) == BlockState.of("minecraft:oak_door", facing="north", half="upper")
    assert sim.get_block(Vec3(0, 3, 0)) == BlockState.of("minecraft:sand")
    assert sim.get_block(Vec3(0, 4, 0)) == BlockState.of("minecraft:sand")

    # Phase 1 に松明・扉上下・砂2段が退避登録されていること（Y降順）
    p1_ys = [op.pos.y for op in apply_res.diff.phase1_remove]
    assert p1_ys == sorted(p1_ys, reverse=True)
    assert Vec3(1, 1, 0) in apply_res.diff.evacuated_positions
    assert Vec3(2, 1, 0) in apply_res.diff.evacuated_positions
    assert Vec3(2, 2, 0) in apply_res.diff.evacuated_positions
    assert Vec3(0, 3, 0) in apply_res.diff.evacuated_positions

    # Undo 実行: 逆3相差分で脱落・落下ゼロのまま完全復元
    undo_res = mgr.undo(apply_res.tx_id)
    assert undo_res.status == "undone"
    assert undo_res.conflict_cells == ()
    assert undo_res.partial_failures == ()
    assert sim.dropped_items == []
    assert sim.fallen_blocks == []

    assert sim.get_block(Vec3(0, 1, 0)) == BlockState.of("minecraft:stone")
    assert sim.get_block(Vec3(0, 2, 0)) == BlockState.of("minecraft:stone")
    assert sim.get_block(Vec3(2, 0, 0)) == BlockState.of("minecraft:stone")
    assert sim.get_block(Vec3(1, 1, 0)) == BlockState.of("minecraft:wall_torch", facing="east")
    assert sim.get_block(Vec3(2, 1, 0)) == BlockState.of("minecraft:oak_door", facing="north", half="lower")
    assert sim.get_block(Vec3(2, 2, 0)) == BlockState.of("minecraft:oak_door", facing="north", half="upper")
    assert sim.get_block(Vec3(0, 3, 0)) == BlockState.of("minecraft:sand")
    assert sim.get_block(Vec3(0, 4, 0)) == BlockState.of("minecraft:sand")
    journal.close()


def test_unsafe_block_entity_overwrite_rejected_by_default(tmp_path: Path) -> None:
    """NBT 読取・復元未確認のチェスト上書きは既定で UNSAFE_BLOCK_ENTITY_OVERWRITE 拒否される。"""
    sim = SimulatedMinecraftBridge(
        supports_block_entity_read=False,
        supports_block_entity_write=False,
    )
    chest_pos = Vec3(1, 1, 1)
    chest_state = BlockState.of("minecraft:chest", facing="north")
    chest_nbt = {"Items": [{"id": "minecraft:diamond", "Count": 3}]}
    sim.set_block_direct(chest_pos, chest_state, nbt=chest_nbt)

    journal = UndoJournal(tmp_path / "be.sqlite")
    mgr = LiveSessionManager(sim, journal)

    target = BlockVolume()
    target.set(chest_pos, BlockState.of("minecraft:stone"))

    with pytest.raises(UnsafeBlockEntityOverwriteError) as exc_info:
        mgr.apply_volume(target)

    assert "UNSAFE_BLOCK_ENTITY_OVERWRITE" in str(exc_info.value)
    assert exc_info.value.positions == (chest_pos,)
    # ワールドもジャーナルも変更されていないこと
    assert sim.get_block(chest_pos) == chest_state
    assert sim.get_nbt(chest_pos) == chest_nbt
    assert journal.list_transactions() == []

    # NBT 対応ブリッジなら安全に上書き・Undo で NBT 込み復元できる
    sim_nbt = SimulatedMinecraftBridge(
        supports_block_entity_read=True,
        supports_block_entity_write=True,
    )
    sim_nbt.set_block_direct(chest_pos, chest_state, nbt=chest_nbt)
    mgr_nbt = LiveSessionManager(sim_nbt, journal)
    res = mgr_nbt.apply_volume(target)
    assert res.status == "applied"
    assert sim_nbt.get_block(chest_pos) == BlockState.of("minecraft:stone")

    undo_res = mgr_nbt.undo(res.tx_id)
    assert undo_res.status == "undone"
    assert sim_nbt.get_block(chest_pos) == chest_state
    assert sim_nbt.get_nbt(chest_pos) == chest_nbt
    journal.close()


def test_undo_detects_player_conflict_and_supports_force_overwrite(tmp_path: Path) -> None:
    """適用後にプレイヤーが手修正したセルを競合検出し、既定スキップ・forceで強制復元できる。"""
    sim = SimulatedMinecraftBridge()
    p0 = Vec3(0, 1, 0)
    p1 = Vec3(1, 1, 0)
    p2 = Vec3(2, 1, 0)
    for p in (p0, p1, p2):
        sim.set_block_direct(p, BlockState.of("minecraft:dirt"))

    journal = UndoJournal(tmp_path / "conflict.sqlite")
    mgr = LiveSessionManager(sim, journal)

    target = BlockVolume()
    for p in (p0, p1, p2):
        target.set(p, BlockState.of("minecraft:stone_bricks"))

    apply_res = mgr.apply_volume(target)
    assert apply_res.status == "applied"

    # プレイヤーが p1 だけを手修正（gold_block に変更）
    sim.set_block_direct(p1, BlockState.of("minecraft:gold_block"))

    # 既定 Undo: p1 は競合スキップ、p0・p2 は dirt へ正常復元
    undo_res = mgr.undo(apply_res.tx_id)
    assert undo_res.status == "partial_undo"
    assert undo_res.conflict_cells == (p1,)
    assert undo_res.forced is False
    assert sim.get_block(p0) == BlockState.of("minecraft:dirt")
    assert sim.get_block(p1) == BlockState.of("minecraft:gold_block")
    assert sim.get_block(p2) == BlockState.of("minecraft:dirt")

    # force_overwrite_conflicts=True で強制復元
    forced_res = mgr.undo(apply_res.tx_id, force_overwrite_conflicts=True)
    assert forced_res.status == "undone"
    assert forced_res.forced is True
    assert p1 in forced_res.conflict_cells
    assert sim.get_block(p0) == BlockState.of("minecraft:dirt")
    assert sim.get_block(p1) == BlockState.of("minecraft:dirt")
    assert sim.get_block(p2) == BlockState.of("minecraft:dirt")
    journal.close()


def test_partial_apply_failure_records_journal_and_rolls_back_safely(tmp_path: Path) -> None:
    """通信断模擬による部分適用失敗をジャーナルへ記録し、安全に部分ロールバックできる。"""
    sim = SimulatedMinecraftBridge()
    positions = [Vec3(x, 1, 0) for x in range(4)]
    for p in positions:
        sim.set_block_direct(p, BlockState.of("minecraft:stone"))

    # 2操作目で通信断を模擬
    sim.configure_failure(fail_after_ops=2)

    journal = UndoJournal(tmp_path / "partial.sqlite")
    mgr = LiveSessionManager(sim, journal)

    target = BlockVolume()
    for p in positions:
        target.set(p, BlockState.of("minecraft:oak_planks"))

    apply_res = mgr.apply_volume(target)
    assert apply_res.status == "partial_failure"
    assert apply_res.applied_count == 2
    assert len(apply_res.partial_failures) == 2

    rec = journal.get_transaction(apply_res.tx_id)
    assert rec is not None
    assert rec.status == "partial_failure"
    assert len(rec.partial_failures) == 2
    assert rec.applied_cells[Vec3(0, 1, 0)].state == BlockState.of("minecraft:oak_planks")
    assert rec.applied_cells[Vec3(1, 1, 0)].state == BlockState.of("minecraft:oak_planks")
    assert rec.applied_cells[Vec3(2, 1, 0)].state == BlockState.of("minecraft:stone")
    assert rec.applied_cells[Vec3(3, 1, 0)].state == BlockState.of("minecraft:stone")

    # 通信復旧後に安全ロールバック（失敗セルは元の stone のままなので競合扱いされず全件復元）
    sim.clear_failure()
    undo_res = mgr.undo(apply_res.tx_id)
    assert undo_res.status == "undone"
    assert undo_res.conflict_cells == ()
    assert undo_res.partial_failures == ()
    for p in positions:
        assert sim.get_block(p) == BlockState.of("minecraft:stone")
    journal.close()


class _MockGdmcServer:
    """http.server ベースの軽量 GDMC-HTTP モックサーバー。"""

    def __init__(self) -> None:
        self.blocks: dict[Vec3, BlockState] = {}
        self.put_queries: list[dict[str, list[str]]] = []
        self.put_batch_sizes: list[int] = []
        self.chunk_requests: list[dict[str, list[str]]] = []
        self.fail_positions: set[Vec3] = set()
        self._server = self._create_server()
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    @property
    def base_url(self) -> str:
        host, port = self._server.server_address[:2]
        return f"http://{host}:{port}"

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=5)

    def _create_server(self) -> ThreadingHTTPServer:
        parent = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:  # noqa: A002
                return

            def do_GET(self) -> None:  # noqa: N802
                parsed = urllib.parse.urlparse(self.path)
                qs = urllib.parse.parse_qs(parsed.query)
                if parsed.path == "/blocks":
                    x0 = int(qs["x"][0])
                    y0 = int(qs["y"][0])
                    z0 = int(qs["z"][0])
                    dx = int(qs["dx"][0])
                    dy = int(qs["dy"][0])
                    dz = int(qs["dz"][0])
                    out: list[dict[str, Any]] = []
                    for pos, state in parent.blocks.items():
                        if (
                            x0 <= pos.x < x0 + dx
                            and y0 <= pos.y < y0 + dy
                            and z0 <= pos.z < z0 + dz
                        ):
                            entry: dict[str, Any] = {
                                "x": pos.x,
                                "y": pos.y,
                                "z": pos.z,
                                "id": state.id,
                            }
                            if state.properties:
                                entry["state"] = {k: v for k, v in state.properties}
                            out.append(entry)
                    body = json.dumps(out).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return

                if parsed.path == "/chunks":
                    parent.chunk_requests.append(qs)
                    body = b"MOCK_CHUNK_NBT"
                    self.send_response(200)
                    self.send_header("Content-Type", "application/octet-stream")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return

                self.send_response(404)
                self.end_headers()

            def do_PUT(self) -> None:  # noqa: N802
                parsed = urllib.parse.urlparse(self.path)
                qs = urllib.parse.parse_qs(parsed.query)
                if parsed.path != "/blocks":
                    self.send_response(404)
                    self.end_headers()
                    return

                length = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
                parent.put_queries.append(qs)
                parent.put_batch_sizes.append(len(payload))

                statuses: list[dict[str, Any]] = []
                for item in payload:
                    pos = Vec3(int(item["x"]), int(item["y"]), int(item["z"]))
                    if pos in parent.fail_positions:
                        statuses.append({"status": -1, "message": "mock write error"})
                        continue
                    block_id = str(item["id"])
                    props = item.get("state") or {}
                    state = BlockState.of(block_id, **{str(k): str(v) for k, v in props.items()})
                    if state.id == AIR.id:
                        parent.blocks.pop(pos, None)
                    else:
                        parent.blocks[pos] = state
                    statuses.append({"status": 1, "message": "ok"})

                body = json.dumps(statuses).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        return ThreadingHTTPServer(("127.0.0.1", 0), Handler)


def test_gdmc_http_bridge_roundtrip_with_local_mock_server(tmp_path: Path) -> None:
    """ローカルモック HTTP サーバーに対する GdmcHttpBridge の read/apply/undo 往復テスト。"""
    server = _MockGdmcServer()
    server.blocks[Vec3(0, 1, 0)] = BlockState.of("minecraft:stone")
    server.blocks[Vec3(1, 1, 0)] = BlockState.of("minecraft:wall_torch", facing="east")
    server.blocks[Vec3(16, 1, 0)] = BlockState.of("minecraft:stone")
    server.start()

    try:
        bridge = GdmcHttpBridge(
            server.base_url,
            max_batch_ops=2,
            max_chunks_per_batch=1,
            timeout_seconds=5.0,
        )
        assert isinstance(bridge, LiveWorldBridge)
        caps = bridge.get_capabilities()
        assert caps.adapter_name == "gdmc-http"
        assert caps.supports_suppress_updates is True
        assert caps.can_safely_roundtrip_block_entities is False

        # read_region & GET /chunks 検証
        snap = bridge.read_region(AABB(Vec3(0, 0, 0), Vec3(16, 2, 0)))
        assert snap.state_at(Vec3(0, 1, 0)) == BlockState.of("minecraft:stone")
        assert snap.state_at(Vec3(1, 1, 0)) == BlockState.of("minecraft:wall_torch", facing="east")
        assert bridge.read_chunks_raw(0, 0, 1, 1) == b"MOCK_CHUNK_NBT"
        assert len(server.chunk_requests) == 1

        # apply_volume -> PUT /blocks?doBlockUpdates=false&spawnDrops=false
        journal = UndoJournal(tmp_path / "gdmc.sqlite")
        mgr = LiveSessionManager(bridge, journal, build_id="gdmc-test")

        target = BlockVolume()
        target.set(Vec3(0, 1, 0), BlockState.of("minecraft:oak_planks"))
        target.set(Vec3(1, 1, 0), BlockState.of("minecraft:wall_torch", facing="east"))
        target.set(Vec3(16, 1, 0), BlockState.of("minecraft:brick_stairs", facing="north"))

        apply_res = mgr.apply_volume(target)
        assert apply_res.status == "applied"
        assert apply_res.partial_failures == ()
        assert server.blocks[Vec3(0, 1, 0)] == BlockState.of("minecraft:oak_planks")
        assert server.blocks[Vec3(1, 1, 0)] == BlockState.of("minecraft:wall_torch", facing="east")
        assert server.blocks[Vec3(16, 1, 0)] == BlockState.of("minecraft:brick_stairs", facing="north")
        assert all(
            qs.get("doBlockUpdates") == ["false"] and qs.get("spawnDrops") == ["false"]
            for qs in server.put_queries
        )
        assert max(server.put_batch_sizes) <= 2

        # undo 往復検証
        undo_res = mgr.undo(apply_res.tx_id)
        assert undo_res.status == "undone"
        assert undo_res.conflict_cells == ()
        assert server.blocks[Vec3(0, 1, 0)] == BlockState.of("minecraft:stone")
        assert server.blocks[Vec3(1, 1, 0)] == BlockState.of("minecraft:wall_torch", facing="east")
        assert server.blocks[Vec3(16, 1, 0)] == BlockState.of("minecraft:stone")
        journal.close()
    finally:
        server.stop()

    # 停止済みサーバーへの接続失敗ハンドリング確認
    dead_bridge = GdmcHttpBridge(server.base_url, timeout_seconds=1.0)
    with pytest.raises(BridgeConnectionError):
        dead_bridge.read_region(AABB(Vec3(0, 0, 0), Vec3(0, 0, 0)))

    fail_res = dead_bridge.apply_phase_ops(
        [BlockOp(pos=Vec3(0, 1, 0), state=BlockState.of("minecraft:stone"))]
    )
    assert fail_res.ok is False
    assert len(fail_res.failed_ops) == 1


def test_plan_three_phase_diff_no_op_when_identical() -> None:
    v1 = BlockVolume()
    v1.set(Vec3(0, 0, 0), BlockState.of("minecraft:stone"))
    v2 = BlockVolume()
    v2.set(Vec3(0, 0, 0), BlockState.of("minecraft:stone"))
    diff = plan_three_phase_diff(v1, v2)
    assert diff.is_empty
    assert diff.all_ops == ()


def test_undo_defers_support_cells_touching_conflict_cells(tmp_path: Path) -> None:
    """#1: 競合セルに依存関係で触れる支持体の復元も保留し、プレイヤー変更済みセルへ一切触れない。"""
    sim = SimulatedMinecraftBridge()
    wall_pos = Vec3(0, 1, 0)
    torch_pos = Vec3(1, 1, 0)
    other_pos = Vec3(3, 1, 0)
    sim.set_block_direct(wall_pos, BlockState.of("minecraft:stone"))
    sim.set_block_direct(torch_pos, BlockState.of("minecraft:wall_torch", facing="east"))
    sim.set_block_direct(other_pos, BlockState.of("minecraft:stone"))

    journal = UndoJournal(tmp_path / "conflict_support.sqlite")
    mgr = LiveSessionManager(sim, journal)

    target = BlockVolume()
    target.set(wall_pos, BlockState.of("minecraft:oak_planks"))
    target.set(torch_pos, BlockState.of("minecraft:wall_torch", facing="east"))
    target.set(other_pos, BlockState.of("minecraft:cobblestone"))
    apply_res = mgr.apply_volume(target)
    assert apply_res.status == "applied"

    # プレイヤーが壁付松明をレッドストーン壁付松明へ変更（競合セル）
    player_torch = BlockState.of("minecraft:redstone_wall_torch", facing="east")
    sim.set_block_direct(torch_pos, player_torch)

    # apply_phase_ops をフックして競合セルへ一切の撤去・再設置が発行されないことを検証
    written_positions: list[Vec3] = []
    orig_apply = sim.apply_phase_ops

    def _spy_apply(ops: Any, *, suppress_updates: bool = True) -> Any:
        written_positions.extend(op.pos for op in ops)
        return orig_apply(ops, suppress_updates=suppress_updates)

    sim.apply_phase_ops = _spy_apply  # type: ignore[method-assign]

    undo_res = mgr.undo(apply_res.tx_id)
    assert undo_res.status == "partial_undo"
    assert torch_pos in undo_res.conflict_cells
    assert wall_pos in undo_res.deferred_cells
    assert torch_pos not in written_positions
    assert wall_pos not in written_positions
    assert sim.dropped_items == []
    assert sim.get_block(torch_pos) == player_torch
    assert sim.get_block(wall_pos) == BlockState.of("minecraft:oak_planks")
    # 競合と無関係なセルは正常に復元される
    assert sim.get_block(other_pos) == BlockState.of("minecraft:stone")
    journal.close()


def test_undo_rejects_unverified_block_entity_removal_by_default(tmp_path: Path) -> None:
    """#2: Undo 時も未検証 BlockEntity（新設チェスト等）の撤去・上書きを既定で拒否する。"""
    sim = SimulatedMinecraftBridge(
        supports_block_entity_read=False,
        supports_block_entity_write=False,
    )
    chest_pos = Vec3(2, 1, 2)
    chest_state = BlockState.of("minecraft:chest", facing="south")

    journal = UndoJournal(tmp_path / "undo_be.sqlite")
    mgr = LiveSessionManager(sim, journal)

    # 空気セルへチェストを新設（既存 BE 上書きではないため適用は成功）
    target = BlockVolume()
    target.set(chest_pos, chest_state)
    apply_res = mgr.apply_volume(target)
    assert apply_res.status == "applied"

    # プレイヤーがチェストへアイテムを収納（NBT 非対応環境では BlockState 一致で競合にならない）
    player_items = {"Items": [{"id": "minecraft:emerald", "Count": 5}]}
    sim.set_block_direct(chest_pos, chest_state, nbt=player_items)

    # 既定 Undo は UNSAFE_BLOCK_ENTITY_OVERWRITE で拒否し、チェストと中身を保全する
    with pytest.raises(UnsafeBlockEntityOverwriteError) as exc_info:
        mgr.undo(apply_res.tx_id)
    assert exc_info.value.positions == (chest_pos,)
    assert sim.get_block(chest_pos) == chest_state
    assert sim.get_nbt(chest_pos) == player_items

    # 明示許可時のみ撤去を許可
    forced_undo = mgr.undo(apply_res.tx_id, allow_unsafe_block_entity_overwrite=True)
    assert forced_undo.status == "undone"
    assert sim.get_block(chest_pos) == AIR
    journal.close()


def test_is_block_entity_covers_undyed_shulker_box_and_containers() -> None:
    """#3: 無染色 shulker_box を含むコンテナ・収納・署名系 BlockEntity が漏れなく判定される。"""
    from worldforge.bridge.diff import is_block_entity

    for block_id in (
        "minecraft:shulker_box",
        "minecraft:blue_shulker_box",
        "minecraft:chest",
        "minecraft:copper_chest",
        "minecraft:oak_shelf",
        "minecraft:oak_wall_hanging_sign",
        "minecraft:player_wall_head",
        "minecraft:decorated_pot",
        "minecraft:chiseled_bookshelf",
    ):
        assert is_block_entity(BlockState.of(block_id)) is True, block_id

    for non_be in (
        "minecraft:air",
        "minecraft:stone",
        "minecraft:oak_planks",
        "minecraft:bookshelf",
    ):
        assert is_block_entity(BlockState.of(non_be)) is False, non_be


def test_dynamic_read_bounds_handles_tall_sand_stack_over_three_blocks(tmp_path: Path) -> None:
    """#4: 支持体の上に砂が3段以上（5段）積まれていても読取範囲を動的延長し落下ゼロで適用・Undoできる。"""
    sim = SimulatedMinecraftBridge()
    support_pos = Vec3(0, 1, 0)
    sim.set_block_direct(Vec3(0, 0, 0), BlockState.of("minecraft:stone"))
    sim.set_block_direct(support_pos, BlockState.of("minecraft:stone"))
    for y in range(2, 7):  # y=2, 3, 4, 5, 6 の5段積み砂
        sim.set_block_direct(Vec3(0, y, 0), BlockState.of("minecraft:sand"))

    journal = UndoJournal(tmp_path / "tall_sand.sqlite")
    mgr = LiveSessionManager(sim, journal)

    target = BlockVolume()
    target.set(support_pos, BlockState.of("minecraft:oak_planks"))
    apply_res = mgr.apply_volume(target)
    assert apply_res.status == "applied"
    assert sim.fallen_blocks == []
    assert sim.get_block(support_pos) == BlockState.of("minecraft:oak_planks")
    for y in range(2, 7):
        assert Vec3(0, y, 0) in apply_res.diff.evacuated_positions
        assert sim.get_block(Vec3(0, y, 0)) == BlockState.of("minecraft:sand")

    undo_res = mgr.undo(apply_res.tx_id)
    assert undo_res.status == "undone"
    assert sim.fallen_blocks == []
    assert sim.get_block(support_pos) == BlockState.of("minecraft:stone")
    for y in range(2, 7):
        assert sim.get_block(Vec3(0, y, 0)) == BlockState.of("minecraft:sand")
    journal.close()
