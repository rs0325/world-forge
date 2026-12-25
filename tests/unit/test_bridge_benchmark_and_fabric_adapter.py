"""WF-16b 単体テスト: FabricBridgeAdapter・ローカルモック検証・規模ベンチマークスモーク。"""

from __future__ import annotations

import json
import threading
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from worldforge.bridge import (
    DEFAULT_TICK_BUDGET_MS,
    BlockOp,
    BridgeConnectionError,
    FabricBridgeAdapter,
    LiveSessionManager,
    LiveWorldBridge,
    SimulatedMinecraftBridge,
    UndoJournal,
    format_markdown_table,
    generate_mixed_scene,
    run_benchmark_suite,
)
from worldforge.model.block import BlockState
from worldforge.model.vec import AABB, Vec3
from worldforge.storage.volume import BlockVolume


class _MockFabricBridgeServer:
    """``tools/fabric-bridge`` ループバック HTTP 契約を模擬するローカルサーバー。"""

    def __init__(self, *, required_token: str | None = None) -> None:
        self.required_token = required_token
        self.sim = SimulatedMinecraftBridge(
            mc_version="26.4.1",
            supports_block_entity_read=True,
            supports_block_entity_write=True,
            strict_physics=True,
        )
        self.redirect = False
        self.capabilities_requests: int = 0
        self.region_queries: list[dict[str, list[str]]] = []
        self.apply_payloads: list[dict[str, Any]] = []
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

            def _check_auth(self) -> bool:
                if parent.required_token is None:
                    return True
                auth = self.headers.get("Authorization", "")
                if auth == f"Bearer {parent.required_token}":
                    return True
                body = json.dumps({"error": "unauthorized"}).encode("utf-8")
                self.send_response(401)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return False

            def _send_json(self, status: int, data: Any) -> None:
                body = json.dumps(data, ensure_ascii=False).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:  # noqa: N802
                if not self._check_auth():
                    return
                parsed = urllib.parse.urlparse(self.path)
                qs = urllib.parse.parse_qs(parsed.query)

                if parsed.path == "/v1/capabilities":
                    parent.capabilities_requests += 1
                    if parent.redirect:
                        self.send_response(302)
                        self.send_header("Location", "/v1/region")
                        self.end_headers()
                        return
                    self._send_json(
                        200,
                        {
                            "adapterName": "fabric-bridge",
                            "mcVersion": "26.4.1",
                            "dataVersion": 5141,
                            "supportsBlockEntityRead": True,
                            "supportsBlockEntityWrite": True,
                            "supportsSuppressUpdates": True,
                            "supportsChunkBatch": True,
                            "maxTickBudgetMs": 15,
                        },
                    )
                    return

                if parsed.path == "/v1/region":
                    parent.region_queries.append(qs)
                    x0 = int(qs["x"][0])
                    y0 = int(qs["y"][0])
                    z0 = int(qs["z"][0])
                    dx = int(qs["dx"][0])
                    dy = int(qs["dy"][0])
                    dz = int(qs["dz"][0])
                    include_nbt = qs.get("includeNbt", ["true"])[0].lower() == "true"

                    bounds = AABB(
                        Vec3(x0, y0, z0),
                        Vec3(x0 + dx - 1, y0 + dy - 1, z0 + dz - 1),
                    )
                    snap = parent.sim.read_region(bounds)
                    blocks: list[dict[str, Any]] = []
                    for pos, state in snap.volume:
                        entry: dict[str, Any] = {
                            "x": pos.x,
                            "y": pos.y,
                            "z": pos.z,
                            "id": state.id,
                        }
                        if state.properties:
                            entry["state"] = {k: v for k, v in state.properties}
                        if include_nbt:
                            nbt = snap.nbt_at(pos)
                            if nbt is not None:
                                entry["nbt"] = nbt
                        blocks.append(entry)
                    self._send_json(200, {"blocks": blocks})
                    return

                self._send_json(404, {"error": "not found"})

            def do_POST(self) -> None:  # noqa: N802
                if not self._check_auth():
                    return
                parsed = urllib.parse.urlparse(self.path)
                if parsed.path != "/v1/apply":
                    self._send_json(404, {"error": "not found"})
                    return

                length = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
                parent.apply_payloads.append(payload)

                suppress_updates = bool(payload.get("suppressUpdates", True))
                raw_ops = payload.get("ops", [])
                ops: list[BlockOp] = []
                for item in raw_ops:
                    pos = Vec3(int(item["x"]), int(item["y"]), int(item["z"]))
                    block_id = str(item["id"])
                    props = item.get("state") or {}
                    state = BlockState.of(block_id, **{str(k): str(v) for k, v in props.items()})
                    nbt = item.get("nbt")
                    ops.append(BlockOp(pos=pos, state=state, nbt=nbt))

                parent.sim.configure_failure(fail_positions=tuple(parent.fail_positions))
                try:
                    res = parent.sim.apply_phase_ops(ops, suppress_updates=suppress_updates)
                finally:
                    parent.sim.clear_failure()

                self._send_json(
                    200,
                    {
                        "appliedCount": res.applied_count,
                        "failedOps": [
                            {"x": pos.x, "y": pos.y, "z": pos.z, "error": err}
                            for pos, err in res.failed_ops
                        ],
                        "droppedItems": [
                            {"x": pos.x, "y": pos.y, "z": pos.z, "id": st.id}
                            for pos, st in res.dropped_items
                        ],
                    },
                )

        return ThreadingHTTPServer(("127.0.0.1", 0), Handler)


def test_fabric_adapter_rejects_non_loopback_urls_and_invalid_options() -> None:
    """非ループバック URL・不正スキーム・認証情報埋込 URL・不正予算を拒否する。"""
    for bad_url in (
        "http://192.168.1.10:9100",
        "http://10.0.0.1:9100",
        "http://example.com:9100",
        "http://0.0.0.0:9100",
        "ftp://127.0.0.1:9100",
        "http://user:pass@127.0.0.1:9100",
    ):
        with pytest.raises(ValueError):
            FabricBridgeAdapter(bad_url)

    # ループバック 3 形式は受理される
    for ok_url in (
        "http://127.0.0.1:9100",
        "http://localhost:9100",
        "http://[::1]:9100",
    ):
        adapter = FabricBridgeAdapter(ok_url, auth_token="secret-token-xyz")
        assert adapter.tick_budget_ms == DEFAULT_TICK_BUDGET_MS
        assert "secret-token-xyz" not in repr(adapter)

    with pytest.raises(ValueError):
        FabricBridgeAdapter("http://127.0.0.1:9100", tick_budget_ms=0)


@pytest.mark.parametrize("value", [None, False, "false", "true", 1, True])
@pytest.mark.parametrize("camel", [True, False])
def test_entity_capabilities_require_explicit_true(monkeypatch: pytest.MonkeyPatch, value: Any, camel: bool) -> None:
    adapter = FabricBridgeAdapter("http://localhost:9100")
    data = {}
    if value is not None:
        for op in ("read", "write"):
            key = f"supportsBlockEntity{op.title()}" if camel else f"supports_block_entity_{op}"
            data[key] = value
    monkeypatch.setattr(adapter, "_request_json", lambda *args: data)
    caps = adapter.get_capabilities()
    assert caps.supports_block_entity_read is (value is True)
    assert caps.supports_block_entity_write is (value is True)
    assert caps.can_safely_roundtrip_block_entities is (value is True)


def test_fabric_rejects_redirect_without_env_proxy(monkeypatch: pytest.MonkeyPatch) -> None:
    server = _MockFabricBridgeServer()
    server.redirect = True
    server.start()
    try:
        monkeypatch.setenv("http_proxy", "http://127.0.0.1:1")
        monkeypatch.setenv("no_proxy", "")
        adapter = FabricBridgeAdapter(server.base_url, auth_token="test-only")
        with pytest.raises(BridgeConnectionError, match="status=302"):
            adapter.get_capabilities()
        assert server.capabilities_requests == 1
        assert not server.region_queries
    finally:
        server.stop()


def test_fabric_adapter_auth_token_and_no_leak_in_errors() -> None:
    """Bearer トークン認証を検証し、失敗時エラー文へトークンを出力しない。"""
    secret = "wf-secret-token-987654"
    server = _MockFabricBridgeServer(required_token=secret)
    server.start()

    try:
        # トークンなし -> 401 BridgeConnectionError
        no_auth = FabricBridgeAdapter(server.base_url)
        with pytest.raises(BridgeConnectionError) as exc_no:
            no_auth.get_capabilities()
        assert "401" in str(exc_no.value)

        # 不正トークン -> 401 かつエラー文へトークンを漏洩しない
        bad_token = "wrong-secret-token-111"
        bad_auth = FabricBridgeAdapter(server.base_url, auth_token=bad_token)
        with pytest.raises(BridgeConnectionError) as exc_bad:
            bad_auth.get_capabilities()
        assert "401" in str(exc_bad.value)
        assert bad_token not in str(exc_bad.value)

        # 正しいトークン -> /v1/capabilities 成功
        adapter = FabricBridgeAdapter(server.base_url, auth_token=secret)
        assert isinstance(adapter, LiveWorldBridge)
        caps = adapter.get_capabilities()
        assert caps.adapter_name == "fabric-bridge"
        assert caps.mc_version == "26.4.1"
        assert caps.supports_block_entity_read is True
        assert caps.supports_block_entity_write is True
        assert caps.supports_suppress_updates is True
        assert caps.can_safely_roundtrip_block_entities is True
        assert server.capabilities_requests == 1
    finally:
        server.stop()


def test_fabric_adapter_three_phase_apply_full_nbt_and_safe_undo(tmp_path: Path) -> None:
    """FabricBridgeAdapter 経由の 3 相適用・完全 NBT 往復・安全 Undo・競合スキップを検証する。"""
    secret = "wf-live-token-abc"
    server = _MockFabricBridgeServer(required_token=secret)
    sim = server.sim

    # 初期ワールド: 床 + 壁 + 壁付松明 + 二段扉 + 壁上の砂 + NBT付きチェスト
    stone = BlockState.of("minecraft:stone")
    for x in range(4):
        sim.set_block_direct(Vec3(x, 0, 0), stone)
    sim.set_block_direct(Vec3(0, 1, 0), stone)
    sim.set_block_direct(Vec3(0, 2, 0), stone)
    sim.set_block_direct(Vec3(1, 1, 0), BlockState.of("minecraft:wall_torch", facing="east"))
    sim.set_block_direct(
        Vec3(2, 1, 0),
        BlockState.of("minecraft:oak_door", facing="north", half="lower"),
    )
    sim.set_block_direct(
        Vec3(2, 2, 0),
        BlockState.of("minecraft:oak_door", facing="north", half="upper"),
    )
    sim.set_block_direct(Vec3(0, 3, 0), BlockState.of("minecraft:sand"))
    chest_pos = Vec3(3, 1, 0)
    chest_state = BlockState.of("minecraft:chest", facing="south")
    orig_nbt = {"Items": [{"id": "minecraft:diamond", "Count": 7}]}
    sim.set_block_direct(chest_pos, chest_state, nbt=orig_nbt)

    server.start()
    try:
        adapter = FabricBridgeAdapter(
            server.base_url,
            auth_token=secret,
            tick_budget_ms=15,
            max_batch_ops=4,
        )
        journal = UndoJournal(tmp_path / "fabric_undo.sqlite")
        mgr = LiveSessionManager(adapter, journal, build_id="fabric-e2e")

        # ターゲット: 壁・床の置換 + チェスト NBT 更新（松明・扉は維持、砂は範囲外連鎖）
        target = BlockVolume()
        target.set(Vec3(0, 0, 0), stone)
        target.set(Vec3(1, 0, 0), stone)
        target.set(Vec3(2, 0, 0), BlockState.of("minecraft:cobblestone"))
        target.set(Vec3(3, 0, 0), stone)
        target.set(Vec3(0, 1, 0), BlockState.of("minecraft:oak_planks"))
        target.set(Vec3(0, 2, 0), BlockState.of("minecraft:oak_planks"))
        target.set(Vec3(1, 1, 0), BlockState.of("minecraft:wall_torch", facing="east"))
        target.set(Vec3(2, 1, 0), BlockState.of("minecraft:oak_door", facing="north", half="lower"))
        target.set(Vec3(2, 2, 0), BlockState.of("minecraft:oak_door", facing="north", half="upper"))
        target.set(chest_pos, chest_state)
        new_nbt = {"Items": [{"id": "minecraft:emerald", "Count": 12}]}

        apply_res = mgr.apply_volume(target, target_nbt={chest_pos: new_nbt})
        assert apply_res.status == "applied"
        assert apply_res.partial_failures == ()
        assert sim.dropped_items == []
        assert sim.fallen_blocks == []
        assert sim.get_block(Vec3(0, 1, 0)) == BlockState.of("minecraft:oak_planks")
        assert sim.get_block(Vec3(1, 1, 0)) == BlockState.of("minecraft:wall_torch", facing="east")
        assert sim.get_block(Vec3(0, 3, 0)) == BlockState.of("minecraft:sand")
        assert sim.get_nbt(chest_pos) == new_nbt

        # /v1/apply 契約パラメータの確認
        assert len(server.apply_payloads) >= 1
        assert all(p["tickBudgetMs"] == 15 for p in server.apply_payloads)
        assert all(p["suppressUpdates"] is True for p in server.apply_payloads)
        assert all(p["spawnDrops"] is False for p in server.apply_payloads)

        # 通常 Undo: ブロックとチェスト NBT が完全復元され、脱落・落下ゼロ
        undo_res = mgr.undo(apply_res.tx_id)
        assert undo_res.status == "undone"
        assert undo_res.conflict_cells == ()
        assert sim.dropped_items == []
        assert sim.fallen_blocks == []
        assert sim.get_block(Vec3(0, 1, 0)) == stone
        assert sim.get_nbt(chest_pos) == orig_nbt

        # 再適用 -> プレイヤーが手修正 -> 競合スキップ Undo
        apply_res_2 = mgr.apply_volume(target, target_nbt={chest_pos: new_nbt})
        assert apply_res_2.status == "applied"
        player_chest_nbt = {"Items": [{"id": "minecraft:netherite_ingot", "Count": 1}]}
        sim.set_block_direct(chest_pos, chest_state, nbt=player_chest_nbt)

        partial_undo = mgr.undo(apply_res_2.tx_id)
        assert partial_undo.status == "partial_undo"
        assert chest_pos in partial_undo.conflict_cells
        assert sim.get_nbt(chest_pos) == player_chest_nbt
        assert sim.get_block(Vec3(0, 1, 0)) == stone

        # force_overwrite_conflicts=True で強制復元
        forced = mgr.undo(apply_res_2.tx_id, force_overwrite_conflicts=True)
        assert forced.status == "undone"
        assert sim.get_nbt(chest_pos) == orig_nbt
        journal.close()
    finally:
        server.stop()


def test_fabric_adapter_partial_failure_and_disconnected_server() -> None:
    """部分失敗の座標集約と切断済みサーバーへの接続失敗処理を検証する。"""
    secret = "wf-disconnect-token-777"
    server = _MockFabricBridgeServer(required_token=secret)
    fail_pos = Vec3(1, 1, 0)
    server.fail_positions.add(fail_pos)
    server.start()

    try:
        adapter = FabricBridgeAdapter(server.base_url, auth_token=secret, timeout_seconds=2.0)
        res = adapter.apply_phase_ops(
            [
                BlockOp(pos=Vec3(0, 1, 0), state=BlockState.of("minecraft:stone")),
                BlockOp(pos=fail_pos, state=BlockState.of("minecraft:stone")),
            ]
        )
        assert res.ok is False
        assert res.applied_count == 1
        assert len(res.failed_ops) == 1
        assert res.failed_ops[0][0] == fail_pos
    finally:
        server.stop()

    dead = FabricBridgeAdapter(server.base_url, auth_token=secret, timeout_seconds=1.0)
    with pytest.raises(BridgeConnectionError) as exc_info:
        dead.read_region(AABB(Vec3(0, 0, 0), Vec3(0, 0, 0)))
    assert secret not in str(exc_info.value)

    with pytest.raises(BridgeConnectionError) as error:
        dead.apply_phase_ops([BlockOp(pos=fail_pos, state=BlockState.of("minecraft:stone"))])
    assert secret not in str(error.value)


def test_uncertain_apply_stops_following_batches(monkeypatch) -> None:
    adapter = FabricBridgeAdapter(max_batch_ops=1)
    calls = []

    def timeout(*args, **kwargs):
        calls.append(args)
        raise TimeoutError()

    monkeypatch.setattr(adapter._opener, "open", timeout)
    op = BlockOp(pos=Vec3(0, 1, 0), state=BlockState.of("minecraft:stone"))
    with pytest.raises(BridgeConnectionError):
        adapter.apply_phase_ops([op, op])
    assert len(calls) == 1


def test_benchmark_smoke_1k_and_10k_cells() -> None:
    """benchmark.py の 10^3 / 10^4 セルスモーク検証およびシード再現性を確認する。"""
    scene_a = generate_mixed_scene(1_000, seed=42)
    scene_b = generate_mixed_scene(1_000, seed=42)
    assert scene_a.actual_cells == 1_000
    assert scene_a.rigid_count == scene_b.rigid_count
    assert scene_a.gravity_count == scene_b.gravity_count
    assert scene_a.dependent_count == scene_b.dependent_count
    assert scene_a.conflict_positions == scene_b.conflict_positions
    assert scene_a.rigid_count > 0
    assert scene_a.gravity_count > 0
    assert scene_a.dependent_count > 0
    assert scene_a.block_entity_count > 0

    results = run_benchmark_suite((1_000, 10_000), seed=42)
    assert len(results) == 2
    assert [r.actual_cells for r in results] == [1_000, 10_000]
    for r in results:
        for stage in (r.plan_diff, r.apply_volume, r.undo_clean, r.undo_conflict):
            assert stage.elapsed_sec > 0
            assert stage.cells_per_sec > 0
            assert stage.peak_tracemalloc_mib > 0
            assert stage.rss_mib > 0
            assert stage.peak_rss_mib >= stage.rss_mib

    md = format_markdown_table(results)
    assert "| 1,000 |" in md
    assert "| 10,000 |" in md
    assert "`plan_three_phase_diff`" in md
    assert "`undo_conflict_skip`" in md
