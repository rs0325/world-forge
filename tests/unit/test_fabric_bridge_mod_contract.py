"""WF-24 契約テスト: tools/fabric-bridge の構成・バージョン整合・Java ソース契約・実 Java 往復検証。"""

from __future__ import annotations

import importlib.util
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from worldforge.bridge import (
    BlockOp,
    BridgeConnectionError,
    FabricBridgeAdapter,
    LiveSessionManager,
    UndoJournal,
)
from worldforge.model.block import BlockState
from worldforge.model.vec import AABB, Vec3
from worldforge.storage.volume import BlockVolume

REPO_ROOT = Path(__file__).resolve().parents[2]
FABRIC_BRIDGE_DIR = REPO_ROOT / "tools" / "fabric-bridge"
JAVA_MAIN_DIR = FABRIC_BRIDGE_DIR / "src" / "main" / "java" / "worldforge" / "fabricbridge"


def _parse_gradle_properties(path: Path) -> dict[str, str]:
    props: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, value = stripped.split("=", 1)
        props[key.strip()] = value.strip()
    return props


def test_fabric_bridge_metadata_and_versions_match_mc_26_4_1() -> None:
    """gradle.properties と fabric.mod.json が MC 26.4.1 / DataVersion 5141 一次情報と一致する。"""
    props = _parse_gradle_properties(FABRIC_BRIDGE_DIR / "gradle.properties")
    assert props["minecraft_version"] == "26.4.1"
    assert props["data_version"] == "5141"
    assert props["loader_version"] == "0.20.1"
    assert props["fabric_api_version"] == "0.170.1+26.4.1"
    assert props["loom_version"] == "1.20.2"

    mod_json_path = FABRIC_BRIDGE_DIR / "src" / "main" / "resources" / "fabric.mod.json"
    mod_meta = json.loads(mod_json_path.read_text(encoding="utf-8"))
    assert mod_meta["id"] == "worldforge-fabric-bridge"
    assert mod_meta["entrypoints"]["main"] == ["worldforge.fabricbridge.WorldForgeBridgeMod"]
    assert mod_meta["depends"]["minecraft"] == "~26.4.1"
    assert mod_meta["depends"]["fabricloader"] == ">=0.20.1"
    assert mod_meta["depends"]["java"] == ">=25"


def test_fabric_bridge_has_no_tracked_or_source_jar_files() -> None:
    """tools/fabric-bridge 配下（build/ .gradle/ を除く）に .jar が配置されていないこと。"""
    ignored_dirs = {"build", ".gradle", "run", "out"}
    found_jars: list[Path] = []
    for path in FABRIC_BRIDGE_DIR.rglob("*.jar"):
        rel_parts = set(path.relative_to(FABRIC_BRIDGE_DIR).parts)
        if rel_parts & ignored_dirs:
            continue
        found_jars.append(path)
    assert found_jars == [], f"Git 管理対象領域に JAR が見つかりました: {found_jars}"

    gitignore_text = (FABRIC_BRIDGE_DIR / ".gitignore").read_text(encoding="utf-8")
    assert "*.jar" in gitignore_text
    assert "build/" in gitignore_text
    assert ".gradle/" in gitignore_text


def test_fabric_bridge_java_source_contract_invariants() -> None:
    """BridgeConfig / BridgeHttpServer / TickBudgetedApplyQueue / MinecraftServerBackend の契約整合。"""
    config_src = (JAVA_MAIN_DIR / "BridgeConfig.java").read_text(encoding="utf-8")
    assert '"127.0.0.1"' in config_src
    assert "WORLDFORGE_BRIDGE_PORT" in config_src
    assert "WORLDFORGE_BRIDGE_TOKEN" in config_src
    assert "WORLDFORGE_BRIDGE_MAX_TICK_BUDGET_MS" in config_src
    assert "SecureRandom" in config_src
    assert "[REDACTED]" in config_src

    server_src = (JAVA_MAIN_DIR / "BridgeHttpServer.java").read_text(encoding="utf-8")
    assert "com.sun.net.httpserver.HttpServer" in server_src
    assert "MessageDigest.isEqual" in server_src
    assert '"/v1/capabilities"' in server_src
    assert '"/v1/region"' in server_src
    assert '"/v1/apply"' in server_src
    assert '"ops"' in server_src and '"operations"' in server_src
    assert '"supportsBlockEntityRead"' in server_src
    assert '"supportsBlockEntityWrite"' in server_src
    assert '"dataVersion"' in server_src

    queue_src = (JAVA_MAIN_DIR / "TickBudgetedApplyQueue.java").read_text(encoding="utf-8")
    assert "drainTick" in queue_src
    assert "maxTickBudgetMs" in queue_src

    mc_backend_src = (JAVA_MAIN_DIR / "MinecraftServerBackend.java").read_text(encoding="utf-8")
    assert "saveWithFullMetadata" in mc_backend_src
    assert "loadWithComponents" in mc_backend_src
    assert "UPDATE_SUPPRESS_DROPS" in mc_backend_src
    assert "UPDATE_KNOWN_SHAPE" in mc_backend_src

    mod_src = (JAVA_MAIN_DIR / "WorldForgeBridgeMod.java").read_text(encoding="utf-8")
    assert "ServerLifecycleEvents.SERVER_STARTED" in mod_src
    assert "ServerLifecycleEvents.SERVER_STOPPING" in mod_src
    assert "ServerTickEvents.END_SERVER_TICK" in mod_src


def test_build_py_uses_os_cache_directory_outside_repo() -> None:
    """build.py の既定 Gradle キャッシュがリポジトリ外の OS 標準キャッシュ領域を指すこと。"""
    build_py = FABRIC_BRIDGE_DIR / "build.py"
    spec = importlib.util.spec_from_file_location("worldforge_fabric_bridge_build", build_py)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    cache_dir = Path(mod.default_gradle_cache_dir()).resolve()
    assert not cache_dir.is_relative_to(REPO_ROOT.resolve())
    assert cache_dir.name == "gradle"


def test_live_java_bridge_http_roundtrip_with_fabric_adapter(tmp_path: Path) -> None:
    """実 Java BridgeHttpServer に対して FabricBridgeAdapter + LiveSessionManager の HTTP 往復 E2E を行う。

    通常 CI では高速オフライン実行のためスキップし、
    WORLDFORGE_RUN_JAVA_BRIDGE_E2E=1 かつ WORLDFORGE_BRIDGE_TEST_CLASSPATH 指定時に実行する。
    """
    if os.environ.get("WORLDFORGE_RUN_JAVA_BRIDGE_E2E") != "1":
        pytest.skip("WORLDFORGE_RUN_JAVA_BRIDGE_E2E=1 が未設定のためオフラインスキップ")

    classpath = os.environ.get("WORLDFORGE_BRIDGE_TEST_CLASSPATH", "").strip()
    if not classpath:
        pytest.fail("WORLDFORGE_BRIDGE_TEST_CLASSPATH が設定されていません")

    java_home = os.environ.get("JAVA_HOME", "").strip()
    java_exe = (
        str(Path(java_home) / "bin" / ("java.exe" if os.name == "nt" else "java"))
        if java_home
        else "java"
    )
    token = "wf-cross-lang-e2e-token-2641"
    env = os.environ.copy()
    env["WORLDFORGE_BRIDGE_PORT"] = "0"
    env["WORLDFORGE_BRIDGE_TOKEN"] = token
    env["WORLDFORGE_BRIDGE_MAX_TICK_BUDGET_MS"] = "15"

    proc = subprocess.Popen(
        [java_exe, "-cp", classpath, "worldforge.fabricbridge.BridgeTestServerMain"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        env=env,
    )
    try:
        assert proc.stdout is not None
        ready_line = proc.stdout.readline().strip()
        match = re.fullmatch(r"READY port=(\d+)", ready_line)
        if not match:
            stderr_out = proc.stderr.read() if proc.stderr else ""
            pytest.fail(f"Java BridgeTestServerMain 起動失敗: stdout={ready_line!r} stderr={stderr_out!r}")
        port = int(match.group(1))
        base_url = f"http://127.0.0.1:{port}"

        # 認証拒否 (401)
        bad_adapter = FabricBridgeAdapter(base_url, auth_token="wrong-token")
        with pytest.raises(BridgeConnectionError, match="401"):
            bad_adapter.get_capabilities()

        adapter = FabricBridgeAdapter(base_url, auth_token=token, tick_budget_ms=15)

        # 1. get_capabilities
        caps = adapter.get_capabilities()
        assert caps.adapter_name == "fabric-bridge"
        assert caps.mc_version == "26.4.1"
        assert "dataVersion=5141" in caps.notes
        assert caps.supports_block_entity_read is True
        assert caps.supports_block_entity_write is True
        assert caps.supports_suppress_updates is True
        assert caps.supports_chunk_batch is True
        assert caps.can_safely_roundtrip_block_entities is True

        # 初期ワールド投入（床 + 壁 + 既存チェスト NBT）
        stone = BlockState.of("minecraft:stone")
        chest_pos = Vec3(3, 1, 0)
        chest_state = BlockState.of("minecraft:chest", facing="south")
        orig_nbt = {"Items": [{"id": "minecraft:diamond", "Count": 7}]}
        seed_ops = [
            BlockOp(Vec3(0, 0, 0), stone),
            BlockOp(Vec3(1, 0, 0), stone),
            BlockOp(Vec3(2, 0, 0), stone),
            BlockOp(Vec3(3, 0, 0), stone),
            BlockOp(Vec3(0, 1, 0), stone),
            BlockOp(chest_pos, chest_state, nbt=orig_nbt),
        ]
        seed_res = adapter.apply_phase_ops(seed_ops)
        assert seed_res.ok and seed_res.applied_count == len(seed_ops)

        # 2. LiveSessionManager.apply_volume (3相差分 + チェスト NBT 更新)
        journal = UndoJournal(tmp_path / "java_e2e_undo.sqlite")
        try:
            mgr = LiveSessionManager(adapter, journal, build_id="java-e2e")
            target = BlockVolume()
            target.set(Vec3(0, 0, 0), stone)
            target.set(Vec3(1, 0, 0), stone)
            target.set(Vec3(2, 0, 0), BlockState.of("minecraft:cobblestone"))
            target.set(Vec3(3, 0, 0), stone)
            target.set(Vec3(0, 1, 0), BlockState.of("minecraft:oak_planks"))
            target.set(Vec3(1, 1, 0), BlockState.of("minecraft:wall_torch", facing="east"))
            target.set(Vec3(2, 1, 0), BlockState.of("minecraft:oak_door", facing="north", half="lower"))
            target.set(Vec3(2, 2, 0), BlockState.of("minecraft:oak_door", facing="north", half="upper"))
            target.set(chest_pos, chest_state)
            new_nbt = {"Items": [{"id": "minecraft:emerald", "Count": 12}]}

            apply_res = mgr.apply_volume(target, target_nbt={chest_pos: new_nbt})
            assert apply_res.status == "applied"
            assert apply_res.partial_failures == ()

            # 3. read_region でブロック状態 + 完全チェスト NBT を検証
            snap = adapter.read_region(AABB(Vec3(0, 0, 0), Vec3(3, 2, 0)))
            assert snap.state_at(Vec3(0, 1, 0)) == BlockState.of("minecraft:oak_planks")
            assert snap.state_at(Vec3(1, 1, 0)) == BlockState.of("minecraft:wall_torch", facing="east")
            assert snap.state_at(Vec3(2, 2, 0)) == BlockState.of(
                "minecraft:oak_door", facing="north", half="upper"
            )
            assert snap.nbt_at(chest_pos) == new_nbt

            # 4. 通常 Undo -> 完全復元
            undo_res = mgr.undo(apply_res.tx_id)
            assert undo_res.status == "undone"
            assert undo_res.conflict_cells == ()
            after_undo = adapter.read_region(AABB(Vec3(0, 0, 0), Vec3(3, 2, 0)))
            assert after_undo.state_at(Vec3(0, 1, 0)) == stone
            assert after_undo.nbt_at(chest_pos) == orig_nbt

            # 5. 再適用 -> プレイヤー手修正模擬 -> 競合スキップ Undo
            apply_res_2 = mgr.apply_volume(target, target_nbt={chest_pos: new_nbt})
            assert apply_res_2.status == "applied"
            player_nbt = {"Items": [{"id": "minecraft:netherite_ingot", "Count": 1}]}
            manual_edit = adapter.apply_phase_ops([BlockOp(chest_pos, chest_state, nbt=player_nbt)])
            assert manual_edit.ok

            partial_undo = mgr.undo(apply_res_2.tx_id)
            assert partial_undo.status == "partial_undo"
            assert chest_pos in partial_undo.conflict_cells
            after_partial = adapter.read_region(AABB(Vec3(0, 0, 0), Vec3(3, 2, 0)))
            assert after_partial.nbt_at(chest_pos) == player_nbt
            assert after_partial.state_at(Vec3(0, 1, 0)) == stone

            # 6. force_overwrite_conflicts=True で強制復元
            forced = mgr.undo(apply_res_2.tx_id, force_overwrite_conflicts=True)
            assert forced.status == "undone"
            after_forced = adapter.read_region(AABB(Vec3(0, 0, 0), Vec3(3, 2, 0)))
            assert after_forced.nbt_at(chest_pos) == orig_nbt
        finally:
            journal.close()
    finally:
        if proc.stdin:
            proc.stdin.close()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.terminate()
            proc.wait(timeout=5)
