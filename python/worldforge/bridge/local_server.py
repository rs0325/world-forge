"""ローカル公式バニラ Minecraft 26.4.1 専用サーバー（Mod ゼロ）ライフサイクル管理。

キャッシュ済み公式 ``server-26.4.1.jar`` と JDK 25 を用いて ``127.0.0.1``・
``online-mode=false`` の一時ローカルサーバーを起動・OP 権限付与・正常停止し、
終了後に Java プロセスが一切残留しないことを保証する。
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import tempfile
import threading
import time
from pathlib import Path

from worldforge.blockdata.jars import cache_dir
from worldforge.blockdata.physical import find_jdk25_tools
from worldforge.bridge.mc_protocol_26_4_1 import (
    MC_VERSION,
    offline_uuid_v3,
    validate_loopback_host,
)
from worldforge.bridge.vanilla_bridge import DEFAULT_BOT_USERNAME
from worldforge.model.errors import WorldForgeError

_DEFAULT_FLAT_GENERATOR = json.dumps(
    {
        "layers": [
            {"block": "minecraft:bedrock", "height": 1},
            {"block": "minecraft:stone", "height": 3},
            {"block": "minecraft:dirt", "height": 2},
            {"block": "minecraft:grass_block", "height": 1},
        ],
        "biome": "minecraft:plains",
    },
    separators=(",", ":"),
)


def _find_free_loopback_port(host: str = "127.0.0.1") -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind((host, 0))
        return int(s.getsockname()[1])


def default_server_jar_path(version: str = MC_VERSION) -> Path:
    """OS キャッシュ領域の公式 ``server-<version>.jar`` パスを返す。"""
    return cache_dir() / f"server-{version}.jar"


class LocalVanillaServer:
    """ローカル公式バニラ ``server-26.4.1.jar``（127.0.0.1・online-mode=false・Mod ゼロ）ランナー。"""

    def __init__(
        self,
        *,
        server_jar: str | Path | None = None,
        work_dir: str | Path | None = None,
        java_home: str | Path | None = None,
        host: str = "127.0.0.1",
        port: int = 0,
        op_usernames: tuple[str, ...] = (DEFAULT_BOT_USERNAME,),
        view_distance: int = 10,
        simulation_distance: int = 10,
        level_type: str = "minecraft:flat",
        generator_settings: str | None = _DEFAULT_FLAT_GENERATOR,
        min_heap_mb: int = 512,
        max_heap_mb: int = 1536,
        startup_timeout: float = 120.0,
    ) -> None:
        self.host = validate_loopback_host(host)
        self._requested_port = int(port)
        self.port: int = self._requested_port
        self.server_jar = Path(server_jar) if server_jar is not None else default_server_jar_path()
        self.java_home = Path(java_home) if java_home is not None else None
        self.op_usernames = tuple(op_usernames)
        self.view_distance = max(2, min(32, int(view_distance)))
        self.simulation_distance = max(2, min(32, int(simulation_distance)))
        self.level_type = level_type
        self.generator_settings = generator_settings
        self.min_heap_mb = int(min_heap_mb)
        self.max_heap_mb = int(max_heap_mb)
        self.startup_timeout = float(startup_timeout)

        self._temp_dir: tempfile.TemporaryDirectory[str] | None = None
        if work_dir is not None:
            self.work_dir = Path(work_dir)
        else:
            self._temp_dir = tempfile.TemporaryDirectory(prefix="wf_vanilla_srv_")
            self.work_dir = Path(self._temp_dir.name)

        self._proc: subprocess.Popen[str] | None = None
        self._stdout_thread: threading.Thread | None = None
        self._ready_event = threading.Event()
        self._log_lock = threading.Lock()
        self._logs: list[str] = []

    @property
    def pid(self) -> int | None:
        return self._proc.pid if self._proc is not None else None

    @property
    def is_running(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def recent_logs(self, limit: int = 80) -> str:
        with self._log_lock:
            return "\n".join(self._logs[-limit:])

    def _write_server_files(self) -> None:
        self.work_dir.mkdir(parents=True, exist_ok=True)
        (self.work_dir / "eula.txt").write_text("eula=true\n", encoding="utf-8")

        escaped_level_type = self.level_type.replace(":", "\\:")
        props_lines = [
            f"server-ip={self.host}",
            f"server-port={self.port}",
            "online-mode=false",
            "enforce-secure-profile=false",
            "spawn-protection=0",
            "enable-command-block=true",
            "op-permission-level=4",
            "function-permission-level=4",
            f"view-distance={self.view_distance}",
            f"simulation-distance={self.simulation_distance}",
            "max-players=8",
            "pvp=false",
            "allow-flight=true",
            "difficulty=peaceful",
            "gamemode=creative",
            "generate-structures=false",
            "pause-when-empty-seconds=0",
            f"level-type={escaped_level_type}",
        ]
        if self.generator_settings is not None:
            escaped_gen = self.generator_settings.replace(":", "\\:")
            props_lines.append(f"generator-settings={escaped_gen}")

        (self.work_dir / "server.properties").write_text(
            "\n".join(props_lines) + "\n",
            encoding="utf-8",
        )

        # 接続直後から Level 4 OP 権限を有効にするため ops.json を事前生成
        ops_entries = [
            {
                "uuid": str(offline_uuid_v3(name)),
                "name": name,
                "level": 4,
                "bypassesPlayerLimit": True,
            }
            for name in self.op_usernames
        ]
        (self.work_dir / "ops.json").write_text(
            json.dumps(ops_entries, indent=2) + "\n",
            encoding="utf-8",
        )

    def _read_stdout_loop(self) -> None:
        proc = self._proc
        if proc is None or proc.stdout is None:
            return
        for raw_line in proc.stdout:
            line = raw_line.rstrip("\r\n")
            with self._log_lock:
                self._logs.append(line)
                if len(self._logs) > 2000:
                    del self._logs[:1000]
            if "Done (" in line and "For help, type" in line:
                self._ready_event.set()

    def start(self) -> None:
        """ローカル公式バニラサーバーを起動し、``Done (...)`` 準備完了まで待機する。"""
        if self.is_running:
            return
        if not self.server_jar.is_file():
            raise FileNotFoundError(
                f"公式バニラ server JAR が見つかりません: {self.server_jar}"
            )
        _, java_exe = find_jdk25_tools(self.java_home)
        self.port = self._requested_port or _find_free_loopback_port(self.host)
        self._ready_event.clear()
        self._write_server_files()

        cmd = [
            str(java_exe),
            f"-Xms{self.min_heap_mb}M",
            f"-Xmx{self.max_heap_mb}M",
            "-jar",
            str(self.server_jar.resolve()),
            "--nogui",
        ]
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
        self._proc = subprocess.Popen(
            cmd,
            cwd=str(self.work_dir),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=creationflags,
        )
        self._stdout_thread = threading.Thread(
            target=self._read_stdout_loop,
            name=f"wf-vanilla-srv-{self.port}",
            daemon=True,
        )
        self._stdout_thread.start()

        deadline = time.monotonic() + self.startup_timeout
        while not self._ready_event.is_set():
            rc = self._proc.poll()
            if rc is not None:
                logs = self.recent_logs()
                self.stop()
                raise WorldForgeError(
                    f"公式バニラサーバーが起動途中で終了しました (exit={rc}):\n{logs}"
                )
            rem = deadline - time.monotonic()
            if rem <= 0:
                logs = self.recent_logs()
                self.stop()
                raise WorldForgeError(
                    f"公式バニラサーバー起動が {self.startup_timeout:.0f}s でタイムアウトしました:\n{logs}"
                )
            self._ready_event.wait(timeout=min(rem, 0.25))

        # 実験環境安定化のため昼夜・天候・Mob スポーン・ランダムティックを抑止し、OP を念押し設定
        for name in self.op_usernames:
            self.send_console_command(f"op {name}")
        self.send_console_command("gamerule advance_time false")
        self.send_console_command("gamerule advance_weather false")
        self.send_console_command("gamerule spawn_mobs false")
        self.send_console_command("gamerule random_tick_speed 0")

    def send_console_command(self, command: str) -> None:
        proc = self._proc
        if proc is None or proc.poll() is not None or proc.stdin is None:
            raise WorldForgeError("公式バニラサーバーは起動していません")
        proc.stdin.write(command.strip() + "\n")
        proc.stdin.flush()

    def stop(self, *, timeout: float = 15.0) -> None:
        """サーバーを正常停止し、残留 Java プロセスをゼロにする。"""
        proc = self._proc
        self._proc = None
        if proc is not None:
            if proc.poll() is None:
                try:
                    if proc.stdin is not None and not proc.stdin.closed:
                        proc.stdin.write("stop\n")
                        proc.stdin.flush()
                        proc.stdin.close()
                except OSError:
                    pass
                try:
                    proc.wait(timeout=timeout)
                except subprocess.TimeoutExpired:
                    proc.terminate()
                    try:
                        proc.wait(timeout=5.0)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait(timeout=5.0)
            if proc.stdout is not None:
                try:
                    proc.stdout.close()
                except OSError:
                    pass

        thread = self._stdout_thread
        self._stdout_thread = None
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=3.0)

        if self._temp_dir is not None:
            try:
                self._temp_dir.cleanup()
            except OSError:
                pass
            self._temp_dir = None

    def __enter__(self) -> LocalVanillaServer:
        self.start()
        return self

    def __exit__(self, *_: object) -> None:
        self.stop()
