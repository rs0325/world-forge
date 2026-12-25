"""Ported/Adapted from mc-blueprint-blockdata/src/mcblockdata/jars.py (MIT License).

Mojang 公式 client / server JAR のローカルキャッシュ取得・SHA-1 照合・エントリ読取。
基準バージョンは WorldForge 既定（26.4.1）。リポジトリ内へ JAR や生アセットを同梱しない。
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import tempfile
import urllib.request
from pathlib import Path
from typing import Any
from zipfile import ZipFile

from worldforge.storage._export_utils import DEFAULT_MINECRAFT_VERSION

VERSION_MANIFEST_URL = "https://piston-meta.mojang.com/mc/game/version_manifest_v2.json"


def cache_dir() -> Path:
    """OS 標準の WorldForge JAR キャッシュディレクトリを返す。"""
    local_app_data = os.environ.get("LOCALAPPDATA")
    if os.name == "nt" and local_app_data:
        return Path(local_app_data) / "worldforge" / "cache" / "jars"
    return Path.home() / ".cache" / "worldforge" / "jars"


def download_server_jar(
    version: str = DEFAULT_MINECRAFT_VERSION,
    dest_dir: Path | None = None,
) -> Path:
    """Mojang 公式 manifest から server JAR を取得し、SHA-1 照合してキャッシュする。"""
    return _download_jar(version, "server", dest_dir)


def download_client_jar(
    version: str = DEFAULT_MINECRAFT_VERSION,
    dest_dir: Path | None = None,
) -> Path:
    """Mojang 公式 manifest から client JAR を取得し、SHA-1 照合してキャッシュする。"""
    return _download_jar(version, "client", dest_dir)


def _download_jar(version: str, side: str, dest_dir: Path | None = None) -> Path:
    """Mojang 公式 manifest から指定側の JAR を取得し、SHA-1 照合してキャッシュする。"""
    dest_dir = dest_dir or cache_dir()
    dest_dir.mkdir(parents=True, exist_ok=True)
    jar_path = dest_dir / f"{side}-{version}.jar"
    manifest = _fetch_json(VERSION_MANIFEST_URL)
    entry = next((item for item in manifest["versions"] if item["id"] == version), None)
    if entry is None:
        raise ValueError(f"Mojang version manifest に版 {version!r} がありません")
    download = _fetch_json(entry["url"])["downloads"][side]
    expected = download["sha1"]
    if jar_path.is_file() and _sha1(jar_path) == expected:
        return jar_path

    with tempfile.NamedTemporaryFile(dir=dest_dir, prefix=f"{jar_path.name}.", delete=False) as f:
        temporary = Path(f.name)
    try:
        urllib.request.urlretrieve(download["url"], temporary)
        if _sha1(temporary) != expected:
            raise ValueError(f"取得した {side} JAR の SHA-1 が一致しません: {version}")
        try:
            temporary.replace(jar_path)
        except PermissionError:
            # Windows では同時 replace が拒否される。先行取得の検証済み JAR のみ再利用する。
            if not jar_path.is_file() or _sha1(jar_path) != expected:
                raise
    finally:
        temporary.unlink(missing_ok=True)
    return jar_path


def _fetch_json(url: str) -> dict[str, Any]:
    with urllib.request.urlopen(url) as response:
        return json.load(response)


def _sha1(path: Path) -> str:
    digest = hashlib.sha1()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_server_entries(server_jar: Path, prefix: str) -> dict[str, bytes]:
    """Bundler 形式を含む server JAR から指定 prefix のエントリを読む。"""
    with ZipFile(server_jar) as outer:
        nested_name = next(
            (
                name
                for name in outer.namelist()
                if name.startswith("META-INF/versions/") and name.endswith(".jar")
            ),
            None,
        )
        if nested_name is None:
            return {name: outer.read(name) for name in outer.namelist() if name.startswith(prefix)}
        with ZipFile(io.BytesIO(outer.read(nested_name))) as inner:
            return {name: inner.read(name) for name in inner.namelist() if name.startswith(prefix)}


def read_client_entries(client_jar: Path, prefix: str) -> dict[str, bytes]:
    """client JAR から指定 prefix のエントリを読む。"""
    with ZipFile(client_jar) as jar:
        return {name: jar.read(name) for name in jar.namelist() if name.startswith(prefix)}
