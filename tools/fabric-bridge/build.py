"""tools/fabric-bridge 向け Gradle OS キャッシュブートストラップ＆ビルド CLI。

リポジトリ配下に gradle-wrapper.jar 等の .jar を一切配置せず、
OS 標準キャッシュ領域（Windows: %LOCALAPPDATA%\\worldforge\\cache\\gradle\\）へ
Gradle 配布物を取得・展開し、JDK 25 で compileJava / test / build 等を実行する。
"""

from __future__ import annotations

import argparse
import os
import platform
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

DEFAULT_GRADLE_VERSION = "9.9.4"
GRADLE_DIST_URL_TEMPLATE = "https://services.gradle.org/distributions/gradle-{version}-bin.zip"
PROJECT_DIR = Path(__file__).resolve().parent


def default_gradle_cache_dir() -> Path:
    """OS 標準キャッシュ領域配下の Gradle キャッシュディレクトリを返す。"""
    if os.name == "nt":
        base = os.environ.get("LOCALAPPDATA")
        if base:
            return Path(base) / "worldforge" / "cache" / "gradle"
        return Path.home() / "AppData" / "Local" / "worldforge" / "cache" / "gradle"
    xdg = os.environ.get("XDG_CACHE_HOME")
    if xdg:
        return Path(xdg) / "worldforge" / "gradle"
    return Path.home() / ".cache" / "worldforge" / "gradle"


def _gradle_executable_name() -> str:
    return "gradle.bat" if os.name == "nt" else "gradle"


def _find_jdk25_home(explicit: Path | None = None) -> Path:
    """JDK 25 の JAVA_HOME を解決する。"""
    candidates: list[Path] = []
    if explicit is not None:
        candidates.append(explicit)
    env_java_home = os.environ.get("JAVA_HOME")
    if env_java_home:
        candidates.append(Path(env_java_home))

    if os.name == "nt":
        program_files = Path(os.environ.get("ProgramFiles", r"C:\Program Files"))
        for vendor in ("Eclipse Adoptium", "Java", "Microsoft", "Zulu"):
            vendor_dir = program_files / vendor
            if vendor_dir.is_dir():
                for child in sorted(vendor_dir.glob("jdk-25*"), reverse=True):
                    candidates.append(child)
    else:
        for root in (Path("/usr/lib/jvm"), Path("/Library/Java/JavaVirtualMachines")):
            if root.is_dir():
                for child in sorted(root.glob("*25*"), reverse=True):
                    home = child / "Contents" / "Home" if (child / "Contents" / "Home").is_dir() else child
                    candidates.append(home)

    java_exe = "java.exe" if os.name == "nt" else "java"
    for candidate in candidates:
        exe = candidate / "bin" / java_exe
        if exe.is_file():
            return candidate

    raise FileNotFoundError(
        "JDK 25 が見つかりません。--java-home または環境変数 JAVA_HOME に JDK 25 を指定してください。"
    )


def ensure_gradle(
    *,
    gradle_version: str = DEFAULT_GRADLE_VERSION,
    cache_dir: Path | None = None,
) -> Path:
    """指定バージョンの Gradle を OS キャッシュ領域へ準備し、実行ファイルパスを返す。"""
    root = (cache_dir or default_gradle_cache_dir()).resolve()
    root.mkdir(parents=True, exist_ok=True)

    dist_dir = root / f"gradle-{gradle_version}"
    exe = dist_dir / "bin" / _gradle_executable_name()
    if exe.is_file():
        return exe

    zip_path = root / f"gradle-{gradle_version}-bin.zip"
    if not zip_path.is_file():
        url = GRADLE_DIST_URL_TEMPLATE.format(version=gradle_version)
        tmp_zip = root / f"gradle-{gradle_version}-bin.zip.part"
        print(f"[fabric-bridge] Downloading Gradle {gradle_version} -> {zip_path}", file=sys.stderr)
        with urllib.request.urlopen(url, timeout=120) as resp, tmp_zip.open("wb") as out:
            shutil.copyfileobj(resp, out)
        tmp_zip.replace(zip_path)

    print(f"[fabric-bridge] Extracting {zip_path} -> {root}", file=sys.stderr)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(root)

    if not exe.is_file():
        raise FileNotFoundError(f"展開後に Gradle 実行ファイルが見つかりません: {exe}")

    if os.name != "nt":
        exe.chmod(exe.stat().st_mode | 0o111)
    return exe


def run_gradle(
    tasks: list[str],
    *,
    gradle_version: str = DEFAULT_GRADLE_VERSION,
    cache_dir: Path | None = None,
    java_home: Path | None = None,
    no_daemon: bool = True,
    extra_args: list[str] | None = None,
) -> int:
    """Gradle タスクを実行して終了コードを返す。"""
    gradle_exe = ensure_gradle(gradle_version=gradle_version, cache_dir=cache_dir)
    resolved_java = _find_jdk25_home(java_home)

    env = os.environ.copy()
    env["JAVA_HOME"] = str(resolved_java)
    env["PATH"] = f"{resolved_java / 'bin'}{os.pathsep}{env.get('PATH', '')}"

    cmd = [str(gradle_exe), *tasks]
    if no_daemon:
        cmd.append("--no-daemon")
    if extra_args:
        cmd.extend(extra_args)

    completed = subprocess.run(cmd, cwd=PROJECT_DIR, env=env, check=False)
    return completed.returncode


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="tools/fabric-bridge の Gradle ビルドを OS キャッシュ経由で実行する。"
    )
    parser.add_argument(
        "tasks",
        nargs="*",
        default=["build"],
        help="実行する Gradle タスク（既定: build）",
    )
    parser.add_argument(
        "--gradle-version",
        default=DEFAULT_GRADLE_VERSION,
        help=f"使用する Gradle バージョン（既定: {DEFAULT_GRADLE_VERSION}）",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="Gradle 配布物キャッシュディレクトリ（省略時は OS 標準キャッシュ領域）",
    )
    parser.add_argument(
        "--java-home",
        type=Path,
        default=None,
        help="JDK 25 の JAVA_HOME（省略時は環境変数または標準配置から探索）",
    )
    parser.add_argument(
        "--daemon",
        action="store_true",
        help="Gradle デーモンを有効にする（既定は --no-daemon）",
    )
    args, unknown = parser.parse_known_args(argv)

    return run_gradle(
        list(args.tasks),
        gradle_version=args.gradle_version,
        cache_dir=args.cache_dir,
        java_home=args.java_home,
        no_daemon=not args.daemon,
        extra_args=unknown,
    )


if __name__ == "__main__":
    raise SystemExit(main())
