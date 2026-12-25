"""MC 26.4.1 実行時 PhysicalShape 抽出器 (tools/shape-extractor) の CLI ラッパー。

Mojang server JAR および展開キャッシュは OS 標準キャッシュ領域のみを使用し、
リポジトリ作業ツリーへ一切配置しない。
"""

from __future__ import annotations

import argparse
from pathlib import Path

from worldforge.blockdata.physical import extract_physical_shapes_from_server_jar
from worldforge.storage._export_utils import DEFAULT_MINECRAFT_VERSION


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Minecraft server JAR から実行時 PhysicalShape (JSONL/JSON) を抽出する。"
    )
    parser.add_argument(
        "--version",
        default=DEFAULT_MINECRAFT_VERSION,
        help=f"対象 Minecraft バージョン（既定: {DEFAULT_MINECRAFT_VERSION}）",
    )
    parser.add_argument(
        "--server-jar",
        type=Path,
        default=None,
        help="ローカルの server JAR パス（省略時は OS キャッシュへ取得・参照）",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="出力 JSONL/JSON ファイルパス（省略時は OS キャッシュディレクトリ配下）",
    )
    parser.add_argument(
        "--format",
        choices=("jsonl", "json"),
        default="jsonl",
        help="出力形式（既定: jsonl）",
    )
    parser.add_argument(
        "--java-home",
        type=Path,
        default=None,
        help="JDK 25 のルートディレクトリ（省略時は JAVA_HOME / PATH / 標準配置を探索）",
    )
    args = parser.parse_args()

    result = extract_physical_shapes_from_server_jar(
        version=args.version,
        server_jar=args.server_jar,
        output_path=args.output,
        output_format=args.format,
        java_home=args.java_home,
    )
    print(
        f"extracted minecraft={result.minecraft_version} dataVersion={result.data_version} "
        f"blocks={result.block_count} states={result.state_count} -> {result.output_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
