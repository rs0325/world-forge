"""ローカルキャッシュ済み Mojang client/server JAR から 9 視覚属性の数値統計 JSON を生成する。

Mojang の画像・モデル JSON 資産は一切出力に含めず、ブロック ID ごとの数値統計と
``visualAttributeSource`` (``measured`` / ``estimated``) のみを軽量 JSON として書き出す。

使用例:
    python tools/extract_visual_attributes.py --version 26.4.1
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import zipfile
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
PYTHON_SRC = REPO_ROOT / "python"
if str(PYTHON_SRC) not in sys.path:
    sys.path.insert(0, str(PYTHON_SRC))

from worldforge.blockdata.classification import classify_blocks  # noqa: E402
from worldforge.blockdata.colors import (  # noqa: E402
    extract_faces_and_visual_features_from_client_jar,
)
from worldforge.blockdata.reports import convert_blocks  # noqa: E402
from worldforge.blockdata.texture_metrics import (  # noqa: E402
    VISUAL_ATTRIBUTES_SCHEMA_VERSION,
    attach_visual_attributes_to_blocks,
    encode_visual_attributes_table_compact,
)

_VISUAL_EXPORT_KEYS: tuple[str, ...] = (
    "processingLevel",
    "patternRegularity",
    "surfaceRoughness",
    "patternScale",
    "directionality",
    "visualComplexity",
    "metallicGloss",
    "borderProminence",
    "themeAffinity",
    "visualAttributeSource",
    "faceAttributes",
)


def _default_cache_root() -> Path:
    local_app = os.environ.get("LOCALAPPDATA")
    if local_app:
        return Path(local_app) / "worldforge" / "cache"
    return Path.home() / ".cache" / "worldforge"


def _blocks_from_client_blockstates(client_jar: Path) -> dict[str, dict[str, Any]]:
    blocks: dict[str, dict[str, Any]] = {}
    with zipfile.ZipFile(client_jar) as archive:
        for name in sorted(archive.namelist()):
            if name.startswith("assets/minecraft/blockstates/") and name.endswith(".json"):
                block_id = "minecraft:" + Path(name).stem
                blocks[block_id] = {"properties": {}, "default": {}}
    return blocks


def generate_visual_attributes_table(
    *,
    version: str,
    client_jar: Path,
    server_jar: Path | None = None,
    blocks_json: Path | None = None,
) -> dict[str, Any]:
    """Mojang JAR から 1 パス走査＋共通属性組立ヘルパーで全ブロックの 9 視覚属性数値テーブルを生成する。"""
    if blocks_json is not None and blocks_json.is_file():
        blocks = convert_blocks(blocks_json)
    else:
        blocks = _blocks_from_client_blockstates(client_jar)

    classify_blocks(
        blocks,
        server_jar=server_jar if (server_jar and server_jar.is_file()) else None,
        minecraft_version=version,
    )
    faces_by_block, features_by_block = extract_faces_and_visual_features_from_client_jar(
        client_jar, blocks
    )
    measured_count, estimated_count = attach_visual_attributes_to_blocks(
        blocks,
        faces_by_block=faces_by_block,
        features_by_block=features_by_block,
        minecraft_version=version,
    )

    out_blocks: dict[str, dict[str, Any]] = {}
    for block_id in sorted(blocks.keys()):
        attrs = blocks[block_id].get("attributes", {})
        out_blocks[block_id] = {k: attrs[k] for k in _VISUAL_EXPORT_KEYS if k in attrs}

    raw_table = {
        "schemaVersion": VISUAL_ATTRIBUTES_SCHEMA_VERSION,
        "minecraftVersion": version,
        "blockCount": len(out_blocks),
        "measuredCount": measured_count,
        "estimatedCount": estimated_count,
        "blocks": out_blocks,
    }
    return encode_visual_attributes_table_compact(raw_table)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="ローカルキャッシュ済み client JAR から 9 視覚属性の数値統計 JSON を生成します。"
    )
    parser.add_argument("--version", default="26.4.1", help="対象 Minecraft バージョン (既定: 26.4.1)")
    parser.add_argument("--client-jar", type=Path, default=None, help="client JAR のパス")
    parser.add_argument("--server-jar", type=Path, default=None, help="server JAR のパス（任意）")
    parser.add_argument("--blocks-json", type=Path, default=None, help="reports/blocks.json のパス（任意）")
    parser.add_argument("--output", type=Path, default=None, help="出力 JSON パス")
    args = parser.parse_args(argv)

    version: str = args.version
    ver_slug = version.replace(".", "_")
    cache_root = _default_cache_root()

    client_jar = args.client_jar or (cache_root / "jars" / f"client-{version}.jar")
    if not client_jar.is_file():
        print(f"エラー: client JAR が見つかりません: {client_jar}", file=sys.stderr)
        return 1

    server_jar = args.server_jar or (cache_root / "jars" / f"server-{version}.jar")
    if not server_jar.is_file():
        server_jar = None

    blocks_json = args.blocks_json or (cache_root / f"reports_{ver_slug}" / "reports" / "blocks.json")
    if not blocks_json.is_file():
        blocks_json = None

    output_path = args.output or (
        REPO_ROOT / "python" / "worldforge" / "blockdata" / "data" / f"visual_attributes_{ver_slug}.json"
    )

    table = generate_visual_attributes_table(
        version=version,
        client_jar=client_jar,
        server_jar=server_jar,
        blocks_json=blocks_json,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(table, ensure_ascii=False, separators=(",", ":")) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(
        f"生成完了: blocks={table['blockCount']} "
        f"(measured={table['measuredCount']}, estimated={table['estimatedCount']})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
