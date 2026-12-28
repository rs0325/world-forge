"""Minecraft バージョン別の完全版 BlockData v3・二重形状プールバンドル事前抽出 CLI。

Mojang 公式 client / server JAR および JDK 25 ``tools/shape-extractor`` から
全ブロック属性（BlockData v3）・全 BlockState 視覚形状（VisualShape）・
全 BlockState 物理形状（PhysicalShape）を抽出し、ユニーク形状プール重複排除＋
非影響プロパティ軸縮約済みの ``.json.gz`` バンドル（4 ファイル）を生成する。

Mojang の画像 PNG・生モデル JSON・JAR バイナリは一切出力に含めない。

使用例:
    worldforge-extract-blockdata --version 26.4.1 --into-package
    worldforge-extract-blockdata --version 26.4.1 --into-cache
"""

from __future__ import annotations

import argparse
import itertools
import sys
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from worldforge.blockdata.classification import classify_blocks, read_block_tags
from worldforge.blockdata.colors import (
    extract_faces_and_visual_features_from_client_jar,
    extract_models_from_client_jar,
)
from worldforge.blockdata.generator import (
    BLOCKDATA_V3_SCHEMA_VERSION,
    run_data_generator,
    validate_blockdata_v3,
)
from worldforge.blockdata.geometry import extract_all_visual_shapes_from_client_jar
from worldforge.blockdata.jars import cache_dir, download_client_jar, download_server_jar
from worldforge.blockdata.physical import (
    extract_physical_shapes_from_server_jar,
    find_jdk25_tools,
    load_physical_shapes_with_metadata,
)
from worldforge.blockdata.reports import convert_blocks, read_data_version
from worldforge.blockdata.sidecar import build_sidecar
from worldforge.blockdata.store import (
    blockdata_cache_dir,
    build_pooled_physical_shapes_payload,
    build_pooled_visual_shapes_payload,
    clear_blockdata_caches,
    package_blockdata_dir,
    save_blockdata_bundle,
)
from worldforge.blockdata.texture_metrics import attach_visual_attributes_to_blocks
from worldforge.contracts.types import FACE_INDEX, FACE_ORDER, BlockPhysicalShape
from worldforge.model.block import BlockState
from worldforge.model.errors import WorldForgeError
from worldforge.storage._export_utils import DEFAULT_MINECRAFT_VERSION


def _group_physical_shapes_by_block(
    blocks: Mapping[str, Mapping[str, Any]],
    physical_shapes: Mapping[str, BlockPhysicalShape],
) -> dict[str, list[tuple[dict[str, str], BlockPhysicalShape]]]:
    """全ブロックの全 BlockState 直積について実行時 ``BlockPhysicalShape`` を対応付ける。"""
    grouped: dict[str, list[tuple[dict[str, str], BlockPhysicalShape]]] = {}
    missing: list[str] = []

    for block_id in sorted(blocks.keys()):
        props_spec: Mapping[str, Sequence[str]] = blocks[block_id].get("properties", {})
        prop_names = sorted(props_spec.keys())
        if prop_names:
            value_lists = [list(props_spec[name]) for name in prop_names]
            combos = [
                dict(zip(prop_names, vals, strict=True))
                for vals in itertools.product(*value_lists)
            ]
        else:
            combos = [{}]

        entries: list[tuple[dict[str, str], BlockPhysicalShape]] = []
        for props in combos:
            state_key = BlockState(block_id, tuple(sorted(props.items()))).to_string()
            shape = physical_shapes.get(state_key)
            if shape is None:
                missing.append(state_key)
                continue
            entries.append((props, shape))
        grouped[block_id] = entries

    if missing:
        sample = ", ".join(missing[:5])
        raise WorldForgeError(
            f"実行時 PhysicalShape に {len(missing)} 件の BlockState が不足しています (例: {sample})"
        )
    return grouped


def extract_version_blockdata_bundle(
    *,
    version: str = DEFAULT_MINECRAFT_VERSION,
    output_dir: Path,
    client_jar: Path | None = None,
    server_jar: Path | None = None,
    blocks_json: Path | None = None,
    physical_shapes_path: Path | None = None,
    java_home: Path | None = None,
    force_regen: bool = False,
) -> dict[str, Any]:
    """指定バージョンの完全版 BlockData v3＋二重形状プールバンドルを抽出・保存する。"""
    jars_root = cache_dir()
    cache_root = jars_root.parent
    ver_slug = version.replace(".", "_")

    resolved_client_jar = client_jar or (jars_root / f"client-{version}.jar")
    if not resolved_client_jar.is_file():
        resolved_client_jar = download_client_jar(version)

    resolved_server_jar = server_jar or (jars_root / f"server-{version}.jar")
    if not resolved_server_jar.is_file():
        resolved_server_jar = download_server_jar(version)

    # 1. blocks.json（キャッシュ再利用または Mojang --reports 実行）
    resolved_blocks_json = blocks_json or (
        cache_root / f"reports_{ver_slug}" / "reports" / "blocks.json"
    )
    if force_regen or not resolved_blocks_json.is_file():
        _, java_exe = find_jdk25_tools(java_home)
        with tempfile.TemporaryDirectory(prefix=f"worldforge-reports-{version}-") as tmp:
            generated_blocks = run_data_generator(
                resolved_server_jar, Path(tmp), java=str(java_exe)
            )
            blocks = convert_blocks(generated_blocks)
    else:
        blocks = convert_blocks(resolved_blocks_json)

    # 2. 物理形状（既存キャッシュ再利用または JDK 25 shape-extractor 実行）
    resolved_phys_path = physical_shapes_path
    if resolved_phys_path is None:
        candidate_jsonl = (
            cache_root / "shape-extractor" / version / f"physical-shapes-{version}.jsonl"
        )
        if not force_regen and candidate_jsonl.is_file():
            resolved_phys_path = candidate_jsonl

    if resolved_phys_path is not None and resolved_phys_path.is_file() and not force_regen:
        phys_meta, physical_shapes = load_physical_shapes_with_metadata(resolved_phys_path)
        data_version = int(phys_meta.get("dataVersion") or read_data_version(resolved_server_jar))
    else:
        extraction = extract_physical_shapes_from_server_jar(
            version=version,
            server_jar=resolved_server_jar,
            java_home=java_home,
        )
        _, physical_shapes = load_physical_shapes_with_metadata(extraction.output_path)
        data_version = extraction.data_version

    # 3. BlockData v3 属性・6 面 OKLab 色・9 視覚属性を構築・検証
    block_tags = read_block_tags(resolved_server_jar)
    families = classify_blocks(blocks, minecraft_version=version, block_tags=block_tags)
    sidecars = build_sidecar({"blocks": blocks})
    for block_id, sc in sidecars.items():
        blocks[block_id].update(sc)
        # 実行時 PhysicalShape のデフォルト状態 sturdyFaces で非フル小物の支持面フラグを実測整合させる
        default_props = blocks[block_id].get("default", {})
        default_key = BlockState(block_id, tuple(sorted(default_props.items()))).to_string()
        default_phys = physical_shapes.get(default_key)
        if default_phys is not None and not all(default_phys.sturdy_faces):
            profiles = blocks[block_id].get("supportProfiles")
            if isinstance(profiles, list) and len(profiles) == 1 and profiles[0].get("when") == {}:
                faces_map = profiles[0].get("faces")
                if isinstance(faces_map, dict):
                    for face_name in FACE_ORDER:
                        is_sturdy = bool(default_phys.sturdy_faces[FACE_INDEX[face_name]])
                        if face_name in faces_map and isinstance(faces_map[face_name], dict):
                            faces_map[face_name]["full"] = is_sturdy
                            if not is_sturdy:
                                faces_map[face_name]["rigid"] = False
                                faces_map[face_name]["center"] = False

    models = extract_models_from_client_jar(resolved_client_jar, blocks)
    faces, visual_features = extract_faces_and_visual_features_from_client_jar(
        resolved_client_jar, blocks
    )
    for block_id, model_info in models.items():
        blocks[block_id]["modelFlags"] = model_info
    for block_id, face_colors in faces.items():
        blocks[block_id]["faces"] = face_colors
    attach_visual_attributes_to_blocks(
        blocks,
        faces_by_block=faces,
        features_by_block=visual_features,
        minecraft_version=version,
    )

    blockdata_v3: dict[str, Any] = {
        "schemaVersion": BLOCKDATA_V3_SCHEMA_VERSION,
        "minecraftVersion": version,
        "dataVersion": data_version,
        "blocks": blocks,
        "blockTags": {tag: sorted(members) for tag, members in sorted(block_tags.items())},
        "families": families,
        "physicalShapes": {},
    }
    validate_blockdata_v3(blockdata_v3)

    # 4. 全 BlockState VisualShape 抽出＆プール化
    visual_by_block = extract_all_visual_shapes_from_client_jar(
        resolved_client_jar,
        blocks,
        physical_shapes=physical_shapes,
    )
    visual_pool = build_pooled_visual_shapes_payload(
        version=version,
        data_version=data_version,
        blocks=blocks,
        shapes_by_block=visual_by_block,
    )

    # 5. 全 BlockState PhysicalShape プール化
    physical_by_block = _group_physical_shapes_by_block(blocks, physical_shapes)
    physical_pool = build_pooled_physical_shapes_payload(
        version=version,
        data_version=data_version,
        blocks=blocks,
        shapes_by_block=physical_by_block,
    )

    # 6. 4 ファイル保存＆キャッシュクリア
    meta = save_blockdata_bundle(
        output_dir,
        version=version,
        data_version=data_version,
        blockdata_v3=blockdata_v3,
        visual_shapes_payload=visual_pool,
        physical_shapes_payload=physical_pool,
    )
    clear_blockdata_caches()
    return meta


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Minecraft 公式 JAR から完全版 BlockData v3・二重形状プールバンドルを事前抽出します。"
    )
    parser.add_argument(
        "--version",
        default=DEFAULT_MINECRAFT_VERSION,
        help=f"対象 Minecraft バージョン（既定: {DEFAULT_MINECRAFT_VERSION}）",
    )
    target_group = parser.add_mutually_exclusive_group()
    target_group.add_argument(
        "--into-package",
        action="store_true",
        help="パッケージ同梱ディレクトリ (python/worldforge/blockdata/data/<version>/) へ出力する",
    )
    target_group.add_argument(
        "--into-cache",
        action="store_true",
        help="ローカル永続キャッシュディレクトリ (blockdata/<version>/) へ出力する（既定）",
    )
    target_group.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="任意の出力ディレクトリを指定する",
    )
    parser.add_argument("--client-jar", type=Path, default=None, help="client JAR のパス")
    parser.add_argument("--server-jar", type=Path, default=None, help="server JAR のパス")
    parser.add_argument("--blocks-json", type=Path, default=None, help="reports/blocks.json のパス")
    parser.add_argument(
        "--physical-shapes",
        type=Path,
        default=None,
        help="既存 physical-shapes-*.jsonl のパス",
    )
    parser.add_argument("--java-home", type=Path, default=None, help="JDK 25 の JAVA_HOME パス")
    parser.add_argument(
        "--force-regen",
        action="store_true",
        help="キャッシュ済み reports / physical-shapes を再利用せず再実行する",
    )

    args = parser.parse_args(argv)
    version: str = args.version
    if args.output_dir is not None:
        dest_dir = args.output_dir
    elif args.into_package:
        dest_dir = package_blockdata_dir(version)
    else:
        dest_dir = blockdata_cache_dir(version)

    try:
        meta = extract_version_blockdata_bundle(
            version=version,
            output_dir=dest_dir,
            client_jar=args.client_jar,
            server_jar=args.server_jar,
            blocks_json=args.blocks_json,
            physical_shapes_path=args.physical_shapes,
            java_home=args.java_home,
            force_regen=args.force_regen,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"抽出エラー: {exc}", file=sys.stderr)
        return 1

    sizes = meta["fileSizes"]
    total_bytes = sum(sizes.values()) + (dest_dir / "meta.json").stat().st_size
    print(
        f"抽出完了: version={meta['minecraftVersion']} dataVersion={meta['dataVersion']} "
        f"blocks={meta['blockCount']}"
    )
    print(
        f"  VisualShape  : states={meta['visualStateCount']} unique={meta['visualUniqueShapeCount']} "
        f"({sizes['visual_shapes.json.gz']:,} bytes)"
    )
    print(
        f"  PhysicalShape: states={meta['physicalStateCount']} unique={meta['physicalUniqueShapeCount']} "
        f"({sizes['physical_shapes.json.gz']:,} bytes)"
    )
    print(f"  BlockData v3 : {sizes['blockdata_v3.json.gz']:,} bytes")
    print(f"  合計サイズ   : {total_bytes:,} bytes ({total_bytes / (1024 * 1024):.2f} MiB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
