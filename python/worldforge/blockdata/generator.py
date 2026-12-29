"""Ported/Adapted from mc-blueprint-blockdata/src/mcblockdata/generator.py (MIT License).

Minecraft 版ごとの BlockData v3（分類・サイドカー・6面/半透明OKLab色・二重形状・銅酸化連鎖）を
組み立て・検証するジェネレータと、オフライン CI 用の代表 BlockData v3 ビルダーを提供する。
"""

from __future__ import annotations

import json
import re
import subprocess
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from worldforge.blockdata.classification import (
    DEGRADATION_KINDS,
    DEGRADATION_STAGES,
    MATERIALS,
    SEMANTIC_TEXTURES,
    SEMANTIC_USAGES,
    SHAPES,
    classify_blocks,
    read_block_tags,
)
from worldforge.blockdata.colors import (
    extract_faces_and_visual_features_from_client_jar,
    extract_models_from_client_jar,
    rgb255_to_oklab,
)
from worldforge.blockdata.texture_metrics import (
    DIRECTIONALITY_KINDS,
    FACE_ATTRIBUTE_KEYS,
    VISUAL_ATTRIBUTE_SOURCES,
    attach_visual_attributes_to_blocks,
)
from worldforge.blockdata.physical import (
    extract_physical_shapes_from_server_jar,
    find_jdk25_tools,
    load_physical_shapes,
    representative_physical_shapes,
)
from worldforge.blockdata.reports import convert_blocks, read_data_version
from worldforge.blockdata.sidecar import build_sidecar
from worldforge.contracts.types import FACE_ORDER
from worldforge.model.errors import WorldForgeError
from worldforge.storage._export_utils import DEFAULT_DATA_VERSION, DEFAULT_MINECRAFT_VERSION

BLOCKDATA_V3_SCHEMA_VERSION = "worldforge.blockdata.v3"
_RESOURCE_LOCATION = re.compile(r"[a-z0-9_.-]+:[a-z0-9_./-]+")


def run_data_generator(server_jar: Path, output_dir: Path, java: str = "java") -> Path:
    """Mojang の data generator を実行し、生成された ``blocks.json`` のパスを返す。"""
    output_dir.mkdir(parents=True, exist_ok=True)
    command = [
        java,
        "-DbundlerMainClass=net.minecraft.data.Main",
        "-jar",
        str(server_jar.resolve()),
        "--reports",
        "--output",
        str(output_dir.resolve()),
    ]
    proc = subprocess.run(command, cwd=output_dir, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise WorldForgeError(
            f"Mojang data generator が終了コード {proc.returncode} で失敗しました: "
            f"{proc.stderr.strip()}"
        )
    blocks_json = output_dir / "reports" / "blocks.json"
    if not blocks_json.is_file():
        raise FileNotFoundError(f"data generator が blocks.json を生成しませんでした: {blocks_json}")
    return blocks_json


def build_blockdata_v3(
    version: str,
    server_jar: Path,
    *,
    client_jar: Path | None = None,
    java_home: Path | None = None,
    physical_shapes_path: Path | None = None,
    output_path: Path | None = None,
) -> dict[str, Any]:
    """ローカルの Mojang server/client JAR から BlockData v3 辞書を構築・検証する。"""
    _, java_exe = find_jdk25_tools(java_home)
    with tempfile.TemporaryDirectory(prefix=f"worldforge-bd3-{version}-") as tmp:
        blocks_json = run_data_generator(server_jar, Path(tmp), java=str(java_exe))
        blocks = convert_blocks(blocks_json)

    block_tags = read_block_tags(server_jar)
    families = classify_blocks(blocks, minecraft_version=version, block_tags=block_tags)
    sidecars = build_sidecar({"blocks": blocks})
    for block_id, sc in sidecars.items():
        blocks[block_id].update(sc)

    if client_jar is not None:
        models = extract_models_from_client_jar(client_jar, blocks)
        faces, visual_features = extract_faces_and_visual_features_from_client_jar(
            client_jar, blocks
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

    if physical_shapes_path is None:
        extraction = extract_physical_shapes_from_server_jar(
            version=version,
            server_jar=server_jar,
            java_home=java_home,
        )
        physical_shapes = load_physical_shapes(extraction.output_path)
        data_version = extraction.data_version
    else:
        physical_shapes = load_physical_shapes(physical_shapes_path)
        data_version = read_data_version(server_jar)

    data: dict[str, Any] = {
        "schemaVersion": BLOCKDATA_V3_SCHEMA_VERSION,
        "minecraftVersion": version,
        "dataVersion": data_version,
        "blocks": blocks,
        "blockTags": {tag: sorted(members) for tag, members in sorted(block_tags.items())},
        "families": families,
        "physicalShapes": {key: shape.to_dict() for key, shape in sorted(physical_shapes.items())},
    }
    validate_blockdata_v3(data)

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(data, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
            newline="\n",
        )
    return data


def _uniform_face_colors(
    rgb: tuple[int, int, int],
    *,
    alpha: float = 1.0,
    translucent: bool = False,
    tinted: bool = False,
    overrides: Mapping[str, tuple[int, int, int]] | None = None,
) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for face in FACE_ORDER:
        face_rgb = overrides[face] if overrides and face in overrides else rgb
        lab = rgb255_to_oklab(face_rgb)
        L, a, b = round(lab[0], 6), round(lab[1], 6), round(lab[2], 6)
        result[face] = {
            "oklab": {
                "L": [L, L, L, L, L],
                "a": [a, a, a, a, a],
                "b": [b, b, b, b, b],
            },
            "median": [L, a, b],
            "alpha": alpha,
            "translucent": translucent,
            "tinted": tinted,
        }
    return result


# オフライン代表ブロック定義（建築標準・銅4段階・半透明ガラス・除外対象を含む）
_REPRESENTATIVE_BLOCKS_SPEC: tuple[tuple[str, dict[str, list[str]], dict[str, str], tuple[int, int, int], dict[str, Any]], ...] = (
    ("minecraft:stone", {}, {}, (125, 125, 125), {}),
    ("minecraft:stone_bricks", {}, {}, (122, 121, 122), {}),
    ("minecraft:cracked_stone_bricks", {}, {}, (118, 117, 118), {}),
    ("minecraft:mossy_stone_bricks", {}, {}, (115, 121, 105), {}),
    ("minecraft:stone_brick_stairs", {"facing": ["north", "south", "east", "west"], "half": ["bottom", "top"], "shape": ["straight", "inner_left", "inner_right", "outer_left", "outer_right"]}, {"facing": "north", "half": "bottom", "shape": "straight"}, (122, 121, 122), {}),
    ("minecraft:stone_brick_slab", {"type": ["bottom", "top", "double"]}, {"type": "bottom"}, (122, 121, 122), {}),
    ("minecraft:stone_brick_wall", {"up": ["true", "false"], "north": ["none", "low", "tall"], "south": ["none", "low", "tall"], "east": ["none", "low", "tall"], "west": ["none", "low", "tall"]}, {"up": "true", "north": "none", "south": "none", "east": "none", "west": "none"}, (122, 121, 122), {}),
    ("minecraft:cobblestone", {}, {}, (127, 127, 127), {}),
    ("minecraft:cobblestone_wall", {"up": ["true", "false"], "north": ["none", "low", "tall"], "south": ["none", "low", "tall"], "east": ["none", "low", "tall"], "west": ["none", "low", "tall"]}, {"up": "true", "north": "none", "south": "none", "east": "none", "west": "none"}, (127, 127, 127), {}),
    ("minecraft:andesite", {}, {}, (136, 136, 136), {}),
    ("minecraft:deepslate_bricks", {}, {}, (70, 70, 71), {}),
    ("minecraft:cracked_deepslate_bricks", {}, {}, (64, 64, 65), {}),
    ("minecraft:deepslate_tiles", {}, {}, (54, 54, 55), {}),
    ("minecraft:cobbled_deepslate", {}, {}, (77, 77, 80), {}),
    ("minecraft:blackstone", {}, {}, (42, 36, 41), {}),
    ("minecraft:blackstone_stairs", {"facing": ["north", "south", "east", "west"], "half": ["bottom", "top"], "shape": ["straight", "inner_left", "inner_right", "outer_left", "outer_right"], "waterlogged": ["true", "false"]}, {"facing": "north", "half": "bottom", "shape": "straight", "waterlogged": "false"}, (42, 36, 41), {}),
    ("minecraft:blackstone_slab", {"type": ["bottom", "top", "double"], "waterlogged": ["true", "false"]}, {"type": "bottom", "waterlogged": "false"}, (42, 36, 41), {}),
    ("minecraft:polished_blackstone", {}, {}, (53, 48, 56), {}),
    ("minecraft:polished_blackstone_bricks", {}, {}, (48, 42, 49), {}),
    ("minecraft:polished_blackstone_brick_stairs", {"facing": ["north", "south", "east", "west"], "half": ["bottom", "top"], "shape": ["straight", "inner_left", "inner_right", "outer_left", "outer_right"], "waterlogged": ["true", "false"]}, {"facing": "north", "half": "bottom", "shape": "straight", "waterlogged": "false"}, (48, 42, 49), {}),
    ("minecraft:polished_blackstone_brick_slab", {"type": ["bottom", "top", "double"], "waterlogged": ["true", "false"]}, {"type": "bottom", "waterlogged": "false"}, (48, 42, 49), {}),
    ("minecraft:bricks", {}, {}, (150, 97, 83), {}),
    ("minecraft:iron_block", {}, {}, (220, 220, 220), {}),
    ("minecraft:gold_block", {}, {}, (246, 208, 61), {}),
    ("minecraft:snow_block", {}, {}, (249, 254, 254), {}),
    ("minecraft:quartz_block", {}, {}, (235, 229, 222), {}),
    ("minecraft:white_concrete", {}, {}, (207, 213, 214), {}),
    ("minecraft:light_gray_concrete", {}, {}, (125, 125, 115), {}),
    ("minecraft:white_terracotta", {}, {}, (209, 178, 161), {}),
    ("minecraft:white_wool", {}, {}, (233, 236, 236), {}),
    ("minecraft:orange_wool", {}, {}, (240, 118, 19), {}),
    ("minecraft:black_wool", {}, {}, (20, 21, 25), {}),
    ("minecraft:gray_wool", {}, {}, (62, 68, 71), {}),
    ("minecraft:oak_planks", {}, {}, (162, 130, 78), {}),
    ("minecraft:oak_log", {"axis": ["x", "y", "z"]}, {"axis": "y"}, (109, 85, 50), {"overrides": {"up": (156, 127, 78), "down": (156, 127, 78)}}),
    ("minecraft:oak_stairs", {"facing": ["north", "south", "east", "west"], "half": ["bottom", "top"], "shape": ["straight", "inner_left", "inner_right", "outer_left", "outer_right"]}, {"facing": "north", "half": "bottom", "shape": "straight"}, (162, 130, 78), {}),
    ("minecraft:oak_slab", {"type": ["bottom", "top", "double"]}, {"type": "bottom"}, (162, 130, 78), {}),
    ("minecraft:oak_fence", {"north": ["true", "false"], "south": ["true", "false"], "east": ["true", "false"], "west": ["true", "false"]}, {"north": "false", "south": "false", "east": "false", "west": "false"}, (162, 130, 78), {}),
    ("minecraft:oak_fence_gate", {"facing": ["north", "south", "east", "west"], "open": ["true", "false"], "in_wall": ["true", "false"]}, {"facing": "north", "open": "false", "in_wall": "false"}, (162, 130, 78), {}),
    ("minecraft:oak_door", {"facing": ["north", "south", "east", "west"], "half": ["lower", "upper"], "hinge": ["left", "right"], "open": ["true", "false"]}, {"facing": "north", "half": "lower", "hinge": "left", "open": "false"}, (145, 111, 61), {}),
    ("minecraft:spruce_planks", {}, {}, (114, 84, 48), {}),
    ("minecraft:birch_planks", {}, {}, (192, 175, 121), {}),
    ("minecraft:dark_oak_planks", {}, {}, (66, 43, 20), {}),
    ("minecraft:spruce_trapdoor", {"facing": ["north", "south", "east", "west"], "half": ["bottom", "top"], "open": ["true", "false"]}, {"facing": "north", "half": "bottom", "open": "false"}, (104, 78, 46), {}),
    ("minecraft:grass_block", {}, {}, (127, 108, 72), {"overrides": {"up": (121, 192, 90), "down": (134, 96, 67)}}),
    ("minecraft:white_carpet", {}, {}, (233, 236, 236), {}),
    ("minecraft:glass", {}, {}, (210, 230, 235), {"alpha": 0.35, "translucent": True}),
    ("minecraft:glass_pane", {"north": ["true", "false"], "south": ["true", "false"], "east": ["true", "false"], "west": ["true", "false"]}, {"north": "false", "south": "false", "east": "false", "west": "false"}, (210, 230, 235), {"alpha": 0.35, "translucent": True}),
    ("minecraft:blue_stained_glass", {}, {}, (51, 76, 178), {"alpha": 0.45, "translucent": True}),
    ("minecraft:iron_bars", {"north": ["true", "false"], "south": ["true", "false"], "east": ["true", "false"], "west": ["true", "false"]}, {"north": "false", "south": "false", "east": "false", "west": "false"}, (137, 140, 139), {}),
    ("minecraft:torch", {}, {}, (255, 210, 100), {}),
    ("minecraft:lantern", {"hanging": ["true", "false"]}, {"hanging": "false"}, (190, 140, 80), {}),
    ("minecraft:chest", {"facing": ["north", "south", "east", "west"], "type": ["single", "left", "right"]}, {"facing": "north", "type": "single"}, (164, 114, 39), {}),
    ("minecraft:cobweb", {}, {}, (228, 232, 233), {"alpha": 0.6, "translucent": True}),
    # 銅 4 段階（unwaxed / waxed）
    ("minecraft:copper_block", {}, {}, (192, 107, 79), {}),
    ("minecraft:exposed_copper", {}, {}, (161, 125, 103), {}),
    ("minecraft:weathered_copper", {}, {}, (108, 153, 110), {}),
    ("minecraft:oxidized_copper", {}, {}, (82, 162, 132), {}),
    ("minecraft:waxed_copper_block", {}, {}, (192, 107, 79), {}),
    ("minecraft:waxed_exposed_copper", {}, {}, (161, 125, 103), {}),
    ("minecraft:waxed_weathered_copper", {}, {}, (108, 153, 110), {}),
    ("minecraft:waxed_oxidized_copper", {}, {}, (82, 162, 132), {}),
    # 既定除外タグ検証用ブロック（infested / 危険 / 技術 / 異世界）
    ("minecraft:infested_stone_bricks", {}, {}, (122, 121, 122), {}),
    ("minecraft:infested_cobblestone", {}, {}, (127, 127, 127), {}),
    ("minecraft:tnt", {}, {}, (219, 68, 55), {}),
    ("minecraft:magma_block", {}, {}, (142, 63, 31), {}),
    ("minecraft:barrier", {}, {}, (255, 0, 0), {}),
    ("minecraft:command_block", {}, {}, (199, 126, 79), {}),
    ("minecraft:air", {}, {}, (0, 0, 0), {"alpha": 0.0}),
    ("minecraft:nether_bricks", {}, {}, (44, 21, 26), {}),
    ("minecraft:nether_brick_fence", {"north": ["true", "false"], "south": ["true", "false"], "east": ["true", "false"], "west": ["true", "false"]}, {"north": "false", "south": "false", "east": "false", "west": "false"}, (44, 21, 26), {}),
    ("minecraft:gilded_blackstone", {}, {}, (55, 43, 40), {}),
    ("minecraft:end_stone_bricks", {}, {}, (218, 224, 162), {}),
)


def build_representative_blockdata_v3(
    *,
    version: str = DEFAULT_MINECRAFT_VERSION,
    data_version: int = DEFAULT_DATA_VERSION,
) -> dict[str, Any]:
    """CI・ユニットテスト専用の代表 BlockData v3 ドキュメントを生成する。

    Mojang JAR 不要の軽量テストフィクスチャ専用であり、通常の生成・検証の既定には
    パッケージ同梱・キャッシュ済みの完全版バンドル（``default_block_index()``）を使用すること。
    """
    blocks: dict[str, dict[str, Any]] = {}
    for block_id, props, default, rgb, opts in _REPRESENTATIVE_BLOCKS_SPEC:
        entry: dict[str, Any] = {
            "properties": {k: list(v) for k, v in props.items()},
            "default": dict(default),
        }
        if opts.get("alpha", 1.0) > 0.0:
            entry["faces"] = _uniform_face_colors(
                rgb,
                alpha=float(opts.get("alpha", 1.0)),
                translucent=bool(opts.get("translucent", False)),
                tinted=bool(opts.get("tinted", False)),
                overrides=opts.get("overrides"),
            )
        blocks[block_id] = entry

    # オフラインでも風化・酸化の実在バリアントを状態定義ごと照合できるようにする。
    blocks["minecraft:mossy_cobblestone"] = {"properties": {}, "default": {}, "faces": _uniform_face_colors((113, 119, 105))}
    for shape in ("stairs", "slab", "wall"):
        template = blocks[f"minecraft:stone_brick_{shape}"]
        template["properties"]["waterlogged"] = ["true", "false"]
        template["default"]["waterlogged"] = "false"
        blocks[f"minecraft:mossy_stone_brick_{shape}"] = {
            **template, "faces": blocks["minecraft:mossy_stone_bricks"]["faces"],
        }
        if shape == "wall":
            continue
        for wax in ("", "waxed_"):
            for stage in ("", "exposed_", "weathered_", "oxidized_"):
                copper = "copper_block" if not stage else f"{stage}copper"
                blocks[f"minecraft:{wax}{stage}cut_copper"] = {
                    "properties": {},
                    "default": {},
                    "faces": blocks[f"minecraft:{wax}{copper}"]["faces"],
                }
                blocks[f"minecraft:{wax}{stage}cut_copper_{shape}"] = {
                    **template, "faces": blocks[f"minecraft:{wax}{copper}"]["faces"],
                }

    families = classify_blocks(blocks, server_jar=None, minecraft_version=version)
    sidecars = build_sidecar({"blocks": blocks})
    for block_id, sc in sidecars.items():
        blocks[block_id].update(sc)

    physical_shapes = representative_physical_shapes()
    data: dict[str, Any] = {
        "schemaVersion": BLOCKDATA_V3_SCHEMA_VERSION,
        "minecraftVersion": version,
        "dataVersion": data_version,
        "blocks": blocks,
        "blockTags": {},
        "families": families,
        "physicalShapes": {key: shape.to_dict() for key, shape in sorted(physical_shapes.items())},
    }
    validate_blockdata_v3(data)
    return data


def validate_blockdata_v3(data: Mapping[str, Any]) -> None:
    """BlockData v3 ドキュメントの必須フィールド・型・参照整合性を検証する。"""
    if data.get("schemaVersion") != BLOCKDATA_V3_SCHEMA_VERSION:
        raise WorldForgeError(
            f"schemaVersion は {BLOCKDATA_V3_SCHEMA_VERSION!r} である必要があります: "
            f"{data.get('schemaVersion')!r}"
        )
    if not isinstance(data.get("minecraftVersion"), str) or not data["minecraftVersion"]:
        raise WorldForgeError("minecraftVersion は空でない文字列である必要があります")
    if type(data.get("dataVersion")) is not int or data["dataVersion"] <= 0:
        raise WorldForgeError("dataVersion は正の整数である必要があります")

    blocks = data.get("blocks")
    if not isinstance(blocks, Mapping) or not blocks:
        raise WorldForgeError("blocks は空でないオブジェクトである必要があります")

    block_tags = data.get("blockTags")
    if not isinstance(block_tags, Mapping):
        raise WorldForgeError("blockTags はオブジェクトである必要があります")
    for tag, members in block_tags.items():
        if (
            not isinstance(tag, str) or not _RESOURCE_LOCATION.fullmatch(tag) or not isinstance(members, list)
            or any(
                not isinstance(member, str) or not _RESOURCE_LOCATION.fullmatch(member) or member not in blocks
                for member in members
            )
            or len(set(members)) != len(members)
        ):
            raise WorldForgeError(f"blockTags のタグまたは所属ブロックが不正です: {tag!r}")

    valid_materials = set(MATERIALS)
    valid_shapes = set(SHAPES)
    valid_faces = set(FACE_ORDER)

    for block_id, entry in blocks.items():
        if not isinstance(block_id, str) or ":" not in block_id:
            raise WorldForgeError(f"不正な blockId です: {block_id!r}")
        if entry.get("material") not in valid_materials:
            raise WorldForgeError(f"{block_id}: 不正な material です: {entry.get('material')!r}")
        if entry.get("shape") not in valid_shapes:
            raise WorldForgeError(f"{block_id}: 不正な shape です: {entry.get('shape')!r}")
        if not isinstance(entry.get("contextTags"), list) or not entry["contextTags"]:
            raise WorldForgeError(f"{block_id}: contextTags は空でない配列である必要があります")
        if not isinstance(entry.get("supportProfiles"), list) or not entry["supportProfiles"]:
            raise WorldForgeError(f"{block_id}: supportProfiles は空でない配列である必要があります")
        if not isinstance(entry.get("physicsFlags"), Mapping):
            raise WorldForgeError(f"{block_id}: physicsFlags がありません")
        if not isinstance(entry.get("survivalRule"), Mapping):
            raise WorldForgeError(f"{block_id}: survivalRule がありません")

        survival = entry.get("survivalMeta")
        if (
            not isinstance(survival, Mapping)
            or survival.keys() != {"obtainable", "constructible"}
            or any(type(value) is not bool for value in survival.values())
            or survival["obtainable"] and not survival["constructible"]
        ):
            raise WorldForgeError(f"{block_id}: survivalMeta が不正です")

        if "dynamicDegradation" in entry:
            _validate_dynamic_degradation(block_id, entry["dynamicDegradation"], blocks)

        faces = entry.get("faces")
        if faces is not None:
            if not isinstance(faces, Mapping):
                raise WorldForgeError(f"{block_id}: faces はオブジェクトである必要があります")
            for face_name, face_data in faces.items():
                if face_name not in valid_faces:
                    raise WorldForgeError(f"{block_id}: 不正な面名です: {face_name!r}")
                med = face_data.get("median")
                if not isinstance(med, list) or len(med) != 3:
                    raise WorldForgeError(f"{block_id}.{face_name}: median は長さ 3 の配列が必要です")
                alpha = face_data.get("alpha")
                if not isinstance(alpha, (int, float)) or not (0.0 <= float(alpha) <= 1.0):
                    raise WorldForgeError(f"{block_id}.{face_name}: alpha は 0..1 の数値が必要です")
                cutout = face_data.get("cutout", 0.0)
                if type(cutout) not in (int, float) or not (0.0 <= cutout <= 1.0):
                    raise WorldForgeError(f"{block_id}.{face_name}: cutout は 0..1 の数値が必要です")

        oxidation = entry.get("oxidation")
        if oxidation is not None:
            chain = oxidation.get("waxedChain")
            if not isinstance(chain, list) or len(chain) != 4:
                raise WorldForgeError(f"{block_id}: oxidation.waxedChain は長さ 4 の配列が必要です")
            if not all(isinstance(item, str) and ":waxed_" in item for item in chain):
                raise WorldForgeError(f"{block_id}: oxidation.waxedChain は waxed_ ブロックである必要があります")

        attrs = entry.get("attributes")
        if attrs is not None:
            _validate_semantic_attributes(block_id, attrs)

    families = data.get("families", {})
    if not isinstance(families, Mapping):
        raise WorldForgeError("families はオブジェクトである必要があります")
    for family_name, members in families.items():
        for shape_name, member_id in members.items():
            if member_id not in blocks:
                raise WorldForgeError(
                    f"family {family_name!r}.{shape_name} が未登録ブロックを参照しています: {member_id}"
                )

    phys = data.get("physicalShapes", {})
    if not isinstance(phys, Mapping):
        raise WorldForgeError("physicalShapes はオブジェクトである必要があります")
    for state_key, shape_raw in phys.items():
        if shape_raw.get("stateKey") != state_key:
            raise WorldForgeError(f"physicalShapes のキーと stateKey が不一致です: {state_key}")
        sturdy = shape_raw.get("sturdyFaces")
        if not isinstance(sturdy, list) or len(sturdy) != 6:
            raise WorldForgeError(f"{state_key}: sturdyFaces は長さ 6 である必要があります")


def _validate_dynamic_degradation(block_id: str, degradation: Any, blocks: Mapping[str, Any]) -> None:
    reference_keys = {"degradingBlock", "stableBlock", "nextBlock"}
    leaf_values = {"stateProperty": "persistent", "stableValue": "true", "degradingValue": "false"}
    if not isinstance(degradation, Mapping):
        raise WorldForgeError(f"{block_id}: dynamicDegradation はオブジェクトである必要があります")

    kind = degradation.get("kind")
    required = {"kind", "degradingBlock"}
    if kind in ("copper_oxidation", "coral_dry", "leaf_decay"):
        required.add("stableBlock")
    if kind == "leaf_decay":
        required.update(leaf_values)
    if (
        kind not in ("copper_oxidation", "coral_dry", "leaf_decay", "ice_melt")
        or not required <= degradation.keys() <= reference_keys | leaf_values.keys() | {"kind"}
        or any(
            not isinstance(degradation[key], str)
            or not _RESOURCE_LOCATION.fullmatch(degradation[key])
            or degradation[key] not in blocks
            for key in reference_keys & degradation.keys()
        )
        or any(key in degradation and degradation[key] != value for key, value in leaf_values.items())
        or block_id not in (degradation.get("stableBlock"), degradation.get("degradingBlock"))
    ):
        raise WorldForgeError(f"{block_id}: dynamicDegradation が不正です")


def _validate_semantic_attributes(block_id: str, attrs: Any) -> None:
    if not isinstance(attrs, Mapping):
        raise WorldForgeError(f"{block_id}: attributes はオブジェクトである必要があります")
    sub = attrs.get("subMaterial")
    if sub is not None and (not isinstance(sub, str) or not sub):
        raise WorldForgeError(f"{block_id}: attributes.subMaterial は文字列または null である必要があります")
    texture = attrs.get("texture")
    if texture not in SEMANTIC_TEXTURES:
        raise WorldForgeError(f"{block_id}: 不正な attributes.texture です: {texture!r}")
    usages = attrs.get("usages")
    if not isinstance(usages, Mapping):
        raise WorldForgeError(f"{block_id}: attributes.usages はオブジェクトである必要があります")
    if set(usages.keys()) != set(SEMANTIC_USAGES):
        raise WorldForgeError(f"{block_id}: attributes.usages のキーが不足または余剰です")
    for usage_key, val in usages.items():
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not (0.0 <= float(val) <= 1.0):
            raise WorldForgeError(f"{block_id}: attributes.usages.{usage_key} は 0..1 の数値が必要です")
    deg = attrs.get("degradation")
    if not isinstance(deg, Mapping):
        raise WorldForgeError(f"{block_id}: attributes.degradation はオブジェクトである必要があります")
    if deg.get("kind") not in DEGRADATION_KINDS:
        raise WorldForgeError(f"{block_id}: 不正な attributes.degradation.kind です: {deg.get('kind')!r}")
    if deg.get("stage") not in DEGRADATION_STAGES:
        raise WorldForgeError(f"{block_id}: 不正な attributes.degradation.stage です: {deg.get('stage')!r}")
    level = deg.get("level")
    if isinstance(level, bool) or not isinstance(level, (int, float)) or not (0.0 <= float(level) <= 1.0):
        raise WorldForgeError(f"{block_id}: attributes.degradation.level は 0..1 の数値が必要です")

    for num_key in (
        "processingLevel",
        "patternRegularity",
        "surfaceRoughness",
        "patternScale",
        "visualComplexity",
        "metallicGloss",
        "borderProminence",
    ):
        if num_key in attrs:
            val = attrs[num_key]
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not (0.0 <= float(val) <= 1.0):
                raise WorldForgeError(f"{block_id}: attributes.{num_key} は 0..1 の数値が必要です")

    if "directionality" in attrs:
        dir_val = attrs["directionality"]
        if not isinstance(dir_val, Mapping):
            raise WorldForgeError(f"{block_id}: attributes.directionality はオブジェクトである必要があります")
        if dir_val.get("kind") not in DIRECTIONALITY_KINDS:
            raise WorldForgeError(
                f"{block_id}: 不正な attributes.directionality.kind です: {dir_val.get('kind')!r}"
            )
        strength = dir_val.get("strength")
        if isinstance(strength, bool) or not isinstance(strength, (int, float)) or not (0.0 <= float(strength) <= 1.0):
            raise WorldForgeError(
                f"{block_id}: attributes.directionality.strength は 0..1 の数値が必要です"
            )

    if "themeAffinity" in attrs:
        theme_map = attrs["themeAffinity"]
        if not isinstance(theme_map, Mapping):
            raise WorldForgeError(f"{block_id}: attributes.themeAffinity はオブジェクトである必要があります")
        for theme_key, val in theme_map.items():
            if not isinstance(theme_key, str) or not theme_key:
                raise WorldForgeError(f"{block_id}: attributes.themeAffinity のキーは空でない文字列が必要です")
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not (0.0 <= float(val) <= 1.0):
                raise WorldForgeError(
                    f"{block_id}: attributes.themeAffinity.{theme_key} は 0..1 の数値が必要です"
                )

    if "visualAttributeSource" in attrs:
        src = attrs["visualAttributeSource"]
        if src not in VISUAL_ATTRIBUTE_SOURCES:
            raise WorldForgeError(
                f"{block_id}: 不正な attributes.visualAttributeSource です: {src!r}"
            )

    if "minecraftVersion" in attrs:
        ver = attrs["minecraftVersion"]
        if not isinstance(ver, str) or not ver:
            raise WorldForgeError(
                f"{block_id}: attributes.minecraftVersion は空でない文字列である必要があります"
            )

    if "faceAttributes" in attrs:
        _validate_face_attributes(block_id, attrs["faceAttributes"])


_FACE_ATTR_SCALAR_KEYS: tuple[str, ...] = (
    "processingLevel",
    "patternRegularity",
    "surfaceRoughness",
    "patternScale",
    "visualComplexity",
    "metallicGloss",
    "borderProminence",
)
_FACE_ATTR_ALLOWED_OBJECT_KEYS: frozenset[str] = frozenset(
    (*_FACE_ATTR_SCALAR_KEYS, "directionality")
)


def _validate_face_attributes(block_id: str, face_attrs: Any) -> None:
    if not isinstance(face_attrs, Mapping):
        raise WorldForgeError(f"{block_id}: attributes.faceAttributes はオブジェクトである必要があります")
    valid_face_keys = set(FACE_ATTRIBUTE_KEYS)
    for fk, entry in face_attrs.items():
        if fk not in valid_face_keys:
            raise WorldForgeError(f"{block_id}: 不正な faceAttributes キーです: {fk!r}")
        if isinstance(entry, Mapping):
            unknown = set(entry.keys()) - _FACE_ATTR_ALLOWED_OBJECT_KEYS
            if unknown:
                raise WorldForgeError(
                    f"{block_id}: faceAttributes.{fk} に未知のキーがあります: {sorted(unknown)}"
                )
            for num_key in _FACE_ATTR_SCALAR_KEYS:
                if num_key in entry:
                    val = entry[num_key]
                    if isinstance(val, bool) or not isinstance(val, (int, float)) or not (0.0 <= float(val) <= 1.0):
                        raise WorldForgeError(
                            f"{block_id}: faceAttributes.{fk}.{num_key} は 0..1 の数値が必要です"
                        )
            if "directionality" in entry:
                d = entry["directionality"]
                if not isinstance(d, Mapping):
                    raise WorldForgeError(
                        f"{block_id}: faceAttributes.{fk}.directionality はオブジェクトである必要があります"
                    )
                if d.get("kind") not in DIRECTIONALITY_KINDS:
                    raise WorldForgeError(
                        f"{block_id}: 不正な faceAttributes.{fk}.directionality.kind です: {d.get('kind')!r}"
                    )
                strength = d.get("strength")
                if isinstance(strength, bool) or not isinstance(strength, (int, float)) or not (0.0 <= float(strength) <= 1.0):
                    raise WorldForgeError(
                        f"{block_id}: faceAttributes.{fk}.directionality.strength は 0..1 の数値が必要です"
                    )
        elif isinstance(entry, (list, tuple)) and len(entry) == 9:
            for idx in (0, 1, 2, 3, 5, 6, 7, 8):
                val = entry[idx]
                if isinstance(val, bool) or not isinstance(val, (int, float)) or not (0.0 <= float(val) <= 1.0):
                    raise WorldForgeError(
                        f"{block_id}: faceAttributes.{fk}[{idx}] は 0..1 の数値が必要です"
                    )
            if entry[4] not in DIRECTIONALITY_KINDS:
                raise WorldForgeError(
                    f"{block_id}: 不正な faceAttributes.{fk}[4] (directionality kind) です: {entry[4]!r}"
                )
        else:
            raise WorldForgeError(
                f"{block_id}: faceAttributes.{fk} は 9 要素配列または部分辞書である必要があります"
            )
