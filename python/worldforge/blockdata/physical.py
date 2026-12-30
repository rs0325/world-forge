"""二重形状モデルの PhysicalShape（実行時抽出ラッパー・パーサ・オフライン代表テーブル・接続互換表）。

Minecraft 26.4.1 以降の非難読化 server JAR から ``tools/shape-extractor`` で抽出した
実行時 ``PhysicalShape`` (JSONL/JSON) を読み込むほか、Mojang JAR 不要のオフライン代表
``PhysicalShape`` テーブルおよびバニラ準拠の接続互換表 ``can_connect`` を提供する。

座標系:
  - 1 ブロック = 16 単位、0..24 の整数量子化（1.0 マス = 16、フェンス・塀の 1.5 マス = 24）。
  - 6 面順: ``FACE_ORDER = ("down", "up", "north", "south", "west", "east")``。
"""

from __future__ import annotations

import hashlib
import importlib.resources
import json
import os
import shutil
import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from zipfile import ZipFile

from worldforge.blockdata.geometry import _FACING_ROT_Y_FROM_EAST, _FACING_ROT_Y_FROM_NORTH, _rotate_box
from worldforge.blockdata.jars import cache_dir, download_server_jar
from worldforge.blockdata.store import (
    PooledPhysicalShapeStore,
    clear_blockdata_caches,
    load_full_physical_shapes,
)
from worldforge.contracts.types import (
    FACE_INDEX,
    FACE_ORDER,
    OPPOSITE_FACE,
    BlockPhysicalShape,
)
from worldforge.model.block import BlockState
from worldforge.model.errors import WorldForgeError
from worldforge.storage._export_utils import DEFAULT_MINECRAFT_VERSION

Box24 = tuple[int, int, int, int, int, int]

_HORIZONTAL_FACES = frozenset({"north", "south", "west", "east"})
_PERPENDICULAR_HORIZONTAL: dict[str, frozenset[str]] = {
    "north": frozenset({"west", "east"}),
    "south": frozenset({"west", "east"}),
    "east": frozenset({"north", "south"}),
    "west": frozenset({"north", "south"}),
}

_CONNECTION_EXCEPTION_BLOCKS = frozenset(
    {
        "barrier",
        "carved_pumpkin",
        "jack_o_lantern",
        "melon",
        "pumpkin",
        "shulker_box",
    }
)

_AIR_OR_FLUID = frozenset({"air", "cave_air", "void_air", "water", "lava", "bubble_column"})

_PASSABLE_BLOCKS = frozenset(
    {
        "cobweb",
        "torch",
        "wall_torch",
        "soul_torch",
        "soul_wall_torch",
        "redstone_torch",
        "redstone_wall_torch",
        "copper_torch",
        "copper_wall_torch",
        "short_grass",
        "tall_grass",
        "fern",
        "large_fern",
        "dead_bush",
        "vine",
        "glow_lichen",
        "fire",
        "soul_fire",
        "lever",
        "tripwire",
        "tripwire_hook",
        "redstone_wire",
        "rail",
        "powered_rail",
        "detector_rail",
        "activator_rail",
        "ladder",
        "scaffolding",
        "powder_snow",
        "sweet_berry_bush",
        "sugar_cane",
        "light",
        "structure_void",
    }
)

_FULL_SOLID_BLOCKS = frozenset(
    {
        "stone",
        "stone_bricks",
        "cracked_stone_bricks",
        "mossy_stone_bricks",
        "cobblestone",
        "mossy_cobblestone",
        "andesite",
        "polished_andesite",
        "deepslate",
        "deepslate_bricks",
        "cobbled_deepslate",
        "oak_log",
        "stripped_oak_log",
        "spruce_log",
        "stripped_spruce_log",
        "oak_planks",
        "spruce_planks",
        "birch_planks",
        "dark_oak_planks",
        "bricks",
        "glass",
        "tinted_glass",
        "white_terracotta",
        "white_concrete",
        "dirt",
        "grass_block",
        "copper_block",
        "exposed_copper",
        "weathered_copper",
        "oxidized_copper",
        "waxed_copper_block",
        "waxed_exposed_copper",
        "waxed_weathered_copper",
        "waxed_oxidized_copper",
        "barrier",
        "bedrock",
        "obsidian",
    }
)


@dataclass(frozen=True, slots=True)
class PhysicalShapeExtractionResult:
    """``tools/shape-extractor`` の実行結果メタデータ。"""

    minecraft_version: str
    data_version: int
    block_count: int
    state_count: int
    output_path: Path


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _extractor_source_path() -> Path:
    return (
        _repo_root()
        / "tools"
        / "shape-extractor"
        / "src"
        / "main"
        / "java"
        / "worldforge"
        / "shapeextractor"
        / "ShapeExtractorMain.java"
    )


def _read_extractor_source_bytes() -> bytes:
    """パッケージ同梱リソースを優先して ``ShapeExtractorMain.java`` を読み込む。"""
    bundled = importlib.resources.files("worldforge.blockdata").joinpath(
        "resources", "ShapeExtractorMain.java"
    )
    if bundled.is_file():
        return bundled.read_bytes()
    dev_path = _extractor_source_path()
    if dev_path.is_file():
        return dev_path.read_bytes()
    raise WorldForgeError(
        "ShapeExtractorMain.java がパッケージ同梱リソースおよび開発ツリーのいずれにも見つかりません"
    )


def _extractor_cache_dir() -> Path:
    return cache_dir().parent / "shape-extractor"


def find_jdk25_tools(java_home: Path | None = None) -> tuple[Path, Path]:
    """``javac`` と ``java`` 実行ファイルのパスを解決する。"""
    exe_suffix = ".exe" if os.name == "nt" else ""
    candidates: list[Path] = []
    if java_home is not None:
        candidates.append(java_home)
    env_home = os.environ.get("JAVA_HOME")
    if env_home:
        candidates.append(Path(env_home))
    if os.name == "nt":
        adoptium = Path("C:/Program Files/Eclipse Adoptium")
        if adoptium.is_dir():
            for child in sorted(adoptium.glob("jdk-25*"), reverse=True):
                candidates.append(child)

    for root in candidates:
        javac = root / "bin" / f"javac{exe_suffix}"
        java = root / "bin" / f"java{exe_suffix}"
        if javac.is_file() and java.is_file():
            return javac, java

    which_javac = shutil.which("javac")
    which_java = shutil.which("java")
    if which_javac and which_java:
        return Path(which_javac), Path(which_java)

    raise WorldForgeError(
        "JDK 25 (javac / java) が見つかりません。JAVA_HOME または java_home を指定してください。"
    )


def _unpack_server_classpath(server_jar: Path, work_dir: Path) -> list[Path]:
    """Bundler 形式の server JAR を OS キャッシュ領域へ展開しクラスパス一覧を返す。"""
    cp_dir = work_dir / "classpath"
    marker = cp_dir / ".jar_sha1"
    jar_hash = hashlib.sha1(server_jar.read_bytes()).hexdigest()

    if marker.is_file() and marker.read_text(encoding="utf-8").strip() == jar_hash:
        jars = sorted(cp_dir.rglob("*.jar"))
        if jars:
            return jars

    if cp_dir.exists():
        shutil.rmtree(cp_dir)
    cp_dir.mkdir(parents=True, exist_ok=True)

    jars_out: list[Path] = []
    with ZipFile(server_jar) as outer:
        nested = [
            name
            for name in outer.namelist()
            if (name.startswith("META-INF/versions/") or name.startswith("META-INF/libraries/"))
            and name.endswith(".jar")
        ]
        if not nested:
            return [server_jar.resolve()]
        for entry in nested:
            dest = cp_dir / entry
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(outer.read(entry))
            jars_out.append(dest)

    marker.write_text(jar_hash, encoding="utf-8")
    return sorted(jars_out)


def extract_physical_shapes_from_server_jar(
    *,
    version: str = DEFAULT_MINECRAFT_VERSION,
    server_jar: Path | None = None,
    output_path: Path | None = None,
    output_format: str = "jsonl",
    java_home: Path | None = None,
    filter_prefix: str | None = None,
) -> PhysicalShapeExtractionResult:
    """JDK 25 と Minecraft server JAR で実行時 PhysicalShape を抽出する。

    展開 JAR・コンパイル済みクラス・既定出力はすべて OS キャッシュ領域に配置され、
    リポジトリ作業ツリーには一切ファイルを生成しない。
    """
    if output_format not in ("jsonl", "json"):
        raise WorldForgeError(f"未対応の output_format です: {output_format!r}")

    source_bytes = _read_extractor_source_bytes()

    resolved_jar = server_jar if server_jar is not None else download_server_jar(version)
    if not resolved_jar.is_file():
        raise WorldForgeError(f"server JAR が見つかりません: {resolved_jar}")

    javac_exe, java_exe = find_jdk25_tools(java_home)

    work_dir = _extractor_cache_dir() / version
    work_dir.mkdir(parents=True, exist_ok=True)
    classpath_jars = _unpack_server_classpath(resolved_jar, work_dir)
    cp_str = os.pathsep.join(str(p) for p in classpath_jars)

    classes_dir = work_dir / "classes"
    src_hash = hashlib.sha256(source_bytes).hexdigest()
    src_marker = classes_dir / ".src_sha256"
    compiled_class = classes_dir / "worldforge" / "shapeextractor" / "ShapeExtractorMain.class"

    if not (
        compiled_class.is_file()
        and src_marker.is_file()
        and src_marker.read_text(encoding="utf-8").strip() == src_hash
    ):
        if classes_dir.exists():
            shutil.rmtree(classes_dir)
        classes_dir.mkdir(parents=True, exist_ok=True)
        staged_source = (
            work_dir
            / "src"
            / "worldforge"
            / "shapeextractor"
            / "ShapeExtractorMain.java"
        )
        staged_source.parent.mkdir(parents=True, exist_ok=True)
        staged_source.write_bytes(source_bytes)
        compile_cmd = [
            str(javac_exe),
            "--release",
            "25",
            "-encoding",
            "UTF-8",
            "-cp",
            cp_str,
            "-d",
            str(classes_dir),
            str(staged_source),
        ]
        proc = subprocess.run(compile_cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise WorldForgeError(
                f"ShapeExtractorMain のコンパイルに失敗しました (exit={proc.returncode}):\n"
                f"{proc.stderr.strip()}"
            )
        src_marker.write_text(src_hash, encoding="utf-8")

    resolved_out = (
        output_path
        if output_path is not None
        else work_dir / f"physical-shapes-{version}.{output_format}"
    )
    resolved_out.parent.mkdir(parents=True, exist_ok=True)

    run_cp = os.pathsep.join([str(classes_dir), *map(str, classpath_jars)])
    run_cmd = [
        str(java_exe),
        "-cp",
        run_cp,
        "worldforge.shapeextractor.ShapeExtractorMain",
        "--output",
        str(resolved_out),
        "--format",
        output_format,
    ]
    if filter_prefix:
        run_cmd.extend(["--filter-prefix", filter_prefix])

    proc = subprocess.run(
        run_cmd,
        cwd=work_dir,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise WorldForgeError(
            f"ShapeExtractorMain の実行に失敗しました (exit={proc.returncode}):\n"
            f"{proc.stderr.strip()}"
        )

    metadata, _ = load_physical_shapes_with_metadata(resolved_out)
    return PhysicalShapeExtractionResult(
        minecraft_version=str(metadata["minecraftVersion"]),
        data_version=int(metadata["dataVersion"]),
        block_count=int(metadata["blockCount"]),
        state_count=int(metadata["stateCount"]),
        output_path=resolved_out,
    )


def _parse_physical_shape_record(raw: Mapping[str, Any]) -> BlockPhysicalShape:
    return BlockPhysicalShape.from_dict(
        {
            "stateKey": raw["stateKey"],
            "sturdyFaces": raw["sturdyFaces"],
            "collisionBoxes24": raw.get("collisionBoxes24", ()),
            **(
                {"openCollisionBoxes24": raw["openCollisionBoxes24"]}
                if "openCollisionBoxes24" in raw and raw["openCollisionBoxes24"] is not None
                else {}
            ),
            **(
                {"outlineBoxes24": raw["outlineBoxes24"]}
                if "outlineBoxes24" in raw and raw["outlineBoxes24"] is not None
                else {}
            ),
            "supportTags": raw.get("supportTags", ()),
        }
    )


def load_physical_shapes_with_metadata(
    path: Path,
) -> tuple[dict[str, Any], dict[str, BlockPhysicalShape]]:
    """``tools/shape-extractor`` の JSONL または JSON 出力をメタデータ付きで読み込む。"""
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        raise WorldForgeError(f"PhysicalShape ファイルが空です: {path}")

    shapes: dict[str, BlockPhysicalShape] = {}
    if path.suffix.lower() == ".json" or text.startswith('{"schemaVersion"'):
        payload = json.loads(text)
        metadata = {
            "schemaVersion": payload.get("schemaVersion", "worldforge.physical_shapes.v1"),
            "minecraftVersion": payload["minecraftVersion"],
            "dataVersion": int(payload["dataVersion"]),
            "blockCount": int(payload.get("blockCount", 0)),
            "stateCount": int(payload.get("stateCount", len(payload.get("states", ())))),
        }
        for entry in payload.get("states", ()):
            shape = _parse_physical_shape_record(entry)
            shapes[shape.state_key] = shape
        return metadata, shapes

    metadata_out: dict[str, Any] | None = None
    for line_no, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        obj = json.loads(line)
        kind = obj.get("kind")
        if kind == "metadata":
            metadata_out = obj
            continue
        if kind == "state" or "stateKey" in obj:
            shape = _parse_physical_shape_record(obj)
            shapes[shape.state_key] = shape
            continue
        raise WorldForgeError(f"不正な JSONL レコードです ({path}:{line_no})")

    if metadata_out is None:
        metadata_out = {
            "schemaVersion": "worldforge.physical_shapes.v1",
            "minecraftVersion": DEFAULT_MINECRAFT_VERSION,
            "dataVersion": 0,
            "blockCount": 0,
            "stateCount": len(shapes),
        }
    return metadata_out, shapes


def load_physical_shapes(path: Path) -> dict[str, BlockPhysicalShape]:
    """``tools/shape-extractor`` の JSONL / JSON 出力から ``BlockPhysicalShape`` 辞書を読み込む。"""
    _, shapes = load_physical_shapes_with_metadata(path)
    return shapes


# ---------------------------------------------------------------------------
# PhysicalShape ユーティリティ（歩行面・通過可否）
# ---------------------------------------------------------------------------


def is_passable(shape: BlockPhysicalShape, *, allow_open: bool = False) -> bool:
    """ブロックが通行可能（衝突箱なし、または開状態で通過可能）かを判定する。"""
    if allow_open and shape.open_collision_boxes24 is not None:
        boxes = shape.open_collision_boxes24
    else:
        boxes = shape.collision_boxes24
    if not boxes:
        return True
    # 扉・トラップドア・フェンスゲート等が開状態で薄板のみの場合は開通とみなす
    if allow_open and "openable" in shape.support_tags:
        for x0, y0, z0, x1, y1, z1 in boxes:
            if (x1 - x0) >= 12 and (z1 - z0) >= 12 and (y1 - y0) >= 12:
                return False
        return True
    return False


def walkable_surface_height24(shape: BlockPhysicalShape) -> int | None:
    """歩行可能な上面高さ (0..16) を返す。フェンス (24) や空洞は None。"""
    if not shape.collision_boxes24:
        return None
    max_y = max(box[4] for box in shape.collision_boxes24)
    if max_y > 16:
        return None
    if any((box[3] - box[0]) >= 8 and (box[5] - box[2]) >= 8 for box in shape.collision_boxes24):
        return max_y
    return None


# ---------------------------------------------------------------------------
# オフライン代表 PhysicalShape 算出（CI 高速実行用・Mojang JAR 非依存）
# ---------------------------------------------------------------------------


def _q24_boxes(boxes: Sequence[tuple[float, float, float, float, float, float]]) -> tuple[Box24, ...]:
    out: list[Box24] = []
    for x0, y0, z0, x1, y1, z1 in boxes:
        b: Box24 = (
            max(0, min(24, int(round(x0)))),
            max(0, min(24, int(round(y0)))),
            max(0, min(24, int(round(z0)))),
            max(0, min(24, int(round(x1)))),
            max(0, min(24, int(round(y1)))),
            max(0, min(24, int(round(z1)))),
        )
        if b[3] > b[0] and b[4] > b[1] and b[5] > b[2]:
            out.append(b)
    return tuple(sorted(set(out)))


def _door_collision_boxes24(facing: str, hinge: str, opened: bool) -> tuple[Box24, ...]:
    base_y = _FACING_ROT_Y_FROM_EAST[facing]
    rot_y = (base_y + (90 if hinge == "left" else 270)) % 360 if opened else base_y
    return _q24_boxes([_rotate_box((0, 0, 0, 3, 16, 16), rot_y=rot_y)])


def _trapdoor_collision_boxes24(facing: str, half: str, opened: bool) -> tuple[Box24, ...]:
    if not opened:
        return ((0, 0, 0, 16, 3, 16),) if half == "bottom" else ((0, 13, 0, 16, 16, 16),)
    rot_y = _FACING_ROT_Y_FROM_NORTH[facing]
    return _q24_boxes([_rotate_box((0, 0, 13, 16, 16, 16), rot_y=rot_y)])


def _fence_gate_collision_boxes24(facing: str, opened: bool) -> tuple[Box24, ...]:
    if opened:
        return ()
    if facing in ("north", "south"):
        return ((0, 0, 6, 16, 24, 10),)
    return ((6, 0, 0, 10, 24, 16),)


def _fence_collision_boxes24(props: Mapping[str, str]) -> tuple[Box24, ...]:
    boxes: list[tuple[float, float, float, float, float, float]] = [(6, 0, 6, 10, 24, 10)]
    if props.get("north") == "true":
        boxes.append((6, 0, 0, 10, 24, 6))
    if props.get("south") == "true":
        boxes.append((6, 0, 10, 10, 24, 16))
    if props.get("west") == "true":
        boxes.append((0, 0, 6, 6, 24, 10))
    if props.get("east") == "true":
        boxes.append((10, 0, 6, 16, 24, 10))
    return _q24_boxes(boxes)


def _wall_collision_boxes24(props: Mapping[str, str]) -> tuple[Box24, ...]:
    boxes: list[tuple[float, float, float, float, float, float]] = []
    if props.get("up", "true") == "true":
        boxes.append((4, 0, 4, 12, 24, 12))
    if props.get("north", "none") != "none":
        boxes.append((5, 0, 0, 11, 24, 8))
    if props.get("south", "none") != "none":
        boxes.append((5, 0, 8, 11, 24, 16))
    if props.get("west", "none") != "none":
        boxes.append((0, 0, 5, 8, 24, 11))
    if props.get("east", "none") != "none":
        boxes.append((8, 0, 5, 16, 24, 11))
    return _q24_boxes(boxes)


def _pane_collision_boxes24(props: Mapping[str, str]) -> tuple[Box24, ...]:
    boxes: list[tuple[float, float, float, float, float, float]] = [(7, 0, 7, 9, 16, 9)]
    if props.get("north") == "true":
        boxes.append((7, 0, 0, 9, 16, 7))
    if props.get("south") == "true":
        boxes.append((7, 0, 9, 9, 16, 16))
    if props.get("west") == "true":
        boxes.append((0, 0, 7, 7, 16, 9))
    if props.get("east") == "true":
        boxes.append((9, 0, 7, 16, 16, 9))
    return _q24_boxes(boxes)


def _stairs_collision_and_sturdy(
    facing: str, half: str, shape: str
) -> tuple[tuple[Box24, ...], tuple[bool, bool, bool, bool, bool, bool]]:
    rot_y = _FACING_ROT_Y_FROM_EAST[facing]
    if shape == "straight":
        base = [(0.0, 0.0, 0.0, 16.0, 8.0, 16.0), (8.0, 8.0, 0.0, 16.0, 16.0, 16.0)]
    elif shape == "outer_right":
        base = [(0.0, 0.0, 0.0, 16.0, 8.0, 16.0), (8.0, 8.0, 8.0, 16.0, 16.0, 16.0)]
    elif shape == "outer_left":
        base = [(0.0, 0.0, 0.0, 16.0, 8.0, 16.0), (8.0, 8.0, 0.0, 16.0, 16.0, 8.0)]
    elif shape == "inner_right":
        base = [
            (0.0, 0.0, 0.0, 16.0, 8.0, 16.0),
            (8.0, 8.0, 0.0, 16.0, 16.0, 16.0),
            (0.0, 8.0, 8.0, 8.0, 16.0, 16.0),
        ]
    elif shape == "inner_left":
        base = [
            (0.0, 0.0, 0.0, 16.0, 8.0, 16.0),
            (8.0, 8.0, 0.0, 16.0, 16.0, 16.0),
            (0.0, 8.0, 0.0, 8.0, 16.0, 8.0),
        ]
    else:
        raise WorldForgeError(f"未対応の階段 shape です: {shape!r}")

    rotated = [_rotate_box(b, rot_y=rot_y) for b in base]
    if half == "top":
        rotated = [(x0, 16.0 - y1, z0, x1, 16.0 - y0, z1) for x0, y0, z0, x1, y1, z1 in rotated]
    elif half != "bottom":
        raise WorldForgeError(f"未対応の階段 half です: {half!r}")

    sturdy = [False, False, False, False, False, False]
    if half == "top":
        sturdy[FACE_INDEX["up"]] = True
    else:
        sturdy[FACE_INDEX["down"]] = True

    left_map = {"north": "west", "south": "east", "east": "north", "west": "south"}
    right_map = {"north": "east", "south": "west", "east": "south", "west": "north"}
    if shape == "straight":
        sturdy[FACE_INDEX[facing]] = True
    elif shape == "inner_left":
        sturdy[FACE_INDEX[facing]] = True
        sturdy[FACE_INDEX[left_map[facing]]] = True
    elif shape == "inner_right":
        sturdy[FACE_INDEX[facing]] = True
        sturdy[FACE_INDEX[right_map[facing]]] = True

    return _q24_boxes(rotated), tuple(sturdy)  # type: ignore[return-value]


def get_default_physical_shape_registry(
    version: str = DEFAULT_MINECRAFT_VERSION,
    *,
    require_full: bool = False,
) -> Mapping[str, BlockPhysicalShape]:
    """完全版事前抽出 PhysicalShape レジストリを ``store.py`` 共有キャッシュから返す。

    読込優先順位:
      1. パッケージ同梱 ``worldforge/blockdata/data/<version>/physical_shapes.json.gz``
      2. ローカル永続キャッシュ ``blockdata/<version>/physical_shapes.json.gz``
      3. 不在時は ``FullBlockDataMissingWarning``（``require_full=True`` 時は
         ``FullBlockDataMissingError``）を発出し、CI・テスト用代表表へフォールバックする。
    """
    store = load_full_physical_shapes(version, require_full=require_full)
    if store is not None:
        return store
    return representative_physical_shapes()


get_default_physical_shape_registry.cache_clear = clear_blockdata_caches  # type: ignore[attr-defined]


def _representative_physical_shape_for_state(parsed: BlockState) -> BlockPhysicalShape:
    """CI・ユニットテストおよびフォールバック用のオフライン代表 PhysicalShape 算出。"""
    key = parsed.to_string()
    name = parsed.id.partition(":")[2]
    props = dict(parsed.properties)

    if name in _AIR_OR_FLUID:
        tags = ("passable", "fluid") if name in ("water", "lava", "bubble_column") else ("passable",)
        return BlockPhysicalShape(
            state_key=key,
            sturdy_faces=(False, False, False, False, False, False),
            collision_boxes24=(),
            support_tags=tags,
        )

    if name in _PASSABLE_BLOCKS or name.endswith(("_sign", "_wall_sign", "_banner", "_button", "_pressure_plate", "_sapling")):
        return BlockPhysicalShape(
            state_key=key,
            sturdy_faces=(False, False, False, False, False, False),
            collision_boxes24=(),
            support_tags=("passable",),
        )

    if name.endswith("_fence_gate"):
        facing = props.get("facing", "north")
        opened = props.get("open", "false") == "true"
        closed_boxes = _fence_gate_collision_boxes24(facing, opened)
        open_boxes = _fence_gate_collision_boxes24(facing, True)
        tags_list = ["openable"]
        if not closed_boxes:
            tags_list.append("passable")
        else:
            tags_list.append("tall_collision")
        return BlockPhysicalShape(
            state_key=key,
            sturdy_faces=(False, False, False, False, False, False),
            collision_boxes24=closed_boxes,
            open_collision_boxes24=open_boxes,
            support_tags=tuple(tags_list),
        )

    if name.endswith("_fence"):
        return BlockPhysicalShape(
            state_key=key,
            sturdy_faces=(False, False, False, False, False, False),
            collision_boxes24=_fence_collision_boxes24(props),
            support_tags=("tall_collision",),
        )

    if name.endswith("_wall"):
        return BlockPhysicalShape(
            state_key=key,
            sturdy_faces=(False, False, False, False, False, False),
            collision_boxes24=_wall_collision_boxes24(props),
            support_tags=("tall_collision",),
        )

    if name.endswith("_door"):
        facing = props.get("facing", "north")
        hinge = props.get("hinge", "left")
        opened = props.get("open", "false") == "true"
        boxes = _door_collision_boxes24(facing, hinge, opened)
        sturdy = [False, False, False, False, False, False]
        for x0, y0, z0, x1, y1, z1 in boxes:
            if z0 == 0 and x0 == 0 and x1 == 16 and y0 == 0 and y1 == 16:
                sturdy[FACE_INDEX["north"]] = True
            if z1 == 16 and x0 == 0 and x1 == 16 and y0 == 0 and y1 == 16:
                sturdy[FACE_INDEX["south"]] = True
            if x0 == 0 and z0 == 0 and z1 == 16 and y0 == 0 and y1 == 16:
                sturdy[FACE_INDEX["west"]] = True
            if x1 == 16 and z0 == 0 and z1 == 16 and y0 == 0 and y1 == 16:
                sturdy[FACE_INDEX["east"]] = True
        return BlockPhysicalShape(
            state_key=key,
            sturdy_faces=tuple(sturdy),  # type: ignore[arg-type]
            collision_boxes24=boxes,
            open_collision_boxes24=_door_collision_boxes24(facing, hinge, True),
            support_tags=("openable",),
        )

    if name.endswith("_trapdoor"):
        facing = props.get("facing", "north")
        half = props.get("half", "bottom")
        opened = props.get("open", "false") == "true"
        sturdy = [False, False, False, False, False, False]
        if not opened:
            sturdy[FACE_INDEX["up" if half == "top" else "down"]] = True
        else:
            sturdy[FACE_INDEX[OPPOSITE_FACE[facing]]] = True
        tags = ("openable",) if opened else ("openable", "walkable_top")
        return BlockPhysicalShape(
            state_key=key,
            sturdy_faces=tuple(sturdy),  # type: ignore[arg-type]
            collision_boxes24=_trapdoor_collision_boxes24(facing, half, opened),
            open_collision_boxes24=_trapdoor_collision_boxes24(facing, half, True),
            support_tags=tags,
        )

    if name.endswith("_stairs"):
        boxes, sturdy = _stairs_collision_and_sturdy(
            facing=props.get("facing", "north"),
            half=props.get("half", "bottom"),
            shape=props.get("shape", "straight"),
        )
        return BlockPhysicalShape(
            state_key=key,
            sturdy_faces=sturdy,
            collision_boxes24=boxes,
            support_tags=("walkable_top",),
        )

    if name.endswith("_slab"):
        slab_type = props.get("type", "bottom")
        if slab_type == "double":
            return BlockPhysicalShape(
                state_key=key,
                sturdy_faces=(True, True, True, True, True, True),
                collision_boxes24=((0, 0, 0, 16, 16, 16),),
                support_tags=("full_cube_collision", "walkable_top"),
            )
        if slab_type == "top":
            return BlockPhysicalShape(
                state_key=key,
                sturdy_faces=(False, True, False, False, False, False),
                collision_boxes24=((0, 8, 0, 16, 16, 16),),
                support_tags=("walkable_top",),
            )
        return BlockPhysicalShape(
            state_key=key,
            sturdy_faces=(True, False, False, False, False, False),
            collision_boxes24=((0, 0, 0, 16, 8, 16),),
            support_tags=("walkable_top",),
        )

    if name == "glass_pane" or name.endswith("_stained_glass_pane") or name == "iron_bars":
        return BlockPhysicalShape(
            state_key=key,
            sturdy_faces=(False, False, False, False, False, False),
            collision_boxes24=_pane_collision_boxes24(props),
            support_tags=(),
        )

    if name.endswith("_carpet") or name in ("moss_carpet", "pale_moss_carpet"):
        return BlockPhysicalShape(
            state_key=key,
            sturdy_faces=(True, False, False, False, False, False),
            collision_boxes24=((0, 0, 0, 16, 1, 16),),
            support_tags=("walkable_top",),
        )

    if name in ("lantern", "soul_lantern") or name.endswith("_lantern"):
        hanging = props.get("hanging", "false") == "true"
        boxes = ((5, 1, 5, 11, 8, 11), (6, 8, 6, 10, 10, 10)) if hanging else ((5, 0, 5, 11, 7, 11), (6, 7, 6, 10, 9, 10))
        return BlockPhysicalShape(
            state_key=key,
            sturdy_faces=(False, False, False, False, False, False),
            collision_boxes24=boxes,
            support_tags=(),
        )

    if name in ("chest", "trapped_chest", "ender_chest"):
        return BlockPhysicalShape(
            state_key=key,
            sturdy_faces=(False, False, False, False, False, False),
            collision_boxes24=((1, 0, 1, 15, 14, 15),),
            support_tags=("walkable_top",),
        )

    if name.endswith("_leaves"):
        return BlockPhysicalShape(
            state_key=key,
            sturdy_faces=(False, False, False, False, False, False),
            collision_boxes24=((0, 0, 0, 16, 16, 16),),
            support_tags=("full_cube_collision", "walkable_top"),
        )

    if name in _FULL_SOLID_BLOCKS or name.endswith(
        ("_planks", "_log", "_wood", "_bricks", "_terracotta", "_concrete", "_wool", "_block")
    ):
        return BlockPhysicalShape(
            state_key=key,
            sturdy_faces=(True, True, True, True, True, True),
            collision_boxes24=((0, 0, 0, 16, 16, 16),),
            support_tags=("full_cube_collision", "walkable_top"),
        )

    # 未知ブロックは保守的にフルブロック衝突・全支持なしにはせず、明示エラーを避けてフル衝突扱い
    return BlockPhysicalShape(
        state_key=key,
        sturdy_faces=(True, True, True, True, True, True),
        collision_boxes24=((0, 0, 0, 16, 16, 16),),
        support_tags=("full_cube_collision", "walkable_top"),
    )


def physical_shape_for_state(
    state: BlockState | str,
    *,
    runtime_shapes: Mapping[str, BlockPhysicalShape] | None = None,
    version: str = DEFAULT_MINECRAFT_VERSION,
    require_full: bool = False,
) -> BlockPhysicalShape:
    """単一ブロック状態の ``BlockPhysicalShape`` を完全版事前抽出テーブルから既定解決する。

    ``runtime_shapes`` が明示された場合はそれを優先参照する。
    未指定時は ``version`` の事前抽出済み完全版 PhysicalShape プールを参照し、
    バンドル不在時は ``FullBlockDataMissingWarning``（``require_full=True`` 時は
    ``FullBlockDataMissingError``）を発出したうえでオフライン代表ルールへフォールバックする。
    """
    parsed = BlockState.parse(state) if isinstance(state, str) else state
    key = parsed.to_string()
    if runtime_shapes is not None:
        if isinstance(runtime_shapes, PooledPhysicalShapeStore):
            resolved = runtime_shapes.resolve(parsed)
            if resolved is not None:
                return resolved
        elif key in runtime_shapes:
            return runtime_shapes[key]
    else:
        store = load_full_physical_shapes(version, require_full=require_full)
        if store is not None:
            resolved = store.resolve(parsed)
            if resolved is not None:
                return resolved

    return _representative_physical_shape_for_state(parsed)


def representative_physical_shapes() -> dict[str, BlockPhysicalShape]:
    """CI・ユニットテスト専用の代表 PhysicalShape テーブルを返す。

    通常の生成・検証では完全版事前抽出テーブルを参照する
    ``get_default_physical_shape_registry()`` / ``physical_shape_for_state()`` を使用すること。
    """
    specs = (
        "minecraft:stone_bricks",
        "minecraft:oak_planks",
        "minecraft:oak_fence[east=false,north=false,south=false,west=false]",
        "minecraft:oak_fence[east=true,north=false,south=false,west=true]",
        "minecraft:nether_brick_fence[east=false,north=false,south=false,west=false]",
        "minecraft:cobblestone_wall[east=none,north=none,south=none,up=true,west=none]",
        "minecraft:cobblestone_wall[east=low,north=none,south=none,up=true,west=low]",
        "minecraft:oak_door[facing=north,half=lower,hinge=left,open=false]",
        "minecraft:oak_door[facing=north,half=lower,hinge=left,open=true]",
        "minecraft:spruce_trapdoor[facing=south,half=bottom,open=false]",
        "minecraft:spruce_trapdoor[facing=south,half=bottom,open=true]",
        "minecraft:oak_fence_gate[facing=north,in_wall=false,open=false]",
        "minecraft:oak_fence_gate[facing=north,in_wall=false,open=true]",
        "minecraft:oak_stairs[facing=east,half=bottom,shape=straight]",
        "minecraft:oak_stairs[facing=east,half=top,shape=straight]",
        "minecraft:oak_slab[type=bottom]",
        "minecraft:oak_slab[type=top]",
        "minecraft:oak_slab[type=double]",
        "minecraft:white_carpet",
        "minecraft:cobweb",
        "minecraft:glass_pane[east=true,north=false,south=false,west=true]",
        "minecraft:iron_bars[east=true,north=false,south=false,west=true]",
        "minecraft:torch",
        "minecraft:lantern[hanging=true]",
        "minecraft:chest[facing=north,type=single]",
        "minecraft:air",
    )
    return {
        BlockState.parse(spec).to_string(): _representative_physical_shape_for_state(
            BlockState.parse(spec)
        )
        for spec in specs
    }


# ---------------------------------------------------------------------------
# バニラ準拠 接続互換表（WF-13b AutoStateLinker 直接参照 API）
# ---------------------------------------------------------------------------


def _block_name(state: BlockState) -> str:
    return state.id.partition(":")[2]


def _is_connection_exception(name: str) -> bool:
    return (
        name in _CONNECTION_EXCEPTION_BLOCKS
        or name.endswith("_leaves")
        or name.endswith("_shulker_box")
    )


def _connection_kind(name: str) -> str:
    if name.endswith("_wall"):
        return "wall"
    if name == "nether_brick_fence":
        return "nether_fence"
    if name.endswith("_fence"):
        return "wooden_fence"
    if name.endswith("_fence_gate"):
        return "fence_gate"
    if name in ("iron_bars", "copper_bars") or name.endswith("_copper_bars"):
        return "iron_bars"
    if name == "glass_pane" or name.endswith("_stained_glass_pane"):
        return "glass_pane"
    if name.endswith("_stairs"):
        return "stairs"
    if name in ("chest", "trapped_chest"):
        return name
    return "other"


def _neighbor_is_sturdy_solid(
    neighbor: BlockState,
    direction: str,
    neighbor_physical: BlockPhysicalShape | None,
) -> bool:
    name = _block_name(neighbor)
    if _is_connection_exception(name):
        return False
    phys = (
        neighbor_physical
        if neighbor_physical is not None
        else physical_shape_for_state(neighbor)
    )
    opp_idx = FACE_INDEX[OPPOSITE_FACE[direction]]
    return phys.sturdy_faces[opp_idx]


def _fence_gate_aligns(gate: BlockState, direction: str) -> bool:
    """フェンスゲートの軸が接続方向と直交（横連結可能）かを判定する。"""
    facing = dict(gate.properties).get("facing", "north")
    return direction in _PERPENDICULAR_HORIZONTAL.get(facing, frozenset())


def can_connect(
    source: BlockState | str,
    neighbor: BlockState | str,
    direction: str,
    *,
    neighbor_physical: BlockPhysicalShape | None = None,
) -> bool:
    """``source`` から水平方向 ``direction`` にある ``neighbor`` へバニラ接続できるかを判定する。

    対応カテゴリ:
      - ``wall``（塀）
      - ``wooden_fence``（木フェンス） / ``nether_brick_fence``（ネザーレンガフェンス）
      - 鉄格子・銅格子 / 板ガラス
      - ``fence_gate``（フェンスゲート）
      - ``stairs``（階段のコーナー接続互換）
      - ``chest`` / ``trapped_chest``（ラージチェスト横接続）
      - 固体面（対向面 ``isFaceSturdy(FULL)`` かつ接続例外でないブロック）
    """
    if direction not in _HORIZONTAL_FACES:
        raise WorldForgeError(
            f"can_connect の direction は水平4方向である必要があります: {direction!r}"
        )

    src = BlockState.parse(source) if isinstance(source, str) else source
    nbr = BlockState.parse(neighbor) if isinstance(neighbor, str) else neighbor
    src_name = _block_name(src)
    nbr_name = _block_name(nbr)
    src_kind = _connection_kind(src_name)
    nbr_kind = _connection_kind(nbr_name)

    if src_kind == "wall":
        if nbr_kind in ("wall", "iron_bars", "glass_pane"):
            return True
        if nbr_kind == "fence_gate":
            return _fence_gate_aligns(nbr, direction)
        return _neighbor_is_sturdy_solid(nbr, direction, neighbor_physical)

    if src_kind == "wooden_fence":
        if nbr_kind == "wooden_fence":
            return True
        if nbr_kind == "fence_gate":
            return _fence_gate_aligns(nbr, direction)
        return _neighbor_is_sturdy_solid(nbr, direction, neighbor_physical)

    if src_kind == "nether_fence":
        if nbr_kind == "nether_fence":
            return True
        if nbr_kind == "fence_gate":
            return _fence_gate_aligns(nbr, direction)
        return _neighbor_is_sturdy_solid(nbr, direction, neighbor_physical)

    if src_kind in ("iron_bars", "glass_pane"):
        if nbr_kind in ("iron_bars", "glass_pane", "wall"):
            return True
        return _neighbor_is_sturdy_solid(nbr, direction, neighbor_physical)

    if src_kind == "fence_gate":
        if not _fence_gate_aligns(src, direction):
            return False
        return nbr_kind in ("wall", "wooden_fence", "nether_fence")

    if src_kind == "stairs":
        if nbr_kind != "stairs":
            return False
        src_half = dict(src.properties).get("half", "bottom")
        nbr_half = dict(nbr.properties).get("half", "bottom")
        if src_half != nbr_half:
            return False
        src_facing = dict(src.properties).get("facing", "north")
        nbr_facing = dict(nbr.properties).get("facing", "north")
        # 階段の前面または背面方向に隣接する階段が直交向きならコーナー接続する
        if direction not in (src_facing, OPPOSITE_FACE[src_facing]):
            return False
        return nbr_facing in _PERPENDICULAR_HORIZONTAL.get(src_facing, frozenset())

    if src_kind in ("chest", "trapped_chest"):
        if nbr_kind != src_kind:
            return False
        src_facing = dict(src.properties).get("facing", "north")
        nbr_facing = dict(nbr.properties).get("facing", "north")
        if src_facing != nbr_facing:
            return False
        return direction in _PERPENDICULAR_HORIZONTAL.get(src_facing, frozenset())

    return False
