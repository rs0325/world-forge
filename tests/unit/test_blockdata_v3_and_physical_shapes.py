"""WF-02b: BlockData v3・PhysicalShape・接続互換表・6面OKLab・銅酸化・除外タグの単体テスト。

Mojang JAR ダウンロードに依存しないオフライン高速テストとして CI 実行できる。
"""

from __future__ import annotations

import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest
from PIL import Image

from worldforge.blockdata import (
    BLOCKDATA_V3_SCHEMA_VERSION,
    DEFAULT_EXCLUDE_TAGS,
    BlockIndex,
    SearchQuery,
    build_representative_blockdata_v3,
    can_connect,
    copper_oxidation_chain,
    copper_oxidation_stage,
    extract_faces_from_client_jar,
    extract_rgba_oklab_stats,
    hex_to_oklab,
    is_passable,
    load_physical_shapes,
    load_physical_shapes_with_metadata,
    oklab_to_srgb,
    physical_shape_for_state,
    representative_block_index,
    representative_physical_shapes,
    srgb_to_oklab,
    validate_blockdata_v3,
    walkable_surface_height24,
)
from worldforge.contracts import FACE_INDEX, BlockPhysicalShape
from worldforge.model.errors import WorldForgeError

REPO_ROOT = Path(__file__).resolve().parents[2]
SCHEMA_V3_PATH = REPO_ROOT / "data" / "schemas" / "blockdata_v3.schema.json"


# ---------------------------------------------------------------------------
# 1. PhysicalShape オフライン代表テーブル・開閉・歩行面テスト
# ---------------------------------------------------------------------------


def test_physical_shape_fence_door_stairs_slab_carpet_cobweb() -> None:
    # フェンス高さ 24 (1.5 マス)
    fence = physical_shape_for_state(
        "minecraft:oak_fence[east=false,north=false,south=false,west=false]"
    )
    assert fence.collision_boxes24 == ((6, 0, 6, 10, 24, 10),)
    assert max(b[4] for b in fence.collision_boxes24) == 24
    assert "tall_collision" in fence.support_tags
    assert walkable_surface_height24(fence) is None
    assert not is_passable(fence)

    # 塀も高さ 24
    wall = physical_shape_for_state(
        "minecraft:cobblestone_wall[east=low,north=none,south=none,up=true,west=low]"
    )
    assert all(b[4] == 24 for b in wall.collision_boxes24)

    # 扉の閉/開状態（閉は z=13..16、開は x=0..3）
    door_closed = physical_shape_for_state(
        "minecraft:oak_door[facing=north,half=lower,hinge=left,open=false]"
    )
    assert door_closed.collision_boxes24 == ((0, 0, 13, 16, 16, 16),)
    assert door_closed.open_collision_boxes24 == ((0, 0, 0, 3, 16, 16),)
    assert door_closed.sturdy_faces[FACE_INDEX["south"]] is True
    assert not is_passable(door_closed, allow_open=False)
    assert is_passable(door_closed, allow_open=True)

    door_open = physical_shape_for_state(
        "minecraft:oak_door[facing=north,half=lower,hinge=left,open=true]"
    )
    assert door_open.collision_boxes24 == ((0, 0, 0, 3, 16, 16),)
    assert door_open.sturdy_faces[FACE_INDEX["west"]] is True

    # フェンスゲート: 閉は高さ 24、開は衝突なし
    gate = physical_shape_for_state("minecraft:oak_fence_gate[facing=north,in_wall=false,open=false]")
    assert gate.collision_boxes24 == ((0, 0, 6, 16, 24, 10),)
    assert gate.open_collision_boxes24 == ()
    assert not is_passable(gate, allow_open=False)
    assert is_passable(gate, allow_open=True)

    # 階段
    stairs = physical_shape_for_state("minecraft:oak_stairs[facing=east,half=bottom,shape=straight]")
    assert stairs.collision_boxes24 == ((0, 0, 0, 16, 8, 16), (8, 8, 0, 16, 16, 16))
    assert stairs.sturdy_faces[FACE_INDEX["down"]] is True
    assert stairs.sturdy_faces[FACE_INDEX["east"]] is True
    assert stairs.sturdy_faces[FACE_INDEX["up"]] is False
    assert walkable_surface_height24(stairs) == 16

    # ハーフ（bottom / top / double）
    slab_b = physical_shape_for_state("minecraft:oak_slab[type=bottom]")
    slab_t = physical_shape_for_state("minecraft:oak_slab[type=top]")
    slab_d = physical_shape_for_state("minecraft:oak_slab[type=double]")
    assert slab_b.collision_boxes24 == ((0, 0, 0, 16, 8, 16),)
    assert walkable_surface_height24(slab_b) == 8
    assert slab_t.collision_boxes24 == ((0, 8, 0, 16, 16, 16),)
    assert slab_t.sturdy_faces[FACE_INDEX["up"]] is True
    assert slab_d.sturdy_faces == (True, True, True, True, True, True)

    # カーペット（高さ 1、歩行面高さ 1、底面 sturdy）
    carpet = physical_shape_for_state("minecraft:white_carpet")
    assert carpet.collision_boxes24 == ((0, 0, 0, 16, 1, 16),)
    assert carpet.sturdy_faces[FACE_INDEX["down"]] is True
    assert walkable_surface_height24(carpet) == 1

    # クモの巣（衝突箱なし、通過可能）
    cobweb = physical_shape_for_state("minecraft:cobweb")
    assert cobweb.collision_boxes24 == ()
    assert is_passable(cobweb)
    assert walkable_surface_height24(cobweb) is None

    rep = representative_physical_shapes()
    assert len(rep) >= 20


# ---------------------------------------------------------------------------
# 2. 接続互換表 (can_connect) テスト
# ---------------------------------------------------------------------------


def test_connection_compatibility_matrix() -> None:
    # 木フェンス vs 木フェンス / ネザーレンガフェンス / 固体面 / 例外ブロック
    assert can_connect("minecraft:oak_fence", "minecraft:spruce_fence", "east")
    assert not can_connect("minecraft:oak_fence", "minecraft:nether_brick_fence", "east")
    assert can_connect("minecraft:nether_brick_fence", "minecraft:nether_brick_fence", "east")
    assert can_connect("minecraft:oak_fence", "minecraft:stone_bricks", "north")
    assert not can_connect("minecraft:oak_fence", "minecraft:oak_leaves", "north")
    assert not can_connect("minecraft:oak_fence", "minecraft:barrier", "north")
    assert not can_connect("minecraft:oak_fence", "minecraft:glass_pane", "east")

    # フェンスゲート軸整合（facing=north のゲートは east/west に横連結する）
    assert can_connect("minecraft:oak_fence", "minecraft:oak_fence_gate[facing=north]", "east")
    assert not can_connect("minecraft:oak_fence", "minecraft:oak_fence_gate[facing=north]", "north")
    assert can_connect("minecraft:cobblestone_wall", "minecraft:oak_fence_gate[facing=north]", "west")
    assert can_connect("minecraft:oak_fence_gate[facing=north]", "minecraft:cobblestone_wall", "east")
    assert not can_connect("minecraft:oak_fence_gate[facing=north]", "minecraft:cobblestone_wall", "south")

    # 塀 (wall) / 鉄格子 (iron_bars) / 板ガラス (glass_pane)
    assert can_connect("minecraft:cobblestone_wall", "minecraft:stone_brick_wall", "north")
    assert can_connect("minecraft:cobblestone_wall", "minecraft:iron_bars", "east")
    assert can_connect("minecraft:cobblestone_wall", "minecraft:blue_stained_glass_pane", "west")
    assert can_connect("minecraft:iron_bars", "minecraft:glass_pane", "south")
    assert can_connect("minecraft:glass_pane", "minecraft:cobblestone_wall", "north")
    assert can_connect("minecraft:glass_pane", "minecraft:stone_bricks", "east")
    assert not can_connect("minecraft:iron_bars", "minecraft:oak_fence", "east")

    # 階段コーナー接続（同 half・前後方向・直交 facing）
    assert can_connect(
        "minecraft:oak_stairs[facing=north,half=bottom]",
        "minecraft:oak_stairs[facing=east,half=bottom]",
        "north",
    )
    assert not can_connect(
        "minecraft:oak_stairs[facing=north,half=bottom]",
        "minecraft:oak_stairs[facing=east,half=top]",
        "north",
    )
    assert not can_connect(
        "minecraft:oak_stairs[facing=north,half=bottom]",
        "minecraft:oak_stairs[facing=north,half=bottom]",
        "north",
    )

    # チェスト（同種別・同 facing・左右方向のみ）
    assert can_connect(
        "minecraft:chest[facing=north]",
        "minecraft:chest[facing=north]",
        "east",
    )
    assert not can_connect(
        "minecraft:chest[facing=north]",
        "minecraft:chest[facing=north]",
        "north",
    )
    assert not can_connect(
        "minecraft:chest[facing=north]",
        "minecraft:trapped_chest[facing=north]",
        "east",
    )
    assert not can_connect(
        "minecraft:chest[facing=north]",
        "minecraft:chest[facing=south]",
        "east",
    )

    with pytest.raises(WorldForgeError):
        can_connect("minecraft:oak_fence", "minecraft:oak_fence", "up")


# ---------------------------------------------------------------------------
# 3. 6 面 OKLab 色抽出・半透明対応・知覚最近傍検索テスト
# ---------------------------------------------------------------------------


def test_oklab_roundtrip_translucent_and_six_face_client_jar(tmp_path: Path) -> None:
    # sRGB <-> OKLab 往復精度
    sample = np.array([[0.2, 0.5, 0.8], [0.9, 0.1, 0.3], [1.0, 1.0, 1.0], [0.0, 0.0, 0.0]])
    rt = oklab_to_srgb(srgb_to_oklab(sample))
    assert np.allclose(rt, sample, atol=1e-5)

    # 半透明 RGBA（不透明ピクセル 0 件でも OKLab 抽出成功＋translucent=True）
    rgba = np.zeros((4, 4, 4), dtype=np.uint8)
    rgba[:, :, :3] = (50, 90, 200)
    rgba[:, :, 3] = 115  # ~0.451
    stats = extract_rgba_oklab_stats(rgba)
    assert stats is not None
    assert stats["translucent"] is True
    assert 0.44 <= stats["alpha"] <= 0.46
    assert len(stats["median"]) == 3

    # 合成 client JAR から 6 面色（上面=緑、側面=茶、半透明青ガラス）を抽出
    def _png_bytes(color: tuple[int, int, int, int]) -> bytes:
        buf = io.BytesIO()
        Image.new("RGBA", (4, 4), color).save(buf, format="PNG")
        return buf.getvalue()

    client_jar = tmp_path / "client-26.4.1.jar"
    with ZipFile(client_jar, "w") as zf:
        zf.writestr("assets/minecraft/textures/block/top_green.png", _png_bytes((90, 190, 70, 255)))
        zf.writestr("assets/minecraft/textures/block/side_brown.png", _png_bytes((140, 100, 65, 255)))
        zf.writestr("assets/minecraft/textures/block/blue_glass.png", _png_bytes((50, 80, 190, 120)))
        zf.writestr(
            "assets/minecraft/models/block/test_grass.json",
            json.dumps(
                {
                    "textures": {
                        "top": "minecraft:block/top_green",
                        "side": "minecraft:block/side_brown",
                    },
                    "elements": [
                        {
                            "from": [0, 0, 0],
                            "to": [16, 16, 16],
                            "faces": {
                                "up": {"texture": "#top"},
                                "down": {"texture": "#side"},
                                "north": {"texture": "#side"},
                                "south": {"texture": "#side"},
                                "west": {"texture": "#side"},
                                "east": {"texture": "#side"},
                            },
                        }
                    ],
                }
            ),
        )
        zf.writestr(
            "assets/minecraft/models/block/blue_stained_glass.json",
            json.dumps(
                {
                    "textures": {"all": "minecraft:block/blue_glass"},
                    "elements": [
                        {
                            "from": [0, 0, 0],
                            "to": [16, 16, 16],
                            "faces": {
                                f: {"texture": "#all"}
                                for f in ("up", "down", "north", "south", "west", "east")
                            },
                        }
                    ],
                }
            ),
        )
        zf.writestr(
            "assets/minecraft/blockstates/test_grass.json",
            json.dumps({"variants": {"": {"model": "minecraft:block/test_grass"}}}),
        )
        zf.writestr(
            "assets/minecraft/blockstates/blue_stained_glass.json",
            json.dumps({"variants": {"": {"model": "minecraft:block/blue_stained_glass"}}}),
        )

    blocks = {
        "minecraft:test_grass": {"properties": {}, "default": {}},
        "minecraft:blue_stained_glass": {"properties": {}, "default": {}},
    }
    faces = extract_faces_from_client_jar(client_jar, blocks)
    assert set(faces["minecraft:test_grass"].keys()) == {"down", "up", "north", "south", "west", "east"}
    assert faces["minecraft:test_grass"]["up"]["median"][1] < 0.0  # 緑は a < 0
    assert faces["minecraft:test_grass"]["north"]["median"][1] > 0.0  # 茶は a > 0
    assert faces["minecraft:blue_stained_glass"]["north"]["translucent"] is True
    assert faces["minecraft:blue_stained_glass"]["north"]["alpha"] < 0.6


def test_index_six_face_search_and_default_exclude_tags() -> None:
    index = representative_block_index()

    # 1. 既定検索では infested_* / 危険 / 技術 / 異世界ブロックが除外される
    all_default = {c.block_id for c in index.search(SearchQuery(limit=50))}
    for excluded in (
        "minecraft:infested_stone_bricks",
        "minecraft:infested_cobblestone",
        "minecraft:tnt",
        "minecraft:magma_block",
        "minecraft:barrier",
        "minecraft:command_block",
        "minecraft:air",
        "minecraft:nether_bricks",
        "minecraft:end_stone_bricks",
    ):
        assert excluded not in all_default

    # 2. allow_fantasy=True で異世界ブロックが検索可能になる（infested は引き続き除外）
    with_fantasy = {c.block_id for c in index.search(SearchQuery(allow_fantasy=True, limit=50))}
    assert "minecraft:nether_bricks" in with_fantasy
    assert "minecraft:end_stone_bricks" in with_fantasy
    assert "minecraft:infested_stone_bricks" not in with_fantasy

    # 3. include_tags=("INFESTED",) で明示指定した場合のみ infested を取得できる
    infested_only = {c.block_id for c in index.search(SearchQuery(include_tags=("INFESTED",), limit=50))}
    assert "minecraft:infested_stone_bricks" in infested_only
    assert "minecraft:infested_cobblestone" in infested_only

    # 4. 6 面 OKLab 知覚最近傍検索（緑色ターゲットに対して face="up" は grass_block が上位）
    green_up = index.search(SearchQuery(target_hex="#79C05A", face="up", limit=3))
    assert green_up[0].block_id == "minecraft:grass_block"
    assert green_up[0].color_distance is not None and green_up[0].color_distance < 0.02

    # 5. 半透明フィルタ（青ステンドグラスのみヒット）
    translucent_blue = index.search(
        SearchQuery(target_hex="#334CB2", face="north", only_translucent=True, limit=5)
    )
    assert translucent_blue[0].block_id == "minecraft:blue_stained_glass"
    assert all(c.translucent for c in translucent_blue)

    opaque_only = index.search(SearchQuery(allow_translucent=False, limit=50))
    assert all(not c.translucent for c in opaque_only)
    assert "INFESTED" in DEFAULT_EXCLUDE_TAGS


# ---------------------------------------------------------------------------
# 4. 銅 4 段階酸化連鎖（既定 waxed_* 出力）テスト
# ---------------------------------------------------------------------------


def test_copper_four_stage_waxed_oxidation_chain() -> None:
    expected_block = (
        "minecraft:waxed_copper_block",
        "minecraft:waxed_exposed_copper",
        "minecraft:waxed_weathered_copper",
        "minecraft:waxed_oxidized_copper",
    )
    assert copper_oxidation_chain("minecraft:copper_block") == expected_block
    assert copper_oxidation_chain("minecraft:weathered_copper") == expected_block
    assert copper_oxidation_chain("minecraft:waxed_oxidized_copper") == expected_block

    assert copper_oxidation_chain("minecraft:copper_block", waxed=False) == (
        "minecraft:copper_block",
        "minecraft:exposed_copper",
        "minecraft:weathered_copper",
        "minecraft:oxidized_copper",
    )

    assert copper_oxidation_chain("minecraft:cut_copper_stairs") == (
        "minecraft:waxed_cut_copper_stairs",
        "minecraft:waxed_exposed_cut_copper_stairs",
        "minecraft:waxed_weathered_cut_copper_stairs",
        "minecraft:waxed_oxidized_cut_copper_stairs",
    )

    assert copper_oxidation_stage("minecraft:copper_block") == ("unaffected", False)
    assert copper_oxidation_stage("minecraft:waxed_exposed_copper") == ("exposed", True)
    assert copper_oxidation_stage("minecraft:stone_bricks") is None
    assert copper_oxidation_chain("minecraft:stone_bricks") is None

    index = representative_block_index()
    rec = index.get("minecraft:waxed_copper_block")
    assert rec is not None
    assert rec.oxidation_waxed_chain == expected_block


# ---------------------------------------------------------------------------
# 5. tools/shape-extractor 出力パーサ (JSONL / JSON) テスト
# ---------------------------------------------------------------------------


def test_shape_extractor_output_parser_jsonl_and_json(tmp_path: Path) -> None:
    jsonl_path = tmp_path / "shapes.jsonl"
    jsonl_lines = [
        json.dumps(
            {
                "kind": "metadata",
                "schemaVersion": "worldforge.physical_shapes.v1",
                "minecraftVersion": "26.4.1",
                "dataVersion": 5141,
                "blockCount": 2,
                "stateCount": 2,
            }
        ),
        json.dumps(
            {
                "kind": "state",
                "blockId": "minecraft:oak_fence",
                "stateKey": "minecraft:oak_fence[east=false,north=false,south=false,west=false]",
                "defaultState": True,
                "faceOrder": ["down", "up", "north", "south", "west", "east"],
                "sturdyFaces": [False, False, False, False, False, False],
                "collisionBoxes24": [[6, 0, 6, 10, 24, 10]],
                "supportTags": ["tall_collision"],
            }
        ),
        json.dumps(
            {
                "kind": "state",
                "blockId": "minecraft:oak_door",
                "stateKey": "minecraft:oak_door[facing=north,half=lower,hinge=left,open=false]",
                "defaultState": True,
                "faceOrder": ["down", "up", "north", "south", "west", "east"],
                "sturdyFaces": [False, False, False, True, False, False],
                "collisionBoxes24": [[0, 0, 13, 16, 16, 16]],
                "openCollisionBoxes24": [[0, 0, 0, 3, 16, 16]],
                "supportTags": ["openable"],
            }
        ),
    ]
    jsonl_path.write_text("\n".join(jsonl_lines) + "\n", encoding="utf-8")

    meta, shapes = load_physical_shapes_with_metadata(jsonl_path)
    assert meta["minecraftVersion"] == "26.4.1"
    assert meta["dataVersion"] == 5141
    assert len(shapes) == 2
    assert shapes["minecraft:oak_fence[east=false,north=false,south=false,west=false]"].collision_boxes24 == (
        (6, 0, 6, 10, 24, 10),
    )
    assert shapes["minecraft:oak_door[facing=north,half=lower,hinge=left,open=false]"].open_collision_boxes24 == (
        (0, 0, 0, 3, 16, 16),
    )

    json_path = tmp_path / "shapes.json"
    json_path.write_text(
        json.dumps(
            {
                "schemaVersion": "worldforge.physical_shapes.v1",
                "minecraftVersion": "26.4.1",
                "dataVersion": 5141,
                "blockCount": 1,
                "stateCount": 1,
                "states": [
                    {
                        "stateKey": "minecraft:cobweb",
                        "sturdyFaces": [False, False, False, False, False, False],
                        "collisionBoxes24": [],
                        "supportTags": ["passable"],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    loaded_json = load_physical_shapes(json_path)
    assert isinstance(loaded_json["minecraft:cobweb"], BlockPhysicalShape)
    assert loaded_json["minecraft:cobweb"].collision_boxes24 == ()


# ---------------------------------------------------------------------------
# 6. blockdata_v3.schema.json 整合テスト
# ---------------------------------------------------------------------------


def test_blockdata_v3_schema_and_representative_validation() -> None:
    assert SCHEMA_V3_PATH.is_file()
    schema = json.loads(SCHEMA_V3_PATH.read_text(encoding="utf-8"))
    assert schema["$schema"] == "https://json-schema.org/draft/2020-12/schema"
    assert schema["properties"]["schemaVersion"]["const"] == BLOCKDATA_V3_SCHEMA_VERSION

    data = build_representative_blockdata_v3()
    validate_blockdata_v3(data)

    # スキーマのトップレベル必須キーと一致
    assert set(schema["required"]).issubset(data.keys())
    assert set(data.keys()).issubset(schema["properties"].keys())

    # BlockEntryV3 の必須キーと一致
    entry_req = set(schema["$defs"]["BlockEntryV3"]["required"])
    entry_props = set(schema["$defs"]["BlockEntryV3"]["properties"].keys())
    for block_id, entry in data["blocks"].items():
        assert entry_req.issubset(entry.keys()), f"{block_id}: missing required keys"
        assert set(entry.keys()).issubset(entry_props), f"{block_id}: unexpected keys"

    # 不正データは validate_blockdata_v3 で拒否される
    broken = dict(data)
    broken["schemaVersion"] = "invalid"
    with pytest.raises(WorldForgeError):
        validate_blockdata_v3(broken)
