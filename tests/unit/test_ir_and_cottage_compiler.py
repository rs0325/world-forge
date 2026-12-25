"""WF-13a: 簡潔入力 IR 正規化器・統一局所座標・小住宅コア建築部品・裏打ち切妻屋根コンパイラの単体テスト。"""

from __future__ import annotations

import copy
import gzip
import json
from pathlib import Path

import pytest

from worldforge.ir import (
    AUTHORING_IR_VERSION,
    NORMALIZED_IR_VERSION,
    compile_authoring_ir,
    load_parts_catalog,
    make_horizontal_frame,
    make_wall_frame,
    normalize_authoring_ir,
    patch_part,
)
from worldforge.model.block import BlockState
from worldforge.model.errors import WorldForgeError
from worldforge.model.vec import Vec3
from worldforge.render.scene import export_scene
from worldforge.storage.importers import read_schematic
from worldforge.storage.litematic import export_litematic
from worldforge.storage.schem import export_schem
from worldforge.storage.state_store import BuildState


def _sample_cottage_ir() -> dict:
    return {
        "irVersion": AUTHORING_IR_VERSION,
        "style": "medieval_cottage",
        "buildings": [
            {
                "id": "cottage",
                "size": [9, 7],
                "stories": [
                    {
                        "id": "s1",
                        "height": 4,
                        "parts": [
                            {"host": "south", "type": "opening.framed_door", "u": 4},
                            {"host": "south", "type": "opening.shuttered_window", "u": 1, "size": [3, 3]},
                            {"host": "south", "type": "opening.shuttered_window", "u": 5, "size": [3, 3]},
                            {"host": "north", "type": "opening.shuttered_window", "u": 3, "size": [3, 3]},
                            {"host": "east", "type": "opening.slit_window", "u": 3, "v": 1, "size": [1, 2]},
                            {"host": "south", "type": "joint.column_capital", "u": 0},
                            {"host": "floor", "type": "prop.hearth_assembly", "u": 4, "v": 5},
                            {"host": "ceiling", "type": "prop.hanging_lantern", "u": 4, "v": 3},
                        ],
                    }
                ],
                "roof": {
                    "type": "gable",
                    "axis": "x",
                    "overhang": 1,
                    "parts": [
                        {"host": "eaves", "type": "joint.beam_corbel"},
                    ],
                },
            }
        ],
    }


def test_compact_authoring_ir_generates_complete_cottage() -> None:
    """簡潔入力 JSON から基礎・柱・梁・壁・扉・窓・柱頭・持ち送り・屋根・ランタン・暖炉が生成される。"""
    result = compile_authoring_ir(_sample_cottage_ir())
    vol = result.volume

    assert result.normalized_ir.ir_version == NORMALIZED_IR_VERSION
    assert result.stage == "props_weathering"
    assert result.entry_anchor == Vec3(4, 1, 6)

    # 基礎・床・柱・梁
    assert vol.get(Vec3(0, 0, 0)) == BlockState.parse("minecraft:stone_bricks")
    assert vol.get(Vec3(4, 0, 3)) == BlockState.parse("minecraft:oak_planks")
    assert vol.get(Vec3(0, 2, 0)) == BlockState.parse("minecraft:oak_log[axis=y]")
    assert vol.get(Vec3(4, 4, 6)) == BlockState.parse("minecraft:oak_log[axis=x]")

    # 玄関扉（上下ペア＋まぐさ＋踏段＋屋内外クリアランス）
    assert vol.get(Vec3(4, 1, 6)) == BlockState.parse(
        "minecraft:oak_door[facing=north,half=lower,hinge=left,open=false]"
    )
    assert vol.get(Vec3(4, 2, 6)) == BlockState.parse(
        "minecraft:oak_door[facing=north,half=upper,hinge=left,open=false]"
    )
    assert vol.get(Vec3(4, 3, 6)) == BlockState.parse(
        "minecraft:oak_stairs[facing=north,half=top,shape=straight]"
    )
    assert vol.get(Vec3(4, 0, 7)) == BlockState.parse("minecraft:stone_brick_slab[type=bottom]")
    clearance_kinds = {c.kind for c in result.clearances}
    assert {"door_exterior", "door_interior", "daylight"}.issubset(clearance_kinds)

    # 南面鎧戸付き窓（ガラス接続補完＋上下階段枠＋両脇鎧戸）
    assert vol.get(Vec3(2, 1, 6)) == BlockState.parse(
        "minecraft:oak_stairs[facing=north,half=top,shape=straight]"
    )
    assert vol.get(Vec3(2, 2, 6)) == BlockState.parse(
        "minecraft:glass_pane[east=true,north=false,south=false,west=true]"
    )
    assert vol.get(Vec3(2, 3, 6)) == BlockState.parse(
        "minecraft:oak_stairs[facing=north,half=bottom,shape=straight]"
    )
    assert vol.get(Vec3(1, 2, 7)) == BlockState.parse(
        "minecraft:spruce_trapdoor[facing=south,half=bottom,open=true]"
    )
    assert vol.get(Vec3(3, 2, 7)) == BlockState.parse(
        "minecraft:spruce_trapdoor[facing=south,half=bottom,open=true]"
    )

    # 柱頭・軒持ち送り
    assert vol.get(Vec3(0, 3, 7)) == BlockState.parse(
        "minecraft:oak_stairs[facing=north,half=top,shape=straight]"
    )
    assert vol.get(Vec3(4, 4, 7)) == BlockState.parse(
        "minecraft:oak_stairs[facing=north,half=top,shape=straight]"
    )
    assert vol.get(Vec3(4, 4, -1)) == BlockState.parse(
        "minecraft:oak_stairs[facing=south,half=top,shape=straight]"
    )

    # 水平面床ホスト（暖炉）＆水平面天井ホスト（棟木直下へスナップした吊りランタン）
    assert vol.get(Vec3(4, 1, 1)) == BlockState.parse("minecraft:campfire[facing=south,lit=true]")
    assert vol.get(Vec3(3, 1, 1)) == BlockState.parse("minecraft:cobblestone")
    assert vol.get(Vec3(4, 7, 3)) == BlockState.parse("minecraft:lantern[hanging=true]")
    assert vol.get(Vec3(4, 8, 3)) == BlockState.parse("minecraft:oak_log[axis=x]")


@pytest.mark.parametrize("axis", ["x", "z"])
def test_gable_roof_odd_and_even_widths_fully_closed_with_backing(axis: str) -> None:
    """奇数幅 (9x7) と偶数幅 (8x6) の双方で棟が完全閉合し、妻側逆さ階段裏打ちが配置される。"""
    # 奇数幅（9x7）
    odd_ir = {
        "irVersion": AUTHORING_IR_VERSION,
        "buildings": [
            {
                "id": "odd_house",
                "size": [9, 7],
                "stories": [{"id": "s1", "height": 4, "parts": []}],
                "roof": {"type": "gable", "axis": axis, "overhang": 1},
            }
        ],
    }
    odd_vol = compile_authoring_ir(odd_ir).volume
    if axis == "x":
        # 棟木 (z=3, y=8) + 棟冠 (z=3, y=9) が x=-1..9 全長に存在
        for x in range(-1, 10):
            assert odd_vol.get(Vec3(x, 8, 3)) == BlockState.parse("minecraft:oak_log[axis=x]")
            assert odd_vol.get(Vec3(x, 9, 3)) == BlockState.parse("minecraft:spruce_slab[type=bottom]")
        # 妻側オーバーハング (x=-1, 9) の下面裏打ち逆さ階段
        for x in (-1, 9):
            assert odd_vol.get(Vec3(x, 5, 0)).get("half") == "top"
            assert odd_vol.get(Vec3(x, 6, 1)).get("half") == "top"
            assert odd_vol.get(Vec3(x, 7, 2)).get("half") == "top"
            assert odd_vol.get(Vec3(x, 7, 4)).get("half") == "top"
    else:
        # axis="z" ではスパンは X (0..8, 幅9), 中央 x=4, steps=4+1=5, y_ridge=5+4=9
        for z in range(-1, 8):
            assert odd_vol.get(Vec3(4, 9, z)) == BlockState.parse("minecraft:oak_log[axis=z]")
            assert odd_vol.get(Vec3(4, 10, z)) == BlockState.parse("minecraft:spruce_slab[type=bottom]")
        for z in (-1, 7):
            assert odd_vol.get(Vec3(0, 5, z)).get("half") == "top"
            assert odd_vol.get(Vec3(3, 8, z)).get("half") == "top"
            assert odd_vol.get(Vec3(5, 8, z)).get("half") == "top"

    # 偶数幅（8x6）: v2/roof.py 偶数幅棟消失バグの根絶確認
    even_ir = {
        "irVersion": AUTHORING_IR_VERSION,
        "buildings": [
            {
                "id": "even_house",
                "size": [8, 6],
                "stories": [{"id": "s1", "height": 4, "parts": []}],
                "roof": {"type": "gable", "axis": axis, "overhang": 1},
            }
        ],
    }
    even_vol = compile_authoring_ir(even_ir).volume
    if axis == "x":
        # スパン Z=0..5 (幅6), steps=3+1=4, y_ridge=8, 中央2列 z=2, z=3
        for x in range(-1, 9):
            assert even_vol.get(Vec3(x, 8, 2)) == BlockState.parse(
                "minecraft:spruce_stairs[facing=south,half=bottom,shape=straight]"
            )
            assert even_vol.get(Vec3(x, 8, 3)) == BlockState.parse(
                "minecraft:spruce_stairs[facing=north,half=bottom,shape=straight]"
            )
            assert even_vol.get(Vec3(x, 9, 2)) == BlockState.parse("minecraft:spruce_slab[type=bottom]")
            assert even_vol.get(Vec3(x, 9, 3)) == BlockState.parse("minecraft:spruce_slab[type=bottom]")
        # 妻側オーバーハング下面の逆さ階段裏打ち (x=-1, 8)
        for x in (-1, 8):
            assert even_vol.get(Vec3(x, 7, 2)).get("half") == "top"
            assert even_vol.get(Vec3(x, 7, 3)).get("half") == "top"
        # 妻壁 (x=0, 7) が屋根裏面直下まで隙間なく充填
        for x in (0, 7):
            assert even_vol.get(Vec3(x, 7, 2)) == BlockState.parse("minecraft:oak_planks")
            assert even_vol.get(Vec3(x, 7, 3)) == BlockState.parse("minecraft:oak_planks")
    else:
        # スパン X=0..7 (幅8), steps=4+1=5, y_ridge=9, 中央2列 x=3, x=4
        for z in range(-1, 7):
            assert even_vol.get(Vec3(3, 9, z)) == BlockState.parse(
                "minecraft:spruce_stairs[facing=east,half=bottom,shape=straight]"
            )
            assert even_vol.get(Vec3(4, 9, z)) == BlockState.parse(
                "minecraft:spruce_stairs[facing=west,half=bottom,shape=straight]"
            )
            assert even_vol.get(Vec3(3, 10, z)) == BlockState.parse("minecraft:spruce_slab[type=bottom]")
            assert even_vol.get(Vec3(4, 10, z)) == BlockState.parse("minecraft:spruce_slab[type=bottom]")
        for z in (-1, 6):
            assert even_vol.get(Vec3(3, 8, z)).get("half") == "top"
            assert even_vol.get(Vec3(4, 8, z)).get("half") == "top"


def test_shuttered_window_degrades_deterministically_with_notice() -> None:
    """shuttered_window に [2, 2] や [1, 2] を与えると recessed_window / slit_window へ縮退し PART_DEGRADED が出る。"""
    ir = {
        "irVersion": AUTHORING_IR_VERSION,
        "buildings": [
            {
                "id": "cottage",
                "size": [9, 7],
                "stories": [
                    {
                        "id": "s1",
                        "height": 4,
                        "parts": [
                            {"host": "south", "type": "opening.shuttered_window", "u": 1, "size": [2, 2]},
                            {"host": "south", "type": "opening.shuttered_window", "u": 6, "size": [1, 2]},
                        ],
                    }
                ],
                "roof": {"type": "gable", "axis": "x", "overhang": 1},
            }
        ],
    }
    result = compile_authoring_ir(ir)
    degraded = [n for n in result.notices if n.code == "PART_DEGRADED"]
    assert len(degraded) == 2
    assert "opening.recessed_window" in degraded[0].message
    assert "opening.slit_window" in degraded[1].message

    vol = result.volume
    # [2, 2] -> recessed_window: 鎧戸なし、下枠+ガラス2幅
    assert vol.get(Vec3(1, 1, 6)) == BlockState.parse(
        "minecraft:oak_stairs[facing=north,half=top,shape=straight]"
    )
    assert vol.get(Vec3(1, 2, 6)).id == "minecraft:glass_pane"
    assert vol.get(Vec3(2, 2, 6)).id == "minecraft:glass_pane"
    assert vol.get(Vec3(0, 2, 7)) is None  # 鎧戸は生成されない

    # [1, 2] -> slit_window: 幅1・高さ2のガラス板
    assert vol.get(Vec3(6, 1, 6)).id == "minecraft:glass_pane"
    assert vol.get(Vec3(6, 2, 6)).id == "minecraft:glass_pane"


def test_four_cardinal_walls_and_horizontal_hosts_coordinate_and_state_orientation() -> None:
    """4方位壁面 (N/S/E/W) と水平面 (floor/ceiling × 4方位 facing) の (u,v,w) と BlockState 向きが破綻しない。"""
    # 1. 壁面4方位: 右手系直交基底・扉 facing が常に屋内向き・鎧戸 facing が常に屋外向き
    expected_inward = {"south": "north", "north": "south", "east": "west", "west": "east"}
    for host in ("north", "south", "east", "west"):
        frame = make_wall_frame(host, (0, 0), (9, 7), 1)
        # 基底ベクトルが互いに直交かつ単位長
        assert abs(frame.u_axis.x) + abs(frame.u_axis.y) + abs(frame.u_axis.z) == 1
        assert frame.v_axis == Vec3(0, 1, 0)
        assert abs(frame.w_axis.x) + abs(frame.w_axis.y) + abs(frame.w_axis.z) == 1
        assert (
            frame.u_axis.x * frame.w_axis.x
            + frame.u_axis.y * frame.w_axis.y
            + frame.u_axis.z * frame.w_axis.z
            == 0
        )
        # 基準扉 (facing=north) -> 屋内向き、基準鎧戸 (facing=south) -> 屋外向き
        door_t = frame.transform_state(BlockState.parse("minecraft:oak_door[facing=north,half=lower]"))
        shutter_t = frame.transform_state(BlockState.parse("minecraft:spruce_trapdoor[facing=south,open=true]"))
        assert door_t.get("facing") == expected_inward[host]
        assert shutter_t.get("facing") == host

    # 2. 水平面 (floor / ceiling) × 4方位 facing: 外積ゼロ特異点なし、3軸が直交正規基底
    for facing in ("north", "south", "east", "west"):
        for host in ("floor", "ceiling"):
            frame = make_horizontal_frame(host, facing, (0, 0), (9, 7), 1 if host == "floor" else 3)
            u, v, w = frame.u_axis, frame.v_axis, frame.w_axis
            assert abs(u.x) + abs(u.y) + abs(u.z) == 1
            assert abs(v.x) + abs(v.y) + abs(v.z) == 1
            assert w == (Vec3(0, 1, 0) if host == "floor" else Vec3(0, -1, 0))
            assert u.x * v.x + u.y * v.y + u.z * v.z == 0
            assert u.x * w.x + u.y * w.y + u.z * w.z == 0
            assert v.x * w.x + v.y * w.y + v.z * w.z == 0
            # 基準 (facing=south) の暖炉焚き火が建物正面 facing を向く
            fire = frame.transform_state(BlockState.parse("minecraft:campfire[facing=south,lit=true]"))
            assert fire.get("facing") == facing

    # 3. 4方位壁面すべてに窓・扉を置いた実コンパイルで向きとガラス接続が整合
    ir = {
        "irVersion": AUTHORING_IR_VERSION,
        "buildings": [
            {
                "id": "orient",
                "size": [9, 9],
                "stories": [
                    {
                        "id": "s1",
                        "height": 4,
                        "parts": [
                            {"host": "south", "type": "opening.framed_door", "u": 4},
                            {"host": "north", "type": "opening.shuttered_window", "u": 3, "size": [3, 3]},
                            {"host": "east", "type": "opening.shuttered_window", "u": 3, "size": [3, 3]},
                            {"host": "west", "type": "opening.shuttered_window", "u": 3, "size": [3, 3]},
                        ],
                    }
                ],
                "roof": {"type": "gable", "axis": "x", "overhang": 1},
            }
        ],
    }
    vol = compile_authoring_ir(ir).volume
    # 東面窓 (x=8, z=4): ガラスは南北接続、鎧戸は東向き x=9
    assert vol.get(Vec3(8, 2, 4)) == BlockState.parse(
        "minecraft:glass_pane[east=false,north=true,south=true,west=false]"
    )
    assert vol.get(Vec3(9, 2, 5)) == BlockState.parse(
        "minecraft:spruce_trapdoor[facing=east,half=bottom,open=true]"
    )
    # 西面窓 (x=0, z=4): ガラスは南北接続、鎧戸は西向き x=-1
    assert vol.get(Vec3(0, 2, 4)) == BlockState.parse(
        "minecraft:glass_pane[east=false,north=true,south=true,west=false]"
    )
    assert vol.get(Vec3(-1, 2, 3)) == BlockState.parse(
        "minecraft:spruce_trapdoor[facing=west,half=bottom,open=true]"
    )


def test_source_id_immutability_on_insert_delete_and_patch_part() -> None:
    """兄弟ノードの途中挿入・削除・patch_part 後も他ノードの sourceId が一切再採番されない。"""
    state = BuildState(build_id="cottage_build", revision=1)
    ir = {
        "irVersion": AUTHORING_IR_VERSION,
        "buildings": [
            {
                "id": "cottage",
                "size": [9, 7],
                "stories": [
                    {
                        "id": "s1",
                        "height": 4,
                        "parts": [
                            {"host": "south", "type": "opening.framed_door", "u": 4},
                            {"host": "south", "type": "opening.shuttered_window", "u": 1, "size": [3, 3]},
                            {"host": "north", "type": "opening.shuttered_window", "u": 3, "size": [3, 3]},
                        ],
                    }
                ],
                "roof": {"type": "gable", "axis": "x", "overhang": 1},
            }
        ],
    }

    norm1 = normalize_authoring_ir(ir, state_store=state)
    ids1 = [p.source_id for p in norm1.buildings[0].stories[0].parts]
    assert ids1 == [
        "cottage.s1.framed_door_1",
        "cottage.s1.shuttered_window_2",
        "cottage.s1.shuttered_window_3",
    ]

    # 兄弟ノードを先頭へ途中挿入し、2番目を削除した Authoring IR を再正規化しても既存 sourceId は不変
    ir_dict_mut = copy.deepcopy(ir)
    story_parts = ir_dict_mut["buildings"][0]["stories"][0]["parts"]
    # 既存ノードには確定済み sourceId を保持し、先頭へ新規ノードを挿入・末尾を削除
    story_parts[0]["sourceId"] = ids1[0]
    story_parts[2]["sourceId"] = ids1[2]
    ir_dict_mut["buildings"][0]["stories"][0]["parts"] = [
        {"host": "east", "type": "opening.slit_window", "u": 3, "v": 1},
        story_parts[0],
        story_parts[2],
    ]
    norm2 = normalize_authoring_ir(ir_dict_mut, state_store=state)
    ids2 = [p.source_id for p in norm2.buildings[0].stories[0].parts]
    assert ids2 == [
        "cottage.s1.slit_window_4",
        "cottage.s1.framed_door_1",
        "cottage.s1.shuttered_window_3",
    ]

    # patch_part で 1 部品だけ局所上書き（ロール・サイズ変更）しても他 sourceId は完全不変
    patched = patch_part(
        norm1,
        "cottage.s1.shuttered_window_2",
        {"size": [2, 2], "roles": {"glazing": "tinted_pane"}},
    )
    assert [p.source_id for p in patched.buildings[0].stories[0].parts] == ids1
    res_patched = compile_authoring_ir(patched)
    assert any(n.code == "PART_DEGRADED" and n.source_id == "cottage.s1.shuttered_window_2" for n in res_patched.notices)
    assert res_patched.volume.get(Vec3(1, 2, 6)) == BlockState.parse("minecraft:tinted_glass")
    assert res_patched.volume.source_id_at(Vec3(1, 2, 6)) == "cottage.s1.shuttered_window_2"

    # patch_part で 1 部品削除しても残る部品の sourceId と nextPartSeq は不変
    deleted = patch_part(norm1, "cottage.s1.shuttered_window_2", {"delete": True})
    assert [p.source_id for p in deleted.buildings[0].stories[0].parts] == [
        "cottage.s1.framed_door_1",
        "cottage.s1.shuttered_window_3",
    ]
    assert deleted.next_part_seq == norm1.next_part_seq

    with pytest.raises(WorldForgeError):
        patch_part(norm1, "cottage.s1.nonexistent_99", {"u": 2})


def test_compiled_volume_exports_to_schem_litematic_and_scene(tmp_path: Path) -> None:
    """コンパイル結果の BlockVolume が .schem / .litematic (26.4.1) / export_scene へ正常出力できる。"""
    result = compile_authoring_ir(_sample_cottage_ir())
    vol = result.volume

    schem_path = export_schem(vol, tmp_path / "cottage.schem")
    litematic_path = export_litematic(vol, tmp_path / "cottage.litematic", name="Cottage")
    assert schem_path.exists() and schem_path.stat().st_size > 0
    assert litematic_path.exists() and litematic_path.stat().st_size > 0

    reimported_schem = read_schematic(schem_path, strict=True)
    reimported_lite = read_schematic(litematic_path, strict=True)
    assert reimported_schem.data_version == 5141
    assert reimported_lite.data_version == 5141
    assert len(reimported_schem.volume) == len(vol)
    assert len(reimported_lite.volume) == len(vol)

    scene_gz = export_scene(vol)
    scene_data = json.loads(gzip.decompress(scene_gz).decode("utf-8"))
    assert scene_data["minecraftVersion"] == "26.4.1"
    assert len(scene_data["chunks"]) >= 1
    assert any(src["sourceId"] == "cottage.roof.bargeboard" for src in scene_data["sources"])


def test_parts_catalog_contains_all_required_core_parts() -> None:
    """cottage_core.json に要求された全9部品が定義されていること。"""
    catalog = load_parts_catalog()
    required = {
        "opening.framed_door",
        "opening.shuttered_window",
        "opening.recessed_window",
        "opening.slit_window",
        "joint.column_capital",
        "joint.beam_corbel",
        "eave.backed_bargeboard",
        "prop.hanging_lantern",
        "prop.hearth_assembly",
    }
    assert required.issubset(set(catalog["parts"].keys()))
    assert catalog["parts"]["joint.column_capital"]["structural"] is True
    assert catalog["parts"]["joint.beam_corbel"]["structural"] is True


def test_duplicate_source_id_rejected_in_normalizer_and_patch_part() -> None:
    """#7: 正規化時の sourceId 重複を拒否し、patch_part でも複数一致を許容しない。"""
    dup_authoring_ir = {
        "irVersion": AUTHORING_IR_VERSION,
        "buildings": [
            {
                "id": "cottage",
                "size": [9, 7],
                "stories": [
                    {
                        "id": "s1",
                        "height": 4,
                        "parts": [
                            {"sourceId": "cottage.s1.dup", "host": "south", "type": "opening.slit_window", "u": 2, "v": 1},
                            {"sourceId": "cottage.s1.dup", "host": "north", "type": "opening.slit_window", "u": 2, "v": 1},
                        ],
                    }
                ],
                "roof": {"type": "gable", "axis": "x", "overhang": 1},
            }
        ],
    }
    with pytest.raises(WorldForgeError, match="重複"):
        normalize_authoring_ir(dup_authoring_ir)

    # NormalizedIR 辞書での重複も拒否
    base_norm = normalize_authoring_ir(_sample_cottage_ir()).to_dict()
    base_norm["buildings"][0]["stories"][0]["parts"][1]["sourceId"] = (
        base_norm["buildings"][0]["stories"][0]["parts"][0]["sourceId"]
    )
    with pytest.raises(WorldForgeError, match="重複"):
        normalize_authoring_ir(base_norm)

    # patch_part でも重複一致を拒否する
    dup_target = base_norm["buildings"][0]["stories"][0]["parts"][0]["sourceId"]
    with pytest.raises(WorldForgeError, match="重複"):
        patch_part(base_norm, dup_target, {"u": 3})


def test_part_template_rejects_when_no_candidate_fits_min_size() -> None:
    """#12: 全縮退候補が minSize を満たさない場合は無断拡大せず明示エラーで拒否する。"""
    ir = {
        "irVersion": AUTHORING_IR_VERSION,
        "buildings": [
            {
                "id": "cottage",
                "size": [9, 7],
                "stories": [
                    {
                        "id": "s1",
                        "height": 4,
                        "parts": [
                            # shuttered_window -> recessed_window -> slit_window (minSize [1, 2]) すべて不可
                            {"host": "south", "type": "opening.shuttered_window", "u": 2, "size": [1, 1]},
                        ],
                    }
                ],
                "roof": {"type": "gable", "axis": "x", "overhang": 1},
            }
        ],
    }
    with pytest.raises(WorldForgeError, match="最小寸法を満たす縮退候補がありません"):
        compile_authoring_ir(ir)


def test_roof_gable_host_expands_and_roof_parts_respect_stage_filter() -> None:
    """#13: gable ホストが妻側両面へ展開され、屋根部品にも Stage フィルタが一貫適用される。"""
    ir = {
        "irVersion": AUTHORING_IR_VERSION,
        "buildings": [
            {
                "id": "cottage",
                "size": [9, 7],
                "stories": [{"id": "s1", "height": 4, "parts": []}],
                "roof": {
                    "type": "gable",
                    "axis": "x",
                    "overhang": 1,
                    "parts": [
                        {"id": "gable_trim", "host": "gable", "type": "eave.backed_bargeboard"},
                        {"id": "roof_lantern", "host": "ceiling", "type": "prop.hanging_lantern", "u": 4, "v": 3},
                    ],
                },
            }
        ],
    }

    # Stage 2 (envelope_roof): gable の backed_bargeboard は展開されるが、props_weathering のランタンは展開されない
    res_s2 = compile_authoring_ir(ir, target_stage="envelope_roof")
    gable_cells = [
        pos for pos, _ in res_s2.volume if res_s2.volume.source_id_at(pos) == "cottage.roof.gable_trim"
    ]
    lantern_s2 = [
        pos for pos, _ in res_s2.volume if res_s2.volume.source_id_at(pos) == "cottage.roof.roof_lantern"
    ]
    assert len(gable_cells) >= 2
    assert lantern_s2 == []

    # Stage 4 (props_weathering): 屋根のランタンが展開される
    res_s4 = compile_authoring_ir(ir, target_stage="props_weathering")
    lantern_s4 = [
        pos for pos, _ in res_s4.volume if res_s4.volume.source_id_at(pos) == "cottage.roof.roof_lantern"
    ]
    assert len(lantern_s4) == 1


def test_resolve_role_block_filters_unsupported_properties() -> None:
    """Issue #10: resolve_role_block が非対応プロパティを付与せず、対応ブロックのみ付与する。"""
    from worldforge.ir.parts import resolve_role_block

    roles = {
        "pillar": "minecraft:stone_bricks",
        "roof_ridge_beam": "minecraft:deepslate_bricks",
        "door_hood": "minecraft:air",
        "cave_gap": "minecraft:cave_air",
        "void_gap": "minecraft:void_air",
        "log_pillar": "minecraft:oak_log",
        "quartz_col": "minecraft:quartz_pillar",
        "deepslate_col": "minecraft:deepslate",
        "chain_col": "minecraft:iron_chain",
        "froglight_col": "minecraft:ochre_froglight",
        "slab_trim": "minecraft:stone_brick_slab",
        "chest_prop": "minecraft:chest",
        "sea_light": "minecraft:sea_lantern",
        "hanging_light": "minecraft:soul_lantern",
    }

    # 非対応ブロックには axis / type / facing / half 等を付与しない
    assert resolve_role_block(roles, "pillar", "minecraft:oak_log", axis="y") == BlockState.parse(
        "minecraft:stone_bricks"
    )
    assert resolve_role_block(
        roles, "roof_ridge_beam", "minecraft:oak_log", axis="x"
    ) == BlockState.parse("minecraft:deepslate_bricks")
    assert resolve_role_block(
        roles, "door_hood", "minecraft:spruce_slab", type="top", facing="north", half="bottom"
    ) == BlockState.parse("minecraft:air")
    assert resolve_role_block(roles, "cave_gap", "minecraft:oak_log", axis="y") == BlockState.parse(
        "minecraft:cave_air"
    )
    assert resolve_role_block(roles, "void_gap", "minecraft:oak_log", axis="y") == BlockState.parse(
        "minecraft:void_air"
    )
    assert resolve_role_block(
        roles, "sea_light", "minecraft:lantern", hanging="true"
    ) == BlockState.parse("minecraft:sea_lantern")

    # 対応ブロックには axis / type / hanging 等を付与する
    assert resolve_role_block(roles, "log_pillar", "minecraft:oak_log", axis="y") == BlockState.parse(
        "minecraft:oak_log[axis=y]"
    )
    assert resolve_role_block(roles, "quartz_col", "minecraft:oak_log", axis="x") == BlockState.parse(
        "minecraft:quartz_pillar[axis=x]"
    )
    assert resolve_role_block(roles, "deepslate_col", "minecraft:oak_log", axis="z") == BlockState.parse(
        "minecraft:deepslate[axis=z]"
    )
    assert resolve_role_block(roles, "chain_col", "minecraft:oak_log", axis="y") == BlockState.parse(
        "minecraft:iron_chain[axis=y]"
    )
    assert resolve_role_block(
        roles, "froglight_col", "minecraft:oak_log", axis="x"
    ) == BlockState.parse("minecraft:ochre_froglight[axis=x]")
    assert resolve_role_block(
        roles, "slab_trim", "minecraft:oak_slab", type="top"
    ) == BlockState.parse("minecraft:stone_brick_slab[type=top]")
    assert resolve_role_block(
        roles, "chest_prop", "minecraft:chest", type="single", facing="north"
    ) == BlockState.parse("minecraft:chest[facing=north,type=single]")
    assert resolve_role_block(
        roles, "hanging_light", "minecraft:lantern", hanging="true"
    ) == BlockState.parse("minecraft:soul_lantern[hanging=true]")


@pytest.mark.parametrize(
    "style",
    [
        "medieval_cottage",
        "compound_cottage",
        "stone_keep",
        "grand_hall",
        "japanese_hall",
        "irimoya_manor",
    ],
)
def test_all_official_styles_emit_valid_vanilla_block_states(style: str) -> None:
    """Issue #10: 全 6 公式スタイルのコンパイル結果がバニラ MC 26.4.1 有効状態のみを生成する。"""
    from worldforge.bridge.mc_protocol_26_4_1 import BlockStateRegistry, default_blocks_report_path

    if style == "irimoya_manor":
        roof: dict = {"type": "irimoya", "axis": "x", "overhang": 1, "backing": True}
    elif style == "compound_cottage":
        roof = {
            "type": "gable_multi",
            "axis": "x",
            "overhang": 1,
            "backing": True,
            "wings": [
                {"origin": [0, 0], "size": [11, 7], "axis": "x"},
                {"origin": [0, -4], "size": [5, 5], "axis": "z"},
            ],
        }
    else:
        roof = {"type": "gable", "axis": "x", "overhang": 1, "backing": True}

    stories: list[dict] = [
        {
            "id": "s1",
            "height": 5,
            "parts": [
                {"id": "front_door", "host": "south", "type": "opening.framed_door", "u": 5, "v": 0},
                {"id": "win_n", "host": "north", "type": "opening.shuttered_window", "u": 2, "v": 1, "size": [3, 3]},
                {"id": "win_e", "host": "east", "type": "opening.recessed_window", "u": 2, "v": 1, "size": [2, 2]},
                {"id": "hearth", "host": "floor", "type": "prop.hearth_assembly", "u": 5, "v": 4},
                {"id": "lantern", "host": "ceiling", "type": "prop.hanging_lantern", "u": 5, "v": 3},
            ],
        }
    ]
    if style in ("stone_keep", "grand_hall"):
        stories.append(
            {
                "id": "s2",
                "height": 4,
                "parts": [
                    {"id": "win_s2", "host": "south", "type": "opening.recessed_window", "u": 4, "v": 0, "size": [2, 2]},
                ],
            }
        )

    ir = {
        "irVersion": AUTHORING_IR_VERSION,
        "style": style,
        "buildings": [{"id": "b1", "size": [11, 7], "stories": stories, "roof": roof}],
    }
    res = compile_authoring_ir(ir)
    assert len(res.volume) > 0

    # オフライン環境でも基本不変条件を検証
    for _, state in res.volume:
        if state.id in ("minecraft:stone_bricks", "minecraft:deepslate_bricks", "minecraft:air"):
            assert state.properties == (), f"不正プロパティ付与: {state}"

    # キャッシュ済み MC 26.4.1 blocks.json が存在する場合は全状態を厳密検証
    if default_blocks_report_path().is_file():
        registry = BlockStateRegistry.load_default()
        invalid = sorted({str(state) for _, state in res.volume if registry.get_id(state) is None})
        assert invalid == [], f"{style} に MC 26.4.1 不正状態が含まれています: {invalid}"
