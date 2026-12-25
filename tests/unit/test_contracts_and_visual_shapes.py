"""WF-02a: 最小共有契約・BlockData 基盤・16x16 VisualShape マスク・共通小住宅 fixture の単体テスト。"""

from __future__ import annotations

import json
from collections import deque
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest

from worldforge.blockdata import (
    contact_area,
    contact_pixels,
    convert_blocks,
    extract_visual_shape_from_elements,
    load_visual_shapes_from_client_jar,
    read_client_entries,
    read_data_version,
    read_server_entries,
    representative_visual_shapes,
    resolve_model_elements,
    transform_visual_shape,
    visual_shape_for_state,
)
from worldforge.contracts import (
    DOOR_EXTERIOR_CLEARANCE,
    DOOR_INTERIOR_CLEARANCE,
    FACE_ORDER,
    BlockPhysicalShape,
    BlockVisualShape,
    OverlayBadge,
    OverlayLegend,
    OverlayRequest,
    OverlaySourceLabel,
    ResolvedCell,
    ShotSpec,
    SuggestedCamera,
    ViolationItem,
    ViolationReport,
    build_defective_small_house,
    build_normal_small_house,
    load_small_house_fixture,
)
from worldforge.model import AABB, BlockState, Transform, Vec3
from worldforge.model.transform import DIRECTIONS
from worldforge.storage import (
    DEFAULT_DATA_VERSION,
    DEFAULT_MINECRAFT_VERSION,
    export_litematic,
    export_schem,
    read_schematic,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
SCHEMA_DIR = REPO_ROOT / "data" / "schemas"
FIXTURE_DIR = REPO_ROOT / "tests" / "fixtures" / "small_house"


# ---------------------------------------------------------------------------
# 1. 最小共有契約・JSON Schema 整合テスト
# ---------------------------------------------------------------------------


def test_shared_contracts_roundtrip_and_wf03_fields() -> None:
    cam = SuggestedCamera(
        target=(4.0, 3.5, 6.0),
        position=(10.0, 5.0, 14.0),
        clip_box=AABB(Vec3(0, 0, 0), Vec3(8, 9, 6)),
    )
    item = ViolationItem(
        violation_id="v1_test",
        badge="V1",
        code="UNGROUNDED_COMPONENT",
        severity="error",
        source_id="cottage.defect.floating_cluster_1",
        bounds=AABB(Vec3(2, 11, 3), Vec3(3, 11, 3)),
        cells=(Vec3(2, 11, 3), Vec3(3, 11, 3)),
        message="空中浮遊ブロック塊を検出しました。",
        suggested_camera=cam,
    )
    item_dict = item.to_dict()
    assert set(item_dict.keys()) == {
        "violationId",
        "badge",
        "code",
        "severity",
        "sourceId",
        "bounds",
        "cells",
        "message",
        "suggestedCamera",
    }
    assert item_dict["bounds"] == [[2, 11, 3], [3, 11, 3]]
    assert ViolationItem.from_dict(item_dict) == item

    report = ViolationReport(build_id="house_01", revision=2, violations=(item,))
    report_dict = report.to_dict()
    assert report_dict["minecraftVersion"] == DEFAULT_MINECRAFT_VERSION == "26.4.1"
    assert report_dict["summary"] == {
        "passed": False,
        "errorCount": 1,
        "warningCount": 0,
        "noticeCount": 0,
    }
    assert ViolationReport.from_dict(report_dict) == report

    shot = ShotSpec(
        shot_id="section_01",
        kind="section",
        preset="inspection_edge",
        width=1280,
        height=720,
        camera=cam,
        clip_box=AABB(Vec3(-1, 0, -1), Vec3(9, 10, 3)),
        overlays=OverlayRequest(
            show_violation_badges=True,
            show_source_labels=True,
            violation_ids=("v1_test",),
            source_ids=("cottage.roof.gable",),
        ),
    )
    shot_dict = shot.to_dict()
    assert set(shot_dict.keys()) == {
        "shotId",
        "kind",
        "preset",
        "width",
        "height",
        "camera",
        "clipBox",
        "overlays",
    }
    assert ShotSpec.from_dict(shot_dict) == shot

    legend = OverlayLegend(
        shot_id="section_01",
        revision=2,
        pending_chunk_count=0,
        badges=(
            OverlayBadge(
                badge="V1",
                violation_id="v1_test",
                code="UNGROUNDED_COMPONENT",
                severity="error",
                position=(2.5, 11.5, 3.5),
                source_id="cottage.defect.floating_cluster_1",
            ),
        ),
        source_labels=(
            OverlaySourceLabel(
                label="[S1]",
                source_id="cottage.roof.gable",
                bounds=AABB(Vec3(-1, 5, -1), Vec3(9, 9, 7)),
            ),
        ),
    )
    legend_dict = legend.to_dict()
    assert set(legend_dict.keys()) == {
        "shotId",
        "revision",
        "pendingChunkCount",
        "badges",
        "sourceLabels",
    }
    assert OverlayLegend.from_dict(legend_dict) == legend

    phys = BlockPhysicalShape(
        state_key="minecraft:oak_door[facing=north,half=lower,hinge=left,open=false]",
        sturdy_faces=(False, False, False, True, False, False),
        collision_boxes24=((0, 0, 19, 24, 24, 24),),
        open_collision_boxes24=((0, 0, 0, 5, 24, 24),),
        support_tags=("floor_standing",),
    )
    assert BlockPhysicalShape.from_dict(phys.to_dict()) == phys

    cell = ResolvedCell(Vec3(1, 2, 3), BlockState.parse("stone_bricks"), "cottage.foundation")
    assert ResolvedCell.from_dict(cell.to_dict()) == cell


def test_json_schema_files_exist_and_are_valid_json() -> None:
    expected = (
        "violation_report.schema.json",
        "viewer_shot.schema.json",
        "block_shapes.schema.json",
    )
    for name in expected:
        schema_path = SCHEMA_DIR / name
        assert schema_path.is_file(), f"missing schema: {schema_path}"
        parsed = json.loads(schema_path.read_text(encoding="utf-8"))
        assert parsed["$schema"] == "https://json-schema.org/draft/2020-12/schema"


# ---------------------------------------------------------------------------
# 2. VisualShape 16x16 マスク厳密画素数・回転/鏡映・JAR 抽出テスト
# ---------------------------------------------------------------------------


def test_visual_shape_exact_pixel_counts_and_areas() -> None:
    full = visual_shape_for_state("minecraft:stone_bricks")
    for face in FACE_ORDER:
        assert full.face_pixel_count(face) == 256
        assert full.face_area(face) == pytest.approx(1.0)
        assert contact_pixels(full, face, full) == 256
        assert contact_area(full, face, full) == pytest.approx(1.0)

    # ハーフ側面 = 128px (0.5)
    slab_bottom = visual_shape_for_state("minecraft:oak_slab[type=bottom]")
    slab_top = visual_shape_for_state("minecraft:oak_slab[type=top]")
    slab_double = visual_shape_for_state("minecraft:oak_slab[type=double]")
    assert slab_bottom.face_pixel_count("down") == 256
    assert slab_bottom.face_pixel_count("up") == 0
    for side in ("north", "south", "west", "east"):
        assert slab_bottom.face_pixel_count(side) == 128
        assert slab_bottom.face_area(side) == pytest.approx(0.5)
        assert contact_pixels(slab_bottom, side, full) == 128
        assert contact_area(slab_bottom, side, full) == pytest.approx(0.5)
        # 下ハーフと上ハーフの側面は重ならないため 0px
        assert contact_pixels(slab_bottom, side, slab_top) == 0
    assert slab_double.face_pixel_count("north") == 256

    # 階段側面 L 字 = 192px (0.75)
    stair_e = visual_shape_for_state("minecraft:oak_stairs[facing=east,half=bottom,shape=straight]")
    assert stair_e.face_pixel_count("down") == 256
    assert stair_e.face_pixel_count("up") == 128
    assert stair_e.face_pixel_count("east") == 256
    assert stair_e.face_pixel_count("west") == 128
    assert stair_e.face_pixel_count("north") == 192
    assert stair_e.face_area("north") == pytest.approx(0.75)
    assert stair_e.face_pixel_count("south") == 192
    assert contact_pixels(stair_e, "north", full) == 192
    assert contact_area(stair_e, "north", full) == pytest.approx(0.75)

    # 背中合わせ・非重畳の階段対向面 = 0px（水平・鉛直ともに検証）
    stair_w_bottom = visual_shape_for_state(
        "minecraft:oak_stairs[facing=west,half=bottom,shape=straight]"
    )
    stair_e_top = visual_shape_for_state(
        "minecraft:oak_stairs[facing=east,half=top,shape=straight]"
    )
    # 水平対向: stair_w_bottom の east 面は y=[0..8]、stair_e_top の west 面は y=[8..16] -> 0px
    assert contact_pixels(stair_w_bottom, "east", stair_e_top) == 0
    assert contact_area(stair_w_bottom, "east", stair_e_top) == pytest.approx(0.0)
    # 鉛直対向: stair_w_bottom の up 面は x=[0..8]、stair_e_top の down 面は x=[8..16] -> 0px
    assert contact_pixels(stair_w_bottom, "up", stair_e_top) == 0

    # トラップドア小口 (厚さ 3px) = 48px (0.1875)
    td_closed = visual_shape_for_state(
        "minecraft:spruce_trapdoor[facing=north,half=bottom,open=false]"
    )
    assert td_closed.face_pixel_count("down") == 256
    assert td_closed.face_pixel_count("up") == 0
    for side in ("north", "south", "west", "east"):
        assert td_closed.face_pixel_count(side) == 48
        assert td_closed.face_area(side) == pytest.approx(0.1875)
        assert contact_pixels(td_closed, side, full) == 48

    td_open_s = visual_shape_for_state(
        "minecraft:spruce_trapdoor[facing=south,half=bottom,open=true]"
    )
    assert td_open_s.face_pixel_count("north") == 256
    assert td_open_s.face_pixel_count("east") == 48
    assert td_open_s.face_area("east") == pytest.approx(0.1875)

    # 板ガラス (幅 2px) = 32px (0.125)
    pane = visual_shape_for_state(
        "minecraft:glass_pane[east=true,north=false,south=false,west=true]"
    )
    assert pane.face_pixel_count("east") == 32
    assert pane.face_area("east") == pytest.approx(0.125)
    assert pane.face_pixel_count("west") == 32
    assert pane.face_pixel_count("north") == 0
    assert pane.face_pixel_count("south") == 0
    assert contact_pixels(pane, "east", full) == 32
    assert contact_area(pane, "east", full) == pytest.approx(0.125)

    # 空気 = 0px
    air = visual_shape_for_state("minecraft:air")
    assert all(air.face_pixel_count(f) == 0 for f in FACE_ORDER)

    # BlockVisualShape JSON シリアライズ往復
    rt = BlockVisualShape.from_dict(stair_e.to_dict())
    assert rt.state_key == stair_e.state_key
    assert np.array_equal(rt.vis_face16, stair_e.vis_face16)
    assert rt.vis_boxes16 == stair_e.vis_boxes16


def test_visual_shape_rotation_and_mirror_exact_equivalence() -> None:
    """90度回転および X/Y/Z 鏡映で transform_visual_shape と apply_state の visFace16 が完全一致する。"""
    sample_states = [
        "minecraft:oak_stairs[facing=east,half=bottom,shape=straight]",
        "minecraft:oak_stairs[facing=north,half=bottom,shape=outer_left]",
        "minecraft:oak_stairs[facing=south,half=top,shape=inner_right]",
        "minecraft:oak_slab[type=bottom]",
        "minecraft:spruce_trapdoor[facing=west,half=top,open=true]",
        "minecraft:spruce_trapdoor[facing=north,half=bottom,open=false]",
        "minecraft:glass_pane[east=true,north=true,south=false,west=false]",
        "minecraft:oak_fence[east=true,north=true,south=false,west=false]",
        "minecraft:cobblestone_wall[east=low,north=tall,south=none,up=true,west=none]",
        "minecraft:oak_door[facing=east,half=lower,hinge=left,open=true]",
        "minecraft:oak_door[facing=south,half=upper,hinge=right,open=false]",
    ]

    transforms = [
        Transform.rotation(90, Vec3(0, 0, 0)),
        Transform.rotation(180, Vec3(0, 0, 0)),
        Transform.rotation(270, Vec3(0, 0, 0)),
        Transform.mirror("x", 0.0),
        Transform.mirror("z", 0.0),
    ]

    for spec in sample_states:
        state = BlockState.parse(spec)
        shape = visual_shape_for_state(state)
        for tr in transforms:
            expected_state = tr.apply_state(state)
            expected_shape = visual_shape_for_state(expected_state)
            transformed_shape = transform_visual_shape(shape, tr, state_key=expected_state.to_string())
            assert np.array_equal(transformed_shape.vis_face16, expected_shape.vis_face16), (
                f"mismatch for {spec} under {tr.rows} -> {expected_state}"
            )

    # Y 軸鏡映（上下反転）を階段・ハーフ・閉じトラップドアで検証
    y_mirror = Transform.mirror("y", 0.0)
    for spec in (
        "minecraft:oak_stairs[facing=north,half=bottom,shape=outer_left]",
        "minecraft:oak_slab[type=bottom]",
        "minecraft:spruce_trapdoor[facing=east,half=bottom,open=false]",
    ):
        state = BlockState.parse(spec)
        expected = visual_shape_for_state(y_mirror.apply_state(state))
        actual = transform_visual_shape(visual_shape_for_state(state), y_mirror)
        assert np.array_equal(actual.vis_face16, expected.vis_face16)


def test_representative_visual_shapes_coverage() -> None:
    table = representative_visual_shapes()
    assert len(table) >= 30
    required_keys = (
        "minecraft:stone_bricks",
        "minecraft:cobblestone",
        "minecraft:oak_log[axis=y]",
        "minecraft:oak_planks",
        "minecraft:andesite",
        "minecraft:deepslate_bricks",
        "minecraft:oak_stairs[facing=north,half=bottom,shape=straight]",
        "minecraft:oak_stairs[facing=east,half=top,shape=outer_right]",
        "minecraft:oak_stairs[facing=west,half=bottom,shape=inner_left]",
        "minecraft:oak_slab[type=bottom]",
        "minecraft:oak_slab[type=top]",
        "minecraft:oak_slab[type=double]",
        "minecraft:spruce_trapdoor[facing=south,half=bottom,open=true]",
        "minecraft:glass_pane[east=true,north=false,south=false,west=true]",
        "minecraft:oak_fence[east=true,north=false,south=false,west=true]",
        "minecraft:cobblestone_wall[east=low,north=none,south=none,up=true,west=low]",
        "minecraft:oak_door[facing=north,half=lower,hinge=left,open=false]",
        "minecraft:torch",
        "minecraft:lantern[hanging=true]",
        "minecraft:white_carpet",
        "minecraft:air",
    )
    for key in required_keys:
        assert key in table, f"missing representative shape: {key}"


def test_blockdata_jar_and_reports_pipeline_with_synthetic_jars(tmp_path: Path) -> None:
    # 1. reports.py: convert_blocks & read_data_version
    blocks_json = tmp_path / "blocks.json"
    blocks_json.write_text(
        json.dumps(
            {
                "minecraft:oak_slab": {
                    "properties": {"type": ["top", "bottom", "double"]},
                    "states": [
                        {"properties": {"type": "top"}},
                        {"properties": {"type": "bottom"}, "default": True},
                    ],
                }
            }
        ),
        encoding="utf-8",
    )
    converted = convert_blocks(blocks_json)
    assert converted["minecraft:oak_slab"]["default"] == {"type": "bottom"}

    server_jar = tmp_path / "server-26.4.1.jar"
    with ZipFile(server_jar, "w") as zf:
        zf.writestr("version.json", json.dumps({"world_version": DEFAULT_DATA_VERSION}))
        zf.writestr("data/minecraft/tags/block/sample.json", b'{"values":[]}')
    assert read_data_version(server_jar) == 5141
    assert "data/minecraft/tags/block/sample.json" in read_server_entries(server_jar, "data/")

    # 2. client JAR からのモデル継承・x/y 回転・variants/multipart 抽出
    client_jar = tmp_path / "client-26.4.1.jar"
    models = {
        "base_stairs": {
            "elements": [
                {"from": [0, 0, 0], "to": [16, 8, 16]},
                {"from": [8, 8, 0], "to": [16, 16, 16]},
            ]
        },
        "oak_stairs": {"parent": "minecraft:block/base_stairs"},
        "pane_post": {"elements": [{"from": [7, 0, 7], "to": [9, 16, 9]}]},
        "pane_side": {"elements": [{"from": [7, 0, 0], "to": [9, 16, 8]}]},
    }
    assert len(resolve_model_elements("minecraft:block/oak_stairs", models)) == 2
    direct = extract_visual_shape_from_elements(
        "minecraft:oak_stairs[facing=north,half=bottom,shape=straight]",
        models["base_stairs"]["elements"],
        rot_y=270,
    )
    assert np.array_equal(
        direct.vis_face16,
        visual_shape_for_state("minecraft:oak_stairs[facing=north,half=bottom,shape=straight]").vis_face16,
    )

    with ZipFile(client_jar, "w") as zf:
        for mid, payload in models.items():
            zf.writestr(f"assets/minecraft/models/block/{mid}.json", json.dumps(payload))
        zf.writestr(
            "assets/minecraft/blockstates/oak_stairs.json",
            json.dumps(
                {
                    "variants": {
                        "facing=north,half=bottom,shape=straight": {
                            "model": "minecraft:block/oak_stairs",
                            "y": 270,
                        }
                    }
                }
            ),
        )
        zf.writestr(
            "assets/minecraft/blockstates/glass_pane.json",
            json.dumps(
                {
                    "multipart": [
                        {"apply": {"model": "minecraft:block/pane_post"}},
                        {
                            "when": {"east": "true"},
                            "apply": {"model": "minecraft:block/pane_side", "y": 90},
                        },
                        {
                            "when": {"west": "true"},
                            "apply": {"model": "minecraft:block/pane_side", "y": 270},
                        },
                    ]
                }
            ),
        )

    assert "assets/minecraft/blockstates/oak_stairs.json" in read_client_entries(
        client_jar, "assets/minecraft/blockstates/"
    )
    loaded = load_visual_shapes_from_client_jar(
        client_jar,
        [
            "minecraft:oak_stairs[facing=north,half=bottom,shape=straight]",
            "minecraft:glass_pane[east=true,north=false,south=false,west=true]",
        ],
    )
    assert np.array_equal(
        loaded["minecraft:oak_stairs[facing=north,half=bottom,shape=straight]"].vis_face16,
        visual_shape_for_state("minecraft:oak_stairs[facing=north,half=bottom,shape=straight]").vis_face16,
    )
    assert np.array_equal(
        loaded["minecraft:glass_pane[east=true,north=false,south=false,west=true]"].vis_face16,
        visual_shape_for_state("minecraft:glass_pane[east=true,north=false,south=false,west=true]").vis_face16,
    )


# ---------------------------------------------------------------------------
# 3. 小住宅リファレンス fixture（正常・欠陥）整合・往復・不変 sourceId テスト
# ---------------------------------------------------------------------------


def _grounded_components_via_contact(vol) -> list[set[Vec3]]:
    """VisualShape の厳密面接触 (contact_pixels > 0) による連結成分を列挙する。"""
    shapes = {pos: visual_shape_for_state(state) for pos, state in vol}
    visited: set[Vec3] = set()
    components: list[set[Vec3]] = []
    for start in shapes:
        if start in visited:
            continue
        comp: set[Vec3] = set()
        queue = deque([start])
        visited.add(start)
        while queue:
            cur = queue.popleft()
            comp.add(cur)
            cur_shape = shapes[cur]
            for face, delta in DIRECTIONS.items():
                nxt = cur + delta
                if nxt in visited or nxt not in shapes:
                    continue
                if contact_pixels(cur_shape, face, shapes[nxt]) > 0:
                    visited.add(nxt)
                    queue.append(nxt)
        components.append(comp)
    return components


def test_normal_small_house_integrity_and_json_fixture_sync(tmp_path: Path) -> None:
    normal = build_normal_small_house()
    assert normal.minecraft_version == "26.4.1"
    assert normal.data_version == 5141
    assert normal.expected_report.passed
    assert len(normal.expected_report.violations) == 0

    # 全配置セルが不変 sourceId を持つ
    for pos, _ in normal.volume:
        sid = normal.volume.source_id_at(pos)
        assert sid is not None and sid.startswith("cottage.")

    # 全ブロックが y=0 基礎から単一の面接触連結成分として接地（浮遊・斜め辺接触 0 件）
    components = _grounded_components_via_contact(normal.volume)
    assert len(components) == 1
    assert any(pos.y == 0 for pos in components[0])

    # 玄関扉クリアランスに侵入ブロック 0 件
    for box in (DOOR_EXTERIOR_CLEARANCE, DOOR_INTERIOR_CLEARANCE):
        for x in range(box.min.x, box.max.x + 1):
            for y in range(box.min.y, box.max.y + 1):
                for z in range(box.min.z, box.max.z + 1):
                    assert normal.volume.get(Vec3(x, y, z)) is None

    # 屋根裏打ちセルが存在しピンホール 0 件
    assert normal.volume.get(Vec3(4, 6, 5)) is not None

    # .schem / .litematic 往復互換
    schem_path = tmp_path / "normal_small_house.schem"
    lite_path = tmp_path / "normal_small_house.litematic"
    origin = normal.bounds.min
    export_schem(normal.volume, schem_path, origin=origin)
    export_litematic(normal.volume, lite_path, name="normal_small_house", origin=origin)

    imp_s = read_schematic(schem_path, strict=True)
    imp_l = read_schematic(lite_path, strict=True)
    assert imp_s.data_version == 5141
    assert imp_l.data_version == 5141
    assert len(imp_s.volume) == len(normal.volume)
    assert len(imp_l.volume) == len(normal.volume)
    for pos, state in normal.volume:
        rel = pos - origin
        assert imp_s.volume.get(rel) == state
        assert imp_l.volume.get(rel) == state

    # リポジトリ内の静的 JSON fixture と完全一致
    saved_path = FIXTURE_DIR / "normal_small_house.json"
    assert saved_path.is_file()
    loaded = load_small_house_fixture(saved_path)
    assert loaded.to_dict() == normal.to_dict()


def test_defective_small_house_source_id_immutability_and_four_defects(tmp_path: Path) -> None:
    normal = build_normal_small_house()
    defective = build_defective_small_house()

    assert defective.minecraft_version == "26.4.1"
    assert defective.data_version == 5141
    assert not defective.expected_report.passed
    assert [v.badge for v in defective.expected_report.violations] == ["V1", "V2", "V3", "V4"]
    assert [v.code for v in defective.expected_report.violations] == [
        "UNGROUNDED_COMPONENT",
        "EDGE_OR_POINT_ONLY_CONTACT",
        "ENVELOPE_GAP",
        "CLEARANCE_INTRUSION",
    ]

    # 既存セルの sourceId 不変性（欠陥追加・削除で再採番されない）
    for pos, state in normal.volume:
        if pos == Vec3(4, 6, 5):
            assert defective.volume.get(pos) is None  # V3 で欠落させた裏打ちセル
            continue
        assert defective.volume.get(pos) == state
        assert defective.volume.source_id_at(pos) == normal.volume.source_id_at(pos)

    # V1: 空中浮遊ブロック塊は地盤非連結
    components = _grounded_components_via_contact(defective.volume)
    ungrounded = [comp for comp in components if not any(p.y == 0 for p in comp)]
    v1_cells = set(defective.expected_report.violations[0].cells)
    assert v1_cells in ungrounded

    # V2: 擬似浮遊軒階段は 6 近傍面接触 0px だが 26 近傍（斜め辺）に非空気セルを持つ
    v2_pos = defective.expected_report.violations[1].cells[0]
    v2_shape = visual_shape_for_state(defective.volume.get(v2_pos))  # type: ignore[arg-type]
    for face, delta in DIRECTIONS.items():
        nbr = defective.volume.get(v2_pos + delta)
        if nbr is not None:
            assert contact_pixels(v2_shape, face, visual_shape_for_state(nbr)) == 0
    has_diagonal_neighbor = any(
        defective.volume.get(v2_pos + Vec3(dx, dy, dz)) is not None
        for dx in (-1, 0, 1)
        for dy in (-1, 0, 1)
        for dz in (-1, 0, 1)
        if abs(dx) + abs(dy) + abs(dz) >= 2
    )
    assert has_diagonal_neighbor

    # V3: 屋根裏打ち欠落セルが空気、隣接する上下屋根階段は存在
    v3_pos = defective.expected_report.violations[2].cells[0]
    assert defective.volume.get(v3_pos) is None
    assert defective.volume.get(Vec3(4, 6, 6)) is not None
    assert defective.volume.get(Vec3(4, 7, 5)) is not None

    # V4: 玄関扉内側クリアランスに侵入ブロックが存在
    v4_pos = defective.expected_report.violations[3].cells[0]
    assert DOOR_INTERIOR_CLEARANCE.contains(v4_pos)
    assert defective.volume.get(v4_pos) == BlockState.parse("minecraft:cobblestone")

    # .schem / .litematic 往復互換
    schem_path = tmp_path / "defective_small_house.schem"
    lite_path = tmp_path / "defective_small_house.litematic"
    origin = defective.bounds.min
    export_schem(defective.volume, schem_path, origin=origin)
    export_litematic(defective.volume, lite_path, name="defective_small_house", origin=origin)
    assert len(read_schematic(schem_path, strict=True).volume) == len(defective.volume)
    assert len(read_schematic(lite_path, strict=True).volume) == len(defective.volume)

    # リポジトリ内の静的 JSON fixture と完全一致
    saved_path = FIXTURE_DIR / "defective_small_house.json"
    assert saved_path.is_file()
    loaded = load_small_house_fixture(saved_path)
    assert loaded.to_dict() == defective.to_dict()
