"""M0 エンドツーエンド結合検証: 共通小住宅 fixture -> scene.json.gz -> ヘッドレス撮影。"""

from __future__ import annotations

import gzip
import json
from pathlib import Path

from PIL import Image

from worldforge.contracts.fixtures import load_small_house_fixture
from worldforge.model.vec import AABB, Vec3
from worldforge.render.headless import ShotSpec, render_shots, shot_from_contract
from worldforge.render.scene import export_scene

FIXTURE_DIR = Path(__file__).resolve().parents[1] / "fixtures" / "small_house"
NORMAL_FIXTURE_PATH = FIXTURE_DIR / "normal_small_house.json"
DEFECTIVE_FIXTURE_PATH = FIXTURE_DIR / "defective_small_house.json"


def _inspect_png_colors(png_path: Path, width: int, height: int) -> dict[tuple[int, int, int], int]:
    assert png_path.is_file()
    assert png_path.stat().st_size > 0
    with Image.open(png_path) as image:
        assert image.size == (width, height)
        colors = image.convert("RGB").getcolors(width * height)
        assert colors is not None
        return {color: count for count, color in colors}


def _assert_building_rendered(counts: dict[tuple[int, int, int], int]) -> None:
    # 単色ベタ塗りではなく、市松・陰影を含む複数色の建物画素が十分描画されていること
    assert len(counts) >= 8
    warm_block_pixels = sum(
        n for (r, g, b), n in counts.items() if r > g > b and b > 40
    )
    assert warm_block_pixels > 1000


def test_m0_normal_small_house_end_to_end_render(tmp_path: Path) -> None:
    """正常小住宅 fixture を立面・斜俯瞰・XYZ 断面・仰角軒下で撮影し M0 ゲートを検証する。"""
    fixture = load_small_house_fixture(NORMAL_FIXTURE_PATH)
    assert fixture.minecraft_version == "26.4.1"
    assert fixture.expected_report.passed

    scene_bytes = export_scene(fixture.volume)
    scene_doc = json.loads(gzip.decompress(scene_bytes))
    assert scene_doc["minecraftVersion"] == "26.4.1"
    exported_sources = {entry["sourceId"] for entry in scene_doc["sources"]}
    assert set(fixture.source_ids).issubset(exported_sources)

    tracked_sources = [
        "cottage.foundation",
        "cottage.s1.walls.south",
        "cottage.roof.gable",
    ]
    expected_labels = [
        {"label": f"[S{idx}]", "sourceId": sid}
        for idx, sid in enumerate(tracked_sources, start=1)
    ]

    # 契約 ShotSpec (south_elevation, eave_upward, section_z_mid) の変換接続も併用する
    contract_by_id = {shot.shot_id: shot for shot in fixture.recommended_shots}
    shots = [
        shot_from_contract(contract_by_id["south_elevation"], fixture.expected_report),
        ShotSpec(
            shot_id="orbit_south_east",
            revision=fixture.expected_report.revision,
            view="south_east",
            label_source_ids=tracked_sources,
        ),
        ShotSpec(
            shot_id="section_x_mid",
            revision=fixture.expected_report.revision,
            view="east",
            clip_box=AABB(Vec3(-1, 0, -1), Vec3(4, 10, 8)),
            label_source_ids=tracked_sources,
        ),
        ShotSpec(
            shot_id="section_y_floor1",
            revision=fixture.expected_report.revision,
            view="top",
            clip_box=AABB(Vec3(-1, 0, -1), Vec3(9, 2, 8)),
            label_source_ids=["cottage.foundation", "cottage.s1.walls.south"],
        ),
        shot_from_contract(contract_by_id["section_z_mid"], fixture.expected_report),
        shot_from_contract(contract_by_id["eave_upward"], fixture.expected_report),
    ]

    width, height = 640, 480
    legends = render_shots(
        scene_bytes,
        shots,
        tmp_path,
        synthetic=True,
        width=width,
        height=height,
    )
    assert len(legends) == len(shots)

    for shot, legend in zip(shots, legends, strict=True):
        saved_legend = json.loads((tmp_path / f"{shot.shot_id}.json").read_text("utf-8"))
        assert saved_legend == legend
        assert legend["shotId"] == shot.shot_id
        assert legend["revision"] == fixture.expected_report.revision
        assert legend["pendingChunkCount"] == 0
        assert legend["badges"] == []

        counts = _inspect_png_colors(tmp_path / f"{shot.shot_id}.png", width, height)
        _assert_building_rendered(counts)

        if shot.shot_id in ("orbit_south_east", "section_x_mid"):
            assert legend["sourceLabels"] == expected_labels
            assert counts.get((125, 228, 255), 0) > 100
        elif shot.shot_id == "section_y_floor1":
            assert legend["sourceLabels"] == [
                {"label": "[S1]", "sourceId": "cottage.foundation"},
                {"label": "[S2]", "sourceId": "cottage.s1.walls.south"},
            ]
            assert counts.get((125, 228, 255), 0) > 100
        elif shot.shot_id in ("south_elevation", "section_z_mid"):
            assert len(legend["sourceLabels"]) > 0
            for idx, entry in enumerate(legend["sourceLabels"], start=1):
                assert entry["label"] == f"[S{idx}]"
                assert entry["sourceId"] in exported_sources
            assert counts.get((125, 228, 255), 0) > 100
        elif shot.shot_id == "eave_upward":
            assert legend["sourceLabels"] == []


def test_m0_defective_small_house_end_to_end_render(tmp_path: Path) -> None:
    """欠陥小住宅 fixture の 4 種違反 V1〜V4 オーバーレイとクローズアップ撮影を検証する。"""
    fixture = load_small_house_fixture(DEFECTIVE_FIXTURE_PATH)
    assert fixture.minecraft_version == "26.4.1"
    assert not fixture.expected_report.passed
    assert [v.badge for v in fixture.expected_report.violations] == ["V1", "V2", "V3", "V4"]

    scene_bytes = export_scene(fixture.volume)
    violations = list(fixture.expected_report.violations)
    v1 = violations[0]
    contract_by_id = {shot.shot_id: shot for shot in fixture.recommended_shots}

    shots = [
        ShotSpec(
            shot_id="defective_overview",
            revision=fixture.expected_report.revision,
            view="south_east",
            violations=violations,
        ),
        ShotSpec(
            shot_id="closeup_v1_floating_cluster",
            revision=fixture.expected_report.revision,
            view="south_east",
            bounds=v1.bounds,
            violations=[v1],
            label_source_ids=[v1.source_id] if v1.source_id is not None else [],
        ),
        shot_from_contract(
            contract_by_id["violation_v3_roof_pinhole"],
            fixture.expected_report,
        ),
    ]

    width, height = 640, 480
    legends = render_shots(
        scene_bytes,
        shots,
        tmp_path,
        synthetic=True,
        width=width,
        height=height,
    )
    assert len(legends) == len(shots)

    overview_legend, v1_legend, v3_legend = legends
    for shot, legend in zip(shots, legends, strict=True):
        saved_legend = json.loads((tmp_path / f"{shot.shot_id}.json").read_text("utf-8"))
        assert saved_legend == legend
        assert legend["shotId"] == shot.shot_id
        assert legend["revision"] == fixture.expected_report.revision
        assert legend["pendingChunkCount"] == 0

        counts = _inspect_png_colors(tmp_path / f"{shot.shot_id}.png", width, height)
        _assert_building_rendered(counts)
        # エラー違反バッジ赤 (#FF3B30) と sourceId ラベルシアン (#7DE4FF) が描画されていること
        assert counts.get((255, 59, 48), 0) > 100
        assert counts.get((125, 228, 255), 0) > 100

    # 全体撮影: V1〜V4 全バッジと対応 sourceId が正確に返る
    assert [b["badge"] for b in overview_legend["badges"]] == ["V1", "V2", "V3", "V4"]
    assert [b["violationId"] for b in overview_legend["badges"]] == [
        v.violation_id for v in violations
    ]
    assert [b["sourceId"] for b in overview_legend["badges"]] == [
        v.source_id for v in violations
    ]
    overview_label_sources = [entry["sourceId"] for entry in overview_legend["sourceLabels"]]
    for v in violations:
        assert v.source_id in overview_label_sources
    for idx, entry in enumerate(overview_legend["sourceLabels"], start=1):
        assert entry["label"] == f"[S{idx}]"

    # V1 クローズアップ: V1 バッジと対応 sourceId が正確に返る
    assert len(v1_legend["badges"]) == 1
    assert v1_legend["badges"][0]["badge"] == "V1"
    assert v1_legend["badges"][0]["violationId"] == "v1_floating_cluster"
    assert v1_legend["badges"][0]["sourceId"] == "cottage.defect.floating_cluster_1"
    assert v1_legend["sourceLabels"] == [
        {"label": "[S1]", "sourceId": "cottage.defect.floating_cluster_1"}
    ]

    # V3 契約ショット（clip_box + violation_ids=["v3_roof_pinhole"]）
    assert len(v3_legend["badges"]) == 1
    assert v3_legend["badges"][0]["badge"] == "V3"
    assert v3_legend["badges"][0]["violationId"] == "v3_roof_pinhole"
    assert v3_legend["badges"][0]["sourceId"] == "cottage.roof.backing"
    assert any(
        entry["sourceId"] == "cottage.roof.backing" for entry in v3_legend["sourceLabels"]
    )
