"""WF-15a 最重要 E2E 結合テスト: IR コンパイラ + 検証エンジン + Playwright Viewer + MCP 視覚修正ループ。"""

from __future__ import annotations

import base64
import json
from io import BytesIO
from pathlib import Path
from typing import Any

import pytest
from mcp.types import ImageContent, TextContent
from PIL import Image

from worldforge.ir import AUTHORING_IR_VERSION, compile_authoring_ir
from worldforge.mcp import (
    SUPPORTED_VLM_PROVIDERS,
    BlindGenerationContractViolation,
    WorldForgeService,
    adapt_tool_result_for_vlm,
    assert_images_adapted,
    create_mcp_server,
    evaluate_l3_ingestion,
)
from worldforge.storage.importers import read_schematic
from worldforge.verify import VerificationEngine


def _normal_cottage_ir() -> dict[str, Any]:
    """窓・扉・柱頭・持ち送り・裏打ち切妻屋根・天井ランタン・床暖炉を備えた正常小住宅 IR。"""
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


def _defective_cottage_ir() -> dict[str, Any]:
    """床暖炉を玄関扉内側クリアランス (u=4, v=1 -> z=5) へ配置した欠陥小住宅 IR。"""
    ir = _normal_cottage_ir()
    for part in ir["buildings"][0]["stories"][0]["parts"]:
        if part["type"] == "prop.hearth_assembly":
            part["v"] = 1
    return ir


def _part_source_ids(service: WorldForgeService, build_id: str) -> list[str]:
    state = service.state_store.load(build_id)
    assert state is not None
    ids: list[str] = []
    for building in state.ir["buildings"]:
        for story in building["stories"]:
            ids.extend(p["sourceId"] for p in story["parts"])
        if building.get("roof") is not None:
            ids.extend(p["sourceId"] for p in building["roof"].get("parts", ()))
    return ids


def test_m1a_normal_cottage_ir_passes_verification_with_zero_false_positives() -> None:
    """正常小住宅 Authoring IR が VerificationEngine で誤検出 0 件 (passed == True) になること。"""
    result = compile_authoring_ir(_normal_cottage_ir())
    clearances = [(c.owner_id, c.kind, c.bounds) for c in result.clearances]
    engine = VerificationEngine()
    report = engine.verify(
        result.volume,
        build_id="normal_cottage_check",
        revision=1,
        ground_y=0,
        clearances=clearances,
    )
    assert report.passed, [v.to_dict() for v in report.violations]
    assert report.error_count == 0
    assert report.violations == ()


def test_m1a_mcp_visual_fix_loop_end_to_end(tmp_path: Path) -> None:
    """隣接 Stage 遷移（飛び越し拒否・未確定 export 拒否含む）→ 欠陥検出 → 実画像 L1/L2 → 部分パッチ → 確定 → .schem 出力。"""
    service = WorldForgeService(tmp_path / "state")
    mcp_server = create_mcp_server(service=service)
    assert mcp_server.name == "worldforge"

    # 1. structural_frame から開始し、隣接 Stage 遷移と飛び越し/未確定 export 拒否を実証する
    composed = service.compose_scene(
        _defective_cottage_ir(),
        build_id="cottage_loop",
        target_stage="structural_frame",
    )
    assert composed["buildId"] == "cottage_loop"
    assert composed["revision"] == 1
    assert composed["stage"] == "structural_frame"
    assert composed["report"]["summary"]["passed"] is True
    initial_part_ids = _part_source_ids(service, "cottage_loop")

    # 途中 Stage 飛び越し・非最終同一 Stage・未確定 export はいずれも拒否されること
    with pytest.raises(Exception, match="飛び越して"):
        service.advance_stage("cottage_loop", expected_revision=1, target_stage="openings_trims")
    with pytest.raises(Exception, match="非最終ステージ"):
        service.advance_stage("cottage_loop", expected_revision=1, target_stage="structural_frame")
    with pytest.raises(Exception, match="finalized"):
        service.export_build("cottage_loop", tmp_path / "out" / "early_blocked.schem")

    # structural_frame -> envelope_roof -> openings_trims -> props_weathering を実際に隣接遷移する
    rev = 1
    for next_stage in ("envelope_roof", "openings_trims", "props_weathering"):
        stage_insp = service.inspect_build("cottage_loop", stage_lock=True, synthetic=True)
        stage_payload = json.loads(stage_insp.content[0].text)
        assert stage_payload["l1Emitted"] is True
        assert all(lg["pendingChunkCount"] == 0 for lg in stage_payload["overlayLegends"])

        adv = service.advance_stage("cottage_loop", expected_revision=rev, target_stage=next_stage)
        rev = adv["revision"]
        assert adv["stage"] == next_stage
        assert adv["stageLocked"] is False
        assert adv["finalized"] is False

    # props_weathering 到達時に玄関扉クリアランス侵入 V1 が検出されること
    initial_report = adv["report"]
    assert not initial_report["summary"]["passed"]
    assert initial_report["summary"]["errorCount"] >= 1

    v1 = initial_report["violations"][0]
    assert v1["badge"] == "V1"
    assert v1["code"] == "CLEARANCE_INTRUSION"
    assert v1["sourceId"] is not None
    assert "hearth_assembly" in v1["sourceId"]
    assert v1["suggestedCamera"] is not None
    target_source_id = v1["sourceId"]

    # 欠陥残存中は最終確定・export ともに拒否されること
    with pytest.raises(Exception, match="未解決の error 違反"):
        service.advance_stage("cottage_loop", expected_revision=rev, target_stage="props_weathering")
    with pytest.raises(Exception, match="finalized"):
        service.export_build("cottage_loop", tmp_path / "out" / "error_blocked.schem")

    # 2. inspect_build(synthetic=True) で Playwright 実撮影し L1・pendingChunkCount==0・V1/[S1] を確認
    inspect_res = service.inspect_build("cottage_loop", synthetic=True)
    assert not getattr(inspect_res, "is_error", getattr(inspect_res, "isError", False))
    text_blocks = [b for b in inspect_res.content if isinstance(b, TextContent)]
    image_blocks = [b for b in inspect_res.content if isinstance(b, ImageContent)]
    assert len(text_blocks) == 1
    assert len(image_blocks) >= 1

    payload = json.loads(text_blocks[0].text)
    assert payload["l1Emitted"] is True
    assert payload["imageCount"] == len(image_blocks)
    legends = payload["overlayLegends"]
    assert len(legends) == len(image_blocks)
    assert all(lg["pendingChunkCount"] == 0 for lg in legends)

    # V1 バッジと [S1] 対象 sourceId ラベルが凡例に記録されていること
    first_legend = legends[0]
    assert any(
        b["badge"] == "V1" and b["sourceId"] == target_source_id
        for b in first_legend["badges"]
    )
    assert any(
        lbl["label"] == "[S1]" and lbl["sourceId"] == target_source_id
        for lbl in first_legend["sourceLabels"]
    )

    # 実 PNG バイナリのデコード検証
    raw_png = base64.b64decode(image_blocks[0].data)
    with Image.open(BytesIO(raw_png)) as img:
        assert img.format == "PNG"
        assert img.width == 640 and img.height == 480

    # StateStore の単一 InspectionState に L1 送出が記録されていること
    state_defective = service.state_store.load("cottage_loop", expected_revision=rev)
    assert state_defective is not None
    assert state_defective.inspection.revision == rev
    assert state_defective.inspection.l1_emitted is True
    assert len(state_defective.inspection.delivered_shots) == len(image_blocks)

    # 3. L2 アダプタ（gemini / anthropic / openai）変換検証＋画像破棄モックの反証テスト
    for provider in SUPPORTED_VLM_PROVIDERS:
        adapted = adapt_tool_result_for_vlm(inspect_res, provider)
        kept = assert_images_adapted(inspect_res, adapted, provider, expected_min_images=1)
        assert kept == len(image_blocks)

        # 画像を破棄したモックでは即座に BlindGenerationContractViolation が送出されること
        text_only_dropped = [
            part for part in adapted if not (
                "inline_data" in part
                or part.get("type") in ("image", "input_image")
            )
        ]
        with pytest.raises(BlindGenerationContractViolation):
            assert_images_adapted(inspect_res, text_only_dropped, provider, expected_min_images=1)

    # L3: 画像トークン内訳あり（>0 / ==0）および内訳非公開（unverified）の検証
    assert evaluate_l3_ingestion({"totalImageTokens": 512}).status == "verified"
    assert evaluate_l3_ingestion({"prompt_tokens": 1200}).status == "unverified"
    with pytest.raises(BlindGenerationContractViolation):
        evaluate_l3_ingestion({"totalImageTokens": 0})

    # 4. 凡例の target_source_id のみを指定して patch_scene_part で修正
    patched = service.patch_scene_part(
        "cottage_loop",
        expected_revision=rev,
        target_source_id=target_source_id,
        patch={"v": 5},
    )
    rev = patched["revision"]
    assert patched["changedBounds"] is not None
    assert patched["report"]["summary"]["passed"] is True
    assert patched["report"]["summary"]["errorCount"] == 0

    # 他の全 sourceId が一切再採番されず保持されていること
    assert _part_source_ids(service, "cottage_loop") == initial_part_ids

    # 修正後でも最終確定前は export_build が拒否されること
    with pytest.raises(Exception, match="finalized"):
        service.export_build("cottage_loop", tmp_path / "out" / "unfinalized_blocked.schem")

    # 5. ROI 再撮影（L1 記録）→ 同一 revision の Stage 確定差分撮影 → 最終 Stage 確定成功
    roi_res = service.inspect_build("cottage_loop", stage_lock=False, synthetic=True)
    roi_payload = json.loads(roi_res.content[0].text)
    assert roi_payload["l1Emitted"] is True
    assert "roi_changed_bounds" in roi_payload["deliveredShots"]
    assert all(lg["pendingChunkCount"] == 0 for lg in roi_payload["overlayLegends"])

    # Stage 確定に必要な必須視点の差分撮影（既存 revision の既撮影は再利用）
    lock_res = service.inspect_build("cottage_loop", stage_lock=True, synthetic=True)
    lock_payload = json.loads(lock_res.content[0].text)
    assert lock_payload["l1Emitted"] is True
    assert len(lock_payload["deliveredShots"]) <= 6
    assert all(lg["pendingChunkCount"] == 0 for lg in lock_payload["overlayLegends"])

    # 同一 revision で再呼出しすると全ショットがキャッシュ再利用（renderedShots == []）されること
    reused_res = service.inspect_build("cottage_loop", stage_lock=True, synthetic=True)
    reused_payload = json.loads(reused_res.content[0].text)
    assert reused_payload["summary"]["renderedShots"] == []
    assert len(reused_payload["summary"]["reusedShots"]) == len(lock_payload["deliveredShots"])

    advanced = service.advance_stage(
        "cottage_loop",
        expected_revision=rev,
        target_stage="props_weathering",
    )
    assert advanced["revision"] == rev + 1
    assert advanced["stage"] == "props_weathering"
    assert advanced["finalized"] is True
    assert advanced["stageLocked"] is True
    assert advanced["report"]["summary"]["errorCount"] == 0

    # 6. export_build で .schem (MC 26.4.1 / DataVersion 5139) を出力し往復一致を確認
    schem_path = tmp_path / "out" / "cottage_fixed.schem"
    exported = service.export_build("cottage_loop", schem_path, format="schem")
    assert exported["minecraftVersion"] == "26.4.1"
    assert exported["dataVersion"] == 5139
    assert schem_path.is_file() and schem_path.stat().st_size > 0

    reimported = read_schematic(schem_path, strict=True)
    assert reimported.data_version == 5139
    assert len(reimported.volume) == exported["blockCount"]

    expected_vol = compile_authoring_ir(_normal_cottage_ir()).volume
    assert len(reimported.volume) == len(expected_vol)
    for pos, state in expected_vol:
        assert reimported.volume.get(pos - reimported.offset) == state
