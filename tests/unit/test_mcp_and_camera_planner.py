"""WF-15a 単体テスト: ROI 優先カメラ計画器・L1/L2/L3 画像伝達契約・FastMCP ツール登録。"""

from __future__ import annotations

import base64
from io import BytesIO
from pathlib import Path

import pytest
from mcp.types import ImageContent, TextContent
from PIL import Image

from worldforge.contracts.types import SuggestedCamera, ViolationItem, ViolationReport
from worldforge.ir import (
    AUTHORING_IR_VERSION,
    TerrainSpec,
    compile_authoring_ir,
    generate_basic_terrain,
)
from worldforge.mcp import (
    BlindGenerationContractViolation,
    RenderedShotArtifact,
    WorldForgeService,
    adapt_tool_result_for_vlm,
    assert_images_adapted,
    build_l1_inspection_content,
    create_mcp_server,
    evaluate_l3_ingestion,
)
from worldforge.model.errors import WorldForgeError
from worldforge.model.vec import AABB, Vec3
from worldforge.render import plan_inspection_shots, required_stage_shot_ids
from worldforge.storage.state_store import RevisionConflict


def _tiny_png_bytes() -> bytes:
    buf = BytesIO()
    Image.new("RGB", (16, 16), "#7DE4FF").save(buf, format="PNG")
    return buf.getvalue()


def _make_sample_volume_and_report() -> tuple[object, ViolationReport]:
    ir = {
        "irVersion": AUTHORING_IR_VERSION,
        "buildings": [
            {
                "id": "cottage",
                "size": [9, 7],
                "stories": [{"id": "s1", "height": 4, "parts": []}],
                "roof": {"type": "gable", "axis": "x", "overhang": 1},
            }
        ],
    }
    vol = compile_authoring_ir(ir).volume
    v1 = ViolationItem(
        violation_id="v1_clearance_intrusion",
        badge="V1",
        code="CLEARANCE_INTRUSION",
        severity="error",
        source_id="cottage.s1.hearth_assembly_1",
        bounds=AABB(Vec3(4, 1, 5), Vec3(4, 1, 5)),
        cells=(Vec3(4, 1, 5),),
        message="door clearance intrusion",
        suggested_camera=SuggestedCamera(target=(4.5, 1.5, 5.5), position=(8.0, 3.0, 9.0)),
    )
    report = ViolationReport(build_id="b1", revision=1, violations=(v1,))
    return vol, report


def test_camera_planner_roi_and_stage_lock_dedup_and_limits() -> None:
    vol, report = _make_sample_volume_and_report()
    changed = AABB(Vec3(3, 1, 4), Vec3(5, 2, 5))

    # パッチ直後 (stage_lock=False): 違反 ROI + changed_bounds が最大 4 枚以内で計画される
    roi_shots = plan_inspection_shots(vol, report, changed_bounds=changed, stage_lock=False)
    assert 1 <= len(roi_shots) <= 4
    assert roi_shots[0].shot_id == "roi_v1_clearance_intrusion"
    assert roi_shots[1].shot_id == "roi_changed_bounds"

    # 同一 revision の既配信ショットは除外される
    dedup_roi = plan_inspection_shots(
        vol,
        report,
        changed_bounds=changed,
        stage_lock=False,
        delivered_shot_ids=("roi_v1_clearance_intrusion",),
    )
    assert [s.shot_id for s in dedup_roi] == ["roi_changed_bounds"]

    # Stage 確定時 (stage_lock=True): 不足必須視点のみ差分計画し max_shots <= 6 を守る
    req = required_stage_shot_ids("props_weathering")
    assert len(req) <= 6
    stage_shots = plan_inspection_shots(
        vol,
        report,
        stage_lock=True,
        delivered_shot_ids=(req[0], req[1]),
        max_shots=6,
        stage="props_weathering",
    )
    assert [s.shot_id for s in stage_shots] == list(req[2:])

    with pytest.raises(WorldForgeError):
        plan_inspection_shots(vol, report, max_shots=7)


def test_l1_l2_l3_image_contract(tmp_path: Path) -> None:
    png_path = tmp_path / "shot1.png"
    png_path.write_bytes(_tiny_png_bytes())

    content, hashes, delivered = build_l1_inspection_content(
        {"buildId": "b1", "revision": 1},
        [
            RenderedShotArtifact(
                shot_id="shot1",
                png_path=png_path,
                legend={"shotId": "shot1", "revision": 1, "pendingChunkCount": 0, "badges": [], "sourceLabels": []},
            )
        ],
    )
    assert isinstance(content[0], TextContent)
    assert isinstance(content[1], ImageContent)
    assert hashes["shot1"].startswith("sha256:")
    assert delivered == ["shot1"]

    # 空ファイルは L1 違反
    empty_png = tmp_path / "empty.png"
    empty_png.write_bytes(b"")
    with pytest.raises(BlindGenerationContractViolation):
        build_l1_inspection_content(
            {},
            [RenderedShotArtifact(shot_id="empty", png_path=empty_png, legend={})],
        )

    # L2 変換とプロバイダ別構造確認
    gem = adapt_tool_result_for_vlm(content, "gemini")
    assert assert_images_adapted(content, gem, "gemini") == 1
    assert gem[1]["inline_data"]["mime_type"] == "image/png"

    ant = adapt_tool_result_for_vlm(content, "anthropic")
    assert assert_images_adapted(content, ant, "anthropic") == 1
    assert ant[1]["source"]["type"] == "base64"

    oai = adapt_tool_result_for_vlm(content, "openai")
    assert assert_images_adapted(content, oai, "openai") == 1
    assert oai[1]["image_url"].startswith("data:image/png;base64,")

    # L3: Gemini prompt_tokens_details 形式と unverified 形式
    l3_gem = evaluate_l3_ingestion(
        {"prompt_tokens_details": [{"modality": "IMAGE", "token_count": 258}]}
    )
    assert l3_gem.status == "verified"
    assert l3_gem.image_tokens == 258

    l3_unv = evaluate_l3_ingestion(None)
    assert l3_unv.status == "unverified"
    assert l3_unv.image_tokens is None


def test_service_optimistic_lock_and_ir_terrain_export(tmp_path: Path) -> None:
    """WorldForgeService の楽観ロック競合検知と ir/__init__.py の terrain エクスポート統合を確認。"""
    service = WorldForgeService(tmp_path / "state")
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
                        "parts": [{"host": "south", "type": "opening.framed_door", "u": 4}],
                    }
                ],
                "roof": {"type": "gable", "axis": "x", "overhang": 1},
            }
        ],
    }
    res = service.compose_scene(ir, build_id="lock_test")
    assert res["revision"] == 1

    with pytest.raises(RevisionConflict):
        service.patch_scene_part("lock_test", expected_revision=0, target_source_id="cottage.s1.framed_door_1", patch={"u": 3})

    # FastMCP サーバーに 5 ツール全てが登録されていること
    mcp_server = create_mcp_server(service=service)
    tool_names = set(mcp_server._tool_manager._tools.keys())
    assert tool_names == {
        "compose_scene",
        "patch_scene_part",
        "inspect_build",
        "advance_stage",
        "export_build",
    }

    # Wave 1 統合: worldforge.ir から terrain 公開シンボルが直接インポート・実行できること
    field = generate_basic_terrain(TerrainSpec(kind="plain", size_x=8, size_z=8, size_y=12, seed=1))
    assert field.heights.shape == (8, 8)


def test_compose_scene_update_requires_expected_revision_and_preserves_source_ids(tmp_path: Path) -> None:
    """#9: 既存 build_id 更新時は expected_revision を必須とし、既存部品の sourceId を保持する。"""
    service = WorldForgeService(tmp_path / "state")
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

    r1 = service.compose_scene(ir, build_id="update_test")
    assert r1["revision"] == 1
    s1 = service.state_store.load("update_test")
    assert s1 is not None
    ids1 = [p["sourceId"] for p in s1.ir["buildings"][0]["stories"][0]["parts"]]
    assert ids1 == [
        "cottage.s1.framed_door_1",
        "cottage.s1.shuttered_window_2",
        "cottage.s1.shuttered_window_3",
    ]

    # expected_revision 未指定の既存更新は拒否
    with pytest.raises(WorldForgeError, match="expected_revision"):
        service.compose_scene(ir, build_id="update_test")

    # 不一致 expected_revision は RevisionConflict で拒否
    with pytest.raises(RevisionConflict):
        service.compose_scene(ir, build_id="update_test", expected_revision=0)

    # 同一 Authoring IR（ID 省略）を expected_revision=1 で再投入しても全 sourceId と nextPartSeq が保持される
    r2 = service.compose_scene(ir, build_id="update_test", expected_revision=1)
    assert r2["revision"] == 2
    s2 = service.state_store.load("update_test")
    assert s2 is not None
    ids2 = [p["sourceId"] for p in s2.ir["buildings"][0]["stories"][0]["parts"]]
    assert ids2 == ids1
    assert s2.next_part_seq == s1.next_part_seq

    # 2番目を削除し新規部品を追加しても、既存 ID は保持され削除 ID は再利用されない
    ir_mod = {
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
                            {"host": "north", "type": "opening.shuttered_window", "u": 3, "size": [3, 3]},
                            {"host": "east", "type": "opening.slit_window", "u": 3, "v": 1, "size": [1, 2]},
                        ],
                    }
                ],
                "roof": {"type": "gable", "axis": "x", "overhang": 1},
            }
        ],
    }
    r3 = service.compose_scene(ir_mod, build_id="update_test", expected_revision=2)
    assert r3["revision"] == 3
    s3 = service.state_store.load("update_test")
    assert s3 is not None
    ids3 = [p["sourceId"] for p in s3.ir["buildings"][0]["stories"][0]["parts"]]
    assert ids3 == [
        "cottage.s1.framed_door_1",
        "cottage.s1.shuttered_window_3",
        "cottage.s1.slit_window_4",
    ]


def test_advance_stage_rules_and_export_build_gate(tmp_path: Path) -> None:
    """#8: 隣接 Stage 遷移・飛び越し拒否・最終確定のみ finalized=True・export_build ゲートを検証する。"""
    from worldforge.mcp.image_contract import record_l1_delivery

    service = WorldForgeService(tmp_path / "state")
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
                        "parts": [{"host": "south", "type": "opening.framed_door", "u": 4}],
                    }
                ],
                "roof": {"type": "gable", "axis": "x", "overhang": 1},
            }
        ],
    }
    r1 = service.compose_scene(ir, build_id="stage_gate", target_stage="structural_frame")
    assert r1["revision"] == 1

    # 必須ショットを配信済みとして記録
    req_sf = required_stage_shot_ids("structural_frame")
    record_l1_delivery(
        service.state_store,
        "stage_gate",
        1,
        {sid: f"sha256:{sid}" for sid in req_sf},
        req_sf,
    )

    # 途中 Stage 飛び越し・非最終同一 Stage・後退はいずれも拒否
    with pytest.raises(WorldForgeError, match="飛び越して"):
        service.advance_stage("stage_gate", expected_revision=1, target_stage="openings_trims")
    with pytest.raises(WorldForgeError, match="非最終ステージ"):
        service.advance_stage("stage_gate", expected_revision=1, target_stage="structural_frame")
    with pytest.raises(WorldForgeError, match="後退"):
        service.advance_stage("stage_gate", expected_revision=1, target_stage="site_anchor")

    # 未確定状態では export_build が拒否される
    with pytest.raises(WorldForgeError, match="finalized"):
        service.export_build("stage_gate", tmp_path / "blocked.schem")

    # 隣接遷移直後は stageLocked=False, finalized=False
    adv = service.advance_stage("stage_gate", expected_revision=1, target_stage="envelope_roof")
    assert adv["revision"] == 2
    assert adv["stageLocked"] is False
    assert adv["finalized"] is False
    st2 = service.state_store.load("stage_gate")
    assert st2 is not None
    assert st2.metadata["stageLocked"] is False
    assert st2.metadata["finalized"] is False

    # 最終ステージまで隣接遷移して確定 -> export 成功 -> patch で確定解除
    for cur_rev, cur_stage, next_stage in (
        (2, "envelope_roof", "openings_trims"),
        (3, "openings_trims", "props_weathering"),
        (4, "props_weathering", "props_weathering"),
    ):
        reqs = required_stage_shot_ids(cur_stage)
        record_l1_delivery(
            service.state_store,
            "stage_gate",
            cur_rev,
            {sid: f"sha256:{sid}" for sid in reqs},
            reqs,
        )
        res = service.advance_stage("stage_gate", expected_revision=cur_rev, target_stage=next_stage)
        expected_final = cur_stage == "props_weathering" and next_stage == "props_weathering"
        assert res["finalized"] is expected_final
        assert res["stageLocked"] is expected_final

    out_path = tmp_path / "ok.schem"
    exported = service.export_build("stage_gate", out_path)
    assert out_path.is_file() and exported["blockCount"] > 0

    # patch_scene_part で確定が解除され export が再び拒否される
    service.patch_scene_part("stage_gate", expected_revision=5, target_source_id="cottage.s1.framed_door_1", patch={"u": 3})
    with pytest.raises(WorldForgeError, match="finalized"):
        service.export_build("stage_gate", tmp_path / "after_patch.schem")


def test_l2_assert_images_adapted_detects_duplicate_and_mime_substitution(tmp_path: Path) -> None:
    """#10: L2 検証が同一画像への置換や MIME 改変を検出して契約違反を送出する。"""
    buf_a = BytesIO()
    Image.new("RGB", (16, 16), "#FF0000").save(buf_a, format="PNG")
    buf_b = BytesIO()
    Image.new("RGB", (16, 16), "#0000FF").save(buf_b, format="PNG")
    p_a = tmp_path / "a.png"
    p_b = tmp_path / "b.png"
    p_a.write_bytes(buf_a.getvalue())
    p_b.write_bytes(buf_b.getvalue())

    content, _, _ = build_l1_inspection_content(
        {"buildId": "b1", "revision": 1},
        [
            RenderedShotArtifact(shot_id="a", png_path=p_a, legend={"shotId": "a"}),
            RenderedShotArtifact(shot_id="b", png_path=p_b, legend={"shotId": "b"}),
        ],
    )

    for provider in ("gemini", "anthropic", "openai"):
        adapted = adapt_tool_result_for_vlm(content, provider)
        assert assert_images_adapted(content, adapted, provider, expected_min_images=2) == 2

        # 異なる2画像を同一画像2枚へ置換 -> 契約違反
        duplicated = [adapted[0], adapted[1], adapted[1]]
        with pytest.raises(BlindGenerationContractViolation):
            assert_images_adapted(content, duplicated, provider, expected_min_images=2)

        # MIME 改変 -> 契約違反
        import copy

        bad_mime = copy.deepcopy(adapted)
        if provider == "gemini":
            bad_mime[1]["inline_data"]["mime_type"] = "image/jpeg"
        elif provider == "anthropic":
            bad_mime[1]["source"]["media_type"] = "image/jpeg"
        else:
            bad_mime[1]["image_url"] = bad_mime[1]["image_url"].replace("image/png", "image/jpeg", 1)
        with pytest.raises(BlindGenerationContractViolation):
            assert_images_adapted(content, bad_mime, provider, expected_min_images=2)


def test_record_l1_delivery_merges_inside_lock_without_losing_prior_shots(tmp_path: Path) -> None:
    """#11: ロック内差分マージにより同一 revision の連続・並行配信履歴が消失しない。"""
    from worldforge.mcp.image_contract import record_l1_delivery
    from worldforge.storage.state_store import BuildState, StateStore

    store = StateStore(tmp_path / "state")
    store.save(BuildState(build_id="merge_test", revision=1), expected_revision=0)

    u1 = record_l1_delivery(store, "merge_test", 1, {"shot_a": "sha256:aaa"}, ["shot_a"])
    assert u1.delivered_shots == ["shot_a"]
    assert u1.rendered_shots == {"shot_a": "sha256:aaa"}

    u2 = record_l1_delivery(store, "merge_test", 1, {"shot_b": "sha256:bbb"}, ["shot_b"])
    assert u2.delivered_shots == ["shot_a", "shot_b"]
    assert u2.rendered_shots == {"shot_a": "sha256:aaa", "shot_b": "sha256:bbb"}

    loaded = store.load("merge_test", expected_revision=1)
    assert loaded is not None
    assert loaded.inspection.delivered_shots == ["shot_a", "shot_b"]
    assert loaded.inspection.rendered_shots == {"shot_a": "sha256:aaa", "shot_b": "sha256:bbb"}
