"""WF-14b 単体テスト: Dijkstra 片持ち・スウィープ通行・意味/生存検証・累積 Stage 0〜4 ゲート・CLI ラッパー。"""

from __future__ import annotations

import json
import time
import tracemalloc
from io import BytesIO
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from worldforge.ir import AUTHORING_IR_VERSION, compile_authoring_ir
from worldforge.mcp import WorldForgeService
from worldforge.mcp.cli import main as cli_main
from worldforge.mcp.image_contract import record_l1_delivery
from worldforge.model import BlockState, Vec3
from worldforge.render import required_stage_shot_ids
from worldforge.storage import BlockVolume
from worldforge.verify import (
    VerificationEngine,
    analyze_cantilever,
    analyze_traversal,
    detect_cantilever_and_column_violations,
    detect_forbidden_blocks,
    detect_traversal_unreachable,
    detect_vanilla_survival_violations,
)


def _tiny_png_bytes() -> bytes:
    buf = BytesIO()
    Image.new("RGB", (16, 16), "#55AAFF").save(buf, format="PNG")
    return buf.getvalue()


# ---------------------------------------------------------------------------
# 1. Dijkstra 片持ち・スパン検査 & UNSUPPORTED_COLUMN
# ---------------------------------------------------------------------------


def test_dijkstra_cantilever_pass_overlimit_and_structural_corbel_extension() -> None:
    """一般梁 3 マス合格・4 マス超過・structural=true 持ち送り (重み 0.5) による延長合格を検証する。"""
    stone = BlockState.parse("minecraft:stone_bricks")
    oak = BlockState.parse("minecraft:oak_planks")
    corbel = BlockState.parse("minecraft:oak_stairs[facing=west,half=top,shape=straight]")

    # 3 マス片持ち (x=1..3): 距離 1.0, 2.0, 3.0 -> 既定上限 3.0 以内で合格
    vol_ok = BlockVolume()
    for y in range(4):
        vol_ok.set(Vec3(0, y, 0), stone, source_id="wall.pillar")
    for x in range(1, 4):
        vol_ok.set(Vec3(x, 3, 0), oak, source_id="beam.cantilever")

    analysis_ok = analyze_cantilever(vol_ok, ground_y=0)
    assert analysis_ok.overlimit_cells == ()
    assert float(analysis_ok.distances[analysis_ok.pos_to_index[Vec3(3, 3, 0)]]) == pytest.approx(3.0)
    assert detect_cantilever_and_column_violations(vol_ok, ground_y=0) == []

    # 4 マス片持ち (x=1..4): x=4 の距離 4.0 > 3.0 -> CANTILEVER_OVERLIMIT
    vol_over = BlockVolume()
    for pos, state in vol_ok:
        vol_over.set(pos, state, source_id=vol_ok.source_id_at(pos))
    vol_over.set(Vec3(4, 3, 0), oak, source_id="beam.cantilever")

    viols_over = detect_cantilever_and_column_violations(vol_over, ground_y=0)
    assert len(viols_over) == 1
    assert viols_over[0].code == "CANTILEVER_OVERLIMIT"
    assert viols_over[0].source_id == "beam.cantilever"
    assert viols_over[0].cells == (Vec3(4, 3, 0),)

    # 構造持ち送り (structural=true, 重み 0.5) を x=1, y=3 相当の付け根・持ち送りに配置 -> 4 マス目が 3.0 以内で合格
    vol_corbel = BlockVolume()
    for y in range(4):
        vol_corbel.set(Vec3(0, y, 0), stone, source_id="wall.pillar")
    # 壁脇の持ち送り (x=1, y=2) と梁付け根 (x=1, y=3) を structural 扱いにすると:
    # (0,2,0) -> (1,2,0): 0.5, (1,2,0) -> (1,3,0): 0.0, (1,3,0) -> (2,3,0): 0.5 (or 1.0)
    vol_corbel.set(Vec3(1, 2, 0), corbel, source_id="joint.beam_corbel_1")
    vol_corbel.set(Vec3(2, 2, 0), corbel, source_id="joint.beam_corbel_1")
    for x in range(1, 5):
        vol_corbel.set(Vec3(x, 3, 0), oak, source_id="beam.cantilever")

    analysis_corbel = analyze_cantilever(
        vol_corbel,
        ground_y=0,
        structural_source_ids={"joint.beam_corbel_1"},
    )
    assert float(analysis_corbel.distances[analysis_corbel.pos_to_index[Vec3(1, 2, 0)]]) == pytest.approx(0.5)
    assert float(analysis_corbel.distances[analysis_corbel.pos_to_index[Vec3(2, 2, 0)]]) == pytest.approx(1.0)
    assert float(analysis_corbel.distances[analysis_corbel.pos_to_index[Vec3(4, 3, 0)]]) == pytest.approx(3.0)
    assert detect_cantilever_and_column_violations(
        vol_corbel,
        ground_y=0,
        structural_source_ids={"joint.beam_corbel_1"},
    ) == []


def test_eave_cantilever_limit_and_unsupported_column() -> None:
    """屋根軒上限 (既定 2.0) 超過と、梁からぶら下がった柱の UNSUPPORTED_COLUMN 検出を検証する。"""
    stone = BlockState.parse("minecraft:stone_bricks")
    log_y = BlockState.parse("minecraft:oak_log[axis=y]")
    oak = BlockState.parse("minecraft:oak_planks")

    vol = BlockVolume()
    # 接地柱 (x=0, y=0..4)
    for y in range(5):
        vol.set(Vec3(0, y, 0), log_y, source_id="house.s1.frame.pillars")
    # 屋根軒 3 マス張出し (x=1..3, y=4) -> 軒上限 2.0 を超過 (x=3 が距離 3.0)
    for x in range(1, 4):
        vol.set(Vec3(x, 4, 0), oak, source_id="house.roof.eave")
    # 梁から下にぶら下がる無支持柱 (x=2, y=2..3) -> 接地連結は保つが直下 (y=1) が空気
    vol.set(Vec3(2, 3, 0), log_y, source_id="house.s1.hanging_column")
    vol.set(Vec3(2, 2, 0), log_y, source_id="house.s1.hanging_column")
    # 正常に基礎で支持された柱 (x=4, y=0..2)
    vol.set(Vec3(4, 0, 0), stone, source_id="house.foundation")
    vol.set(Vec3(4, 1, 0), log_y, source_id="house.s1.ok_pillar")
    vol.set(Vec3(4, 2, 0), log_y, source_id="house.s1.ok_pillar")

    viols = detect_cantilever_and_column_violations(vol, ground_y=0)
    by_code = {v.code: v for v in viols}
    assert "UNSUPPORTED_COLUMN" in by_code
    assert by_code["UNSUPPORTED_COLUMN"].source_id == "house.s1.hanging_column"
    assert set(by_code["UNSUPPORTED_COLUMN"].cells) == {Vec3(2, 2, 0), Vec3(2, 3, 0)}

    assert "CANTILEVER_OVERLIMIT" in by_code
    assert by_code["CANTILEVER_OVERLIMIT"].source_id == "house.roof.eave"
    assert by_code["CANTILEVER_OVERLIMIT"].cells == (Vec3(3, 4, 0),)


# ---------------------------------------------------------------------------
# 2. スウィープ通行性検査 (TRAVERSAL_UNREACHABLE)
# ---------------------------------------------------------------------------


def _build_two_story_stair_volume(*, add_low_ceiling: bool = False, add_fence_block: bool = False) -> BlockVolume:
    """1階玄関(開扉) → 直進＋コーナー階段 → 2階床へ至るテスト用 2階建て構造を構築する。"""
    vol = BlockVolume()
    stone = BlockState.parse("minecraft:stone_bricks")
    oak = BlockState.parse("minecraft:oak_planks")
    stair_e = BlockState.parse("minecraft:oak_stairs[facing=east,half=bottom,shape=straight]")
    stair_corner = BlockState.parse("minecraft:oak_stairs[facing=south,half=bottom,shape=outer_left]")
    stair_s = BlockState.parse("minecraft:oak_stairs[facing=south,half=bottom,shape=straight]")
    door_lo = BlockState.parse("minecraft:oak_door[facing=east,half=lower,hinge=left,open=false]")
    door_hi = BlockState.parse("minecraft:oak_door[facing=east,half=upper,hinge=left,open=false]")

    # 1階床 (y=0, x=0..5, z=0..3)
    for x in range(6):
        for z in range(4):
            vol.set(Vec3(x, 0, z), stone, source_id="b.s1.floor")

    # 玄関扉 (x=1, z=0, y=1..2) — 閉状態表記でも開状態衝突箱で通過可能
    vol.set(Vec3(1, 1, 0), door_lo, source_id="b.s1.door")
    vol.set(Vec3(1, 2, 0), door_hi, source_id="b.s1.door")

    # 階段: (2,1,0) 東昇り -> (3,2,0) コーナー -> (3,3,1) 南昇り -> 2階床 (3,3,2..3)
    vol.set(Vec3(2, 1, 0), stair_e, source_id="b.stairs")
    vol.set(Vec3(3, 2, 0), stair_corner, source_id="b.stairs")
    vol.set(Vec3(3, 3, 1), stair_s, source_id="b.stairs")
    for z in (2, 3):
        for x in (2, 3, 4):
            vol.set(Vec3(x, 3, z), oak, source_id="b.s2.floor")

    # オプション: 通路 (x=1, z=0) の先に高さ 1.5 マス天井 (y=2 に上ハーフ -> 空き高さ 1.5 < 1.8)
    if add_low_ceiling:
        vol.set(Vec3(0, 2, 0), BlockState.parse("minecraft:oak_slab[type=top]"), source_id="b.low_ceil")
        vol.set(Vec3(1, 3, 0), oak, source_id="b.ceil")
        # 階段手前の (2, 2, 0) 上空ではなく、玄関先 (x=0 -> x=1) の天井を低くする
        vol.set(Vec3(0, 2, 0), BlockState.parse("minecraft:oak_slab[type=top]"), source_id="b.low_ceil")

    # オプション: 2階手前 (3, 4, 2) に高さ 1.5 マスフェンスで遮断
    if add_fence_block:
        vol.set(
            Vec3(3, 4, 2),
            BlockState.parse("minecraft:oak_fence[east=true,north=false,south=false,west=true]"),
            source_id="b.s2.fence_blocker",
        )
        vol.set(
            Vec3(2, 4, 2),
            BlockState.parse("minecraft:oak_fence[east=true,north=false,south=false,west=true]"),
            source_id="b.s2.fence_blocker",
        )
        vol.set(
            Vec3(4, 4, 2),
            BlockState.parse("minecraft:oak_fence[east=true,north=false,south=false,west=true]"),
            source_id="b.s2.fence_blocker",
        )

    return vol


def test_sweep_traversal_stairs_open_door_and_second_floor_reachability() -> None:
    """開扉通過・直進/コーナー階段昇降で entryAnchor から 2階床へ到達合格する。"""
    vol = _build_two_story_stair_volume()
    entry = Vec3(0, 1, 0)
    target_f2 = Vec3(3, 4, 3)

    analysis = analyze_traversal(vol, entry_anchor=entry, targets=(target_f2,))
    assert analysis.unreachable_targets == ()
    assert Vec3(3, 3, 3) in analysis.reachable_support_cells
    assert detect_traversal_unreachable(vol, entry_anchor=entry, targets=(target_f2,)) == []


def test_sweep_rejects_half_width_corner_entry() -> None:
    vol = _build_two_story_stair_volume()
    # 西側の進入口を半分だけ塞ぐ向きに反転する。
    vol.set(Vec3(3, 2, 0), BlockState.parse("oak_stairs[facing=south,half=bottom,shape=outer_right]"))
    target = Vec3(3, 4, 3)
    result = analyze_traversal(vol, entry_anchor=Vec3(0, 1, 0), targets=(target,))
    assert result.unreachable_targets == (target,)


def test_sweep_traversal_blocked_by_low_1_5_ceiling_and_1_5_fence() -> None:
    """高さ 1.5 マスの天井および高さ 1.5 マスのフェンスで通行不可になることを検証する。"""
    stone = BlockState.parse("minecraft:stone_bricks")

    # 1. 高さ 1.5 マス天井 (床 y=0 上面 16、y=2 に上ハーフ -> 底面 40 -> 空き 24 = 1.5 マス < 1.8)
    vol_ceil = BlockVolume()
    for x in range(4):
        vol_ceil.set(Vec3(x, 0, 0), stone, source_id="corridor.floor")
    vol_ceil.set(Vec3(2, 2, 0), BlockState.parse("minecraft:oak_slab[type=top]"), source_id="corridor.low_ceil")

    viols_ceil = detect_traversal_unreachable(
        vol_ceil,
        entry_anchor=Vec3(0, 1, 0),
        targets=(Vec3(3, 1, 0),),
    )
    assert len(viols_ceil) == 1
    assert viols_ceil[0].code == "TRAVERSAL_UNREACHABLE"
    assert viols_ceil[0].cells == (Vec3(3, 1, 0),)

    # 2. 高さ 1.5 マスフェンスで 2階床への動線を遮断
    vol_fence = _build_two_story_stair_volume(add_fence_block=True)
    viols_fence = detect_traversal_unreachable(
        vol_fence,
        entry_anchor=Vec3(0, 1, 0),
        targets=(Vec3(3, 4, 3),),
    )
    assert len(viols_fence) == 1
    assert viols_fence[0].code == "TRAVERSAL_UNREACHABLE"
    assert viols_fence[0].cells == (Vec3(3, 4, 3),)


def test_sweep_traversal_excludes_m2_ladders() -> None:
    """はしご (M2 対象外) のみで繋いだ 2階床は M1 スウィープ通行では到達不能となる。"""
    vol = BlockVolume()
    stone = BlockState.parse("minecraft:stone_bricks")
    for x in range(3):
        vol.set(Vec3(x, 0, 0), stone, source_id="f1")
    for y in range(1, 4):
        vol.set(Vec3(2, y, 0), stone, source_id="wall")
        vol.set(Vec3(1, y, 0), BlockState.parse("minecraft:ladder[facing=west]"), source_id="ladder")
    vol.set(Vec3(2, 4, 0), stone, source_id="f2")

    viols = detect_traversal_unreachable(
        vol,
        entry_anchor=Vec3(0, 1, 0),
        targets=(Vec3(2, 5, 0),),
    )
    assert len(viols) == 1
    assert viols[0].code == "TRAVERSAL_UNREACHABLE"


# ---------------------------------------------------------------------------
# 3. Stage 0 contextPolicy & Stage 4 バニラ生存条件
# ---------------------------------------------------------------------------


def test_context_policy_detects_infested_and_excluded_blocks() -> None:
    """DEFAULT_EXCLUDE_TAGS (infested_stone, tnt, command_block 等) を FORBIDDEN_BLOCK_POLICY で検出する。"""
    vol = BlockVolume()
    vol.set(Vec3(0, 0, 0), BlockState.parse("minecraft:stone_bricks"), source_id="ok.wall")
    vol.set(Vec3(1, 0, 0), BlockState.parse("minecraft:infested_stone"), source_id="bad.infested")
    vol.set(Vec3(2, 0, 0), BlockState.parse("minecraft:tnt"), source_id="bad.hazard")
    vol.set(Vec3(3, 0, 0), BlockState.parse("minecraft:command_block"), source_id="bad.tech")

    viols = detect_forbidden_blocks(vol)
    by_sid = {v.source_id: v for v in viols}
    assert set(by_sid.keys()) == {"bad.infested", "bad.hazard", "bad.tech"}
    assert all(v.code == "FORBIDDEN_BLOCK_POLICY" for v in viols)
    assert "INFESTED" in by_sid["bad.infested"].message


def test_vanilla_survival_detects_unsupported_torch_carpet_and_door() -> None:
    """支持なし松明・壁付松明・カーペット・扉ペア欠落を VANILLA_SURVIVAL_VIOLATION として検出する。"""
    vol = BlockVolume()
    stone = BlockState.parse("minecraft:stone_bricks")
    vol.set(Vec3(0, 0, 0), stone, source_id="floor")
    vol.set(Vec3(0, 1, 0), BlockState.parse("minecraft:torch"), source_id="ok.torch")
    vol.set(Vec3(1, 0, 0), stone, source_id="floor")
    vol.set(Vec3(1, 1, 0), BlockState.parse("minecraft:white_carpet"), source_id="ok.carpet")

    # 違反群: 宙に浮く松明・壁なし壁付松明・宙に浮くカーペット・上半分欠落扉
    vol.set(Vec3(5, 3, 0), BlockState.parse("minecraft:torch"), source_id="bad.torch")
    vol.set(
        Vec3(6, 3, 0),
        BlockState.parse("minecraft:wall_torch[facing=east]"),
        source_id="bad.wall_torch",
    )
    vol.set(Vec3(7, 3, 0), BlockState.parse("minecraft:white_carpet"), source_id="bad.carpet")
    vol.set(Vec3(8, 0, 0), stone, source_id="floor")
    vol.set(
        Vec3(8, 1, 0),
        BlockState.parse("minecraft:oak_door[facing=north,half=lower,hinge=left,open=false]"),
        source_id="bad.half_door",
    )

    viols = detect_vanilla_survival_violations(vol)
    by_sid = {v.source_id: v for v in viols}
    assert set(by_sid.keys()) == {"bad.torch", "bad.wall_torch", "bad.carpet", "bad.half_door"}
    assert all(v.code == "VANILLA_SURVIVAL_VIOLATION" for v in viols)


# ---------------------------------------------------------------------------
# 4. 累積 Stage 0〜4 ゲート統合テスト
# ---------------------------------------------------------------------------


def test_cumulative_stage_0_to_4_gate_catches_earlier_stage_regressions() -> None:
    """Stage 3/4 の変更で Stage 0/1/2 の構造が壊れた場合に累積ゲートが確実に検出する。"""
    ir = {
        "irVersion": AUTHORING_IR_VERSION,
        "style": "medieval_cottage",
        "buildings": [
            {
                "id": "cottage",
                "size": [7, 7],
                "stories": [
                    {
                        "id": "s1",
                        "height": 4,
                        "parts": [
                            {"host": "south", "type": "opening.framed_door", "u": 3},
                        ],
                    }
                ],
                "roof": {"type": "gable", "axis": "x", "overhang": 1},
            }
        ],
    }
    compiled = compile_authoring_ir(ir, target_stage="props_weathering")
    engine = VerificationEngine()

    # 正常状態では全 Stage 通過
    clean = engine.verify(
        compiled.volume,
        build_id="cum_ok",
        revision=1,
        ground_y=0,
        clearances=[(c.owner_id, c.kind, c.bounds) for c in compiled.clearances],
        normalized_ir=compiled.normalized_ir,
        stage="props_weathering",
    )
    assert clean.passed is True

    # Stage 4 の編集で:
    # - Stage 0 違反: infested_stone を外壁に混入
    # - Stage 1 違反: 隅柱の直下基礎 (0, 0, 0) を削除して柱直下支持を破壊
    # - Stage 4 違反: 支持なしカーペットを空中に設置
    broken = BlockVolume()
    for pos, state in compiled.volume:
        if pos == Vec3(0, 0, 0):
            continue
        broken.set(pos, state, source_id=compiled.volume.source_id_at(pos))
    broken.set(Vec3(2, 2, 0), BlockState.parse("minecraft:infested_stone"), source_id="s4.bad_infested")
    broken.set(Vec3(3, 3, 3), BlockState.parse("minecraft:white_carpet"), source_id="s4.bad_carpet")

    # Stage 0 検証: FORBIDDEN_BLOCK_POLICY のみ検出
    r0 = engine.verify(
        broken,
        build_id="cum_bad",
        revision=2,
        ground_y=0,
        normalized_ir=compiled.normalized_ir,
        stage="site_anchor",
    )
    assert {v.code for v in r0.violations} == {"FORBIDDEN_BLOCK_POLICY"}

    # Stage 4 検証: Stage 0 + Stage 1 + Stage 4 の違反を累積一括検出
    r4 = engine.verify(
        broken,
        build_id="cum_bad",
        revision=2,
        ground_y=0,
        clearances=[(c.owner_id, c.kind, c.bounds) for c in compiled.clearances],
        normalized_ir=compiled.normalized_ir,
        stage="props_weathering",
    )
    codes = {v.code for v in r4.violations}
    assert "FORBIDDEN_BLOCK_POLICY" in codes
    assert "UNSUPPORTED_COLUMN" in codes
    assert "VANILLA_SURVIVAL_VIOLATION" in codes


# ---------------------------------------------------------------------------
# 5. CLI ラッパー × MCP WorldForgeService 単一 StateStore / InspectionState 往復テスト
# ---------------------------------------------------------------------------


def test_cli_shares_single_state_store_and_inspection_state_with_mcp_service(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """CLI と MCP WorldForgeService が同一 StateStore / InspectionState を共有して往復動作する。"""
    state_root = tmp_path / "shared_state"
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
    ir_file = tmp_path / "ir.json"
    ir_file.write_text(json.dumps(ir), encoding="utf-8")

    # 1. CLI compose (stage=props_weathering)
    rc = cli_main(
        [
            "--state-root",
            str(state_root),
            "compose",
            "--ir",
            str(ir_file),
            "--build-id",
            "cli_mcp_shared",
            "--target-stage",
            "props_weathering",
        ]
    )
    assert rc == 0
    compose_out = json.loads(capsys.readouterr().out)
    assert compose_out["buildId"] == "cli_mcp_shared"
    assert compose_out["revision"] == 1
    assert compose_out["report"]["summary"]["passed"] is True

    # 2. MCP WorldForgeService から同一 StateStore を参照
    service = WorldForgeService(state_root)
    loaded = service.state_store.load("cli_mcp_shared")
    assert loaded is not None
    assert loaded.revision == 1
    assert loaded.stage == "props_weathering"

    # 3. CLI inspect (render_shots をモックして高速 PNG 生成) -> 単一 InspectionState が更新される
    def _fake_render_shots(
        _scene_bytes: bytes,
        shots: Any,
        output_dir: Path,
        **_kwargs: Any,
    ) -> list[dict[str, Any]]:
        output_dir.mkdir(parents=True, exist_ok=True)
        legends: list[dict[str, Any]] = []
        for s in shots:
            (output_dir / f"{s.shot_id}.png").write_bytes(_tiny_png_bytes())
            legend = {
                "shotId": s.shot_id,
                "revision": s.revision,
                "pendingChunkCount": 0,
                "badges": [],
                "sourceLabels": [],
            }
            (output_dir / f"{s.shot_id}.json").write_text(json.dumps(legend), encoding="utf-8")
            legends.append(legend)
        return legends

    monkeypatch.setattr("worldforge.mcp.server.render_shots", _fake_render_shots)

    rc = cli_main(
        [
            "--state-root",
            str(state_root),
            "inspect",
            "--build-id",
            "cli_mcp_shared",
            "--stage-lock",
        ]
    )
    assert rc == 0
    inspect_out = json.loads(capsys.readouterr().out)
    assert inspect_out["imageCount"] >= 1
    assert inspect_out["inspection"]["l1Emitted"] is True

    # MCP 側で CLI が更新した単一 InspectionState をそのまま観測し、必須ショットを満たしていれば advance_stage できる
    st_after_cli = service.state_store.load("cli_mcp_shared")
    assert st_after_cli is not None
    assert st_after_cli.inspection.l1_emitted is True
    assert set(required_stage_shot_ids("props_weathering")).issubset(
        set(st_after_cli.inspection.delivered_shots)
    )

    # 4. CLI status / verify
    rc = cli_main(["--state-root", str(state_root), "status", "--build-id", "cli_mcp_shared"])
    assert rc == 0
    status_out = json.loads(capsys.readouterr().out)
    assert status_out["inspection"]["deliveredShots"] == st_after_cli.inspection.delivered_shots

    rc = cli_main(["--state-root", str(state_root), "verify", "--build-id", "cli_mcp_shared"])
    assert rc == 0
    verify_out = json.loads(capsys.readouterr().out)
    assert verify_out["report"]["summary"]["passed"] is True

    # 5. CLI advance (最終確定) -> CLI export (.schem)
    rc = cli_main(
        [
            "--state-root",
            str(state_root),
            "advance",
            "--build-id",
            "cli_mcp_shared",
            "--expected-revision",
            "1",
            "--target-stage",
            "props_weathering",
        ]
    )
    assert rc == 0
    adv_out = json.loads(capsys.readouterr().out)
    assert adv_out["finalized"] is True
    assert adv_out["revision"] == 2

    schem_path = tmp_path / "out.schem"
    rc = cli_main(
        [
            "--state-root",
            str(state_root),
            "export",
            "--build-id",
            "cli_mcp_shared",
            "--output",
            str(schem_path),
            "--format",
            "schem",
        ]
    )
    assert rc == 0
    exp_out = json.loads(capsys.readouterr().out)
    assert schem_path.is_file()
    assert exp_out["blockCount"] > 0

    # 6. CLI patch (楽観ロック競合時は終了コード 1 + RevisionConflict JSON)
    rc_conflict = cli_main(
        [
            "--state-root",
            str(state_root),
            "patch",
            "--build-id",
            "cli_mcp_shared",
            "--expected-revision",
            "1",
            "--target-source-id",
            "cottage.s1.framed_door_1",
            "--patch",
            '{"u": 3}',
        ]
    )
    assert rc_conflict == 1
    conflict_out = json.loads(capsys.readouterr().out)
    assert conflict_out["error"] == "RevisionConflict"
    assert conflict_out["currentRevision"] == 2

    # 正常 patch (expected_revision=2 -> revision=3)
    rc_patch = cli_main(
        [
            "--state-root",
            str(state_root),
            "patch",
            "--build-id",
            "cli_mcp_shared",
            "--expected-revision",
            "2",
            "--target-source-id",
            "cottage.s1.framed_door_1",
            "--patch",
            '{"u": 3}',
        ]
    )
    assert rc_patch == 0
    patch_out = json.loads(capsys.readouterr().out)
    assert patch_out["revision"] == 3
    # MCP 側で L1 を記録すると CLI status からも即座に同一 InspectionState が見える
    req_shots = required_stage_shot_ids("props_weathering")
    record_l1_delivery(
        service.state_store,
        "cli_mcp_shared",
        3,
        {sid: f"sha256:{sid}" for sid in req_shots},
        req_shots,
    )
    rc = cli_main(["--state-root", str(state_root), "status", "--build-id", "cli_mcp_shared"])
    assert rc == 0
    st3 = json.loads(capsys.readouterr().out)
    assert st3["revision"] == 3
    assert st3["inspection"]["l1Emitted"] is True


# ---------------------------------------------------------------------------
# 6. 代表建築ボリュームでの検証エンジン性能・ピークメモリ実測
# ---------------------------------------------------------------------------


def test_representative_building_verification_performance_and_memory() -> None:
    """代表建築ボリューム (2階建て切妻建築) での全ゲート検証時間・ピークメモリを確認する。"""
    ir = {
        "irVersion": AUTHORING_IR_VERSION,
        "style": "medieval_cottage",
        "buildings": [
            {
                "id": "manor",
                "size": [15, 11],
                "stories": [
                    {
                        "id": "s1",
                        "height": 4,
                        "parts": [
                            {"host": "south", "type": "opening.framed_door", "u": 7},
                            {"host": "south", "type": "opening.shuttered_window", "u": 3, "size": [3, 3]},
                            {"host": "south", "type": "opening.shuttered_window", "u": 11, "size": [3, 3]},
                            {"host": "north", "type": "opening.shuttered_window", "u": 7, "size": [3, 3]},
                        ],
                    }
                ],
                "roof": {
                    "type": "gable",
                    "axis": "x",
                    "overhang": 1,
                    "parts": [{"host": "eaves", "type": "joint.beam_corbel"}],
                },
            }
        ],
    }
    compiled = compile_authoring_ir(ir, target_stage="props_weathering")
    engine = VerificationEngine()

    tracemalloc.start()
    t0 = time.perf_counter()
    report = engine.verify(
        compiled.volume,
        build_id="manor_bench",
        revision=1,
        ground_y=0,
        clearances=[(c.owner_id, c.kind, c.bounds) for c in compiled.clearances],
        normalized_ir=compiled.normalized_ir,
        stage="props_weathering",
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    _cur_bytes, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert len(compiled.volume) > 500
    assert report.schema_version == "worldforge.violation_report.v1"
    assert elapsed_ms < 5000.0
    assert peak_bytes < 128 * 1024 * 1024
