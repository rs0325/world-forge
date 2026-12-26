"""M1後半 統合 E2E テスト（WF-M1b-integration）。

大型部品カタログ（large_building.json）・AutoStateLinker・MaterialShader・weather.py・
累積 Stage 0-4 ゲート（Dijkstra片持ち・スウィープ通行・contextPolicy・バニラ生存）・
CLIラッパーと WorldForgeService の単一 InspectionState 共有・Playwright L1 レンダリング・
.schem 出力往復（DataVersion 5141）・円筒塔プリミティブ検証・緩斜面地形＋有機樹木を一貫検証する。
"""

from __future__ import annotations

import base64
import json
import math
from io import BytesIO
from pathlib import Path
from typing import Any

import pytest
from mcp.types import ImageContent, TextContent
from PIL import Image

from worldforge.blockdata import physical
from worldforge.ir import (
    AUTHORING_IR_VERSION,
    AutoStateLinker,
    CylinderOpening,
    TerrainSpec,
    VegetationSpec,
    compile_authoring_ir,
    generate_arch,
    generate_basic_terrain,
    generate_cylinder_wall,
    generate_disc_floor,
    generate_spiral_stairs,
    load_parts_catalog,
    populate_vegetation,
)
from worldforge.mcp import WorldForgeService, main as cli_main
from worldforge.model.block import BlockState
from worldforge.model.vec import Vec3
from worldforge.storage.importers import read_schematic
from worldforge.storage.schem import export_schem
from worldforge.storage.volume import BlockVolume
from worldforge.verify import VerificationEngine, analyze_cantilever, analyze_traversal


def _grand_hall_ir(
    *,
    with_shader: bool = True,
    weather_age: float | None = 0.7,
) -> dict[str, Any]:
    """large_building.json 部品・銅屋根・MaterialShader・weathering を備えた大型ホール IR。"""
    ir: dict[str, Any] = {
        "irVersion": AUTHORING_IR_VERSION,
        "style": "grand_hall",
        "roles": {
            "roof_stairs": "minecraft:cut_copper_stairs",
            "roof_backing": "minecraft:cut_copper_stairs",
            "roof_ridge_cap": "minecraft:cut_copper_slab",
        },
        "buildings": [
            {
                "id": "hall",
                "size": [15, 7],
                "stories": [
                    {
                        "id": "s1",
                        "height": 5,
                        "parts": [
                            {"host": "south", "type": "opening.portico_entry", "u": 6, "size": [3, 3]},
                            {"host": "south", "type": "opening.arch_window", "u": 1, "v": 1, "size": [5, 3]},
                            {"host": "south", "type": "opening.arch_window", "u": 9, "v": 1, "size": [5, 3]},
                            {"host": "north", "type": "opening.recessed_window", "u": 1, "v": 1, "size": [2, 2]},
                            {"host": "north", "type": "opening.recessed_window", "u": 12, "v": 1, "size": [2, 2]},
                            {"host": "south", "type": "joint.column_base", "u": 0, "v": 0},
                            {"host": "south", "type": "joint.column_base", "u": 14, "v": 0},
                            {"host": "south", "type": "joint.knee_brace", "u": 0, "v": 3},
                            {"host": "south", "type": "joint.knee_brace", "u": 14, "v": 3},
                            {"host": "west", "type": "prop.wall_lantern", "u": 3, "v": 1},
                            {"host": "floor", "type": "prop.dining_table_set", "u": 10, "v": 4, "size": [3, 2]},
                        ],
                    }
                ],
                "roof": {
                    "type": "gable",
                    "axis": "x",
                    "overhang": 1,
                    "backing": True,
                    "parts": [
                        {"host": "eaves", "type": "joint.beam_corbel"},
                    ],
                },
            }
        ],
    }

    if with_shader:
        ir["materialShader"] = {
            "name": "hall_stone_and_copper",
            "seed": 42,
            "noise": {"wavelength": 8.0, "octaves": 2},
            "rules": [
                {
                    "name": "stone_wall_blend",
                    "target_blocks": ["minecraft:stone_bricks"],
                    "base_layers": [
                        ["minecraft:stone_bricks", 0.6],
                        ["minecraft:cobblestone", 0.25],
                        ["minecraft:andesite", 0.15],
                    ],
                    "ground_damp_weight": 0.4,
                    "ground_damp_height": 2,
                },
                {
                    "name": "copper_roof_oxidation",
                    "target_blocks": [
                        "minecraft:cut_copper_stairs",
                        "minecraft:cut_copper_slab",
                    ],
                    "copper_oxidation": {
                        "intensity": 0.65,
                        "waxed": True,
                        "top_exposure_boost": 0.2,
                        "noise_weight": 0.35,
                    },
                },
            ],
        }

    if weather_age is not None:
        ir["weathering"] = {
            "seed": 77,
            "randomness": 0.2,
            "age": weather_age,
            "noise_wavelength": 8.0,
            "moss": {
                "amount": 0.55,
                "ground_proximity": {"height": 3, "weight": 0.6},
            },
            "cracks": {"amount": 0.35, "exposure": 0.3},
            "oxidation": {"amount": 0.6, "top_exposure": 0.3, "allow_unwaxed": False},
        }

    return ir


def _two_story_ir(stairs: str = "circulation.stairs") -> dict[str, Any]:
    ir = _grand_hall_ir(with_shader=False, weather_age=None)
    building = ir["buildings"][0]
    building["facing"] = "south"
    building["stories"] = [
        {"id": "s1", "height": 5, "parts": [
            {"host": "south", "type": "opening.framed_door", "u": 7},
            {"host": "floor", "type": stairs, "u": 3, "v": 3, "props": {"direction": "east"}},
        ]},
        {"id": "s2", "height": 5},
    ]
    building["roof"]["parts"] = []
    return ir


@pytest.mark.parametrize("stairs", ["circulation.stairs", "circulation.spiral_stairs"])
def test_two_story_service_stage_gates(tmp_path: Path, stairs: str) -> None:
    service = WorldForgeService(tmp_path)
    result = service.compose_scene(_two_story_ir(stairs), "hall", target_stage="structural_frame")
    for stage in ("structural_frame", "envelope_roof", "openings_trims", "props_weathering"):
        if stage != "structural_frame":
            service.inspect_build("hall", stage_lock=True, synthetic=True)
            result = service.advance_stage("hall", expected_revision=result["revision"], target_stage=stage)
        assert result["report"]["summary"]["errorCount"] == 0, result["report"]["violations"]
        state = service.state_store.load("hall")
        assert state is not None and state.stage == stage
        compiled = compile_authoring_ir(state.ir, target_stage=stage)
        assert len(compiled.traversal_targets) == 2
        assert compiled.traversal_targets[1].y == 6
        analysis = analyze_traversal(
            compiled.volume, normalized_ir=compiled.normalized_ir, planned_entry=stage == "envelope_roof",
        )
        assert analysis.start_nodes and not analysis.unreachable_targets


def test_stage_two_keeps_stair_obstructions(tmp_path: Path) -> None:
    compiled = compile_authoring_ir(_two_story_ir(), target_stage="envelope_roof")
    volume = compiled.volume
    entry = compiled.entry_anchor
    assert entry is not None and volume.get(entry) is not None
    volume.set(Vec3(5, 4, 3), BlockState.of("stone"), source_id="hall.roof")
    report = WorldForgeService(tmp_path)._verify_compile_result(compiled, build_id="hall", revision=1)
    assert [v.cells for v in report.violations if v.code == "TRAVERSAL_UNREACHABLE"] == [
        (compiled.traversal_targets[1],)
    ]
    assert volume.get(entry) is not None
    implicit = VerificationEngine().verify(
        volume, build_id="hall", revision=1, normalized_ir=compiled.normalized_ir, stage="envelope_roof",
    )
    assert any(v.code == "TRAVERSAL_UNREACHABLE" for v in implicit.violations)


def test_site_policy_persists_and_rejects_floor(tmp_path: Path) -> None:
    ir = _two_story_ir()
    policy = {"excludeTags": [], "forbiddenBlocks": ["minecraft:oak_planks"]}
    ir["site"] = {"contextPolicy": policy}
    ir["roles"]["floor"] = "minecraft:oak_planks"
    result = WorldForgeService(tmp_path).compose_scene(ir, "hall", target_stage="structural_frame")
    assert any(v["code"] == "FORBIDDEN_BLOCK_POLICY" for v in result["report"]["violations"])
    saved = WorldForgeService(tmp_path).state_store.load("hall")
    assert saved is not None and saved.ir["site"] == {**ir["site"], "mode": "flat_virtual", "groundY": 0}
    compiled = compile_authoring_ir(saved.ir, target_stage=saved.stage)
    assert compiled.normalized_ir.site["contextPolicy"] == policy
    report = VerificationEngine().verify(
        compiled.volume, build_id="hall", revision=1, normalized_ir=compiled.normalized_ir, stage="site_anchor",
    )
    assert any(v.code == "FORBIDDEN_BLOCK_POLICY" and v.source_id == "hall.s1.floor" for v in report.violations)


def test_only_structural_parts_and_ground_supports_receive_credit() -> None:
    compiled = compile_authoring_ir(_two_story_ir(), target_stage="structural_frame")
    volume = BlockVolume()
    for x, sid in enumerate(("hall.foundation", "hall.decorative_bracket", "hall.s1.floor")):
        volume.set(Vec3(x, 0, 0), BlockState.of("stone"), source_id=sid)
    analysis = analyze_cantilever(volume, normalized_ir=compiled.normalized_ir)
    idx = analysis.pos_to_index[Vec3(1, 0, 0)]
    assert idx not in analysis.structural_indices
    assert analysis.distances[idx] == 1.0


def test_cached_shapes_reach_compiler_and_service(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from worldforge.blockdata import store as blockdata_store
    from worldforge.contracts.types import BlockPhysicalShape

    ir = _two_story_ir()
    ir["roles"]["floor"] = "minecraft:stone"
    before = compile_authoring_ir(ir, target_stage="structural_frame")
    fence_ir = _two_story_ir()
    fence_ir["roles"].update({"foundation": "minecraft:oak_fence", "floor": "minecraft:stone"})
    fence = Vec3(1, 0, 0)
    connected = compile_authoring_ir(fence_ir, target_stage="structural_frame")
    assert connected.volume.get(fence).get("south") == "true"

    version = physical.DEFAULT_MINECRAFT_VERSION
    stone_block = {"minecraft:stone": {"properties": {}, "default": {}}}
    custom_phys = blockdata_store.build_pooled_physical_shapes_payload(
        version=version,
        data_version=5141,
        blocks=stone_block,
        shapes_by_block={
            "minecraft:stone": [
                (
                    {},
                    BlockPhysicalShape(
                        state_key="minecraft:stone",
                        sturdy_faces=(False, False, False, False, False, False),
                        collision_boxes24=(),
                        support_tags=("passable",),
                    ),
                )
            ]
        },
    )
    cache_root = tmp_path / "blockdata_cache"
    blockdata_store.save_blockdata_bundle(
        cache_root / version,
        version=version,
        data_version=5141,
        blockdata_v3={"blocks": stone_block},
        visual_shapes_payload={"stateCount": 0, "uniqueShapeCount": 0, "pool": [], "blocks": {}},
        physical_shapes_payload=custom_phys,
    )
    # パッケージ同梱優先を維持したまま、ローカルキャッシュ側の物理形状バンドルが全経路へ到達することを検証
    monkeypatch.setattr(blockdata_store, "_resolve_package_bundle_file_bytes", lambda _v, _f: None)
    monkeypatch.setattr(
        blockdata_store,
        "blockdata_cache_dir",
        lambda ver=None: (cache_root / ver) if ver is not None else cache_root,
    )
    physical.get_default_physical_shape_registry.cache_clear()
    try:
        after = compile_authoring_ir(ir, target_stage="structural_frame")
        assert after.traversal_targets != before.traversal_targets
        disconnected = compile_authoring_ir(fence_ir, target_stage="structural_frame")
        assert disconnected.volume.get(fence).get("south") == "false"
        result = WorldForgeService(tmp_path).compose_scene(ir, "hall", target_stage="structural_frame")
        assert any(v["code"] == "TRAVERSAL_UNREACHABLE" for v in result["report"]["violations"])
    finally:
        physical.get_default_physical_shape_registry.cache_clear()


def _run_cli_json(capsys: pytest.CaptureFixture[str], argv: list[str]) -> tuple[int, dict[str, Any]]:
    code = cli_main(argv)
    out = capsys.readouterr().out
    return code, json.loads(out)


def test_m1b_large_building_shader_weather_stage_gates_cli_and_render_e2e(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """大型部品＋AutoState＋Shader/Weather＋Stage 0-4＋CLI/MCP単一InspectionState＋L1描画＋.schem往復。"""
    # 1. 既定カタログに cottage_core と large_building の両方が統合ロードされること
    catalog = load_parts_catalog()
    assert "medieval_cottage" in catalog["styles"]
    assert "grand_hall" in catalog["styles"]
    assert "opening.shuttered_window" in catalog["parts"]
    assert "opening.portico_entry" in catalog["parts"]
    assert "opening.arch_window" in catalog["parts"]

    # 2. age=0.0 は無変更、age>0.0 では風化と waxed_* 銅酸化が発生し sourceId が保持されること
    res_no_weather = compile_authoring_ir(_grand_hall_ir(with_shader=True, weather_age=None))
    res_age_zero = compile_authoring_ir(_grand_hall_ir(with_shader=True, weather_age=0.0))
    res_aged = compile_authoring_ir(_grand_hall_ir(with_shader=True, weather_age=0.75))

    snap_no_weather = {pos: (st, res_no_weather.volume.source_id_at(pos)) for pos, st in res_no_weather.volume}
    snap_age_zero = {pos: (st, res_age_zero.volume.source_id_at(pos)) for pos, st in res_age_zero.volume}
    snap_aged = {pos: (st, res_aged.volume.source_id_at(pos)) for pos, st in res_aged.volume}

    assert snap_age_zero == snap_no_weather, "age == 0.0 で 1 ブロックでも変化してはいけません"
    assert snap_aged != snap_no_weather, "age > 0.0 で風化遷移が発生すること"

    # sourceId が 100% 保持され、酸化銅がすべて waxed_* であること
    assert set(snap_aged.keys()) == set(snap_no_weather.keys())
    for pos in snap_no_weather:
        assert snap_aged[pos][1] == snap_no_weather[pos][1]

    copper_ids = [st.id for _, st in res_aged.volume if "copper" in st.id]
    assert copper_ids, "銅屋根ブロックが存在すること"
    oxidized_copper = [
        cid for cid in copper_ids
        if any(tag in cid for tag in ("exposed_", "weathered_", "oxidized_"))
    ]
    assert oxidized_copper, "MaterialShader/weather により酸化銅ブロックが生成されること"
    assert all("waxed_" in cid for cid in oxidized_copper), f"非waxed銅が混入: {oxidized_copper[:5]}"

    # structural_source_ids / entry_anchor / traversal_targets の統合確認
    assert any("column_base" in sid for sid in res_aged.structural_source_ids)
    assert any("knee_brace" in sid for sid in res_aged.structural_source_ids)
    assert res_aged.entry_anchor is not None
    assert len(res_aged.traversal_targets) == 1

    # AutoStateLinker によりガラス板接続プロパティが解決されていること
    panes = [st for _, st in res_aged.volume if st.id == "minecraft:glass_pane"]
    assert panes
    assert any(
        any(st.get(d) == "true" for d in ("north", "south", "east", "west"))
        for st in panes
    )

    # 3. Stage 0 contextPolicy 違反 & Stage 4 バニラ生存違反の検出確認
    engine = VerificationEngine()
    bad_policy_vol = BlockVolume()
    bad_policy_vol.set(Vec3(0, 0, 0), BlockState.of("minecraft:stone_bricks"), source_id="base")
    bad_policy_vol.set(Vec3(0, 1, 0), BlockState.of("minecraft:barrier"), source_id="bad_policy")
    rep_stage0 = engine.verify(bad_policy_vol, build_id="policy_chk", revision=1, stage="site_anchor")
    assert any(v.code == "FORBIDDEN_BLOCK_POLICY" for v in rep_stage0.violations)

    bad_surv_vol = BlockVolume()
    bad_surv_vol.set(Vec3(0, 0, 0), BlockState.of("minecraft:stone_bricks"), source_id="base")
    bad_surv_vol.set(Vec3(0, 2, 0), BlockState.of("minecraft:lantern", hanging="true"), source_id="bad_lantern")
    rep_stage4 = engine.verify(bad_surv_vol, build_id="surv_chk", revision=1, ground_y=0, stage="props_weathering")
    assert any(v.code == "VANILLA_SURVIVAL_VIOLATION" for v in rep_stage4.violations)

    # 4. CLI ラッパーと WorldForgeService の単一 InspectionState 共有＋累積 Stage 0-4 遷移＋L1 Playwright 描画
    state_root = tmp_path / "state"
    ir_file = tmp_path / "grand_hall.json"
    ir_file.write_text(
        json.dumps(_grand_hall_ir(with_shader=True, weather_age=0.7), ensure_ascii=False),
        encoding="utf-8",
    )
    service = WorldForgeService(state_root)
    build_id = "grand_hall_e2e"

    # Stage 1 (structural_frame): CLI compose -> CLI inspect -> Service が同一 InspectionState を認識
    code, composed = _run_cli_json(
        capsys,
        [
            "--state-root", str(state_root),
            "compose", "--ir", str(ir_file),
            "--build-id", build_id,
            "--target-stage", "structural_frame",
        ],
    )
    assert code == 0
    assert composed["stage"] == "structural_frame"
    assert composed["report"]["summary"]["errorCount"] == 0, composed["report"]["violations"]
    rev = composed["revision"]

    code, cli_insp1 = _run_cli_json(
        capsys,
        [
            "--state-root", str(state_root),
            "inspect", "--build-id", build_id, "--stage-lock", "--synthetic",
        ],
    )
    assert code == 0
    assert cli_insp1["imageCount"] >= 1
    assert cli_insp1["inspection"]["l1Emitted"] is True

    loaded_by_service = service.state_store.load(build_id, expected_revision=rev)
    assert loaded_by_service is not None
    assert loaded_by_service.inspection.l1_emitted is True
    assert loaded_by_service.inspection.delivered_shots == cli_insp1["inspection"]["deliveredShots"]

    # Stage 1 -> 2 -> 3 -> 4 を Service / CLI 交互で遷移
    for next_stage in ("envelope_roof", "openings_trims", "props_weathering"):
        adv = service.advance_stage(build_id, expected_revision=rev, target_stage=next_stage)
        assert adv["stage"] == next_stage
        assert adv["report"]["summary"]["errorCount"] == 0, adv["report"]["violations"]
        rev = adv["revision"]

        if next_stage == "props_weathering":
            # 最終 Stage は Service から Playwright L1 レンダリング＋PNG デコード検証
            l1_res = service.inspect_build(build_id, stage_lock=True, synthetic=True)
            assert not getattr(l1_res, "is_error", getattr(l1_res, "isError", False))
            text_blocks = [b for b in l1_res.content if isinstance(b, TextContent)]
            img_blocks = [b for b in l1_res.content if isinstance(b, ImageContent)]
            assert len(img_blocks) >= 1
            l1_payload = json.loads(text_blocks[0].text)
            assert l1_payload["l1Emitted"] is True
            assert all(lg["pendingChunkCount"] == 0 for lg in l1_payload["overlayLegends"])
            with Image.open(BytesIO(base64.b64decode(img_blocks[0].data))) as img:
                assert img.format == "PNG"
                assert img.width == 640 and img.height == 480
        else:
            code, insp_out = _run_cli_json(
                capsys,
                [
                    "--state-root", str(state_root),
                    "inspect", "--build-id", build_id, "--stage-lock", "--synthetic",
                ],
            )
            assert code == 0
            assert insp_out["inspection"]["l1Emitted"] is True

    # 最終 Stage 確定を CLI から実行
    code, finalized = _run_cli_json(
        capsys,
        [
            "--state-root", str(state_root),
            "advance", "--build-id", build_id,
            "--expected-revision", str(rev),
            "--target-stage", "props_weathering",
        ],
    )
    assert code == 0
    assert finalized["finalized"] is True
    assert finalized["stageLocked"] is True

    # 5. CLI export (.schem) -> read_schematic 往復で DataVersion == 5141 を検証
    schem_path = tmp_path / "out" / "grand_hall.schem"
    code, exported = _run_cli_json(
        capsys,
        [
            "--state-root", str(state_root),
            "export", "--build-id", build_id,
            "--output", str(schem_path),
            "--format", "schem",
        ],
    )
    assert code == 0
    assert exported["dataVersion"] == 5141
    assert exported["minecraftVersion"] == "26.4.1"
    assert schem_path.is_file()

    reimported = read_schematic(schem_path, strict=True)
    assert reimported.data_version == 5141
    assert len(reimported.volume) == exported["blockCount"]


def test_m1b_cylindrical_tower_primitives_auto_state_passes_verification() -> None:
    """円筒塔（円筒壁＋円盤床＋螺旋階段＋アーチ＋AutoStateLinker）が VerificationEngine に全合格すること。"""
    vol = BlockVolume()
    center = Vec3(0, 0, 0)
    radius = 5

    # 1. 基礎円盤（y=0）と2階円盤床（y=5、螺旋階段の吹抜け穴あり）
    generate_disc_floor(vol, Vec3(0, 0, 0), radius, block="minecraft:stone_bricks", source_id="tower.floor_1")
    spiral_cutout = [
        (dx, dz)
        for dx in range(-1, 2)
        for dz in range(-1, 2)
        if not (dx == 0 and dz == 0)
    ]
    generate_disc_floor(
        vol,
        Vec3(0, 5, 0),
        radius - 1,
        block="minecraft:oak_planks",
        source_id="tower.floor_2",
        cutout_cells=spiral_cutout,
        carve_cutouts=False,
    )

    # 2. 円筒壁（y=1..9、南側に入口開口）
    generate_cylinder_wall(
        vol,
        Vec3(0, 1, 0),
        outer_radius=radius,
        thickness=1,
        height=9,
        block="minecraft:stone_bricks",
        source_id="tower.wall",
        openings=(CylinderOpening(y_start=0, y_end=2, direction="south", width=3),),
    )

    # 3. 屋上円盤蓋（y=10）
    generate_disc_floor(vol, Vec3(0, 10, 0), radius, block="minecraft:stone_bricks", source_id="tower.roof")

    # 4. 入口半円アーチ（南側前面 z=5）
    arch_res = generate_arch(
        vol,
        Vec3(-1, 1, 5),
        span=3,
        height=3,
        thickness=1,
        arch_type="semicircular",
        normal="south",
        block="minecraft:stone_bricks",
        source_id="tower.entry_arch",
        carve_opening=True,
    )

    # 5. 中心柱付き螺旋階段（y=1..5、1階床から2階床へ到達）
    spiral_res = generate_spiral_stairs(
        vol,
        Vec3(0, 1, 0),
        height=5,
        radius=1,
        clockwise=True,
        pillar_block="minecraft:stone_bricks",
        stair_block="minecraft:oak_stairs",
        landing_block="minecraft:oak_planks",
        source_id="tower.spiral_stairs",
        headroom=3,
    )
    # 屋上円盤蓋の鉛直支持のため中心柱を y=9 まで延長し、2階南側床の吹抜け縁を梁接続
    vol.set(Vec3(0, 9, 0), BlockState.of("minecraft:stone_bricks"), source_id="tower.spiral_stairs")
    vol.set(Vec3(0, 5, 1), BlockState.of("minecraft:oak_planks"), source_id="tower.floor_2")

    # 6. AutoStateLinker で階段角・接続を自動整合（sourceId 保持）
    linker = AutoStateLinker()
    linker.apply(vol)
    for pos in spiral_res.placed_cells:
        if vol.get(pos) is not None:
            assert vol.source_id_at(pos) == "tower.spiral_stairs"

    # 7. VerificationEngine で全項目（面接触・接地・ピンホール・片持ち・通行・バニラ生存）合格確認
    # 入口アーチ開口直下（z=5, y=0）に基礎床があるので entry_anchor=(0, 1, 5)
    # 1階室内床 (2, 1, 2) と 2階室内床 (2, 6, 0) へのスウィープ到達性を検証
    engine = VerificationEngine()
    report = engine.verify(
        vol,
        build_id="cylindrical_tower_e2e",
        revision=1,
        ground_y=0,
        clearances=[(c.owner_id, c.kind, c.bounds) for c in arch_res.clearances],
        entry_anchor=Vec3(0, 1, 5),
        traversal_targets=(Vec3(2, 1, 2), Vec3(2, 6, 0)),
        stage="props_weathering",
    )
    assert report.passed, [v.to_dict() for v in report.violations]


def test_m1b_smooth_slope_terrain_and_poisson_vegetation_smoke(tmp_path: Path) -> None:
    """緩斜面補間＋Poisson-disk 有機樹木付き地形の統合スモーク検証および .schem 出力往復。"""
    t_spec = TerrainSpec(
        kind="hill",
        size_x=48,
        size_y=40,
        size_z=48,
        seed=2026,
        water_level=10,
        smooth_slopes=True,
    )
    field = generate_basic_terrain(t_spec)
    v_spec = VegetationSpec(min_distance=7.5, max_slope=0.9, max_trees=12, seed=999)
    trees = populate_vegetation(field, v_spec)

    assert len(trees) >= 3, "十分な数の有機樹木が配置されること"

    # 緩斜面ハーフブロックが存在すること
    slabs = [pos for pos, _ in field.volume if field.volume.source_id_at(pos) == "terrain.surface.slab"]
    assert len(slabs) >= 10

    # Poisson-disk 最小距離・葉 persistent=true・幹接地を検証
    for i, t1 in enumerate(trees):
        for t2 in trees[i + 1 :]:
            dist = math.hypot(t1.base_pos.x - t2.base_pos.x, t1.base_pos.z - t2.base_pos.z)
            assert dist >= v_spec.min_distance - 1e-6

        assert len(t1.trunk_cells) >= 5
        assert len(t1.leaf_cells) >= 10
        # 幹の直下に地表固体が存在すること
        below_trunk = field.volume.get(t1.base_pos)
        assert below_trunk is not None and below_trunk.id != "minecraft:air"
        for lpos in t1.leaf_cells:
            lst = field.volume.get(lpos)
            assert lst is not None and lst.get("persistent") == "true"

    # .schem 出力往復（DataVersion == 5141）
    out_schem = tmp_path / "terrain_forest.schem"
    export_schem(field.volume, out_schem)
    reimported = read_schematic(out_schem, strict=True)
    assert reimported.data_version == 5141
    assert len(reimported.volume) == len(field.volume)
