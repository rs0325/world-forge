"""M2 スケール拡張 統合 E2E テスト（WF-M2-integration）。

WF-21（大型ストリーミング地形＋境界連続性検証）、
WF-22（2D SDF 複合屋根＋Authoring IR 統合配線＋部品カタログ統合）、
WF-23（District 街区＋はしご/足場垂直移動＋街区検証＋Playwright 撮影）、
WF-24（MC 26.4.1 軽量 Fabric Mod ブリッジ契約整合）を一貫検証する。
"""

from __future__ import annotations

import base64
import json
import os
from io import BytesIO
from pathlib import Path
from typing import Any

from mcp.types import ImageContent, TextContent
from PIL import Image

from worldforge.bridge import (
    DEFAULT_FABRIC_BRIDGE_URL,
    DEFAULT_TICK_BUDGET_MS,
    TARGET_BASELINE_MC_VERSION,
    FabricBridgeAdapter,
)
from worldforge.ir import (
    AUTHORING_IR_VERSION,
    CompoundBuildingConfig,
    DistrictBuildingSpec,
    DistrictSpec,
    LargeTerrainSpec,
    PlazaSpec,
    PlotSpec,
    RoofWing,
    StreetSegment,
    VerticalAccessSpec,
    compile_authoring_ir,
    compile_compound_roof,
    compile_district,
    generate_large_terrain_to_spool,
    load_parts_catalog,
    verify_tile_boundary_continuity,
)
from worldforge.mcp import WorldForgeService
from worldforge.model.block import BlockState
from worldforge.model.vec import Vec3
from worldforge.render.headless import ShotSpec, render_shots
from worldforge.render.scene import export_scene
from worldforge.storage.importers import read_schematic
from worldforge.storage.spool import RegionSpool
from worldforge.storage.volume import BlockVolume
from worldforge.verify import (
    VerificationEngine,
    verify_district,
    verify_traversal,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
FABRIC_BRIDGE_DIR = REPO_ROOT / "tools" / "fabric-bridge"


def _irimoya_dormer_manor_ir() -> dict[str, Any]:
    """入母屋（irimoya）＋ドーマー屋根を備えた Authoring IR。"""
    return {
        "irVersion": AUTHORING_IR_VERSION,
        "style": "irimoya_manor",
        "buildings": [
            {
                "id": "manor",
                "size": [11, 7],
                "facing": "south",
                "stories": [
                    {
                        "id": "s1",
                        "height": 4,
                        "parts": [
                            {"host": "south", "type": "opening.framed_door", "u": 5},
                            {"host": "south", "type": "opening.recessed_window", "u": 2, "v": 1, "size": [2, 2]},
                            {"host": "south", "type": "opening.recessed_window", "u": 7, "v": 1, "size": [2, 2]},
                            {"host": "north", "type": "opening.recessed_window", "u": 4, "v": 1, "size": [3, 2]},
                        ],
                    }
                ],
                "roof": {
                    "type": "irimoya",
                    "axis": "x",
                    "overhang": 1,
                    "backing": True,
                    "irimoyaHipHeight": 2,
                    "dormers": [
                        {
                            "dormerId": "south_dormer",
                            "face": "south",
                            "centerU": 5,
                            "width": 3,
                            "windowHeight": 1,
                            "overhang": 1,
                        }
                    ],
                },
            }
        ],
    }


def _cottage_ir(building_id: str = "cottage") -> dict[str, Any]:
    return {
        "irVersion": AUTHORING_IR_VERSION,
        "style": "medieval_cottage",
        "buildings": [
            {
                "id": building_id,
                "size": [9, 7],
                "stories": [
                    {
                        "id": "s1",
                        "height": 4,
                        "parts": [
                            {"host": "south", "type": "opening.framed_door", "u": 4},
                            {"host": "south", "type": "opening.shuttered_window", "u": 2, "size": [2, 2]},
                        ],
                    }
                ],
                "roof": {"type": "gable", "axis": "x", "overhang": 1},
            }
        ],
    }


def _parse_gradle_properties(path: Path) -> dict[str, str]:
    props: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, value = stripped.split("=", 1)
        props[key.strip()] = value.strip()
    return props


def test_m2_public_api_catalog_and_engine_vertical_passthrough() -> None:
    """公開 API 再エクスポート・compound_roof_parts.json 統合・VerificationEngine 垂直移動パススルー。"""
    catalog = load_parts_catalog()
    assert "medieval_cottage" in catalog["styles"]
    assert "grand_hall" in catalog["styles"]
    assert "compound_cottage" in catalog["styles"]
    assert "irimoya_manor" in catalog["styles"]
    assert "opening.dormer_window" in catalog["parts"]
    assert "trim.ridge_finial" in catalog["parts"]
    assert callable(compile_compound_roof)
    assert callable(compile_district)
    assert callable(generate_large_terrain_to_spool)
    assert callable(verify_tile_boundary_continuity)
    assert callable(verify_traversal)
    assert callable(verify_district)

    # はしご昇降ボリュームで既定 allow_vertical_movement=False（M1互換）と True（M2拡張）を検証
    vol = BlockVolume()
    for x in range(3):
        for z in range(3):
            vol.set(Vec3(x, 0, z), BlockState.of("minecraft:stone_bricks"), source_id="floor1")
            if not (x == 1 and z == 1):
                vol.set(Vec3(x, 4, z), BlockState.of("minecraft:oak_planks"), source_id="floor2")
    for y in range(1, 5):
        vol.set(Vec3(1, y, 0), BlockState.of("minecraft:stone_bricks"), source_id="wall")
        vol.set(Vec3(1, y, 1), BlockState.of("minecraft:ladder", facing="south"), source_id="ladder")

    engine = VerificationEngine()
    rep_m1 = engine.verify(
        vol,
        build_id="ladder_check",
        revision=1,
        ground_y=0,
        entry_anchor=Vec3(1, 1, 2),
        traversal_targets=(Vec3(1, 5, 2),),
        stage="structural_frame",
    )
    assert any(v.code == "TRAVERSAL_UNREACHABLE" for v in rep_m1.violations)

    rep_m2 = engine.verify(
        vol,
        build_id="ladder_check",
        revision=1,
        ground_y=0,
        entry_anchor=Vec3(1, 1, 2),
        traversal_targets=(Vec3(1, 5, 2),),
        stage="structural_frame",
        allow_vertical_movement=True,
    )
    assert not any(v.code == "TRAVERSAL_UNREACHABLE" for v in rep_m2.violations)


def test_m2_irimoya_dormer_service_stage_flow_and_schem_export(tmp_path: Path) -> None:
    """(a) irimoya＋ドーマー屋根建物を WorldForgeService で全 Stage 通過・L1 撮影・.schem 出力。"""
    service = WorldForgeService(tmp_path / "state")
    build_id = "irimoya_manor_e2e"

    composed = service.compose_scene(
        _irimoya_dormer_manor_ir(),
        build_id,
        target_stage="structural_frame",
    )
    assert composed["stage"] == "structural_frame"
    assert composed["report"]["summary"]["errorCount"] == 0, composed["report"]["violations"]
    rev = composed["revision"]

    # Stage 1 -> 2 -> 3 -> 4 隣接遷移（各 Stage で L1 撮影 + 0 error 合格）
    for next_stage in ("envelope_roof", "openings_trims", "props_weathering"):
        l1 = service.inspect_build(build_id, stage_lock=True, synthetic=True)
        assert not getattr(l1, "is_error", getattr(l1, "isError", False))

        adv = service.advance_stage(
            build_id,
            expected_revision=rev,
            target_stage=next_stage,
        )
        assert adv["stage"] == next_stage
        assert adv["report"]["summary"]["errorCount"] == 0, adv["report"]["violations"]
        rev = adv["revision"]

    # 最終 Stage で Playwright L1 撮影と PNG 検証を実行し、最終確定
    final_l1 = service.inspect_build(build_id, stage_lock=True, synthetic=True)
    assert not getattr(final_l1, "is_error", getattr(final_l1, "isError", False))
    text_blocks = [b for b in final_l1.content if isinstance(b, TextContent)]
    img_blocks = [b for b in final_l1.content if isinstance(b, ImageContent)]
    assert len(img_blocks) >= 1
    l1_payload = json.loads(text_blocks[0].text)
    assert l1_payload["l1Emitted"] is True
    assert all(lg["pendingChunkCount"] == 0 for lg in l1_payload["overlayLegends"])
    with Image.open(BytesIO(base64.b64decode(img_blocks[0].data))) as img:
        assert img.format == "PNG"
        assert img.width == 640 and img.height == 480

    finalized = service.advance_stage(
        build_id,
        expected_revision=rev,
        target_stage="props_weathering",
    )
    assert finalized["finalized"] is True
    assert finalized["stageLocked"] is True
    assert finalized["report"]["summary"]["errorCount"] == 0

    # 複合屋根（入母屋＋ドーマー）のブロックと sourceId が展開されていることを確認
    saved = service.state_store.load(build_id)
    assert saved is not None
    compiled = compile_authoring_ir(saved.ir, target_stage="props_weathering")
    sids = {
        compiled.volume.source_id_at(pos)
        for pos, _ in compiled.volume
        if compiled.volume.source_id_at(pos) is not None
    }
    assert any("roof.dormer.south_dormer" in sid for sid in sids)
    assert any(sid.startswith("manor.roof.") for sid in sids)

    # .schem 出力と DataVersion == 5141 往復確認
    out_schem = tmp_path / "out" / "irimoya_manor.schem"
    exported = service.export_build(build_id, out_schem, format="schem")
    assert exported["dataVersion"] == 5141
    assert exported["minecraftVersion"] == "26.4.1"
    assert out_schem.is_file()

    reimported = read_schematic(out_schem, strict=True)
    assert reimported.data_version == 5141
    non_air_count = sum(1 for _, st in compiled.volume if st.id != "minecraft:air")
    assert len(reimported.volume) == non_air_count


def test_m2_district_compile_verify_and_render(tmp_path: Path) -> None:
    """(b) 複数棟 District を compile_district -> verify_district -> Playwright PNG 撮影で検証。"""
    spec = DistrictSpec(
        district_id="m2_quarter",
        ground_y=0,
        palette={
            "wall": "minecraft:birch_planks",
            "gable_wall": "minecraft:birch_planks",
            "roof_stairs": "minecraft:spruce_stairs",
            "roof_backing": "minecraft:spruce_stairs",
            "roof_backing_full": "minecraft:spruce_planks",
            "roof_valley_backing": "minecraft:spruce_planks",
            "roof_ridge_cap": "minecraft:spruce_slab",
            "street_pavement": "minecraft:cobblestone",
            "plaza_pavement": "minecraft:polished_andesite",
        },
        streets=(
            StreetSegment(
                street_id="main_ave",
                start=(0, 14),
                end=(44, 14),
                width=3,
                kind="avenue",
                clearance_height=4,
                curb=True,
                lantern_spacing=10,
                lantern_sides=("left", "right"),
            ),
            StreetSegment(
                street_id="north_lane",
                start=(20, 0),
                end=(20, 11),
                width=3,
                kind="side_street",
                clearance_height=4,
                curb=True,
                lantern_spacing=8,
                lantern_sides=("left",),
            ),
        ),
        plazas=(
            PlazaSpec(
                plaza_id="central_square",
                origin=(18, 12),
                size=(7, 7),
                clearance_height=4,
                curb=True,
                corner_lanterns=True,
            ),
        ),
        plots=(
            PlotSpec(
                plot_id="north_west",
                origin=(2, 2),
                size=(9, 7),
                facing="south",
                building=DistrictBuildingSpec(
                    building_id="cottage_a",
                    kind="authoring_ir",
                    authoring_ir=_cottage_ir("cottage"),
                ),
            ),
            PlotSpec(
                plot_id="north_east",
                origin=(27, 1),
                size=(9, 10),
                facing="south",
                building=DistrictBuildingSpec(
                    building_id="l_guildhall",
                    kind="compound_roof",
                    compound=CompoundBuildingConfig(
                        roof_type="gable_multi",
                        wings=(
                            RoofWing(x0=0, z0=0, width=9, depth=6, axis="x", wing_id="main"),
                            RoofWing(x0=0, z0=6, width=5, depth=4, axis="z", wing_id="side"),
                        ),
                        wall_height=4,
                        stories=1,
                        overhang=1,
                        door_face="south",
                    ),
                ),
            ),
            PlotSpec(
                plot_id="south_west",
                origin=(4, 21),
                size=(7, 7),
                facing="north",
                building=DistrictBuildingSpec(
                    building_id="watchtower_ladder",
                    kind="compound_roof",
                    compound=CompoundBuildingConfig(
                        roof_type="hip",
                        wings=(RoofWing(x0=0, z0=0, width=7, depth=7, wing_id="tower"),),
                        wall_height=4,
                        stories=2,
                        overhang=1,
                        door_face="north",
                    ),
                    vertical_access=(
                        VerticalAccessSpec(
                            kind="ladder",
                            position=(3, 5),
                            y_start=1,
                            y_end=4,
                            facing="north",
                            upper_target_offset=(0, 1, -1),
                        ),
                    ),
                ),
            ),
            PlotSpec(
                plot_id="south_east",
                origin=(28, 21),
                size=(9, 7),
                facing="north",
                building=DistrictBuildingSpec(
                    building_id="watchtower_scaffold",
                    kind="compound_roof",
                    compound=CompoundBuildingConfig(
                        roof_type="irimoya",
                        wings=(RoofWing(x0=0, z0=0, width=9, depth=7, axis="x", wing_id="tower"),),
                        wall_height=4,
                        stories=2,
                        overhang=1,
                        axis="x",
                        irimoya_hip_height=2,
                        door_face="north",
                    ),
                    vertical_access=(
                        VerticalAccessSpec(
                            kind="scaffolding",
                            position=(4, 4),
                            y_start=1,
                            y_end=4,
                            upper_target_offset=(1, 1, 0),
                        ),
                    ),
                ),
            ),
        ),
    )

    compiled = compile_district(spec)
    assert len(compiled.buildings) == 4
    assert len(compiled.lantern_positions) >= 4

    report = verify_district(compiled, min_setback=2, allow_vertical_movement=True)
    assert report.passed is True
    assert report.error_count == 0, [v.to_dict() for v in report.violations]

    # 全棟玄関および上階ターゲットへの到達性 100% を確認
    all_targets = [tgt for b in compiled.buildings for tgt in b.all_targets]
    assert len(all_targets) >= 6
    traversal_violations = verify_traversal(
        compiled.volume,
        entry_anchor=compiled.road_origin,
        targets=all_targets,
        allow_vertical_movement=True,
    )
    assert traversal_violations == []

    # Playwright ヘッドレス撮影（WF_RENDER_SMOKE=1 時）
    if os.getenv("WF_RENDER_SMOKE") == "1":
        scene_bytes = export_scene(compiled.volume)
        shots = [
            ShotSpec(
                shot_id="district_overview",
                revision=1,
                view="south_east",
            ),
            ShotSpec(
                shot_id="district_top",
                revision=1,
                view="top",
            ),
        ]
        render_dir = tmp_path / "district_shots"
        legends = render_shots(
            scene_bytes,
            shots,
            render_dir,
            synthetic=True,
            width=640,
            height=480,
        )
        assert len(legends) == 2
        for shot, legend in zip(shots, legends, strict=True):
            assert legend["pendingChunkCount"] == 0
            png_path = render_dir / f"{shot.shot_id}.png"
            assert png_path.is_file() and png_path.stat().st_size > 0
            with Image.open(png_path) as img:
                assert img.format == "PNG"
                assert img.size == (640, 480)


def test_m2_large_terrain_river_valley_spool_and_boundary_continuity(tmp_path: Path) -> None:
    """(c) 大型地形 river_valley を RegionSpool ストリーミング生成しタイル境界連続性を検証。"""
    spec = LargeTerrainSpec(
        preset="river_valley",
        size_x=128,
        size_y=64,
        size_z=128,
        origin=Vec3(0, 0, 0),
        seed=2026,
        tile_x=64,
        tile_z=64,
        smooth_slopes=True,
        snow_layers=True,
        enable_vegetation=True,
    )
    spool = RegionSpool(
        tmp_path / "river_valley.spool",
        spec.bounds,
        store_sources=True,
    )
    stats = generate_large_terrain_to_spool(spec, spool)
    assert stats.tile_count == 4
    assert stats.written_cells > 0
    assert stats.water_cells > 0

    report = verify_tile_boundary_continuity(
        spool,
        tile_x=spec.tile_x,
        tile_z=spec.tile_z,
    )
    assert report.ok is True, report.issues
    assert report.x_boundaries_checked == 1
    assert report.z_boundaries_checked == 1
    assert report.water_discontinuities == 0
    assert report.floating_blocks == 0
    assert report.severed_trees == 0


def test_m2_fabric_bridge_metadata_and_adapter_contract() -> None:
    """(d) tools/fabric-bridge メタデータと FabricBridgeAdapter 契約整合を確認。"""
    props = _parse_gradle_properties(FABRIC_BRIDGE_DIR / "gradle.properties")
    assert props["minecraft_version"] == TARGET_BASELINE_MC_VERSION == "26.4.1"
    assert props["data_version"] == "5141"

    mod_meta = json.loads(
        (FABRIC_BRIDGE_DIR / "src" / "main" / "resources" / "fabric.mod.json").read_text(
            encoding="utf-8"
        )
    )
    assert mod_meta["id"] == "worldforge-fabric-bridge"
    assert mod_meta["depends"]["minecraft"] == "~26.4.1"
    assert mod_meta["depends"]["java"] == ">=25"

    adapter = FabricBridgeAdapter(
        base_url=DEFAULT_FABRIC_BRIDGE_URL,
        auth_token="test-token",
        tick_budget_ms=DEFAULT_TICK_BUDGET_MS,
    )
    assert adapter.base_url == "http://127.0.0.1:9100"
    assert DEFAULT_TICK_BUDGET_MS == 15

    # Java 側のエンドポイント・認証契約が Adapter 側と一致していること
    java_dir = FABRIC_BRIDGE_DIR / "src" / "main" / "java" / "worldforge" / "fabricbridge"
    server_src = (java_dir / "BridgeHttpServer.java").read_text(encoding="utf-8")
    for endpoint in ("/v1/capabilities", "/v1/region", "/v1/apply"):
        assert f'"{endpoint}"' in server_src
    assert '"dataVersion"' in server_src
    assert '"supportsBlockEntityRead"' in server_src
    assert '"supportsBlockEntityWrite"' in server_src
