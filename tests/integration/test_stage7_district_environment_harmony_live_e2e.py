"""段階7の地質・階層・彫刻階段を同一の模擬／実バニラ街区で検証する。"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
from test_m3_live_fusion_e2e import (
    _find_conflict_and_support_pair,
    _make_compact_flat_terrain,
    _make_river_and_slope_terrain,
    _three_building_placements,
)

from worldforge.bridge import (
    BlockOp,
    LiveFusionWorkflow,
    LocalVanillaServer,
    SimulatedMinecraftBridge,
    UndoJournal,
    VanillaProtocolBridge,
    default_blocks_report_path,
    default_server_jar_path,
)
from worldforge.ir import (
    AUTHORING_IR_VERSION,
    DistrictBuildingSpec,
    FusedBuildingPlacement,
    PlotSpec,
    SiteFusionSpec,
    VerticalAccessSpec,
    compile_authoring_ir,
    compile_terrain_district_fusion,
    extract_surface_heightmap,
    verify_terrain_district_fusion,
)
from worldforge.ir.district import DistrictSpec, compile_district
from worldforge.ir.site_fusion import extract_terrain_environment_profile, resolve_harmonized_district_palette
from worldforge.model.block import BlockState
from worldforge.model.vec import AABB, Vec3
from worldforge.storage.volume import BlockVolume
from worldforge.verify.district_verify import detect_district_hierarchy, detect_environment_disharmony

_BOUNDS = AABB(Vec3(0, 10, 0), Vec3(55, 42, 43))


def _placements() -> tuple[FusedBuildingPlacement, ...]:
    placements = []
    for name, origin, width, face, strategy, seed in (
        ("hall", (5, 29), 13, "north", "cut_and_fill", 7),
        ("east", (36, 12), 9, "south", "retaining_wall", 3),
        ("river", (15, 6), 9, "south", "stilts", 4),
    ):
        rear = "south" if face == "north" else "north"
        story = {
            "id": "lower", "height": 4,
            "parts": [
                {"type": "opening.framed_door", "host": face, "u": width // 2},
                {"type": "structural.beam", "id": "beam", "host": "east", "u": 1, "v": 2},
            ],
        }
        window = {"type": "opening.shuttered_window", "id": "bay", "host": rear, "u": 2, "size": [2, 2]}
        if name == "hall":
            story["ops"] = [{"op": "mirror", "axis": "u", "at": "center", "keepOriginal": True, "target": window}]
        else:
            story["parts"].append(window)
        ir = {
            "irVersion": AUTHORING_IR_VERSION,
            "style": "medieval_cottage",
            "buildings": [{
                "id": name, "size": [width, 7],
                "stories": [story, {"id": "upper", "height": 4, "parts": []}],
                "roof": {"type": "gable", "axis": "x", "overhang": 1},
            }],
        }
        building = DistrictBuildingSpec(
            building_id=name, authoring_ir=ir,
            vertical_access=(VerticalAccessSpec(
                kind="ladder", position=(1, 3), y_start=1, y_end=4, facing="east",
                upper_target_offset=(1, 1, 0),
            ),),
        )
        plot = PlotSpec(
            name, origin, (width, 7), building, facing=face,
            hierarchy_role="landmark" if name == "hall" else "background", variation_seed=seed,
        )
        placements.append(FusedBuildingPlacement(plot, strategy=strategy))
    return tuple(placements)


def _check_locks(result, buildings):
    assert result.auto_state_result.skipped_locked == sum(map(len, result.locked_stairs_by_plot.values()))
    for b in buildings:
        original = compile_authoring_ir(b.normalized_ir)
        locks = result.locked_stairs_by_plot[b.plot_id]
        assert locks and locks == original.locked_stair_positions
        for pos in locks:
            assert result.volume.get(pos) == original.volume.get(pos)
            assert result.volume.get(pos).id.endswith("_stairs")


def test_environment_and_hierarchy():
    terrain = _make_river_and_slope_terrain()
    surface = extract_surface_heightmap(terrain)
    temperate = extract_terrain_environment_profile(terrain, surface)
    assert temperate.dominant_geology == "stone" and temperate.water_ratio > 0
    assert temperate.surface_oklab and temperate.cold_ratio == 0
    cold = BlockVolume()
    for x in range(4):
        for y in range(3):
            cold.set(Vec3(x, y, 0), BlockState.parse("minecraft:deepslate" if y < 2 else "minecraft:snow_block"))
    frozen = extract_terrain_environment_profile(cold, extract_surface_heightmap(cold))
    assert frozen.dominant_geology == "deepslate" and frozen.cold_ratio == 1
    for profile, block in ((temperate, "stone_bricks"), (frozen, "deepslate_bricks")):
        harmony = resolve_harmonized_district_palette(profile)
        assert harmony.roles["foundation"] == harmony.roles["road_curb"] == f"minecraft:{block}"
    district = compile_district(DistrictSpec("town", plots=tuple(p.plot for p in _placements())))
    _check_locks(district, district.buildings)
    main, east, river = district.buildings
    assert not detect_district_hierarchy(district.buildings)
    assert main.decoration_density > max(east.decoration_density, river.decoration_density)
    assert east.applied_roles["roof_stairs"] == main.applied_roles["roof_stairs"]
    assert main.applied_roles["trim_stairs"] != east.applied_roles["trim_stairs"]
    assert east.normalized_ir["weathering"]["seed"] != river.normalized_ir["weathering"]["seed"]
    a, b = (item.normalized_ir["buildings"][0] for item in (east, river))
    assert a["roof"].get("pitch", "standard") != b["roof"].get("pitch", "standard")
    assert a["stories"][0]["parts"][2]["u"] != b["stories"][0]["parts"][2]["u"]
    assert a["stories"][0]["parts"][3]["u"] != b["stories"][0]["parts"][3]["u"]
    assert detect_district_hierarchy((replace(main, decoration_density=0.3), east))
    assert detect_district_hierarchy((replace(main, occupied_cells=east.occupied_cells), east))
    off_axis = replace(east, applied_roles={**east.applied_roles, "roof_stairs": "minecraft:birch_stairs"})
    assert any(v.code == "DISTRICT_PALETTE_AXIS" for v in detect_district_hierarchy((main, off_axis)))


@pytest.mark.parametrize("y_end", [1, 2])
def test_vertical_access_releases_overwritten_stairs(y_end):
    """梁受けを頭上開口またははしごで上書きしても、反対側の梁受けは保護する。"""
    plot = _placements()[1].plot
    access = VerticalAccessSpec("ladder", (9, 1), 1, y_end, facing="east")
    plot = replace(plot, building=replace(plot.building, vertical_access=(access,)))
    district = compile_district(DistrictSpec("shaft", plots=(plot,)))
    building = district.buildings[0]
    original = compile_authoring_ir(building.normalized_ir)
    removed = Vec3(plot.origin[0] + 9, 2, plot.origin[1] + 1)
    assert removed in original.locked_stair_positions
    if y_end == 1:
        assert district.volume.get(removed) is None
    else:
        assert district.volume.get(removed).id == "minecraft:ladder"
    remaining = original.locked_stair_positions - {removed}
    assert remaining and building.locked_stair_positions == remaining
    assert district.locked_stairs_by_plot[plot.plot_id] == remaining
    assert district.auto_state_result.skipped_locked == len(remaining)


def test_compound_decoration_density():
    """同じ翼と勾配で、階層別の実施工セルと彫刻階段を比較する。"""
    plot = _three_building_placements()[1].plot
    counts = {}
    for role in ("standard", "landmark", "background"):
        ranked = replace(plot, hierarchy_role=role, variation_seed=3)
        district = compile_district(DistrictSpec("guild", plots=(ranked,)))
        b = district.buildings[0]
        decor = {
            pos for pos in b.occupied_cells
            if district.volume.source_id_at(pos).startswith(f"{b.source_id_prefix}.decor.")
        }
        counts[role] = len(decor)
        if role == "landmark":
            assert b.locked_stair_positions and b.locked_stair_positions <= decor
            assert district.auto_state_result.skipped_locked == len(b.locked_stair_positions)
    assert counts["landmark"] > counts["background"] > counts["standard"] == 0


def test_compound_roof_mixing():
    placement = _three_building_placements()[1]
    plot = placement.plot
    config = replace(plot.building.compound, roof_type="hip")
    plot = replace(
        plot, origin=(7, 8), hierarchy_role="background", variation_seed=2,
        building=replace(plot.building, compound=config),
    )
    fusion = compile_terrain_district_fusion(SiteFusionSpec(
        "hip", _make_compact_flat_terrain(size_z=25, height=5),
        (replace(placement, plot=plot, strategy="cut_and_fill"),),
        road_origin_xz=(9, 22), harmonize_palette=True,
    ))
    assert verify_terrain_district_fusion(fusion).passed
    rec = fusion.buildings[0]
    for role in ("roof_surface_full", "roof_hip", "roof_valley", "roof_ridge", "roof_ridge_cap"):
        pos = next(p for p in rec.building.occupied_cells if rec.building_volume.attributes(p).role == role)
        sid = fusion.volume.source_id_at(pos)
        state = fusion.volume.get(pos)
        attrs = fusion.volume.attributes(pos)
        fusion.volume.set(pos, BlockState.parse("minecraft:white_concrete"), attrs, source_id=sid)
        assert any(v.code == "DISTRICT_LAYER_MIXING" for v in detect_environment_disharmony(fusion)), role
        fusion.volume.set(pos, state, attrs, source_id=sid)
    assert not detect_environment_disharmony(fusion)


@pytest.mark.parametrize("rock", ["sandstone", "red_sandstone"])
def test_coastal_sandstone(rock):
    terrain = BlockVolume()
    for x in range(4):
        terrain.set(Vec3(x, 0, 0), BlockState.parse("minecraft:stone"))
        if x == 0:
            terrain.set(Vec3(x, 1, 0), BlockState.parse("minecraft:water"))
        else:
            terrain.set(Vec3(x, 1, 0), BlockState.parse(f"minecraft:{rock}"))
            terrain.set(Vec3(x, 2, 0), BlockState.parse(f"minecraft:smooth_{rock}"))
    profile = extract_terrain_environment_profile(terrain, extract_surface_heightmap(terrain))
    assert profile.water_ratio == 0.25 and profile.dominant_geology == rock
    palette = resolve_harmonized_district_palette(profile)
    assert palette.resolved.foundation.all_layer_blocks == (f"minecraft:{rock}",)
    assert palette.roles["foundation"] == palette.roles["road_curb"] == f"minecraft:{rock}"
    assert palette.roles["door_step"] == f"minecraft:{rock}_slab"


def test_fusion_negative():
    terrain = _make_river_and_slope_terrain()
    deepslate = BlockState.parse("minecraft:deepslate")
    for pos, state in list(terrain):
        if state.id in ("minecraft:dirt", "minecraft:stone"):
            terrain.set(pos, deepslate)
    fusion = compile_terrain_district_fusion(SiteFusionSpec(
        "stage7", terrain, _placements(), road_origin_xz=(11, 20),
        harmonize_palette=True, seed=2026,
    ))
    report = verify_terrain_district_fusion(fusion)
    assert report.passed, [(v.code, v.message) for v in report.violations]
    assert fusion.environment.dominant_geology == "deepslate"
    assert fusion.road_palette["road_curb"] == "minecraft:deepslate_bricks"
    assert all(r.building.applied_roles["foundation"] == "minecraft:deepslate_bricks" for r in fusion.buildings)
    bad = replace(fusion, road_palette={"road_curb": "minecraft:gold_block"})
    assert any(v.code == "TERRAIN_PALETTE_MISMATCH" for v in detect_environment_disharmony(bad))
    rec = fusion.buildings[0]
    off_site = replace(rec.building, applied_roles={**rec.building.applied_roles, "foundation": "minecraft:gold_block"})
    bad = replace(fusion, buildings=(replace(rec, building=off_site), *fusion.buildings[1:]))
    assert any(v.code == "TERRAIN_PALETTE_MISMATCH" for v in detect_environment_disharmony(bad))
    pos = next(p for p in rec.building.occupied_cells if rec.building_volume.attributes(p).role == "foundation")
    fusion.volume.set(pos, BlockState.parse("minecraft:white_concrete"), source_id=fusion.volume.source_id_at(pos))
    assert any(v.code == "DISTRICT_LAYER_MIXING" for v in verify_terrain_district_fusion(fusion).violations)


def _live_town(bridge, tmp_path: Path):
    terrain = _make_river_and_slope_terrain()
    ops = [
        BlockOp(pos + Vec3(0, 10, 0), state, phase=2, reason="seed_terrain")
        for pos, state in sorted(terrain, key=lambda item: item[0].y)
    ]
    seeded = bridge.apply_phase_ops(ops, suppress_updates=True)
    assert seeded.ok, seeded.failed_ops
    journal = UndoJournal(tmp_path / "undo.sqlite")
    try:
        with LiveFusionWorkflow(bridge, journal, build_id="stage7", state_root=tmp_path / "state") as wf:
            existing = wf.read_existing_terrain(_BOUNDS)
            assert existing.surface.water_mask.any()
            plan = wf.plan_and_verify_fusion(
                existing, _placements(), fusion_id="town", road_origin_xz=(11, 20),
                harmonize_palette=True, seed=2026,
            )
            fusion = plan.fusion_result
            assert plan.error_count == 0 and plan.fusion_report.passed
            assert set(plan.stage_reports) == {"hall", "east", "river"}
            assert {r.grading.strategy for r in fusion.buildings} == {"cut_and_fill", "retaining_wall", "stilts"}
            assert fusion.road_network.bridge_cells and fusion.road_network.bridge_pier_columns
            assert fusion.road_network.stair_cells and len(fusion.road_network.segments) == 3
            buildings = [rec.building for rec in fusion.buildings]
            _check_locks(fusion, buildings)
            for b in buildings:
                assert b.entry_anchor in b.all_targets and b.upper_targets
                saved = wf.service.state_store.load(plan.authoring_build_ids[b.plot_id])
                assert saved.ir == b.normalized_ir
                assert saved.ir["buildings"][0]["roles"] == b.applied_roles
            applied = wf.apply_fusion_live(plan)
            assert applied.apply_result.status == "applied", applied.apply_result.partial_failures
            diff = applied.apply_result.diff
            assert diff.phase1_remove and diff.phase2_rigid and diff.phase3_place
            canonical = getattr(bridge, "canonicalize_state", lambda state: state)
            for locks in fusion.locked_stairs_by_plot.values():
                for pos in locks:
                    assert applied.readback_snapshot.state_at(pos) == canonical(fusion.volume.get(pos))

            target = "hall.lower.bay@mir[1]"
            glazing = "minecraft:light_blue_stained_glass_pane"
            patched = wf.patch_building_part_live(plan, "hall", target, {"roles": {"glazing": glazing}})
            assert patched.stage_report.passed and patched.fusion_report.passed
            assert patched.apply_result.status == "applied", patched.apply_result.partial_failures
            updated = patched.plan.fusion_result
            changes = patched.apply_result.diff.changed_positions
            assert changes
            for pos in changes:
                assert updated.volume.source_id_at(pos) == f"{buildings[0].source_id_prefix}.{target}"
                assert patched.readback_snapshot.state_at(pos).id == glazing
            assert updated.harmonized_palette == fusion.harmonized_palette
            assert updated.locked_stairs_by_plot == fusion.locked_stairs_by_plot
            after = bridge.read_region(_BOUNDS)
            for original, rec in zip(buildings, updated.buildings, strict=True):
                b = rec.building
                assert b.applied_roles == original.applied_roles
                assert b.decoration_density == original.decoration_density
                assert wf.service.state_store.load(plan.authoring_build_ids[b.plot_id]).ir == b.normalized_ir
                if b.plot_id != "hall":
                    assert b.normalized_ir == original.normalized_ir
                    for pos in b.locked_stair_positions:
                        assert after.state_at(pos) == applied.readback_snapshot.state_at(pos)
            if isinstance(bridge, SimulatedMinecraftBridge):
                moved = wf.patch_building_part_live(patched.plan, "east", "east.lower.beam", {"size": [4, 1]})
                moved_result = moved.plan.fusion_result
                assert moved_result.locked_stairs_by_plot["east"] != updated.locked_stairs_by_plot["east"]
                for key in ("hall", "river"):
                    assert moved_result.locked_stairs_by_plot[key] == updated.locked_stairs_by_plot[key]
                _check_locks(moved_result, [rec.building for rec in moved_result.buildings])
                assert wf.safe_undo(moved.tx_id).status == "undone"
            assert wf.safe_undo(patched.tx_id).status == "undone"

            tx = journal.get_transaction(applied.tx_id)
            support, conflict = _find_conflict_and_support_pair(tx.before_cells, tx.applied_cells)
            torch = BlockState.parse("minecraft:torch")
            lower = buildings[0].entry_anchor
            upper = lower + Vec3(0, 1, 0)
            sill = lower + Vec3(0, -1, 0)
            opened = tx.applied_cells[upper].state.with_property("open", "true")
            assert bridge.apply_phase_ops([BlockOp(conflict, torch), BlockOp(upper, opened)]).ok
            undo = wf.safe_undo(applied.tx_id)
            assert undo.status == "partial_undo" and not undo.partial_failures
            assert conflict in undo.conflict_cells and support in undo.deferred_cells
            assert upper in undo.conflict_cells and {lower, sill} <= set(undo.deferred_cells)
            final = bridge.read_region(_BOUNDS)
            assert final.state_at(conflict) == canonical(torch)
            assert final.state_at(support) == tx.applied_cells[support].state
            assert final.state_at(upper) == opened
            assert final.state_at(sill) == tx.applied_cells[sill].state
    finally:
        journal.close()


def test_custom_ladder_wall_survives_live_patch(tmp_path: Path):
    """棟固有の壁材で施工した屋内はしごの裏壁を窓の改修から隔離する。"""
    placement = _placements()[1]
    plot = placement.plot
    wall = "minecraft:birch_planks"
    plot.building.authoring_ir["buildings"][0]["roles"] = {"wall": wall}
    access = replace(plot.building.vertical_access[0], position=(2, 3))
    plot = replace(plot, origin=(7, 8), building=replace(plot.building, vertical_access=(access,)))
    bridge = SimulatedMinecraftBridge(strict_physics=True)
    for pos, state in _make_compact_flat_terrain():
        if pos.y in (4, 5):
            state = BlockState.parse("minecraft:red_sandstone")
        bridge.set_block_direct(pos, state)
    journal = UndoJournal(tmp_path / "ladder.sqlite")
    try:
        with LiveFusionWorkflow(bridge, journal, build_id="ladder", state_root=tmp_path / "state") as wf:
            existing = wf.read_existing_terrain(AABB(Vec3(0, 0, 0), Vec3(23, 26, 23)))
            plan = wf.plan_and_verify_fusion(
                existing, (replace(placement, plot=plot, strategy="cut_and_fill"),),
                road_origin_xz=(11, 21), enforce_palette=False, harmonize_palette=True,
            )
            rec = plan.fusion_result.buildings[0]
            backing = {
                p for p in rec.building.occupied_cells
                if rec.building_volume.attributes(p).element == "ladder_backing"
            }
            assert backing and rec.building.applied_roles["wall"] == wall
            applied = wf.apply_fusion_live(plan)
            foundation = {
                p for p in rec.building.occupied_cells if rec.building_volume.attributes(p).role == "foundation"
            }
            curbs = plan.fusion_result.road_network.segments[0].curb_cells
            assert foundation and curbs
            assert all(applied.readback_snapshot.state_at(pos).id == "minecraft:red_sandstone"
                       for pos in foundation | curbs)
            assert all(applied.readback_snapshot.state_at(pos).id == wall for pos in backing)
            patch = wf.patch_building_part_live(
                plan, "east", "east.lower.bay", {"roles": {"glazing": "minecraft:blue_stained_glass_pane"}},
            )
            assert patch.apply_result.status == "applied"
            assert (backing | foundation | curbs).isdisjoint(patch.apply_result.diff.changed_positions)
            assert all(bridge.get_block(pos).id == wall for pos in backing)
    finally:
        journal.close()


def test_simulated_live_town(tmp_path: Path):
    _live_town(SimulatedMinecraftBridge(strict_physics=True), tmp_path)


def test_vanilla_live_town(tmp_path: Path):
    jar = default_server_jar_path()
    assert jar.name == "server-26.4.1.jar" and jar.is_file()
    assert default_blocks_report_path().is_file()
    server = LocalVanillaServer(
        server_jar=jar, work_dir=tmp_path / "vanilla", view_distance=10, simulation_distance=10,
    )
    try:
        server.start()
        proc = server._proc
        assert proc is not None and server.is_running
        with VanillaProtocolBridge(
            "127.0.0.1", server.port, tick_budget_ms=15, blocks_json=default_blocks_report_path(),
        ) as bridge:
            assert bridge.get_capabilities().mc_version == "26.4.1"
            _live_town(bridge, tmp_path)
    finally:
        server.stop()
    assert not server.is_running and proc.poll() is not None
