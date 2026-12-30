"""P2 局所変形と静的・ライブ出力の配置制約を検証する。"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
from jsonschema import Draft202012Validator

from test_bridge_benchmark_and_vanilla_protocol import _MockVanillaProtocolServer
from test_stage1_csg_and_loft import _box, _cells, _ir, _part
from worldforge.blockdata.index import default_block_index
from worldforge.bridge.diff import AIR
from worldforge.bridge.live_workflow import FusionPlan, LiveFusionWorkflow
from worldforge.bridge.mc_protocol_26_4_1 import BlockStateRegistry
from worldforge.bridge.undo_journal import LiveSessionManager, UndoJournal
from worldforge.bridge.vanilla_bridge import VanillaProtocolBridge
from worldforge.contracts.types import ViolationReport
from worldforge.ir.compiler import compile_authoring_ir
from worldforge.ir.constraints import PlacementConstraints
from worldforge.ir.geometry_field import build_geometry_field, sample_cell_occupancy_mask
from worldforge.ir.shape_solver import VoxelShapeSolver, _invariant_axes
from worldforge.ir.site_fusion import SiteFusionResult, SiteFusionSpec
from worldforge.mcp.cli import main
from worldforge.mcp.image_contract import record_l1_delivery
from worldforge.mcp.server import WorldForgeService, create_mcp_server
from worldforge.model.block import BlockState
from worldforge.model.errors import WorldForgeError
from worldforge.model.vec import AABB, Vec3
from worldforge.render.camera_planner import required_stage_shot_ids
from worldforge.storage import BlockVolume, read_schematic
from worldforge.verify.engine import VerificationEngine

_CORNER = BlockState.parse("stone_brick_stairs[facing=north,half=bottom,shape=outer_left,waterlogged=false]")


def test_deform_smooth_union_bounds_cover_the_positive_level_set():
    child = {
        "type": "deform", "operation": "bulge", "t_start": -10, "t_end": 10, "amount": 3,
        "child": {"type": "sphere", "center": [0, 0, 0], "radius": 1},
    }
    field = build_geometry_field({"type": "smooth_union", "k": 8, "children": [child, child]})
    np.testing.assert_allclose(field.eval_signed(np.array([[12., 0, 0], [0, 0, -12.]])), [0, 0], atol=1e-12)
    for outer_cell in (Vec3(11, 0, 0), Vec3(-12, 0, 0), Vec3(0, 0, 11), Vec3(0, 0, -12)):
        assert field.bounds.contains(outer_cell)


def _corner_part():
    boxes = default_block_index().visual_shape(_CORNER).vis_boxes16
    return _part("corner", {"type": "union", "children": [
        _box([v / 16 for v in box[:3]], [v / 16 for v in box[3:]]) for box in boxes
    ]}, block="stone_bricks")


@pytest.mark.parametrize(("operation", "local", "parameters"), [
    ("taper", {"t_start": 0, "t_end": 8}, {"amount": -0.25}),
    ("twist", {"t_start": 0, "t_end": 8}, {"angle_deg": 35}),
    ("bend", {"t_start": 0, "t_end": 8}, {"angle_deg": 12, "direction": [1, 0, 1]}),
    ("bulge", {"mask": {"type": "sphere", "center": [0, 4, 0], "radius": 5}}, {"amount": 0.15}),
    ("bulge", {"mask": {"type": "box", "minimum": [-5, -1, -5], "maximum": [5, 9, 5]}}, {"amount": -0.14}),
])
def test_deform_inverse_and_locality(operation, local, parameters):
    child = _box((-2, 0, -1), (2, 8, 1), "trim")
    field = build_geometry_field({"type": "deform", "operation": operation, "child": child, **local, **parameters})
    points = np.array([[2, 3, 0.5], [1.75, 5, -0.75], [0.5, 11, 0.75]])
    moved = points + field._displacement(points)
    np.testing.assert_allclose(field.eval_signed(moved), field.child.eval_signed(points), atol=1e-8)
    assert np.all(np.linalg.norm(moved[:2] - points[:2], axis=1) > 0.01)
    np.testing.assert_array_equal(moved[2], points[2])
    assert field.material_roles(moved, "wall").tolist() == ["trim"] * 3
    assert field.lipschitz_bound is None
    assert field.bounds.contains(Vec3(*(np.floor(moved[0]).astype(int))))


@pytest.mark.parametrize(("sides", "width", "height", "angle"), [
    (3, 9, 18, 45), (3, 15, 24, -60), (3, 15, 18, 90),
    (4, 9, 18, -45), (4, 15, 24, 60), (4, 15, 18, -90),
])
def test_stepped_twist_prism_solves_to_grounded_face_connected_full_blocks(sides, width, height, angle):
    profile = {"type": "regular_polygon", "sides": sides, "radius": width / 2}
    field = build_geometry_field({
        "type": "loft", "start": [0, 0, 0], "end": [0, height, 0], "stepped_twist": True,
        "keyframes": [{"t": 0, "profile": profile}, {"t": 1, "profile": profile, "twist_deg": angle}],
    })
    volume = BlockVolume()
    block = BlockState.of("minecraft:stone_bricks")
    constraints = PlacementConstraints(denied_blocks=frozenset({
        "minecraft:stone_brick_slab", "minecraft:stone_brick_stairs", "minecraft:stone_brick_wall",
    }))
    VoxelShapeSolver(constraints=constraints).solve(field, volume, block, source_id="twist")
    layers = [set() for _ in range(height)]
    for pos, state in volume:
        if state == AIR:
            continue
        assert state == block and 0 <= pos.y < height
        layers[pos.y].add((pos.x, pos.z))
    shared_faces = min(len(lower & upper) for lower, upper in zip(layers, layers[1:]))
    assert shared_faces > 0
    # 多角形の頂点方向を次数 sides のモーメントで測り、回転対称で折り返す位相をつなぐ。
    moments = [sum(complex(x + 0.5, z + 0.5) ** sides for x, z in layer) for layer in layers]
    phases = np.unwrap(np.angle(moments))
    rotation = np.rad2deg(phases[-1] - phases[0]) / sides
    assert rotation == pytest.approx(angle, abs=8)
    for y, layer in enumerate(layers):
        x, z = max(layer)
        mask, count = sample_cell_occupancy_mask(field, Vec3(x, y, z))
        assert count > 0 and _invariant_axes(mask) & 1
    report = VerificationEngine().verify(volume, build_id="twist", revision=1, ground_y=0)
    assert not {"UNGROUNDED_COMPONENT", "EDGE_OR_POINT_ONLY_CONTACT"} & {v.code for v in report.violations}
    print(f"Twist: {sides}角柱 幅{width} 高さ{height} {angle:+}° (実測 {rotation:+.1f}°) "
          f"{sum(map(len, layers))}ブロック 隣接層の共有面最小{shared_faces}")


def test_deform_multiple_cavities_remain_airtight():
    child = {"type": "union", "children": [
        {"type": "offset_shell", "child": _box((x, 0, 0), (x + 5, 5, 5)), "thickness": 1.25}
        for x in (0, 7)
    ]}
    field = build_geometry_field({
        "type": "deform", "operation": "bulge", "child": child, "axis": "y",
        "t_start": 0, "t_end": 5, "amount": 0.10,
    })
    seeds = np.array(field.protected_interior_points())
    assert field.is_closed_shell and len(seeds) == 2
    assert np.all(field.eval_interior_cavity(seeds) < 0)
    assert np.all(np.linalg.norm(seeds - field.child.protected_interior_points(), axis=1) > 0.2)
    volume = BlockVolume()
    VoxelShapeSolver().solve(field, volume, "stone_bricks", source_id="shell")
    report = VerificationEngine().verify(volume, build_id="shell", revision=1, ground_y=0)
    assert sum(item.code == "ENVELOPE_GAP" for item in report.violations) == 0
    assert report.violations == ()
    for point in seeds:
        assert volume.get(Vec3(*np.floor(point).astype(int))) in (AIR, None)


@pytest.mark.parametrize("op", ["mirror", "rotate", "radial"])
def test_deform_shape_geometry_symmetry_and_explicit_material(op):
    node = {"type": "deform", "operation": "taper", "t_start": 0, "t_end": 2, "amount": -0.1,
            "child": _box((0, 0, 0), (2, 2, 2), "trim")}
    part = _part("section", node)
    part.update(position=[8, 0, 8], roles={"trim": "stone_bricks"})
    repeat = {"op": "repeat", "count": 2, "direction": [0, 1, 0], "step": 3,
              "target": {"op": "instance", "id": "copy", "ref": "section"}}
    options = {
        "mirror": {"axis": "x", "at": 20, "keepOriginal": True},
        "rotate": {"steps": 4, "center": [20, 20]},
        "radial": {"count": 4, "center": [30, 30], "radius": 12},
    }[op]
    raw = _ir(ops=[{"op": op, **options, "target": repeat}], defs={"section": part})
    schema = Path("data/schemas/authoring_ir.schema.json")
    Draft202012Validator(json.loads(schema.read_text(encoding="utf-8"))).validate(raw)
    result = compile_authoring_ir(raw)
    parts = result.normalized_ir.buildings[0].stories[0].parts
    first, second, *_ = parts
    original = _cells(result, first.source_id)
    assert original
    assert _cells(result, second.source_id) == {pos + Vec3(0, 3, 0): state for pos, state in original.items()}
    assert all(_cells(result, part.source_id) for part in parts)
    with pytest.raises(WorldForgeError, match=r"roles\.trim.*禁止"):
        compile_authoring_ir(raw, constraints=PlacementConstraints(denied_blocks=frozenset({"minecraft:stone_bricks"})))


@pytest.mark.parametrize(("parameters", "reason"), [
    ({"operation": "taper", "t_start": 0, "t_end": 2, "amount": -1}, "スケール"),
    ({"operation": "twist", "t_start": 2, "t_end": 1, "angle_deg": 5}, "区間"),
    ({"operation": "bend", "t_start": 0, "t_end": 2, "angle_deg": 180}, "曲げ半径"),
    ({"operation": "twist", "angle_deg": 180, "mask": {"type": "sphere", "center": [0, 1, 0], "radius": 1}},
     "ヤコビアン"),
])
def test_deform_rejects_invalid_inverse_before_voxelization(parameters, reason):
    node = {"type": "deform", "child": _box((-1, 0, -1), (1, 2, 1)), **parameters}
    with pytest.raises(WorldForgeError, match=rf"hall\.ground\.invalid.*{reason}"):
        compile_authoring_ir(_ir([_part("invalid", node)]))


def test_cli_and_mcp_compose_resolve_project_and_explicit_constraints(tmp_path, monkeypatch, capsys):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.setenv("HOME", str(home))
    (home / "worldforge.constraints.toml").write_text("不正な TOML", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    (tmp_path / "worldforge.constraints.toml").write_text(
        '[constraints]\nrespect_physics = true\ndenied_blocks = ["bedrock"]\ndenied_tags = ["logs"]\n', encoding="utf-8",
    )
    override = tmp_path / "override.toml"
    override.write_text(
        '[constraints]\nrespect_physics = false\ndenied_blocks = ["bedrock", "barrier"]\ndenied_tags = ["wool"]\n',
        encoding="utf-8",
    )
    raw = _ir()
    ir_file = tmp_path / "build.json"
    ir_file.write_text(json.dumps(raw), encoding="utf-8")
    assert compile_authoring_ir(raw).metadata["constraints"]["respect_physics"] is True
    state_dir = tmp_path / "state"
    assert main(["--state-root", str(state_dir), "compose", "--ir", str(ir_file), "--build-id", "cli",
                 "--constraints", str(override)]) == 0
    cli = json.loads(capsys.readouterr().out)
    service = WorldForgeService(state_dir)
    server = create_mcp_server(service)
    result = asyncio.run(server.call_tool("compose_scene", {
        "authoring_ir": raw, "build_id": "mcp", "constraints": {
            "respect_physics": False, "denied_blocks": ["barrier"], "denied_tags": ["wool"],
        },
    }))
    wire_result = result.model_dump(by_alias=True)
    assert not wire_result["isError"]
    mcp = wire_result["structuredContent"]
    assert mcp is not None
    for response in (cli, mcp, service.compose_scene(raw, constraints_path=override)):
        assert response["minecraftVersion"] == "26.4.1"
        assert response["constraints"] == {
            "survival_obtainable_only": False, "survival_constructible_only": False,
            "normal_placement_only": False, "survival_state_only": False,
            "use_degrading_blocks": False, "respect_physics": False,
            "denied_blocks": ["minecraft:barrier", "minecraft:bedrock"],
            "denied_tags": ["minecraft:logs", "minecraft:wool"],
        }
    assert service.state_store.load("mcp").metadata["constraints"] == cli["constraints"]
    with pytest.raises(WorldForgeError, match="同時"):
        service.compose_scene(raw, constraints={}, constraints_path=override)


def test_mcp_recompose_preserves_saved_constraints_without_an_override(tmp_path):
    service = WorldForgeService(tmp_path / "state", project_root=tmp_path)
    server = create_mcp_server(service)
    args = {"authoring_ir": _ir(), "build_id": "saved"}
    first = asyncio.run(server.call_tool("compose_scene", {
        **args, "constraints": {"denied_blocks": ["diamond_block"], "denied_tags": ["wool"]},
    })).model_dump(by_alias=True)
    assert not first["isError"]
    initial_constraints = first["structuredContent"]["constraints"]
    assert initial_constraints["denied_blocks"] == ["minecraft:diamond_block"]
    (tmp_path / "worldforge.constraints.toml").write_text(
        '[constraints]\ndenied_blocks = ["barrier"]\n', encoding="utf-8",
    )
    second = asyncio.run(server.call_tool("compose_scene", {**args, "expected_revision": 1})).model_dump(by_alias=True)
    assert not second["isError"]
    assert second["structuredContent"]["constraints"] == initial_constraints
    blocked = _ir([_part("blocked", _box((0, 0, 0), (1, 1, 1)), block="diamond_block")])
    with pytest.raises(WorldForgeError, match=r"diamond_block.*禁止"):
        service.compose_scene(blocked, "saved", expected_revision=2)
    saved = service.state_store.load("saved")
    assert saved.revision == 2
    assert saved.metadata["constraints"] == initial_constraints


@pytest.mark.parametrize("format_name", ["schem", "litematic"])
@pytest.mark.parametrize("degrading", [False, True])
def test_export_preserves_resolved_constraints_and_block_states(tmp_path, format_name, degrading):
    copper = "waxed_weathered_cut_copper" if degrading else "weathered_cut_copper"
    parts = [_corner_part(), _part("foundation", _box((0, -1, 0), (7, 0, 1)))]
    for index, block in enumerate((copper, "dirt_path", "farmland"), start=1):
        height = 1 if index == 1 else 15 / 16
        x = index * 2
        parts.append(_part(f"material_{index}", _box((x, 0, 0), (x + 1, height, 1)), block=block))
    raw = _ir(parts)
    service = WorldForgeService(tmp_path / "state", project_root=tmp_path)
    for part in parts[-2:]:
        with pytest.raises(WorldForgeError, match=rf"{part['props']['block']}.*入手"):
            service.compose_scene(_ir([part]), constraints={"survival_obtainable_only": True})
    result = service.compose_scene(raw, "export", constraints={
        "survival_constructible_only": True, "use_degrading_blocks": degrading,
        "denied_blocks": ["barrier", "stone_brick_slab"],
    })
    assert result["report"]["summary"]["errorCount"] == 0, result["report"]["violations"]
    stage = result["stage"]
    shots = required_stage_shot_ids(stage)
    record_l1_delivery(service.state_store, "export", 1, {sid: f"sha256:{sid}" for sid in shots}, shots)
    assert service.advance_stage("export", 1, stage)["finalized"]
    # 保存済み制約で再コンパイルされることを確認する。
    (tmp_path / "worldforge.constraints.toml").write_text(
        "[constraints]\nsurvival_obtainable_only = true\n", encoding="utf-8",
    )
    path = tmp_path / f"build.{format_name}"
    exported = service.export_build("export", path, format_name)
    assert exported["constraints"] == result["constraints"]
    imported = read_schematic(path, strict=True)
    assert imported.data_version == exported["dataVersion"] == 5141
    assert exported["minecraftVersion"] == "26.4.1"
    states = [state for _, state in imported.volume]
    assert [state for state in states if state.id == _CORNER.id] == [_CORNER]
    expected_copper = "weathered_cut_copper" if degrading else "waxed_weathered_cut_copper"
    assert {state.id for state in states} >= {f"minecraft:{block}" for block in (expected_copper, "dirt_path", "farmland")}
    assert not ({state.id for state in states} & set(exported["constraints"]["denied_blocks"]))


@pytest.mark.parametrize(("strict", "mismatch"), [(True, False), (False, False), (False, True)])
def test_vanilla_live_workflow_placement_and_readback(tmp_path, strict, mismatch):
    corner_result = compile_authoring_ir(_ir([_corner_part()]))
    corner_pos, = corner_result.locked_stair_positions
    corner = corner_result.volume.get(corner_pos)
    straight = corner.with_property("shape", "straight")
    stone, sand = BlockState.parse("stone"), BlockState.parse("sand")
    torch = BlockState.parse("wall_torch[facing=east]")
    vine, vine_stem = (BlockState.parse(f"{name}[berries=false]") for name in ("cave_vines", "cave_vines_plant"))
    bottom, sand1, sand2, attached = (Vec3(4, 0, 0), Vec3(4, 1, 0), Vec3(4, 2, 0), Vec3(5, 2, 0))
    vine_tip, vine_top, ceiling = (Vec3(8, y, 0) for y in (1, 2, 3))
    registry = BlockStateRegistry(dict(enumerate((AIR, corner, straight, stone, sand, torch, vine, vine_stem))))
    server = _MockVanillaProtocolServer(registry)
    target = BlockVolume()
    for pos, state in ((corner_pos, corner), (attached, torch), (sand2, sand), (sand1, sand), (bottom, stone)):
        target.set(pos, state)
    if not strict:
        for pos, state in ((vine_tip, vine), (vine_top, vine_stem), (ceiling, stone)):
            target.set(pos, state)
    # 正常応答を受けた後に支持ブロックが残らなかった場合を再現する。
    apply = server.sim.apply_phase_ops

    def apply_with_mismatch(ops, **kwargs):
        result = apply(ops, **kwargs)
        if mismatch and any(op.pos == attached for op in ops):
            server.sim.set_block_direct(attached, AIR)
        return result

    server.sim.apply_phase_ops = apply_with_mismatch
    server.start()
    try:
        with (
            VanillaProtocolBridge("127.0.0.1", server.port, registry=registry) as bridge,
            UndoJournal(tmp_path / "undo.sqlite") as journal,
            LiveFusionWorkflow(bridge, journal, state_root=tmp_path / "state") as workflow,
        ):
            bounds = target.bounds()
            terrain = workflow.read_existing_terrain(bounds)
            plan = FusionPlan(
                "placement", bounds, terrain, Mock(spec=SiteFusionSpec),
                Mock(spec=SiteFusionResult, volume=target, locked_stairs_by_plot={"plot": {corner_pos}}),
                ViolationReport("placement", 1), {}, {},
            )
            outcome = workflow.apply_fusion_live(plan, suppress_updates=strict)
            commands = [cmd for cmd in server.received_commands if cmd.startswith(("setblock ", "fill "))]
            assert all(cmd.endswith(" strict" if strict else " replace") for cmd in commands)
            assert outcome.readback_snapshot.state_at(corner_pos) == (corner if strict else straight)
            assert target.get(corner_pos) == corner
            order = [tuple(map(int, cmd.split()[1:4])) for cmd in commands]
            assert order.index(tuple(bottom)) < order.index(tuple(sand1)) < order.index(tuple(sand2)) < order.index(tuple(attached))
            if not strict:
                assert order.index(tuple(ceiling)) < order.index(tuple(vine_top)) < order.index(tuple(vine_tip))
                assert outcome.readback_snapshot.state_at(vine_tip) == vine
            assert not server.sim.fallen_blocks
            assert not server.sim.dropped_items
            if mismatch:
                assert outcome.apply_result.status == "partial_failure"
                assert any(pos == attached and "readback mismatch" in reason
                           for pos, reason in outcome.apply_result.partial_failures)
                assert workflow.is_desynced("placement")
            else:
                assert outcome.apply_result.status == "applied"
                assert outcome.readback_snapshot.state_at(attached) == torch
    finally:
        server.stop()


@pytest.mark.parametrize("adding", [True, False], ids=["add", "remove"])
@pytest.mark.parametrize("mismatch", [False, True], ids=["normal", "readback_mismatch"])
@pytest.mark.parametrize("bounds_only", [False, True], ids=["positions", "bounds"])
def test_vanilla_partial_update_observes_and_undoes_neighbor_stairs(tmp_path, adding, mismatch, bounds_only):
    changed = Vec3(5, 0, 5)
    existing = Vec3(5, 0, 6)
    back = Vec3(5, 0, 7)
    west = _CORNER.with_property("facing", "west").with_property("shape", "straight")
    east = west.with_property("facing", "east")
    inner = _CORNER.with_property("shape", "inner_right")
    previous, expected = (inner, _CORNER) if adding else (_CORNER, inner)
    registry = BlockStateRegistry(dict(enumerate((AIR, west, east, inner, _CORNER))))
    server = _MockVanillaProtocolServer(registry)
    server.sim.set_block_direct(existing, previous)
    server.sim.set_block_direct(back, east)
    if not adding:
        server.sim.set_block_direct(changed, west)
    apply = server.sim.apply_phase_ops

    def apply_with_neighbor_update(ops, *, suppress_updates=True):
        result = apply(ops, suppress_updates=suppress_updates)
        if not suppress_updates and not mismatch and any(op.pos == changed for op in ops):
            server.sim.set_block_direct(existing, expected)
        return result

    server.sim.apply_phase_ops = apply_with_neighbor_update
    server.start()
    try:
        with (
            VanillaProtocolBridge("127.0.0.1", server.port, registry=registry) as bridge,
            UndoJournal(tmp_path / "undo.sqlite") as journal,
        ):
            session = LiveSessionManager(bridge, journal, build_id="neighbor")
            target = BlockVolume()
            if adding:
                target.set(changed, west)
            if bounds_only:
                bounds = AABB(changed, back)
                with LiveFusionWorkflow(bridge, journal, state_root=tmp_path / "state") as workflow:
                    plan = FusionPlan(
                        "neighbor", bounds, workflow.read_existing_terrain(bounds), Mock(spec=SiteFusionSpec),
                        Mock(spec=SiteFusionResult, volume=target), ViolationReport("neighbor", 1), {}, {},
                    )
                    outcome = workflow.apply_fusion_live(plan, bounds=AABB(changed, changed), suppress_updates=False)
                result = outcome.apply_result
                assert outcome.bounds == AABB(changed, existing)
                assert outcome.readback_snapshot.state_at(existing) == (previous if mismatch else expected)
            else:
                result = session.apply_volume(target, only_positions={changed}, suppress_updates=False)
            assert result.diff.touched_positions == {changed}
            assert result.bounds == AABB(changed, existing)
            assert result.status == ("partial_failure" if mismatch else "applied")
            if mismatch:
                assert result.partial_failures == ((existing, f"readback mismatch: expected {expected}, actual {previous}"),)
            else:
                assert result.partial_failures == ()
            saved = journal.get_transaction(result.tx_id)
            assert saved.before_cells[existing].state == previous
            assert saved.applied_cells[existing].state == (previous if mismatch else expected)
            assert set(saved.before_cells) == {changed, existing}

            first_undo_command = len(server.received_commands)
            undo = session.undo(result.tx_id)
            assert undo.status == "undone"
            assert undo.restored_count == 2
            restore_stair = f"setblock {existing.x} {existing.y} {existing.z} {previous.to_string()} strict"
            assert (restore_stair in server.received_commands[first_undo_command:]) is (not mismatch)
            snapshot = bridge.read_region(AABB(changed, back))
            assert snapshot.state_at(existing) == previous
            assert snapshot.state_at(changed) == (AIR if adding else west)
            assert snapshot.state_at(back) == east
    finally:
        server.stop()
