"""装飾の意図対照、工程編集、MCP の撮影と診断を確認する。"""

import asyncio
from copy import deepcopy
from dataclasses import replace
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from worldforge.ir import compile_authoring_ir
from worldforge.mcp import server
from worldforge.model.block import BlockState
from worldforge.model.errors import WorldForgeError
from worldforge.verify import check_decor_edit, compare_decor_variants, decor_benchmarks, evaluate_decor_benchmark


def _part(ir):
    return ir["buildings"][-1]["stories"][0]["parts"][0]


def _snapshot(volume):
    return {pos: (state, volume.source_id_at(pos), volume.attributes(pos)) for pos, state in volume}


@pytest.mark.parametrize("case", decor_benchmarks(), ids=lambda case: case.id)
def test_public_decor_benchmark_and_local_edit(case, monkeypatch):
    from worldforge.ir import ornament

    def unexpected_motif(*args, **kwargs):
        pytest.fail("旧方式の専用モチーフを呼び出しました")

    monkeypatch.setattr(ornament, "place_ornament", unexpected_motif)
    authored = json.loads(json.dumps(case.composed_ir))
    part = _part(authored)
    assert part["type"] == "decor.compose"
    assert {step["op"] for step in part["props"]["steps"]} <= {
        "relief_recess", "profile_sweep", "stair_sculpt", "surface_pattern", "local_geometry",
    }
    assert all(len(row) == case.size[0] for row in case.diagram_spec)
    assert len(case.diagram_spec) == case.size[1]
    baseline = compile_authoring_ir(case.support_ir).volume
    result = compile_authoring_ir(authored).volume
    metrics = evaluate_decor_benchmark(case, baseline, result)
    assert metrics.safety_passed, metrics.safety_violations
    assert metrics.task_passed, metrics.task_violations
    original = _snapshot(result)
    assert original == _snapshot(compile_authoring_ir(authored).volume)

    edit_part = _part(case.edited_ir)
    assert edit_part["props"]["steps"] == part["props"]["steps"]
    assert len(edit_part["props"]["step_edits"]) == 1
    edited_volume = compile_authoring_ir(case.edited_ir).volume
    edited_report = evaluate_decor_benchmark(case, baseline, edited_volume, edited=True)
    assert edited_report.safety_passed
    assert edited_report.task_passed, edited_report.task_violations
    checked = check_decor_edit(case, result, edited_volume)
    assert checked["passed"] and checked["changed_cells"] and not checked["outside_region"]
    assert not check_decor_edit(case, result, result)["passed"]
    if case.id != "flat_inlay_mosaic":
        assert metrics.shape_signature != edited_report.shape_signature
    simple = compile_authoring_ir(case.baseline_ir).volume
    assert _snapshot(simple) not in (_snapshot(baseline), original)
    added = [state for pos, state in simple if baseline.get(pos) != state]
    assert added and {state.id for state in added} == {"minecraft:smooth_sandstone"}

    if case.id == "curved_column_capital":
        diagram = tuple(
            "".join(".123"[max((w for w in (1, 2, 3) if result.get(case.frame.to_world(u, v, w)) is not None),
                              default=0)] for u in range(11))
            for v in reversed(range(9))
        )
        assert diagram == case.diagram_spec
        assert [11 - row.count(".") for row in reversed(diagram)] == [3] * 6 + [5, 7, 7]
        assert checked == {"passed": True, "changed_cells": 7, "outside_region": []}
    if case.id == "multi_stair_sculpture":
        facings = {state.get("facing") for pos, state in result if state.id.endswith("_stairs")
                   and result.source_id_at(pos) == "wall_sample.main.panel"}
        assert facings == {"north", "south", "east", "west"}


def test_column_capital_rejects_recessed_crown():
    case = next(case for case in decor_benchmarks() if case.id == "curved_column_capital")
    ir = deepcopy(case.composed_ir)
    top = next(step for step in _part(ir)["props"]["steps"] if step["id"] == "top")
    top["profile"] = [{"dw": 1, "role": "accent"}]
    support = compile_authoring_ir(case.support_ir).volume
    volume = compile_authoring_ir(ir).volume

    report = evaluate_decor_benchmark(case, support, volume)

    assert report.safety_passed is True
    assert report.task_passed is False
    assert set(report.task_violations) == {"required_cell_empty", "front_depth_reversed"}


@pytest.mark.parametrize("case", [case for case in decor_benchmarks() if case.auto_regular_ir], ids=lambda case: case.id)
def test_regular_detailed_compact_edited_and_automatic_variants(case):
    variants = compare_decor_variants(case)
    assert tuple(variants) == ("detailed", "composed", "edited", "auto_regular")
    assert "steps" in _part(variants["detailed"])["props"]
    assert "steps" not in _part(variants["auto_regular"])["props"]
    baseline = compile_authoring_ir(case.support_ir).volume
    volumes = {name: compile_authoring_ir(ir).volume for name, ir in variants.items()}
    for name, volume in volumes.items():
        report = evaluate_decor_benchmark(case, baseline, volume, edited=name == "edited")
        assert report.safety_passed, report.safety_violations
        assert report.task_passed, report.task_violations
    automatic = _snapshot(volumes["auto_regular"])
    assert automatic == _snapshot(volumes["detailed"]) == _snapshot(volumes["composed"])
    assert automatic == _snapshot(compile_authoring_ir(variants["auto_regular"]).volume)
    assert automatic != _snapshot(volumes["edited"])


def test_auto_regular_dentil_spacing_edit_preserves_both_bands():
    case = next(case for case in decor_benchmarks() if case.id == "dentil_cornice_band")
    variants = compare_decor_variants(case)
    automatic = compile_authoring_ir(variants["auto_regular"]).volume
    edited_ir = deepcopy(variants["auto_regular"])
    raised = next(step for step in _part(variants["detailed"])["props"]["steps"] if step["id"] == "tier-1-raised")
    mask = [*raised["mask"][:-1], "#." * 6 + "#"]
    _part(edited_ir)["props"]["step_edits"] = {"tier-1-raised": {"patch": {"mask": mask}}}
    edited = compile_authoring_ir(edited_ir).volume
    support = compile_authoring_ir(case.support_ir).volume
    report = evaluate_decor_benchmark(case, support, edited, edited=True)
    assert report.safety_passed and report.task_passed
    assert check_decor_edit(case, automatic, edited) == {"passed": True, "changed_cells": 6, "outside_region": []}
    assert _snapshot(edited) == _snapshot(compile_authoring_ir(variants["edited"]).volume)


@pytest.mark.parametrize(("case_id", "violation"), [
    ("holdout_recessed_lattice_medallion", "required_cell_empty"),
    ("dentil_cornice_band", "required_cell_empty"),
    ("multi_stair_sculpture", "required_stair_missing"),
])
def test_benchmark_rejects_disconnected_or_sparse_original_shapes(case_id, violation):
    case = next(case for case in decor_benchmarks() if case.id == case_id)
    edited = case_id == "dentil_cornice_band"
    ir = deepcopy(case.edited_ir if edited else case.composed_ir)
    steps = _part(ir)["props"]["steps"]
    if case_id == "holdout_recessed_lattice_medallion":
        lattice = next(step for step in steps if step["id"] == "lattice")
        lattice.update(v0=2, mask=lattice["mask"][1:-1])
    elif case_id == "multi_stair_sculpture":
        frame, cut, stairs = steps
        frame.update(mask=["..#########.."] * 3 + ["..###...###.."] * 4 + ["..#########.."] * 2)
        cut.update(u0=5, width=3, height=2)
        stairs["cells"] = [
            {"du": u, "dv": v, "dw": 2, "kind": "stairs", "facing": facing}
            for u, v, facing in ((6, 7, "south"), (6, 1, "north"), (3, 4, "east"), (9, 4, "west"))
        ]
        steps.append({"id": "crown", "op": "profile_sweep", "v0": 8, "u0": 4, "width": 5,
                      "profile": [{"dw": 2, "role": "accent"}]})
    volume = compile_authoring_ir(ir).volume
    if edited:
        for u in (3, 9):
            volume.set(case.frame.to_world(u, 8, 1), BlockState.of("air"))
    support = compile_authoring_ir(case.support_ir).volume
    report = evaluate_decor_benchmark(case, support, volume, edited=edited)
    assert report.safety_passed
    assert report.task_passed is False
    assert violation in report.task_violations


@pytest.fixture
def inspection(tmp_path, monkeypatch):
    from PIL import Image

    calls = []

    def render(scene, shots, output, **kwargs):
        calls.append((shots, output, kwargs))
        output.mkdir(parents=True, exist_ok=True)
        legends = []
        for shot in shots:
            with Image.new("RGB", (2, 2), "black" if kwargs["synthetic"] else "white") as image:
                image.save(output / f"{shot.shot_id}.png")
            legends.append({"shotId": shot.shot_id, "pendingChunkCount": 0})
        return legends

    monkeypatch.setattr(server, "render_shots", render)
    service = server.WorldForgeService(tmp_path / "state", project_root=tmp_path)
    case = decor_benchmarks()[0]
    service.compose_scene(case.composed_ir, build_id="frame")
    return service, calls


def test_inspection_cache_metadata_and_closeups(inspection, tmp_path):
    service, calls = inspection
    kwargs = {"decor_source_id": "wall_sample.main.panel", "decor_section": True, "assets": tmp_path / "assets"}
    synthetic = service.inspect_build("frame", synthetic=True, **kwargs)
    payload = json.loads(synthetic.content[0].text)
    assert len(payload["summary"]["renderedShots"]) == 3
    first_shots = calls[0][0]
    front, oblique, section = first_shots
    assert front.bounds == oblique.bounds
    assert front.bounds == ((3, 4, 7), (15, 12, 9))
    assert front.camera[0][:2] == front.camera[1][:2]
    assert abs(oblique.camera[0][0] - oblique.camera[1][0]) == pytest.approx(
        abs(oblique.camera[0][2] - oblique.camera[1][2]))
    assert section.bounds == section.clip_box == ((3, 4, 5), (9, 12, 9))
    assert section.camera[1] == (6.5, 8.5, 7.5)
    assert section.camera[0][2] - section.camera[1][2] == pytest.approx(
        (section.camera[0][0] - section.camera[1][0]) * 0.72, abs=0.002,
    )
    decor = payload["summary"]["decor_diagnostics"][0]
    assert decor["source_id"] == kwargs["decor_source_id"]
    assert decor["safety_passed"] and decor["safety_violations"] == []
    assert decor["task_passed"] is None
    assert decor["depth_level_count"] == 3
    first_legend = json.loads((calls[0][1] / f"{front.shot_id}.json").read_text(encoding="utf-8"))
    assert first_legend["synthetic"] is True
    assert first_legend["renderer_mode"] == "synthetic_checkerboard"

    requested = {**kwargs, "shot_ids": [front.shot_id]}
    vanilla = service.inspect_build("frame", synthetic=False, **requested)
    assert json.loads(vanilla.content[0].text)["summary"]["renderedShots"] == [front.shot_id]
    assert vanilla.content[1].data != synthetic.content[1].data
    legend = json.loads((calls[1][1] / f"{front.shot_id}.json").read_text(encoding="utf-8"))
    assert legend["synthetic"] is False and legend["preset"] == "vanilla"
    assert legend["renderer_mode"] == "dedicated_viewer_vanilla_assets"
    assert legend["asset_version"] == "26.4.1"
    cached = service.inspect_build("frame", synthetic=False, **requested)
    assert json.loads(cached.content[0].text)["summary"]["reusedShots"] == [front.shot_id]
    assert len(calls) == 2
    service.inspect_build("frame", synthetic=False, width=800, **requested)
    assert len(calls) == 3


@pytest.mark.parametrize("tool_name", ["compose_scene", "patch_scene_part", "inspect_build"])
def test_mcp_returns_failed_step_and_local_cell(inspection, tool_name):
    service, calls = inspection
    state = service.state_store.load("frame")
    broken_ir = deepcopy(state.ir)
    _part(broken_ir)["props"]["steps"].append(
        {"id": "conflict", "op": "surface_pattern", "mode": "bas_relief", "mask": ["+"]},
    )
    mcp = server.create_mcp_server(service=service)
    if tool_name == "compose_scene":
        args = {"build_id": "bad", "authoring_ir": broken_ir}
    elif tool_name == "patch_scene_part":
        args = {"build_id": "frame", "expected_revision": 1, "target_source_id": "wall_sample.main.panel",
                "patch": {"props": _part(broken_ir)["props"]}}
    else:
        service.state_store.save(replace(state, revision=2, ir=broken_ir), expected_revision=1)
        args = {"build_id": "frame", "synthetic": True}
    response = asyncio.run(mcp.call_tool(tool_name, args))
    wire = response.model_dump(by_alias=True)
    assert wire["isError"] and calls == []
    diagnostics = wire["structuredContent"]["summary"]["decor_diagnostics"]
    assert not diagnostics[0]["safety_passed"]
    assert diagnostics[0]["task_passed"] is None
    failure = diagnostics[0]["failure"]
    assert failure["source_id"] == "wall_sample.main.panel"
    assert failure["step_id"] == "conflict" and failure["local_uvw"] == [0, 0, 1]
    assert failure["code"] == "step_conflict" and failure["detail"]
    assert service.state_store.load("bad") is None
    assert service.state_store.load("frame").revision == (2 if tool_name == "inspect_build" else 1)


def test_synthetic_delivery_cannot_unlock_vanilla_stage(inspection):
    service, _ = inspection
    ir = decor_benchmarks()[0].support_ir
    ir["buildings"] = ir["buildings"][-1:]
    service.compose_scene(ir, build_id="stage", target_stage="structural_frame")
    service.inspect_build("stage", stage_lock=True, synthetic=True)
    state = service.state_store.load("stage")
    assert set(state.inspection.delivered_shots) == set(server.required_stage_shot_ids("structural_frame"))
    assert state.inspection.vanilla_delivered_shots == []
    with pytest.raises(WorldForgeError, match="未配信"):
        service.advance_stage("stage", 1, "envelope_roof")

    service.inspect_build("stage", stage_lock=True, synthetic=False)
    state = service.state_store.load("stage")
    assert state.inspection.vanilla_delivered_shots == state.inspection.delivered_shots
    assert service.advance_stage("stage", 1, "envelope_roof")["stage"] == "envelope_roof"


def test_board_diagram_is_lightweight():
    path = Path(__file__).resolve().parents[2] / "tools" / "render_m3_s1_comparison_boards.py"
    spec = importlib.util.spec_from_file_location("decor_boards", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    with module.draw_diagram(("123", "o+#"), (70, 56)) as image:
        assert image.size == (70, 56)
        assert len(image.getcolors()) == 7
    lines = []
    draw = SimpleNamespace(textlength=lambda text, **kwargs: len(text),
                           text=lambda xy, line, **kwargs: lines.append(line))
    module._paragraph(draw, "壁を彫る。", (0, 0), 4, SimpleNamespace(size=1))
    assert lines == ["壁を彫", "る。"]
