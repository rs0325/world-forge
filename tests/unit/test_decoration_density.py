"""Track 3: 建築・地形の装飾密度制御（統一スケール 0.00..1.00 × テーマ別内部適用基準）の網羅テスト。"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

import jsonschema
import numpy as np
import pytest

from worldforge.blockdata.index import default_block_index
from worldforge.ir import decoration
from worldforge.ir.compiler import compile_authoring_ir, patch_part
from worldforge.ir.constraints import PlacementConstraints
from worldforge.ir.decoration import (
    DECORATION_ANCHORS,
    eval_profile_curve,
    evaluate_building_decoration,
    resolve_building_decoration_profile,
    validate_decoration_density,
)
from worldforge.ir.large_terrain import (
    VALID_LARGE_TERRAIN_PRESETS,
    LargeTerrainSpec,
    compute_required_halo,
    generate_large_terrain_to_spool,
    generate_large_terrain_volume,
    verify_tile_boundary_continuity,
)
from worldforge.ir.orientation import is_six_face_uniform
from worldforge.ir.palette_resolver import resolve_visual_profile, validate_layer_group_mixing
from worldforge.ir.schema import (
    AUTHORING_IR_VERSION,
    STAGES,
    NormalizedBuilding,
    NormalizedIR,
    load_parts_catalog,
)
from worldforge.ir.terrain import (
    VALID_TERRAIN_KINDS,
    TerrainSpec,
    generate_basic_terrain,
)
from worldforge.ir.vegetation import VegetationSpec
from worldforge.model.block import BlockState
from worldforge.model.errors import WorldForgeError
from worldforge.model.transform import DIRECTIONS
from worldforge.model.vec import Vec3
from worldforge.storage.spool import RegionSpool
from worldforge.storage.volume import BlockVolume, RegionVolume
from worldforge.verify.engine import VerificationEngine

_SCHEMA_PATH = (
    Path(__file__).resolve().parents[2] / "data" / "schemas" / "authoring_ir.schema.json"
)

ALL_BUILDING_THEMES: tuple[str, ...] = (
    "medieval_cottage",
    "compound_cottage",
    "stone_keep",
    "grand_hall",
    "japanese_hall",
    "irimoya_manor",
)

DENSITY_ANCHORS_TEST: tuple[float, ...] = (0.00, 0.20, 0.45, 0.80, 1.00)


def _build_theme_ir(theme: str, density: float | None = None) -> dict[str, Any]:
    """6 建築テーマそれぞれの代表的な建物を構築する Authoring IR。"""
    roof_by_theme: dict[str, dict[str, Any]] = {
        "medieval_cottage": {"type": "gable", "axis": "x", "overhang": 1, "backing": True},
        "compound_cottage": {
            "type": "gable_multi",
            "axis": "x",
            "overhang": 1,
            "backing": True,
            "wings": [
                {"origin": [0, 0], "size": [11, 7], "axis": "x"},
                {"origin": [0, -4], "size": [5, 5], "axis": "z"},
            ],
        },
        "stone_keep": {"type": "gable", "axis": "x", "overhang": 1, "backing": True},
        "grand_hall": {"type": "gable", "axis": "x", "overhang": 1, "backing": True},
        "japanese_hall": {"type": "gable", "axis": "x", "overhang": 1, "backing": True},
        "irimoya_manor": {"type": "irimoya", "axis": "x", "overhang": 1, "backing": True},
    }
    size_by_theme: dict[str, list[int]] = {
        "medieval_cottage": [11, 7],
        "compound_cottage": [11, 7],
        "stone_keep": [11, 7],
        "grand_hall": [11, 7],
        "japanese_hall": [11, 7],
        "irimoya_manor": [11, 7],
    }

    b_size = size_by_theme[theme]
    stories: list[dict[str, Any]] = [
        {
            "id": "s1",
            "height": 5,
            "parts": [
                {"id": "front_door", "host": "south", "type": "opening.framed_door", "u": 5, "v": 0},
                {"id": "win_n", "host": "north", "type": "opening.shuttered_window", "u": 2, "v": 1, "size": [3, 3]},
                {"id": "win_e", "host": "east", "type": "opening.recessed_window", "u": 2, "v": 1, "size": [2, 2]},
            ],
        }
    ]
    if theme in ("stone_keep", "grand_hall"):
        stories.append(
            {
                "id": "s2",
                "height": 4,
                "parts": [
                    {"id": "win_s2", "host": "south", "type": "opening.recessed_window", "u": 4, "v": 0, "size": [2, 2]},
                ],
            }
        )
        stories[0]["parts"].append(
            {
                "id": "main_stairs",
                "host": "floor",
                "type": "circulation.stairs",
                "u": 2,
                "v": 2,
                "props": {"direction": "east"},
            }
        )

    ir: dict[str, Any] = {
        "irVersion": AUTHORING_IR_VERSION,
        "style": theme,
        "buildings": [
            {
                "id": "b1",
                "size": b_size,
                "facing": "south",
                "stories": stories,
                "roof": roof_by_theme[theme],
            }
        ],
    }
    if density is not None:
        ir["decorationDensity"] = density
    return ir


_BASIC_DECOR = frozenset({"plinth", "rafter_tails", "ridge_finial", "belt_course", "wall_trim", "dense_band"})


def _building_decor_cells(volume: BlockVolume) -> dict[Vec3, str]:
    return {
        pos: sid.split(".decor.")[-1]
        for pos, _ in volume
        if ".decor." in (sid := volume.source_id_at(pos) or "") and not sid.endswith(".decor.weather")
    }


def _assert_geometry_materials(
    volume: BlockVolume, building: NormalizedBuilding, cells: dict[Vec3, str],
    constraints: PlacementConstraints,
) -> Counter[str]:
    index = default_block_index()
    bands: Counter[str] = Counter()
    belt_rows = (
        {story.base_y for story in building.stories[1:]} if len(building.stories) > 1
        else {building.base_y + 3}
    )
    for pos, kind in cells.items():
        state = volume.get(pos)
        assert state is not None
        record = index.get(state.id)
        assert record is not None
        if kind == "wall_lantern":
            assert state.id == "minecraft:lantern" or state.id.endswith("_fence")
        else:
            assert not state.id.endswith(("_wall", "_fence", "_bars"))
        assert state.get("type") != "double"
        assert volume.attributes(pos).role
        assert constraints.allows_candidate(
            state, index, neighbors={
                face: neighbor for face, delta in DIRECTIONS.items()
                if (neighbor := volume.get(pos + delta)) is not None
            },
        ), (pos, state)
        if record.material == "wood" and "axis" in record.properties:
            assert is_six_face_uniform(state.id)
        if kind in {"column_capital", "curved_column_capital"} and record.shape == "slab":
            expected = {
                index.get(story.roles.get("capital_stairs", story.roles["pillar"])).sub_material
                for story in building.stories
            }
            assert record.sub_material in expected
        if kind == "belt_course":
            assert pos.y in belt_rows
        if kind in {"dense_band", "wall_trim"}:
            face = volume.attributes(pos).face
            assert face
            story = next(story for story in building.stories if story.base_y < pos.y < story.base_y + story.height)
            wall_id = story.roles["wall"]
            assert validate_layer_group_mixing((wall_id, state.id)).compatible
            if kind == "dense_band":
                bands[f"{story.source_id}.walls.{face}"] += 1
                if record.material == "wood":
                    grain = resolve_visual_profile(state, index, face=face)
                    wall = resolve_visual_profile(wall_id, index, face=face)
                    assert grain.directionality_kind == wall.directionality_kind
    return bands


def _assert_spool_equals_volume(spool: RegionSpool, expected: RegionVolume) -> None:
    """RegionSpool の全セルの BlockState（プロパティ含む）と sourceId が RegionVolume とビット完全一致すること。"""
    bounds = expected.region
    sy, sz = bounds.size.y, bounds.size.z

    exp_pal = [None, *expected.palette]
    exp_to_spool_blk = np.full(len(exp_pal), -1, dtype=np.int64)
    for i, st in enumerate(exp_pal):
        if st in spool.index:
            exp_to_spool_blk[i] = spool.index[st]

    exp_src = expected.source_id_table
    exp_to_spool_src = np.full(len(exp_src), -1, dtype=np.int64)
    for i, sid in enumerate(exp_src):
        if sid in spool.source_index:
            exp_to_spool_src[i] = spool.source_index[sid]

    row_iter = spool.rows()
    src_iter = spool.source_rows()
    for ly in range(sy):
        for lz in range(sz):
            got_blk = next(row_iter)
            got_src = next(src_iter)
            exp_blk = exp_to_spool_blk[expected._blocks[ly, lz]]
            exp_src_row = exp_to_spool_src[expected._source_ids[ly, lz]]
            if not np.array_equal(got_blk, exp_blk):
                lx = int(np.flatnonzero(got_blk != exp_blk)[0])
                pos = Vec3(bounds.min.x + lx, bounds.min.y + ly, bounds.min.z + lz)
                pytest.fail(f"ブロック不一致 at {pos}: spool={spool.palette[int(got_blk[lx])]} != vol={expected.get(pos)}")
            if not np.array_equal(got_src, exp_src_row):
                lx = int(np.flatnonzero(got_src != exp_src_row)[0])
                pos = Vec3(bounds.min.x + lx, bounds.min.y + ly, bounds.min.z + lz)
                pytest.fail(
                    f"sourceId 不一致 at {pos}: spool={spool.resolve_source_id(int(got_src[lx]))!r} != vol={expected.source_id_at(pos)!r}"
                )


# ---------------------------------------------------------------------------
# 1. 共通 5 点アンカー補間・スキーマ契約・100% 後方互換
# ---------------------------------------------------------------------------


def test_profile_curve_interpolation_and_validation() -> None:
    curve = (0.0, 0.2, 0.5, 0.8, 1.0)
    assert DECORATION_ANCHORS == (0.0, 0.2, 0.45, 0.8, 1.0)
    for anchor, expected in zip(DECORATION_ANCHORS, curve, strict=True):
        assert eval_profile_curve(curve, anchor) == pytest.approx(expected)
    assert eval_profile_curve(curve, 0.10) == pytest.approx(0.10)
    assert eval_profile_curve(curve, 0.325) == pytest.approx(0.35)

    for bad in (-0.01, 1.01, float("nan"), float("inf"), True):
        with pytest.raises(WorldForgeError):
            validate_decoration_density(bad)

    with pytest.raises(WorldForgeError):
        eval_profile_curve((0.0, 1.0), 0.5)


def test_authoring_schema_and_none_backward_compatibility() -> None:
    schema = json.loads(_SCHEMA_PATH.read_text(encoding="utf-8"))

    # decorationDensity (root / building) および PartNode.minDensity を受理
    ir = _build_theme_ir("medieval_cottage", density=0.45)
    ir["buildings"][0]["decorationDensity"] = 0.8
    ir["buildings"][0]["stories"][0]["parts"][1]["minDensity"] = 0.2
    jsonschema.validate(ir, schema)

    # 範囲外拒否
    bad_ir = _build_theme_ir("medieval_cottage", density=1.2)
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(bad_ir, schema)

    # None (未指定) のとき to_dict() に新キーを一切出力しない
    legacy_ir = _build_theme_ir("medieval_cottage", density=None)
    compiled = compile_authoring_ir(legacy_ir)
    ir_dict = compiled.normalized_ir.to_dict()
    assert "decorationDensity" not in ir_dict
    assert "decorationDensity" not in ir_dict["buildings"][0]
    for part in ir_dict["buildings"][0]["stories"][0]["parts"]:
        assert "minDensity" not in part

    # NormalizedBuilding / NormalizedIR 往復復元互換
    restored = NormalizedIR.from_dict(ir_dict)
    assert restored.decoration_density is None
    assert restored.buildings[0].decoration_density is None
    assert restored.to_dict() == ir_dict


def test_all_six_themes_define_decoration_profile_without_duplicate_anchors() -> None:
    catalog = load_parts_catalog()
    for theme in ALL_BUILDING_THEMES:
        raw_profile = catalog["styles"][theme].get("decorationProfile")
        assert isinstance(raw_profile, dict), f"{theme} に decorationProfile がありません"
        assert "anchors" not in raw_profile, f"{theme} に重複 anchors 定義が残っています"
        profile = resolve_building_decoration_profile(theme, catalog)
        assert profile.style == theme
        assert len(profile.shader_mix) == 5
        assert len(profile.weathering_scale) == 5


# ---------------------------------------------------------------------------
# 2. 建築 6 テーマ × 5 密度: Stage 0〜4 error == 0・単調非減少・テーマ差・patch_part 不変
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("theme", ALL_BUILDING_THEMES)
def test_building_six_themes_five_densities_stage0_to_4_zero_errors_and_monotonic(
    theme: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = VerificationEngine()
    constraints = PlacementConstraints(
        survival_obtainable_only=True, survival_constructible_only=True,
        normal_placement_only=True, survival_state_only=True, respect_physics=True,
    )
    previous: dict[Vec3, str] = {}
    geometry_counts = []
    finish_counts = []

    for d in DENSITY_ANCHORS_TEST:
        ir = _build_theme_ir(theme, density=d)

        # 累積全 Stage (Stage 0〜4) 検証で error == 0
        for stage in STAGES:
            stage_compiled = compile_authoring_ir(ir, target_stage=stage, constraints=constraints)
            report = engine.verify(
                stage_compiled.volume,
                build_id=f"{theme}_d{int(d * 100)}_{stage}",
                revision=1,
                ground_y=0,
                clearances=[(c.owner_id, c.kind, c.bounds) for c in stage_compiled.clearances],
                normalized_ir=stage_compiled.normalized_ir,
                stage=stage,
                structural_source_ids=stage_compiled.structural_source_ids,
                entry_anchor=stage_compiled.entry_anchor,
                traversal_targets=stage_compiled.traversal_targets,
            )
            errors = [v for v in report.violations if v.severity == "error"]
            assert len(errors) == 0, (
                f"theme={theme}, density={d}, stage={stage} で検証エラー発生: "
                + "; ".join(f"{v.code}({v.source_id}): {v.message}" for v in errors)
            )

        with monkeypatch.context() as patch:
            patch.setattr("worldforge.ir.compiler.apply_building_density_shader_and_weather", lambda *a, **kw: None)
            geometry = compile_authoring_ir(ir, constraints=constraints)
        volume = geometry.volume
        cells = _building_decor_cells(volume)
        basic = sum(kind in _BASIC_DECOR for kind in cells.values())
        geometry_counts.append((basic, len(cells) - basic))
        finish_counts.append(sum(
            (before := volume.get(pos)) is not None and before.id != state.id
            for pos, state in stage_compiled.volume
        ))
        for pos, kind in previous.items():
            if kind in {"planter_box", "wall_trim", "belt_course", "plinth"}:
                assert cells.get(pos) == kind, (theme, d, pos, kind)
        previous = cells

        bands = _assert_geometry_materials(volume, geometry.normalized_ir.buildings[0], cells, constraints)
        _assert_geometry_materials(
            stage_compiled.volume, geometry.normalized_ir.buildings[0],
            _building_decor_cells(stage_compiled.volume), constraints,
        )
        if d == 1:
            assert bands
            with monkeypatch.context() as patch:
                patch.setattr("worldforge.ir.compiler.apply_building_decorations", lambda *a, **kw: 0)
                patch.setattr(
                    "worldforge.ir.compiler.apply_building_density_shader_and_weather", lambda *a, **kw: None,
                )
                envelope = compile_authoring_ir(ir, constraints=constraints).volume
            wall_counts = Counter(
                sid for pos, _ in envelope if ".walls." in (sid := envelope.source_id_at(pos) or "")
            )
            retained = Counter(
                sid for pos, _ in volume if ".walls." in (sid := volume.source_id_at(pos) or "")
            )
            for sid, baseline in wall_counts.items():
                assert retained[sid] >= 0.60 * baseline
                assert bands[sid] <= 0.20 * baseline

    assert geometry_counts[0] == (0, 0)
    assert finish_counts[0] == 0
    if theme == "stone_keep":
        assert finish_counts[-1] > 0
    basic_counts = [basic for basic, _ in geometry_counts]
    totals = [sum(counts) for counts in geometry_counts]
    assert basic_counts == sorted(basic_counts), (theme, geometry_counts)
    assert totals == sorted(totals), (theme, geometry_counts)
    assert totals[0] < totals[2] < totals[4]


def test_building_theme_specific_differences_stone_keep_vs_japanese_hall() -> None:
    """stone_keep vs japanese_hall でテーマ美意識差（風化・軒垂木・鬼瓦・基壇・胴差し等）が反映される。"""
    p_keep = resolve_building_decoration_profile("stone_keep")
    p_jp = resolve_building_decoration_profile("japanese_hall")

    r_keep_20 = evaluate_building_decoration(p_keep, 0.20)
    r_jp_20 = evaluate_building_decoration(p_jp, 0.20)
    # 0.20 時点で stone_keep は基壇・風化を許容、japanese_hall は軒垂木・鬼瓦・破風を早期有効化
    assert r_keep_20.enabled("plinth") and not r_jp_20.enabled("plinth")
    assert r_keep_20.weathering_scale > r_jp_20.weathering_scale
    assert r_jp_20.enabled("rafterTails") and not r_keep_20.enabled("rafterTails")
    assert r_jp_20.enabled("ridgeFinial") and not r_keep_20.enabled("ridgeFinial")

    r_keep_80 = evaluate_building_decoration(p_keep, 0.80)
    r_jp_80 = evaluate_building_decoration(p_jp, 0.80)
    assert r_keep_80.weathering_scale > r_jp_80.weathering_scale * 2.0

    # 実ボリュームでも d=0.20 / d=0.80 で特徴差が出ることを確認
    c_keep_20 = compile_authoring_ir(_build_theme_ir("stone_keep", density=0.20))
    c_jp_20 = compile_authoring_ir(_build_theme_ir("japanese_hall", density=0.20))
    keep_sids = {c_keep_20.volume.source_id_at(p) for p, _ in c_keep_20.volume}
    jp_sids = {c_jp_20.volume.source_id_at(p) for p, _ in c_jp_20.volume}
    assert "b1.decor.plinth" in keep_sids
    assert "b1.decor.plinth" not in jp_sids
    assert "b1.decor.rafter_tails" in jp_sids
    assert "b1.decor.rafter_tails" not in keep_sids

    c_keep_80 = compile_authoring_ir(_build_theme_ir("stone_keep", density=0.80))
    c_jp_80 = compile_authoring_ir(_build_theme_ir("japanese_hall", density=0.80))
    keep_weathered = sum(
        1
        for _, st in c_keep_80.volume
        if "mossy_" in st.id or "cracked_" in st.id or st.id == "minecraft:vine"
    )
    jp_weathered = sum(
        1
        for _, st in c_jp_80.volume
        if "mossy_" in st.id or "cracked_" in st.id or st.id == "minecraft:vine"
    )
    assert keep_weathered > jp_weathered


def test_patch_part_preserves_source_ids_and_min_density_filtering() -> None:
    """自動装飾が nextPartSeq・ユーザー部品 sourceId を汚染せず、patch_part 後も不変かつ minDensity が機能する。"""
    ir = {
        "irVersion": AUTHORING_IR_VERSION,
        "style": "medieval_cottage",
        "decorationDensity": 0.80,
        "buildings": [
            {
                "id": "house",
                "size": [11, 7],
                "stories": [
                    {
                        "id": "s1",
                        "height": 5,
                        "parts": [
                            {"host": "south", "type": "opening.framed_door", "u": 5, "v": 0},
                            {
                                "host": "north",
                                "type": "opening.shuttered_window",
                                "u": 4,
                                "v": 1,
                                "size": [3, 3],
                                "minDensity": 0.50,
                            },
                        ],
                    }
                ],
            }
        ],
    }
    compiled_80 = compile_authoring_ir(ir)
    part_ids_before = [p.source_id for p in compiled_80.normalized_ir.buildings[0].stories[0].parts]
    seq_before = dict(compiled_80.normalized_ir.next_part_seq)
    assert len(part_ids_before) == 2
    assert all(".decor." not in sid for sid in part_ids_before)

    # patch_part で 2 番目の窓を変更しても全 sourceId と nextPartSeq が不変
    patched_ir = patch_part(
        compiled_80.normalized_ir,
        part_ids_before[1],
        {"u": 3, "minDensity": 0.60},
    )
    part_ids_after = [p.source_id for p in patched_ir.buildings[0].stories[0].parts]
    assert part_ids_after == part_ids_before
    assert patched_ir.next_part_seq == seq_before
    assert patched_ir.buildings[0].stories[0].parts[1].min_density == pytest.approx(0.60)
    assert patched_ir.decoration_density == pytest.approx(0.80)

    # minDensity=0.60 の窓は density=0.20 ではスキップされ、density=0.80 では配置される
    ir_low = {**ir, "decorationDensity": 0.20}
    c_low = compile_authoring_ir(ir_low)
    low_sids = {c_low.volume.source_id_at(p) for p, _ in c_low.volume}
    high_sids = {compiled_80.volume.source_id_at(p) for p, _ in compiled_80.volume}
    assert part_ids_before[1] not in low_sids
    assert part_ids_before[1] in high_sids


@pytest.mark.parametrize("effect,other_effect", [
    ("apply_material_shader", "apply_weather"),
    ("apply_weather", "apply_material_shader"),
])
def test_density_material_effects_protect_nested_explicit_decoration(monkeypatch, effect, other_effect) -> None:
    ir = {
        "irVersion": AUTHORING_IR_VERSION,
        "style": "medieval_cottage",
        "decorationDensity": 1.0,
        "buildings": [{
            "id": "house",
            "size": [13, 9],
            "roles": {"wall": "minecraft:stone_bricks"},
            "stories": [{
                "id": "main",
                "height": 6,
                "parts": [{
                    "id": "band", "type": "decor.spiral_wrap", "host": "floor",
                    "roles": {"accent": "minecraft:waxed_cut_copper"},
                }],
            }],
            "roof": {"type": "none"},
        }],
    }
    band_sid = "house.main.band"
    changed = BlockState.of("minecraft:mossy_stone_bricks")
    attempted: set[Vec3] = set()

    def replace_materials(volume, *args, **kwargs):
        for pos, _ in list(volume):
            sid = volume.source_id_at(pos)
            if sid == band_sid or sid.startswith("house.main.walls."):
                volume.set(pos, changed, volume.attributes(pos), source_id=sid)
                attempted.add(pos)

    monkeypatch.setattr(decoration, effect, replace_materials)
    monkeypatch.setattr(decoration, other_effect, lambda *args, **kwargs: None)
    volume = compile_authoring_ir(ir).volume
    band = {pos for pos, _ in volume if volume.source_id_at(pos) == band_sid}

    assert band and band <= attempted
    assert {volume.get(pos).id for pos in band} == {"minecraft:waxed_cut_copper"}
    assert any(volume.get(pos) == changed for pos in attempted - band)


def test_multi_building_decoration_density_isolation() -> None:
    """複数棟シーンで密度 1.00 の棟が、密度 0.00 や未指定 (None) の他棟へ一切干渉しないこと。"""
    story_template = [
        {
            "id": "s1",
            "height": 5,
            "parts": [
                {"id": "door", "host": "south", "type": "opening.framed_door", "u": 4, "v": 0},
                {"id": "win", "host": "north", "type": "opening.shuttered_window", "u": 3, "v": 1, "size": [3, 3]},
            ],
        }
    ]
    b_high = {
        "id": "b_high",
        "origin": [0, 0],
        "size": [9, 7],
        "facing": "south",
        "decorationDensity": 1.00,
        "stories": story_template,
        "roof": {"type": "gable", "axis": "x", "overhang": 1, "backing": True},
    }
    b_zero = {
        "id": "b_zero",
        "origin": [16, 0],
        "size": [9, 7],
        "facing": "south",
        "decorationDensity": 0.00,
        "stories": story_template,
        "roof": {"type": "gable", "axis": "x", "overhang": 1, "backing": True},
    }
    b_none = {
        "id": "b_none",
        "origin": [32, 0],
        "size": [9, 7],
        "facing": "south",
        "stories": story_template,
        "roof": {"type": "gable", "axis": "x", "overhang": 1, "backing": True},
    }

    combined = compile_authoring_ir(
        {
            "irVersion": AUTHORING_IR_VERSION,
            "style": "stone_keep",
            "buildings": [b_high, b_zero, b_none],
        }
    )
    solo_zero = compile_authoring_ir(
        {"irVersion": AUTHORING_IR_VERSION, "style": "stone_keep", "buildings": [b_zero]}
    )
    solo_none = compile_authoring_ir(
        {"irVersion": AUTHORING_IR_VERSION, "style": "stone_keep", "buildings": [b_none]}
    )

    def _extract_region_cells(vol: BlockVolume, x_min: int, x_max: int) -> dict[Vec3, tuple[str, str | None]]:
        return {
            pos: (st.to_string(), vol.source_id_at(pos))
            for pos, st in vol
            if x_min <= pos.x <= x_max
        }

    # b_zero (x in [14..26]) と b_none (x in [30..42]) が単独コンパイル結果と完全一致
    assert _extract_region_cells(combined.volume, 14, 26) == _extract_region_cells(solo_zero.volume, 14, 26)
    assert _extract_region_cells(combined.volume, 30, 42) == _extract_region_cells(solo_none.volume, 30, 42)

    # b_high に属する自動装飾・風化のみが存在し、b_zero / b_none 側には decor sourceId が付かない
    all_sids = {combined.volume.source_id_at(pos) for pos, _ in combined.volume}
    assert any(sid and sid.startswith("b_high.decor.") for sid in all_sids)
    assert not any(sid and sid.startswith("b_zero.decor.") for sid in all_sids)
    assert not any(sid and sid.startswith("b_none.decor.") for sid in all_sids)


# ---------------------------------------------------------------------------
# 3. 基本地形 5 種 × 5 密度: d=0.00 ゼロ・単調増加・テーマ差・None 後方互換
# ---------------------------------------------------------------------------


def _count_basic_terrain_decor(volume: BlockVolume) -> dict[str, int]:
    counts = {"slab": 0, "snow_layer": 0, "flora": 0, "pebble": 0, "boulder": 0, "tree": 0}
    for pos, _ in volume:
        sid = volume.source_id_at(pos) or ""
        if sid == "terrain.surface.slab":
            counts["slab"] += 1
        elif sid == "terrain.surface.snow_layer":
            counts["snow_layer"] += 1
        elif sid == "terrain.decor.flora":
            counts["flora"] += 1
        elif sid == "terrain.decor.pebble":
            counts["pebble"] += 1
        elif sid == "terrain.decor.boulder":
            counts["boulder"] += 1
        elif sid.startswith("vegetation.tree."):
            counts["tree"] += 1
    counts["total"] = sum(counts.values())
    return counts


@pytest.mark.parametrize("kind", VALID_TERRAIN_KINDS)
def test_basic_terrain_five_kinds_five_densities_monotonic(kind: str) -> None:
    totals: list[int] = []
    surface_decor_totals: list[int] = []

    for d in DENSITY_ANCHORS_TEST:
        spec = TerrainSpec(
            kind=kind,  # type: ignore[arg-type]
            size_x=48,
            size_y=40,
            size_z=48,
            seed=101 + VALID_TERRAIN_KINDS.index(kind),  # type: ignore[arg-type]
            smooth_slopes=True,
            snow_layers=True,
            vegetation=VegetationSpec(min_distance=8.0),
            decoration_density=d,
        )
        field = generate_basic_terrain(spec)
        stats = _count_basic_terrain_decor(field.volume)

        if d == 0.00:
            assert stats["total"] == 0, f"{kind} d=0.00 で装飾が残っています: {stats}"
            assert len(field.tree_placements) == 0

        totals.append(stats["total"])
        surface_decor_totals.append(stats["flora"] + stats["pebble"] + stats["boulder"])

    for i in range(len(surface_decor_totals) - 1):
        assert surface_decor_totals[i] <= surface_decor_totals[i + 1], (
            f"{kind} で地表装飾が単調増加しません: {dict(zip(DENSITY_ANCHORS_TEST, surface_decor_totals))}"
        )
    for i in range(len(totals) - 1):
        assert totals[i] <= totals[i + 1], (
            f"{kind} で総装飾セル数が単調非減少になりません: {dict(zip(DENSITY_ANCHORS_TEST, totals))}"
        )
    assert totals[0] == 0
    assert totals[0] < totals[2] < totals[4], (
        f"{kind} で総装飾セル数が増えていません: {dict(zip(DENSITY_ANCHORS_TEST, totals))}"
    )


def test_basic_terrain_none_backward_compatibility_and_theme_diff() -> None:
    # None 未指定時は既存挙動と完全一致（地表装飾 sourceId ゼロかつ source_id_table も従来 13 種と完全一致）
    spec_none = TerrainSpec(kind="hill", size_x=32, size_y=32, size_z=32, seed=7)
    field_none = generate_basic_terrain(spec_none)
    stats_none = _count_basic_terrain_decor(field_none.volume)
    assert stats_none["flora"] == 0
    assert stats_none["pebble"] == 0
    assert stats_none["boulder"] == 0
    assert stats_none["slab"] == 0
    expected_legacy_sources = (
        None,
        "terrain.bedrock",
        "terrain.strata.deep",
        "terrain.strata.rock",
        "terrain.strata.cliff",
        "terrain.strata.subsoil",
        "terrain.surface.grass",
        "terrain.surface.slope",
        "terrain.surface.shore",
        "terrain.surface.alpine",
        "terrain.surface.snow",
        "terrain.water",
        "terrain.surface.slab",
        "terrain.surface.snow_layer",
    )
    assert field_none.volume.source_id_table == expected_legacy_sources

    # plain (草花多め) vs mountain_ridge (礫・露岩多め) のテーマ差
    f_plain = generate_basic_terrain(
        TerrainSpec(kind="plain", size_x=48, size_y=40, size_z=48, seed=33, decoration_density=0.80)
    )
    f_mtn = generate_basic_terrain(
        TerrainSpec(kind="mountain_ridge", size_x=48, size_y=40, size_z=48, seed=33, decoration_density=0.80)
    )
    s_plain = _count_basic_terrain_decor(f_plain.volume)
    s_mtn = _count_basic_terrain_decor(f_mtn.volume)
    assert s_plain["flora"] > s_mtn["flora"]
    assert (s_mtn["pebble"] + s_mtn["boulder"]) > (s_plain["pebble"] + s_plain["boulder"])


# ---------------------------------------------------------------------------
# 4. 大型地形 3 プリセット × 5 密度: 単調増加・テーマ差・64xYx64 ストリーミング完全一致
# ---------------------------------------------------------------------------


def _count_large_terrain_decor(vol: RegionVolume) -> dict[str, int]:
    counts = {"slab": 0, "snow_layer": 0, "flora": 0, "pebble": 0, "boulder": 0, "tree": 0}
    src_table = vol.source_id_table
    raw_src = vol._source_ids
    for s_idx, sid in enumerate(src_table):
        if not sid:
            continue
        cnt = int(np.count_nonzero(raw_src == s_idx))
        if cnt == 0:
            continue
        if sid == "terrain.surface.slab":
            counts["slab"] += cnt
        elif sid == "terrain.surface.snow_layer":
            counts["snow_layer"] += cnt
        elif sid == "terrain.decor.flora":
            counts["flora"] += cnt
        elif sid == "terrain.decor.pebble":
            counts["pebble"] += cnt
        elif sid == "terrain.decor.boulder":
            counts["boulder"] += cnt
        elif sid.startswith("vegetation.tree."):
            counts["tree"] += cnt
    counts["total"] = sum(counts.values())
    return counts


@pytest.mark.parametrize("preset", VALID_LARGE_TERRAIN_PRESETS)
def test_large_terrain_three_presets_five_densities_monotonic_and_streaming_bit_match(
    tmp_path: Path,
    preset: str,
) -> None:
    totals: list[int] = []
    surface_totals: list[int] = []
    seed = 202612 + VALID_LARGE_TERRAIN_PRESETS.index(preset)  # type: ignore[arg-type]

    for d in DENSITY_ANCHORS_TEST:
        spec = LargeTerrainSpec(
            preset=preset,  # type: ignore[arg-type]
            size_x=128,
            size_y=64,
            size_z=128,
            origin=Vec3(-32, 0, 16),
            seed=seed,
            tile_x=64,
            tile_z=64,
            smooth_slopes=True,
            snow_layers=True,
            enable_vegetation=True,
            decoration_density=d,
        )
        single_vol = generate_large_terrain_volume(spec)
        stats = _count_large_terrain_decor(single_vol)

        if d == 0.00:
            assert stats["total"] == 0, f"{preset} d=0.00 で装飾が残っています: {stats}"

        totals.append(stats["total"])
        surface_totals.append(stats["flora"] + stats["pebble"] + stats["boulder"])

        # 全 5 密度で単一生成 vs 64xYx64 タイル分割のビット完全一致 & 境界連続性 0 違反
        spool = RegionSpool(
            tmp_path / f"{preset}_d{int(d * 100)}.spool",
            spec.bounds,
            store_sources=True,
        )
        gen_stats = generate_large_terrain_to_spool(spec, spool)
        assert gen_stats.required_halo == compute_required_halo(spec)
        assert gen_stats.written_cells == len(single_vol)
        _assert_spool_equals_volume(spool, single_vol)

        report = verify_tile_boundary_continuity(spool, tile_x=64, tile_z=64)
        assert report.ok, f"{preset} d={d} で境界違反: {report.issues}"
        assert report.water_discontinuities == 0
        assert report.floating_blocks == 0
        assert report.severed_trees == 0

    for i in range(len(surface_totals) - 1):
        assert surface_totals[i] <= surface_totals[i + 1], (
            f"{preset} 地表装飾が単調増加しません: {dict(zip(DENSITY_ANCHORS_TEST, surface_totals))}"
        )
    for i in range(len(totals) - 1):
        assert totals[i] <= totals[i + 1], (
            f"{preset} 総装飾セル数が単調非減少になりません: {dict(zip(DENSITY_ANCHORS_TEST, totals))}"
        )
    assert totals[0] == 0
    assert totals[0] < totals[2] < totals[4], (
        f"{preset} 総装飾セル数が増えていません: {dict(zip(DENSITY_ANCHORS_TEST, totals))}"
    )


def test_large_terrain_theme_diff() -> None:
    """river_valley vs alpine_basin のテーマ差を検証する。"""
    rv_spec = LargeTerrainSpec(
        preset="river_valley",
        size_x=96,
        size_y=64,
        size_z=96,
        origin=Vec3(0, 0, 0),
        seed=555,
        tile_x=32,
        tile_z=32,
        decoration_density=0.80,
    )
    ab_spec = LargeTerrainSpec(
        preset="alpine_basin",
        size_x=96,
        size_y=64,
        size_z=96,
        origin=Vec3(0, 0, 0),
        seed=555,
        tile_x=32,
        tile_z=32,
        decoration_density=0.80,
    )
    rv_vol = generate_large_terrain_volume(rv_spec)
    ab_vol = generate_large_terrain_volume(ab_spec)
    rv_stats = _count_large_terrain_decor(rv_vol)
    ab_stats = _count_large_terrain_decor(ab_vol)

    # river_valley は草花豊富、alpine_basin は草花控えめ・礫/露岩多め
    assert rv_stats["flora"] > ab_stats["flora"]
    assert (ab_stats["pebble"] + ab_stats["boulder"]) > (rv_stats["pebble"] + rv_stats["boulder"])


@pytest.mark.parametrize("preset", VALID_LARGE_TERRAIN_PRESETS)
def test_large_terrain_32x32_streaming_all_presets_five_densities(
    tmp_path: Path,
    preset: str,
) -> None:
    """全 3 プリセット × 全 5 密度で 32xYx32 タイル分割ストリーミングがビット完全一致＆境界違反 0 であること。"""
    seed = 777 + VALID_LARGE_TERRAIN_PRESETS.index(preset)  # type: ignore[arg-type]
    for d in DENSITY_ANCHORS_TEST:
        spec_32 = LargeTerrainSpec(
            preset=preset,  # type: ignore[arg-type]
            size_x=96,
            size_y=56,
            size_z=96,
            origin=Vec3(10, 0, -20),
            seed=seed,
            tile_x=32,
            tile_z=32,
            decoration_density=d,
        )
        vol = generate_large_terrain_volume(spec_32)
        spool = RegionSpool(
            tmp_path / f"{preset}_32_d{int(d * 100)}.spool",
            spec_32.bounds,
            store_sources=True,
        )
        generate_large_terrain_to_spool(spec_32, spool)
        _assert_spool_equals_volume(spool, vol)
        report = verify_tile_boundary_continuity(spool, tile_x=32, tile_z=32)
        assert report.ok, f"32x32 {preset} d={d} 境界違反: {report.issues}"
        assert report.water_discontinuities == 0
        assert report.floating_blocks == 0
        assert report.severed_trees == 0
