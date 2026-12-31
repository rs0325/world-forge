"""Issue #24 (Wave 3A / Track A-1) 単体テスト:
decorationDensity 連動の micro_ops 基本装飾自動適用、欠落装飾ロール補完、
および次 Wave (#26) 向け locked_stairs_out 非破壊ロック受け口を検証する。
"""

from __future__ import annotations

from collections import deque
from typing import Any

import pytest

from worldforge.blockdata.physical import get_default_physical_shape_registry
from worldforge.ir.auto_state import AutoStateLinker
from worldforge.ir.compiler import _building_outline, compile_authoring_ir
from worldforge.ir.decoration import (
    MaterialPaletteResolver,
    _apply_auto_plinth,
    _derive_decor_roles,
    _make_column_frame,
    _select_frieze_material,
    apply_building_decorations,
    evaluate_building_decoration,
    resolve_building_decoration_profile,
)
from worldforge.ir.constraints import PlacementConstraints
from worldforge.ir.micro_ops import surface_pattern
from worldforge.ir.orientation import is_six_face_uniform
from worldforge.ir.palette_resolver import resolve_visual_profile, validate_layer_group_mixing
from worldforge.ir.schema import AUTHORING_IR_VERSION, NormalizedBuilding
from worldforge.model.block import BlockState
from worldforge.model.transform import DIRECTIONS
from worldforge.model.vec import Vec3
from worldforge.storage.volume import BlockVolume, CellAttributes
from worldforge.verify.contact import is_air_state
from worldforge.verify.engine import VerificationEngine, _default_visual_shape_resolver
from worldforge.verify.texturing import evaluate_texturing_quality

_FULL_FACE_WORD = 0xFFFFFFFFFFFFFFFF
_PHYSICAL_SHAPES = get_default_physical_shape_registry()


def _is_full_opaque(state: BlockState | None) -> bool:
    if state is None or is_air_state(state):
        return False
    vshape = _default_visual_shape_resolver(state, _PHYSICAL_SHAPES)
    return bool(all(int(w) == _FULL_FACE_WORD for w in vshape.vis_face16.flat))


def _has_interior_leak(volume: BlockVolume, seed: Vec3) -> bool:
    """6 面 256px フル不透過ブロック以外を透過とみなす BFS で気密破綻を検出する。"""
    bounds = volume.bounds()
    if bounds is None or not is_air_state(volume.get(seed)):
        return True
    min_x, min_y, min_z = bounds.min.x - 1, bounds.min.y - 1, bounds.min.z - 1
    max_x, max_y, max_z = bounds.max.x + 1, bounds.max.y + 1, bounds.max.z + 1
    visited: set[Vec3] = {seed}
    queue: deque[Vec3] = deque([seed])
    while queue:
        cur = queue.popleft()
        if (
            cur.x <= min_x or cur.x >= max_x
            or cur.y <= min_y or cur.y >= max_y
            or cur.z <= min_z or cur.z >= max_z
        ):
            return True
        for delta in DIRECTIONS.values():
            nxt = cur + delta
            if nxt not in visited and not _is_full_opaque(volume.get(nxt)):
                visited.add(nxt)
                queue.append(nxt)
    return False


def _sample_cottage_ir(
    *,
    style: str = "medieval_cottage",
    density: float | None = 1.0,
    size: list[int] | None = None,
    roles: dict[str, str] | None = None,
    story_roles: dict[str, str] | None = None,
    include_door: bool = True,
) -> dict[str, Any]:
    parts: list[dict[str, Any]] = []
    if include_door:
        parts.append({"id": "front_door", "host": "south", "type": "opening.framed_door", "u": 5, "v": 0})
    parts.append(
        {"id": "win_n", "host": "north", "type": "opening.recessed_window", "u": 3, "v": 1, "size": [2, 2]}
    )
    story: dict[str, Any] = {"id": "s1", "height": 5, "parts": parts}
    if story_roles:
        story["roles"] = dict(story_roles)
    building: dict[str, Any] = {
        "id": "b1",
        "size": size or [13, 9],
        "facing": "south",
        "stories": [story],
        "roof": {"type": "gable", "axis": "x", "overhang": 1, "backing": True},
    }
    if roles:
        building["roles"] = dict(roles)
    ir: dict[str, Any] = {
        "irVersion": AUTHORING_IR_VERSION,
        "style": style,
        "buildings": [building],
    }
    if density is not None:
        ir["decorationDensity"] = density
    return ir


def _make_minimal_building(
    *,
    building_roles: dict[str, str],
    story_roles: dict[str, str] | None = None,
) -> NormalizedBuilding:
    compiled = compile_authoring_ir(
        _sample_cottage_ir(density=None, roles=building_roles, story_roles=story_roles),
        target_stage="structural_frame",
    )
    b = compiled.normalized_ir.buildings[0]
    return NormalizedBuilding(
        id=b.id,
        source_id=b.source_id,
        origin=b.origin,
        base_y=b.base_y,
        size=b.size,
        facing=b.facing,
        entry_anchor=b.entry_anchor,
        roles=dict(building_roles),
        stories=b.stories,
        roof=b.roof,
    )


# ---------------------------------------------------------------------------
# 1. 欠落装飾ロールの MaterialPaletteResolver 補完（明示ロール保護 & キャッシュ）
# ---------------------------------------------------------------------------


def test_derive_decor_roles_fills_missing_via_palette_resolver_and_protects_explicit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    resolve_calls = 0
    orig_resolve = MaterialPaletteResolver.resolve

    def _counting_resolve(self: MaterialPaletteResolver, intent: Any) -> Any:
        nonlocal resolve_calls
        resolve_calls += 1
        return orig_resolve(self, intent)

    monkeypatch.setattr(MaterialPaletteResolver, "resolve", _counting_resolve)

    building = _make_minimal_building(
        building_roles={
            "wall": "minecraft:deepslate_bricks",
            "foundation": "minecraft:cobbled_deepslate",
            "belt_stairs": "minecraft:polished_blackstone_brick_stairs",
        }
    )
    story_roles = {
        "wall": "minecraft:deepslate_bricks",
        "accent": "minecraft:chiseled_deepslate",
    }
    cache: dict[Any, Any] = {}

    derived_first = _derive_decor_roles(
        building, story_roles, style="stone_keep", palette_cache=cache
    )
    derived_second = _derive_decor_roles(
        building, story_roles, style="stone_keep", palette_cache=cache
    )

    # 建物単位キャッシュにより MaterialPaletteResolver.resolve は 1 回のみ呼ばれる
    assert resolve_calls == 1
    assert derived_first == derived_second

    # 明示設定済みのロールは一切上書きされない
    assert derived_first["wall"] == "minecraft:deepslate_bricks"
    assert derived_first["foundation"] == "minecraft:cobbled_deepslate"
    assert derived_first["belt_stairs"] == "minecraft:polished_blackstone_brick_stairs"
    assert derived_first["accent"] == "minecraft:chiseled_deepslate"

    # 欠落ロールが MaterialPaletteResolver 経由で補完されている
    for key in (
        "trim",
        "secondary",
        "trim_stairs",
        "trim_slab",
        "corbel_stairs",
        "capital_stairs",
        "brace_stairs",
        "rafter_slab",
        "column_base",
        "backing",
    ):
        assert key in derived_first and derived_first[key].startswith("minecraft:")

    # 確定主材質 deepslate_bricks に対する変化材質 secondary は混合適性を満たす
    assert validate_layer_group_mixing(
        ("minecraft:deepslate_bricks", derived_first["secondary"])
    ).compatible is True


# ---------------------------------------------------------------------------
# 2. micro_ops 統合: beltCourse / wallTrim / denseBand の実配置・気密・非干渉
# ---------------------------------------------------------------------------


def test_belt_course_wall_trim_and_dense_band_apply_without_duplication_or_ir_mutation() -> None:
    compiled_100 = compile_authoring_ir(_sample_cottage_ir(style="medieval_cottage", density=1.00))
    vol = compiled_100.volume

    # 永続 IR・next_part_seq に自動装飾部品が混入していないこと
    story_parts = compiled_100.normalized_ir.buildings[0].stories[0].parts
    assert len(story_parts) == 2
    assert all(".decor." not in p.source_id for p in story_parts)
    assert all(".decor." not in k for k in compiled_100.normalized_ir.next_part_seq)

    belt_cells = [pos for pos, _ in vol if vol.source_id_at(pos) == "b1.decor.belt_course"]
    trim_cells = [pos for pos, _ in vol if vol.source_id_at(pos) == "b1.decor.wall_trim"]
    band_cells = [pos for pos, _ in vol if vol.source_id_at(pos) == "b1.decor.dense_band"]

    assert len(belt_cells) > 0, "profile_sweep(path_kind='line') による胴差し帯が配置されていません"
    assert len(trim_cells) > 0, "relief_recess(shadow_groove/vertical) による縦溝が配置されていません"
    assert len(band_cells) > 0, "surface_pattern による幾何帯が配置されていません"

    # belt_course は逆さ階段 (half=top) で構成される
    assert all(
        (st := vol.get(p)) is not None and st.id.endswith("_stairs") and st.get("half") == "top"
        for p in belt_cells
    )

    # wall_trim は塀フルーティング (_wall) と必要最小限の真裏 6 面 256px 気密裏打ちで構成される
    trim_stairs = [p for p in trim_cells if (st := vol.get(p)) is not None and st.id.endswith("_stairs")]
    trim_backings = [p for p in trim_cells if _is_full_opaque(vol.get(p))]
    assert len(trim_stairs) > 0
    assert len(trim_backings) == len(trim_stairs)
    assert all(vol.attributes(pos).role == "trim" for pos in trim_stairs)

    # 書込み履歴を直接記録し、belt_course / wall_trim / dense_band 間で二重上書きが 0 件であることを検証
    base = compile_authoring_ir(
        _sample_cottage_ir(style="medieval_cottage", density=None),
        target_stage="openings_trims",
    )
    building = base.normalized_ir.buildings[0]
    outline = _building_outline(building)
    profile = resolve_building_decoration_profile("medieval_cottage")
    resolved = evaluate_building_decoration(profile, 1.00)

    write_history: list[tuple[Vec3, str | None]] = []

    class _RecordingVolume(BlockVolume):
        def set(self, pos: Vec3, state: BlockState, *args: Any, **kwargs: Any) -> None:
            write_history.append((pos, kwargs.get("source_id")))
            super().set(pos, state, *args, **kwargs)

    rec_vol = _RecordingVolume()
    for pos, st in base.volume:
        BlockVolume.set(rec_vol, pos, st, base.volume.attributes(pos), source_id=base.volume.source_id_at(pos))
    write_history.clear()

    apply_building_decorations(rec_vol, building, outline, resolved, base.clearances)
    tracked_sids = {"b1.decor.belt_course", "b1.decor.wall_trim", "b1.decor.dense_band"}
    seen_pos_by_sid: dict[Vec3, list[str]] = {}
    for pos, sid in write_history:
        if sid in tracked_sids:
            seen_pos_by_sid.setdefault(pos, []).append(sid)
    overwrites = {pos: sids for pos, sids in seen_pos_by_sid.items() if len(sids) > 1}
    assert overwrites == {}, f"3 装飾間で二重書込みが発生しました: {overwrites}"

    # Stage 4 検証で error == 0 かつ ENVELOPE_GAP == 0
    engine = VerificationEngine()
    report = engine.verify(
        vol,
        build_id="track_a1_cottage_d100",
        revision=1,
        ground_y=0,
        clearances=[(c.owner_id, c.kind, c.bounds) for c in compiled_100.clearances],
        normalized_ir=compiled_100.normalized_ir,
        stage="props_weathering",
        structural_source_ids=compiled_100.structural_source_ids,
        entry_anchor=compiled_100.entry_anchor,
        traversal_targets=compiled_100.traversal_targets,
    )
    errors = [v for v in report.violations if v.severity == "error"]
    assert errors == []
    assert not any(v.code == "ENVELOPE_GAP" for v in report.violations)


@pytest.mark.parametrize("slab_type,reserved,placed", [
    ("bottom", False, True),
    ("top", False, False),
    ("bottom", True, False),
])
def test_auto_plinth_corner_requires_real_contact_and_an_unreserved_cell(slab_type, reserved, placed) -> None:
    building = compile_authoring_ir(
        _sample_cottage_ir(density=None), target_stage="envelope_roof",
    ).normalized_ir.buildings[0]
    base = Vec3(0, building.base_y, 0)
    corner = base + DIRECTIONS["north"] + DIRECTIONS["west"]
    volume = BlockVolume()
    volume.set(base, BlockState.of("minecraft:stone_bricks"))
    neighbor = BlockState.of("minecraft:stone_brick_slab").with_property("type", slab_type)
    for face in ("north", "west"):
        volume.set(base + DIRECTIONS[face], neighbor)
    if reserved:
        volume.set(corner, BlockState.of("minecraft:air"), CellAttributes(reserved=True))

    added = _apply_auto_plinth(
        volume, building, {(base.x, base.z): ("north", "west")},
        {"door_step": "minecraft:stone_brick_slab"}, (),
    )

    assert added == int(placed)
    assert (not is_air_state(volume.get(corner))) == placed
    assert bool(volume.attributes(corner).reserved) == reserved


@pytest.mark.parametrize("style", ["medieval_cottage", "stone_keep", "japanese_hall"])
@pytest.mark.parametrize("height", [4, 5])
def test_ordinary_building_keeps_simple_corner_capitals(style, height) -> None:
    ir = _sample_cottage_ir(style=style, include_door=False)
    ir["buildings"][0]["stories"][0]["height"] = height
    volume = compile_authoring_ir(ir).volume
    sources = {volume.source_id_at(pos) for pos in volume.positions()}

    assert "b1.decor.column_capital" in sources
    assert "b1.decor.curved_column_capital" not in sources
    if height == 4:
        assert "b1.decor.belt_course" not in sources


def test_large_story_can_promote_corner_capitals() -> None:
    ir = _sample_cottage_ir(size=[15, 13], include_door=False)
    ir["buildings"][0]["stories"][0]["height"] = 6
    volume = compile_authoring_ir(ir).volume
    assert any(volume.source_id_at(pos) == "b1.decor.curved_column_capital" for pos in volume.positions())


def test_belt_course_on_low_stories_marks_only_the_story_boundary() -> None:
    ir = _sample_cottage_ir(include_door=False)
    stories = ir["buildings"][0]["stories"]
    stories[0]["height"] = 4
    stories.append({"id": "s2", "height": 4, "parts": []})
    result = compile_authoring_ir(ir)
    volume = result.volume
    belt_y = {pos.y for pos in volume.positions() if volume.source_id_at(pos) == "b1.decor.belt_course"}
    assert belt_y == {result.normalized_ir.buildings[0].stories[1].base_y}


def test_wall_trim_shadow_groove_preserves_full_opaque_airtight_envelope() -> None:
    """開口なし気密棟で wallTrim 縦溝適用後も 6 面 256px 裏打ちと室内気密が完全維持されることを検証する。"""
    ir = {
        "irVersion": AUTHORING_IR_VERSION,
        "style": "medieval_cottage",
        "decorationDensity": 0.80,
        "buildings": [
            {
                "id": "sealed",
                "size": [11, 9],
                "facing": "south",
                "stories": [{"id": "s1", "height": 5, "parts": []}],
                "roof": {"type": "gable", "axis": "x", "overhang": 1, "backing": True},
            }
        ],
    }
    compiled = compile_authoring_ir(ir)
    vol = compiled.volume
    trim_stairs = [
        p
        for p, st in vol
        if vol.source_id_at(p) == "sealed.decor.wall_trim" and st.id.endswith("_stairs")
    ]
    assert len(trim_stairs) > 0, "気密棟に wall_trim 縦溝が配置されていません"

    # 1. VerificationEngine で ENVELOPE_GAP == 0
    engine = VerificationEngine()
    report = engine.verify(
        vol,
        build_id="sealed_wall_trim_airtight",
        revision=1,
        ground_y=0,
        normalized_ir=compiled.normalized_ir,
        stage="props_weathering",
    )
    assert not any(v.code == "ENVELOPE_GAP" for v in report.violations)

    # 2. 切妻屋根階段の影響を除き壁・床・縦溝の気密を直接検証するため天井面を閉じた上で非フル透過 BFS
    sealed_check = BlockVolume()
    for pos, st in vol:
        sealed_check.set(pos, st, vol.attributes(pos), source_id=vol.source_id_at(pos))
    cap = BlockState.of("minecraft:stone_bricks")
    for x in range(1, 10):
        for z in range(1, 8):
            sealed_check.set(Vec3(x, 5, z), cap, source_id="test.ceiling_cap")
    assert _has_interior_leak(sealed_check, Vec3(5, 2, 4)) is False


def test_frieze_material_uses_same_wood_species_and_honors_constraints() -> None:
    wall = BlockState.of("minecraft:oak_planks")
    roles = {
        "accent": "minecraft:birch_planks",
        "secondary": "minecraft:stripped_oak_log",
        "trim": "minecraft:stone_brick_wall",
    }
    material = _select_frieze_material(wall, roles, None)
    assert material == BlockState.of("minecraft:stripped_oak_wood", axis="x")
    assert _select_frieze_material(
        wall, roles, PlacementConstraints(denied_blocks=frozenset({material.id}))
    ) is None


@pytest.mark.parametrize("density", (0.92, 1.0))
def test_dense_band_matches_explicit_micro_op_and_improves_wall_boundary(density: float) -> None:
    base = compile_authoring_ir(_sample_cottage_ir(density=None), target_stage="openings_trims")
    building = base.normalized_ir.buildings[0]
    profile = resolve_building_decoration_profile("medieval_cottage")
    constraints = PlacementConstraints(
        survival_obtainable_only=True, survival_constructible_only=True,
        normal_placement_only=True, survival_state_only=True, respect_physics=True,
    )
    auto = BlockVolume()
    for pos, state in base.volume:
        auto.set(pos, state, base.volume.attributes(pos), source_id=base.volume.source_id_at(pos))
    apply_building_decorations(
        auto, building, _building_outline(building), evaluate_building_decoration(profile, density),
        base.clearances, constraints=constraints,
    )

    by_face: dict[str, list[Vec3]] = {}
    for pos, _ in auto:
        if auto.source_id_at(pos) == "b1.decor.dense_band":
            face = auto.attributes(pos).face
            assert face in ("north", "south", "west", "east")
            by_face.setdefault(face, []).append(pos)
    assert by_face
    face, positions = next(iter(by_face.items()))
    first = positions[0]
    frame = _make_column_frame(face, first.x, first.y, first.z)
    ordered = sorted(positions, key=lambda pos: pos.x * frame.u_axis.x + pos.z * frame.u_axis.z)
    start = ordered[0]
    frame = _make_column_frame(face, start.x, start.y, start.z)
    run = [start]
    for pos in ordered[1:]:
        if pos != run[-1] + frame.u_axis:
            break
        run.append(pos)
    assert len(run) >= 3
    result = surface_pattern(
        base.volume, frame, u0=0, v0=0, w0=0, width=len(run), height=1, pattern="inlay",
        inlay_mask=("#" * len(run),), align="center",
        roles={"band": "minecraft:stripped_oak_wood[axis=x]"},
        primary_role="band", secondary_role="band", constraints=constraints, source_id="explicit_band",
    )
    assert set(result.placed_cells) == set(run)
    for pos in run:
        assert base.volume.get(pos) == auto.get(pos)
        assert base.volume.attributes(pos).role == auto.attributes(pos).role == "wall"
        assert _is_full_opaque(auto.get(pos))

    reference = BlockVolume()
    frieze = BlockVolume()
    wall_id = "minecraft:oak_planks"
    for pos, state in auto:
        sid = auto.source_id_at(pos) or ""
        attrs = auto.attributes(pos)
        if ".walls." in sid:
            reference.set(pos, state, attrs)
            frieze.set(pos, state, attrs)
        elif sid == "b1.decor.dense_band":
            assert is_six_face_uniform(state.id)
            wood = resolve_visual_profile(state, face=attrs.face)
            wall = resolve_visual_profile(wall_id, face=attrs.face)
            assert wood.directionality_kind == wall.directionality_kind == "horizontal"
            assert validate_layer_group_mixing((wall_id, state.id)).compatible
            reference.set(pos, BlockState.of("minecraft:stripped_oak_log", axis="y"), attrs)
            frieze.set(pos, state, attrs)
    before = evaluate_texturing_quality(reference, primary_block=wall_id)
    after = evaluate_texturing_quality(frieze, primary_block=wall_id)
    assert after.boundary_score > before.boundary_score
    assert after.overall_score > before.overall_score


# ---------------------------------------------------------------------------
# 3. decorationDensity=None 後方互換 & d=0.00 ゼロ装飾
# ---------------------------------------------------------------------------


def test_none_density_leaves_source_id_table_and_volume_untouched() -> None:
    compiled_none = compile_authoring_ir(_sample_cottage_ir(density=None))
    assert not any(sid and ".decor." in sid for sid in compiled_none.volume.source_id_table)

    compiled_zero = compile_authoring_ir(_sample_cottage_ir(density=0.00))
    d0_decor = [
        pos
        for pos, _ in compiled_zero.volume
        if (sid := compiled_zero.volume.source_id_at(pos)) is not None and ".decor." in sid
    ]
    assert d0_decor == []


# ---------------------------------------------------------------------------
# 4. 次 Wave (#26) 向け locked_stairs_out 受け口と上書き整合
# ---------------------------------------------------------------------------


def test_apply_building_decorations_locked_stairs_out_and_overwrite_consistency() -> None:
    base = compile_authoring_ir(_sample_cottage_ir(style="medieval_cottage", density=None), target_stage="openings_trims")
    building = base.normalized_ir.buildings[0]
    outline = _building_outline(building)
    profile = resolve_building_decoration_profile("medieval_cottage")
    resolved = evaluate_building_decoration(profile, 1.00)

    # 1. locked_stairs_out 省略の既存呼び出し互換
    vol_compat = BlockVolume()
    for pos, st in base.volume:
        vol_compat.set(pos, st, base.volume.attributes(pos), source_id=base.volume.source_id_at(pos))
    added_compat = apply_building_decorations(vol_compat, building, outline, resolved, base.clearances)
    assert added_compat > 0

    # 2. locked_stairs_out 指定で profile_sweep 階段が返却され、非階段・非ロック階段双方の上書きで旧ロックが解除される
    vol_locked = BlockVolume()
    for pos, st in base.volume:
        vol_locked.set(pos, st, base.volume.attributes(pos), source_id=base.volume.source_id_at(pos))
    # 事前に plinth（非階段）が上書きする位置と、rafter_tails（非ロック階段）が上書きする位置を仮ロック登録
    stale_non_stair_pos = Vec3(building.origin[0] + 2, building.base_y, building.origin[1] - 1)
    assert building.roof is not None
    rafter_stair_pos = next(
        pos
        for pos, st in vol_compat
        if vol_compat.source_id_at(pos) == "b1.decor.rafter_tails" and st.id.endswith("_stairs")
    )
    locked_out: set[Vec3] = {stale_non_stair_pos, rafter_stair_pos}

    added_locked = apply_building_decorations(
        vol_locked,
        building,
        outline,
        resolved,
        base.clearances,
        locked_stairs_out=locked_out,
    )
    assert added_locked == added_compat
    assert stale_non_stair_pos not in locked_out
    # 非ロック階段による階段同士の上書きでも、対象座標が階段のまま旧ロックが確実に解除されていること
    overwritten_stair = vol_locked.get(rafter_stair_pos)
    assert overwritten_stair is not None and overwritten_stair.id.endswith("_stairs")
    assert rafter_stair_pos not in locked_out
    assert len(locked_out) > 0

    # 返却された全ロック座標は階段であり、AutoStateLinker 適用後も facing/half/shape が 100% 保持される
    before_props: dict[Vec3, tuple[str, str | None, str | None, str | None]] = {}
    for pos in locked_out:
        st = vol_locked.get(pos)
        assert st is not None and st.id.endswith("_stairs")
        before_props[pos] = (st.id, st.get("facing"), st.get("half"), st.get("shape"))

    linker = AutoStateLinker()
    linker.apply(vol_locked, locked_positions=locked_out)
    for pos, expected in before_props.items():
        st = vol_locked.get(pos)
        assert st is not None
        assert (st.id, st.get("facing"), st.get("half"), st.get("shape")) == expected
