"""WF-22: 2D 距離場複合屋根ソルバ（寄棟・L/T字多翼切妻・入母屋・ドーマー）の単体・反証テスト。"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import json

import jsonschema
import pytest

from worldforge.ir.compiler import compile_authoring_ir
from worldforge.ir.normalizer import normalize_authoring_ir
from worldforge.model.errors import WorldForgeError

from worldforge.ir.compound_roof import (
    CompoundRoofSpec,
    DormerSpec,
    RoofWing,
    compile_compound_roof,
)
from worldforge.ir.schema import load_parts_catalog
from worldforge.model.block import BlockState
from worldforge.model.vec import Vec3
from worldforge.storage.volume import BlockVolume, CellAttributes
from worldforge.verify.engine import VerificationEngine

_PARTS_JSON = (
    Path(__file__).resolve().parents[2] / "data" / "parts" / "compound_roof_parts.json"
)
_AIR = BlockState.parse("minecraft:air")


def _build_multi_wing_shell(
    wings: Sequence[RoofWing],
    *,
    ground_y: int = 0,
    wall_height: int = 4,
    interior_pillars: Sequence[tuple[int, int]] = (),
    foundation_id: str = "minecraft:stone_bricks",
    floor_id: str = "minecraft:oak_planks",
    wall_id: str = "minecraft:oak_planks",
    pillar_id: str = "minecraft:oak_log[axis=y]",
) -> tuple[BlockVolume, set[tuple[int, int]]]:
    """多翼建築の土台・床・外壁・任意の内部支持柱を BlockVolume へ構築する。"""
    vol = BlockVolume()
    wall_mask: set[tuple[int, int]] = set()
    for w in wings:
        for x in range(w.x0, w.x1 + 1):
            for z in range(w.z0, w.z1 + 1):
                wall_mask.add((x, z))

    foundation = BlockState.parse(foundation_id)
    floor = BlockState.parse(floor_id)
    wall = BlockState.parse(wall_id)
    pillar = BlockState.parse(pillar_id)

    for x, z in sorted(wall_mask):
        is_perimeter = any(
            (x + dx, z + dz) not in wall_mask
            for dx, dz in ((0, -1), (0, 1), (-1, 0), (1, 0))
        )
        if is_perimeter:
            vol.set(
                Vec3(x, ground_y, z),
                foundation,
                CellAttributes(role="foundation", element="foundation"),
                source_id="building.foundation",
            )
            for y in range(ground_y + 1, ground_y + wall_height + 1):
                vol.set(
                    Vec3(x, y, z),
                    wall,
                    CellAttributes(role="wall", element="wall"),
                    source_id="building.wall",
                )
        else:
            vol.set(
                Vec3(x, ground_y, z),
                floor,
                CellAttributes(role="floor", element="floor"),
                source_id="building.floor",
            )

    for px, pz in interior_pillars:
        vol.set(
            Vec3(px, ground_y, pz),
            foundation,
            CellAttributes(role="foundation", element="pillar_base"),
            source_id="building.foundation",
        )
        for y in range(ground_y + 1, ground_y + wall_height + 2):
            vol.set(
                Vec3(px, y, pz),
                pillar,
                CellAttributes(role="pillar", element="interior_pillar"),
                source_id="building.pillar",
            )

    return vol, wall_mask


def _extend_pillars_to_roof(
    vol: BlockVolume,
    interior_pillars: Sequence[tuple[int, int]],
    *,
    start_y: int,
    pillar_id: str = "minecraft:oak_log[axis=y]",
) -> None:
    """内部支持柱を屋根裏打ちの直下まで立ち上げて構造支持を接続する。"""
    bounds = vol.bounds()
    if bounds is None:
        return
    pillar = BlockState.parse(pillar_id)
    for px, pz in interior_pillars:
        roof_y: int | None = None
        for y in range(start_y, bounds.max.y + 1):
            st = vol.get(Vec3(px, y, pz))
            if st is not None and st.id != "minecraft:air":
                roof_y = y
                break
        if roof_y is None:
            continue
        for y in range(start_y, roof_y):
            vol.set(
                Vec3(px, y, pz),
                pillar,
                CellAttributes(role="pillar", element="interior_pillar"),
                source_id="building.pillar",
            )


def _verify_clean(vol: BlockVolume, *, build_id: str, clearances=()) -> None:
    """VerificationEngine で全エラー 0 件（ピンホール・擬似浮遊・非接地すべて 0 件）を検証する。"""
    engine = VerificationEngine()
    clearance_inputs = [(c.owner_id, c.kind, c.bounds) for c in clearances]
    report = engine.verify(
        vol,
        build_id=build_id,
        revision=1,
        ground_y=0,
        clearances=clearance_inputs,
    )
    codes = [v.code for v in report.violations]
    assert report.violations == (), (
        f"{build_id} で予期しない検証違反が検出されました ({codes}): "
        + "; ".join(f"{v.code}@{v.bounds}: {v.message}" for v in report.violations)
    )


def _stair_shapes(vol: BlockVolume, positions: Sequence[Vec3]) -> set[str]:
    shapes: set[str] = set()
    for pos in positions:
        st = vol.get(pos)
        if st is not None and st.id.endswith("_stairs"):
            sh = st.get("shape")
            if sh is not None:
                shapes.add(sh)
    return shapes


@pytest.mark.parametrize(
    ("build_id", "width", "depth"),
    [
        ("hip_odd_9x7", 9, 7),
        ("hip_even_8x8", 8, 8),
    ],
)
def test_hip_roof_odd_and_even_widths_zero_violations(
    build_id: str, width: int, depth: int
) -> None:
    """奇数幅・偶数幅の寄棟屋根が全検証エラー 0 件で、隅棟に outer_* 階段が接続する。"""
    wings = (RoofWing(x0=0, z0=0, width=width, depth=depth),)
    vol, _ = _build_multi_wing_shell(wings, wall_height=4)
    spec = CompoundRoofSpec(
        roof_type="hip",
        wings=wings,
        base_y=5,
        overhang=1,
        source_id="b1.roof",
    )
    res = compile_compound_roof(vol, spec)

    _verify_clean(vol, build_id=build_id)

    assert len(res.hip_cells) > 0
    hip_shapes = _stair_shapes(vol, res.hip_cells)
    assert hip_shapes & {"outer_left", "outer_right"}, (
        f"隅棟に outer_* コーナー階段が接続されていません: {hip_shapes}"
    )

    if width % 2 == 0 and depth % 2 == 0:
        # 偶数幅では 2 列対向階段＋棟冠が維持される
        assert len(res.ridge_cells) >= 4
        for rpos in res.ridge_cells:
            st = vol.get(rpos)
            assert st is not None and st.id.endswith("_stairs")
            cap = vol.get(rpos + Vec3(0, 1, 0))
            assert cap is not None and cap.id.endswith("_slab")


def test_l_shape_gable_multi_mixed_even_odd_zero_violations() -> None:
    """L 字多翼（奇数幅主棟 11x7 + 偶数幅袖棟 6x6）で全検証エラー 0 件・谷樋 inner_* 接続。"""
    wings = (
        RoofWing(x0=0, z0=0, width=11, depth=7, axis="x", wing_id="main"),
        RoofWing(x0=0, z0=7, width=6, depth=6, axis="z", wing_id="side"),
    )
    vol, _ = _build_multi_wing_shell(wings, wall_height=4, interior_pillars=((4, 4),))
    spec = CompoundRoofSpec(
        roof_type="gable_multi",
        wings=wings,
        base_y=5,
        overhang=1,
        source_id="l_house.roof",
    )
    res = compile_compound_roof(vol, spec)

    _verify_clean(vol, build_id="l_shape_mixed_even_odd")

    assert len(res.valley_cells) > 0
    valley_shapes = _stair_shapes(vol, res.valley_cells)
    assert valley_shapes & {"inner_left", "inner_right"}, (
        f"L 字谷樋に inner_* コーナー階段が接続されていません: {valley_shapes}"
    )

    # 偶数幅袖棟（x=0..5, 中央 x=2, 3）の 2 列対向階段＋2 列棟冠を検証
    for z in range(9, 13):
        lo = vol.get(Vec3(2, 8, z))
        hi = vol.get(Vec3(3, 8, z))
        assert lo is not None and lo.id.endswith("_stairs") and lo.get("facing") == "east"
        assert hi is not None and hi.id.endswith("_stairs") and hi.get("facing") == "west"
        assert vol.get(Vec3(2, 9, z)) == BlockState.parse("minecraft:spruce_slab[type=bottom]")
        assert vol.get(Vec3(3, 9, z)) == BlockState.parse("minecraft:spruce_slab[type=bottom]")


def test_t_shape_gable_multi_zero_violations() -> None:
    """T 字多翼（主棟 13x7 + 中央袖棟 5x6）で全検証エラー 0 件・両側谷樋が接続する。"""
    wings = (
        RoofWing(x0=0, z0=0, width=13, depth=7, axis="x", wing_id="main"),
        RoofWing(x0=4, z0=7, width=5, depth=6, axis="z", wing_id="stem"),
    )
    pillars = ((6, 4),)
    vol, _ = _build_multi_wing_shell(wings, wall_height=4, interior_pillars=pillars)
    spec = CompoundRoofSpec(
        roof_type="gable_multi",
        wings=wings,
        base_y=5,
        overhang=1,
        source_id="t_house.roof",
    )
    res = compile_compound_roof(vol, spec)
    _extend_pillars_to_roof(vol, pillars, start_y=6)

    _verify_clean(vol, build_id="t_shape_gable_multi")

    assert len(res.valley_cells) >= 4
    valley_shapes = _stair_shapes(vol, res.valley_cells)
    assert valley_shapes & {"inner_left", "inner_right"}


def test_irimoya_roof_zero_violations() -> None:
    """入母屋（半寄棟）屋根が全検証エラー 0 件で、下部隅棟と上部破風妻壁を両立する。"""
    catalog = load_parts_catalog(_PARTS_JSON)
    roles = catalog["styles"]["irimoya_manor"]["roles"]
    wings = (RoofWing(x0=0, z0=0, width=13, depth=9, axis="x"),)
    pillars = ((3, 4), (6, 4), (9, 4))
    vol, _ = _build_multi_wing_shell(
        wings,
        wall_height=4,
        interior_pillars=pillars,
        foundation_id="minecraft:andesite",
        floor_id="minecraft:birch_planks",
        wall_id="minecraft:white_concrete",
    )
    spec = CompoundRoofSpec(
        roof_type="irimoya",
        wings=wings,
        base_y=5,
        overhang=1,
        axis="x",
        irimoya_hip_height=2,
        roles=roles,
        source_id="manor.roof",
    )
    res = compile_compound_roof(vol, spec)
    _extend_pillars_to_roof(vol, pillars, start_y=6)

    _verify_clean(vol, build_id="irimoya_manor")

    # 下部寄棟の隅棟（outer_*）と上部破風妻壁（source_id=manor.roof.gable_wall）の両方が存在
    hip_shapes = _stair_shapes(vol, res.hip_cells)
    assert hip_shapes & {"outer_left", "outer_right"}
    gable_wall_cells = [
        pos for pos, _ in vol if vol.source_id_at(pos) == "manor.roof.gable_wall"
    ]
    assert len(gable_wall_cells) > 0


def test_dormer_roof_zero_violations() -> None:
    """切妻屋根＋直交突出ドーマーが全検証エラー 0 件で、窓接続・採光クリアランス・谷接合を満たす。"""
    wings = (RoofWing(x0=0, z0=0, width=11, depth=9, axis="x"),)
    vol, _ = _build_multi_wing_shell(wings, wall_height=4, interior_pillars=((3, 4), (7, 4)))
    spec = CompoundRoofSpec(
        roof_type="dormer",
        wings=wings,
        base_y=5,
        overhang=1,
        axis="x",
        dormers=(
            DormerSpec(
                face="south",
                center_u=5,
                width=3,
                window_height=2,
                front_coord=8,
                overhang=1,
                dormer_id="south_main",
            ),
        ),
        source_id="cottage.roof",
    )
    res = compile_compound_roof(vol, spec)

    _verify_clean(vol, build_id="dormer_cottage", clearances=res.clearances)

    assert len(res.clearances) == 1
    assert res.clearances[0].kind == "daylight"
    # ドーマー窓のガラス板が左右チーク壁と AutoStateLinker で自動接続していること
    win_cells = [
        (pos, st)
        for pos, st in vol
        if vol.source_id_at(pos) == "cottage.roof.dormer.south_main.window"
    ]
    assert len(win_cells) == 2
    for _, st in win_cells:
        assert st.id == "minecraft:glass_pane"
        assert st.get("east") == "true" and st.get("west") == "true"


def test_defect_injection_l_shape_valley_removed_detected() -> None:
    """欠陥注入反証: L 字谷樋の階段および裏打ちを除去すると ENVELOPE_GAP を 100% 検出する。"""
    wings = (
        RoofWing(x0=0, z0=0, width=11, depth=7, axis="x", wing_id="main"),
        RoofWing(x0=0, z0=7, width=6, depth=6, axis="z", wing_id="side"),
    )
    vol, _ = _build_multi_wing_shell(wings, wall_height=4, interior_pillars=((4, 4),))
    spec = CompoundRoofSpec(
        roof_type="gable_multi",
        wings=wings,
        base_y=5,
        overhang=1,
        source_id="l_defect.roof",
    )
    res = compile_compound_roof(vol, spec)
    assert len(res.valley_cells) > 0

    # 正常状態のゼロ違反を確認してから、L 字谷樋の裏打ち（valley_backing / corner_adjacent_backing）を除去して欠陥注入
    _verify_clean(vol, build_id="l_defect_before")

    target_valley = max(res.valley_cells, key=lambda p: p.y)
    # 谷樋直下および周囲の谷水切り裏打ちを除去すると室内空気〜外気間にピンホールが生じる
    vol.set(target_valley + Vec3(0, -1, 0), _AIR)
    for dx, dz in ((0, -1), (0, 1), (-1, 0), (1, 0)):
        nb_back = target_valley + Vec3(dx, -1, dz)
        if vol.source_id_at(nb_back) == "l_defect.roof.backing":
            vol.set(nb_back, _AIR)

    report = VerificationEngine().verify(vol, build_id="l_defect_after", revision=2, ground_y=0)
    codes = {v.code for v in report.violations}
    assert "ENVELOPE_GAP" in codes, (
        f"谷樋裏打ち除去に対して ENVELOPE_GAP が検出されませんでした: {codes}"
    )


def test_defect_injection_roof_backing_removed_detected() -> None:
    """欠陥注入反証: 屋根斜面の逆さ階段裏打ちを除去すると ENVELOPE_GAP を 100% 検出する。"""
    wings = (RoofWing(x0=0, z0=0, width=11, depth=9, axis="x"),)
    pillars = ((3, 4), (7, 4))
    vol, _ = _build_multi_wing_shell(wings, wall_height=4, interior_pillars=pillars)
    spec = CompoundRoofSpec(
        roof_type="hip",
        wings=wings,
        base_y=5,
        overhang=1,
        source_id="hip_defect.roof",
    )
    compile_compound_roof(vol, spec)
    _extend_pillars_to_roof(vol, pillars, start_y=6)
    _verify_clean(vol, build_id="hip_defect_before")

    # 屋根裏に面する直進斜面の裏打ち（soffit_backing）を 1 セル除去
    backing_targets = [
        pos
        for pos, _ in vol
        if vol.source_id_at(pos) == "hip_defect.roof.backing"
        and vol.attributes(pos).element == "soffit_backing"
    ]
    assert len(backing_targets) > 0
    vol.set(backing_targets[0], _AIR)

    report = VerificationEngine().verify(vol, build_id="hip_defect_after", revision=2, ground_y=0)
    codes = {v.code for v in report.violations}
    assert "ENVELOPE_GAP" in codes, (
        f"屋根裏打ち除去に対して ENVELOPE_GAP が検出されませんでした: {codes}"
    )


def test_source_ids_and_cell_attributes_assigned_to_all_roof_cells() -> None:
    """複合屋根が配置した全セルへ不変 sourceId と CellAttributes が付与されていること。"""
    wings = (
        RoofWing(x0=0, z0=0, width=9, depth=7, axis="x"),
        RoofWing(x0=0, z0=7, width=5, depth=5, axis="z"),
    )
    vol, _ = _build_multi_wing_shell(wings, wall_height=4)
    before_positions = set(vol.positions())

    spec = CompoundRoofSpec(
        roof_type="gable_multi",
        wings=wings,
        base_y=5,
        overhang=1,
        source_id="meta.roof",
    )
    compile_compound_roof(vol, spec)

    roof_positions = [p for p in vol.positions() if p not in before_positions]
    assert len(roof_positions) > 0
    for pos in roof_positions:
        sid = vol.source_id_at(pos)
        attrs = vol.attributes(pos)
        assert sid is not None and sid.startswith("meta.roof."), f"sourceId 未設定: {pos}"
        assert attrs.role is not None and attrs.element is not None, f"CellAttributes 未設定: {pos}"
        assert attrs.operation == "compile_compound_roof"


def test_cross_shape_multi_wing_hip_and_gable_zero_violations() -> None:
    """十字多翼建築で寄棟（hip）と多翼切妻（gable_multi）の双方が全エラー 0 件・4 隅谷樋接続。"""
    wings = (
        RoofWing(x0=0, z0=4, width=15, depth=7, axis="x", wing_id="ew"),
        RoofWing(x0=4, z0=0, width=7, depth=15, axis="z", wing_id="ns"),
    )
    pillars = ((5, 5), (9, 5), (5, 9), (9, 9), (7, 7))
    for roof_type in ("gable_multi", "hip"):
        vol, _ = _build_multi_wing_shell(wings, wall_height=4, interior_pillars=pillars)
        spec = CompoundRoofSpec(
            roof_type=roof_type,
            wings=wings,
            base_y=5,
            overhang=1,
            source_id=f"cross_{roof_type}.roof",
        )
        res = compile_compound_roof(vol, spec)
        _extend_pillars_to_roof(vol, pillars, start_y=6)
        _verify_clean(vol, build_id=f"cross_{roof_type}")
        assert len(res.valley_cells) >= 8
        assert _stair_shapes(vol, res.valley_cells) & {"inner_left", "inner_right"}


def test_irimoya_even_width_z_axis_and_east_dormer_zero_violations() -> None:
    """偶数幅 Z 軸入母屋と東向きドーマーの双方が全エラー 0 件・決定論的に生成される。"""
    wings_z = (RoofWing(x0=0, z0=0, width=8, depth=12, axis="z"),)
    pillars_z = ((3, 4), (4, 8))
    vol_z, _ = _build_multi_wing_shell(wings_z, wall_height=4, interior_pillars=pillars_z)
    spec_z = CompoundRoofSpec(
        roof_type="irimoya",
        wings=wings_z,
        base_y=5,
        overhang=1,
        axis="z",
        irimoya_hip_height=2,
        source_id="irimoya_z.roof",
    )
    compile_compound_roof(vol_z, spec_z)
    _extend_pillars_to_roof(vol_z, pillars_z, start_y=6)
    _verify_clean(vol_z, build_id="irimoya_even_z")

    # 東向きドーマー
    wings_d = (RoofWing(x0=0, z0=0, width=9, depth=11, axis="z"),)
    pillars_d = ((4, 3), (4, 7))
    vol_d, _ = _build_multi_wing_shell(wings_d, wall_height=4, interior_pillars=pillars_d)
    spec_d = CompoundRoofSpec(
        roof_type="dormer",
        wings=wings_d,
        base_y=5,
        overhang=1,
        axis="z",
        dormers=(
            DormerSpec(
                face="east",
                center_u=5,
                width=3,
                window_height=2,
                front_coord=8,
                overhang=1,
                dormer_id="east_main",
            ),
        ),
        source_id="dormer_east.roof",
    )
    res_d = compile_compound_roof(vol_d, spec_d)
    _extend_pillars_to_roof(vol_d, pillars_d, start_y=6)
    _verify_clean(vol_d, build_id="dormer_east", clearances=res_d.clearances)

    # 決定論性の検証: 同じ仕様を 2 回展開して完全一致
    vol_d2, _ = _build_multi_wing_shell(wings_d, wall_height=4, interior_pillars=pillars_d)
    compile_compound_roof(vol_d2, spec_d)
    _extend_pillars_to_roof(vol_d2, pillars_d, start_y=6)
    assert dict(vol_d) == dict(vol_d2)


def test_compound_roof_parts_catalog_loads_and_schema_compatible() -> None:
    """data/parts/compound_roof_parts.json が worldforge.parts.v1 互換でロードできること。"""
    catalog = load_parts_catalog(_PARTS_JSON)
    assert catalog["catalogVersion"] == "worldforge.parts.v1"

    for style_name in ("compound_cottage", "irimoya_manor"):
        assert style_name in catalog["styles"]
        roles = catalog["styles"][style_name]["roles"]
        for req_role in ("roof_stairs", "roof_backing", "roof_ridge_beam", "roof_ridge_cap"):
            assert req_role in roles

    parts = catalog["parts"]
    for part_name in (
        "opening.dormer_window",
        "trim.ridge_finial",
        "eave.hip_corner_trim",
    ):
        assert part_name in parts
        spec = parts[part_name]
        for field_name in (
            "shortType",
            "category",
            "stage",
            "structural",
            "allowedHosts",
            "minSize",
            "defaultSize",
            "fallbackChain",
            "generator",
            "defaultRoles",
        ):
            assert field_name in spec, f"{part_name} に必須フィールド {field_name} がありません"


def _wing_ir():
    return {
        "irVersion": "worldforge.authoring.v1",
        "style": "compound_cottage",
        "buildings": [{
            "id": "house",
            "size": [11, 13],
            "stories": [{"id": "s1", "height": 4}],
            "roof": {"type": "gable_multi", "wings": [
                {"origin": [0, 0], "size": [11, 7], "axis": "x"},
                {"x0": 0, "z0": 7, "width": 6, "depth": 6, "axis": "z"},
            ]},
        }],
    }


def test_authoring_wing_shell_and_pinhole():
    ir = _wing_ir()
    vol = compile_authoring_ir(ir).volume
    assert all(vol.get(Vec3(9, y, 10)) is None for y in range(5))
    assert vol.get(Vec3(5, 2, 9)).id == "minecraft:oak_planks"
    assert vol.get(Vec3(5, 2, 12)).id == "minecraft:oak_log"
    _verify_clean(vol, build_id="wings")
    valley = max((p for p, _ in vol if vol.source_id_at(p) == "house.roof.valley"), key=lambda p: p.y)
    for dx, dz in ((0, 0), (0, -1), (0, 1), (-1, 0), (1, 0)):
        backing = valley + Vec3(dx, -1, dz)
        if vol.source_id_at(backing) == "house.roof.backing":
            vol.set(backing, _AIR)
    report = VerificationEngine().verify(vol, build_id="hole", revision=1, ground_y=0)
    assert any(item.code == "ENVELOPE_GAP" for item in report.violations)
    ir["buildings"][0]["stories"][0]["parts"] = [
        {"host": "south", "u": 8, "type": "opening.framed_door"}
    ]
    with pytest.raises(WorldForgeError, match="配置先"):
        normalize_authoring_ir(ir)


@pytest.mark.parametrize("wing", [{}, {"size": [5, 5]}, {"x0": 0, "z0": 0}, {"origin": [1], "size": [5, 5]}])
def test_wing_requires_position_and_dimensions(wing):
    schema = json.loads((_PARTS_JSON.parents[1] / "schemas/authoring_ir.schema.json").read_text(encoding="utf8"))
    ir = _wing_ir()
    jsonschema.validate(ir, schema)
    ir["buildings"][0]["roof"]["wings"] = [wing]
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(ir, schema)
    with pytest.raises(WorldForgeError, match="wing"):
        normalize_authoring_ir(ir)


def test_compound_catalog_hosts_place_real_cells():
    for name, spec in json.loads(_PARTS_JSON.read_text(encoding="utf8"))["parts"].items():
        for host in spec["allowedHosts"]:
            ir = _wing_ir()
            building = ir["buildings"][0]
            building["roof"].pop("wings")
            scope = building["stories"][0] if spec["category"] == "opening" else building["roof"]
            scope["parts"] = [{"sourceId": "probe", "type": name, "host": host, "u": 2}]
            vol = compile_authoring_ir(normalize_authoring_ir(ir)).volume
            assert any(vol.source_id_at(p) == "probe" for p, _ in vol), (name, host)


def test_dormer_requires_intersection_and_can_reach_beyond_31():
    from worldforge.ir.compound_roof import _dormer_geometry

    heights = {(x, z): z for x in range(5) for z in range(40)}
    dormer = DormerSpec(face="north", center_u=2, base_y=30)
    assert _dormer_geometry(dormer, set(heights), heights, 0)[3] == 34
    volume = BlockVolume()
    spec = CompoundRoofSpec(
        roof_type="gable_multi", wings=(RoofWing(0, 0, 7, 7),), base_y=5, dormers=(dormer,)
    )
    with pytest.raises(WorldForgeError, match="接合"):
        compile_compound_roof(volume, spec)
    assert volume.bounds() is None
