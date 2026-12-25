"""7 汎用 IR 操作（mirror / rotate / repeat / radial / instance / variation / override）と
7 生成方式・45°対角制約・単回/二重鏡映・LocalFrame 整合・派生 ID 規約の単体テスト。
"""

from __future__ import annotations

import copy
import re

import pytest

from worldforge.ir.normalizer import _TRAILING_SEQ_RE, make_wall_frame
from worldforge.ir.schema import ClearanceReservation
from worldforge.ir.symmetry_ops import (
    SymmetryContext,
    SymmetryValidationError,
    derived_slot_path,
    expand_symmetry_ops,
    is_derived_source_id,
    make_derived_source_id,
    parent_source_id,
    transform_block_state,
    transform_generation_props,
    transform_local_frame,
    verify_octagonal_sectors,
)
from worldforge.model.block import BlockState
from worldforge.model.transform import Transform
from worldforge.model.vec import AABB, Vec3


# ---------------------------------------------------------------------------
# 1. 派生 ID 規約と normalizer 採番正規表現との非衝突
# ---------------------------------------------------------------------------


def test_derived_source_id_never_matches_normalizer_seq_regex() -> None:
    parent = "b1.s1.win_1"
    d1 = make_derived_source_id(parent, "rep", 2)
    d2 = make_derived_source_id(d1, "mir", 1)
    d3 = make_derived_source_id(d2, "rot", 3)

    assert d1 == "b1.s1.win_1@rep[2]"
    assert d2 == "b1.s1.win_1@rep[2]/mir[1]"
    assert d3 == "b1.s1.win_1@rep[2]/mir[1]/rot[3]"

    for sid in (d1, d2, d3):
        assert is_derived_source_id(sid)
        assert parent_source_id(sid) == parent
        assert _TRAILING_SEQ_RE.search(sid) is None

    assert derived_slot_path(d3) == (("rep", "2"), ("mir", "1"), ("rot", "3"))
    assert not is_derived_source_id(parent)
    assert parent_source_id(parent) == parent
    assert derived_slot_path(parent) == ()


# ---------------------------------------------------------------------------
# 2. 7 生成方式の展開テスト
# ---------------------------------------------------------------------------


def test_seven_generation_modes() -> None:
    # (1) 左右対称（u 軸鏡映）
    bilateral = expand_symmetry_ops(
        {
            "op": "mirror",
            "axis": "u",
            "at": "center",
            "keepOriginal": True,
            "target": {
                "id": "win_1",
                "type": "opening.shuttered_window",
                "host": "south",
                "u": 1,
                "v": 1,
                "size": [3, 3],
            },
        },
        context=SymmetryContext(host_span_u=11),
    )
    assert len(bilateral.parts) == 2
    assert [p.u for p in bilateral.parts] == [1, 7]
    assert [p.host for p in bilateral.parts] == ["south", "south"]
    assert [p.mirrored for p in bilateral.parts] == [False, True]
    assert [p.side for p in bilateral.parts] == ["left", "right"]

    # (2) 前後左右対称（直交 2 鏡映: X + Z）
    quad = expand_symmetry_ops(
        {
            "op": "mirror",
            "axis": "z",
            "at": 5.0,
            "keepOriginal": True,
            "target": {
                "op": "mirror",
                "axis": "x",
                "at": 5.0,
                "keepOriginal": True,
                "target": {
                    "id": "pillar_1",
                    "type": "joint.column_capital",
                    "host": "south",
                    "position": [2, 1, 2],
                    "props": {"hinge": "left", "turn": "left"},
                },
            },
        }
    )
    assert len(quad.parts) == 4
    positions = {p.position for p in quad.parts}
    assert positions == {Vec3(2, 1, 2), Vec3(8, 1, 2), Vec3(2, 1, 8), Vec3(8, 1, 8)}
    by_pos = {p.position: p for p in quad.parts}
    assert by_pos[Vec3(2, 1, 2)].mirrored is False
    assert by_pos[Vec3(8, 1, 2)].mirrored is True
    assert by_pos[Vec3(2, 1, 8)].mirrored is True
    assert by_pos[Vec3(8, 1, 8)].mirrored is False
    assert by_pos[Vec3(8, 1, 8)].props["hinge"] == "left"
    assert by_pos[Vec3(8, 1, 8)].props["turn"] == "left"

    # (3) 4 回回転対称（90°巡回）
    rot4 = expand_symmetry_ops(
        {
            "op": "rotate",
            "steps": 4,
            "center": [0, 0],
            "target": {
                "id": "lantern_1",
                "type": "prop.hanging_lantern",
                "host": "south",
                "position": [3, 2, 0],
                "props": {"facing": "east"},
            },
        }
    )
    assert len(rot4.parts) == 4
    assert [p.position for p in rot4.parts] == [
        Vec3(3, 2, 0),
        Vec3(0, 2, 3),
        Vec3(-3, 2, 0),
        Vec3(0, 2, -3),
    ]
    assert [p.props["facing"] for p in rot4.parts] == ["east", "south", "west", "north"]
    assert all(not p.mirrored for p in rot4.parts)

    # (4) 8 回回転対称（連続形状 8 セクタ生成＋格子化後の接続・対称・誤差検証）
    rot8 = expand_symmetry_ops(
        {
            "op": "rotate",
            "steps": 8,
            "center": [0, 0],
            "target": {
                "id": "finial_1",
                "type": "joint.column_capital",
                "position": [6, 3, 0],
            },
        }
    )
    assert len(rot8.parts) == 8
    oct_check = verify_octagonal_sectors(rot8.parts, center_xz=(0.0, 0.0))
    assert oct_check.sector_count == 8
    assert oct_check.is_connected is True
    assert oct_check.is_symmetric is True
    assert oct_check.max_quantization_error < 0.5
    assert oct_check.issues == ()

    # (5) 平行反復（u 方向）
    linear = expand_symmetry_ops(
        {
            "op": "repeat",
            "direction": "u",
            "count": 4,
            "step": 3,
            "target": {
                "id": "bay_win",
                "type": "opening.recessed_window",
                "host": "south",
                "u": 1,
                "v": 1,
            },
        }
    )
    assert [p.u for p in linear.parts] == [1, 4, 7, 10]
    assert [p.source_id for p in linear.parts] == [
        "bay_win@rep[0]",
        "bay_win@rep[1]",
        "bay_win@rep[2]",
        "bay_win@rep[3]",
    ]

    # (6) 垂直反復（story / v 方向）
    vertical_story = expand_symmetry_ops(
        {
            "op": "repeat",
            "direction": "story",
            "count": 3,
            "step": 1,
            "target": {
                "id": "tower_win",
                "type": "opening.slit_window",
                "host": "east",
                "u": 2,
                "v": 1,
            },
        }
    )
    assert [p.story_offset for p in vertical_story.parts] == [0, 1, 2]

    vertical_v = expand_symmetry_ops(
        {
            "op": "repeat",
            "direction": "v",
            "count": 3,
            "step": 4,
            "target": {
                "id": "corbel",
                "type": "joint.beam_corbel",
                "host": "north",
                "u": 2,
                "v": 1,
                "position": [2, 1, 0],
            },
        }
    )
    assert [p.v for p in vertical_v.parts] == [1, 5, 9]
    assert [p.position for p in vertical_v.parts] == [Vec3(2, 1, 0), Vec3(2, 5, 0), Vec3(2, 9, 0)]

    # (7) 放射状反復（outward / inward）
    radial_out = expand_symmetry_ops(
        {
            "op": "radial",
            "center": [10, 10],
            "radius": 5,
            "count": 4,
            "startAngleDeg": 0,
            "facingMode": "outward",
            "target": {"id": "torch", "type": "prop.hanging_lantern", "position": [0, 2, 0]},
        }
    )
    assert [p.position for p in radial_out.parts] == [
        Vec3(15, 2, 10),
        Vec3(10, 2, 15),
        Vec3(5, 2, 10),
        Vec3(10, 2, 5),
    ]
    assert [p.props["facing"] for p in radial_out.parts] == ["east", "south", "west", "north"]

    radial_in = expand_symmetry_ops(
        {
            "op": "radial",
            "center": [10, 10],
            "radius": 5,
            "count": 4,
            "startAngleDeg": 0,
            "facingMode": "inward",
            "target": {"id": "bench", "type": "prop.hearth_assembly", "position": [0, 1, 0]},
        }
    )
    assert [p.props["facing"] for p in radial_in.parts] == ["west", "north", "east", "south"]


# ---------------------------------------------------------------------------
# 3. 東西壁 LocalFrame での mirror(u) / repeat(u) 座標・向き・Clearance 整合
# ---------------------------------------------------------------------------


def test_east_west_wall_mirror_u_and_repeat_u_consistency() -> None:
    # east 壁: origin=(10, 1, 8), u_axis=(0, 0, -1), w_axis=(1, 0, 0)
    east_frame = make_wall_frame("east", (0, 0), (11, 9), 1)
    assert east_frame.u_axis == Vec3(0, 0, -1)

    mirrored_east = expand_symmetry_ops(
        {
            "op": "mirror",
            "axis": "u",
            "at": "center",
            "keepOriginal": True,
            "target": {
                "id": "east_door",
                "type": "opening.framed_door",
                "host": "east",
                "u": 1,
                "v": 0,
                "props": {"hinge": "left"},
                "clearances": [
                    {
                        "kind": "door_exterior",
                        "bounds": [[11, 1, 7], [11, 2, 7]],
                    }
                ],
            },
        },
        context=SymmetryContext(host_span_u=9, local_frame=east_frame),
    )
    p0, p1 = mirrored_east.parts
    # 東西壁での u 鏡映は Z 軸鏡映となるため host は "east" のまま維持される
    assert p0.host == "east"
    assert p1.host == "east"
    assert (p0.u, p1.u) == (1, 7)
    assert p0.position == Vec3(10, 1, 7)
    assert p1.position == Vec3(10, 1, 1)
    assert p0.props["hinge"] == "left"
    assert p1.props["hinge"] == "right"
    assert p0.clearances[0].bounds == AABB(Vec3(11, 1, 7), Vec3(11, 2, 7))
    assert p1.clearances[0].bounds == AABB(Vec3(11, 1, 1), Vec3(11, 2, 1))

    # west 壁: u_axis=(0, 0, +1) に対する repeat(u) で u・position・Clearance が連動移動
    west_frame = make_wall_frame("west", (0, 0), (11, 9), 1)
    assert west_frame.u_axis == Vec3(0, 0, 1)

    repeated_west = expand_symmetry_ops(
        {
            "op": "repeat",
            "direction": "u",
            "count": 3,
            "step": 2,
            "target": {
                "id": "west_win",
                "type": "opening.slit_window",
                "host": "west",
                "u": 1,
                "v": 1,
                "clearances": [
                    {
                        "kind": "daylight",
                        "bounds": [[-1, 2, 1], [-1, 3, 1]],
                    }
                ],
            },
        },
        context=SymmetryContext(local_frame=west_frame),
    )
    assert [p.u for p in repeated_west.parts] == [1, 3, 5]
    assert [p.host for p in repeated_west.parts] == ["west", "west", "west"]
    assert [p.position for p in repeated_west.parts] == [
        Vec3(0, 2, 1),
        Vec3(0, 2, 3),
        Vec3(0, 2, 5),
    ]
    assert [p.clearances[0].bounds for p in repeated_west.parts] == [
        AABB(Vec3(-1, 2, 1), Vec3(-1, 3, 1)),
        AABB(Vec3(-1, 2, 3), Vec3(-1, 3, 3)),
        AABB(Vec3(-1, 2, 5), Vec3(-1, 3, 5)),
    ]


# ---------------------------------------------------------------------------
# 4. 45° 対角の 4 方位専用部品：明示拒否・無効フォールバック拒否・有効切替
# ---------------------------------------------------------------------------


def test_diagonal_cardinal_only_part_rejected_without_fallback() -> None:
    with pytest.raises(SymmetryValidationError) as exc_info:
        expand_symmetry_ops(
            {
                "op": "rotate",
                "steps": 8,
                "center": [0, 0],
                "target": {
                    "id": "entry_door",
                    "type": "opening.framed_door",
                    "position": [6, 1, 0],
                },
            }
        )
    assert isinstance(exc_info.value, ValueError)
    assert exc_info.value.diagnostic.code == "CARDINAL_ONLY_ON_DIAGONAL"
    assert exc_info.value.diagnostic.details["angleDeg"] == 45.0

    with pytest.raises(ValueError) as radial_exc:
        expand_symmetry_ops(
            {
                "op": "radial",
                "center": [0, 0],
                "radius": 6,
                "count": 8,
                "startAngleDeg": 0,
                "facingMode": "outward",
                "target": {
                    "id": "rad_door",
                    "type": "opening.framed_door",
                },
            }
        )
    assert "CARDINAL_ONLY_ON_DIAGONAL" in str(radial_exc.value)


@pytest.mark.parametrize(
    "bad_fallback",
    [
        {},
        "",
        {"props": {"note": "missing type"}},
        "opening.portico_entry",
        {"type": "opening.shuttered_window"},
        {"type": "opening.arch_window", "roles": {"door": "minecraft:oak_door"}},
    ],
)
def test_diagonal_invalid_fallback_rejected(bad_fallback: object) -> None:
    with pytest.raises(SymmetryValidationError) as exc_info:
        expand_symmetry_ops(
            {
                "op": "rotate",
                "steps": 8,
                "center": [0, 0],
                "target": {
                    "id": "entry_door",
                    "type": "opening.framed_door",
                    "position": [6, 1, 0],
                    "diagonalFallback": bad_fallback,
                },
            }
        )
    assert exc_info.value.diagnostic.code == "INVALID_DIAGONAL_FALLBACK"


def test_diagonal_cardinal_only_part_switches_only_with_explicit_fallback() -> None:
    res = expand_symmetry_ops(
        {
            "op": "rotate",
            "steps": 8,
            "center": [0, 0],
            "target": {
                "id": "entry_door",
                "type": "opening.framed_door",
                "position": [6, 1, 0],
                "roles": {
                    "door": "minecraft:oak_door",
                    "door_frame": "minecraft:oak_log",
                    "wall": "minecraft:stone_bricks",
                },
                "diagonalFallback": {
                    "type": "opening.arch_window",
                    "props": {"archStyle": "pointed"},
                },
            },
        }
    )
    assert len(res.parts) == 8
    cardinal_parts = [p for p in res.parts if p.slot_index % 2 == 0]
    diagonal_parts = [p for p in res.parts if p.slot_index % 2 == 1]

    assert all(p.part_type == "opening.framed_door" for p in cardinal_parts)
    assert all(p.part_type == "opening.arch_window" for p in diagonal_parts)
    assert all(p.props.get("archStyle") == "pointed" for p in diagonal_parts)
    # 4方位専用ロール（door / door_frame）は除去され、汎用ロール（wall）は維持される
    for dp in diagonal_parts:
        assert "door" not in dp.roles
        assert "door_frame" not in dp.roles
        assert dp.roles["wall"] == "minecraft:stone_bricks"
    assert len(res.diagnostics) == 4
    assert all(d.code == "DIAGONAL_FALLBACK_APPLIED" for d in res.diagnostics)


# ---------------------------------------------------------------------------
# 5. 45°回転直下の repeat および Clearance 対角回転の合成順序検証
# ---------------------------------------------------------------------------


def test_45_degree_rotate_over_repeat_and_clearance() -> None:
    # 内側 repeat([2, 0, 0], count=2) -> 外側 rotate(steps=8, center=[0, 0])
    # slot 0 (0°): (4,1,0), (6,1,0)
    # slot 1 (45°): (4*cos45, 1, 4*sin45) ≈ (3,1,3), (6*cos45, 1, 6*sin45) ≈ (4,1,4)
    res = expand_symmetry_ops(
        {
            "op": "rotate",
            "steps": 8,
            "center": [0, 0],
            "target": {
                "op": "repeat",
                "direction": [1, 0, 0],
                "count": 2,
                "step": 2,
                "target": {
                    "id": "finial",
                    "type": "joint.column_capital",
                    "position": [4, 1, 0],
                    "clearances": [
                        {"kind": "headroom", "bounds": [[4, 1, 0], [4, 2, 0]]}
                    ],
                },
            },
        }
    )
    assert len(res.parts) == 16
    by_id = {p.source_id: p for p in res.parts}

    assert by_id["finial@rot[0]/rep[0]"].position == Vec3(4, 1, 0)
    assert by_id["finial@rot[0]/rep[1]"].position == Vec3(6, 1, 0)

    # 45°セクタ配下の repeat にも対角回転と Clearance 変換が適用される
    p45_0 = by_id["finial@rot[1]/rep[0]"]
    p45_1 = by_id["finial@rot[1]/rep[1]"]
    assert p45_0.position == Vec3(3, 1, 3)
    assert p45_1.position == Vec3(4, 1, 4)
    assert p45_0.angle_deg == 45.0
    assert p45_1.angle_deg == 45.0
    assert p45_0.clearances[0].bounds == AABB(Vec3(3, 1, 3), Vec3(3, 2, 3))
    assert p45_1.clearances[0].bounds == AABB(Vec3(4, 1, 4), Vec3(4, 2, 4))


# ---------------------------------------------------------------------------
# 6. 放射配置＋外側変換（mirror / repeat）と最終座標での衝突判定
# ---------------------------------------------------------------------------


def test_radial_under_outer_transform_and_collision_detection() -> None:
    # 外側 repeat([20, 0, 0], count=2) の内側に radial(center=[0,0], radius=5, count=4)
    res = expand_symmetry_ops(
        {
            "op": "repeat",
            "direction": [20, 0, 0],
            "count": 2,
            "step": 1,
            "target": {
                "op": "radial",
                "center": [0, 0],
                "radius": 5,
                "count": 4,
                "startAngleDeg": 0,
                "facingMode": "outward",
                "target": {
                    "id": "lamp",
                    "type": "prop.hanging_lantern",
                    "position": [0, 2, 0],
                    "clearances": [
                        {"kind": "light", "bounds": [[0, 2, 0], [0, 2, 0]]}
                    ],
                },
            },
        }
    )
    assert len(res.parts) == 8
    by_id = {p.source_id: p for p in res.parts}
    assert by_id["lamp@rep[0]/rad[0]"].position == Vec3(5, 2, 0)
    assert by_id["lamp@rep[1]/rad[0]"].position == Vec3(25, 2, 0)
    assert by_id["lamp@rep[1]/rad[0]"].clearances[0].bounds == AABB(Vec3(25, 2, 0), Vec3(25, 2, 0))

    # 外側 mirror(axis="x", at=0.0) の内側に radial(facingMode="outward") -> 座標と facing が連動反転
    mir_rad = expand_symmetry_ops(
        {
            "op": "mirror",
            "axis": "x",
            "at": 0.0,
            "keepOriginal": True,
            "target": {
                "op": "radial",
                "center": [10, 0],
                "radius": 4,
                "count": 4,
                "startAngleDeg": 0,
                "facingMode": "outward",
                "target": {"id": "post", "type": "joint.column_capital", "position": [0, 1, 0]},
            },
        }
    )
    mr_by_id = {p.source_id: p for p in mir_rad.parts}
    assert mr_by_id["post@mir[0]/rad[0]"].position == Vec3(14, 1, 0)
    assert mr_by_id["post@mir[0]/rad[0]"].props["facing"] == "east"
    assert mr_by_id["post@mir[1]/rad[0]"].position == Vec3(-14, 1, 0)
    assert mr_by_id["post@mir[1]/rad[0]"].props["facing"] == "west"

    # 格子衝突の厳格エラーおよび緩和診断
    colliding = {
        "op": "radial",
        "center": [0, 0],
        "radius": 1.0,
        "count": 12,
        "startAngleDeg": 0,
        "facingMode": "outward",
        "target": {"id": "post", "type": "joint.column_capital"},
    }
    with pytest.raises(SymmetryValidationError) as exc_info:
        expand_symmetry_ops(colliding, strict_radial_collision=True)
    assert exc_info.value.diagnostic.code == "RADIAL_GRID_COLLISION"

    relaxed = expand_symmetry_ops(colliding, strict_radial_collision=False)
    collision_diags = [d for d in relaxed.diagnostics if d.code == "RADIAL_GRID_COLLISION"]
    assert len(collision_diags) > 0


# ---------------------------------------------------------------------------
# 7. ネスト mirror -> rotate -> repeat での roles / props / Clearance 伝播
# ---------------------------------------------------------------------------


def test_nested_mirror_rotate_repeat_propagates_roles_props_and_clearances() -> None:
    res = expand_symmetry_ops(
        {
            "op": "mirror",
            "axis": "x",
            "at": 10.0,
            "keepOriginal": True,
            "variations": [
                {
                    "side": "mirrored",
                    "roles": {"trim": "minecraft:dark_oak_stairs"},
                    "props": {"accent": "mirrored_wing"},
                }
            ],
            "target": {
                "op": "rotate",
                "steps": 2,
                "center": [0, 0],
                "target": {
                    "op": "repeat",
                    "direction": [0, 2, 0],
                    "count": 2,
                    "step": 1,
                    "target": {
                        "id": "fin",
                        "type": "joint.beam_corbel",
                        "position": [2, 1, 0],
                        "roles": {"trim": "minecraft:oak_stairs"},
                        "props": {"turn": "left", "accent": "base"},
                        "clearances": [
                            {"kind": "corbel", "bounds": [[2, 1, 0], [2, 1, 0]]}
                        ],
                    },
                },
            },
        }
    )
    assert len(res.parts) == 8
    by_id = {p.source_id: p for p in res.parts}

    orig = by_id["fin@mir[0]/rot[0]/rep[1]"]
    assert orig.position == Vec3(2, 3, 0)
    assert orig.roles["trim"] == "minecraft:oak_stairs"
    assert orig.props["accent"] == "base"
    assert orig.props["turn"] == "left"
    assert orig.clearances[0].bounds == AABB(Vec3(2, 3, 0), Vec3(2, 3, 0))

    # 外側 mirror の variations で指定した roles / props が rotate -> repeat を越えて葉へ伝播する
    mir = by_id["fin@mir[1]/rot[1]/rep[1]"]
    # 内側 repeat: (2, 3, 0) -> rotate(180° around 0,0): (-2, 3, 0) -> mirror(x=10): (22, 3, 0)
    assert mir.position == Vec3(22, 3, 0)
    assert mir.roles["trim"] == "minecraft:dark_oak_stairs"
    assert mir.props["accent"] == "mirrored_wing"
    assert mir.props["turn"] == "right"
    assert mir.clearances[0].bounds == AABB(Vec3(22, 3, 0), Vec3(22, 3, 0))


# ---------------------------------------------------------------------------
# 8. instance（defs 再利用・上書き・循環参照検出）
# ---------------------------------------------------------------------------


def test_instance_reuse_override_and_cycle_detection() -> None:
    defs = {
        "bay_window": {
            "id": "win",
            "type": "opening.shuttered_window",
            "host": "south",
            "u": 2,
            "v": 1,
            "roles": {"glazing": "minecraft:glass_pane", "shutter": "minecraft:spruce_trapdoor"},
            "props": {"mullion": False},
        },
        "cycle_a": {"op": "instance", "ref": "cycle_b"},
        "cycle_b": {"op": "instance", "ref": "cycle_a"},
    }

    res = expand_symmetry_ops(
        {
            "op": "instance",
            "id": "west_bay",
            "ref": "bay_window",
            "host": "west",
            "u": 4,
            "roles": {"shutter": "minecraft:oak_trapdoor"},
            "props": {"mullion": True},
        },
        defs=defs,
    )
    assert len(res.parts) == 1
    p = res.parts[0]
    assert p.host == "west"
    assert p.u == 4
    assert p.roles["glazing"] == "minecraft:glass_pane"
    assert p.roles["shutter"] == "minecraft:oak_trapdoor"
    assert p.props["mullion"] is True
    assert is_derived_source_id(p.source_id)

    with pytest.raises(SymmetryValidationError) as exc_info:
        expand_symmetry_ops({"op": "instance", "ref": "cycle_a"}, defs=defs)
    assert exc_info.value.diagnostic.code == "CYCLIC_INSTANCE_REF"
    assert "cycle_a -> cycle_b -> cycle_a" in str(exc_info.value)

    with pytest.raises(SymmetryValidationError) as unknown_exc:
        expand_symmetry_ops({"op": "instance", "ref": "missing_def"}, defs=defs)
    assert unknown_exc.value.diagnostic.code == "UNKNOWN_DEF_REF"


# ---------------------------------------------------------------------------
# 9. variation / override 共通パイプライン・omit 除外・葉 replaceWith の ID 整合
# ---------------------------------------------------------------------------


def test_variation_and_override_shared_pipeline_and_omit_excludes_clearances() -> None:
    door_clearance = ClearanceReservation(
        owner_id="bay",
        kind="door_exterior",
        bounds=AABB(Vec3(0, 1, 1), Vec3(0, 2, 1)),
    )
    ir_node = {
        "op": "override",
        "rules": [
            {"slot": 1, "omit": True},
            {
                "slot": 3,
                "replaceWith": {
                    "id": "portal",
                    "type": "opening.framed_door",
                    "roles": {"door": "minecraft:dark_oak_door"},
                    "clearances": [door_clearance],
                },
            },
        ],
        "target": {
            "op": "variation",
            "rules": [
                {
                    "modulo": {"divisor": 2, "remainder": 0},
                    "roles": {"shutter": "minecraft:birch_trapdoor"},
                    "props": {"flowerBox": True},
                },
                {
                    "seed": 42,
                    "variants": [
                        {"decoration": "ivy"},
                        {"decoration": "lantern"},
                    ],
                },
            ],
            "target": {
                "op": "repeat",
                "direction": "u",
                "count": 4,
                "step": 3,
                "target": {
                    "id": "bay",
                    "type": "opening.shuttered_window",
                    "host": "south",
                    "u": 1,
                    "v": 1,
                    "roles": {"shutter": "minecraft:spruce_trapdoor"},
                    "clearances": [
                        {
                            "kind": "daylight",
                            "bounds": [[0, 1, 1], [2, 2, 1]],
                        }
                    ],
                },
            },
        },
    }

    snapshot = copy.deepcopy(ir_node)
    res1 = expand_symmetry_ops(ir_node)
    res2 = expand_symmetry_ops(ir_node)
    assert ir_node == snapshot
    assert res1 == res2

    assert [p.slot_index for p in res1.parts] == [0, 2, 3]
    assert res1.omitted_ids == ("bay@rep[1]",)

    clearance_owners = {c.owner_id for c in res1.clearances}
    assert "bay@rep[1]" not in clearance_owners
    assert "bay@rep[0]" in clearance_owners
    assert "bay@rep[2]" in clearance_owners
    assert "portal@rep[3]" in clearance_owners

    p0, p2, p3 = res1.parts
    assert p0.roles["shutter"] == "minecraft:birch_trapdoor"
    assert p0.props["flowerBox"] is True
    assert p0.metadata["decoration"] in ("ivy", "lantern")
    assert p2.roles["shutter"] == "minecraft:birch_trapdoor"
    assert p3.part_type == "opening.framed_door"
    assert p3.roles["door"] == "minecraft:dark_oak_door"


def test_leaf_direct_replace_with_updates_derived_id_and_clearance_owner() -> None:
    res = expand_symmetry_ops(
        {
            "op": "override",
            "rules": [
                {
                    "index": 0,
                    "replaceWith": {
                        "id": "custom_arch",
                        "type": "opening.arch_window",
                        "clearances": [
                            {"kind": "daylight", "bounds": [[1, 1, 1], [2, 2, 1]]}
                        ],
                    },
                }
            ],
            "target": {
                "id": "old_win",
                "type": "opening.slit_window",
                "host": "south",
                "u": 1,
                "v": 1,
            },
        }
    )
    assert len(res.parts) == 1
    p = res.parts[0]
    assert p.source_id == "custom_arch"
    assert p.parent_id == "custom_arch"
    assert p.clearances[0].owner_id == "custom_arch"
    assert res.clearances[0].owner_id == "custom_arch"


# ---------------------------------------------------------------------------
# 10. 単回鏡映・二重鏡映の BlockState & 生成引数（turn / hinge / wall 接続）整合
# ---------------------------------------------------------------------------


def test_single_and_double_mirror_blockstate_and_generation_props() -> None:
    mx = Transform.mirror("x", 5.0)
    mz = Transform.mirror("z", 5.0)
    m_double_xz = mx.then(mz)
    m_double_xx = mx.then(mx)

    stairs = BlockState.parse("oak_stairs[facing=east,half=bottom,shape=outer_left]")
    s_single = transform_block_state(stairs, mx)
    assert s_single.get("facing") == "west"
    assert s_single.get("shape") == "outer_right"

    s_double_xz = transform_block_state(stairs, m_double_xz)
    assert s_double_xz.get("facing") == "west"
    assert s_double_xz.get("shape") == "outer_left"
    assert transform_block_state(stairs, m_double_xx) == stairs

    door = BlockState.parse("oak_door[facing=north,half=lower,hinge=left,open=false]")
    d_single = transform_block_state(door, mx)
    assert d_single.get("facing") == "north"
    assert d_single.get("hinge") == "right"

    d_double_xz = transform_block_state(door, m_double_xz)
    assert d_double_xz.get("facing") == "south"
    assert d_double_xz.get("hinge") == "left"
    assert transform_block_state(door, m_double_xx) == door

    trapdoor = BlockState.parse("spruce_trapdoor[facing=east,half=bottom,open=true]")
    assert transform_block_state(trapdoor, mx).get("facing") == "west"
    assert transform_block_state(trapdoor, m_double_xx) == trapdoor

    wall = BlockState.parse("stone_brick_wall[east=low,north=tall,south=none,west=none]")
    w_single = transform_block_state(wall, mx)
    assert w_single.get("west") == "low"
    assert w_single.get("east") == "none"
    assert w_single.get("north") == "tall"
    assert w_single.get("south") == "none"

    w_double_xz = transform_block_state(wall, m_double_xz)
    assert w_double_xz.get("west") == "low"
    assert w_double_xz.get("south") == "tall"
    assert w_double_xz.get("north") == "none"
    assert transform_block_state(wall, m_double_xx) == wall

    gen_props = {
        "turn": "left",
        "hinge": "left",
        "clockwise": True,
        "corner": "right",
        "direction": "east",
    }
    p_single = transform_generation_props(gen_props, mx)
    assert p_single == {
        "turn": "right",
        "hinge": "right",
        "clockwise": False,
        "corner": "left",
        "direction": "west",
    }

    p_double_xz = transform_generation_props(gen_props, m_double_xz)
    assert p_double_xz == {
        "turn": "left",
        "hinge": "left",
        "clockwise": True,
        "corner": "right",
        "direction": "west",
    }
    assert transform_generation_props(gen_props, m_double_xx) == gen_props

    frame = make_wall_frame("south", (0, 0), (11, 9), 1)
    mirrored_frame = transform_local_frame(frame, mx)
    assert mirrored_frame.state_transform.flips_horizontal_handedness is True
    assert mirrored_frame.transform_state(door).get("hinge") == "right"

    restored_frame = transform_local_frame(mirrored_frame, mx)
    assert restored_frame.state_transform.flips_horizontal_handedness is False
    assert restored_frame.transform_state(door).get("hinge") == "left"


# ---------------------------------------------------------------------------
# 11. ネスト変換順序（mirror 内の repeat）の正確性
# ---------------------------------------------------------------------------


def test_nested_mirror_and_repeat_order_consistency() -> None:
    outer_mirror = expand_symmetry_ops(
        {
            "op": "mirror",
            "axis": "u",
            "at": 5.0,
            "keepOriginal": True,
            "target": {
                "op": "repeat",
                "direction": "u",
                "count": 2,
                "step": 2,
                "target": {"id": "lamp", "type": "prop.hanging_lantern", "u": 1, "v": 2},
            },
        }
    )
    assert [p.u for p in outer_mirror.parts] == [1, 3, 9, 7]
    assert [p.source_id for p in outer_mirror.parts] == [
        "lamp@mir[0]/rep[0]",
        "lamp@mir[0]/rep[1]",
        "lamp@mir[1]/rep[0]",
        "lamp@mir[1]/rep[1]",
    ]
    assert all(re.search(_TRAILING_SEQ_RE, p.source_id) is None for p in outer_mirror.parts)
