"""Issue #28 (Wave 5A / Milestone 7): 段階6 建築全体 — 7 生成方式統合自動検証・陰性3種・記述量計測・カメラ計画＆ヘッドレス撮影。"""

from __future__ import annotations

import copy
import json
import math
import os
import re
from collections import deque
from dataclasses import replace
from pathlib import Path
from typing import Any

import jsonschema
import pytest
from PIL import Image

from worldforge.ir.compiler import compile_authoring_ir
from worldforge.ir.composition import (
    WholeBuildingEvaluation,
    evaluate_whole_building,
)
from worldforge.ir.primitives import generate_revolved_shell
from worldforge.ir.schema import AUTHORING_IR_VERSION
from worldforge.ir.symmetry_ops import (
    SymmetryValidationError,
    expand_symmetry_ops,
    verify_octagonal_sectors,
)
from worldforge.model.vec import Vec3
from worldforge.render.camera_planner import plan_inspection_shots, required_stage_shot_ids
from worldforge.render.headless import render_shots, shot_from_contract
from worldforge.render.scene import export_scene
from worldforge.storage.volume import BlockVolume
from worldforge.verify.engine import VerificationEngine

_SCHEMA_PATH = (
    Path(__file__).resolve().parents[2] / "data" / "schemas" / "authoring_ir.schema.json"
)
_JSON_TOKEN_RE = re.compile(r'"(?:\\.|[^"\\])*"|-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?|\btrue\b|\bfalse\b|\bnull\b|[{}\[\]:,]')


def _validate_ir_schema(ir_dict: dict[str, Any]) -> None:
    schema = json.loads(_SCHEMA_PATH.read_text(encoding="utf-8"))
    jsonschema.validate(instance=ir_dict, schema=schema)


def _unified_medieval_palette() -> dict[str, Any]:
    return {
        "theme": "medieval",
        "weathering": 0.35,
        "wall": {
            "fixedBlock": "minecraft:stone_bricks",
            "material": "stone",
            "texture": "brick",
        },
        "roof": {
            "material": "wood",
            "texture": "planks",
        },
        "foundation": {
            "fixedBlock": "minecraft:stone_bricks",
            "material": "stone",
        },
        "floor": {
            "fixedBlock": "minecraft:oak_planks",
            "material": "wood",
        },
        "maxVariations": 2,
        "wavelength": 8.0,
        "seedOffset": 11,
    }


def _contrasting_medieval_roles() -> dict[str, str]:
    return {
        "wall": "minecraft:stone_bricks",
        "gable_wall": "minecraft:stone_bricks",
        "foundation": "minecraft:stone_bricks",
        "floor": "minecraft:oak_planks",
        "pillar": "minecraft:dark_oak_log",
        "beam": "minecraft:dark_oak_log",
        "trim_stairs": "minecraft:dark_oak_stairs",
        "door": "minecraft:dark_oak_door",
        "roof_stairs": "minecraft:dark_oak_stairs",
        "roof_backing": "minecraft:dark_oak_stairs",
        "roof_ridge_cap": "minecraft:dark_oak_slab",
        "corbel": "minecraft:dark_oak_stairs",
        "corbel_stairs": "minecraft:dark_oak_stairs",
        "trim_slab": "minecraft:dark_oak_slab",
    }


def _verify_stage0_to_4(compiled, *, build_id: str):
    engine = VerificationEngine()
    report = engine.verify(
        compiled.volume,
        build_id=build_id,
        revision=1,
        normalized_ir=compiled.normalized_ir,
        clearances=[(c.owner_id, c.kind, c.bounds) for c in compiled.clearances],
        entry_anchor=compiled.entry_anchor,
        structural_source_ids=compiled.structural_source_ids,
        traversal_targets=compiled.traversal_targets,
        allow_vertical_movement=True,
    )
    errors = [v for v in report.violations if v.severity == "error"]
    assert errors == [], (
        f"{build_id} で Stage 0-4 エラーが発生しました: "
        f"{[(e.code, e.source_id, e.message) for e in errors]}"
    )
    return report


def _assert_whole_building_passed(ev: WholeBuildingEvaluation, label: str) -> None:
    assert ev.proportion.passed is True, f"{label}: 比率診断不合格: {[n.to_dict() for n in ev.notices]}"
    assert ev.uniformity.passed is True, (
        f"{label}: 統一感診断不合格 (score={ev.uniformity.score:.3f}): "
        f"{[n.to_dict() for n in ev.notices]}"
    )
    assert ev.silhouette.passed is True, f"{label}: シルエット診断不合格: {[n.to_dict() for n in ev.notices]}"
    assert ev.silhouette.is_too_boxy is False
    assert ev.facade.passed is True, f"{label}: ファサード診断不合格: {[n.to_dict() for n in ev.notices]}"
    assert ev.passed is True, f"{label}: 建築全体診断不合格: {[n.to_dict() for n in ev.notices]}"


# ---------------------------------------------------------------------------
# 7 生成方式ビルダー
# ---------------------------------------------------------------------------


def _build_mode1_bilateral_house_ir() -> dict[str, Any]:
    """① 左右対称住宅（mirror(axis="u")）。"""
    return {
        "irVersion": AUTHORING_IR_VERSION,
        "style": "medieval_cottage",
        "palette": _unified_medieval_palette(),
        "roles": _contrasting_medieval_roles(),
        "defs": {
            "shuttered_win": {"type": "opening.shuttered_window", "size": [3, 3]},
            "wall_cap": {"type": "joint.column_capital"},
        },
        "buildings": [
            {
                "id": "bilateral_house",
                "origin": [0, 0],
                "baseY": 0,
                "size": [15, 9],
                "facing": "south",
                "composition": "standard",
                "plinth": {"height": 1, "waterTable": True, "role": "foundation"},
                "stories": [
                    {
                        "id": "s1",
                        "height": 5,
                        "parts": [
                            {
                                "id": "main_door",
                                "host": "south",
                                "type": "opening.framed_door",
                                "u": 7,
                                "v": 0,
                            },
                        ],
                        "ops": [
                            {
                                "op": "mirror",
                                "axis": "u",
                                "at": "center",
                                "target": {
                                    "op": "instance",
                                    "ref": "shuttered_win",
                                    "id": "front_win",
                                    "host": "south",
                                    "u": 2,
                                    "v": 1,
                                },
                            },
                            {
                                "op": "mirror",
                                "axis": "u",
                                "at": "center",
                                "target": {
                                    "op": "instance",
                                    "ref": "shuttered_win",
                                    "id": "back_win",
                                    "host": "north",
                                    "u": 2,
                                    "v": 1,
                                },
                            },
                            {
                                "op": "mirror",
                                "axis": "u",
                                "at": "center",
                                "target": {
                                    "op": "instance",
                                    "ref": "wall_cap",
                                    "id": "front_cap",
                                    "host": "south",
                                    "u": 0,
                                    "v": 3,
                                },
                            },
                        ],
                    }
                ],
                "roof": {
                    "type": "gable",
                    "axis": "x",
                    "overhang": 1,
                    "backing": True,
                },
            }
        ],
    }


def _build_mode2_quad_symmetry_temple_ir() -> dict[str, Any]:
    """② 前後左右対称神殿（mirror("x") × mirror("z")）。"""
    return {
        "irVersion": AUTHORING_IR_VERSION,
        "style": "medieval_cottage",
        "palette": _unified_medieval_palette(),
        "roles": _contrasting_medieval_roles(),
        "defs": {
            "temple_win": {"type": "opening.arch_window", "size": [3, 3]},
        },
        "buildings": [
            {
                "id": "quad_temple",
                "origin": [0, 0],
                "baseY": 0,
                "size": [15, 11],
                "facing": "south",
                "composition": "standard",
                "plinth": {"height": 1, "waterTable": True, "role": "foundation"},
                "stories": [
                    {
                        "id": "s1",
                        "height": 5,
                        "parts": [
                            {
                                "id": "temple_entry",
                                "host": "south",
                                "type": "opening.framed_door",
                                "u": 7,
                                "v": 0,
                            },
                        ],
                        "ops": [
                            {
                                "op": "mirror",
                                "axis": "z",
                                "at": "center",
                                "target": {
                                    "op": "mirror",
                                    "axis": "x",
                                    "at": "center",
                                    "target": {
                                        "op": "instance",
                                        "ref": "temple_win",
                                        "id": "ns_win",
                                        "host": "south",
                                        "u": 2,
                                        "v": 1,
                                    },
                                },
                            },
                            {
                                "op": "mirror",
                                "axis": "x",
                                "at": "center",
                                "target": {
                                    "op": "mirror",
                                    "axis": "z",
                                    "at": "center",
                                    "target": {
                                        "op": "instance",
                                        "ref": "temple_win",
                                        "id": "ew_win",
                                        "host": "east",
                                        "u": 1,
                                        "v": 1,
                                    },
                                },
                            },
                        ],
                    }
                ],
                "roof": {
                    "type": "hip",
                    "axis": "x",
                    "overhang": 1,
                    "backing": True,
                },
            }
        ],
    }


def _build_mode3_fourfold_castle_tower_ir() -> dict[str, Any]:
    """③ 4 回回転対称城塔（rotate(steps=4)）。"""
    return {
        "irVersion": AUTHORING_IR_VERSION,
        "style": "medieval_cottage",
        "palette": _unified_medieval_palette(),
        "roles": _contrasting_medieval_roles(),
        "defs": {
            "tower_slit": {"type": "opening.slit_window", "size": [1, 3]},
        },
        "buildings": [
            {
                "id": "castle_tower",
                "origin": [0, 0],
                "baseY": 0,
                "size": [11, 11],
                "facing": "south",
                "composition": "standard",
                "plinth": {"height": 1, "waterTable": True, "role": "foundation"},
                "stories": [
                    {
                        "id": "s1",
                        "height": 5,
                        "parts": [
                            {
                                "id": "gate_door",
                                "host": "south",
                                "type": "opening.framed_door",
                                "u": 5,
                                "v": 0,
                            },
                            {
                                "id": "s1_spiral",
                                "host": "floor",
                                "type": "circulation.spiral_stairs",
                                "u": 5,
                                "v": 5,
                                "props": {"radius": 1, "clockwise": True},
                            },
                        ],
                        "ops": [
                            {
                                "op": "rotate",
                                "steps": 4,
                                "center": "auto",
                                "target": {
                                    "op": "instance",
                                    "ref": "tower_slit",
                                    "id": "s1_slit",
                                    "host": "south",
                                    "u": 2,
                                    "v": 1,
                                },
                            }
                        ],
                    },
                    {
                        "id": "s2",
                        "height": 5,
                        "parts": [],
                        "ops": [
                            {
                                "op": "rotate",
                                "steps": 4,
                                "center": "auto",
                                "target": {
                                    "op": "instance",
                                    "ref": "tower_slit",
                                    "id": "s2_slit",
                                    "host": "south",
                                    "u": 5,
                                    "v": 1,
                                },
                            }
                        ],
                    },
                ],
                "roof": {
                    "type": "hip",
                    "axis": "x",
                    "overhang": 1,
                    "backing": True,
                },
            }
        ],
    }


def _build_mode5_linear_arcade_ir() -> dict[str, Any]:
    """⑤ 平行反復アーケード（repeat(direction="u")）。"""
    return {
        "irVersion": AUTHORING_IR_VERSION,
        "style": "medieval_cottage",
        "palette": _unified_medieval_palette(),
        "roles": _contrasting_medieval_roles(),
        "defs": {
            "arcade_arch": {"type": "opening.arch_window", "size": [3, 3]},
        },
        "buildings": [
            {
                "id": "linear_arcade",
                "origin": [0, 0],
                "baseY": 0,
                "size": [21, 7],
                "facing": "south",
                "composition": "standard",
                "plinth": {"height": 1, "waterTable": True, "role": "foundation"},
                "stories": [
                    {
                        "id": "s1",
                        "height": 5,
                        "parts": [
                            {
                                "id": "arcade_entry",
                                "host": "west",
                                "type": "opening.framed_door",
                                "u": 3,
                                "v": 0,
                            },
                        ],
                        "ops": [
                            {
                                "op": "repeat",
                                "direction": "u",
                                "count": 4,
                                "step": 4,
                                "target": {
                                    "op": "instance",
                                    "ref": "arcade_arch",
                                    "id": "south_arch",
                                    "host": "south",
                                    "u": 2,
                                    "v": 1,
                                },
                            },
                            {
                                "op": "repeat",
                                "direction": "u",
                                "count": 4,
                                "step": 4,
                                "target": {
                                    "op": "instance",
                                    "ref": "arcade_arch",
                                    "id": "north_arch",
                                    "host": "north",
                                    "u": 2,
                                    "v": 1,
                                },
                            },
                        ],
                    }
                ],
                "roof": {
                    "type": "gable",
                    "axis": "x",
                    "overhang": 1,
                    "backing": True,
                },
            }
        ],
    }


def _build_mode6_vertical_multistory_tower_ir() -> dict[str, Any]:
    """⑥ 垂直反復多層塔（repeat(direction="story")＋全階到達）。"""
    return {
        "irVersion": AUTHORING_IR_VERSION,
        "style": "medieval_cottage",
        "palette": _unified_medieval_palette(),
        "roles": _contrasting_medieval_roles(),
        "defs": {
            "watch_win": {"type": "opening.slit_window", "size": [1, 2]},
        },
        "buildings": [
            {
                "id": "vertical_tower",
                "origin": [0, 0],
                "baseY": 0,
                "size": [9, 7],
                "facing": "south",
                "composition": "standard",
                "plinth": {"height": 1, "waterTable": True, "role": "foundation"},
                "stories": [
                    {
                        "id": "s1",
                        "height": 5,
                        "parts": [
                            {
                                "id": "tower_door",
                                "host": "south",
                                "type": "opening.framed_door",
                                "u": 4,
                                "v": 0,
                            },
                            {
                                "id": "stair_1_2",
                                "host": "floor",
                                "type": "circulation.stairs",
                                "u": 2,
                                "v": 2,
                                "props": {"direction": "east", "handrail": True, "openUnder": True},
                            },
                        ],
                    },
                    {
                        "id": "s2",
                        "height": 5,
                        "parts": [
                            {
                                "id": "stair_2_3",
                                "host": "floor",
                                "type": "circulation.stairs",
                                "u": 2,
                                "v": 4,
                                "props": {"direction": "east", "handrail": True, "openUnder": True},
                            },
                        ],
                    },
                    {
                        "id": "s3",
                        "height": 5,
                        "parts": [],
                    },
                ],
                "ops": [
                    {
                        "op": "repeat",
                        "direction": "story",
                        "count": 3,
                        "step": 1,
                        "story": "s1",
                        "target": {
                            "op": "rotate",
                            "steps": 4,
                            "center": "auto",
                            "target": {
                                "op": "instance",
                                "ref": "watch_win",
                                "id": "tower_win",
                                "host": "south",
                                "u": 2,
                                "v": 1,
                            },
                        },
                    }
                ],
                "roof": {
                    "type": "hip",
                    "axis": "x",
                    "overhang": 1,
                    "backing": True,
                },
            }
        ],
    }


def _build_mode7_rotunda_colonnade_ir() -> dict[str, Any]:
    """⑦ 放射状反復に対応する現行 IR 生成可能ロトンダ/柱廊建築。"""
    return {
        "irVersion": AUTHORING_IR_VERSION,
        "style": "medieval_cottage",
        "palette": _unified_medieval_palette(),
        "roles": _contrasting_medieval_roles(),
        "defs": {
            "colonnade_arch": {"type": "opening.arch_window", "size": [3, 3]},
        },
        "buildings": [
            {
                "id": "rotunda_hall",
                "origin": [0, 0],
                "baseY": 0,
                "size": [13, 13],
                "facing": "south",
                "composition": "standard",
                "plinth": {"height": 1, "waterTable": True, "role": "foundation"},
                "stories": [
                    {
                        "id": "s1",
                        "height": 5,
                        "parts": [
                            {
                                "id": "rotunda_entry",
                                "host": "south",
                                "type": "opening.framed_door",
                                "u": 6,
                                "v": 0,
                            },
                        ],
                        "ops": [
                            {
                                "op": "rotate",
                                "steps": 4,
                                "center": "auto",
                                "target": {
                                    "op": "mirror",
                                    "axis": "u",
                                    "at": "center",
                                    "target": {
                                        "op": "instance",
                                        "ref": "colonnade_arch",
                                        "id": "col_arch",
                                        "host": "south",
                                        "u": 1,
                                        "v": 1,
                                    },
                                },
                            }
                        ],
                    }
                ],
                "roof": {
                    "type": "hip",
                    "axis": "x",
                    "overhang": 1,
                    "backing": True,
                },
            }
        ],
    }


# ---------------------------------------------------------------------------
# 1. 7 生成方式すべての統合自動検証
# ---------------------------------------------------------------------------


def test_mode1_bilateral_symmetry_house() -> None:
    """① 左右対称住宅（mirror(axis="u")）の Stage 0-4・建築全体診断合格を検証。"""
    ir = _build_mode1_bilateral_house_ir()
    _validate_ir_schema(ir)
    compiled = compile_authoring_ir(ir)
    _verify_stage0_to_4(compiled, build_id="stage6_mode1_bilateral")

    building = compiled.normalized_ir.buildings[0]
    ev = evaluate_whole_building(compiled.volume, building)
    _assert_whole_building_passed(ev, "mode1_bilateral_house")
    assert ev.silhouette.has_eave_overhang is True
    assert ev.silhouette.has_plinth_step is True
    assert ev.uniformity.score >= 0.65


def test_mode2_quad_symmetry_temple() -> None:
    """② 前後左右対称神殿（mirror("x") × mirror("z")）の Stage 0-4・建築全体診断合格を検証。"""
    ir = _build_mode2_quad_symmetry_temple_ir()
    _validate_ir_schema(ir)
    compiled = compile_authoring_ir(ir)
    _verify_stage0_to_4(compiled, build_id="stage6_mode2_quad_temple")

    building = compiled.normalized_ir.buildings[0]
    # 4象限対称展開で 8 窓 + 1 玄関 = 9 部品が生成されていること
    assert len(building.stories[0].parts) == 9
    ev = evaluate_whole_building(compiled.volume, building)
    _assert_whole_building_passed(ev, "mode2_quad_temple")


def test_mode3_fourfold_rotational_castle_tower() -> None:
    """③ 4 回回転対称城塔（rotate(steps=4)）の Stage 0-4・全階到達・建築全体診断合格を検証。"""
    ir = _build_mode3_fourfold_castle_tower_ir()
    _validate_ir_schema(ir)
    compiled = compile_authoring_ir(ir)
    _verify_stage0_to_4(compiled, build_id="stage6_mode3_castle_tower")

    building = compiled.normalized_ir.buildings[0]
    assert len(compiled.traversal_targets) >= 2
    ev = evaluate_whole_building(compiled.volume, building)
    _assert_whole_building_passed(ev, "mode3_castle_tower")


def _find_enclosed_air_cells(volume: BlockVolume) -> set[Vec3]:
    """外周 1 ブロック拡張境界から 6 近傍 BFS で外部空気を塗り分け、到達不能な内部閉空洞セルを返す。"""
    bounds = volume.bounds()
    if bounds is None:
        return set()
    x0, x1 = bounds.min.x - 1, bounds.max.x + 1
    y0, y1 = bounds.min.y - 1, bounds.max.y + 1
    z0, z1 = bounds.min.z - 1, bounds.max.z + 1

    occupied: set[Vec3] = {
        pos for pos, st in volume if st.id not in ("minecraft:air", "minecraft:cave_air", "minecraft:void_air")
    }
    exterior: set[Vec3] = set()
    queue: deque[Vec3] = deque()
    start = Vec3(x0, y0, z0)
    exterior.add(start)
    queue.append(start)

    while queue:
        cur = queue.popleft()
        for dx, dy, dz in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)):
            nx, ny, nz = cur.x + dx, cur.y + dy, cur.z + dz
            if nx < x0 or nx > x1 or ny < y0 or ny > y1 or nz < z0 or nz > z1:
                continue
            nxt = Vec3(nx, ny, nz)
            if nxt in exterior or nxt in occupied:
                continue
            exterior.add(nxt)
            queue.append(nxt)

    return {
        Vec3(x, y, z)
        for x in range(bounds.min.x, bounds.max.x + 1)
        for y in range(bounds.min.y, bounds.max.y + 1)
        for z in range(bounds.min.z, bounds.max.z + 1)
        if Vec3(x, y, z) not in occupied and Vec3(x, y, z) not in exterior
    }


def test_mode4_eightfold_rotational_expansion_and_revolved_dome() -> None:
    """④ 8 回回転対称: 展開時の 8 セクタ精度・45°対角扉拒否/明示フォールバック＋回転体ドーム独立検証。"""
    # (a) 展開時: 8 セクタ精度・8 個の異なる期待座標・期待半径・接続性・対称性検証
    rot8 = expand_symmetry_ops(
        {
            "op": "rotate",
            "steps": 8,
            "center": [0, 0],
            "target": {
                "id": "oct_pier",
                "type": "joint.column_capital",
                "position": [6, 1, 0],
            },
        }
    )
    assert len(rot8.parts) == 8
    expected_rot8_coords = {
        Vec3(6, 1, 0),
        Vec3(4, 1, 4),
        Vec3(0, 1, 6),
        Vec3(-4, 1, 4),
        Vec3(-6, 1, 0),
        Vec3(-4, 1, -4),
        Vec3(0, 1, -6),
        Vec3(4, 1, -4),
    }
    actual_rot8_coords = {p.position for p in rot8.parts}
    assert len(actual_rot8_coords) == 8
    assert actual_rot8_coords == expected_rot8_coords
    for p in rot8.parts:
        assert p.position is not None
        r = math.hypot(p.position.x, p.position.z)
        assert 5.5 <= r <= 6.5, f"期待半径 6.0 から逸脱: {p.position} (r={r:.3f})"

    oct_check = verify_octagonal_sectors(rot8.parts, center_xz=(0.0, 0.0))
    assert oct_check.sector_count == 8
    assert oct_check.is_connected is True
    assert oct_check.is_symmetric is True
    assert oct_check.max_quantization_error < 0.5
    assert oct_check.issues == ()

    # (b) 4 方位専用扉の 45° 対角無断配置を明示拒否
    with pytest.raises(SymmetryValidationError) as exc_info:
        expand_symmetry_ops(
            {
                "op": "rotate",
                "steps": 8,
                "center": [0, 0],
                "target": {
                    "id": "oct_door",
                    "type": "opening.framed_door",
                    "position": [6, 1, 0],
                },
            }
        )
    assert exc_info.value.diagnostic.code == "CARDINAL_ONLY_ON_DIAGONAL"

    # (c) 明示 diagonalFallback による安全切替（4 方位 4 件 + 45° 対角代替 4 件の正確な種別内訳）
    safe_rot8 = expand_symmetry_ops(
        {
            "op": "rotate",
            "steps": 8,
            "center": [0, 0],
            "target": {
                "id": "oct_door",
                "type": "opening.framed_door",
                "position": [6, 1, 0],
                "roles": {
                    "door": "minecraft:dark_oak_door",
                    "wall": "minecraft:stone_bricks",
                },
                "diagonalFallback": {
                    "type": "opening.arch_window",
                    "props": {"archStyle": "pointed"},
                },
            },
        }
    )
    assert len(safe_rot8.parts) == 8
    cardinal = [p for p in safe_rot8.parts if p.angle_deg in (0.0, 90.0, 180.0, 270.0)]
    diagonal = [p for p in safe_rot8.parts if p.angle_deg in (45.0, 135.0, 225.0, 315.0)]
    assert len(cardinal) == 4
    assert len(diagonal) == 4
    assert all(p.part_type == "opening.framed_door" for p in cardinal)
    assert all(p.part_type == "opening.arch_window" for p in diagonal)
    assert all(p.props.get("archStyle") == "pointed" for p in diagonal)
    assert all("door" not in p.roles for p in diagonal)
    assert len([d for d in safe_rot8.diagnostics if d.code == "DIAGONAL_FALLBACK_APPLIED"]) == 4

    # (d) 形状: generate_revolved_shell 回転体ドームの独立閉殻・接触・8 セクタ対称形状検証
    dome_vol = BlockVolume()
    dome_res = generate_revolved_shell(
        dome_vol,
        center=Vec3(0, 0, 0),
        height=7,
        radius_fn=lambda t: 5.0 * math.cos(t * math.pi * 0.48),
        thickness=1,
        block="minecraft:stone_bricks",
        stair_block="minecraft:stone_brick_stairs",
        slab_block="minecraft:stone_brick_slab",
        smooth_profile=True,
        backing=True,
        cap_top=True,
        cap_bottom=True,
        source_id="oct_dome.shell",
    )
    assert len(dome_res.placed_cells) > 0

    # 各高さ段での 8 対称性（x/z 反転および x<->z 交換）を確認
    cells_by_y: dict[int, set[tuple[int, int]]] = {}
    for pos in dome_res.placed_cells:
        cells_by_y.setdefault(pos.y, set()).add((pos.x, pos.z))
    for y, pts in cells_by_y.items():
        for x, z in pts:
            for mx, mz in ((-x, z), (x, -z), (-x, -z), (z, x), (-z, x), (z, -x), (-z, -x)):
                assert (mx, mz) in pts, f"回転体ドーム y={y} で ({x},{z}) の 8 対称点 ({mx},{mz}) が欠落"

    # 外部空気 BFS フラッドフィルにより閉じた内部空気空間が非空で存在することを直接検証
    enclosed_air = _find_enclosed_air_cells(dome_vol)
    assert len(enclosed_air) > 0, "回転体ドーム内部に閉じた内部空気空間が確認できません"

    # 陰性確認: 内部空気と外部空気の両方に隣接する単層殻の 1 ブロックに穴を開けると外部空気が内部へ貫通すること
    dome_occupied = {pos for pos, _ in dome_vol}
    breach_pos = next(
        pos
        for pos in dome_occupied
        if any(
            (pos + d) in enclosed_air
            for d in (Vec3(1, 0, 0), Vec3(-1, 0, 0), Vec3(0, 1, 0), Vec3(0, -1, 0), Vec3(0, 0, 1), Vec3(0, 0, -1))
        )
        and any(
            (pos + d) not in dome_occupied and (pos + d) not in enclosed_air
            for d in (Vec3(1, 0, 0), Vec3(-1, 0, 0), Vec3(0, 1, 0), Vec3(0, -1, 0), Vec3(0, 0, 1), Vec3(0, 0, -1))
        )
    )
    breached_vol = BlockVolume()
    for pos, st in dome_vol:
        if pos == breach_pos:
            continue
        breached_vol.set(pos, st, source_id=dome_vol.source_id_at(pos))
    assert _find_enclosed_air_cells(breached_vol) == set(), (
        "1 ブロック開口後も内部空気が閉空間のまま誤判定されました"
    )

    # 独立閉殻の接地・面接触・ピンホールエラー 0 件を確認
    dome_report = VerificationEngine().verify(
        dome_vol,
        build_id="stage6_mode4_revolved_dome",
        revision=1,
        ground_y=0,
        structural_source_ids={"oct_dome.shell"},
    )
    dome_errors = [v for v in dome_report.violations if v.severity == "error"]
    assert dome_errors == [], f"回転体ドーム検証エラー: {[(e.code, e.message) for e in dome_errors]}"


def test_mode5_linear_repeat_arcade() -> None:
    """⑤ 平行反復アーケード（repeat(direction="u")）の Stage 0-4・建築全体診断合格を検証。"""
    ir = _build_mode5_linear_arcade_ir()
    _validate_ir_schema(ir)
    compiled = compile_authoring_ir(ir)
    _verify_stage0_to_4(compiled, build_id="stage6_mode5_linear_arcade")

    building = compiled.normalized_ir.buildings[0]
    assert len(building.stories[0].parts) == 9  # 玄関 1 + 南4 + 北4
    ev = evaluate_whole_building(compiled.volume, building)
    _assert_whole_building_passed(ev, "mode5_linear_arcade")


def test_mode6_vertical_repeat_multistory_tower() -> None:
    """⑥ 垂直反復多層塔（repeat(direction="story")＋全階到達確認）の Stage 0-4・建築全体診断合格を検証。"""
    ir = _build_mode6_vertical_multistory_tower_ir()
    _validate_ir_schema(ir)
    compiled = compile_authoring_ir(ir)
    _verify_stage0_to_4(compiled, build_id="stage6_mode6_vertical_tower")

    building = compiled.normalized_ir.buildings[0]
    # 3 階すべてに 4 方位の窓が展開され、全 3 階の到達ターゲットが存在すること
    assert len(building.stories) == 3
    for st in building.stories:
        win_parts = [p for p in st.parts if p.part_type == "opening.slit_window"]
        assert len(win_parts) == 4
    assert len(compiled.traversal_targets) == 3

    ev = evaluate_whole_building(compiled.volume, building)
    _assert_whole_building_passed(ev, "mode6_vertical_tower")
    assert ev.proportion.story_count == 3


def test_mode7_radial_expansion_and_rotunda_colonnade() -> None:
    """⑦ 放射状反復（radial 展開検証＋現行 IR 生成可能なロトンダ/柱廊建築統合検証）。"""
    # (a) radial 展開（outward / inward）の期待座標集合・実 facing 方向と格子衝突検出
    rad_out = expand_symmetry_ops(
        {
            "op": "radial",
            "center": [6, 6],
            "radius": 5,
            "count": 8,
            "startAngleDeg": 0,
            "facingMode": "outward",
            "target": {"id": "col_cap", "type": "joint.column_capital", "position": [0, 1, 0]},
        }
    )
    assert len(rad_out.parts) == 8
    expected_rad_out_coords = {
        Vec3(11, 1, 6),
        Vec3(10, 1, 10),
        Vec3(6, 1, 11),
        Vec3(2, 1, 10),
        Vec3(1, 1, 6),
        Vec3(2, 1, 2),
        Vec3(6, 1, 1),
        Vec3(10, 1, 2),
    }
    assert {p.position for p in rad_out.parts} == expected_rad_out_coords
    assert [rad_out.parts[i].props["facing"] for i in (0, 2, 4, 6)] == [
        "east",
        "south",
        "west",
        "north",
    ]
    oct_rad = verify_octagonal_sectors(rad_out.parts, center_xz=(6.0, 6.0))
    assert oct_rad.is_symmetric is True
    assert oct_rad.is_connected is True

    rad_in = expand_symmetry_ops(
        {
            "op": "radial",
            "center": [6, 6],
            "radius": 5,
            "count": 4,
            "startAngleDeg": 0,
            "facingMode": "inward",
            "target": {"id": "bench", "type": "prop.hearth_assembly", "position": [0, 1, 0]},
        }
    )
    assert [p.position for p in rad_in.parts] == [
        Vec3(11, 1, 6),
        Vec3(6, 1, 11),
        Vec3(1, 1, 6),
        Vec3(6, 1, 1),
    ]
    assert [p.props["facing"] for p in rad_in.parts] == ["west", "north", "east", "south"]

    with pytest.raises(SymmetryValidationError) as col_exc:
        expand_symmetry_ops(
            {
                "op": "radial",
                "center": [0, 0],
                "radius": 1.0,
                "count": 12,
                "facingMode": "outward",
                "target": {"id": "post", "type": "joint.column_capital"},
            },
            strict_radial_collision=True,
        )
    assert col_exc.value.diagnostic.code == "RADIAL_GRID_COLLISION"

    # (b) 現行 IR 生成可能なロトンダ/柱廊建築の統合検証
    ir = _build_mode7_rotunda_colonnade_ir()
    _validate_ir_schema(ir)
    compiled = compile_authoring_ir(ir)
    _verify_stage0_to_4(compiled, build_id="stage6_mode7_rotunda")

    building = compiled.normalized_ir.buildings[0]
    ev = evaluate_whole_building(compiled.volume, building)
    _assert_whole_building_passed(ev, "mode7_rotunda_colonnade")


# ---------------------------------------------------------------------------
# 2. 陰性フィクスチャ 3 種（豆腐箱・乱雑パレット・比率破綻）
# ---------------------------------------------------------------------------


def test_negative_fixture_1_boxy_tofu_detected() -> None:
    """陰性 1: 単調な直方体（豆腐箱）に対して TOO_BOXY_SILHOUETTE を確実に検出する。"""
    tofu_ir: dict[str, Any] = {
        "irVersion": AUTHORING_IR_VERSION,
        "style": "medieval_cottage",
        "roles": _contrasting_medieval_roles(),
        "buildings": [
            {
                "id": "tofu_box",
                "origin": [0, 0],
                "baseY": 0,
                "size": [9, 9],
                "facing": "south",
                "stories": [{"id": "s1", "height": 5, "parts": []}],
                "roof": {},
            }
        ],
    }
    compiled = compile_authoring_ir(tofu_ir)
    ev = evaluate_whole_building(compiled.volume, compiled.normalized_ir.buildings[0])
    assert ev.passed is False
    assert ev.silhouette.is_too_boxy is True
    assert ev.silhouette.passed is False
    assert any(n.code == "TOO_BOXY_SILHOUETTE" for n in ev.notices)


def test_negative_fixture_2_chaotic_palette_and_processing_mismatch() -> None:
    """陰性 2: 混合不適合（明度差超過）混色＋高彩度・異テーマ乱雑パレットで低統一感スコア・混色違反を検出する。"""
    chaotic_ir: dict[str, Any] = {
        "irVersion": AUTHORING_IR_VERSION,
        "style": "medieval_cottage",
        "roles": {
            "wall": "minecraft:stone_bricks",
            "gable_wall": "minecraft:stone_bricks",
            "foundation": "minecraft:magenta_concrete",
            "floor": "minecraft:lime_wool",
            "pillar": "minecraft:dark_oak_log",
            "beam": "minecraft:dark_oak_log",
            "trim_stairs": "minecraft:dark_oak_stairs",
            "door": "minecraft:dark_oak_door",
            "roof_stairs": "minecraft:crimson_stairs",
            "roof_backing": "minecraft:crimson_stairs",
            "roof_ridge_cap": "minecraft:crimson_slab",
        },
        "materialShader": {
            "name": "chaotic_wall_mix",
            "seed": 5,
            "noise": {"wavelength": 6.0, "octaves": 2},
            "rules": [
                {
                    "name": "mixed_processing_wall",
                    "target_roles": ["wall"],
                    "target_blocks": ["minecraft:stone_bricks"],
                    "base_layers": [
                        ["minecraft:stone_bricks", 0.34],
                        ["minecraft:deepslate_bricks", 0.33],
                        ["minecraft:cobblestone", 0.33],
                    ],
                }
            ],
        },
        "buildings": [
            {
                "id": "chaotic_house",
                "origin": [0, 0],
                "baseY": 0,
                "size": [11, 9],
                "facing": "south",
                "stories": [
                    {
                        "id": "s1",
                        "height": 5,
                        "parts": [
                            {"id": "d1", "host": "south", "type": "opening.framed_door", "u": 5, "v": 0},
                        ],
                    }
                ],
                "roof": {"type": "gable", "axis": "x", "overhang": 1, "backing": True},
            }
        ],
    }
    compiled = compile_authoring_ir(chaotic_ir)
    ev = evaluate_whole_building(compiled.volume, compiled.normalized_ir.buildings[0])
    assert ev.passed is False
    assert ev.uniformity.passed is False
    assert ev.uniformity.score < 0.65
    codes = {n.code for n in ev.notices}
    assert "FACADE_LAYER_MIXING_INCOMPATIBLE" in codes
    assert "UNIFORMITY_PROCESSING_MISMATCH" in codes


def test_negative_fixture_3_extreme_proportion_breakdown() -> None:
    """陰性 3: 極端なスレンダー比・鉛直比率破綻を確実に検出する。"""
    needle_ir: dict[str, Any] = {
        "irVersion": AUTHORING_IR_VERSION,
        "style": "medieval_cottage",
        "roles": _contrasting_medieval_roles(),
        "buildings": [
            {
                "id": "needle_box",
                "origin": [0, 0],
                "baseY": 0,
                "size": [5, 5],
                "facing": "south",
                "stories": [
                    {
                        "id": "s1",
                        "height": 14,
                        "parts": [
                            {"id": "d1", "host": "south", "type": "opening.framed_door", "u": 2, "v": 0},
                        ],
                    }
                ],
                "roof": {"type": "gable", "axis": "x", "overhang": 1, "backing": True},
            }
        ],
    }
    compiled = compile_authoring_ir(needle_ir)
    ev = evaluate_whole_building(compiled.volume, compiled.normalized_ir.buildings[0])
    assert ev.passed is False
    assert ev.proportion.passed is False
    assert ev.proportion.slenderness_ratio > 2.4
    codes = {n.code for n in ev.notices}
    assert "PROPORTION_SLENDERNESS_EXTREME" in codes


# ---------------------------------------------------------------------------
# 3. 記述量計測（手書き列挙ベースライン IR に対する文字数・JSON トークン削減率）
# ---------------------------------------------------------------------------


def _json_metrics(obj: Any) -> tuple[int, int]:
    dumped = json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
    return len(dumped), len(_JSON_TOKEN_RE.findall(dumped))


def _compute_reduction_entry(compact_obj: Any, baseline_obj: Any) -> dict[str, float | int]:
    """コンパクト表現とベースライン表現の文字数・JSON トークン削減率を共通集計する。"""
    c_chars, c_tokens = _json_metrics(compact_obj)
    b_chars, b_tokens = _json_metrics(baseline_obj)
    return {
        "compact_chars": c_chars,
        "baseline_chars": b_chars,
        "char_reduction_pct": round((1.0 - c_chars / b_chars) * 100.0, 2),
        "compact_tokens": c_tokens,
        "baseline_tokens": b_tokens,
        "token_reduction_pct": round((1.0 - c_tokens / b_tokens) * 100.0, 2),
    }


def _part_to_fair_baseline_dict(part, inherited_roles: dict[str, str]) -> dict[str, Any]:
    """親から継承済みの roles を除外し、w / mirrored / 差分 roles のみを保持した公平な手書き部品辞書を返す。"""
    diff_roles = {k: v for k, v in part.roles.items() if inherited_roles.get(k) != v}
    entry: dict[str, Any] = {
        "id": part.source_id.rsplit(".", 1)[-1],
        "host": part.host,
        "type": part.part_type,
    }
    if part.u is not None:
        entry["u"] = part.u
    if part.v is not None:
        entry["v"] = part.v
    if part.w != 0:
        entry["w"] = part.w
    if part.size is not None:
        entry["size"] = list(part.size)
    if diff_roles:
        entry["roles"] = diff_roles
    if part.props:
        entry["props"] = dict(part.props)
    if part.mirrored:
        entry["mirrored"] = True
    return entry


def _manual_enumerated_building_baseline(compact_ir: dict[str, Any]) -> dict[str, Any]:
    """コンパクト ops IR を親継承 roles 除去済みの公平な手書き列挙ベースライン IR へ変換する。"""
    compiled = compile_authoring_ir(compact_ir)
    baseline = copy.deepcopy(compact_ir)
    baseline.pop("defs", None)

    for b_raw, b_norm in zip(baseline["buildings"], compiled.normalized_ir.buildings, strict=True):
        b_raw.pop("ops", None)
        for s_raw, s_norm in zip(b_raw["stories"], b_norm.stories, strict=True):
            s_raw.pop("ops", None)
            story_inherited = {**b_norm.roles, **s_norm.roles}
            s_raw["parts"] = [
                _part_to_fair_baseline_dict(p, story_inherited)
                for p in s_norm.parts
            ]
        if "roof" in b_raw and b_norm.roof is not None:
            b_raw["roof"].pop("ops", None)
            if b_norm.roof.parts:
                roof_inherited = {**b_norm.roles, **b_norm.roof.roles}
                b_raw["roof"]["parts"] = [
                    _part_to_fair_baseline_dict(p, roof_inherited)
                    for p in b_norm.roof.parts
                ]
    return baseline


def _volume_block_map(volume: BlockVolume) -> dict[Vec3, str]:
    return {pos: state.to_string() for pos, state in volume}


def measure_seven_modes_reduction(*, verify_equivalence: bool = True) -> dict[str, dict[str, float | int]]:
    """7 生成方式すべての公平ベースライン文字数・JSON トークン削減率（およびコンパイル同値性）を実測して返す。"""
    results: dict[str, dict[str, float | int]] = {}

    ir_modes: list[tuple[str, dict[str, Any]]] = [
        ("mode1_bilateral_house", _build_mode1_bilateral_house_ir()),
        ("mode2_quad_temple", _build_mode2_quad_symmetry_temple_ir()),
        ("mode3_fourfold_tower", _build_mode3_fourfold_castle_tower_ir()),
        ("mode5_linear_arcade", _build_mode5_linear_arcade_ir()),
        ("mode6_vertical_tower", _build_mode6_vertical_multistory_tower_ir()),
        ("mode7_rotunda_colonnade", _build_mode7_rotunda_colonnade_ir()),
    ]
    for name, compact_ir in ir_modes:
        baseline_ir = _manual_enumerated_building_baseline(compact_ir)
        if verify_equivalence:
            c_compiled = compile_authoring_ir(compact_ir)
            b_compiled = compile_authoring_ir(baseline_ir)
            assert _volume_block_map(c_compiled.volume) == _volume_block_map(b_compiled.volume), (
                f"{name}: コンパクト IR と手書き列挙ベースライン IR のコンパイル結果（座標・ブロック状態）が一致しません"
            )
        results[name] = _compute_reduction_entry(compact_ir, baseline_ir)

    # ④ 8 回回転対称（rotate(steps=8) + diagonalFallback vs 8 部品手書き列挙）
    mode4_compact = {
        "op": "rotate",
        "steps": 8,
        "center": [0, 0],
        "target": {
            "id": "oct_door",
            "type": "opening.framed_door",
            "position": [6, 1, 0],
            "roles": {"door": "minecraft:dark_oak_door", "wall": "minecraft:stone_bricks"},
            "diagonalFallback": {
                "type": "opening.arch_window",
                "props": {"archStyle": "pointed"},
            },
        },
    }
    mode4_expanded = expand_symmetry_ops(mode4_compact)
    mode4_baseline = [
        {
            "id": p.source_id,
            "type": p.part_type,
            "position": p.position.to_list() if p.position is not None else None,
            **({"roles": dict(p.roles)} if p.roles else {}),
            **({"props": dict(p.props)} if p.props else {}),
        }
        for p in mode4_expanded.parts
    ]
    results["mode4_eightfold_ops"] = _compute_reduction_entry(mode4_compact, mode4_baseline)

    # ⑦ radial 操作単体（radial(count=8) vs 8 部品手書き列挙）
    mode7_rad_compact = {
        "op": "radial",
        "center": [6, 6],
        "radius": 5,
        "count": 8,
        "startAngleDeg": 0,
        "facingMode": "outward",
        "target": {
            "id": "col_cap",
            "type": "joint.column_capital",
            "position": [0, 1, 0],
            "roles": {"pillar": "minecraft:dark_oak_log", "trim_stairs": "minecraft:dark_oak_stairs"},
        },
    }
    mode7_rad_expanded = expand_symmetry_ops(mode7_rad_compact)
    mode7_rad_baseline = [
        {
            "id": p.source_id,
            "type": p.part_type,
            "position": p.position.to_list() if p.position is not None else None,
            **({"roles": dict(p.roles)} if p.roles else {}),
            **({"props": dict(p.props)} if p.props else {}),
        }
        for p in mode7_rad_expanded.parts
    ]
    results["mode7_radial_ops"] = _compute_reduction_entry(mode7_rad_compact, mode7_rad_baseline)
    return results


def test_seven_modes_description_size_and_token_reduction() -> None:
    """7 生成方式すべてで公平ベースラインとのコンパイル同値性および文字数・JSON トークン削減を実測検証する。"""
    metrics = measure_seven_modes_reduction(verify_equivalence=True)
    assert len(metrics) == 8  # 6 IR建築 + mode4 8回回転 + mode7 radial

    for name, m in metrics.items():
        assert m["compact_chars"] < m["baseline_chars"], f"{name}: 文字数が削減されていません: {m}"
        assert m["compact_tokens"] < m["baseline_tokens"], f"{name}: トークン数が削減されていません: {m}"
        assert m["char_reduction_pct"] > 0.0, f"{name}: 文字数削減率が正ではありません: {m}"
        assert m["token_reduction_pct"] > 0.0, f"{name}: トークン削減率が正ではありません: {m}"

    avg_char_red = sum(float(m["char_reduction_pct"]) for m in metrics.values()) / len(metrics)
    avg_tok_red = sum(float(m["token_reduction_pct"]) for m in metrics.values()) / len(metrics)
    assert avg_char_red >= 20.0, f"平均文字数削減率が 20% 未満です: {avg_char_red:.2f}%"
    assert avg_tok_red >= 20.0, f"平均トークン削減率が 20% 未満です: {avg_tok_red:.2f}%"


# ---------------------------------------------------------------------------
# 4. 監査指摘回帰テスト（多棟ドット含み ID 隔離・水平断面 90° 回転不変性）
# ---------------------------------------------------------------------------


def test_dotted_building_id_whole_building_isolation() -> None:
    """多棟ボリュームで house と house.east が共存しても、house 診断に他棟セルが混入しないこと。"""
    house_single_ir = _build_mode1_bilateral_house_ir()
    house_single_ir["buildings"][0]["id"] = "house"
    single_compiled = compile_authoring_ir(house_single_ir)
    single_ev = evaluate_whole_building(
        single_compiled.volume, single_compiled.normalized_ir.buildings[0]
    )
    assert single_ev.passed is True

    multi_ir = copy.deepcopy(house_single_ir)
    multi_ir["buildings"].append(
        {
            "id": "house.east",
            "origin": [30, 0],
            "baseY": 0,
            "size": [9, 9],
            "facing": "south",
            "roles": {
                "wall": "minecraft:magenta_concrete",
                "foundation": "minecraft:lime_wool",
                "floor": "minecraft:crimson_planks",
            },
            "stories": [{"id": "s1", "height": 5, "parts": []}],
            "roof": {},
        }
    )
    multi_compiled = compile_authoring_ir(multi_ir)
    b_house = next(b for b in multi_compiled.normalized_ir.buildings if b.id == "house")
    b_east = next(b for b in multi_compiled.normalized_ir.buildings if b.id == "house.east")

    ev_house = evaluate_whole_building(multi_compiled.volume, b_house)
    ev_east = evaluate_whole_building(multi_compiled.volume, b_east)

    # house の評価結果が単独コンパイル時と完全一致し、house.east の豆腐箱/高彩度セルが混入しないこと
    assert ev_house.passed is True
    assert ev_house.proportion == single_ev.proportion
    assert ev_house.uniformity == single_ev.uniformity
    assert ev_house.silhouette == single_ev.silhouette
    assert ev_house.facade.passed is True
    # 一方で house.east 側は豆腐箱として不合格検出されること
    assert ev_east.passed is False
    assert ev_east.silhouette.is_too_boxy is True


def test_silhouette_section_variation_90deg_rotation_invariance() -> None:
    """L 字型複合屋根建築の水平断面変化率・シルエット指標が 90° 回転に対して不変であること。"""
    l_ir: dict[str, Any] = {
        "irVersion": AUTHORING_IR_VERSION,
        "style": "medieval_cottage",
        "roles": _contrasting_medieval_roles(),
        "buildings": [
            {
                "id": "l_manor",
                "origin": [0, 0],
                "baseY": 0,
                "size": [15, 9],
                "facing": "south",
                "stories": [
                    {
                        "id": "s1",
                        "height": 5,
                        "parts": [
                            {"id": "d1", "host": "south", "type": "opening.framed_door", "u": 7, "v": 0},
                        ],
                    }
                ],
                "roof": {
                    "type": "gable_multi",
                    "axis": "x",
                    "overhang": 1,
                    "backing": True,
                    "wings": [
                        {"origin": [0, 0], "size": [15, 9], "axis": "x"},
                        {"origin": [4, -5], "size": [7, 5], "axis": "z"},
                    ],
                },
            }
        ],
    }
    compiled = compile_authoring_ir(l_ir)
    orig_b = compiled.normalized_ir.buildings[0]
    ev_orig = evaluate_whole_building(compiled.volume, orig_b)

    # 全セルを時計回り 90° 回転 (x, y, z) -> (-z, y, x) したボリュームを構築
    rot_vol = BlockVolume()
    for pos, state in compiled.volume:
        r_pos = Vec3(-pos.z, pos.y, pos.x)
        rot_vol.set(r_pos, state, compiled.volume.attributes(pos), source_id=compiled.volume.source_id_at(pos))

    # 翼フットプリントも 90° 回転した NormalizedBuilding を構成
    rot_wings = tuple(
        {
            **w,
            "x0": -(int(w["z0"]) + int(w["depth"]) - 1),
            "z0": int(w["x0"]),
            "width": int(w["depth"]),
            "depth": int(w["width"]),
            "axis": "z" if w.get("axis") == "x" else "x",
        }
        for w in orig_b.roof.wings  # type: ignore[union-attr]
    )
    rot_b = replace(
        orig_b,
        origin=(-(orig_b.origin[1] + orig_b.size[1] - 1), orig_b.origin[0]),
        size=(orig_b.size[1], orig_b.size[0]),
        roof=replace(orig_b.roof, axis="z", wings=rot_wings),  # type: ignore[arg-type]
    )
    ev_rot = evaluate_whole_building(rot_vol, rot_b)

    assert ev_rot.silhouette.section_variation_ratio == pytest.approx(
        ev_orig.silhouette.section_variation_ratio, abs=1e-9
    )
    assert ev_rot.silhouette.top_profile_variation == pytest.approx(
        ev_orig.silhouette.top_profile_variation, abs=1e-9
    )
    assert ev_rot.silhouette.facade_relief_ratio == pytest.approx(
        ev_orig.silhouette.facade_relief_ratio, abs=1e-9
    )
    assert ev_rot.silhouette.eave_overhang_depth == ev_orig.silhouette.eave_overhang_depth
    assert ev_rot.silhouette.score == pytest.approx(ev_orig.silhouette.score, abs=1e-9)


# ---------------------------------------------------------------------------
# 4. camera_planner 必須視点計画 ＋ headless.render_shots（WF_RENDER_SMOKE=1 実撮影）
# ---------------------------------------------------------------------------


def test_camera_planner_and_headless_render_smoke(tmp_path: Path) -> None:
    """必須視点計画と WF_RENDER_SMOKE=1 時のヘッドレス実撮影（pendingChunkCount == 0）を検証する。"""
    ir = _build_mode1_bilateral_house_ir()
    compiled = compile_authoring_ir(ir)
    report = _verify_stage0_to_4(compiled, build_id="stage6_render_smoke")

    planned_contracts = plan_inspection_shots(
        compiled.volume,
        report,
        stage_lock=True,
        stage="props_weathering",
    )
    expected_required = required_stage_shot_ids("props_weathering")
    assert len(planned_contracts) == len(expected_required)
    planned_ids = tuple(s.shot_id for s in planned_contracts)
    assert planned_ids == expected_required
    assert set(planned_ids) == {
        "orbit_south_east",
        "elevation_south",
        "elevation_north",
        "eave_upward",
        "section_y_floor1",
        "section_z_mid",
    }

    vol_bounds = compiled.volume.bounds()
    assert vol_bounds is not None
    render_specs = [
        shot_from_contract(spec, report, revision=1, bounds=vol_bounds)
        for spec in planned_contracts
    ]
    assert len(render_specs) == 6

    if os.getenv("WF_RENDER_SMOKE") == "1":
        scene_bytes = export_scene(compiled.volume)
        out_dir = tmp_path / "stage6_shots"
        legends = render_shots(
            scene_bytes,
            render_specs,
            out_dir,
            synthetic=True,
            width=640,
            height=480,
        )
        assert len(legends) == len(render_specs)
        for spec, legend in zip(render_specs, legends, strict=True):
            assert legend["pendingChunkCount"] == 0
            png_path = out_dir / f"{spec.shot_id}.png"
            json_path = out_dir / f"{spec.shot_id}.json"
            assert png_path.is_file() and png_path.stat().st_size > 0
            assert json_path.is_file() and json_path.stat().st_size > 0
            with Image.open(png_path) as img:
                assert img.format == "PNG"
                assert img.size == (640, 480)
