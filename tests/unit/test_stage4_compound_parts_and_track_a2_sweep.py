"""Issue #26 (Wave 4A / Milestone 5): 段階 4 複合部品 + compiler.py 階段ロック配線 + Track A-2
陽性＋陰性スイープ自動試験。
"""

from __future__ import annotations

from collections import deque
from collections.abc import Collection
from typing import Any

import pytest

from worldforge.blockdata.physical import get_default_physical_shape_registry
from worldforge.ir.auto_state import AutoStateLinker
from worldforge.ir.compiler import compile_authoring_ir, patch_part
from worldforge.ir.normalizer import make_wall_frame, normalize_authoring_ir
from worldforge.ir.parts import compile_part
from worldforge.ir.roof import compile_roof_parts
from worldforge.ir.schema import (
    AUTHORING_IR_VERSION,
    STAGES,
    NormalizedIR,
    NormalizedPart,
    load_parts_catalog,
)
from worldforge.model.block import BlockState
from worldforge.model.transform import DIRECTIONS, Transform
from worldforge.model.vec import Vec3
from worldforge.storage.volume import BlockVolume
from worldforge.verify.contact import is_air_state
from worldforge.verify.engine import VerificationEngine, _default_visual_shape_resolver

_CARDINALS: tuple[str, ...] = ("north", "south", "east", "west")
_ALL_THEMES: tuple[str, ...] = (
    "medieval_cottage",
    "compound_cottage",
    "stone_keep",
    "grand_hall",
    "japanese_hall",
    "irimoya_manor",
)
_DENSITY_ANCHORS: tuple[float, ...] = (0.0, 0.2, 0.45, 0.8, 1.0)
_AIR = BlockState.of("minecraft:air")
_FULL_FACE_WORD = 0xFFFFFFFFFFFFFFFF
_PHYSICAL_SHAPES = get_default_physical_shape_registry()
_FULL_OPAQUE_CACHE: dict[BlockState, bool] = {}


def _is_full_opaque(state: BlockState | None) -> bool:
    if state is None or is_air_state(state):
        return False
    cached = _FULL_OPAQUE_CACHE.get(state)
    if cached is not None:
        return cached
    vshape = _default_visual_shape_resolver(state, _PHYSICAL_SHAPES)
    is_full = bool(all(int(w) == _FULL_FACE_WORD for w in vshape.vis_face16.flat))
    _FULL_OPAQUE_CACHE[state] = is_full
    return is_full


def _is_glazing(state: BlockState | None) -> bool:
    if state is None or is_air_state(state):
        return False
    return (
        state.id.endswith("_pane")
        or state.id.endswith("_glass")
        or state.id in ("minecraft:glass", "minecraft:iron_bars")
    )


def _has_interior_leak(
    volume: BlockVolume,
    interior_seed: Vec3,
    *,
    sealed_glazing_positions: Collection[Vec3] = (),
) -> bool:
    """6 面 256px フル不透過ブロック（および指定ガラス面）以外を透過とみなす BFS 気密検査。"""
    bounds = volume.bounds()
    if bounds is None or not is_air_state(volume.get(interior_seed)):
        return True
    glazing_set = set(sealed_glazing_positions)
    min_x, min_y, min_z = bounds.min.x - 1, bounds.min.y - 1, bounds.min.z - 1
    max_x, max_y, max_z = bounds.max.x + 1, bounds.max.y + 1, bounds.max.z + 1
    visited: set[Vec3] = {interior_seed}
    queue: deque[Vec3] = deque([interior_seed])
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
            if nxt in visited:
                continue
            st = volume.get(nxt)
            if nxt in glazing_set and _is_glazing(st):
                continue
            if not _is_full_opaque(st):
                visited.add(nxt)
                queue.append(nxt)
    return False


def _verify_all_stages_zero_errors(ir: dict[str, Any], build_id: str) -> None:
    engine = VerificationEngine()
    for stage in STAGES:
        compiled = compile_authoring_ir(ir, target_stage=stage)
        report = engine.verify(
            compiled.volume,
            build_id=f"{build_id}_{stage}",
            revision=1,
            ground_y=0,
            clearances=[(c.owner_id, c.kind, c.bounds) for c in compiled.clearances],
            normalized_ir=compiled.normalized_ir,
            stage=stage,
            structural_source_ids=compiled.structural_source_ids,
            entry_anchor=compiled.entry_anchor,
            traversal_targets=compiled.traversal_targets,
        )
        errors = [v for v in report.violations if v.severity == "error"]
        assert errors == [], (
            f"{build_id} stage={stage} で検証エラー: "
            + "; ".join(f"{v.code}({v.source_id}): {v.message}" for v in errors)
        )


def _count_decor_cells(volume: BlockVolume, baseline_d0: BlockVolume) -> int:
    decor_positions: set[Vec3] = set()
    for pos, state in volume:
        sid = volume.source_id_at(pos)
        if sid is not None and ".decor." in sid:
            decor_positions.add(pos)
        elif baseline_d0.get(pos) != state:
            decor_positions.add(pos)
    return len(decor_positions)


def _build_theme_ir(theme: str, density: float | None = None) -> dict[str, Any]:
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
                "size": [11, 7],
                "facing": "south",
                "stories": stories,
                "roof": roof_by_theme[theme],
            }
        ],
    }
    if density is not None:
        ir["decorationDensity"] = density
    return ir


# ---------------------------------------------------------------------------
# 1. 陽性スイープ: 3 種複合部品 × 4 方位 × 鏡映 (False/True) + 気密 + ロック保持
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("host", _CARDINALS)
@pytest.mark.parametrize("mirrored", [False, True])
def test_tri_depth_window_four_facings_mirrored_airtight_and_locked(
    host: str, mirrored: bool
) -> None:
    """三段階奥行き窓枠の 4 方位 × 鏡映、w=-1 室内気密、Stage 0〜4 エラー 0、階段ロック 100% 保持。"""
    door_host = "north" if host == "south" else ("south" if host == "north" else "south")
    ir: dict[str, Any] = {
        "irVersion": AUTHORING_IR_VERSION,
        "style": "medieval_cottage",
        "buildings": [
            {
                "id": "b1",
                "size": [11, 11],
                "facing": door_host,
                "stories": [
                    {
                        "id": "s1",
                        "height": 5,
                        "parts": [
                            {"id": "door", "host": door_host, "type": "opening.framed_door", "u": 5, "v": 0},
                            {
                                "id": "tri_win",
                                "host": host,
                                "type": "opening.tri_depth_window",
                                "u": 4,
                                "v": 1,
                                "size": [3, 3],
                                "mirrored": mirrored,
                            },
                        ],
                    }
                ],
                "roof": {"type": "gable", "axis": "x", "overhang": 1, "backing": True},
            }
        ],
    }
    _verify_all_stages_zero_errors(ir, f"tri_win_{host}_m{int(mirrored)}")

    compiled = compile_authoring_ir(ir)
    vol = compiled.volume
    assert len(compiled.locked_stair_positions) > 0

    # 3 段階奥行き構造確認: w=-1 後退ガラス、w=0 中間彫込み階段、w=+1 外額縁マイター階段
    frame = make_wall_frame(host, (0, 0), (11, 11), 1)
    glass_pos = frame.to_world(5, 2, -1)
    recess_air_pos = frame.to_world(5, 2, 0)
    sill_mid_pos = frame.to_world(5, 1, 0)
    corner_outer_pos = frame.to_world(4, 1, 1)

    assert _is_glazing(vol.get(glass_pos)), "w=-1 に後退ガラスが配置されていません"
    assert is_air_state(vol.get(recess_air_pos)), "w=0 ガラス前面が彫込み空気ではありません"
    assert (st := vol.get(sill_mid_pos)) is not None and st.id.endswith("_stairs")
    assert (cst := vol.get(corner_outer_pos)) is not None and cst.id.endswith("_stairs")
    assert cst.get("shape") in ("outer_left", "outer_right")
    assert sill_mid_pos in compiled.locked_stair_positions
    assert corner_outer_pos in compiled.locked_stair_positions

    # AutoStateLinker 適用前の期待彫刻階段集合 (compile_part 直接出力) と最終ボリュームを直接比較し、
    # ロック登録漏れ・初回 AutoStateLinker による変形が 0 件であることを厳密検証する
    pre_vol = BlockVolume()
    for u in range(11):
        for v in range(4):
            pre_vol.set(frame.to_world(u, v, 0), BlockState.of("minecraft:oak_planks"), source_id="wall")
    tri_part = next(
        p for p in compiled.normalized_ir.buildings[0].stories[0].parts if p.source_id == "b1.s1.tri_win"
    )
    pre_locked: set[Vec3] = set()
    compile_part(pre_vol, tri_part, frame, (11, 4), load_parts_catalog(), locked_stairs_out=pre_locked)
    expected_sculpted = {
        p: (st.id, st.get("facing"), st.get("half"), st.get("shape"))
        for p, st in pre_vol
        if pre_vol.source_id_at(p) == "b1.s1.tri_win" and st.id.endswith("_stairs")
    }
    assert len(expected_sculpted) >= 8
    assert set(expected_sculpted.keys()).issubset(compiled.locked_stair_positions)
    for p, expected in expected_sculpted.items():
        cur = vol.get(p)
        assert cur is not None
        assert (cur.id, cur.get("facing"), cur.get("half"), cur.get("shape")) == expected, (
            f"初回 AutoStateLinker で彫刻階段 {p} が変形しました: got={cur} != expected={expected}"
        )

    # w=-1 室内気密検査（天井・扉を閉じた気密殻で室内 BFS 漏洩 0）
    sealed = BlockVolume()
    for pos, st in vol:
        sealed.set(pos, st, vol.attributes(pos), source_id=vol.source_id_at(pos))
    cap = BlockState.of("minecraft:stone_bricks")
    for x in range(1, 10):
        for z in range(1, 10):
            sealed.set(Vec3(x, 5, z), cap, source_id="test.cap")
    # 扉セルを壁で塞いで窓単独の気密性を純粋検証
    door_frame = make_wall_frame(door_host, (0, 0), (11, 11), 1)
    for dv in range(3):
        sealed.set(door_frame.to_world(5, dv, 0), cap, source_id="test.door_seal")
    assert not _has_interior_leak(
        sealed, Vec3(5, 2, 5), sealed_glazing_positions=(glass_pos,)
    ), f"host={host}, mirrored={mirrored} で室内気密漏洩が発生しました"


def test_tri_depth_window_adjacent_spacing_and_low_eave_clearance() -> None:
    """近接窓間隔（2 窓連続配置）および低軒下（階高 4・窓上端が軒直下）でエラー 0・クリアランス非侵害。"""
    ir: dict[str, Any] = {
        "irVersion": AUTHORING_IR_VERSION,
        "style": "medieval_cottage",
        "buildings": [
            {
                "id": "b1",
                "size": [13, 9],
                "facing": "south",
                "stories": [
                    {
                        "id": "s1",
                        "height": 4,
                        "parts": [
                            {"id": "door", "host": "south", "type": "opening.framed_door", "u": 6, "v": 0},
                            {
                                "id": "win_left",
                                "host": "north",
                                "type": "opening.tri_depth_window",
                                "u": 2,
                                "v": 0,
                                "size": [3, 3],
                            },
                            {
                                "id": "win_right",
                                "host": "north",
                                "type": "opening.tri_depth_window",
                                "u": 6,
                                "v": 0,
                                "size": [3, 3],
                            },
                        ],
                    }
                ],
                "roof": {
                    "type": "gable",
                    "axis": "x",
                    "overhang": 1,
                    "backing": True,
                    "parts": [
                        {"id": "eave_n", "host": "north", "type": "eave.compound_cornice", "u": 1, "size": [11, 1]},
                    ],
                },
            }
        ],
    }
    _verify_all_stages_zero_errors(ir, "adjacent_and_low_eave")


@pytest.mark.parametrize("host", _CARDINALS)
@pytest.mark.parametrize("mirrored", [False, True])
def test_curved_column_capital_four_facings_mirrored_and_locked(
    host: str, mirrored: bool
) -> None:
    """多段曲線柱頭の 4 方位 × 鏡映、Stage 0〜4 エラー 0、マイター/彫刻階段ロック保持。"""
    ir: dict[str, Any] = {
        "irVersion": AUTHORING_IR_VERSION,
        "style": "stone_keep",
        "buildings": [
            {
                "id": "b1",
                "size": [11, 11],
                "facing": "south",
                "stories": [
                    {
                        "id": "s1",
                        "height": 5,
                        "parts": [
                            {"id": "door", "host": "south", "type": "opening.framed_door", "u": 5, "v": 0},
                            {
                                "id": "cap",
                                "host": host,
                                "type": "joint.curved_column_capital",
                                "u": 0,
                                "v": 2,
                                "size": [1, 2],
                                "mirrored": mirrored,
                            },
                        ],
                    }
                ],
                "roof": {"type": "gable", "axis": "x", "overhang": 1, "backing": True},
            }
        ],
    }
    _verify_all_stages_zero_errors(ir, f"curved_cap_{host}_m{int(mirrored)}")
    compiled = compile_authoring_ir(ir)
    cap_locked = [
        p for p in compiled.locked_stair_positions if compiled.volume.source_id_at(p) == "b1.s1.cap"
    ]
    assert len(cap_locked) >= 2, "多段曲線柱頭の彫刻階段がロック登録されていません"
    # 下段リングにマイター階段 (outer_left/outer_right) が保持されていること
    miter_stairs = [
        p
        for p in cap_locked
        if (st := compiled.volume.get(p)) is not None
        and st.get("shape") in ("outer_left", "outer_right")
    ]
    assert len(miter_stairs) >= 1


@pytest.mark.parametrize("host", _CARDINALS)
@pytest.mark.parametrize("mirrored", [False, True])
def test_compound_cornice_four_facings_mirrored_and_three_layers(
    host: str, mirrored: bool
) -> None:
    """複合軒（連続コーニス + 周期持ち送り + 垂木列）の 4 方位 × 鏡映・低軒下非侵害・ロック保持。"""
    roof_axis = "x" if host in ("north", "south") else "z"
    door_host = "south" if host != "south" else "north"
    ir: dict[str, Any] = {
        "irVersion": AUTHORING_IR_VERSION,
        "style": "medieval_cottage",
        "buildings": [
            {
                "id": "b1",
                "size": [11, 11],
                "facing": door_host,
                "stories": [
                    {
                        "id": "s1",
                        "height": 5,
                        "parts": [
                            {"id": "door", "host": door_host, "type": "opening.framed_door", "u": 5, "v": 0},
                            {"id": "win", "host": host, "type": "opening.recessed_window", "u": 4, "v": 1, "size": [3, 2]},
                        ],
                    }
                ],
                "roof": {
                    "type": "gable",
                    "axis": roof_axis,
                    "overhang": 1,
                    "backing": True,
                    "parts": [
                        {
                            "id": "cornice",
                            "host": host,
                            "type": "eave.compound_cornice",
                            "u": 1,
                            "size": [9, 1],
                            "mirrored": mirrored,
                        }
                    ],
                },
            }
        ],
    }
    _verify_all_stages_zero_errors(ir, f"compound_cornice_{host}_m{int(mirrored)}")
    compiled = compile_authoring_ir(ir)
    vol = compiled.volume
    cornice_cells = [p for p, _ in vol if vol.source_id_at(p) == "b1.roof.cornice"]
    assert len(cornice_cells) > 9, "連続コーニス + 周期持ち送り + 垂木列の 3 層が展開されていません"
    # 垂木スラブ (_slab) と彫刻階段 (_stairs) の双方が存在する
    assert any(vol.get(p).id.endswith("_slab") for p in cornice_cells if vol.get(p) is not None)
    cornice_locked = [p for p in compiled.locked_stair_positions if vol.source_id_at(p) == "b1.roof.cornice"]
    assert len(cornice_locked) >= 9


# ---------------------------------------------------------------------------
# 2. compiler.py 階段ロック配線・通常階段上書き解除・通常自動接続維持
# ---------------------------------------------------------------------------


def test_compiler_stair_lock_overwrite_unlock_and_normal_auto_connections() -> None:
    """compile_authoring_ir 経路で通常階段上書き時に旧ロックが解除され自動接続し、通常フェンス/壁/屋根階段の自動接続が維持されること。"""
    ir: dict[str, Any] = {
        "irVersion": AUTHORING_IR_VERSION,
        "style": "medieval_cottage",
        "buildings": [
            {
                "id": "b1",
                "size": [13, 9],
                "facing": "south",
                "stories": [
                    {
                        "id": "s1",
                        "height": 5,
                        "parts": [
                            {"id": "door", "host": "south", "type": "opening.framed_door", "u": 6, "v": 0},
                            {
                                "id": "tri_win",
                                "host": "north",
                                "type": "opening.tri_depth_window",
                                "u": 2,
                                "v": 1,
                                "size": [3, 3],
                            },
                            # 後続の通常部品（非ロック階段 beam_corbel）で tri_win 外額縁上端 (u=2, v=3, w=+1) を上書き
                            {
                                "id": "overwrite_corbel",
                                "host": "north",
                                "type": "joint.beam_corbel",
                                "u": 2,
                                "v": 3,
                                "size": [1, 1],
                                "stage": "openings_trims",
                            },
                            # 通常フェンス（壁掛けランタン）の自動接続確認用
                            {
                                "id": "lantern_w",
                                "host": "west",
                                "type": "prop.wall_lantern",
                                "u": 4,
                                "v": 2,
                            },
                        ],
                    }
                ],
                "roof": {"type": "gable", "axis": "x", "overhang": 1, "backing": True},
            }
        ],
    }
    # beam_corbel は envelope_roof なので openings_trims の tri_win が後から上書きする逆順ケースも、
    # かつ同一 stage 内で非ロック階段がロック階段を上書きするケースを直接検証する
    compiled = compile_authoring_ir(ir)
    vol = compiled.volume

    # 1. 通常フェンス（wall_lantern のブラケット）が外壁側へ自動接続されていること
    lantern_fences = [
        (p, st)
        for p, st in vol
        if vol.source_id_at(p) == "b1.s1.lantern_w" and st.id.endswith("_fence")
    ]
    assert len(lantern_fences) == 1
    _, fence_st = lantern_fences[0]
    assert fence_st.get("east") == "true", "通常フェンスの自動接続が維持されていません"

    # 2. 屋根階段はロック対象外であること
    roof_stairs = [
        p
        for p, st in vol
        if (sid := vol.source_id_at(p)) is not None
        and sid.startswith("b1.roof.")
        and st.id.endswith("_stairs")
    ]
    assert len(roof_stairs) > 0
    assert all(p not in compiled.locked_stair_positions for p in roof_stairs)

    # 3. 同一 compile_authoring_ir 内でロック済み階段を後続の通常（非ロック）階段で上書きした場合の旧ロック解除
    #    envelope_roof の curved_column_capital (ロックあり) を openings_trims の recessed_window (非ロック階段) で上書き
    ir_overwrite: dict[str, Any] = {
        "irVersion": AUTHORING_IR_VERSION,
        "style": "medieval_cottage",
        "buildings": [
            {
                "id": "b1",
                "size": [11, 9],
                "facing": "south",
                "stories": [
                    {
                        "id": "s1",
                        "height": 5,
                        "parts": [
                            {"id": "door", "host": "south", "type": "opening.framed_door", "u": 5, "v": 0},
                            {
                                "id": "cap_locked",
                                "host": "north",
                                "type": "joint.curved_column_capital",
                                "u": 4,
                                "v": 2,
                                "size": [1, 2],
                            },
                            # openings_trims 段階で u=4, v=2 (w=0) の直上・周囲を非ロック階段付き窓で上書き
                            {
                                "id": "win_unlock",
                                "host": "north",
                                "type": "opening.recessed_window",
                                "u": 3,
                                "v": 1,
                                "size": [3, 3],
                            },
                        ],
                    }
                ],
                "roof": {"type": "gable", "axis": "x", "overhang": 1, "backing": True},
            }
        ],
    }
    res_ow = compile_authoring_ir(ir_overwrite)
    # win_unlock が上書きした全座標は locked_stair_positions から除外されていること
    win_cells = {p for p, _ in res_ow.volume if res_ow.volume.source_id_at(p) == "b1.s1.win_unlock"}
    assert len(win_cells) > 0
    assert win_cells.isdisjoint(res_ow.locked_stair_positions), (
        "後続の非ロック部品で上書きされた座標の旧ロックが解除されていません"
    )
    # 隣接する直交非ロック階段を置いた場合、ロック解除された座標は AutoStateLinker で自動コーナー接続する
    test_vol = BlockVolume()
    frame = make_wall_frame("south", (0, 0), (11, 9), 1)
    for u in range(11):
        for v in range(4):
            test_vol.set(frame.to_world(u, v, 0), BlockState.of("minecraft:stone_bricks"), source_id="wall")
    locked_set: set[Vec3] = set()
    catalog = load_parts_catalog()
    # 先にロック付き三段階窓を配置
    tri_part = NormalizedPart(
        source_id="p.tri",
        host="south",
        part_type="opening.tri_depth_window",
        u=3,
        v=1,
        w=0,
        size=(3, 3),
        roles={"wall": "minecraft:stone_bricks", "trim_stairs": "minecraft:stone_brick_stairs", "glazing": "minecraft:glass_pane"},
        props={},
        structural=False,
        stage="openings_trims",
    )
    compile_part(test_vol, tri_part, frame, (11, 4), catalog, locked_stairs_out=locked_set)
    target_pos = frame.to_world(4, 1, 0)
    assert target_pos in locked_set
    # 後続の非ロック通常階段（beam_corbel）で target_pos と同じ w=+1 位置を上書きし、直交階段を隣接させる
    outer_sill_pos = frame.to_world(4, 1, 1)
    assert outer_sill_pos in locked_set
    corbel_part = NormalizedPart(
        source_id="p.corbel",
        host="south",
        part_type="joint.beam_corbel",
        u=4,
        v=1,
        w=0,
        size=(1, 1),
        roles={"corbel_stairs": "minecraft:stone_brick_stairs"},
        props={},
        structural=True,
        stage="envelope_roof",
    )
    compile_part(test_vol, corbel_part, frame, (11, 4), catalog, locked_stairs_out=locked_set)
    assert outer_sill_pos not in locked_set, "通常階段での上書きで旧ロックが解除されていません"
    # 直交する通常階段を北側隣接へ置いて AutoStateLinker が outer_* へ自動接続することを確認
    test_vol.set(
        outer_sill_pos + Vec3(0, 0, -1),
        BlockState.of("minecraft:stone_brick_stairs", facing="east", half="top", shape="straight"),
        source_id="p.ortho",
    )
    AutoStateLinker(runtime_shapes=_PHYSICAL_SHAPES).apply(test_vol, locked_positions=locked_set)
    linked = test_vol.get(outer_sill_pos)
    assert linked is not None and linked.get("shape") in ("outer_left", "outer_right")


# ---------------------------------------------------------------------------
# 3. mirrored 伝播・to_dict/from_dict・roof 展開・patch_part 保持・二重鏡映ゼロ
# ---------------------------------------------------------------------------


def test_mirrored_roundtrip_roof_expansion_patch_part_and_no_double_mirror() -> None:
    """mirrored 属性の往復保存・roof 展開・patch_part 保持、および 4 方位 × 鏡映での二重反転ゼロを検証する。"""
    # 1. NormalizedPart to_dict()/from_dict(): False 時は出力しない、True 時は往復保持
    p_false = NormalizedPart(
        source_id="b1.s1.p1",
        host="south",
        part_type="opening.tri_depth_window",
        u=2,
        v=1,
        w=0,
        size=(3, 3),
        roles={},
        props={},
        structural=False,
        stage="openings_trims",
        mirrored=False,
    )
    d_false = p_false.to_dict()
    assert "mirrored" not in d_false
    assert NormalizedPart.from_dict(d_false).mirrored is False

    p_true = NormalizedPart(
        source_id="b1.s1.p2",
        host="south",
        part_type="opening.tri_depth_window",
        u=6,
        v=1,
        w=0,
        size=(3, 3),
        roles={},
        props={},
        structural=False,
        stage="openings_trims",
        mirrored=True,
    )
    d_true = p_true.to_dict()
    assert d_true["mirrored"] is True
    assert NormalizedPart.from_dict(d_true).mirrored is True

    # 2. normalizer.py -> NormalizedPart.mirrored 伝播 + patch_part 保持 + roof 展開保持
    ir_ops: dict[str, Any] = {
        "irVersion": AUTHORING_IR_VERSION,
        "style": "medieval_cottage",
        "buildings": [
            {
                "id": "b1",
                "size": [15, 9],
                "facing": "south",
                "stories": [
                    {
                        "id": "s1",
                        "height": 5,
                        "parts": [
                            {"id": "door", "host": "south", "type": "opening.framed_door", "u": 7, "v": 0},
                        ],
                        "ops": [
                            {
                                "op": "mirror",
                                "axis": "u",
                                "at": "center",
                                "target": {
                                    "id": "tri_win",
                                    "host": "north",
                                    "type": "opening.tri_depth_window",
                                    "u": 2,
                                    "v": 1,
                                    "size": [3, 3],
                                },
                            }
                        ],
                    }
                ],
                "roof": {
                    "type": "gable",
                    "axis": "x",
                    "overhang": 1,
                    "backing": True,
                    "ops": [
                        {
                            "op": "mirror",
                            "axis": "u",
                            "at": "center",
                            "target": {
                                "id": "eave_seg",
                                "host": "eaves",
                                "type": "eave.compound_cornice",
                                "u": 1,
                                "size": [4, 1],
                            },
                        }
                    ],
                },
            }
        ],
    }
    norm = normalize_authoring_ir(ir_ops)
    s1_tri = [p for p in norm.buildings[0].stories[0].parts if p.part_type == "opening.tri_depth_window"]
    assert len(s1_tri) == 2
    assert {p.mirrored for p in s1_tri} == {False, True}

    # NormalizedIR to_dict/from_dict 往復
    restored = NormalizedIR.from_dict(norm.to_dict())
    restored_tri = [p for p in restored.buildings[0].stories[0].parts if p.part_type == "opening.tri_depth_window"]
    assert [p.mirrored for p in restored_tri] == [p.mirrored for p in s1_tri]

    # patch_part 後も mirrored=True が脱落しない
    mirrored_part = next(p for p in restored_tri if p.mirrored)
    patched = patch_part(restored, mirrored_part.source_id, {"roles": {"glazing": "minecraft:tinted_glass"}})
    patched_part = next(
        p for p in patched.buildings[0].stories[0].parts if p.source_id == mirrored_part.source_id
    )
    assert patched_part.mirrored is True

    # roof.py 展開で eaves の mirrored 部品が脱落せずコンパイルされる
    roof_parts = norm.buildings[0].roof.parts if norm.buildings[0].roof is not None else ()
    assert len(roof_parts) == 2
    assert {p.mirrored for p in roof_parts} == {False, True}
    roof_vol = BlockVolume()
    roof_locked: set[Vec3] = set()
    compile_roof_parts(roof_vol, norm.buildings[0], locked_stairs_out=roof_locked)
    assert len(roof_locked) > 0

    # 3. 4 方位 × 鏡映での二重反転ゼロ厳密検証（窓 + 非対称柱頭 + 非対称複合軒）:
    #    op="mirror"(axis="u") で展開された左右ペアが、建物中心面に関して位置も BlockState 向きも厳密鏡像であること
    for host in _CARDINALS:
        size = [15, 15]
        roof_axis = "x" if host in ("north", "south") else "z"
        ir_sym: dict[str, Any] = {
            "irVersion": AUTHORING_IR_VERSION,
            "style": "medieval_cottage",
            "buildings": [
                {
                    "id": "b1",
                    "size": size,
                    "facing": "south",
                    "stories": [
                        {
                            "id": "s1",
                            "height": 5,
                            "parts": [],
                            "ops": [
                                {
                                    "op": "mirror",
                                    "axis": "u",
                                    "at": "center",
                                    "target": {
                                        "id": "tri_w",
                                        "host": host,
                                        "type": "opening.tri_depth_window",
                                        "u": 2,
                                        "v": 1,
                                        "size": [3, 3],
                                    },
                                },
                                {
                                    "op": "mirror",
                                    "axis": "u",
                                    "at": "center",
                                    "target": {
                                        "id": "asym_cap",
                                        "host": host,
                                        "type": "joint.curved_column_capital",
                                        "u": 0,
                                        "v": 2,
                                        "size": [1, 2],
                                    },
                                },
                            ],
                        }
                    ],
                    "roof": {
                        "type": "gable",
                        "axis": roof_axis,
                        "overhang": 1,
                        "backing": True,
                        "ops": [
                            {
                                "op": "mirror",
                                "axis": "u",
                                "at": "center",
                                "target": {
                                    "id": "asym_cornice",
                                    "host": host,
                                    "type": "eave.compound_cornice",
                                    "u": 1,
                                    "size": [5, 1],
                                    # 幅 5 × 周期 3 は du=0,3,4（持ち送り）および du=0,3（垂木）が左右非対称
                                    "props": {"corbelStep": 3, "rafterStep": 3, "rafterTails": True},
                                },
                            }
                        ],
                    },
                }
            ],
        }
        res = compile_authoring_ir(ir_sym)
        vol = res.volume
        mirror_axis = "x" if host in ("north", "south") else "z"
        center_coord = (size[0] - 1) // 2  # 7 (15 の中心整数)
        tf = Transform.mirror(mirror_axis, center_coord)

        # 三段階窓・多段曲線柱頭・非対称複合軒のすべてで厳密鏡像一致を検証
        all_parts = (
            *res.normalized_ir.buildings[0].stories[0].parts,
            *(res.normalized_ir.buildings[0].roof.parts if res.normalized_ir.buildings[0].roof else ()),
        )
        for ptype in ("opening.tri_depth_window", "joint.curved_column_capital", "eave.compound_cornice"):
            pair = [p for p in all_parts if p.part_type == ptype]
            orig_p = next(p for p in pair if not p.mirrored)
            mir_p = next(p for p in pair if p.mirrored)
            assert orig_p.host == host and mir_p.host == host
            orig_cells = {pos: st for pos, st in vol if vol.source_id_at(pos) == orig_p.source_id}
            mir_cells = {pos: st for pos, st in vol if vol.source_id_at(pos) == mir_p.source_id}
            assert len(orig_cells) == len(mir_cells) and len(orig_cells) > 0
            for pos, st in orig_cells.items():
                mpos = tf.apply(pos)
                expected_st = tf.apply_state(st)
                assert mpos in mir_cells, f"host={host}, {ptype}: 鏡像座標 {mpos} が欠落"
                assert mir_cells[mpos] == expected_st, (
                    f"host={host}, {ptype}: {pos}->{mpos} の BlockState が厳密鏡像ではありません: "
                    f"got={mir_cells[mpos]} != expected={expected_st}"
                )


# ---------------------------------------------------------------------------
# 4. Track A-2: 6 建築テーマ × 5 密度アンカー + 明示 props / defs 優先保持
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("theme", _ALL_THEMES)
def test_track_a2_six_themes_five_densities_promotion_and_monotonic(theme: str) -> None:
    """6 建築テーマ × 5 密度アンカーで自動昇格・単調非減少 (0 < 0.45 < 1.0)・Stage 4 エラー 0 を検証。"""
    engine = VerificationEngine()
    results = {}
    for d in _DENSITY_ANCHORS:
        ir = _build_theme_ir(theme, density=d)
        compiled = compile_authoring_ir(ir)
        results[d] = compiled
        report = engine.verify(
            compiled.volume,
            build_id=f"track_a2_{theme}_d{int(d * 100)}",
            revision=1,
            ground_y=0,
            clearances=[(c.owner_id, c.kind, c.bounds) for c in compiled.clearances],
            normalized_ir=compiled.normalized_ir,
            stage="props_weathering",
            structural_source_ids=compiled.structural_source_ids,
            entry_anchor=compiled.entry_anchor,
            traversal_targets=compiled.traversal_targets,
        )
        errors = [v for v in report.violations if v.severity == "error"]
        assert errors == [], f"theme={theme}, d={d} で検証エラー: {errors}"

    vol_d0 = results[0.0].volume
    d0_decor = [p for p, _ in vol_d0 if (sid := vol_d0.source_id_at(p)) and ".decor." in sid]
    assert d0_decor == []

    counts = [_count_decor_cells(results[d].volume, vol_d0) for d in _DENSITY_ANCHORS]
    assert counts[0] == 0
    for i in range(len(counts) - 1):
        assert counts[i] <= counts[i + 1], f"theme={theme}: 密度単調非減少違反 {counts}"
    assert counts[0] < counts[2] < counts[4], f"theme={theme}: 0 < 0.45 < 1.0 違反 {counts}"

    # 高密度帯 (d=0.80, 1.00) で標準窓 (win_n) が三段階奥行き窓枠へ自動昇格し、ロック階段が配線されていること
    vol_d80 = results[0.8].volume
    frame_n = make_wall_frame("north", (0, 0), (11, 7), 1)
    recessed_glass = frame_n.to_world(3, 2, -1)
    assert _is_glazing(vol_d80.get(recessed_glass)), (
        f"theme={theme}: d=0.80 で win_n が w=-1 後退窓へ自動昇格していません"
    )
    assert len(results[0.8].locked_stair_positions) > 0
    # 自動複合軒の連続コーニス（全直線列に分断なく階段配置）＋周期持ち送り（ロック階段）を厳密検証
    beam_y = results[0.8].normalized_ir.buildings[0].roof.base_y - 1  # type: ignore[union-attr]
    cornice_stairs = [
        p
        for p, st in vol_d80
        if vol_d80.source_id_at(p) == "b1.decor.rafter_tails"
        and p.y == beam_y
        and st.id.endswith("_stairs")
    ]
    corbel_stairs = [
        p
        for p, st in vol_d80
        if vol_d80.source_id_at(p) == "b1.decor.compound_cornice"
        and p.y == beam_y - 1
        and st.id.endswith("_stairs")
    ]
    assert len(cornice_stairs) >= 9, f"theme={theme}: 連続コーニスが分断されています ({len(cornice_stairs)})"
    assert len(corbel_stairs) >= 2, f"theme={theme}: 周期持ち送りが配置されていません"
    assert set(corbel_stairs).issubset(results[0.8].locked_stair_positions)


def test_track_a2_auto_compound_cornice_all_three_layers_and_per_rafter_support() -> None:
    """自動複合軒の三層（連続コーニス・周期持ち送り・垂木）構成と各垂木の個別上部支持判定を検証する。"""
    # 1. overhang=2 の和風建築で自動複合軒の三層すべてが所定位置に生成されること
    ir_overhang2: dict[str, Any] = {
        "irVersion": AUTHORING_IR_VERSION,
        "style": "japanese_hall",
        "decorationDensity": 0.80,
        "buildings": [
            {
                "id": "b1",
                "size": [11, 7],
                "facing": "south",
                "stories": [
                    {
                        "id": "s1",
                        "height": 5,
                        "parts": [
                            {"id": "door", "host": "south", "type": "opening.framed_door", "u": 5, "v": 0},
                        ],
                    }
                ],
                "roof": {"type": "gable", "axis": "x", "overhang": 2, "backing": True},
            }
        ],
    }
    res = compile_authoring_ir(ir_overhang2)
    vol = res.volume
    beam_y = res.normalized_ir.buildings[0].roof.base_y - 1  # type: ignore[union-attr]
    # 北軒 (z=-1 がコーニス、z=-2 が垂木先、y=beam_y-1 & z=-1 が持ち送り)
    # 連続コーニス: x=1..9 の全 9 列が分断なく逆さ階段
    north_cornice = [Vec3(x, beam_y, -1) for x in range(1, 10)]
    for pos in north_cornice:
        st = vol.get(pos)
        assert st is not None and st.id.endswith("_stairs") and st.get("half") == "top"
    # 周期持ち送り: y=beam_y-1, z=-1 にロック済み逆さ階段
    north_corbels = [
        Vec3(x, beam_y - 1, -1)
        for x in range(1, 10)
        if (st := vol.get(Vec3(x, beam_y - 1, -1))) is not None
        and vol.source_id_at(Vec3(x, beam_y - 1, -1)) == "b1.decor.compound_cornice"
        and st.id.endswith("_stairs")
    ]
    assert len(north_corbels) >= 3
    assert set(north_corbels).issubset(res.locked_stair_positions)
    # 垂木列: y=beam_y, z=-2 にトップハーフスラブ
    north_rafters = [
        Vec3(x, beam_y, -2)
        for x in range(1, 10)
        if (st := vol.get(Vec3(x, beam_y, -2))) is not None
        and st.id.endswith("_slab")
        and st.get("type") == "top"
    ]
    assert len(north_rafters) >= 4

    # 2. 各垂木位置ごとの個別上部支持判定（du=0 のみ直上に屋根あり、du=2 には無し -> du=0 のみ垂木配置）
    wall_vol = BlockVolume()
    frame = make_wall_frame("south", (0, 0), (7, 7), 4)
    for u in range(7):
        wall_vol.set(frame.to_world(u, 0, 0), BlockState.of("minecraft:oak_planks"), source_id="wall")
        wall_vol.set(frame.to_world(u, -1, 0), BlockState.of("minecraft:oak_planks"), source_id="wall")
    # du=0 の直上 (w=+2, dv=+1) のみ屋根ブロックを配置し、du=2, du=4 は空のままにする
    wall_vol.set(frame.to_world(1, 1, 2), BlockState.of("minecraft:spruce_stairs"), source_id="roof.test")
    cornice_part = NormalizedPart(
        source_id="test.cornice",
        host="south",
        part_type="eave.compound_cornice",
        u=1,
        v=0,
        w=0,
        size=(5, 1),
        roles={"corbel_stairs": "minecraft:oak_stairs", "rafter_slab": "minecraft:spruce_slab"},
        props={"rafterTails": True, "rafterStep": 2, "requireRoofSupport": True},
        structural=False,
        stage="openings_trims",
    )
    compile_part(wall_vol, cornice_part, frame, (7, 1), load_parts_catalog())
    assert wall_vol.get(frame.to_world(1, 0, 2)) is not None, "直上屋根ありの垂木が配置されていません"
    assert wall_vol.get(frame.to_world(3, 0, 2)) is None, "直上屋根なしの垂木が誤配置されました"
    assert wall_vol.get(frame.to_world(5, 0, 2)) is None, "直上屋根なしの垂木が誤配置されました"


def test_regressions_chimney_patch_anonymous_instance_and_eaves_bounds() -> None:
    """監査指摘 1〜3 の回帰テスト（煙突付きコンパイル、匿名 instance の patch_part 移動保持、eaves 幅超過防止）。"""
    # 回帰 1: 煙突付き建物を compile_authoring_ir でエラー 0 コンパイル（_WriteTrackingVolume.__iter__ 検証）
    ir_chimney: dict[str, Any] = {
        "irVersion": AUTHORING_IR_VERSION,
        "style": "medieval_cottage",
        "buildings": [
            {
                "id": "b1",
                "size": [11, 9],
                "facing": "south",
                "stories": [
                    {
                        "id": "s1",
                        "height": 5,
                        "parts": [
                            {"id": "door", "host": "south", "type": "opening.framed_door", "u": 5, "v": 0},
                            {"id": "tri", "host": "north", "type": "opening.tri_depth_window", "u": 4, "v": 1, "size": [3, 3]},
                        ],
                    }
                ],
                "roof": {"type": "gable", "axis": "x", "overhang": 1, "backing": True},
                "chimneys": [{"id": "c1", "face": "east", "u": 4, "width": 1, "topOffset": 2}],
            }
        ],
    }
    compiled_ch = compile_authoring_ir(ir_chimney)
    assert any(
        (sid := compiled_ch.volume.source_id_at(p)) is not None and "chimney" in sid
        for p, _ in compiled_ch.volume
    )

    # 回帰 2: 匿名 instance を patch_part で座標移動しても explicit_instance が維持され昇格抑止、
    #         一方 mirror 配下の非 instance 窓は誤抑止されず自動昇格すること
    ir_anon: dict[str, Any] = {
        "irVersion": AUTHORING_IR_VERSION,
        "style": "medieval_cottage",
        "decorationDensity": 1.00,
        "defs": {
            "tpl_win": {"type": "opening.shuttered_window", "size": [3, 3]},
        },
        "buildings": [
            {
                "id": "b1",
                "size": [15, 9],
                "facing": "south",
                "stories": [
                    {
                        "id": "s1",
                        "height": 5,
                        "parts": [
                            {"id": "door", "host": "south", "type": "opening.framed_door", "u": 7, "v": 0},
                        ],
                        "ops": [
                            # 匿名 instance（id/sourceId なし）
                            {"op": "instance", "ref": "tpl_win", "host": "north", "u": 2, "v": 1},
                            # 変換配下の非 instance 窓（mirror 展開）-> 誤抑止されず自動昇格する
                            {
                                "op": "mirror",
                                "axis": "u",
                                "at": "center",
                                "target": {
                                    "id": "mir_win",
                                    "host": "north",
                                    "type": "opening.shuttered_window",
                                    "u": 10,
                                    "v": 1,
                                    "size": [3, 3],
                                },
                            },
                        ],
                    }
                ],
                "roof": {"type": "gable", "axis": "x", "overhang": 1, "backing": True},
            }
        ],
    }
    norm_anon = normalize_authoring_ir(ir_anon)
    s1_parts = norm_anon.buildings[0].stories[0].parts
    anon_part = next(p for p in s1_parts if p.explicit_instance)
    mir_parts = [p for p in s1_parts if "mir_win" in p.source_id]
    assert len(mir_parts) == 2
    assert all(not p.explicit_instance for p in mir_parts)
    # to_dict / from_dict 往復でも explicitInstance が保持される
    restored_anon = NormalizedIR.from_dict(norm_anon.to_dict())
    assert next(p for p in restored_anon.buildings[0].stories[0].parts if p.source_id == anon_part.source_id).explicit_instance is True
    # patch_part で匿名 instance を u=2 -> u=6 へ移動しても明示扱い（昇格抑止）が維持される
    moved_ir = patch_part(restored_anon, anon_part.source_id, {"u": 6})
    moved_part = next(p for p in moved_ir.buildings[0].stories[0].parts if p.source_id == anon_part.source_id)
    assert moved_part.explicit_instance is True and moved_part.u == 6
    # u=2 側が mirror 展開と衝突しないよう右側の非 instance 窓のみ残してコンパイル検証
    # (u=10 は mir_win@mir[0], u=2 は mir_win@mir[1], u=6 が移動済み匿名 instance)
    res_moved = compile_authoring_ir(moved_ir)
    frame_n = make_wall_frame("north", (0, 0), (15, 9), 1)
    # 移動済み匿名 instance (u=6..8, 中心 u=7): w=0 ガラスのまま（昇格抑止）
    assert _is_glazing(res_moved.volume.get(frame_n.to_world(7, 2, 0)))
    assert is_air_state(res_moved.volume.get(frame_n.to_world(7, 2, -1)))
    # 変換配下の非 instance 窓 (u=10..12, 中心 u=11): w=-1 へ自動昇格
    assert _is_glazing(res_moved.volume.get(frame_n.to_world(11, 2, -1)))
    assert is_air_state(res_moved.volume.get(frame_n.to_world(11, 2, 0)))

    # 回帰 3: 幅 11 壁・host="eaves"・size=[5, 1]・u 省略で壁端 (x in 0..10) からはみ出さない
    ir_eave_bounds: dict[str, Any] = {
        "irVersion": AUTHORING_IR_VERSION,
        "style": "medieval_cottage",
        "buildings": [
            {
                "id": "b1",
                "size": [11, 7],
                "facing": "south",
                "stories": [
                    {"id": "s1", "height": 5, "parts": []},
                ],
                "roof": {
                    "type": "gable",
                    "axis": "x",
                    "overhang": 1,
                    "backing": True,
                    "parts": [
                        {"id": "eave5", "host": "eaves", "type": "eave.compound_cornice", "size": [5, 1]},
                    ],
                },
            }
        ],
    }
    res_eb = compile_authoring_ir(ir_eave_bounds)
    eave_cells = [p for p, _ in res_eb.volume if res_eb.volume.source_id_at(p) == "b1.roof.eave5"]
    assert len(eave_cells) > 0
    assert all(0 <= p.x <= 10 for p in eave_cells), (
        f"幅 11 壁の複合軒が壁端からはみ出しました: xs={sorted({p.x for p in eave_cells})}"
    )


def test_track_a2_preserves_explicit_props_and_defs_instance_priority() -> None:
    """明示 props 指定および明示 defs/instance 指定の標準窓は d=1.00 でも上書き昇格されないこと。"""
    ir: dict[str, Any] = {
        "irVersion": AUTHORING_IR_VERSION,
        "style": "medieval_cottage",
        "decorationDensity": 1.00,
        "defs": {
            "plain_win": {
                "type": "opening.shuttered_window",
                "size": [3, 3],
            }
        },
        "buildings": [
            {
                "id": "b1",
                "size": [15, 9],
                "facing": "south",
                "stories": [
                    {
                        "id": "s1",
                        "height": 5,
                        "parts": [
                            {"id": "door", "host": "south", "type": "opening.framed_door", "u": 7, "v": 0},
                            # 明示 props 指定あり -> 自動昇格しない
                            {
                                "id": "win_explicit_props",
                                "host": "north",
                                "type": "opening.shuttered_window",
                                "u": 2,
                                "v": 1,
                                "size": [3, 3],
                                "props": {"mullion": False},
                            },
                            # 省略標準窓 -> 自動昇格する
                            {
                                "id": "win_auto",
                                "host": "north",
                                "type": "opening.shuttered_window",
                                "u": 10,
                                "v": 1,
                                "size": [3, 3],
                            },
                        ],
                        "ops": [
                            # 明示 defs/instance -> 自動昇格しない
                            {
                                "op": "instance",
                                "ref": "plain_win",
                                "id": "win_from_def",
                                "host": "north",
                                "u": 6,
                                "v": 1,
                            }
                        ],
                    }
                ],
                "roof": {"type": "gable", "axis": "x", "overhang": 1, "backing": True},
            }
        ],
    }
    compiled = compile_authoring_ir(ir)
    vol = compiled.volume
    frame_n = make_wall_frame("north", (0, 0), (15, 9), 1)

    # 明示 props 窓 (u=2..4, 中心 u=3): w=0 にガラスが残り、w=-1 へ後退しない
    assert _is_glazing(vol.get(frame_n.to_world(3, 2, 0)))
    assert is_air_state(vol.get(frame_n.to_world(3, 2, -1)))

    # 明示 defs/instance 窓 (u=6..8, 中心 u=7): w=0 にガラスが残り、w=-1 へ後退しない
    assert _is_glazing(vol.get(frame_n.to_world(7, 2, 0)))
    assert is_air_state(vol.get(frame_n.to_world(7, 2, -1)))

    # 省略標準窓 (u=10..12, 中心 u=11): w=-1 へ自動昇格し、w=0 は彫込み空気になる
    assert _is_glazing(vol.get(frame_n.to_world(11, 2, -1)))
    assert is_air_state(vol.get(frame_n.to_world(11, 2, 0)))


# ---------------------------------------------------------------------------
# 5. 陰性フィクスチャ（検証空振り防止・ロック配線必然性の証明）
# ---------------------------------------------------------------------------


def test_negative_unlocked_auto_state_linker_deforms_sculpted_stairs() -> None:
    """陰性(1): locked_positions を渡さずに AutoStateLinker を適用すると彫刻階段が変形すること。"""
    vol = BlockVolume()
    frame = make_wall_frame("south", (0, 0), (9, 9), 1)
    for u in range(9):
        for v in range(5):
            vol.set(frame.to_world(u, v, 0), BlockState.of("minecraft:stone_bricks"), source_id="wall")

    part = NormalizedPart(
        source_id="neg.tri_win",
        host="south",
        part_type="opening.tri_depth_window",
        u=3,
        v=1,
        w=0,
        size=(3, 3),
        roles={
            "wall": "minecraft:stone_bricks",
            "trim_stairs": "minecraft:stone_brick_stairs",
            "glazing": "minecraft:glass_pane",
        },
        props={},
        structural=False,
        stage="openings_trims",
    )
    locked: set[Vec3] = set()
    compile_part(vol, part, frame, (9, 5), load_parts_catalog(), locked_stairs_out=locked)
    assert len(locked) > 0

    before = {
        p: (vol.get(p).get("facing"), vol.get(p).get("half"), vol.get(p).get("shape"))
        for p in locked
        if vol.get(p) is not None
    }
    # locked_positions を渡さずに適用 -> マイター階段の outer_left / outer_right が straight 等へ変形する
    AutoStateLinker(runtime_shapes=_PHYSICAL_SHAPES).apply(vol, locked_positions=None)
    deformed = [
        p
        for p, exp in before.items()
        if (cur := vol.get(p)) is None or (cur.get("facing"), cur.get("half"), cur.get("shape")) != exp
    ]
    assert len(deformed) > 0, "locked_positions 未指定でも彫刻階段が変形せず、ロック配線の必然性を検証できません"


def test_negative_eave_intrusion_into_window_daylight_clearance_detected() -> None:
    """陰性(2): 軒ブロックが窓採光クリアランスへ侵入した場合に CLEARANCE_INTRUSION を確実に検出すること。"""
    ir: dict[str, Any] = {
        "irVersion": AUTHORING_IR_VERSION,
        "style": "medieval_cottage",
        "buildings": [
            {
                "id": "b1",
                "size": [11, 9],
                "facing": "south",
                "stories": [
                    {
                        "id": "s1",
                        "height": 5,
                        "parts": [
                            {"id": "door", "host": "south", "type": "opening.framed_door", "u": 5, "v": 0},
                            {
                                "id": "tri_win",
                                "host": "north",
                                "type": "opening.tri_depth_window",
                                "u": 4,
                                "v": 1,
                                "size": [3, 3],
                            },
                        ],
                    }
                ],
                "roof": {"type": "gable", "axis": "x", "overhang": 1, "backing": True},
            }
        ],
    }
    compiled = compile_authoring_ir(ir)
    vol = compiled.volume
    # 意図的に軒持ち送りブロックを窓の daylight クリアランス座標 (u=5, v=2, w=+1) へ侵入させる
    frame_n = make_wall_frame("north", (0, 0), (11, 9), 1)
    intrude_pos = frame_n.to_world(5, 2, 1)
    vol.set(
        intrude_pos,
        BlockState.of("minecraft:spruce_stairs", facing="south", half="top", shape="straight"),
        source_id="b1.roof.intruding_eave",
    )
    engine = VerificationEngine()
    report = engine.verify(
        vol,
        build_id="neg_eave_clearance",
        revision=1,
        ground_y=0,
        clearances=[(c.owner_id, c.kind, c.bounds) for c in compiled.clearances],
        normalized_ir=compiled.normalized_ir,
        stage="props_weathering",
    )
    assert any(v.code == "CLEARANCE_INTRUSION" for v in report.violations), (
        "軒の採光クリアランス侵入で CLEARANCE_INTRUSION が検出されませんでした"
    )


def test_negative_tri_depth_window_missing_backing_detected() -> None:
    """陰性(3): w=-1 後退窓の気密裏打ちを欠損させた場合に ENVELOPE_GAP または室内気密漏洩を検出すること。"""
    ir: dict[str, Any] = {
        "irVersion": AUTHORING_IR_VERSION,
        "style": "medieval_cottage",
        "buildings": [
            {
                "id": "b1",
                "size": [11, 9],
                "facing": "south",
                "stories": [
                    {
                        "id": "s1",
                        "height": 5,
                        "parts": [
                            {
                                "id": "tri_win",
                                "host": "north",
                                "type": "opening.tri_depth_window",
                                "u": 4,
                                "v": 1,
                                "size": [3, 3],
                            },
                        ],
                    }
                ],
                "roof": {"type": "gable", "axis": "x", "overhang": 1, "backing": True},
            }
        ],
    }
    compiled = compile_authoring_ir(ir)
    vol = compiled.volume
    frame_n = make_wall_frame("north", (0, 0), (11, 9), 1)
    glass_pos = frame_n.to_world(5, 2, -1)

    # 欠損前は気密成立（天井キャップ付き）
    sealed = BlockVolume()
    for pos, st in vol:
        sealed.set(pos, st, vol.attributes(pos), source_id=vol.source_id_at(pos))
    cap = BlockState.of("minecraft:stone_bricks")
    for x in range(1, 10):
        for z in range(1, 8):
            sealed.set(Vec3(x, 5, z), cap, source_id="test.cap")
    assert not _has_interior_leak(sealed, Vec3(5, 2, 4), sealed_glazing_positions=(glass_pos,))

    # w=-1 窓台裏打ちセル (u=5, v=1, w=-1) を意図的に空気へ欠損させる -> w=0 階段経由で気密破綻
    missing_backing_pos = frame_n.to_world(5, 1, -1)
    assert _is_full_opaque(sealed.get(missing_backing_pos))
    sealed.set(missing_backing_pos, _AIR, source_id="test.removed_backing")

    leaked = _has_interior_leak(sealed, Vec3(5, 2, 4), sealed_glazing_positions=(glass_pos,))
    engine = VerificationEngine()
    report = engine.verify(
        sealed,
        build_id="neg_missing_backing",
        revision=1,
        ground_y=0,
        normalized_ir=compiled.normalized_ir,
        stage="props_weathering",
    )
    has_gap = any(v.code == "ENVELOPE_GAP" for v in report.violations)
    assert leaked or has_gap, "w=-1 裏打ち欠損で室内気密漏洩も ENVELOPE_GAP も検出されませんでした"
