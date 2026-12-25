"""Wave 2 / Track 2 (A2〜A5) 単体建築部品・プリミティブ・部品カタログ引き上げ検証テスト。"""

from __future__ import annotations

from pathlib import Path

import pytest

from worldforge.ir.normalizer import make_horizontal_frame, make_wall_frame
from worldforge.ir.parts import compile_part
from worldforge.ir.primitives import (
    expand_large_building_part,
    generate_arch,
    generate_spiral_stairs,
    generate_stairs,
)
from worldforge.ir.schema import NormalizedPart, load_parts_catalog
from worldforge.model.block import BlockState
from worldforge.model.vec import Vec3
from worldforge.storage.volume import BlockVolume
from worldforge.verify.engine import VerificationEngine

REPO_ROOT = Path(__file__).resolve().parents[2]
LARGE_CATALOG = REPO_ROOT / "data" / "parts" / "large_building.json"
COMPOUND_CATALOG = REPO_ROOT / "data" / "parts" / "compound_roof_parts.json"


def _make_part(
    part_type: str,
    *,
    host: str = "south",
    u: int = 2,
    v: int = 0,
    w: int = 0,
    size: tuple[int, int] | None = None,
    roles: dict[str, str] | None = None,
    props: dict[str, object] | None = None,
    source_id: str = "test.part",
) -> NormalizedPart:
    return NormalizedPart(
        source_id=source_id,
        host=host,
        part_type=part_type,
        u=u,
        v=v,
        w=w,
        size=size,
        roles=dict(roles or {}),
        props=dict(props or {}),
        structural=False,
        stage="openings_trims",
    )


# ---------------------------------------------------------------------------
# A2: framed_door / portico_entry
# ---------------------------------------------------------------------------


def test_framed_door_narrow_adds_hood_and_wide_adds_frame_and_corbels() -> None:
    """A2: framed_door の幅1は突出小庇を追加しつつクリアランス維持、幅3は額縁柱・3連庇・幅広ステップを展開する。"""
    catalog = load_parts_catalog()
    roles = dict(catalog["styles"]["medieval_cottage"]["roles"])
    frame = make_wall_frame("south", (0, 0), (9, 7), 1)

    # 幅 1: door_exterior (4, 1..2, 7) は空きのまま、(4, 3, 7) に突出小庇
    vol1 = BlockVolume()
    p1 = _make_part("opening.framed_door", u=4, v=0, size=(1, 3), roles=roles, source_id="door.narrow")
    clearances1, notices1 = compile_part(vol1, p1, frame, (9, 4), catalog)
    assert notices1 == []
    assert vol1.get(Vec3(4, 1, 6)).id == "minecraft:oak_door"  # type: ignore[union-attr]
    assert vol1.get(Vec3(4, 2, 6)).id == "minecraft:oak_door"  # type: ignore[union-attr]
    assert vol1.get(Vec3(4, 3, 6)).id == "minecraft:oak_stairs"  # type: ignore[union-attr]
    assert vol1.get(Vec3(4, 0, 7)).id == "minecraft:stone_brick_slab"  # type: ignore[union-attr]
    assert vol1.get(Vec3(4, 3, 7)) is not None  # 突出小庇
    assert vol1.get(Vec3(4, 1, 7)) is None  # door_exterior クリアランス保護
    assert vol1.get(Vec3(4, 2, 7)) is None
    assert {c.kind for c in clearances1} == {"door_exterior", "door_interior"}

    # 幅 3: 中央扉 (u=4) + 左右額縁柱 (u=3, 5) + 3連庇 (u=3..5, y=3, z=7) + 幅広ステップ
    vol3 = BlockVolume()
    p3 = _make_part("opening.framed_door", u=3, v=0, size=(3, 3), roles=roles, source_id="door.wide")
    clearances3, _ = compile_part(vol3, p3, frame, (9, 4), catalog)
    assert vol3.get(Vec3(4, 1, 6)).id == "minecraft:oak_door"  # type: ignore[union-attr]
    assert vol3.get(Vec3(3, 1, 6)).id == "minecraft:oak_log"  # type: ignore[union-attr]
    assert vol3.get(Vec3(5, 1, 6)).id == "minecraft:oak_log"  # type: ignore[union-attr]
    for x in (3, 4, 5):
        assert vol3.get(Vec3(x, 0, 7)).id == "minecraft:stone_brick_slab"  # type: ignore[union-attr]
        assert vol3.get(Vec3(x, 3, 7)) is not None
    assert vol3.get(Vec3(4, 1, 7)) is None
    assert vol3.get(Vec3(4, 2, 7)) is None
    ext_c = next(c for c in clearances3 if c.kind == "door_exterior")
    assert ext_c.bounds.min == Vec3(4, 1, 7) and ext_c.bounds.max == Vec3(4, 2, 7)


@pytest.mark.parametrize("style_name,expected_post_suffix", [
    ("stone_keep", "_wall"),
    ("japanese_hall", "_fence"),
])
def test_portico_entry_depth2_slender_posts_open_sides_and_grounded(
    style_name: str,
    expected_post_suffix: str,
) -> None:
    """A2: portico_entry が w0+1 の太い柱を廃止し、w0+2 前縁細身柱・接地床・切妻庇・ランタンを構成する。"""
    catalog = load_parts_catalog(LARGE_CATALOG)
    roles = dict(catalog["styles"][style_name]["roles"])
    frame = make_wall_frame("south", (0, 0), (9, 7), 1)
    vol = BlockVolume()
    # 背面壁 (z=6) と基礎 (y=0) を敷設
    for x in range(0, 9):
        vol.set(Vec3(x, 0, 6), BlockState.of("minecraft:stone_bricks"), source_id="wall.base")
        for y in range(1, 6):
            vol.set(Vec3(x, y, 6), BlockState.of("minecraft:stone_bricks"), source_id="wall.body")

    part = _make_part("opening.portico_entry", u=3, v=0, size=(3, 4), roles=roles, source_id="portico.1")
    clearances = expand_large_building_part(vol, part, frame, (3, 4), u0=3, v0=0, w0=0)
    assert len(clearances) == 1 and clearances[0].kind == "portico_passage"

    # w0+1 (z=7) 側面および中央通路 (x=4) に太い柱がないこと（視認性・通行確保）
    for x in (3, 4, 5):
        assert vol.get(Vec3(x, 1, 7)) is None
        assert vol.get(Vec3(x, 2, 7)) is None
    # 中央前縁通路 (x=4, y=1..2, z=8) も開放
    assert vol.get(Vec3(4, 1, 8)) is None
    assert vol.get(Vec3(4, 2, 8)) is None

    # 前縁 w0+2 (z=8) 両端 x=3, 5 に礎石 -> 細身柱 -> 逆さ階段柱頭
    for x in (3, 5):
        assert vol.get(Vec3(x, 0, 7)) is not None  # ポーチ石床
        assert vol.get(Vec3(x, 0, 8)) is not None
        assert vol.get(Vec3(x, 1, 8)) is not None  # 礎石
        post = vol.get(Vec3(x, 2, 8))
        assert post is not None and post.id.endswith(expected_post_suffix)
        cap = vol.get(Vec3(x, 4, 8))
        assert cap is not None and cap.id.endswith("_stairs") and cap.get("half") == "top"

    # height=4 時は天井裏 (4, 4, 7) に吊りランタン
    lantern = vol.get(Vec3(4, 4, 7))
    assert lantern is not None and lantern.id == "minecraft:lantern" and lantern.get("hanging") == "true"

    report = VerificationEngine().verify(vol, build_id=f"portico_{style_name}", revision=1, ground_y=0)
    codes = {v.code for v in report.violations}
    assert "EDGE_OR_POINT_ONLY_CONTACT" not in codes
    assert "UNGROUNDED_COMPONENT" not in codes


# ---------------------------------------------------------------------------
# A3: column_capital / column_base / beam_corbel / knee_brace / rafter_tails / bargeboard / ridge_finial / hip_corner_trim
# ---------------------------------------------------------------------------


def test_column_capital_and_base_adapt_to_freestanding_corner_and_midwall() -> None:
    """A3: column_capital / column_base が独立柱4面対称・角柱2面+コーナー・壁中間柱1面へ既存壁を削らず展開する。"""
    catalog = load_parts_catalog()
    roles = dict(catalog["styles"]["medieval_cottage"]["roles"])
    frame = make_wall_frame("south", (0, 0), (9, 7), 1)

    # 1. 独立柱 (4, 3, 6): 周囲4方向＋4角すべてに展開
    vol_free = BlockVolume()
    vol_free.set(Vec3(4, 3, 6), BlockState.of("minecraft:oak_log", axis="y"), source_id="pillar")
    p_cap = _make_part("joint.column_capital", u=4, v=2, size=(1, 1), roles=roles, source_id="cap.free")
    compile_part(vol_free, p_cap, frame, (9, 4), catalog)
    for dx in (-1, 0, 1):
        for dz in (-1, 0, 1):
            if dx == 0 and dz == 0:
                continue
            st = vol_free.get(Vec3(4 + dx, 3, 6 + dz))
            assert st is not None and st.get("half") == "top"

    # 独立柱の column_base も 4 面対称（4辺が下付き階段・4角が下付きスラブ）
    vol_base = BlockVolume()
    vol_base.set(Vec3(4, 1, 6), BlockState.of("minecraft:stone_bricks"), source_id="pillar")
    p_base = _make_part("joint.column_base", u=4, v=0, size=(1, 1), roles=roles, source_id="base.free")
    expand_large_building_part(vol_base, p_base, frame, (1, 1), u0=4, v0=0, w0=0)
    for dx, dz in ((0, 1), (0, -1), (-1, 0), (1, 0)):
        st = vol_base.get(Vec3(4 + dx, 1, 6 + dz))
        assert st is not None and st.id.endswith("_stairs") and st.get("half") == "bottom"
    for dx, dz in ((-1, 1), (1, 1), (-1, -1), (1, -1)):
        st = vol_base.get(Vec3(4 + dx, 1, 6 + dz))
        assert st is not None and st.id.endswith("_slab") and st.get("type") == "bottom"

    # 2. 角柱 (0, 3, 6): 東 (1,3,6) と北 (0,3,5) に既存壁あり -> 壁を削らず南 (0,3,7)・西 (-1,3,6)・南西角 (-1,3,7) のみ展開
    vol_corner = BlockVolume()
    vol_corner.set(Vec3(0, 3, 6), BlockState.of("minecraft:oak_log", axis="y"), source_id="pillar")
    vol_corner.set(Vec3(1, 3, 6), BlockState.of("minecraft:oak_planks"), source_id="wall.south")
    vol_corner.set(Vec3(0, 3, 5), BlockState.of("minecraft:oak_planks"), source_id="wall.west")
    p_corner = _make_part("joint.column_capital", u=0, v=2, size=(1, 1), roles=roles, source_id="cap.corner")
    compile_part(vol_corner, p_corner, frame, (9, 4), catalog)
    assert vol_corner.get(Vec3(1, 3, 6)) == BlockState.of("minecraft:oak_planks")
    assert vol_corner.get(Vec3(0, 3, 5)) == BlockState.of("minecraft:oak_planks")
    assert vol_corner.get(Vec3(0, 3, 7)) is not None
    assert vol_corner.get(Vec3(-1, 3, 6)) is not None
    assert vol_corner.get(Vec3(-1, 3, 7)) is not None


def test_beam_corbel_and_knee_brace_are_distinct_structures() -> None:
    """A3: beam_corbel（2段持ち送り）と knee_brace（垂直材＋斜め方杖＋上段受けの三角形方杖）が差別化されること。"""
    catalog = load_parts_catalog(LARGE_CATALOG)
    roles = dict(catalog["styles"]["grand_hall"]["roles"])
    frame = make_wall_frame("south", (0, 0), (9, 7), 1)

    vol_corbel = BlockVolume()
    for y in range(1, 5):
        vol_corbel.set(Vec3(4, y, 6), BlockState.of("minecraft:stone_bricks"), source_id="wall")
    p_corbel = _make_part("joint.beam_corbel", u=4, v=2, size=(1, 1), roles=roles, source_id="corbel.1")
    compile_part(vol_corbel, p_corbel, frame, (9, 4), load_parts_catalog())
    assert vol_corbel.get(Vec3(4, 3, 7)).get("half") == "top"  # type: ignore[union-attr]
    lower = vol_corbel.get(Vec3(4, 2, 7))
    assert lower is not None and lower.id.endswith("_slab") and lower.get("type") == "top"

    vol_brace = BlockVolume()
    for y in range(1, 5):
        vol_brace.set(Vec3(4, y, 6), BlockState.of("minecraft:stone_bricks"), source_id="wall")
    p_brace = _make_part("joint.knee_brace", u=4, v=2, size=(1, 2), roles=roles, source_id="brace.1")
    expand_large_building_part(vol_brace, p_brace, frame, (1, 2), u0=4, v0=2, w0=0)
    post = vol_brace.get(Vec3(4, 2, 7))
    diag = vol_brace.get(Vec3(4, 3, 7))
    top_cap = vol_brace.get(Vec3(4, 4, 7))
    assert post is not None and post.id.endswith("_fence")
    assert diag is not None and diag.id.endswith("_stairs") and diag.get("half") == "top"
    assert top_cap is not None and top_cap.id.endswith("_slab") and top_cap.get("type") == "top"
    assert post.id != lower.id


def test_rafter_tails_and_backed_bargeboard_rhythm_and_drops() -> None:
    """A3: rafter_tails の凹凸リズム（最大張り出し2マス）と backed_bargeboard の端飾りを確認する。"""
    large_cat = load_parts_catalog(LARGE_CATALOG)
    roles = dict(large_cat["styles"]["grand_hall"]["roles"])
    frame = make_wall_frame("south", (0, 0), (9, 7), 1)

    vol_r = BlockVolume()
    p_r = _make_part("eave.rafter_tails", u=1, v=3, size=(4, 1), roles=roles, source_id="rafter.1")
    expand_large_building_part(vol_r, p_r, frame, (4, 1), u0=1, v0=3, w0=0)
    # 偶数オフセット (u=1, 3): w0+1 逆さ階段 + w0+2 スラブ、奇数オフセット (u=2, 4): w0+1 スラブのみ
    for x in (1, 3):
        assert vol_r.get(Vec3(x, 4, 7)).id.endswith("_stairs")  # type: ignore[union-attr]
        assert vol_r.get(Vec3(x, 4, 8)).id.endswith("_slab")  # type: ignore[union-attr]
        assert vol_r.get(Vec3(x, 4, 9)) is None
    for x in (2, 4):
        assert vol_r.get(Vec3(x, 4, 7)).id.endswith("_slab")  # type: ignore[union-attr]
        assert vol_r.get(Vec3(x, 4, 8)) is None

    vol_b = BlockVolume()
    p_b = _make_part("eave.backed_bargeboard", u=1, v=3, size=(5, 1), roles=roles, source_id="barge.1")
    compile_part(vol_b, p_b, frame, (9, 4), load_parts_catalog())
    assert vol_b.get(Vec3(1, 3, 7)) is not None  # 左端飾り
    assert vol_b.get(Vec3(3, 3, 7)) is not None  # 中央飾り
    assert vol_b.get(Vec3(5, 3, 7)) is not None  # 右端飾り
    assert vol_b.get(Vec3(2, 3, 7)) is None


def test_ridge_finial_and_hip_corner_trim_use_dedicated_generators() -> None:
    """A3: compound_roof_parts.json の ridge_finial / hip_corner_trim が専用ジェネレータで展開されること。"""
    catalog = load_parts_catalog(COMPOUND_CATALOG)
    assert catalog["parts"]["trim.ridge_finial"]["generator"] == "ridge_finial"
    assert catalog["parts"]["eave.hip_corner_trim"]["generator"] == "hip_corner_trim"

    roles = dict(catalog["styles"]["compound_cottage"]["roles"])
    frame = make_wall_frame("east", (0, 0), (9, 7), 5)

    # 既存棟頂 (x=8, y=8, z=3) を自動探索して w0+1 (x=9) に鬼瓦ポスト + 頂部フィニアルを配置
    vol_fin = BlockVolume()
    for y in range(5, 9):
        vol_fin.set(Vec3(8, y, 3), BlockState.of("minecraft:oak_planks"), source_id="gable.wall")
    p_fin = _make_part("trim.ridge_finial", host="gable", u=3, v=0, size=(1, 2), roles=roles, source_id="finial.1")
    compile_part(vol_fin, p_fin, frame, (7, 4), catalog)
    assert vol_fin.get(Vec3(9, 8, 3)).id == "minecraft:stone_brick_wall"  # type: ignore[union-attr]
    assert vol_fin.get(Vec3(9, 9, 3)).id == "minecraft:stone_brick_slab"  # type: ignore[union-attr]
    assert vol_fin.get(Vec3(9, 7, 3)).id.endswith("_stairs")  # type: ignore[union-attr]

    # hip_corner_trim: 外角マイター階段 (w0+1) + 反り先端スラブ (w0+2) + 下面持ち送り (v0-1, w0+1)
    vol_hip = BlockVolume()
    frame_s = make_wall_frame("south", (0, 0), (9, 7), 1)
    p_hip = _make_part("eave.hip_corner_trim", host="south", u=0, v=3, size=(1, 1), roles=roles, source_id="hip.1")
    compile_part(vol_hip, p_hip, frame_s, (9, 4), catalog)
    corner_st = vol_hip.get(Vec3(0, 4, 7))
    assert corner_st is not None and corner_st.get("shape") == "outer_right"
    assert vol_hip.get(Vec3(0, 4, 8)).id.endswith("_slab")  # type: ignore[union-attr]
    assert vol_hip.get(Vec3(0, 3, 7)).get("half") == "top"  # type: ignore[union-attr]


# ---------------------------------------------------------------------------
# A4: generate_arch (smooth_intrados) & opening.arch_window (気密両立)
# ---------------------------------------------------------------------------


def test_generate_arch_smooth_intrados_with_keystone_and_impost() -> None:
    """A4: generate_arch の smooth_intrados=True で逆さ階段・要石・起拱受けが面接触配置され、既定 False と両立する。"""
    vol = BlockVolume()
    for x in range(-2, 10):
        vol.set(Vec3(x, 0, 0), BlockState.of("minecraft:stone"), source_id="ground")

    res = generate_arch(
        vol,
        origin=Vec3(0, 1, 0),
        span=7,
        height=5,
        thickness=1,
        arch_type="semicircular",
        normal="south",
        block="minecraft:stone_bricks",
        source_id="arch.smooth",
        spring_height=1,
        smooth_intrados=True,
        keystone_block="minecraft:chiseled_stone_bricks",
        impost_block="minecraft:polished_andesite",
    )
    placed_states = [vol.get(p) for p in res.placed_cells]
    assert any(st is not None and st.id == "minecraft:stone_brick_stairs" and st.get("half") == "top" for st in placed_states)
    assert any(st is not None and st.id == "minecraft:chiseled_stone_bricks" for st in placed_states)
    assert any(st is not None and st.id == "minecraft:polished_andesite" for st in placed_states)

    report = VerificationEngine().verify(vol, build_id="arch_smooth", revision=1, ground_y=0)
    codes = {v.code for v in report.violations}
    assert "EDGE_OR_POINT_ONLY_CONTACT" not in codes
    assert "UNGROUNDED_COMPONENT" not in codes


def test_arch_window_maintains_envelope_airtightness_with_smooth_outer_frame() -> None:
    """A4: opening.arch_window が w0 に気密ガラス面・w0+1 に平滑アーチ枠を展開し ENVELOPE_GAP 0 件になること。"""
    catalog = load_parts_catalog(LARGE_CATALOG)
    roles = dict(catalog["styles"]["grand_hall"]["roles"])

    # 9x7x7 の閉鎖石造ボックスを構築し南面に 5x5 の arch_window を開ける
    vol = BlockVolume()
    for x in range(0, 9):
        for z in range(0, 7):
            vol.set(Vec3(x, 0, z), BlockState.of("minecraft:stone_bricks"), source_id="box.floor")
            vol.set(Vec3(x, 6, z), BlockState.of("minecraft:stone_bricks"), source_id="box.roof")
    for y in range(1, 6):
        for x in range(0, 9):
            vol.set(Vec3(x, y, 0), BlockState.of("minecraft:stone_bricks"), source_id="box.wall")
            vol.set(Vec3(x, y, 6), BlockState.of("minecraft:stone_bricks"), source_id="box.wall")
        for z in range(1, 6):
            vol.set(Vec3(0, y, z), BlockState.of("minecraft:stone_bricks"), source_id="box.wall")
            vol.set(Vec3(8, y, z), BlockState.of("minecraft:stone_bricks"), source_id="box.wall")

    frame = make_wall_frame("south", (0, 0), (9, 7), 1)
    part = _make_part("opening.arch_window", u=2, v=1, size=(5, 4), roles=roles, source_id="win.arch")
    expand_large_building_part(vol, part, frame, (5, 4), u0=2, v0=1, w0=0)

    # w0 (z=6) にガラス板、w0+1 (z=7) に平滑アーチ枠と突出窓台
    assert vol.get(Vec3(4, 2, 6)).id == "minecraft:glass_pane"  # type: ignore[union-attr]
    assert any(
        vol.get(Vec3(x, y, 7)) is not None and vol.get(Vec3(x, y, 7)).id.endswith("_stairs")  # type: ignore[union-attr]
        for x in range(2, 7)
        for y in range(1, 6)
    )
    assert vol.get(Vec3(4, 1, 7)).id.endswith("_slab")  # type: ignore[union-attr]  # 突出窓台

    report = VerificationEngine().verify(vol, build_id="arch_window_airtight", revision=1, ground_y=0)
    codes = {v.code for v in report.violations}
    assert "ENVELOPE_GAP" not in codes, f"ピンホール検出: {report.violations}"
    assert "EDGE_OR_POINT_ONLY_CONTACT" not in codes
    assert "UNGROUNDED_COMPONENT" not in codes


# ---------------------------------------------------------------------------
# A5: shuttered/recessed window, dining_table_set, hearth_assembly, bookshelf_wall, stairs/spiral_stairs
# ---------------------------------------------------------------------------


def test_shuttered_and_recessed_windows_project_sill_hood_and_mullion() -> None:
    """A5: shuttered_window (3x3 / 5x4+mullion) と recessed_window の突出窓台・上庇とクリアランス非干渉を検証する。"""
    catalog = load_parts_catalog()
    roles = dict(catalog["styles"]["medieval_cottage"]["roles"])
    frame = make_wall_frame("south", (0, 0), (11, 7), 1)

    # 5x4 shuttered_window + mullion=True
    vol = BlockVolume()
    p = _make_part(
        "opening.shuttered_window", u=2, v=0, size=(5, 4), roles=roles,
        props={"mullion": True}, source_id="win.mullion",
    )
    clearances, _ = compile_part(vol, p, frame, (11, 5), catalog)
    # 中央 u=4 のガラス段 (y=2, 3, z=6) が細身方立 (oak_fence)、左右 u=3, 5 がガラス板
    assert vol.get(Vec3(4, 2, 6)).id == "minecraft:oak_fence"  # type: ignore[union-attr]
    assert vol.get(Vec3(4, 3, 6)).id == "minecraft:oak_fence"  # type: ignore[union-attr]
    assert vol.get(Vec3(3, 2, 6)).id == "minecraft:glass_pane"  # type: ignore[union-attr]
    assert vol.get(Vec3(5, 3, 6)).id == "minecraft:glass_pane"  # type: ignore[union-attr]
    # 下枠正面 (y=1, z=7) に突出窓台 (top slab)、上枠正面 (y=4, z=7) に突出上庇 (bottom slab)
    for x in (3, 4, 5):
        sill_p = vol.get(Vec3(x, 1, 7))
        hood_p = vol.get(Vec3(x, 4, 7))
        assert sill_p is not None and sill_p.id.endswith("_slab") and sill_p.get("type") == "top"
        assert hood_p is not None and hood_p.id.endswith("_slab") and hood_p.get("type") == "bottom"
        # daylight クリアランス内 (y=2..3, z=7) は空き
        assert vol.get(Vec3(x, 2, 7)) is None
        assert vol.get(Vec3(x, 3, 7)) is None
    assert len(clearances) == 1 and clearances[0].kind == "daylight"

    # 3x3 recessed_window
    vol_r = BlockVolume()
    pr = _make_part("opening.recessed_window", u=2, v=0, size=(3, 3), roles=roles, source_id="win.recessed")
    compile_part(vol_r, pr, frame, (11, 5), catalog)
    for x in (2, 3, 4):
        assert vol_r.get(Vec3(x, 1, 7)).get("type") == "top"  # type: ignore[union-attr]
        assert vol_r.get(Vec3(x, 3, 7)).get("type") == "bottom"  # type: ignore[union-attr]
        assert vol_r.get(Vec3(x, 2, 7)) is None


@pytest.mark.parametrize("depth", [2, 3])
def test_dining_table_set_chairs_on_floor_and_never_stacked_on_table(depth: int) -> None:
    """A5: dining_table_set の椅子が床上 w0 にテーブル向きで配置され、天板と重複しないこと。"""
    catalog = load_parts_catalog(LARGE_CATALOG)
    roles = dict(catalog["styles"]["grand_hall"]["roles"])
    frame = make_horizontal_frame("floor", "south", (0, 0), (9, 9), 1)
    vol = BlockVolume()

    part = _make_part(
        "prop.dining_table_set", host="floor", u=2, v=2, w=0,
        size=(4, depth), roles=roles, source_id="dining.1",
    )
    expand_large_building_part(vol, part, frame, (4, depth), u0=2, v0=2, w0=0)

    chair_cells = [pos for pos, st in vol if st.id == roles["chair_stairs"]]
    leg_cells = [pos for pos, st in vol if st.id == roles["table_leg"]]
    slab_cells = [pos for pos, st in vol if st.id == roles["table_top"]]

    assert len(leg_cells) == 2
    assert len(slab_cells) == 2
    assert len(chair_cells) == (4 if depth >= 3 else 2)

    table_xz = {(p.x, p.z) for p in leg_cells + slab_cells}
    for cpos in chair_cells:
        # すべての椅子が床上 y=1 (w0) にあり、テーブル (x, z) と一切重ならない
        assert cpos.y == 1
        assert (cpos.x, cpos.z) not in table_xz
        st = vol.get(cpos)
        assert st is not None and st.get("half") == "bottom"
    if depth >= 3:
        # 両側対向で facing が north と south の双方存在
        facings = {vol.get(c).get("facing") for c in chair_cells}  # type: ignore[union-attr]
        assert facings == {"north", "south"}


def test_hearth_assembly_flue_and_bookshelf_wall_trim() -> None:
    """A5: hearth_assembly のマントル棚・煙道立ち上げと bookshelf_wall のピラスター・コーニスを検証する。"""
    catalog = load_parts_catalog()
    roles = dict(catalog["styles"]["medieval_cottage"]["roles"])
    frame_floor = make_horizontal_frame("floor", "south", (0, 0), (9, 7), 1)

    vol_h = BlockVolume()
    p_h = _make_part(
        "prop.hearth_assembly", host="floor", u=4, v=5, w=0,
        size=(3, 2), roles=roles, props={"flueHeight": 3}, source_id="hearth.tall",
    )
    compile_part(vol_h, p_h, frame_floor, (9, 7), catalog)
    # 既存炉床3セル (y=1) と w0+1 (y=2) を維持しつつ、w0+2 (y=3) にマントル棚、w0+3..4 (y=4..5) に中央煙道
    assert vol_h.get(Vec3(4, 1, 1)).id == "minecraft:campfire"  # type: ignore[union-attr]
    assert vol_h.get(Vec3(3, 1, 1)).id == "minecraft:cobblestone"  # type: ignore[union-attr]
    assert vol_h.get(Vec3(4, 3, 1)).id == "minecraft:cobblestone"  # type: ignore[union-attr]
    assert vol_h.get(Vec3(4, 3, 2)).id == "minecraft:stone_brick_stairs"  # type: ignore[union-attr]  # 張り出しマントル
    assert vol_h.get(Vec3(4, 4, 1)).id == "minecraft:cobblestone"  # type: ignore[union-attr]  # 煙道
    assert vol_h.get(Vec3(4, 5, 1)).id == "minecraft:cobblestone"  # type: ignore[union-attr]

    # bookshelf_wall
    large_cat = load_parts_catalog(LARGE_CATALOG)
    g_roles = dict(large_cat["styles"]["grand_hall"]["roles"])
    frame_wall = make_wall_frame("south", (0, 0), (9, 7), 1)
    vol_b = BlockVolume()
    p_b = _make_part("prop.bookshelf_wall", host="south", u=2, v=0, size=(4, 2), roles=g_roles, source_id="shelf.1")
    expand_large_building_part(vol_b, p_b, frame_wall, (4, 2), u0=2, v0=0, w0=0)
    assert vol_b.get(Vec3(2, 1, 6)).id == "minecraft:spruce_log"  # type: ignore[union-attr]  # 左ピラスター
    assert vol_b.get(Vec3(5, 1, 6)).id == "minecraft:spruce_log"  # type: ignore[union-attr]  # 右ピラスター
    assert vol_b.get(Vec3(3, 1, 6)).id == "minecraft:bookshelf"  # type: ignore[union-attr]
    assert vol_b.get(Vec3(3, 3, 6)).id.endswith("_slab")  # type: ignore[union-attr]  # 上冠コーニス
    assert vol_b.get(Vec3(3, 1, 7)).id.endswith("_slab")  # type: ignore[union-attr]  # 下部巾木


def test_stairs_handrail_open_under_and_spiral_light_steps() -> None:
    """A5: generate_stairs (handrail/open_under) と generate_spiral_stairs (handrail/light_steps) の物理合格を検証する。"""
    vol_s = BlockVolume()
    res_s = generate_stairs(
        vol_s,
        start=Vec3(0, 0, 0),
        direction="east",
        height=5,
        width=2,
        layout="straight",
        handrail=True,
        open_under=True,
        source_id="stairs.open",
    )
    # 段下がベタ充填されず (x=4, y=0..2 が空き)、直下に逆さ階段ササラ桁が存在
    assert vol_s.get(Vec3(4, 0, 0)) is None
    assert vol_s.get(Vec3(4, 1, 0)) is None
    stringer = vol_s.get(Vec3(4, 3, 0))
    assert stringer is not None and stringer.id == "minecraft:oak_stairs" and stringer.get("half") == "top"
    # 外側フェンス手すりが存在し、踏面直上 1..3 マスを侵さない
    assert any(vol_s.get(p).id == "minecraft:oak_fence" for p in res_s.placed_cells)  # type: ignore[union-attr]
    for step in range(5):
        for w in range(2):
            for dy in (1, 2, 3):
                assert vol_s.get(Vec3(step, step + dy, w)) == BlockState.of("minecraft:air")

    report_s = VerificationEngine().verify(vol_s, build_id="stairs_open_handrail", revision=1, ground_y=0)
    codes_s = {v.code for v in report_s.violations}
    assert "EDGE_OR_POINT_ONLY_CONTACT" not in codes_s
    assert "UNGROUNDED_COMPONENT" not in codes_s

    # 螺旋階段: light_steps=True + handrail=True で landing_cells 件数 8*r*r を維持しつつ上付きスラブ化
    vol_sp = BlockVolume()
    res_sp = generate_spiral_stairs(
        vol_sp,
        center=Vec3(0, 0, 0),
        height=8,
        radius=2,
        handrail=True,
        light_steps=True,
        source_id="spiral.light",
    )
    assert len(res_sp.landing_cells) == 8 * 2 * 2
    for lpos in res_sp.landing_cells:
        st = vol_sp.get(lpos)
        assert st is not None and st.id == "minecraft:oak_slab" and st.get("type") == "top"
    assert any(vol_sp.get(p).id == "minecraft:oak_fence" for p in res_sp.placed_cells)  # type: ignore[union-attr]

    report_sp = VerificationEngine().verify(vol_sp, build_id="spiral_light_handrail", revision=1, ground_y=0)
    codes_sp = {v.code for v in report_sp.violations}
    assert "EDGE_OR_POINT_ONLY_CONTACT" not in codes_sp
    assert "UNGROUNDED_COMPONENT" not in codes_sp

    # 半径 1 の螺旋階段: handrail=True でも唯一の歩行踊り場直上（頭上 3 マス）をフェンスで塞がないこと
    vol_r1 = BlockVolume()
    res_r1 = generate_spiral_stairs(
        vol_r1,
        center=Vec3(0, 0, 0),
        height=4,
        radius=1,
        handrail=True,
        source_id="spiral.r1_handrail",
    )
    for lpos in res_r1.landing_cells:
        for dy in (1, 2, 3):
            above = vol_r1.get(Vec3(lpos.x, lpos.y + dy, lpos.z))
            assert above is None or above.id == "minecraft:air", (
                f"radius=1 螺旋階段の踊り場直上 {lpos}+{dy} が塞がれています: {above}"
            )
    assert not any(
        vol_r1.get(p) is not None and vol_r1.get(p).id.endswith("_fence")  # type: ignore[union-attr]
        for p in res_r1.placed_cells
    )
