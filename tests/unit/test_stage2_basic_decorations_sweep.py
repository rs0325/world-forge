"""段階 2（基本装飾: 統一凹凸・断面スイープ・保護付き階段彫刻・壁面 2D 幾何学模様）
自動スイープ評価ハーネス（陽性＋陰性フィクスチャ）。

- 陽性スイープ: パネル幅 3..15（偶数・奇数）× 4 方位 × 左右鏡映 × 複数材質（独立軸）で全 4 操作を自動検証
  - AutoStateLinker.apply(..., locked_positions=result.locked_stair_positions) 実行前後で
    彫刻階段の shape/facing/half が 100% 保持され、同一シーン内の通常フェンス・壁・
    非ロック階段（lock_stair=False）は正しく自動接続されること
  - CellAttributes.reserved を一切流用しないこと
  - VisualShape 16x16 面接触（EDGE_OR_POINT_ONLY_CONTACT == 0）、接地連結（UNGROUNDED_COMPONENT == 0）、
    6 面 256px フル不透過背面気密（ENVELOPE_GAP == 0 + 非フルブロック透過 BFS による気密保証）、
    開口クリアランス非侵害・既存予約セル無傷、縦/横陰影溝の VisualShape 連続性、
    4 方位 × 鏡映 × 外角/内角の 1 角ごとの厳密マイター方向一致を検証
- 柱 2 の実証テスト: ハードコード専用テンプレートを使わず 4 基本操作のみの組合せで
  「複数階段を組み合わせた彫刻」「壁面に沿った複雑な幾何学模様」「3 段奥行き額縁の骨格」「多段曲線柱頭の骨格」
  を生成し全検証を通過すること
- 陰性フィクスチャ: locked_positions 省略による彫刻階段破壊、浮遊彫刻セル、クリアランス侵害配置、
  背面欠損彫込み、および背面欠損陰影溝（壁/階段）が確実に違反検出されることで検証の空振りを防止する。
"""

from __future__ import annotations

from collections import deque
from collections.abc import Collection, Sequence
from dataclasses import dataclass

import pytest

from worldforge.blockdata.geometry import visual_shape_for_state
from worldforge.blockdata.index import default_block_index
from worldforge.blockdata.physical import get_default_physical_shape_registry
from worldforge.contracts.types import FACE_INDEX
from worldforge.ir.auto_state import AutoStateLinker, filter_locked_stair_positions
from worldforge.ir.constraints import PlacementConstraints
from worldforge.ir.decoration import _UnitProbeVolume, _can_commit_unit, _commit_unit, _is_full_wall_support
from worldforge.ir.micro_ops import (
    ProfileElement,
    SculptCell,
    compose_micro_op_results,
    mirror_local_frame,
    profile_sweep,
    relief_recess,
    stair_sculpt,
    surface_pattern,
)
from worldforge.ir.normalizer import make_wall_frame
from worldforge.ir.parts import compile_part
from worldforge.ir.schema import ClearanceReservation, LocalFrame, NormalizedPart
from worldforge.model.block import BlockState
from worldforge.model.transform import DIRECTIONS
from worldforge.model.vec import AABB, Vec3
from worldforge.storage.volume import BlockVolume, CellAttributes
from worldforge.verify.clearance import ClearanceReservation as VerifyClearance
from worldforge.verify.contact import is_air_state
from worldforge.verify.engine import VerificationEngine, _default_visual_shape_resolver

_CARDINALS: tuple[str, ...] = ("north", "south", "east", "west")
_WIDTHS: tuple[int, ...] = tuple(range(3, 16))  # 3..15（偶数・奇数すべて）
_AIR = BlockState.of("minecraft:air")
_FULL_FACE_WORD = 0xFFFFFFFFFFFFFFFF
_FULL_OPAQUE_CACHE: dict[BlockState, bool] = {}
_PHYSICAL_SHAPES = get_default_physical_shape_registry()

_MATERIAL_PALETTES: tuple[dict[str, str], ...] = (
    {
        "wall": "minecraft:stone_bricks",
        "trim": "minecraft:stone_bricks",
        "accent": "minecraft:chiseled_stone_bricks",
        "secondary": "minecraft:polished_andesite",
        "backing": "minecraft:stone_bricks",
        "fence": "minecraft:oak_fence",
        "trapdoor": "minecraft:spruce_trapdoor",
    },
    {
        "wall": "minecraft:deepslate_bricks",
        "trim": "minecraft:deepslate_bricks",
        "accent": "minecraft:chiseled_deepslate",
        "secondary": "minecraft:polished_deepslate",
        "backing": "minecraft:deepslate_bricks",
        "fence": "minecraft:spruce_fence",
        "trapdoor": "minecraft:dark_oak_trapdoor",
    },
)


@dataclass(frozen=True, slots=True)
class DecorationEvalResult:
    """段階 2 フィクスチャの統合評価結果（陽性・陰性共用）。"""

    passed: bool
    violation_codes: tuple[str, ...]
    edge_or_point_contacts: int
    ungrounded_components: int
    envelope_gaps: int
    clearance_intrusions: int
    shell_breach: bool


def _is_full_opaque_state(state: BlockState | None) -> bool:
    """VisualShape.vis_face16（VerificationEngine と同一リゾルバ）で 6 面すべて 256px フル不透過ブロックか判定する。"""
    if state is None or is_air_state(state):
        return False
    cached = _FULL_OPAQUE_CACHE.get(state)
    if cached is not None:
        return cached
    vshape = _default_visual_shape_resolver(state, _PHYSICAL_SHAPES)
    is_full = bool(all(int(w) == _FULL_FACE_WORD for w in vshape.vis_face16.flat))
    _FULL_OPAQUE_CACHE[state] = is_full
    return is_full


def _has_shell_breach(volume: BlockVolume, interior_seed: Vec3) -> bool:
    """6 近傍 BFS で室内シードから非フル不透過セル（空気・階段・塀・スラブ等）を経由して外気へ抜けるか判定する。

    階段や塀の裏打ち欠損も確実に漏洩として検出するため、6 面全 256px フル不透過ブロックのみを気密壁とする。
    """
    bounds = volume.bounds()
    if bounds is None or not is_air_state(volume.get(interior_seed)):
        return True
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
            if nxt not in visited and not _is_full_opaque_state(volume.get(nxt)):
                visited.add(nxt)
                queue.append(nxt)
    return False


def _assert_full_opaque_backing(
    volume: BlockVolume,
    frame: LocalFrame,
    *,
    u0: int,
    v0: int,
    w_back: int,
    width: int,
    height: int,
) -> None:
    """彫込み・陰影溝背面の全セルが 6 面 256px フル不透過ブロックであることを直接検証する。"""
    for dv in range(height):
        for du in range(width):
            pos = frame.to_world(u0 + du, v0 + dv, w_back)
            st = volume.get(pos)
            assert _is_full_opaque_state(st), f"背面がフル不透過ブロックではありません: {pos} -> {st}"


def _evaluate_decoration(
    volume: BlockVolume,
    *,
    build_id: str,
    ground_y: int = 0,
    check_envelope: bool = False,
    interior_seed: Vec3 | None = None,
    clearances: Sequence[ClearanceReservation] = (),
    engine: VerificationEngine | None = None,
) -> DecorationEvalResult:
    """陽性・陰性テスト双方で共用する段階 2 統合評価関数。"""
    eng = engine or VerificationEngine()
    verify_clearances = [
        VerifyClearance(bounds=c.bounds, owner_id=c.owner_id, kind=c.kind)
        for c in clearances
    ]
    report = eng.verify(
        volume,
        build_id=build_id,
        revision=1,
        ground_y=ground_y,
        clearances=verify_clearances,
    )
    codes = [v.code for v in report.violations]
    edge_cnt = sum(1 for c in codes if c == "EDGE_OR_POINT_ONLY_CONTACT")
    ungrounded_cnt = sum(1 for c in codes if c == "UNGROUNDED_COMPONENT")
    gap_cnt = sum(1 for c in codes if c == "ENVELOPE_GAP")
    clr_cnt = sum(1 for c in codes if c == "CLEARANCE_INTRUSION")

    breach = False
    if check_envelope:
        if interior_seed is None or not is_air_state(volume.get(interior_seed)):
            breach = True
            codes.append("SEED_NOT_IN_CAVITY")
        else:
            breach = _has_shell_breach(volume, interior_seed)
            if breach:
                codes.append("SHELL_BREACH")

    failed = (
        edge_cnt > 0
        or ungrounded_cnt > 0
        or clr_cnt > 0
        or (check_envelope and (gap_cnt > 0 or breach))
    )
    return DecorationEvalResult(
        passed=not failed,
        violation_codes=tuple(codes),
        edge_or_point_contacts=edge_cnt,
        ungrounded_components=ungrounded_cnt,
        envelope_gaps=gap_cnt,
        clearance_intrusions=clr_cnt,
        shell_breach=breach,
    )


def _build_sealed_wall_box(
    panel_width: int,
    panel_height: int,
    *,
    host: str,
    mirrored: bool,
    wall_block: str = "minecraft:stone_bricks",
    margin_u: int = 2,
    margin_v: int = 2,
    box_depth: int = 6,
) -> tuple[BlockVolume, LocalFrame, Vec3]:
    """気密閉鎖ボックスと前面壁パネル用 LocalFrame・室内空洞シードを返す。"""
    vol = BlockVolume()
    wall_state = BlockState.of(wall_block)
    total_u = panel_width + margin_u * 2
    total_v = panel_height + margin_v * 2

    if host in ("north", "south"):
        size_wd = (total_u, box_depth)
    else:
        size_wd = (box_depth, total_u)

    base_frame = make_wall_frame(host, (0, 0), size_wd, wall_base_y=0)

    for u in range(total_u):
        for w in range(0, -box_depth, -1):
            for v in range(total_v):
                is_shell = (
                    v in (0, total_v - 1)
                    or u in (0, total_u - 1)
                    or w in (0, -(box_depth - 1))
                )
                if is_shell:
                    vol.set(base_frame.to_world(u, v, w), wall_state, source_id="host.box")

    panel_origin = base_frame.to_world(margin_u, margin_v, 0)
    panel_frame = LocalFrame(
        host=base_frame.host,
        origin=panel_origin,
        u_axis=base_frame.u_axis,
        v_axis=base_frame.v_axis,
        w_axis=base_frame.w_axis,
        state_transform=base_frame.state_transform,
    )
    if mirrored:
        panel_frame = mirror_local_frame(panel_frame, panel_width)

    seed = base_frame.to_world(total_u // 2, 1, -(box_depth - 2))
    return vol, panel_frame, seed


def _assert_no_reserved_attributes(volume: BlockVolume, positions: Sequence[Vec3]) -> None:
    for pos in positions:
        assert volume.attributes(pos).reserved is None, (
            f"CellAttributes.reserved を流用してはいけません: {pos}"
        )


def _snapshot_stair_props(
    volume: BlockVolume, positions: Collection[Vec3]
) -> dict[Vec3, tuple[str, str | None, str | None, str | None]]:
    snap: dict[Vec3, tuple[str, str | None, str | None, str | None]] = {}
    for pos in sorted(positions, key=lambda p: (p.y, p.z, p.x)):
        st = volume.get(pos)
        assert st is not None and st.id.endswith("_stairs"), f"階段ではありません: {pos} -> {st}"
        snap[pos] = (st.id, st.get("facing"), st.get("half"), st.get("shape"))
    return snap


def _exterior_face_words(state: BlockState, outward_dir: str) -> tuple[int, int, int, int]:
    """指定外向き法線面の 16x16 占有ビットマスク（4 行×4 行の uint64 ワード 4 本）を返す。"""
    vshape = visual_shape_for_state(state)
    row = vshape.vis_face16[FACE_INDEX[outward_dir]]
    return (int(row[0]), int(row[1]), int(row[2]), int(row[3]))


# ---------------------------------------------------------------------------
# 1. relief_recess 陽性スイープ（幅 3..15 × 4 方位 × 鏡映 × 複数材質独立軸 × 3 モード）
#    ＋ VisualShape 連続溝検証 ＋ 予約クリアランス無傷保証テスト
# ---------------------------------------------------------------------------


def test_sweep_relief_recess_widths_3_to_15_cardinals_mirror_and_materials() -> None:
    """張り出し・多段彫込み・縦/横陰影溝を幅 3..15 × 4 方位 × 鏡映 × 独立材質軸でスイープ検証する。"""
    engine = VerificationEngine()
    linker = AutoStateLinker()
    cases = 0

    for width in _WIDTHS:
        height = max(3, min(5, width))
        for host in _CARDINALS:
            for mirrored in (False, True):
                for palette in _MATERIAL_PALETTES:
                    wall_blk = palette["wall"]

                    # A) 多段彫込み (stepped_recess) + 背面 6 面 256px フル不透過気密
                    vol_r, frame_r, seed_r = _build_sealed_wall_box(
                        width, height, host=host, mirrored=mirrored, wall_block=wall_blk
                    )
                    res_r = relief_recess(
                        vol_r,
                        frame_r,
                        width=width,
                        height=height,
                        depth=-2,
                        mode="stepped_recess",
                        block=wall_blk,
                        auto_backing=True,
                        source_id=f"relief.stepped.{host}.w{width}.m{int(mirrored)}",
                    )
                    assert len(res_r.carved_cells) > 0 and len(res_r.placed_cells) > 0
                    ev_r = _evaluate_decoration(
                        vol_r,
                        build_id=f"relief_stepped_{host}_{width}_{int(mirrored)}",
                        check_envelope=True,
                        interior_seed=seed_r,
                        engine=engine,
                    )
                    assert ev_r.passed, f"多段彫込み不合格 w={width} host={host} mirror={mirrored}: {ev_r}"
                    cases += 1

                    # B) 縦方向 0.5 マス陰影溝（フルーティング: 全段で外向き法線面 0px 連続開口 + 背面フル不透過）
                    vol_v, frame_v, seed_v = _build_sealed_wall_box(
                        width, height, host=host, mirrored=mirrored, wall_block=wall_blk
                    )
                    res_v = relief_recess(
                        vol_v,
                        frame_v,
                        width=width,
                        height=height,
                        mode="shadow_groove",
                        groove_style="auto",
                        groove_axis="vertical",
                        block=wall_blk,
                        auto_backing=True,
                        source_id=f"relief.groove_v.{host}.w{width}.m{int(mirrored)}",
                    )
                    assert res_v.locked_stair_positions == frozenset()
                    _assert_no_reserved_attributes(vol_v, res_v.placed_cells)
                    linker.apply(vol_v)
                    _assert_full_opaque_backing(
                        vol_v, frame_v, u0=0, v0=0, w_back=-1, width=width, height=height
                    )
                    # 全段 dv=0..height-1 で外向き法線面が完全に後退 (0px) した連続縦溝であること
                    for dv in range(height):
                        for du in range(width):
                            st = vol_v.get(frame_v.to_world(du, dv, 0))
                            assert st is not None
                            assert _exterior_face_words(st, host) == (0, 0, 0, 0), (
                                f"縦陰影溝の外向き面が連続開口していません: w={width} host={host} ({du},{dv}) {st}"
                            )
                    ev_v = _evaluate_decoration(
                        vol_v,
                        build_id=f"relief_groove_v_{host}_{width}_{int(mirrored)}",
                        check_envelope=True,
                        interior_seed=seed_v,
                        engine=engine,
                    )
                    assert ev_v.passed, f"縦陰影溝不合格 w={width} host={host} mirror={mirrored}: {ev_v}"
                    cases += 1

                    # C) 水平方向 0.5 マス陰影溝（背合わせ階段: 全幅で連続半マス溝 + AutoState 階段保護 + 背面フル不透過）
                    vol_h, frame_h, seed_h = _build_sealed_wall_box(
                        width, 2, host=host, mirrored=mirrored, wall_block=wall_blk
                    )
                    res_h = relief_recess(
                        vol_h,
                        frame_h,
                        width=width,
                        height=2,
                        mode="shadow_groove",
                        groove_style="stairs",
                        groove_axis="horizontal",
                        block=wall_blk,
                        auto_backing=True,
                        source_id=f"relief.groove_h.{host}.w{width}.m{int(mirrored)}",
                    )
                    assert len(res_h.locked_stair_positions) == width * 2
                    _assert_no_reserved_attributes(vol_h, res_h.placed_cells)
                    before_h = _snapshot_stair_props(vol_h, res_h.locked_stair_positions)
                    linker.apply(vol_h, locked_positions=res_h.locked_stair_positions)
                    assert _snapshot_stair_props(vol_h, res_h.locked_stair_positions) == before_h
                    _assert_full_opaque_backing(
                        vol_h, frame_h, u0=0, v0=0, w_back=-1, width=width, height=2
                    )
                    # 下段 (dv=0) は上半分 (words[2], words[3]) が 0、上段 (dv=1) は下半分 (words[0], words[1]) が 0 の連続水平溝
                    for du in range(width):
                        st_bot = vol_h.get(frame_h.to_world(du, 0, 0))
                        st_top = vol_h.get(frame_h.to_world(du, 1, 0))
                        assert st_bot is not None and st_top is not None
                        w_bot = _exterior_face_words(st_bot, host)
                        w_top = _exterior_face_words(st_top, host)
                        assert w_bot[2] == 0 and w_bot[3] == 0, f"水平溝下段の上半が開口していません: {w_bot}"
                        assert w_top[0] == 0 and w_top[1] == 0, f"水平溝上段の下半が開口していません: {w_top}"
                    ev_h = _evaluate_decoration(
                        vol_h,
                        build_id=f"relief_groove_h_{host}_{width}_{int(mirrored)}",
                        check_envelope=True,
                        interior_seed=seed_h,
                        engine=engine,
                    )
                    assert ev_h.passed, f"水平陰影溝不合格 w={width} host={host} mirror={mirrored}: {ev_h}"
                    cases += 1

    assert cases == 13 * 4 * 2 * len(_MATERIAL_PALETTES) * 3


@pytest.mark.parametrize("host", _CARDINALS)
@pytest.mark.parametrize("mirrored", [False, True])
def test_relief_recess_preserves_existing_cells_inside_clearance_reservation(
    host: str, mirrored: bool
) -> None:
    """彫込み・陰影溝・張り出しが予約クリアランス AABB と重なっても予約内セル（削孔・裏打ち含む）を一切破壊しないことを検証する。"""
    sentinel = BlockState.of("minecraft:oak_door", facing="north", half="lower", hinge="left", open="false")

    for mode in ("relief", "stepped_recess", "shadow_groove"):
        vol, frame, _ = _build_sealed_wall_box(7, 5, host=host, mirrored=mirrored)
        clr = ClearanceReservation(
            owner_id="protected.door",
            kind="passage",
            bounds=frame.to_world_aabb((2, 4), (1, 3), (-1, 1)),
        )
        # 予約領域内に既存セルを配置し、実行前後で完全無傷であることを確認
        protected_cells: dict[Vec3, BlockState | None] = {}
        for du in range(2, 5):
            for dv in range(1, 4):
                for dw in (-1, 0, 1):
                    pos = frame.to_world(du, dv, dw)
                    if du == 3 and dv == 2 and dw == 0:
                        vol.set(pos, sentinel, source_id="protected.door")
                    protected_cells[pos] = vol.get(pos)

        res = relief_recess(
            vol,
            frame,
            u0=0,
            v0=0,
            w0=0,
            width=7,
            height=5,
            depth=1 if mode == "relief" else -1,
            mode=mode,
            groove_style="stairs",
            groove_axis="horizontal",
            auto_backing=True,
            clearances=(clr,),
            source_id=f"clr_guard.{mode}",
        )
        assert len(res.skipped_clearance_cells) > 0
        for pos, expected_state in protected_cells.items():
            assert vol.get(pos) == expected_state, (
                f"mode={mode} が予約クリアランス内セル {pos} を破壊しました: "
                f"expected={expected_state}, actual={vol.get(pos)}"
            )
            assert pos not in res.placed_cells
            assert pos not in res.carved_cells


# ---------------------------------------------------------------------------
# 2. profile_sweep 陽性スイープ（線分・矩形開口枠・柱周囲閉ループ × 幅 3..15 × 4 方位 × 鏡映 × 独立材質軸）
#    ＋ 4 角すべての (facing, shape) 厳密照合（外角・内角）
# ---------------------------------------------------------------------------


def test_sweep_profile_sweep_line_rect_frame_and_column_loop() -> None:
    """断面スイープ 3 経路を幅 3..15 × 4 方位 × 鏡映 × 独立材質軸で検証し、4 角のマイター方向を 1 角ずつ厳密照合する。"""
    engine = VerificationEngine()
    linker = AutoStateLinker()
    cases = 0

    line_profile = (
        ProfileElement(dv=0, dw=1, block_shape="stairs_top", facing_mode="inward", role="trim"),
        ProfileElement(dv=1, dw=1, block_shape="slab_bottom", facing_mode="none", role="accent"),
    )
    frame_profile = (
        ProfileElement(dv=0, dw=1, block_shape="stairs_frame", facing_mode="inward", role="trim"),
        ProfileElement(dv=1, dw=1, block_shape="full", facing_mode="none", role="secondary"),
    )
    capital_profile = (
        ProfileElement(dv=0, dw=1, block_shape="stairs_top", facing_mode="inward", role="trim"),
        ProfileElement(dv=1, dw=1, block_shape="full", facing_mode="none", role="accent"),
        ProfileElement(dv=2, dw=1, block_shape="full", facing_mode="none", role="accent"),
        ProfileElement(dv=2, dw=2, block_shape="stairs_top", facing_mode="inward", role="trim"),
    )

    for width in _WIDTHS:
        for host in _CARDINALS:
            for mirrored in (False, True):
                for palette in _MATERIAL_PALETTES:
                    # A) line + rect_frame（開口クリアランス保護付き）
                    panel_h = 5
                    vol, frame, _seed = _build_sealed_wall_box(
                        width, panel_h, host=host, mirrored=mirrored, wall_block=palette["wall"], margin_u=3, margin_v=3
                    )
                    open_w = max(1, width - 2)
                    open_h = 2
                    clearance = ClearanceReservation(
                        owner_id="window.opening",
                        kind="daylight",
                        bounds=frame.to_world_aabb((1, 1 + open_w - 1), (1, 1 + open_h - 1), (0, 2)),
                    )
                    for du in range(1, 1 + open_w):
                        for dv in range(1, 1 + open_h):
                            vol.set(frame.to_world(du, dv, 0), _AIR, source_id="window.opening")

                    res_line = profile_sweep(
                        vol,
                        frame,
                        line_profile,
                        path_kind="line",
                        u0=0,
                        v0=panel_h - 1,
                        w0=0,
                        width=width,
                        roles=palette,
                        clearances=(clearance,),
                        source_id="sweep.line",
                    )
                    res_rect = profile_sweep(
                        vol,
                        frame,
                        frame_profile,
                        path_kind="rect_frame",
                        u0=1,
                        v0=1,
                        w0=0,
                        width=open_w,
                        height=open_h,
                        roles=palette,
                        clearances=(clearance,),
                        source_id="sweep.rect_frame",
                    )
                    comp_wall = compose_micro_op_results(res_line, res_rect, source_id="sweep.wall")
                    locked_all = comp_wall.locked_stair_positions
                    assert len(locked_all) > 0
                    assert locked_all == filter_locked_stair_positions(vol, locked_all)
                    before = _snapshot_stair_props(vol, locked_all)
                    linker.apply(vol, locked_positions=locked_all)
                    assert _snapshot_stair_props(vol, locked_all) == before

                    ev = _evaluate_decoration(
                        vol,
                        build_id=f"psweep_wall_{host}_{width}_{int(mirrored)}",
                        ground_y=0,
                        clearances=(clearance,),
                        engine=engine,
                    )
                    assert ev.passed, f"line/rect_frame 不合格 w={width} host={host} mirror={mirrored}: {ev}"
                    cases += 1

                    # B) column_loop（4 角マイター階段解決 + 1 角ごとの厳密 (facing, shape) 検証 + 接地連結）
                    col_w = 1 if width % 3 == 0 else (2 if width % 3 == 1 else 3)
                    vol_col = BlockVolume()
                    col_frame = make_wall_frame(host, (0, 0), (10, 10), wall_base_y=0)
                    if mirrored:
                        col_frame = mirror_local_frame(col_frame, 10)
                    core_block = BlockState.of(palette["wall"])
                    for dv in range(6):
                        for du in range(col_w):
                            for dw in range(col_w):
                                vol_col.set(
                                    col_frame.to_world(4 + du, dv, -dw),
                                    core_block,
                                    source_id="col.core",
                                )
                    res_col = profile_sweep(
                        vol_col,
                        col_frame,
                        capital_profile,
                        path_kind="column_loop",
                        u0=4,
                        v0=3,
                        w0=0,
                        width=col_w,
                        depth=col_w,
                        roles=palette,
                        source_id="sweep.column_loop",
                    )
                    # 外角リング (dv=0, r=1) の 4 角すべてで期待 (facing, shape) と隣接辺との物理整合を 1 角ずつ照合
                    u_min, u_max = 4, 4 + col_w - 1
                    w_min, w_max = -col_w + 1, 0
                    expected_outer_corners = (
                        (u_max + 1, 3, w_max + 1, "north", "outer_left"),
                        (u_min - 1, 3, w_max + 1, "north", "outer_right"),
                        (u_max + 1, 3, w_min - 1, "south", "outer_right"),
                        (u_min - 1, 3, w_min - 1, "south", "outer_left"),
                    )
                    for cu, cv, cw, exp_f, exp_s in expected_outer_corners:
                        cpos = col_frame.to_world(cu, cv, cw)
                        actual = vol_col.get(cpos)
                        assert actual is not None
                        exp_state = col_frame.transform_state(
                            BlockState.of(actual.id, facing=exp_f, half="top", shape=exp_s)
                        )
                        assert (actual.get("facing"), actual.get("shape")) == (
                            exp_state.get("facing"),
                            exp_state.get("shape"),
                        ), f"外角マイター不一致 host={host} mirror={mirrored} corner={(cu, cw)}: {actual} != {exp_state}"
                        # 隣接辺階段から AutoStateLinker.stair_shape が算出する幾何形状とも一致すること
                        computed_shape = linker.stair_shape(cpos, actual, vol_col.get)
                        assert computed_shape == actual.get("shape"), (
                            f"外角マイター幾何整合不一致 host={host} mirror={mirrored}: {computed_shape} != {actual.get('shape')}"
                        )

                    before_col = _snapshot_stair_props(vol_col, res_col.locked_stair_positions)
                    linker.apply(vol_col, locked_positions=res_col.locked_stair_positions)
                    assert _snapshot_stair_props(vol_col, res_col.locked_stair_positions) == before_col

                    ev_col = _evaluate_decoration(
                        vol_col,
                        build_id=f"psweep_col_{host}_{width}_{int(mirrored)}",
                        ground_y=0,
                        engine=engine,
                    )
                    assert ev_col.passed, f"column_loop 不合格 w={width} host={host} mirror={mirrored}: {ev_col}"
                    cases += 1

    assert cases == 13 * 4 * 2 * len(_MATERIAL_PALETTES) * 2


@pytest.mark.parametrize("host", _CARDINALS)
@pytest.mark.parametrize("mirrored", [False, True])
def test_column_loop_inner_miter_all_four_corners_exact(host: str, mirrored: bool) -> None:
    """柱周囲閉ループの内角マイター（facing_mode='outward'）で 4 角すべてが正確な (facing, inner_*) を取ることを検証する。"""
    linker = AutoStateLinker()
    vol = BlockVolume()
    frame = make_wall_frame(host, (0, 0), (10, 10), wall_base_y=0)
    if mirrored:
        frame = mirror_local_frame(frame, 10)

    profile_sweep(
        vol,
        frame,
        profile=(ProfileElement(dv=0, dw=1, block_shape="stairs_bottom", facing_mode="outward", role="trim"),),
        path_kind="column_loop",
        u0=4,
        v0=1,
        w0=0,
        width=2,
        depth=2,
        source_id="miter.inner",
    )
    expected_inner_corners = (
        (6, 1, 1, "south", "inner_left"),
        (3, 1, 1, "south", "inner_right"),
        (6, 1, -2, "north", "inner_right"),
        (3, 1, -2, "north", "inner_left"),
    )
    for cu, cv, cw, exp_f, exp_s in expected_inner_corners:
        cpos = frame.to_world(cu, cv, cw)
        actual = vol.get(cpos)
        assert actual is not None
        exp_state = frame.transform_state(
            BlockState.of(actual.id, facing=exp_f, half="bottom", shape=exp_s)
        )
        assert (actual.get("facing"), actual.get("shape")) == (
            exp_state.get("facing"),
            exp_state.get("shape"),
        ), f"内角マイター不一致 host={host} mirror={mirrored} corner={(cu, cw)}: {actual} != {exp_state}"
        computed_shape = linker.stair_shape(cpos, actual, vol.get)
        assert computed_shape == actual.get("shape"), (
            f"内角マイター幾何整合不一致 host={host} mirror={mirrored}: {computed_shape} != {actual.get('shape')}"
        )


# ---------------------------------------------------------------------------
# 3. stair_sculpt 陽性スイープ（彫刻階段 100% 保持 + 通常フェンス/壁/非ロック階段の自動接続）
# ---------------------------------------------------------------------------


def test_sweep_stair_sculpt_protection_and_normal_connections() -> None:
    """stair_sculpt を幅 3..15 × 4 方位 × 鏡映 × 独立材質軸でスイープし、彫刻階段 100% 保持と通常フェンス/壁/非ロック階段の自動接続を検証する。"""
    engine = VerificationEngine()
    linker = AutoStateLinker()
    cases = 0

    for width in _WIDTHS:
        for host in _CARDINALS:
            for mirrored in (False, True):
                for palette in _MATERIAL_PALETTES:
                    vol, frame, _seed = _build_sealed_wall_box(
                        width, 5, host=host, mirrored=mirrored, wall_block=palette["wall"], margin_u=2, margin_v=2
                    )

                    cells: list[SculptCell] = []
                    for du in range(width):
                        if du == 0:
                            # ロック対象彫刻階段 (facing=east, inner_left) に隣接する非ロック階段 (dw=2) を接続検証する
                            cells.append(
                                SculptCell(
                                    du=du, dv=1, dw=1, kind="stairs", role="trim",
                                    facing="east", half="bottom", shape="inner_left", lock_stair=True,
                                )
                            )
                            cells.append(
                                SculptCell(
                                    du=du, dv=1, dw=2, kind="stairs", role="trim",
                                    facing="north", half="bottom", shape="straight", lock_stair=False,
                                )
                            )
                            cells.append(
                                SculptCell(
                                    du=du, dv=2, dw=1, kind="stairs", role="trim",
                                    facing="north", half="top", shape="inner_right", lock_stair=True,
                                )
                            )
                        elif du == width - 1:
                            cells.append(
                                SculptCell(
                                    du=du, dv=1, dw=1, kind="stairs", role="trim",
                                    facing="north", half="bottom", shape="outer_left", lock_stair=True,
                                )
                            )
                            cells.append(
                                SculptCell(
                                    du=du, dv=2, dw=1, kind="stairs", role="trim",
                                    facing="north", half="top", shape="inner_left", lock_stair=True,
                                )
                            )
                        else:
                            cells.append(
                                SculptCell(
                                    du=du, dv=1, dw=1, kind="stairs", role="trim",
                                    facing="north", half="bottom", shape="straight", lock_stair=True,
                                )
                            )
                            cells.append(
                                SculptCell(du=du, dv=2, dw=1, kind="slab", role="accent", slab_type="top")
                            )
                        cells.append(
                            SculptCell(du=du, dv=3, dw=1, kind="trapdoor", role="trapdoor", facing="south", half="bottom", open=False)
                        )
                        cells.append(
                            SculptCell(
                                du=du,
                                dv=0,
                                dw=1,
                                kind="fence" if du < max(2, width // 2) else "wall",
                                role="fence" if du < max(2, width // 2) else "wall",
                            )
                        )

                    res = stair_sculpt(
                        vol,
                        frame,
                        cells,
                        roles=palette,
                        source_id=f"sculpt.{host}.w{width}.m{int(mirrored)}",
                    )

                    # locked_stair_positions は lock_stair=True の階段座標のみを含み、非ロック階段・フェンス・壁を含まないこと
                    assert res.locked_stair_positions == filter_locked_stair_positions(vol, res.locked_stair_positions)
                    assert len(res.locked_stair_positions) == width + 2
                    _assert_no_reserved_attributes(vol, res.placed_cells)

                    unlocked_stair_pos = frame.to_world(0, 1, 2)
                    fence_pos_0 = frame.to_world(0, 0, 1)
                    fence_pos_1 = frame.to_world(1, 0, 1)
                    wall_pos = frame.to_world(width - 1, 0, 1)
                    assert unlocked_stair_pos not in res.locked_stair_positions
                    assert fence_pos_0 not in res.locked_stair_positions
                    assert wall_pos not in res.locked_stair_positions

                    before_stairs = _snapshot_stair_props(vol, res.locked_stair_positions)
                    auto_res = linker.apply(vol, locked_positions=res.locked_stair_positions)
                    after_stairs = _snapshot_stair_props(vol, res.locked_stair_positions)

                    # 彫刻階段の shape/facing/half が 100% 保持されていること
                    assert after_stairs == before_stairs, (
                        f"彫刻階段が破壊されました w={width} host={host} mirror={mirrored}"
                    )
                    assert auto_res.skipped_locked == len(res.locked_stair_positions)

                    # 隣接する非ロック通常階段 (lock_stair=False) は角形状 (outer_right / 鏡映時 outer_left) へ自動接続されること
                    unlocked_after = vol.get(unlocked_stair_pos)
                    assert unlocked_after is not None
                    expected_unlocked_shape = "outer_left" if mirrored else "outer_right"
                    assert unlocked_after.get("shape") == expected_unlocked_shape, (
                        f"非ロック階段が自動接続されませんでした host={host} mirror={mirrored}: {unlocked_after}"
                    )

                    # 同一シーン内の通常フェンス・壁が正しく自動接続されていること
                    f0_state = vol.get(fence_pos_0)
                    f1_state = vol.get(fence_pos_1)
                    w_state = vol.get(wall_pos)
                    assert f0_state is not None and f1_state is not None and w_state is not None
                    assert any(f0_state.get(d) == "true" for d in _CARDINALS), f"フェンス未接続: {f0_state}"
                    assert any(f1_state.get(d) == "true" for d in _CARDINALS), f"隣接フェンス未接続: {f1_state}"
                    assert any(w_state.get(d) in ("low", "tall") for d in _CARDINALS), f"通常壁未接続: {w_state}"

                    ev = _evaluate_decoration(
                        vol,
                        build_id=f"sculpt_{host}_{width}_{int(mirrored)}",
                        ground_y=0,
                        engine=engine,
                    )
                    assert ev.passed, f"stair_sculpt 幾何不合格 w={width} host={host} mirror={mirrored}: {ev}"
                    cases += 1

    assert cases == 13 * 4 * 2 * len(_MATERIAL_PALETTES)


# ---------------------------------------------------------------------------
# 4. surface_pattern 陽性スイープ（全 6 パターン × 幅 3..15 × 4 方位 × 鏡映 × 独立材質軸 + クリアランス回避）
# ---------------------------------------------------------------------------


def test_sweep_surface_pattern_all_stencils_and_clearance_avoidance() -> None:
    """全 6 種の 2D 幾何学模様を幅 3..15 × 4 方位 × 鏡映 × 独立材質軸でスイープし、クリアランス非侵害と面接触を検証する。"""
    engine = VerificationEngine()
    patterns = ("band", "diamond_lattice", "chevron", "blind_arcade", "fret", "inlay")
    cases = 0

    for width in _WIDTHS:
        height = 5
        for host in _CARDINALS:
            for mirrored in (False, True):
                for palette in _MATERIAL_PALETTES:
                    for pat_idx, pat in enumerate(patterns):
                        relief_w = pat_idx % 2
                        vol, frame, _seed = _build_sealed_wall_box(
                            width, height, host=host, mirrored=mirrored, wall_block=palette["wall"]
                        )
                        mid_u = width // 2
                        clr = ClearanceReservation(
                            owner_id="door.clearance",
                            kind="passage",
                            bounds=frame.to_world_aabb((mid_u, mid_u), (0, 2), (0, 1)),
                        )
                        for dv in range(3):
                            vol.set(frame.to_world(mid_u, dv, 0), _AIR, source_id="door.clearance")

                        res = surface_pattern(
                            vol,
                            frame,
                            width=width,
                            height=height,
                            pattern=pat,
                            period_u=4,
                            period_v=3,
                            roles=palette,
                            relief_w=relief_w,
                            clearances=(clr,),
                            source_id=f"pattern.{pat}.{host}.w{width}.m{int(mirrored)}",
                        )
                        assert len(res.placed_cells) > 0
                        for pos in res.placed_cells:
                            assert not clr.bounds.contains(pos), f"クリアランス領域へ配置: {pos}"

                        ev = _evaluate_decoration(
                            vol,
                            build_id=f"pat_{pat}_{host}_{width}_{int(mirrored)}",
                            ground_y=0,
                            clearances=(clr,),
                            engine=engine,
                        )
                        assert ev.passed, f"surface_pattern 不合格 pat={pat} w={width} host={host}: {ev}"
                        cases += 1

    assert cases == 13 * 4 * 2 * len(_MATERIAL_PALETTES) * 6


# ---------------------------------------------------------------------------
# 5. 柱 2 の実証テスト（ハードコード専用テンプレート不使用・4 基本操作のみの組合せ）
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("host", _CARDINALS)
@pytest.mark.parametrize("mirrored", [False, True])
def test_pillar2_composition_without_hardcoded_templates(host: str, mirrored: bool) -> None:
    """4 基本操作のみの組合せで柱 2 の代表 4 モチーフを生成し、全検証・階段保護を通過することを確認する。"""
    engine = VerificationEngine()
    linker = AutoStateLinker()
    palette = _MATERIAL_PALETTES[1 if mirrored else 0]

    # (1) 複数階段を組み合わせた彫刻（ゴシック風トレサリー彫刻パネル）
    vol_a, frame_a, seed_a = _build_sealed_wall_box(
        7, 6, host=host, mirrored=mirrored, wall_block=palette["wall"]
    )
    r_a1 = relief_recess(
        vol_a, frame_a, u0=1, v0=1, w0=0, width=5, height=4, depth=-1,
        mode="stepped_recess", block=palette["wall"], auto_backing=True, source_id="motif_a.recess",
    )
    r_a2 = stair_sculpt(
        vol_a,
        frame_a,
        cells=(
            SculptCell(1, 1, 0, kind="stairs", role="trim", facing="west", half="bottom", shape="outer_right"),
            SculptCell(5, 1, 0, kind="stairs", role="trim", facing="east", half="bottom", shape="outer_left"),
            SculptCell(1, 4, 0, kind="stairs", role="trim", facing="west", half="top", shape="inner_right"),
            SculptCell(5, 4, 0, kind="stairs", role="trim", facing="east", half="top", shape="inner_left"),
            SculptCell(3, 4, 0, kind="stairs", role="accent", facing="north", half="top", shape="straight"),
            SculptCell(3, 1, 0, kind="slab", role="accent", slab_type="bottom"),
            SculptCell(2, 2, 0, kind="fence", role="fence"),
            SculptCell(4, 2, 0, kind="fence", role="fence"),
        ),
        roles=palette,
        source_id="motif_a.sculpt",
    )
    r_a3 = profile_sweep(
        vol_a, frame_a,
        profile=(ProfileElement(0, 1, "stairs_top", "inward", "trim"),),
        path_kind="line", u0=0, v0=5, w0=0, width=7, roles=palette, source_id="motif_a.cornice",
    )
    comp_a = compose_micro_op_results(r_a1, r_a2, r_a3, source_id="motif_a")
    before_a = _snapshot_stair_props(vol_a, comp_a.locked_stair_positions)
    linker.apply(vol_a, locked_positions=comp_a.locked_stair_positions)
    assert _snapshot_stair_props(vol_a, comp_a.locked_stair_positions) == before_a
    ev_a = _evaluate_decoration(
        vol_a, build_id=f"pillar2_sculpt_{host}_{int(mirrored)}",
        check_envelope=True, interior_seed=seed_a, engine=engine,
    )
    assert ev_a.passed, f"柱2(複数階段彫刻)不合格 host={host} mirror={mirrored}: {ev_a}"

    # (2) 壁面に沿った複雑な幾何学模様（ダイヤ格子 + 縦連通陰影溝 + フレット帯 + 開口回避）
    vol_b, frame_b, seed_b = _build_sealed_wall_box(
        11, 7, host=host, mirrored=mirrored, wall_block=palette["wall"]
    )
    r_b0 = relief_recess(
        vol_b, frame_b, u0=4, v0=2, w0=0, width=3, height=3, depth=-1,
        mode="stepped_recess", block=palette["wall"], auto_backing=True, source_id="motif_b.window_recess",
    )
    clr_b = ClearanceReservation(
        owner_id="motif_b.window",
        kind="daylight",
        bounds=frame_b.to_world_aabb((4, 6), (2, 4), (0, 2)),
    )
    r_b1 = surface_pattern(
        vol_b, frame_b, u0=0, v0=0, w0=0, width=11, height=7,
        pattern="diamond_lattice", period_u=4, period_v=4, roles=palette,
        relief_w=0, clearances=(clr_b,), source_id="motif_b.diamond",
    )
    r_b2 = surface_pattern(
        vol_b, frame_b, u0=0, v0=5, w0=0, width=11, height=2,
        pattern="fret", period_u=4, period_v=3, roles=palette,
        relief_w=1, clearances=(clr_b,), source_id="motif_b.fret",
    )
    r_b3 = relief_recess(
        vol_b, frame_b, u0=0, v0=1, w0=0, width=2, height=4,
        mode="shadow_groove", groove_style="auto", groove_axis="vertical",
        block=palette["wall"], auto_backing=True, clearances=(clr_b,), source_id="motif_b.groove",
    )
    comp_b = compose_micro_op_results(r_b0, r_b1, r_b2, r_b3, source_id="motif_b")
    linker.apply(vol_b, locked_positions=comp_b.locked_stair_positions)
    ev_b = _evaluate_decoration(
        vol_b, build_id=f"pillar2_pattern_{host}_{int(mirrored)}",
        check_envelope=True, interior_seed=seed_b, clearances=(clr_b,), engine=engine,
    )
    assert ev_b.passed, f"柱2(壁面幾何学模様)不合格 host={host} mirror={mirrored}: {ev_b}"

    # (3) 3 段奥行き額縁の骨格（w=-1 彫込み裏打ち + w=0 内枠 + w=+1 外額縁 + キーストーン彫刻）
    vol_c, frame_c, seed_c = _build_sealed_wall_box(
        9, 7, host=host, mirrored=mirrored, wall_block=palette["wall"], margin_u=2, margin_v=2
    )
    r_c1 = relief_recess(
        vol_c, frame_c, u0=3, v0=2, w0=0, width=3, height=3, depth=-2,
        mode="stepped_recess", block=palette["wall"], auto_backing=True, source_id="motif_c.recess",
    )
    clr_c = ClearanceReservation(
        owner_id="motif_c.window_core",
        kind="daylight",
        bounds=frame_c.to_world_aabb((3, 5), (2, 4), (0, 2)),
    )
    r_c2 = profile_sweep(
        vol_c,
        frame_c,
        profile=(
            ProfileElement(dv=0, dw=0, block_shape="full", facing_mode="none", role="secondary"),
            ProfileElement(dv=0, dw=1, block_shape="stairs_frame", facing_mode="inward", role="trim"),
            ProfileElement(dv=1, dw=1, block_shape="full", facing_mode="none", role="accent"),
        ),
        path_kind="rect_frame",
        u0=3,
        v0=2,
        w0=0,
        width=3,
        height=3,
        roles=palette,
        clearances=(clr_c,),
        source_id="motif_c.frame",
    )
    r_c3 = stair_sculpt(
        vol_c,
        frame_c,
        cells=(
            SculptCell(4, 5, 2, kind="stairs", role="accent", facing="north", half="top", shape="straight"),
            SculptCell(3, 1, 2, kind="slab", role="trim", slab_type="bottom"),
            SculptCell(4, 1, 2, kind="slab", role="trim", slab_type="bottom"),
            SculptCell(5, 1, 2, kind="slab", role="trim", slab_type="bottom"),
        ),
        roles=palette,
        clearances=(clr_c,),
        source_id="motif_c.keystone",
    )
    comp_c = compose_micro_op_results(r_c1, r_c2, r_c3, source_id="motif_c")
    before_c = _snapshot_stair_props(vol_c, comp_c.locked_stair_positions)
    linker.apply(vol_c, locked_positions=comp_c.locked_stair_positions)
    assert _snapshot_stair_props(vol_c, comp_c.locked_stair_positions) == before_c
    ev_c = _evaluate_decoration(
        vol_c, build_id=f"pillar2_3tier_frame_{host}_{int(mirrored)}",
        check_envelope=True, interior_seed=seed_c, clearances=(clr_c,), engine=engine,
    )
    assert ev_c.passed, f"柱2(3段奥行き額縁骨格)不合格 host={host} mirror={mirrored}: {ev_c}"

    # (4) 多段曲線柱頭の骨格（柱体コア + 首部アストラガル → 鐘形広がり → 冠板アバクス + 渦巻彫刻）
    vol_d = BlockVolume()
    frame_d = make_wall_frame(host, (0, 0), (12, 12), wall_base_y=0)
    if mirrored:
        frame_d = mirror_local_frame(frame_d, 12)
    core_st = BlockState.of(palette["wall"])
    for dv in range(8):
        for du in range(2):
            for dw in range(2):
                vol_d.set(frame_d.to_world(5 + du, dv, -dw), core_st, source_id="motif_d.shaft")
    r_d1 = profile_sweep(
        vol_d,
        frame_d,
        profile=(
            ProfileElement(dv=0, dw=1, block_shape="stairs_bottom", facing_mode="inward", role="secondary"),
            ProfileElement(dv=4, dw=1, block_shape="slab_top", facing_mode="none", role="secondary"),
            ProfileElement(dv=5, dw=1, block_shape="stairs_top", facing_mode="inward", role="trim"),
            ProfileElement(dv=6, dw=1, block_shape="full", facing_mode="none", role="accent"),
            ProfileElement(dv=6, dw=2, block_shape="stairs_top", facing_mode="inward", role="trim"),
            ProfileElement(dv=7, dw=2, block_shape="slab_bottom", facing_mode="none", role="accent"),
        ),
        path_kind="column_loop",
        u0=5,
        v0=0,
        w0=0,
        width=2,
        depth=2,
        roles=palette,
        source_id="motif_d.capital",
    )
    r_d2 = stair_sculpt(
        vol_d,
        frame_d,
        cells=(
            SculptCell(5, 7, 1, kind="stairs", role="accent", facing="west", half="bottom", shape="outer_right"),
            SculptCell(6, 7, 1, kind="stairs", role="accent", facing="east", half="bottom", shape="outer_left"),
        ),
        roles=palette,
        source_id="motif_d.volute",
    )
    comp_d = compose_micro_op_results(r_d1, r_d2, source_id="motif_d")
    before_d = _snapshot_stair_props(vol_d, comp_d.locked_stair_positions)
    linker.apply(vol_d, locked_positions=comp_d.locked_stair_positions)
    assert _snapshot_stair_props(vol_d, comp_d.locked_stair_positions) == before_d
    ev_d = _evaluate_decoration(
        vol_d, build_id=f"pillar2_capital_{host}_{int(mirrored)}",
        ground_y=0, engine=engine,
    )
    assert ev_d.passed, f"柱2(多段曲線柱頭骨格)不合格 host={host} mirror={mirrored}: {ev_d}"


# ---------------------------------------------------------------------------
# 6. 陰性フィクスチャ（検証空振り防止）
# ---------------------------------------------------------------------------


def test_negative_fixtures_detect_all_defects() -> None:
    """locked_positions 省略破壊・浮遊彫刻・クリアランス侵害・背面欠損彫込み・背面欠損陰影溝が確実に検出されることをアサートする。"""
    engine = VerificationEngine()
    linker = AutoStateLinker()

    # 陰性 1: locked_positions を渡さずに AutoStateLinker.apply() すると彫刻階段が破壊される再現確認
    vol_unlock, frame_u, _ = _build_sealed_wall_box(5, 4, host="south", mirrored=False)
    res_u = stair_sculpt(
        vol_unlock,
        frame_u,
        cells=(
            SculptCell(1, 1, 1, kind="stairs", role="trim", facing="north", half="bottom", shape="outer_right"),
            SculptCell(2, 1, 1, kind="stairs", role="trim", facing="north", half="bottom", shape="inner_left"),
        ),
        source_id="neg.unlocked_sculpt",
    )
    before_u = _snapshot_stair_props(vol_unlock, res_u.locked_stair_positions)
    linker.apply(vol_unlock)
    after_u = _snapshot_stair_props(vol_unlock, res_u.locked_stair_positions)
    assert after_u != before_u, "locked_positions 省略時に彫刻階段の shape が破壊されるべきです"
    for pos in res_u.locked_stair_positions:
        assert vol_unlock.get(pos).get("shape") == "straight"  # type: ignore[union-attr]

    # 陰性 2: 浮遊彫刻セル -> UNGROUNDED_COMPONENT 検出
    vol_float, frame_f, _ = _build_sealed_wall_box(5, 4, host="south", mirrored=False)
    stair_sculpt(
        vol_float,
        frame_f,
        cells=(
            SculptCell(2, 2, 4, kind="stairs", role="trim", facing="north", half="bottom", shape="straight"),
        ),
        source_id="neg.floating_sculpt",
    )
    ev_float = _evaluate_decoration(vol_float, build_id="neg_floating", ground_y=0, engine=engine)
    assert not ev_float.passed and ev_float.ungrounded_components > 0, (
        f"浮遊彫刻セルが検出されませんでした: {ev_float}"
    )

    # 陰性 3: クリアランス侵害配置 -> CLEARANCE_INTRUSION 検出
    vol_clr, frame_c, _ = _build_sealed_wall_box(5, 4, host="south", mirrored=False)
    clr = ClearanceReservation(
        owner_id="neg.opening",
        kind="passage",
        bounds=frame_c.to_world_aabb((2, 2), (0, 2), (1, 1)),
    )
    surface_pattern(
        vol_clr,
        frame_c,
        width=5,
        height=4,
        pattern="band",
        period_v=2,
        relief_w=1,
        clearances=(),
        source_id="neg.clearance_intrusion",
    )
    ev_clr = _evaluate_decoration(
        vol_clr, build_id="neg_clearance", ground_y=0, clearances=(clr,), engine=engine
    )
    assert not ev_clr.passed and ev_clr.clearance_intrusions > 0, (
        f"クリアランス侵害が検出されませんでした: {ev_clr}"
    )

    # 陰性 4: 背面欠損彫込み（auto_backing=False） -> 1 マス貫通 SHELL_BREACH 検出
    vol_gap, frame_g, seed_g = _build_sealed_wall_box(5, 4, host="south", mirrored=False)
    relief_recess(
        vol_gap,
        frame_g,
        width=3,
        height=3,
        depth=-1,
        mode="stepped_recess",
        auto_backing=False,
        source_id="neg.unbacked_recess",
    )
    ev_gap = _evaluate_decoration(
        vol_gap,
        build_id="neg_unbacked_recess",
        ground_y=0,
        check_envelope=True,
        interior_seed=seed_g,
        engine=engine,
    )
    assert not ev_gap.passed and ev_gap.shell_breach, (
        f"背面欠損彫込みが検出されませんでした: {ev_gap}"
    )

    # 陰性 5: 背面欠損陰影溝（auto_backing=False で階段/塀の裏打ちなし） -> 非フル不透過気密違反 + SHELL_BREACH 検出
    for g_axis, g_style in (("vertical", "wall"), ("horizontal", "stairs")):
        vol_ng, frame_ng, seed_ng = _build_sealed_wall_box(5, 4, host="south", mirrored=False)
        res_ng = relief_recess(
            vol_ng,
            frame_ng,
            width=3,
            height=2,
            mode="shadow_groove",
            groove_style=g_style,
            groove_axis=g_axis,
            auto_backing=False,
            source_id=f"neg.unbacked_groove.{g_axis}",
        )
        linker.apply(vol_ng, locked_positions=res_ng.locked_stair_positions)
        ev_ng = _evaluate_decoration(
            vol_ng,
            build_id=f"neg_unbacked_groove_{g_axis}",
            ground_y=0,
            check_envelope=True,
            interior_seed=seed_ng,
            engine=engine,
        )
        assert not ev_ng.passed and ev_ng.shell_breach, (
            f"背面欠損陰影溝({g_axis}/{g_style})の気密違反が検出されませんでした: {ev_ng}"
        )
        with pytest.raises(AssertionError):
            _assert_full_opaque_backing(
                vol_ng, frame_ng, u0=0, v0=0, w_back=-1, width=3, height=2
            )


_STRICT = PlacementConstraints(
    survival_obtainable_only=True,
    survival_constructible_only=True,
    normal_placement_only=True,
    survival_state_only=True,
    respect_physics=True,
    use_degrading_blocks=False,
)


def test_vertical_groove_preserves_wall_when_only_backing_is_reserved() -> None:
    volume, frame, seed = _build_sealed_wall_box(5, 4, host="south", mirrored=False)
    wall = frame.to_world(1, 1, 0)
    backing = frame.to_world(1, 1, -1)
    existing = volume.get(wall)
    reservation = ClearanceReservation("interior", "passage", AABB(backing, backing))
    result = relief_recess(
        volume, frame, width=3, height=3, mode="shadow_groove", clearances=(reservation,),
    )
    assert backing in result.skipped_clearance_cells
    assert volume.get(wall) == existing and volume.get(backing) is None
    assert frame.to_world(0, 1, 0) in result.placed_cells
    AutoStateLinker().apply(volume)
    report = _evaluate_decoration(
        volume, build_id="groove_reserved_backing", check_envelope=True,
        interior_seed=seed, clearances=(reservation,),
    )
    assert report.envelope_gaps == 0
    assert not report.shell_breach


def test_groove_keeps_cell_reserved_by_attributes() -> None:
    volume, frame, _ = _build_sealed_wall_box(5, 4, host="south", mirrored=False)
    wall = frame.to_world(1, 1, 0)
    backing = frame.to_world(1, 1, -1)
    attrs = CellAttributes(reserved="passage", owner="interior")
    volume.set(backing, _AIR, attrs)
    existing = volume.get(wall)
    result = relief_recess(volume, frame, width=3, height=3, mode="shadow_groove")
    assert backing in result.skipped_clearance_cells
    assert volume.attributes(backing) == attrs
    assert volume.get(backing) == _AIR
    assert volume.get(wall) == existing


def test_unit_rejects_each_disconnected_component_and_preserves_attributes() -> None:
    index = default_block_index("26.4.1")
    volume = BlockVolume()
    stone = BlockState.of("minecraft:stone_bricks")
    anchor, placed = Vec3(0, 0, 0), Vec3(0, 1, 0)
    volume.set(anchor, stone)
    attrs = CellAttributes(role="accent", face="west", axis_auto=True)
    probe = _UnitProbeVolume(volume)
    probe.set(placed, stone, attrs)
    assert _can_commit_unit(volume, probe.pending, (), index=index)
    floating = Vec3(3, 1, 0), Vec3(4, 1, 0)
    for pos in floating:
        probe.set(pos, stone)
    assert not _can_commit_unit(volume, probe.pending, (), index=index)
    for pos in floating:
        del probe.pending[pos]
    _commit_unit(volume, probe.pending, "accent")
    assert volume.attributes(placed) == attrs

    # セル座標は隣接していても、上下の半ブロックの小口同士は接触しない。
    probe = _UnitProbeVolume(volume)
    probe.set(Vec3(1, 1, 0), BlockState.of("minecraft:stone_brick_slab", type="bottom"))
    probe.set(Vec3(2, 1, 0), BlockState.of("minecraft:stone_brick_slab", type="top"))
    assert not _can_commit_unit(volume, probe.pending, (), index=index)


def test_wall_lantern_requires_a_grounded_bracket() -> None:
    index = default_block_index("26.4.1")
    volume = BlockVolume()
    wall, bracket, lantern = Vec3(0, 2, 0), Vec3(1, 2, 0), Vec3(1, 1, 0)
    volume.set(wall, BlockState.of("minecraft:stone_bricks"))
    probe = _UnitProbeVolume(volume)
    probe.set(bracket, BlockState.of("minecraft:oak_fence"))
    probe.set(lantern, BlockState.of("minecraft:lantern", hanging="true"))
    assert _can_commit_unit(volume, probe.pending, (), index=index)
    volume.set(wall, _AIR)
    assert not _can_commit_unit(volume, probe.pending, (), index=index)


@pytest.mark.parametrize("name", ["iron_chain", "waxed_copper_chain", "waxed_copper_bars", "waxed_copper_grate"])
def test_partial_blocks_are_not_full_wall_support(name: str) -> None:
    index = default_block_index("26.4.1")
    state = BlockState.of(f"minecraft:{name}")
    assert index.get(state.id) is not None
    assert not _is_full_wall_support(state, index)
    assert _is_full_wall_support(BlockState.of("minecraft:stone_bricks"), index)


@pytest.mark.parametrize(
    ("material", "variant"),
    [("stone_bricks", "stone_brick"), ("oak_planks", "oak"),
     ("deepslate_bricks", "deepslate_brick"), ("cut_copper", "waxed_cut_copper")],
)
def test_micro_ops_respect_strict_constraints_after_linking(material: str, variant: str) -> None:
    index = default_block_index("26.4.1")
    volume, frame, _ = _build_sealed_wall_box(9, 7, host="east", mirrored=True)
    block = f"minecraft:{material}"
    roles = dict.fromkeys(("trim", "accent", "secondary"), block)
    options = dict(constraints=_STRICT, index=index)
    results = (
        relief_recess(
            volume, frame, width=2, height=2, mode="shadow_groove", block=block, **options,
        ),
        profile_sweep(
            volume, frame, (ProfileElement(0, 1, "stairs_frame"),), path_kind="rect_frame",
            u0=4, v0=2, width=3, height=3, roles=roles, **options,
        ),
        stair_sculpt(
            volume, frame, (SculptCell(0, 0, 0, shape="outer_left"), SculptCell(1, 0, 0, kind="slab")),
            u0=3, w0=2, roles=roles, **options,
        ),
        surface_pattern(
            volume, frame, width=6, height=2, v0=5, pattern="inlay", inlay_mask=("#+",),
            roles=roles, align="center", **options,
        ),
    )
    for result in results:
        assert result.placed_cells
    states = {pos: volume.get(pos) for result in results for pos in result.placed_cells}
    AutoStateLinker().apply(volume)
    for pos, original in states.items():
        state = volume.get(pos)
        assert state is not None and state == original
        neighbors = {
            face: neighbor for face, delta in DIRECTIONS.items()
            if (neighbor := volume.get(pos + delta)) is not None
        }
        assert _STRICT.allows_candidate(state, index, neighbors=neighbors)
        assert state.get("type") != "double"
        assert not state.id.endswith(("_wall", "_fence", "_bars", "_trapdoor"))
        assert volume.attributes(pos).role is not None
    assert volume.get(frame.to_world(3, 0, 2)).id == f"minecraft:{variant}_stairs"
    assert volume.get(frame.to_world(3, 0, 2)).get("shape") == "straight"


def test_strict_rejects_forbidden_or_unbacked_candidates_and_accepts_explicit_double() -> None:
    index = default_block_index("26.4.1")
    volume, frame, _ = _build_sealed_wall_box(5, 4, host="south", mirrored=False)
    options = dict(constraints=_STRICT, index=index, roles={"trim": "minecraft:oak_planks"})
    for cell in (
        SculptCell(0, 0, 0, kind="trapdoor", open=True),
        SculptCell(0, 0, 0, kind="block", block="minecraft:sand"),
        SculptCell(0, 0, 0, kind="block", block="minecraft:command_block"),
        SculptCell(0, 0, 0, kind="block", block="minecraft:stone[axis=y]"),
    ):
        assert not stair_sculpt(volume, frame, (cell,), w0=2, **options).placed_cells

    backed = stair_sculpt(
        volume, frame, (SculptCell(0, 0, 0, kind="trapdoor", facing="south", open=True),),
        w0=1, **options,
    )
    assert backed.placed_cells == (frame.to_world(0, 0, 1),)
    result = profile_sweep(
        volume, frame, (ProfileElement(0, 1, "slab_double"),), u0=1, **options,
    )
    assert result.placed_cells == (frame.to_world(1, 0, 1),)
    assert volume.get(result.placed_cells[0]).get("type") == "double"


@pytest.mark.parametrize("host", _CARDINALS)
def test_tri_depth_window_corners_are_natural_in_strict_placement(host: str) -> None:
    index = default_block_index("26.4.1")
    volume, frame, _ = _build_sealed_wall_box(5, 5, host=host, mirrored=False)
    volume.geometry_constraints = _STRICT
    part = NormalizedPart(
        source_id="window", part_type="opening.tri_depth_window", host=host, u=0, v=0, w=0,
        size=(5, 5), roles={"trim_stairs": "minecraft:cut_copper_stairs"}, props={},
        structural=False, stage="openings",
    )
    locked: set[Vec3] = set()
    compile_part(volume, part, frame, (5, 5), locked_stairs_out=locked)
    linker = AutoStateLinker()
    for u, v in ((0, 0), (0, 4), (4, 0), (4, 4)):
        inner, outer = frame.to_world(u, v, 0), frame.to_world(u, v, 1)
        assert _is_full_wall_support(volume.get(inner), index)
        state = volume.get(outer)
        assert state is not None and state.id == "minecraft:waxed_cut_copper_stairs"
        assert state.get("shape") == linker.stair_shape(outer, state, volume.get)
        assert outer not in locked
    for pos, state in volume:
        if volume.source_id_at(pos) == part.source_id and not is_air_state(state):
            neighbors = {
                face: neighbor for face, delta in DIRECTIONS.items()
                if (neighbor := volume.get(pos + delta)) is not None
            }
            assert _STRICT.allows_candidate(state, index, neighbors=neighbors)
            assert state.get("type") != "double"
            assert not state.id.endswith(("_wall", "_fence", "_bars", "_trapdoor"))


def test_pattern_centers_complete_units_and_preserves_wood_orientation() -> None:
    volume, frame, _ = _build_sealed_wall_box(8, 2, host="south", mirrored=False)
    preserved = frame.to_world(4, 0, 0)
    attrs = CellAttributes(role="wall", face="south", axis_auto=True)
    volume.set(preserved, BlockState.of("minecraft:oak_wood", axis="x"), attrs)
    opening = frame.to_world(2, 0, 0)
    options = dict(
        width=8, height=1, pattern="inlay", inlay_mask=("#+#",),
        roles={"accent": "minecraft:spruce_wood"},
    )
    result = surface_pattern(
        volume, frame, align="center", clearances=(AABB(opening, opening),), **options,
    )
    assert result.placed_cells == tuple(frame.to_world(u, 0, 0) for u in (4, 5, 6))
    assert result.skipped_clearance_cells == (opening,)
    assert volume.attributes(preserved) == attrs
    assert volume.get(preserved) == BlockState.of("minecraft:spruce_wood", axis="x")
    assert volume.attributes(frame.to_world(5, 0, 0)).role == "secondary"
    assert volume.attributes(frame.to_world(6, 0, 0)).axis_auto
    start = surface_pattern(volume, frame, align="start", **options)
    assert start.placed_cells == tuple(frame.to_world(u, 0, 0) for u in range(6))


def test_centered_diamond_includes_all_four_tips() -> None:
    volume, frame, _ = _build_sealed_wall_box(7, 7, host="south", mirrored=False)
    result = surface_pattern(
        volume, frame, width=7, height=7, pattern="diamond_lattice", period_u=4, align="center",
    )
    assert len(result.placed_cells) == 9
    assert {frame.to_world(u, v, 0) for u, v in ((1, 3), (5, 3), (3, 1), (3, 5))} <= set(
        result.placed_cells
    )
