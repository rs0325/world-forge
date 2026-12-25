"""段階 3（建築部品: 窓・柱・梁・通行アーチの primitives/micro_ops 統合拡張）
自動スイープ評価ハーネス（陽性＋陰性フィクスチャ）。

- 陽性スイープ:
  - 4 部品群（窓群・柱・梁・通行アーチ）× 幅 1..9（柱は 1..2、偶奇すべて）× 高さ 2..7
    × 4 方位 × 左右鏡映（``mirror_local_frame``）× ``MaterialPaletteResolver`` 解決 4 パレット
    （``medieval``, ``gothic``, ``classical``, ``rustic``）× 狭小強制縮退（縮退前/縮退後分離検証）
  - 検証項目: 面接触（``EDGE_OR_POINT_ONLY_CONTACT == 0``）、接地（``UNGROUNDED_COMPONENT == 0``）、
    片持ち（``CANTILEVER_OVERLIMIT == 0``）、採光/通行クリアランス（``CLEARANCE_INTRUSION == 0``）、
    窓背面 6 面 256px 気密（``ENVELOPE_GAP == 0`` + 非フル不透過 BFS 漏洩ゼロ）、
    アーチ両脚の存在と連続接地、``opening.archway`` の ``d == 0.00`` 非閉塞、
    ``compile_authoring_ir`` 上での正常配置、および ``locked_stairs_out`` 上書き整合。
- 陰性フィクスチャ（検証空振り防止）:
  1. 採光 / アーチ通行クリアランス侵入 → ``CLEARANCE_INTRUSION > 0`` で不合格
  2. アーチ片側脚部欠損 → 両脚存在・連続接地検査で不合格
  3. 窓背面裏打ち欠損 → 6 面 256px 気密検査で ``SHELL_BREACH`` 不合格
"""

from __future__ import annotations

from collections import deque
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass

import pytest

from worldforge.blockdata.physical import get_default_physical_shape_registry
from worldforge.ir.auto_state import AutoStateLinker
from worldforge.ir.compiler import compile_authoring_ir
from worldforge.ir.micro_ops import mirror_local_frame
from worldforge.ir.normalizer import make_wall_frame
from worldforge.ir.palette_resolver import PaletteIntent, resolve_material_palette
from worldforge.ir.parts import (
    _block_supports_property,
    _compute_mullion_columns,
    compile_part,
    resolve_part_template,
)
from worldforge.ir.schema import ClearanceReservation, LocalFrame, NormalizedPart, load_parts_catalog
from worldforge.model.block import BlockState
from worldforge.model.transform import DIRECTIONS
from worldforge.model.vec import Vec3
from worldforge.storage.volume import BlockVolume
from worldforge.verify.clearance import ClearanceReservation as VerifyClearance
from worldforge.verify.contact import is_air_state
from worldforge.verify.engine import VerificationEngine, _default_visual_shape_resolver

_CARDINALS: tuple[str, ...] = ("north", "south", "east", "west")
_THEMES: tuple[str, ...] = ("medieval", "gothic", "classical", "rustic")
_ARCH_TYPES: tuple[str, ...] = ("semicircular", "pointed", "segmental")
_WIDTHS_1_TO_9: tuple[int, ...] = tuple(range(1, 10))
_HEIGHTS_2_TO_7: tuple[int, ...] = tuple(range(2, 8))

_AIR = BlockState.of("minecraft:air")
_FULL_FACE_WORD = 0xFFFFFFFFFFFFFFFF
_FULL_OPAQUE_CACHE: dict[BlockState, bool] = {}
_PHYSICAL_SHAPES = get_default_physical_shape_registry()
_RESOLVED_PALETTE_ROLES: dict[str, dict[str, str]] = {}


def _get_palette_roles(theme: str) -> dict[str, str]:
    """``MaterialPaletteResolver`` で解決したテーマ別ロール辞書をキャッシュ取得する。"""
    cached = _RESOLVED_PALETTE_ROLES.get(theme)
    if cached is not None:
        return dict(cached)
    resolved = resolve_material_palette(PaletteIntent(theme=theme))
    roles = dict(resolved.roles)
    roles.setdefault("wall", resolved.wall.primary)
    roles.setdefault("foundation", resolved.foundation.primary)
    roles.setdefault("floor", resolved.floor.primary)
    roles.setdefault("pillar", resolved.decor.pillar)
    roles.setdefault("beam", resolved.decor.beam)
    roles.setdefault("trim_stairs", resolved.decor.trim_stairs)
    roles.setdefault("corbel_stairs", resolved.decor.corbel_stairs)
    roles.setdefault("capital_stairs", resolved.decor.trim_stairs)
    roles.setdefault("arch_stone", resolved.wall.primary)
    roles.setdefault("column_base", resolved.foundation.primary)
    roles.setdefault("keystone", resolved.decor.accent)
    roles.setdefault("impost", resolved.decor.trim)
    roles.setdefault("glazing", "minecraft:glass_pane")
    roles.setdefault("shutter", "minecraft:spruce_trapdoor")
    _RESOLVED_PALETTE_ROLES[theme] = roles
    return dict(roles)


@dataclass(frozen=True, slots=True)
class PartEvalResult:
    """段階 3 部品フィクスチャの統合評価結果（陽性・陰性共用）。"""

    passed: bool
    violation_codes: tuple[str, ...]
    edge_or_point_contacts: int
    ungrounded_components: int
    cantilever_overlimits: int
    clearance_intrusions: int
    envelope_gaps: int
    shell_breach: bool
    piers_valid: bool


def _is_full_opaque_state(state: BlockState | None) -> bool:
    """VisualShape.vis_face16 で 6 面すべて 256px フル不透過ブロックか判定する。"""
    if state is None or is_air_state(state):
        return False
    cached = _FULL_OPAQUE_CACHE.get(state)
    if cached is not None:
        return cached
    vshape = _default_visual_shape_resolver(state, _PHYSICAL_SHAPES)
    is_full = bool(all(int(w) == _FULL_FACE_WORD for w in vshape.vis_face16.flat))
    _FULL_OPAQUE_CACHE[state] = is_full
    return is_full


def _is_glazing_state(state: BlockState | None, expected_glazing_id: str | None = None) -> bool:
    """セルが採光ガラス系ブロック（ガラス板・鉄格子・ガラス等）であるか判定する。"""
    if state is None or is_air_state(state):
        return False
    if expected_glazing_id is not None:
        return state.id == expected_glazing_id
    return (
        state.id.endswith("_pane")
        or state.id.endswith("_glass")
        or state.id in ("minecraft:glass", "minecraft:iron_bars")
    )


def _has_window_shell_breach(
    volume: BlockVolume,
    interior_seed: Vec3,
    *,
    sealed_glazing_positions: Collection[Vec3] = (),
    expected_glazing_id: str | None = None,
) -> bool:
    """6 近傍 BFS で室内シードから非フル不透過セルを経由して外気へ抜けるか判定する。

    窓の採光ガラス開口面（``sealed_glazing_positions``）のみ、実ブロックがガラス系ブロックである場合に
    限り採光閉塞面として許可し、それ以外の全外皮・窓枠背面裏打ちは 6 面 256px フル不透過ブロックを要求する。
    """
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
            if nxt in glazing_set and _is_glazing_state(st, expected_glazing_id):
                continue
            if not _is_full_opaque_state(st):
                visited.add(nxt)
                queue.append(nxt)
    return False


def _check_archway_piers(
    volume: BlockVolume,
    frame: LocalFrame,
    *,
    u0: int,
    v0: int,
    w0: int,
    width: int,
    height: int,
) -> bool:
    """通行アーチ両端脚部（ピア＋起拱受け）の存在・鉛直連続性・基礎接地を直接検査する。"""
    for u_pier in (u0 - 1, u0 + width):
        # 基礎（v0 - 1）へ直接接地していること
        ground_pos = frame.to_world(u_pier, v0 - 1, w0)
        if not _is_full_opaque_state(volume.get(ground_pos)):
            return False
        # v0 .. v0 + height まで全段がフルブロックで連続支持されていること
        for v in range(v0, v0 + height + 1):
            pier_pos = frame.to_world(u_pier, v, w0)
            if not _is_full_opaque_state(volume.get(pier_pos)):
                return False
    return True


def _evaluate_part_fixture(
    volume: BlockVolume,
    *,
    build_id: str,
    ground_y: int = 0,
    clearances: Sequence[ClearanceReservation] = (),
    check_window_airtight: bool = False,
    interior_seed: Vec3 | None = None,
    sealed_glazing_positions: Collection[Vec3] = (),
    expected_glazing_id: str | None = None,
    archway_pier_spec: tuple[LocalFrame, int, int, int, int, int] | None = None,
    engine: VerificationEngine | None = None,
) -> PartEvalResult:
    """陽性・陰性テスト双方で共用する段階 3 統合評価関数。"""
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
    cantilever_cnt = sum(1 for c in codes if c == "CANTILEVER_OVERLIMIT")
    clr_cnt = sum(1 for c in codes if c == "CLEARANCE_INTRUSION")
    gap_cnt = sum(1 for c in codes if c == "ENVELOPE_GAP")

    breach = False
    if check_window_airtight:
        if interior_seed is None or not is_air_state(volume.get(interior_seed)):
            breach = True
            codes.append("SEED_NOT_IN_CAVITY")
        else:
            breach = _has_window_shell_breach(
                volume,
                interior_seed,
                sealed_glazing_positions=sealed_glazing_positions,
                expected_glazing_id=expected_glazing_id,
            )
            if breach:
                codes.append("SHELL_BREACH")

    piers_valid = True
    if archway_pier_spec is not None:
        frame, u0, v0, w0, width, height = archway_pier_spec
        piers_valid = _check_archway_piers(
            volume, frame, u0=u0, v0=v0, w0=w0, width=width, height=height
        )
        if not piers_valid:
            codes.append("ARCHWAY_PIER_MISSING")

    failed = (
        edge_cnt > 0
        or ungrounded_cnt > 0
        or cantilever_cnt > 0
        or clr_cnt > 0
        or (check_window_airtight and (gap_cnt > 0 or breach))
        or not piers_valid
    )
    return PartEvalResult(
        passed=not failed,
        violation_codes=tuple(codes),
        edge_or_point_contacts=edge_cnt,
        ungrounded_components=ungrounded_cnt,
        cantilever_overlimits=cantilever_cnt,
        clearance_intrusions=clr_cnt,
        envelope_gaps=gap_cnt,
        shell_breach=breach,
        piers_valid=piers_valid,
    )


def _make_part(
    part_type: str,
    *,
    host: str,
    u: int,
    v: int,
    w: int = 0,
    size: tuple[int, int] | None = None,
    roles: Mapping[str, str],
    props: Mapping[str, object] | None = None,
    source_id: str = "sweep.part",
    structural: bool = False,
    stage: str = "openings_trims",
) -> NormalizedPart:
    return NormalizedPart(
        source_id=source_id,
        host=host,
        part_type=part_type,
        u=u,
        v=v,
        w=w,
        size=size,
        roles=dict(roles),
        props=dict(props or {}),
        structural=structural,
        stage=stage,
    )


def _build_sealed_window_wall_box(
    part_width: int,
    part_height: int,
    *,
    host: str,
    mirrored: bool,
    wall_block: str,
    margin_u: int = 3,
    margin_v: int = 2,
    box_depth: int = 6,
) -> tuple[BlockVolume, LocalFrame, Vec3, int, int]:
    """窓気密検証用の閉鎖石造ボックス（前面壁 w0 + 枠周囲 6 面 256px 背面裏打ち）を構築する。"""
    vol = BlockVolume()
    wall_state = BlockState.of(wall_block)
    total_u = part_width + margin_u * 2
    total_v = part_height + margin_v * 2

    size_wd = (total_u, box_depth) if host in ("north", "south") else (box_depth, total_u)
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

    # 窓枠（階段の窓台・まぐさ等）の背面 w=-1 に 6 面 256px フル不透過裏打ちを敷設（採光開口は維持）
    for u in range(1, total_u - 1):
        for v in range(1, total_v - 1):
            vol.set(base_frame.to_world(u, v, -1), wall_state, source_id="host.backing")

    frame = mirror_local_frame(base_frame, total_u) if mirrored else base_frame
    seed = base_frame.to_world(total_u // 2, total_v // 2, -(box_depth - 2))
    return vol, frame, seed, total_u, total_v


def _carve_window_backing_glazing(
    volume: BlockVolume,
    frame: LocalFrame,
    *,
    u_lo: int,
    u_hi: int,
    v_lo: int,
    v_hi: int,
    w_back: int = -1,
) -> list[Vec3]:
    """採光開口部のみ背面裏打ちをくり抜き、対応する w0 ガラス/マリオン座標一覧を返す。"""
    glazing_positions: list[Vec3] = []
    for u in range(u_lo, u_hi + 1):
        for v in range(v_lo, v_hi + 1):
            volume.set(frame.to_world(u, v, w_back), _AIR, source_id="host.backing.open")
            glazing_positions.append(frame.to_world(u, v, 0))
    return glazing_positions


def _build_grounded_wall_host(
    host_u: int,
    host_v: int,
    *,
    host: str,
    mirrored: bool,
    wall_block: str,
    foundation_block: str,
) -> tuple[BlockVolume, LocalFrame]:
    """基礎（y=0）＋壁（y=1..host_v）の接地壁ホストを構築する。"""
    vol = BlockVolume()
    wall_st = BlockState.of(wall_block)
    found_st = BlockState.of(foundation_block)
    size_wd = (host_u, 5) if host in ("north", "south") else (5, host_u)
    base_frame = make_wall_frame(host, (0, 0), size_wd, wall_base_y=1)
    for u in range(host_u):
        vol.set(base_frame.to_world(u, -1, 0), found_st, source_id="host.foundation")
        for v in range(host_v):
            vol.set(base_frame.to_world(u, v, 0), wall_st, source_id="host.wall")
    frame = mirror_local_frame(base_frame, host_u) if mirrored else base_frame
    return vol, frame


def _build_ground_pad(
    span_u: int,
    *,
    host: str,
    mirrored: bool,
    foundation_block: str,
) -> tuple[BlockVolume, LocalFrame]:
    """独立柱テスト用の接地基礎パッド（y=0）を構築する。"""
    vol = BlockVolume()
    found_st = BlockState.of(foundation_block)
    size_wd = (span_u, span_u)
    base_frame = make_wall_frame(host, (0, 0), size_wd, wall_base_y=1)
    for u in range(-2, span_u + 2):
        for w in range(-span_u - 2, 3):
            vol.set(base_frame.to_world(u, -1, w), found_st, source_id="host.pad")
    frame = mirror_local_frame(base_frame, span_u) if mirrored else base_frame
    return vol, frame


# ---------------------------------------------------------------------------
# 1. 陽性スイープ: 窓群（幅 1..9 × 高さ 2..7 × 4 方位 × 鏡映 × 4 パレット）
# ---------------------------------------------------------------------------


def test_sweep_windows_all_sizes_orientations_mirrors_and_palettes() -> None:
    """窓 4 種を幅 1..9（偶奇）× 高さ 2..7 × 4 方位 × 鏡映 × 4 パレットでスイープし、
    面接触・接地・片持ち・採光クリアランス・6 面 256px 背面気密・広幅マリオン・縮退分離を検証する。
    """
    catalog = load_parts_catalog()
    engine = VerificationEngine()
    window_types = (
        "opening.shuttered_window",
        "opening.recessed_window",
        "opening.slit_window",
        "opening.arch_window",
    )
    cases = 0

    for w_idx, ptype in enumerate(window_types):
        for width in _WIDTHS_1_TO_9:
            for height in _HEIGHTS_2_TO_7:
                host = _CARDINALS[(w_idx + width + height) % 4]
                mirrored = bool((width + height) % 2)
                theme = _THEMES[(w_idx + width) % 4]
                roles = _get_palette_roles(theme)

                vol, frame, seed, total_u, total_v = _build_sealed_window_wall_box(
                    width,
                    height,
                    host=host,
                    mirrored=mirrored,
                    wall_block=roles["wall"],
                )
                u0 = 3
                v0 = 2
                props: dict[str, object] = {}
                if ptype == "opening.arch_window":
                    props["archType"] = _ARCH_TYPES[(width + height) % 3]

                part = _make_part(
                    ptype,
                    host=host,
                    u=u0,
                    v=v0,
                    size=(width, height),
                    roles=roles,
                    props=props,
                    source_id=f"win.{ptype}.{width}x{height}",
                )
                chosen, eff_size, expected_notices = resolve_part_template(part, (total_u, total_v), catalog)
                locked: set[Vec3] = set()
                clearances, notices = compile_part(
                    vol,
                    part,
                    frame,
                    (total_u, total_v),
                    catalog,
                    locked_stairs_out=locked,
                )
                assert len(notices) == len(expected_notices)
                assert any(c.kind == "daylight" for c in clearances)

                # 縮退前 / 縮退後の期待仕様を明確分離して検証
                if chosen != ptype:
                    assert any(n.code == "PART_DEGRADED" for n in notices)
                else:
                    assert notices == []

                # 採光開口部の背面裏打ちのみ開放し、ガラス列と左右対称マリオン列を独立照合
                glazing_id = roles["glazing"]

                def _verify_rect_window_glazing_and_mullions(
                    u_lo: int,
                    u_hi: int,
                    v_lo: int,
                    v_hi: int,
                    *,
                    expect_mullion: bool,
                ) -> list[Vec3]:
                    expected_mullions = _compute_mullion_columns(
                        u_lo, u_hi, total_width=width, mullion_prop=None
                    )
                    if expect_mullion:
                        assert expected_mullions, f"広幅マリオンが期待されます: {chosen} {width}x{height}"
                        # マリオン列の左右対称性
                        assert all((u_lo + u_hi - m) in expected_mullions for m in expected_mullions)
                    else:
                        assert expected_mullions == frozenset()

                    glass_cols = [u for u in range(u_lo, u_hi + 1) if u not in expected_mullions]
                    assert glass_cols, f"残存ガラス列がありません: {chosen} {width}x{height}"
                    glazing_out: list[Vec3] = []
                    for u in range(u_lo, u_hi + 1):
                        for v in range(v_lo, v_hi + 1):
                            pos = frame.to_world(u, v, 0)
                            st = vol.get(pos)
                            if u in expected_mullions:
                                assert st is not None and not is_air_state(st) and st.id != glazing_id, (
                                    f"マリオン列が非ガラス方立ではありません: u={u} st={st}"
                                )
                            else:
                                assert _is_glazing_state(st, glazing_id), (
                                    f"ガラス列がガラスではありません: u={u} st={st}"
                                )
                                vol.set(frame.to_world(u, v, -1), _AIR, source_id="host.backing.open")
                                glazing_out.append(pos)
                    return glazing_out

                if chosen == "opening.shuttered_window":
                    glazing_cells = _verify_rect_window_glazing_and_mullions(
                        u0 + 1, u0 + width - 2, v0 + 1, v0 + height - 2, expect_mullion=(width >= 5)
                    )
                    # 窓台・まぐさの連続性
                    for u in range(u0 + 1, u0 + width - 1):
                        assert vol.get(frame.to_world(u, v0, 0)) is not None
                        assert vol.get(frame.to_world(u, v0 + height - 1, 0)) is not None
                elif chosen == "opening.recessed_window":
                    v_hi = v0 + height - 2 if height >= 3 else v0 + height - 1
                    glazing_cells = _verify_rect_window_glazing_and_mullions(
                        u0, u0 + width - 1, v0 + 1, v_hi, expect_mullion=(width >= 5)
                    )
                    for u in range(u0, u0 + width):
                        assert vol.get(frame.to_world(u, v0, 0)) is not None
                elif chosen == "opening.slit_window":
                    glazing_cells = _verify_rect_window_glazing_and_mullions(
                        u0, u0 + width - 1, v0, v0 + height - 1, expect_mullion=(width >= 5)
                    )
                else:
                    # opening.arch_window
                    u_in_lo = u0 + 1
                    in_span = max(3, width - 2)
                    u_in_hi = u_in_lo + in_span - 1
                    in_h = max(2, height - 1)
                    expected_arch_mullions = _compute_mullion_columns(
                        u_in_lo, u_in_hi, total_width=width, mullion_prop=None, auto_min_width=7
                    )
                    if width >= 7:
                        assert expected_arch_mullions
                        assert all((u_in_lo + u_in_hi - m) in expected_arch_mullions for m in expected_arch_mullions)
                    glazing_cells = []
                    mullion_hits = 0
                    for u in range(u_in_lo, u_in_hi + 1):
                        for v in range(v0, v0 + in_h):
                            p = frame.to_world(u, v, 0)
                            st = vol.get(p)
                            if _is_glazing_state(st, glazing_id):
                                assert u not in expected_arch_mullions, f"マリオン列がガラスになっています: u={u}"
                                vol.set(frame.to_world(u, v, -1), _AIR, source_id="host.backing.open")
                                glazing_cells.append(p)
                            elif u in expected_arch_mullions and st is not None and not is_air_state(st):
                                mullion_hits += 1
                    assert glazing_cells, f"arch_window にガラスセルがありません: {width}x{height}"
                    if width >= 7:
                        assert mullion_hits > 0, f"広幅 arch_window にマリオンがありません: {width}x{height}"

                ev = _evaluate_part_fixture(
                    vol,
                    build_id=f"win_{chosen}_{width}x{height}_{host}_{int(mirrored)}_{theme}",
                    ground_y=0,
                    clearances=clearances,
                    check_window_airtight=True,
                    interior_seed=seed,
                    sealed_glazing_positions=glazing_cells,
                    expected_glazing_id=glazing_id,
                    engine=engine,
                )
                assert ev.passed, (
                    f"窓スイープ不合格 {ptype}->{chosen} {width}x{height} "
                    f"host={host} mirrored={mirrored} theme={theme}: {ev}"
                )
                cases += 1

    # 4 方位 × 左右鏡映 × 4 パレットの直交スイープ（代表広幅窓）
    for theme in _THEMES:
        roles = _get_palette_roles(theme)
        for host in _CARDINALS:
            for mirrored in (False, True):
                vol, frame, seed, total_u, total_v = _build_sealed_window_wall_box(
                    6, 4, host=host, mirrored=mirrored, wall_block=roles["wall"],
                )
                part = _make_part(
                    "opening.shuttered_window",
                    host=host,
                    u=3,
                    v=2,
                    size=(6, 4),
                    roles=roles,
                    source_id=f"win.ortho.{theme}.{host}.{int(mirrored)}",
                )
                clearances, notices = compile_part(vol, part, frame, (total_u, total_v), catalog)
                assert notices == []
                glazing_cells = []
                for u in (4, 7):
                    for v in (3, 4):
                        pos = frame.to_world(u, v, 0)
                        assert _is_glazing_state(vol.get(pos), roles["glazing"])
                        vol.set(frame.to_world(u, v, -1), _AIR, source_id="host.backing.open")
                        glazing_cells.append(pos)
                for u in (5, 6):
                    for v in (3, 4):
                        st_m = vol.get(frame.to_world(u, v, 0))
                        assert st_m is not None and st_m.id != roles["glazing"]
                ev = _evaluate_part_fixture(
                    vol,
                    build_id=f"win_ortho_{theme}_{host}_{int(mirrored)}",
                    ground_y=0,
                    clearances=clearances,
                    check_window_airtight=True,
                    interior_seed=seed,
                    sealed_glazing_positions=glazing_cells,
                    expected_glazing_id=roles["glazing"],
                    engine=engine,
                )
                assert ev.passed, f"窓直交スイープ不合格 {theme}/{host}/m={mirrored}: {ev}"
                cases += 1

    assert cases == 4 * 9 * 6 + 32


# ---------------------------------------------------------------------------
# 2. 陽性スイープ: 柱 structural.column（幅 1..2 × 高さ 2..7 × 4 方位 × 鏡映 × 4 パレット）
# ---------------------------------------------------------------------------


def test_sweep_structural_column_all_sizes_orientations_mirrors_and_palettes() -> None:
    """``structural.column`` を幅 1..2 × 高さ 2..7 × 4 方位 × 鏡映 × 4 パレットでスイープし、
    礎石・axis='y' 柱身（非対応ブロック axis 禁止）・profile_sweep(column_loop) 柱頭/柱脚整合・
    locked_stairs_out 保持・面接触/接地/片持ち 0 違反を検証する。
    """
    catalog = load_parts_catalog()
    engine = VerificationEngine()
    cases = 0

    for width in (1, 2):
        for height in _HEIGHTS_2_TO_7:
            for host in _CARDINALS:
                for mirrored in (False, True):
                    theme = _THEMES[(width + height + _CARDINALS.index(host)) % 4]
                    roles = _get_palette_roles(theme)
                    vol, frame = _build_ground_pad(
                        9, host=host, mirrored=mirrored, foundation_block=roles["foundation"],
                    )
                    part = _make_part(
                        "structural.column",
                        host=host,
                        u=4,
                        v=0,
                        w=-2,
                        size=(width, height),
                        roles=roles,
                        source_id=f"col.{width}x{height}.{host}.{int(mirrored)}",
                        structural=True,
                        stage="envelope_roof",
                    )
                    locked: set[Vec3] = set()
                    clearances, notices = compile_part(
                        vol, part, frame, (9, height + 2), catalog, locked_stairs_out=locked
                    )
                    assert notices == []
                    assert clearances == []
                    assert locked, "column_loop の柱頭/柱脚階段が locked_stairs_out に含まれていません"

                    # 礎石と柱身の axis 契約確認（非対応ブロックには axis を付与しない）
                    shaft_pos = frame.to_world(4, 1, -2)
                    shaft_state = vol.get(shaft_pos)
                    assert shaft_state is not None
                    if _block_supports_property(shaft_state.id, "axis"):
                        assert shaft_state.get("axis") == "y"
                    else:
                        assert shaft_state.get("axis") is None

                    # AutoStateLinker.apply(..., locked_positions=locked) でマイター階段形状を 100% 保持
                    before_locked = {p: vol.get(p) for p in locked}
                    AutoStateLinker(runtime_shapes=_PHYSICAL_SHAPES).apply(vol, locked_positions=locked)
                    for p, st_before in before_locked.items():
                        assert vol.get(p) == st_before

                    ev = _evaluate_part_fixture(
                        vol,
                        build_id=f"col_{width}x{height}_{host}_{int(mirrored)}_{theme}",
                        ground_y=0,
                        engine=engine,
                    )
                    assert ev.passed, f"柱スイープ不合格 {width}x{height} {host} m={mirrored} {theme}: {ev}"
                    cases += 1

    # 全 4 パレットで非 axis ブロック（stone_bricks 等）の柱身も検証
    for theme in _THEMES:
        roles = _get_palette_roles(theme)
        roles["pillar"] = "minecraft:stone_bricks"
        vol, frame = _build_ground_pad(9, host="south", mirrored=False, foundation_block=roles["foundation"])
        part = _make_part(
            "structural.column",
            host="south",
            u=4,
            v=0,
            w=-2,
            size=(2, 4),
            roles=roles,
            source_id=f"col.nonaxis.{theme}",
            structural=True,
            stage="envelope_roof",
        )
        compile_part(vol, part, frame, (9, 6), catalog)
        st = vol.get(frame.to_world(4, 1, -2))
        assert st is not None and st.id == "minecraft:stone_bricks" and st.get("axis") is None
        cases += 1

    assert cases == 2 * 6 * 4 * 2 + 4


# ---------------------------------------------------------------------------
# 3. 陽性スイープ: 梁 structural.beam（スパン 1..9 × 高さ 2..7 × 4 方位 × 鏡映 × 4 パレット）
# ---------------------------------------------------------------------------


def test_sweep_structural_beam_all_spans_orientations_mirrors_and_palettes() -> None:
    """``structural.beam`` をスパン 1..9 × 高さ 2..7 × 4 方位 × 鏡映 × 4 パレットでスイープし、
    向きに応じた水平 axis 変換・両端 beam_corbel 受け・面接触/接地/片持ち 0 違反を検証する。
    """
    catalog = load_parts_catalog()
    engine = VerificationEngine()
    cases = 0

    for span in _WIDTHS_1_TO_9:
        for height in _HEIGHTS_2_TO_7:
            host = _CARDINALS[(span + height) % 4]
            mirrored = bool((span + height) % 2)
            theme = _THEMES[(span + height) % 4]
            roles = _get_palette_roles(theme)

            host_u = span + 4
            host_v = height + 2
            vol, frame = _build_grounded_wall_host(
                host_u,
                host_v,
                host=host,
                mirrored=mirrored,
                wall_block=roles["wall"],
                foundation_block=roles["foundation"],
            )
            u0 = 2
            v0 = 0
            part = _make_part(
                "structural.beam",
                host=host,
                u=u0,
                v=v0,
                size=(span, height),
                roles=roles,
                source_id=f"beam.{span}x{height}.{host}",
                structural=True,
                stage="envelope_roof",
            )
            locked: set[Vec3] = set()
            clearances, notices = compile_part(
                vol, part, frame, (host_u, host_v), catalog, locked_stairs_out=locked
            )
            assert notices == []
            assert clearances == []
            assert locked, "梁両端の beam_corbel 階段が locked_stairs_out に含まれていません"

            # 向きに応じた水平 axis 変換確認（非対応ブロックは axis=None）
            v_beam = v0 + height - 1
            expected_axis = "x" if host in ("north", "south") else "z"
            for u in range(u0, u0 + span):
                st = vol.get(frame.to_world(u, v_beam, 1))
                assert st is not None
                if _block_supports_property(st.id, "axis"):
                    assert st.get("axis") == expected_axis, f"axis 不一致 host={host}: {st}"
                else:
                    assert st.get("axis") is None

            # 両端 beam_corbel 受けの存在確認
            for u_end in (u0, u0 + span - 1):
                corbel_st = vol.get(frame.to_world(u_end, v_beam - 1, 1))
                assert corbel_st is not None and corbel_st.id.endswith("_stairs") and corbel_st.get("half") == "top"

            ev = _evaluate_part_fixture(
                vol,
                build_id=f"beam_{span}x{height}_{host}_{int(mirrored)}_{theme}",
                ground_y=0,
                engine=engine,
            )
            assert ev.passed, f"梁スイープ不合格 {span}x{height} {host} m={mirrored} {theme}: {ev}"
            cases += 1

    # 4 方位 × 鏡映 × 4 パレットで水平 axis 軸材 (oak_log) の変換を直交検証
    for theme in _THEMES:
        roles = _get_palette_roles(theme)
        roles["beam"] = "minecraft:oak_log"
        for host in _CARDINALS:
            for mirrored in (False, True):
                vol, frame = _build_grounded_wall_host(
                    9, 5, host=host, mirrored=mirrored,
                    wall_block=roles["wall"], foundation_block=roles["foundation"],
                )
                part = _make_part(
                    "structural.beam",
                    host=host,
                    u=2,
                    v=0,
                    size=(5, 3),
                    roles=roles,
                    source_id=f"beam.ortho.{theme}.{host}.{int(mirrored)}",
                    structural=True,
                    stage="envelope_roof",
                )
                compile_part(vol, part, frame, (9, 5), catalog)
                expected_axis = "x" if host in ("north", "south") else "z"
                st = vol.get(frame.to_world(4, 2, 1))
                assert st is not None and st.get("axis") == expected_axis
                ev = _evaluate_part_fixture(
                    vol,
                    build_id=f"beam_ortho_{theme}_{host}_{int(mirrored)}",
                    ground_y=0,
                    engine=engine,
                )
                assert ev.passed
                cases += 1

    assert cases == 9 * 6 + 32


# ---------------------------------------------------------------------------
# 4. 陽性スイープ: 通行アーチ opening.archway（幅 1..9 × 高さ 2..7 × 3曲線種 × 4方位 × 鏡映 × 4パレット）
# ---------------------------------------------------------------------------


def test_sweep_archway_all_sizes_curves_orientations_mirrors_and_palettes() -> None:
    """``opening.archway`` を幅 1..9（幅 1..2 は矩形まぐさ開口へ PART_DEGRADED 縮退）× 高さ 2..7
    × 3 曲線種 × 4 方位 × 鏡映 × 4 パレットでスイープし、両脚存在・連続接地・通行クリアランス・
    面接触/接地/片持ち 0 違反を検証する。
    """
    catalog = load_parts_catalog()
    engine = VerificationEngine()
    cases = 0

    for width in _WIDTHS_1_TO_9:
        for height in _HEIGHTS_2_TO_7:
            arch_type = _ARCH_TYPES[(width + height) % 3]
            host = _CARDINALS[(width + height) % 4]
            mirrored = bool((width + height) % 2)
            theme = _THEMES[(width + height) % 4]
            roles = _get_palette_roles(theme)

            host_u = width + 4
            host_v = height + 2
            vol, frame = _build_grounded_wall_host(
                host_u,
                host_v,
                host=host,
                mirrored=mirrored,
                wall_block=roles["wall"],
                foundation_block=roles["foundation"],
            )
            u0 = 2
            v0 = 0
            part = _make_part(
                "opening.archway",
                host=host,
                u=u0,
                v=v0,
                size=(width, height),
                roles=roles,
                props={"archType": arch_type},
                source_id=f"archway.{width}x{height}.{arch_type}",
            )
            locked: set[Vec3] = set()
            clearances, notices = compile_part(
                vol, part, frame, (host_u, host_v), catalog, locked_stairs_out=locked
            )

            # 縮退前（幅 3..9）と縮退後（幅 1..2 -> opening.rect_archway）を明確分離して検証
            if width <= 2:
                assert any(n.code == "PART_DEGRADED" for n in notices)
                # 縮退後: 全矩形開口が空気のまま開放され、上部に連続まぐさがあること
                for u in range(u0, u0 + width):
                    for v in range(v0, v0 + height):
                        assert is_air_state(vol.get(frame.to_world(u, v, 0)))
                    assert _is_full_opaque_state(vol.get(frame.to_world(u, v0 + height, 0)))
            else:
                assert notices == []
                # 縮退前: 中央列の下段 2 マスが空気のまま通行可能であること
                mid_u = u0 + width // 2
                assert is_air_state(vol.get(frame.to_world(mid_u, v0, 0)))
                assert is_air_state(vol.get(frame.to_world(mid_u, v0 + 1, 0)))

            assert len(clearances) == 1 and clearances[0].kind == "arch_opening"
            ev = _evaluate_part_fixture(
                vol,
                build_id=f"archway_{width}x{height}_{arch_type}_{host}_{int(mirrored)}_{theme}",
                ground_y=0,
                clearances=clearances,
                archway_pier_spec=(frame, u0, v0, 0, width, height),
                engine=engine,
            )
            assert ev.passed, (
                f"通行アーチスイープ不合格 {width}x{height} {arch_type} "
                f"host={host} m={mirrored} {theme}: {ev}"
            )
            cases += 1

    # 3 曲線種 × 4 方位 × 鏡映の直交検証（幅 5 × 高さ 5）
    roles_g = _get_palette_roles("gothic")
    for arch_type in _ARCH_TYPES:
        for host in _CARDINALS:
            for mirrored in (False, True):
                vol, frame = _build_grounded_wall_host(
                    9, 7, host=host, mirrored=mirrored,
                    wall_block=roles_g["wall"], foundation_block=roles_g["foundation"],
                )
                part = _make_part(
                    "opening.archway",
                    host=host,
                    u=2,
                    v=0,
                    size=(5, 5),
                    roles=roles_g,
                    props={"archType": arch_type},
                    source_id=f"archway.ortho.{arch_type}.{host}.{int(mirrored)}",
                )
                clearances, notices = compile_part(vol, part, frame, (9, 7), catalog)
                assert notices == []
                ev = _evaluate_part_fixture(
                    vol,
                    build_id=f"archway_ortho_{arch_type}_{host}_{int(mirrored)}",
                    ground_y=0,
                    clearances=clearances,
                    archway_pier_spec=(frame, 2, 0, 0, 5, 5),
                    engine=engine,
                )
                assert ev.passed
                cases += 1

    assert cases == 9 * 6 + 24


# ---------------------------------------------------------------------------
# 5. 狭小強制縮退（縮退前 vs 縮退後）分離検証・d==0.00 非閉塞・compile_authoring_ir 統合・locked_stairs_out 整合
# ---------------------------------------------------------------------------


def test_narrow_host_degradation_before_and_after_specs() -> None:
    """狭小ホストでの ``PART_DEGRADED`` 強制縮退で、縮退前と縮退後の仕様を別々に検証する。"""
    catalog = load_parts_catalog()
    roles = _get_palette_roles("classical")

    # 1. opening.arch_window: 3x3 以上はアーチ窓（縮退なし）、2x2 は recessed_window へ縮退
    vol_ok, frame_ok = _build_grounded_wall_host(
        9, 6, host="south", mirrored=False, wall_block=roles["wall"], foundation_block=roles["foundation"],
    )
    p_arch_ok = _make_part("opening.arch_window", host="south", u=2, v=1, size=(5, 4), roles=roles, source_id="deg.arch.ok")
    c_ok, n_ok = compile_part(vol_ok, p_arch_ok, frame_ok, (9, 6), catalog)
    assert n_ok == []
    assert any(c.kind == "daylight" for c in c_ok)
    # 縮退前: w0+1 に平滑アーチ枠がある
    assert any(
        vol_ok.get(frame_ok.to_world(u, v, 1)) is not None
        for u in range(2, 7)
        for v in range(1, 5)
    )

    vol_deg, frame_deg = _build_grounded_wall_host(
        4, 4, host="south", mirrored=False, wall_block=roles["wall"], foundation_block=roles["foundation"],
    )
    p_arch_deg = _make_part("opening.arch_window", host="south", u=1, v=1, size=(3, 4), roles=roles, source_id="deg.arch.ng")
    chosen, eff_size, deg_notices = resolve_part_template(p_arch_deg, (2, 2), catalog)
    assert chosen == "opening.recessed_window" and eff_size == (2, 2)
    assert len(deg_notices) == 1 and deg_notices[0].code == "PART_DEGRADED"
    c_deg, n_deg = compile_part(vol_deg, p_arch_deg, frame_deg, (2, 2), catalog)
    assert len(n_deg) == 1 and n_deg[0].code == "PART_DEGRADED"
    assert any(c.kind == "daylight" for c in c_deg)
    # 縮退後 (recessed_window 2x2): v=1 に窓台階段、v=2 にガラス板
    assert vol_deg.get(frame_deg.to_world(1, 1, 0)).id.endswith("_stairs")  # type: ignore[union-attr]
    assert vol_deg.get(frame_deg.to_world(1, 2, 0)).id == roles["glazing"]  # type: ignore[union-attr]

    # 2. opening.archway: 幅 3x3 はアーチ通行開口、幅 2x3 は opening.rect_archway へ縮退
    vol_aw, frame_aw = _build_grounded_wall_host(
        6, 5, host="south", mirrored=False, wall_block=roles["wall"], foundation_block=roles["foundation"],
    )
    p_aw_deg = _make_part("opening.archway", host="south", u=2, v=0, size=(2, 3), roles=roles, source_id="deg.archway")
    c_aw, n_aw = compile_part(vol_aw, p_aw_deg, frame_aw, (6, 5), catalog)
    assert len(n_aw) == 1 and n_aw[0].code == "PART_DEGRADED"
    assert len(c_aw) == 1 and c_aw[0].kind == "arch_opening"
    assert _check_archway_piers(vol_aw, frame_aw, u0=2, v0=0, w0=0, width=2, height=3)


def test_archway_density_zero_never_blocked_by_glazing_and_compile_authoring_ir_integration() -> None:
    """``decoration_density == 0.00`` でも ``opening.archway`` が窓ガラスで閉塞されず、
    ``compile_authoring_ir`` 上で窓・柱・梁・通行アーチが全件正常配置・検証通過することを確認する。
    """
    catalog = load_parts_catalog()
    roles = _get_palette_roles("medieval")

    # 1. compile_part(..., flush_openings=True) で opening.archway（幅 3 と幅 2 縮退）が非閉塞
    for w in (3, 2):
        vol, frame = _build_grounded_wall_host(
            9, 6, host="south", mirrored=False, wall_block=roles["wall"], foundation_block=roles["foundation"],
        )
        part = _make_part("opening.archway", host="south", u=3, v=0, size=(w, 3), roles=roles, source_id=f"flush.aw.{w}")
        clearances, _ = compile_part(vol, part, frame, (9, 6), catalog, flush_openings=True)
        assert len(clearances) == 1 and clearances[0].kind == "arch_opening"
        for u in range(3, 3 + w):
            for v in (0, 1):
                st = vol.get(frame.to_world(u, v, 0))
                assert is_air_state(st), f"密度 0 で通行アーチが閉塞されました (w={w}): {st}"

    # 2. compile_authoring_ir（decorationDensity=0.0 および 0.5）での統合配置確認
    for density in (0.0, 0.5):
        ir = {
            "irVersion": "worldforge.authoring.v1",
            "style": "grand_hall",
            "decorationDensity": density,
            "buildings": [
                {
                    "id": "hall_stage3",
                    "origin": [0, 0],
                    "baseY": 0,
                    "size": [13, 11],
                    "facing": "south",
                    "stories": [
                        {
                            "id": "s1",
                            "height": 6,
                            "parts": [
                                {
                                    "id": "arch_main",
                                    "host": "south",
                                    "type": "opening.archway",
                                    "u": 5,
                                    "v": 0,
                                    "size": [3, 4],
                                },
                                {
                                    "id": "win_east",
                                    "host": "east",
                                    "type": "opening.shuttered_window",
                                    "u": 3,
                                    "v": 1,
                                    "size": [5, 3],
                                },
                                {
                                    "id": "win_west",
                                    "host": "west",
                                    "type": "opening.arch_window",
                                    "u": 3,
                                    "v": 1,
                                    "size": [5, 4],
                                },
                                {
                                    "id": "beam_north",
                                    "host": "north",
                                    "type": "structural.beam",
                                    "u": 3,
                                    "v": 2,
                                    "size": [7, 2],
                                },
                                {
                                    "id": "col_interior",
                                    "host": "floor",
                                    "type": "structural.column",
                                    "u": 4,
                                    "v": 5,
                                    "size": [1, 5],
                                },
                            ],
                        }
                    ],
                    "roof": {"type": "gable", "axis": "x", "overhang": 1, "backing": True},
                }
            ],
        }
        res = compile_authoring_ir(ir)
        # structural.column / structural.beam が envelope_roof 経由でディスパッチ＆構造 ID 登録されること
        beam_sids = {sid for sid in res.structural_source_ids if "beam_north" in sid}
        col_sids = {sid for sid in res.structural_source_ids if "col_interior" in sid}
        assert beam_sids and col_sids

        # 最終ボリューム内に柱・梁・梁受けの実ブロックが存在することを直接アサート
        beam_cells = [(p, st) for p, st in res.volume if res.volume.source_id_at(p) in beam_sids]
        col_cells = [(p, st) for p, st in res.volume if res.volume.source_id_at(p) in col_sids]
        assert any(st.id.endswith("_log") and st.get("axis") == "x" for _, st in beam_cells)
        assert any(st.id.endswith("_stairs") and st.get("half") == "top" for _, st in beam_cells)
        assert any(st.id.endswith("_log") and st.get("axis") == "y" for _, st in col_cells)
        assert any(st.id.endswith("_stairs") for _, st in col_cells)

        # 通行アーチ (south 面 x=6, y=1..2, z=10) が密度 0.0 でも 0.5 でも空気開放であること
        assert is_air_state(res.volume.get(Vec3(6, 1, 10))), f"density={density} でアーチ下段が閉塞"
        assert is_air_state(res.volume.get(Vec3(6, 2, 10))), f"density={density} でアーチ上段が閉塞"

        ev = _evaluate_part_fixture(
            res.volume,
            build_id=f"ir_stage3_d{int(density * 100)}",
            ground_y=0,
            clearances=res.clearances,
        )
        assert ev.passed, f"compile_authoring_ir (density={density}) 不合格: {ev}"


def test_default_arch_window_matches_baseline_70f4095_output() -> None:
    """既定サイズ (3, 4)・既定 props の ``opening.arch_window`` が起点 70f4095 の出力と 100% 一致する回帰テスト。"""
    catalog = load_parts_catalog()
    roles = dict(catalog["styles"]["grand_hall"]["roles"])
    frame = make_wall_frame("south", (0, 0), (11, 7), 1)
    vol = BlockVolume()

    # size=None（既定 defaultSize=[3, 4]）, props={}（既定）
    part = _make_part(
        "opening.arch_window",
        host="south",
        u=2,
        v=1,
        size=None,
        roles=roles,
        props={},
        source_id="arch.default.baseline",
    )
    clearances, notices = compile_part(vol, part, frame, (11, 6), catalog)
    assert notices == []
    # 内周起点 u0+1 (=3), inner_span=3 (x=3..5), inner_h=3 (y=2..4), clear_w=w0+2 (z=8)
    assert len(clearances) == 1 and clearances[0].kind == "daylight"
    assert clearances[0].bounds.min == Vec3(3, 2, 8)
    assert clearances[0].bounds.max == Vec3(5, 4, 8)

    # ガラス面 w0 (z=6): u=3..5 にガラス板（マリオンなし）、リング端 u=2, 6 に石材
    assert vol.get(Vec3(3, 2, 6)).id == "minecraft:glass_pane"  # type: ignore[union-attr]
    assert vol.get(Vec3(4, 2, 6)).id == "minecraft:glass_pane"  # type: ignore[union-attr]
    assert vol.get(Vec3(5, 2, 6)).id == "minecraft:glass_pane"  # type: ignore[union-attr]
    assert vol.get(Vec3(4, 4, 6)).id == "minecraft:glass_pane"  # type: ignore[union-attr]
    assert vol.get(Vec3(2, 2, 6)).id == "minecraft:stone_bricks"  # type: ignore[union-attr]
    assert vol.get(Vec3(6, 2, 6)).id == "minecraft:stone_bricks"  # type: ignore[union-attr]

    # 突出窓台 (v0-1 -> y=1, w0+1 -> z=7): 既定幅 3 (u=2, 3, 4 のみ、u=5, 6 にははみ出さない)
    for x in (2, 3, 4):
        st = vol.get(Vec3(x, 1, 7))
        assert st is not None and st.id == "minecraft:stone_brick_slab" and st.get("type") == "top"
    assert vol.get(Vec3(1, 1, 7)) is None
    assert vol.get(Vec3(5, 1, 7)) is None
    assert vol.get(Vec3(6, 1, 7)) is None


def test_multistory_column_and_beam_respect_story_bounds_and_existing_stairs() -> None:
    """2 階建て＋既設階段の建物で、v 省略の壁面柱・壁面梁および過大高さ床面柱が
    上階床（s2.floor）と既設階段の実体・頭上通行クリアランスを一切侵害しないことを検証する。
    """
    ir = {
        "irVersion": "worldforge.authoring.v1",
        "style": "grand_hall",
        "decorationDensity": 0.0,
        "buildings": [
            {
                "id": "tower_2f",
                "origin": [0, 0],
                "baseY": 0,
                "size": [13, 11],
                "facing": "south",
                "stories": [
                    {
                        "id": "s1",
                        "height": 5,
                        "parts": [
                            {
                                "id": "main_stairs",
                                "host": "floor",
                                "type": "circulation.stairs",
                                "u": 2,
                                "v": 2,
                                "props": {"direction": "east", "width": 1},
                            },
                            {
                                "id": "wall_col_default_v",
                                "host": "south",
                                "type": "structural.column",
                                "u": 3,
                                "size": [1, 4],
                            },
                            {
                                "id": "wall_beam_default_v",
                                "host": "north",
                                "type": "structural.beam",
                                "u": 3,
                                "size": [5, 2],
                            },
                            {
                                "id": "floor_col_tall",
                                "host": "floor",
                                "type": "structural.column",
                                "u": 6,
                                "v": 5,
                                "size": [1, 7],
                            },
                            {
                                "id": "floor_col_near_stairs",
                                "host": "floor",
                                "type": "structural.column",
                                "u": 3,
                                "v": 2,
                                "size": [1, 6],
                            },
                        ],
                    },
                    {
                        "id": "s2",
                        "height": 4,
                        "parts": [],
                    },
                ],
                "roof": {"type": "gable", "axis": "x", "overhang": 1, "backing": True},
            }
        ],
    }
    res = compile_authoring_ir(ir)
    vol = res.volume

    # 1. 上階床 (y=5, 内部 x=1..11, z=1..9) が柱・梁によって 1 セルも上書きされていないこと
    for x in range(1, 12):
        for z in range(1, 10):
            sid = vol.source_id_at(Vec3(x, 5, z))
            assert sid is None or (
                "wall_col_default_v" not in sid
                and "wall_beam_default_v" not in sid
                and "floor_col_tall" not in sid
                and "floor_col_near_stairs" not in sid
            ), f"上階床 (x={x}, y=5, z={z}) が柱/梁で上書きされました: sid={sid}"

    # 2. 既設階段 (main_stairs) の実体セルと頭上 3 マス通行空間が一切侵害されていないこと
    stair_solid_cells = [
        p for p, st in vol
        if (vol.source_id_at(p) or "").endswith("main_stairs") and not is_air_state(st)
    ]
    assert len(stair_solid_cells) >= 5
    stair_step_cells = [p for p in stair_solid_cells if vol.get(p).id.endswith("_stairs")]  # type: ignore[union-attr]
    assert len(stair_step_cells) == 5
    for sp in stair_step_cells:
        for dy in (1, 2, 3):
            head_pos = Vec3(sp.x, sp.y + dy, sp.z)
            assert is_air_state(vol.get(head_pos)), (
                f"既設階段の頭上通行空間が塞がれています: {head_pos} -> {vol.get(head_pos)}"
            )
            sid = vol.source_id_at(head_pos)
            assert sid is None or "floor_col" not in sid, (
                f"既設階段頭上が柱で上書きされました: {head_pos} sid={sid}"
            )

    # 3. v 省略の壁面柱は床側 y=1 から始まり y=4 以下に収まること
    wcol_ys = [p.y for p, _ in vol if "wall_col_default_v" in (vol.source_id_at(p) or "")]
    assert wcol_ys and min(wcol_ys) == 1 and max(wcol_ys) <= 4

    # 4. v 省略の壁面梁は y=4 以下に収まり、梁本体と梁受け階段が実在すること
    wbeam_cells = [(p, st) for p, st in vol if "wall_beam_default_v" in (vol.source_id_at(p) or "")]
    assert wbeam_cells and max(p.y for p, _ in wbeam_cells) <= 4
    assert any(st.id.endswith("_log") and st.get("axis") == "x" for _, st in wbeam_cells)
    assert any(st.id.endswith("_stairs") and st.get("half") == "top" for _, st in wbeam_cells)

    # 5. 過大高さ (7) を指定した床面柱は上階床直下 y=4 で安全停止し実在すること
    fcol_ys = [p.y for p, _ in vol if "floor_col_tall" in (vol.source_id_at(p) or "")]
    assert fcol_ys and min(fcol_ys) == 1 and max(fcol_ys) == 4

    ev = _evaluate_part_fixture(vol, build_id="multistory_bounds_stairs", ground_y=0, clearances=res.clearances)
    assert ev.passed, f"多層柱・梁・階段統合テスト不合格: {ev}"


def test_compile_part_locked_stairs_out_overwrite_reconciliation() -> None:
    """``compile_part(..., locked_stairs_out=...)`` が非階段上書き・非ロック階段上書き・
    ``flush_openings=True`` 早期経路のすべてで旧ロック座標を確実に解除することを検証する。
    """
    catalog = load_parts_catalog()
    roles = _get_palette_roles("medieval")
    vol, frame = _build_ground_pad(9, host="south", mirrored=False, foundation_block=roles["foundation"])

    locked: set[Vec3] = set()
    p_col = _make_part(
        "structural.column",
        host="south",
        u=4,
        v=0,
        w=-2,
        size=(1, 4),
        roles=roles,
        source_id="lock.col",
        structural=True,
        stage="envelope_roof",
    )
    compile_part(vol, p_col, frame, (9, 6), catalog, locked_stairs_out=locked)
    assert locked
    sample_pos = next(iter(locked))
    assert vol.get(sample_pos).id.endswith("_stairs")  # type: ignore[union-attr]

    # 1. 外部からの非階段ブロック上書き後、別部品呼び出しで古いロック座標が除外される
    vol.set(sample_pos, BlockState.of("minecraft:stone_bricks"), source_id="overwrite.block")
    p_slit = _make_part(
        "opening.slit_window",
        host="south",
        u=1,
        v=0,
        size=(1, 2),
        roles=roles,
        source_id="lock.slit",
    )
    compile_part(vol, p_slit, frame, (9, 6), catalog, locked_stairs_out=locked)
    assert sample_pos not in locked

    # 2. 別部品の「非ロック階段」で既存ロック階段座標を上書きした場合も確実にロック解除される
    vol2, frame2 = _build_grounded_wall_host(
        9, 6, host="south", mirrored=False, wall_block=roles["wall"], foundation_block=roles["foundation"],
    )
    locked2: set[Vec3] = set()
    p_beam = _make_part(
        "structural.beam",
        host="south",
        u=3,
        v=1,
        size=(3, 2),
        roles=roles,
        source_id="lock.beam",
        structural=True,
        stage="envelope_roof",
    )
    compile_part(vol2, p_beam, frame2, (9, 6), catalog, locked_stairs_out=locked2)
    # 梁受け階段は (u=3, v=1, w=1) および (u=5, v=1, w=1) にロック登録される
    target_beam_corbel = frame2.to_world(3, 1, 1)
    assert target_beam_corbel in locked2
    # 同一座標へ非ロック階段（recessed_window の窓台 w=1 ではなく w=1 指定で窓台階段を直撃）を上書き
    p_win_overwrite = _make_part(
        "opening.recessed_window",
        host="south",
        u=3,
        v=1,
        w=1,
        size=(2, 2),
        roles=roles,
        source_id="lock.overwrite.nonlocked_stair",
    )
    compile_part(vol2, p_win_overwrite, frame2, (9, 6), catalog, locked_stairs_out=locked2)
    assert vol2.get(target_beam_corbel).id.endswith("_stairs")  # type: ignore[union-attr]
    assert target_beam_corbel not in locked2, "非ロック階段で上書きされた旧ロックが残留しています"

    # 3. flush_openings=True 時の早期分岐（portico_entry / arch_window）でも既存ロックが確実に解除される
    for flush_type in ("opening.portico_entry", "opening.arch_window"):
        vol3, frame3 = _build_grounded_wall_host(
            9, 6, host="south", mirrored=False, wall_block=roles["wall"], foundation_block=roles["foundation"],
        )
        locked3: set[Vec3] = set()
        p_b3 = _make_part(
            "structural.beam",
            host="south",
            u=3,
            v=1,
            size=(3, 2),
            roles=roles,
            source_id=f"lock.flush.beam.{flush_type}",
            structural=True,
            stage="envelope_roof",
        )
        compile_part(vol3, p_b3, frame3, (9, 6), catalog, locked_stairs_out=locked3)
        hit_pos = frame3.to_world(3, 1, 1)
        assert hit_pos in locked3
        p_flush = _make_part(
            flush_type,
            host="south",
            u=2,
            v=0,
            w=1,
            size=(3, 4),
            roles=roles,
            source_id=f"lock.flush.{flush_type}",
        )
        compile_part(vol3, p_flush, frame3, (9, 6), catalog, flush_openings=True, locked_stairs_out=locked3)
        assert hit_pos not in locked3, f"flush_openings=True ({flush_type}) で旧ロック解除が迂回されました"


# ---------------------------------------------------------------------------
# 6. 陰性フィクスチャ 3 種（検証空振り防止）
# ---------------------------------------------------------------------------


def test_negative_clearance_intrusion_daylight_and_archway() -> None:
    """陰性 ①: 採光（daylight）およびアーチ通行（arch_opening）クリアランス侵入を確実に検出する。"""
    catalog = load_parts_catalog()
    roles = _get_palette_roles("medieval")
    engine = VerificationEngine()

    # 1. 窓の daylight クリアランスへブロックを 1 個侵入
    vol_w, frame_w, seed_w, total_u, total_v = _build_sealed_window_wall_box(
        3, 3, host="south", mirrored=False, wall_block=roles["wall"],
    )
    p_win = _make_part("opening.shuttered_window", host="south", u=3, v=2, size=(3, 3), roles=roles, source_id="neg.win")
    clr_w, _ = compile_part(vol_w, p_win, frame_w, (total_u, total_v), catalog)
    glazing_w = _carve_window_backing_glazing(vol_w, frame_w, u_lo=4, u_hi=4, v_lo=3, v_hi=3)
    ev_w_ok = _evaluate_part_fixture(
        vol_w, build_id="neg_win_ok", clearances=clr_w,
        check_window_airtight=True, interior_seed=seed_w, sealed_glazing_positions=glazing_w, engine=engine,
    )
    assert ev_w_ok.passed
    # 採光クリアランスセル (u=4, v=3, w=1) へ石ブロックを注入
    vol_w.set(frame_w.to_world(4, 3, 1), BlockState.of("minecraft:stone_bricks"), source_id="neg.intruder")
    ev_w_ng = _evaluate_part_fixture(
        vol_w, build_id="neg_win_ng", clearances=clr_w,
        check_window_airtight=True, interior_seed=seed_w, sealed_glazing_positions=glazing_w, engine=engine,
    )
    assert not ev_w_ng.passed
    assert ev_w_ng.clearance_intrusions > 0

    # 2. 通行アーチの arch_opening クリアランスへブロックを 1 個侵入
    vol_a, frame_a = _build_grounded_wall_host(
        9, 6, host="south", mirrored=False, wall_block=roles["wall"], foundation_block=roles["foundation"],
    )
    p_aw = _make_part("opening.archway", host="south", u=3, v=0, size=(3, 4), roles=roles, source_id="neg.archway")
    clr_a, _ = compile_part(vol_a, p_aw, frame_a, (9, 6), catalog)
    ev_a_ok = _evaluate_part_fixture(
        vol_a, build_id="neg_aw_ok", clearances=clr_a,
        archway_pier_spec=(frame_a, 3, 0, 0, 3, 4), engine=engine,
    )
    assert ev_a_ok.passed
    vol_a.set(frame_a.to_world(4, 1, 0), BlockState.of("minecraft:stone_bricks"), source_id="neg.intruder")
    ev_a_ng = _evaluate_part_fixture(
        vol_a, build_id="neg_aw_ng", clearances=clr_a,
        archway_pier_spec=(frame_a, 3, 0, 0, 3, 4), engine=engine,
    )
    assert not ev_a_ng.passed
    assert ev_a_ng.clearance_intrusions > 0


def test_negative_archway_single_pier_missing_detected() -> None:
    """陰性 ②: アーチ片側脚部欠損を両脚存在・連続接地検査で確実に検出する。"""
    catalog = load_parts_catalog()
    roles = _get_palette_roles("gothic")
    engine = VerificationEngine()

    vol, frame = _build_grounded_wall_host(
        9, 6, host="south", mirrored=False, wall_block=roles["wall"], foundation_block=roles["foundation"],
    )
    part = _make_part("opening.archway", host="south", u=3, v=0, size=(3, 4), roles=roles, source_id="neg.pier")
    clr, _ = compile_part(vol, part, frame, (9, 6), catalog)

    ev_ok = _evaluate_part_fixture(
        vol, build_id="neg_pier_ok", clearances=clr,
        archway_pier_spec=(frame, 3, 0, 0, 3, 4), engine=engine,
    )
    assert ev_ok.passed and ev_ok.piers_valid

    # 左側脚部ピア (u=2, v=0, w=0) を欠損させる
    vol.set(frame.to_world(2, 0, 0), _AIR, source_id="neg.defect")
    ev_ng = _evaluate_part_fixture(
        vol, build_id="neg_pier_ng", clearances=clr,
        archway_pier_spec=(frame, 3, 0, 0, 3, 4), engine=engine,
    )
    assert not ev_ng.passed
    assert not ev_ng.piers_valid
    assert "ARCHWAY_PIER_MISSING" in ev_ng.violation_codes


def test_negative_window_backing_missing_detected_by_256px_airtight_check() -> None:
    """陰性 ③: 窓背面裏打ち欠損を 6 面 256px 気密検査で確実に検出する。"""
    catalog = load_parts_catalog()
    roles = _get_palette_roles("rustic")
    engine = VerificationEngine()

    vol, frame, seed, total_u, total_v = _build_sealed_window_wall_box(
        3, 3, host="south", mirrored=False, wall_block=roles["wall"],
    )
    part = _make_part("opening.shuttered_window", host="south", u=3, v=2, size=(3, 3), roles=roles, source_id="neg.back")
    clr, _ = compile_part(vol, part, frame, (total_u, total_v), catalog)
    glazing = _carve_window_backing_glazing(vol, frame, u_lo=4, u_hi=4, v_lo=3, v_hi=3)

    ev_ok = _evaluate_part_fixture(
        vol, build_id="neg_back_ok", clearances=clr,
        check_window_airtight=True, interior_seed=seed, sealed_glazing_positions=glazing, engine=engine,
    )
    assert ev_ok.passed and not ev_ok.shell_breach

    # 窓台階段 (u=4, v=2, w=0) の背面裏打ち (u=4, v=2, w=-1) を欠損させる
    vol.set(frame.to_world(4, 2, -1), _AIR, source_id="neg.defect")
    ev_ng = _evaluate_part_fixture(
        vol, build_id="neg_back_ng", clearances=clr,
        check_window_airtight=True, interior_seed=seed, sealed_glazing_positions=glazing, engine=engine,
    )
    assert not ev_ng.passed
    assert ev_ng.shell_breach
    assert "SHELL_BREACH" in ev_ng.violation_codes
