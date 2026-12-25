"""段階 1（基本形状: 曲線・斜面・凹凸・断面）自動スイープ評価ハーネス（陽性＋陰性フィクスチャ）。

- 統一スイープ範囲: 半径・幅 2..15（偶数・奇数すべて）× 勾配/曲率バリエーション × 4 方位
- 陽性評価: VisualShape 16x16 面接触 (EDGE_OR_POINT_ONLY_CONTACT == 0)、接地連結
  (UNGROUNDED_COMPONENT == 0)、閉殻二段サブボクセル気密 (ENVELOPE_GAP == 0 + 空洞シード必須の
  1マス貫通ゼロ)、半ブロック精度の断面プロファイル単調性・期待勾配・期待寸法一致、生成＋検証レイテンシ計測
- 陰性評価: 各カテゴリへ意図的欠損（1マス穴・斜め/部分ピンホール・浮遊セル・辺のみ接触・
  埋没シード空振り検査）を注入し、同一評価関数が確実に違反検出 > 0 を返すことで検証の空振りを防止する。
"""

from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass

import pytest

from worldforge.ir.primitives import (
    eval_curve_profile,
    extrude_profile_section,
    generate_arch,
    generate_cylinder_wall,
    generate_depth_relief,
    generate_disc_floor,
    generate_pitched_plane,
    generate_revolved_shell,
    sample_curve_profile_2d,
)
from worldforge.model.block import BlockState
from worldforge.model.transform import DIRECTIONS
from worldforge.model.vec import Vec3
from worldforge.storage.volume import BlockVolume
from worldforge.verify.contact import is_air_state
from worldforge.verify.engine import VerificationEngine

_CARDINALS: tuple[str, ...] = ("north", "south", "east", "west")
_CW: dict[str, str] = {"north": "east", "east": "south", "south": "west", "west": "north"}
_CCW: dict[str, str] = {"north": "west", "west": "south", "south": "east", "east": "north"}
_OPPOSITE: dict[str, str] = {"north": "south", "south": "north", "east": "west", "west": "east"}
_STONE = BlockState.of("minecraft:stone_bricks")
_AIR = BlockState.of("minecraft:air")
_RADII_AND_WIDTHS: tuple[int, ...] = tuple(range(2, 16))  # 2..15（偶数・奇数すべて）


@dataclass(frozen=True, slots=True)
class ShapeEvaluationResult:
    """単一形状フィクスチャの評価結果（陽性・陰性で共通使用）。"""

    passed: bool
    violation_codes: tuple[str, ...]
    edge_or_point_contacts: int
    ungrounded_components: int
    envelope_gaps: int
    shell_breach: bool
    elapsed_ms: float


def _has_shell_breach(volume: BlockVolume, interior_seed: Vec3) -> bool:
    """6近傍 BFS で室内シード点から外気（バウンディングボックス外）へ抜ける 1マス穴があるか判定する。

    シード点が空気でない場合は空振り防止のため ``ValueError`` を送出する。
    """
    bounds = volume.bounds()
    if bounds is None:
        return True
    if not is_air_state(volume.get(interior_seed)):
        raise ValueError(f"interior_seed は空洞内の空気セルである必要があります: {interior_seed}")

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
            if is_air_state(volume.get(nxt)):
                visited.add(nxt)
                queue.append(nxt)
    return False


def _evaluate_basic_shape(
    volume: BlockVolume,
    *,
    build_id: str,
    ground_y: int = 0,
    check_envelope: bool = False,
    interior_seed: Vec3 | None = None,
    require_cavity: bool = True,
    engine: VerificationEngine | None = None,
) -> ShapeEvaluationResult:
    """陽性・陰性テスト双方で共用する段階 1 統合評価関数。"""
    t0 = time.perf_counter()
    eng = engine or VerificationEngine()
    report = eng.verify(volume, build_id=build_id, revision=1, ground_y=ground_y)

    codes = [v.code for v in report.violations]
    edge_cnt = sum(1 for c in codes if c == "EDGE_OR_POINT_ONLY_CONTACT")
    ungrounded_cnt = sum(1 for c in codes if c == "UNGROUNDED_COMPONENT")
    gap_cnt = sum(1 for c in codes if c == "ENVELOPE_GAP")

    breach = False
    seed_invalid = False
    if check_envelope:
        if interior_seed is None:
            if require_cavity:
                seed_invalid = True
                codes.append("MISSING_INTERIOR_SEED")
        elif not is_air_state(volume.get(interior_seed)):
            seed_invalid = True
            codes.append("SEED_NOT_IN_CAVITY")
        else:
            breach = _has_shell_breach(volume, interior_seed)
            if breach:
                codes.append("SHELL_BREACH")

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    relevant_fail = (
        edge_cnt > 0
        or ungrounded_cnt > 0
        or (check_envelope and (gap_cnt > 0 or breach or seed_invalid))
    )
    return ShapeEvaluationResult(
        passed=not relevant_fail,
        violation_codes=tuple(codes),
        edge_or_point_contacts=edge_cnt,
        ungrounded_components=ungrounded_cnt,
        envelope_gaps=gap_cnt,
        shell_breach=breach,
        elapsed_ms=elapsed_ms,
    )


def _cross(a: Vec3, b: Vec3) -> Vec3:
    return Vec3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x)


def _surface_top_height(pos: Vec3, state: BlockState) -> float:
    """ブロック状態に応じた実際の表面上端高さ（半ブロック精度: y + 0.5 または y + 1.0）を返す。"""
    if state.id.endswith("_slab") and state.get("type") == "bottom":
        return pos.y + 0.5
    return pos.y + 1.0


def _build_sealed_pitched_box(
    width: int,
    run: int,
    *,
    facing: str,
    slope_ratio: tuple[int, int],
    curve: str,
    backing: bool = True,
) -> tuple[BlockVolume, Vec3, list[float]]:
    """裏打ち付き斜面を床・背面壁・両側妻壁で閉じたテスト用閉殻ボックスを構築する。

    Returns ``(volume, interior_seed, surface_heights_by_k)``。
    """
    vol = BlockVolume()
    up_dir = _OPPOSITE[facing]
    up_vec = DIRECTIONS[up_dir]
    lat_vec = DIRECTIONS[_CW[facing]]
    origin = Vec3(0, 2, 0)

    res = generate_pitched_plane(
        vol,
        origin,
        width=width,
        run=run,
        facing=facing,
        slope_ratio=slope_ratio,
        curve=curve,
        backing=backing,
        source_id="sweep.pitched",
    )

    # 列ごとの半ブロック精度表面高さ・最低 y・最高 y を集計
    min_y_by_k: dict[int, int] = {}
    max_y_by_k: dict[int, int] = {}
    surf_top_by_k: dict[int, float] = {}
    u_seen: set[int] = set()
    for pos in res.placed_cells:
        rel = pos - origin
        k = rel.x * up_vec.x + rel.z * up_vec.z
        u = rel.x * lat_vec.x + rel.z * lat_vec.z
        u_seen.add(u)
        st = vol.get(pos)
        assert st is not None
        top_h = _surface_top_height(pos, st)
        if k not in min_y_by_k or pos.y < min_y_by_k[k]:
            min_y_by_k[k] = pos.y
        if k not in max_y_by_k or pos.y > max_y_by_k[k]:
            max_y_by_k[k] = pos.y
        if k not in surf_top_by_k or top_h > surf_top_by_k[k]:
            surf_top_by_k[k] = top_h

    assert u_seen == set(range(width))
    assert set(surf_top_by_k.keys()) == set(range(run))
    surface_heights = [surf_top_by_k[k] for k in range(run)]

    # 床 (y=0) と前面壁 (k=-1)、背面壁 (k=run)、両側妻壁 (u=-1, u=width) で気密閉殻化
    for k in range(-1, run + 1):
        for u in range(-1, width + 1):
            base_xz = origin + (lat_vec * u) + (up_vec * k)
            vol.set(Vec3(base_xz.x, 0, base_xz.z), _STONE, source_id="box.floor")

    top_y = max(max_y_by_k.values())
    for u in range(-1, width + 1):
        p_front = origin + (lat_vec * u) + (up_vec * -1)
        for y in range(1, min_y_by_k[0] + 1):
            vol.set(Vec3(p_front.x, y, p_front.z), _STONE, source_id="box.front")
        p_back = origin + (lat_vec * u) + (up_vec * run)
        for y in range(1, top_y + 1):
            vol.set(Vec3(p_back.x, y, p_back.z), _STONE, source_id="box.back")

    for k in range(run):
        col_top = max_y_by_k[k]
        for u_side in (-1, width):
            p_side = origin + (lat_vec * u_side) + (up_vec * k)
            for y in range(1, col_top + 1):
                vol.set(Vec3(p_side.x, y, p_side.z), _STONE, source_id="box.side")

    seed_xz = origin + (lat_vec * 0) + (up_vec * 0)
    seed = Vec3(seed_xz.x, 1, seed_xz.z)
    return vol, seed, surface_heights


def _build_sealed_wall_box_for_relief(
    wall_width: int,
    wall_height: int,
    *,
    normal: str,
) -> tuple[BlockVolume, Vec3, Vec3]:
    """凹凸プリミティブ検証用の閉鎖石造ボックスを構築し (volume, relief_origin, interior_seed) を返す。"""
    vol = BlockVolume()
    w_axis = DIRECTIONS[normal]
    v_axis = Vec3(0, 1, 0)
    u_axis = _cross(v_axis, w_axis)

    total_u = wall_width + 4
    total_v = wall_height + 2
    box_depth = 6  # w = 0 (前面) .. -5 (背面)

    for u in range(total_u):
        for w in range(0, -box_depth, -1):
            for v in range(total_v + 1):
                is_shell = (
                    v in (0, total_v)
                    or u in (0, total_u - 1)
                    or w in (0, -(box_depth - 1))
                )
                if is_shell:
                    pos = (u_axis * u) + (v_axis * v) + (w_axis * w)
                    vol.set(pos, _STONE, source_id="relief.box")

    relief_origin = (u_axis * 2) + (v_axis * 1) + (w_axis * 0)
    interior_seed = (u_axis * (total_u // 2)) + (v_axis * 1) + (w_axis * -(box_depth - 2))
    return vol, relief_origin, interior_seed


# ---------------------------------------------------------------------------
# 1. 曲線カテゴリ陽性スイープ（2D 曲線プロファイル・円筒閉殻・アーチ・回転体シェル）
# ---------------------------------------------------------------------------


def test_curve_profiles_monotonicity_symmetry_and_arch_unification() -> None:
    """全 2D 曲線プロファイルの単調性・対称性・幅 2..15 の寸法一致および generate_arch との単一離散化を検証する。"""
    profiles = ("semicircular", "pointed", "segmental", "convex", "concave", "linear")
    for prof in profiles:
        vals = [eval_curve_profile(i / 20.0, prof) for i in range(21)]
        assert vals[0] == pytest.approx(1.0, abs=1e-6)
        assert vals[-1] == pytest.approx(0.0, abs=1e-6)
        assert all(vals[i] >= vals[i + 1] - 1e-9 for i in range(20)), f"非単調: {prof}"

        for span in _RADII_AND_WIDTHS:
            rise = max(2, span // 2)
            sym = sample_curve_profile_2d(span, rise, prof, symmetric=True)
            assert len(sym) == span
            assert sym == sym[::-1], f"対称性違反: {prof}, span={span}"
            mid = span // 2
            # 中央へ向かって単調非減少
            assert all(sym[i] <= sym[i + 1] for i in range(mid - (1 if span % 2 == 0 else 0)))
            if span % 2 == 1:
                assert sym[mid] == rise

            mono = sample_curve_profile_2d(span, rise, prof, symmetric=False)
            assert len(mono) == span
            assert mono[-1] == rise
            assert all(mono[i] <= mono[i + 1] for i in range(span - 1)), f"非単調増加: {prof}, span={span}"

    # 既存後方互換＆単一化確認: 半円・幅 4・高さ 5 で端の高さが既存仕様通り 3 に一致し、generate_arch と完全一致
    expected_w4_h5 = sample_curve_profile_2d(4, 5, "semicircular", symmetric=True)
    assert expected_w4_h5[0] == 3 and expected_w4_h5[-1] == 3

    for arch_type in ("semicircular", "pointed", "segmental", "convex", "concave"):
        for span in range(3, 16):
            rise = max(3, (span + 1) // 2 + 1)
            prof_h = sample_curve_profile_2d(span, rise, arch_type, symmetric=True)
            vol = BlockVolume()
            res = generate_arch(
                vol,
                origin=Vec3(0, 0, 0),
                span=span,
                height=rise,
                arch_type=arch_type,
                normal="south",
                smooth_intrados=False,
                source_id="arch.unify",
            )
            carved_by_u: dict[int, int] = {}
            for p in res.carved_cells:
                carved_by_u[p.x] = max(carved_by_u.get(p.x, 0), p.y + 1)
            actual_h = tuple(carved_by_u[u] for u in range(span))
            assert actual_h == prof_h, f"アーチ離散化不一致 {arch_type} span={span}: {actual_h} != {prof_h}"


def test_sweep_cylinder_and_disc_closed_shells_radii_2_to_15() -> None:
    """円筒＋上下円盤の閉殻を半径 2..15（偶数・奇数すべて）でスイープし、全半径で空洞シード必須の気密・面接触 0 違反を検証する。"""
    engine = VerificationEngine()
    t0 = time.perf_counter()
    cases = 0

    for r in _RADII_AND_WIDTHS:
        vol = BlockVolume()
        center = Vec3(0, 0, 0)
        generate_disc_floor(vol, center, radius=r, block=_STONE, source_id="cyl.bottom")
        generate_cylinder_wall(
            vol,
            Vec3(0, 1, 0),
            outer_radius=r,
            thickness=1,
            height=4,
            block=_STONE,
            source_id="cyl.wall",
        )
        generate_disc_floor(vol, Vec3(0, 5, 0), radius=r, block=_STONE, source_id="cyl.top")

        # 半径 2 を含む全半径で (0, 2, 0) が空洞内にあることを必須検証
        ev = _evaluate_basic_shape(
            vol,
            build_id=f"cyl_r{r}",
            ground_y=0,
            check_envelope=True,
            interior_seed=Vec3(0, 2, 0),
            require_cavity=True,
            engine=engine,
        )
        assert ev.passed, f"円筒閉殻 r={r} 不合格: {ev}"
        cases += 1

    elapsed_s = time.perf_counter() - t0
    assert cases == 14
    assert elapsed_s < 20.0, f"円筒スイープ過遅延: {elapsed_s:.2f}s"


def test_sweep_arch_all_curves_widths_3_to_15_and_4_cardinals() -> None:
    """アーチを幅 3..15 × 5 曲線種 × 4 方位で全件スイープし面接触・接地連結 0 違反を検証する。"""
    engine = VerificationEngine()
    arch_types = ("semicircular", "pointed", "segmental", "convex", "concave")
    t0 = time.perf_counter()
    cases = 0

    for span in range(3, 16):
        height = max(3, (span + 1) // 2 + 1)
        for arch_type in arch_types:
            for normal in _CARDINALS:
                vol = BlockVolume()
                generate_arch(
                    vol,
                    origin=Vec3(0, 0, 0),
                    span=span,
                    height=height,
                    thickness=1,
                    arch_type=arch_type,
                    normal=normal,
                    block=_STONE,
                    smooth_intrados=True,
                    source_id=f"arch.{arch_type}.{normal}.{span}",
                )
                ev = _evaluate_basic_shape(
                    vol,
                    build_id=f"arch_{arch_type}_{normal}_{span}",
                    ground_y=0,
                    check_envelope=False,
                    engine=engine,
                )
                assert ev.passed, f"アーチ不合格 span={span} type={arch_type} normal={normal}: {ev}"
                cases += 1

    elapsed_s = time.perf_counter() - t0
    assert cases == 13 * 5 * 4
    assert elapsed_s < 30.0, f"アーチスイープ過遅延: {elapsed_s:.2f}s"


def test_sweep_revolved_shell_radii_2_to_15_profiles_and_steep_steps() -> None:
    """回転体シェルを半径 2..15 × 4 曲線プロファイル＋急段差プロファイル（[5,5,2,2]等）でスイープ検証する。"""
    engine = VerificationEngine()
    t0 = time.perf_counter()
    cases = 0

    for r in _RADII_AND_WIDTHS:
        height = max(5, min(10, r + 2))
        profile_fns = {
            "dome_semicircular": lambda t, rr=r: max(2.0, rr * eval_curve_profile(t * 0.85, "semicircular")),
            "dome_pointed": lambda t, rr=r: max(2.0, rr * eval_curve_profile(t * 0.8, "pointed")),
            "barrel_convex": lambda t, rr=r: max(2.0, rr * (0.75 + 0.25 * math.sin(math.pi * t))),
            "spire_concave": lambda t, rr=r: max(2.0, rr * (0.45 + 0.55 * eval_curve_profile(t, "concave"))),
        }
        for name, fn in profile_fns.items():
            vol = BlockVolume()
            res = generate_revolved_shell(
                vol,
                center=Vec3(0, 0, 0),
                height=height,
                radius_fn=fn,
                thickness=1,
                block=_STONE,
                smooth_profile=True,
                backing=True,
                cap_top=True,
                cap_bottom=True,
                source_id=f"revolved.{name}.r{r}",
            )
            assert len(res.placed_cells) > 0
            ys = {p.y for p in res.placed_cells}
            assert min(ys) == 0 and max(ys) == height - 1

            # 全段 r >= 2.0 なので y=1 中心 (0, 1, 0) は確実に空洞
            ev = _evaluate_basic_shape(
                vol,
                build_id=f"rev_{name}_r{r}",
                ground_y=0,
                check_envelope=True,
                interior_seed=Vec3(0, 1, 0),
                require_cavity=True,
                engine=engine,
            )
            assert ev.passed, f"回転体シェル不合格 {name} r={r}: {ev}"
            cases += 1

    # 急な半径段差プロファイル（監査指摘の [5, 5, 2, 2] を含む）を smooth_profile=False/True 双方で検証
    step_profiles: tuple[tuple[str, tuple[float, ...]], ...] = (
        ("step_down_5_to_2", (5.0, 5.0, 2.0, 2.0)),
        ("step_up_2_to_5", (2.0, 2.0, 5.0, 5.0)),
        ("hourglass_6_3_6", (6.0, 6.0, 3.0, 3.0, 6.0, 6.0)),
        ("lantern_4_2_4", (4.0, 4.0, 2.0, 2.0, 4.0, 4.0)),
    )
    for prof_name, radii_seq in step_profiles:
        for smooth in (False, True):
            vol = BlockVolume()
            generate_revolved_shell(
                vol,
                center=Vec3(0, 0, 0),
                height=len(radii_seq),
                radius_fn=radii_seq,
                thickness=1,
                block=_STONE,
                smooth_profile=smooth,
                backing=True,
                cap_top=True,
                cap_bottom=True,
                source_id=f"revolved.{prof_name}.smooth_{smooth}",
            )
            ev = _evaluate_basic_shape(
                vol,
                build_id=f"rev_{prof_name}_smooth_{smooth}",
                ground_y=0,
                check_envelope=True,
                interior_seed=Vec3(0, 1, 0),
                require_cavity=True,
                engine=engine,
            )
            assert ev.passed, f"回転体急段差不合格 {prof_name} smooth={smooth}: {ev}"
            cases += 1

    elapsed_s = time.perf_counter() - t0
    assert cases == 14 * 4 + 4 * 2
    assert elapsed_s < 40.0, f"回転体シェルスイープ過遅延: {elapsed_s:.2f}s"


# ---------------------------------------------------------------------------
# 2. 斜面カテゴリ陽性スイープ（幅 2..15 × 勾配 1:3〜3:1 × 曲線 3 種 × 4 方位 全 840 件）
# ---------------------------------------------------------------------------


def test_sweep_pitched_plane_slopes_curves_widths_2_to_15_and_4_cardinals() -> None:
    """斜面プリミティブを幅 2..15 × 勾配 1:3〜3:1 × 曲線 3 種 × 4 方位の全 840 件で閉殻気密・面接触・半ブロック単調性・勾配一致を検証する。"""
    engine = VerificationEngine()
    slopes: tuple[tuple[int, int], ...] = ((1, 3), (1, 2), (1, 1), (2, 1), (3, 1))
    curves: tuple[str, ...] = ("linear", "convex", "concave")
    t0 = time.perf_counter()
    cases = 0

    for width in _RADII_AND_WIDTHS:
        run_len = max(4, min(7, width + 1))
        for slope in slopes:
            ratio = slope[0] / slope[1]
            expected_rise = ratio * (run_len - 1)
            mid_heights_by_curve: dict[str, float] = {}
            for curve in curves:
                for facing in _CARDINALS:
                    vol, seed, surf_h = _build_sealed_pitched_box(
                        width=width,
                        run=run_len,
                        facing=facing,
                        slope_ratio=slope,
                        curve=curve,
                        backing=True,
                    )
                    # 半ブロック精度 (0.5 マス) での単調非減少性・開始/終了高さ・期待勾配検証
                    assert surf_h[0] == pytest.approx(3.0, abs=1e-6)
                    assert all(surf_h[i] <= surf_h[i + 1] + 1e-6 for i in range(run_len - 1)), (
                        f"半ブロック逆転検出 w={width} slope={slope} curve={curve} facing={facing}: {surf_h}"
                    )
                    actual_rise = surf_h[-1] - surf_h[0]
                    assert abs(actual_rise - expected_rise) <= 0.5 + 1e-6, (
                        f"勾配誤差超過 w={width} slope={slope} curve={curve}: actual={actual_rise}, expected={expected_rise}"
                    )
                    if facing == "south":
                        mid_heights_by_curve[curve] = surf_h[run_len // 2]

                    ev = _evaluate_basic_shape(
                        vol,
                        build_id=f"pitch_{width}_{slope}_{curve}_{facing}",
                        ground_y=0,
                        check_envelope=True,
                        interior_seed=seed,
                        require_cavity=True,
                        engine=engine,
                    )
                    assert ev.passed, (
                        f"閉殻斜面不合格 w={width} slope={slope} curve={curve} facing={facing}: {ev}"
                    )
                    cases += 1

            # むくり (convex) >= 直線 (linear) >= 反り (concave) の中間高さ順序を検証
            assert mid_heights_by_curve["concave"] <= mid_heights_by_curve["linear"] <= mid_heights_by_curve["convex"]

    elapsed_s = time.perf_counter() - t0
    assert cases == 14 * 5 * 3 * 4
    assert elapsed_s < 90.0, f"斜面スイープ過遅延: {elapsed_s:.2f}s"


# ---------------------------------------------------------------------------
# 3. 凹凸カテゴリ陽性スイープ（張り出し depth>0 / 彫込み depth<0 + 自動裏打ち × 幅 2..15 × 4 方位）
# ---------------------------------------------------------------------------


def test_sweep_depth_relief_widths_2_to_15_and_4_cardinals() -> None:
    """多段張り出し・自動裏打ち彫込みを幅 2..15 × 4 深度 × 4 方位でスイープし気密・面接触 0 違反を検証する。"""
    engine = VerificationEngine()
    t0 = time.perf_counter()
    cases = 0

    for width in _RADII_AND_WIDTHS:
        height = max(2, min(6, width))
        for depth in (-2, -1, 1, 2):
            for normal in _CARDINALS:
                vol, relief_origin, seed = _build_sealed_wall_box_for_relief(
                    wall_width=width,
                    wall_height=height,
                    normal=normal,
                )
                res = generate_depth_relief(
                    vol,
                    origin=relief_origin,
                    width=width,
                    height=height,
                    depth=depth,
                    normal=normal,
                    block=_STONE,
                    stepped=True,
                    auto_backing=True,
                    source_id=f"relief.d{depth}.{normal}.w{width}",
                )
                if depth > 0:
                    assert len(res.placed_cells) > 0 and len(res.carved_cells) == 0
                else:
                    assert len(res.carved_cells) > 0 and len(res.placed_cells) > 0

                ev = _evaluate_basic_shape(
                    vol,
                    build_id=f"relief_w{width}_d{depth}_{normal}",
                    ground_y=0,
                    check_envelope=True,
                    interior_seed=seed,
                    require_cavity=True,
                    engine=engine,
                )
                assert ev.passed, f"凹凸不合格 w={width} d={depth} normal={normal}: {ev}"
                cases += 1

    elapsed_s = time.perf_counter() - t0
    assert cases == 14 * 4 * 4
    assert elapsed_s < 45.0, f"凹凸スイープ過遅延: {elapsed_s:.2f}s"


def test_depth_relief_replaces_partial_block_backing_positive_and_negative() -> None:
    """背面に既存部分ブロック（スラブ/階段）がある壁への彫込みで auto_backing=True が気密補完し、False で検出されることを検証する。"""
    engine = VerificationEngine()
    slab = BlockState.parse("minecraft:stone_brick_slab[type=bottom]")

    # 陽性: 背面 w=-1 にスラブが既設されていても auto_backing=True がフルブロックへ補完し ENVELOPE_GAP == 0
    v_pos, origin_p, seed_p = _build_sealed_wall_box_for_relief(wall_width=3, wall_height=3, normal="south")
    v_pos.set(origin_p + Vec3(1, 1, -1), slab, source_id="existing.partial")
    generate_depth_relief(
        v_pos, origin=origin_p, width=3, height=3, depth=-1, normal="south", auto_backing=True, source_id="relief.pos",
    )
    assert v_pos.get(origin_p + Vec3(1, 1, -1)) == _STONE
    ev_pos = _evaluate_basic_shape(
        v_pos, build_id="relief_partial_back_pos", check_envelope=True, interior_seed=seed_p, require_cavity=True, engine=engine,
    )
    assert ev_pos.passed, f"部分ブロック背面補完不合格: {ev_pos}"

    # 陰性: 背面 w=-1 を全面フルブロック＋中央 1 マスのみスラブとし auto_backing=False で彫込むと ENVELOPE_GAP > 0
    v_neg, origin_n, seed_n = _build_sealed_wall_box_for_relief(wall_width=3, wall_height=3, normal="south")
    for du in range(3):
        for dv in range(3):
            v_neg.set(origin_n + Vec3(du, dv, -1), slab if (du == 1 and dv == 1) else _STONE, source_id="existing.back")
    generate_depth_relief(
        v_neg, origin=origin_n, width=3, height=3, depth=-1, normal="south", auto_backing=False, source_id="relief.neg",
    )
    ev_neg = _evaluate_basic_shape(
        v_neg, build_id="relief_partial_back_neg", check_envelope=True, interior_seed=seed_n, require_cavity=True, engine=engine,
    )
    assert not ev_neg.passed and ev_neg.envelope_gaps > 0


# ---------------------------------------------------------------------------
# 4. 断面押し出しカテゴリ陽性スイープ（直線・L字右折/左折外角/内角・閉ループ・状態回転 × 幅 2..15 × 4 方位）
# ---------------------------------------------------------------------------


def test_sweep_section_extrusion_widths_2_to_15_and_4_cardinals() -> None:
    """2D 断面押し出し（直線・L字右折/左折マイター・閉ループ・Transform状態回転）を幅 2..15 × 4 方位でスイープ検証する。"""
    engine = VerificationEngine()
    t0 = time.perf_counter()
    cases = 0

    # 段付きモールディング断面（階段＋横丸太 axis=x＋方位プロパティ付きフェンス）
    stair_e = BlockState.parse("minecraft:stone_brick_stairs[facing=north,half=top,shape=straight]")
    log_x = BlockState.parse("minecraft:oak_log[axis=x]")
    molding_section = (
        (0, 0, log_x),
        (0, 1, _STONE),
        (1, 0, _STONE),
        (1, 1, stair_e),
    )

    for length in _RADII_AND_WIDTHS:
        for direction in _CARDINALS:
            # A) 直線軸押し出し + Transform.apply_state による axis / facing 回転検証
            vol_str = BlockVolume()
            res_str = extrude_profile_section(
                vol_str,
                molding_section,
                origin=Vec3(0, 0, 0),
                direction=direction,
                length=length,
                source_id=f"extrude.straight.{direction}.l{length}",
            )
            assert len(res_str.placed_cells) == length * len(molding_section)
            log_st = vol_str.get(Vec3(0, 0, 0))
            assert log_st is not None
            expected_axis = "x" if direction in ("east", "west") else "z"
            assert log_st.get("axis") == expected_axis, f"axis 回転不一致 dir={direction}: {log_st}"

            ev_str = _evaluate_basic_shape(
                vol_str,
                build_id=f"extrude_str_{direction}_{length}",
                ground_y=0,
                check_envelope=False,
                engine=engine,
            )
            assert ev_str.passed, f"直線押し出し不合格 dir={direction} len={length}: {ev_str}"
            cases += 1

            # B) L字折れ線（右折・左折双方で外角充填＋内角余剰セルなしを検証）
            arm = max(4, length)
            d1 = DIRECTIONS[direction]
            p0 = Vec3(0, 0, 0)
            p1 = p0 + d1 * arm
            # 左右に縁立ち上がり (v=1) を持つ U 字溝断面で、外角連続充填と内角通路のトリミングを同時検証
            l_section = ((-1, 0), (0, 0), (1, 0), (-1, 1), (1, 1))
            r_in = DIRECTIONS[_CW[direction]]

            for turn_kind, next_dir in (("right", _CW[direction]), ("left", _CCW[direction])):
                d2 = DIRECTIONS[next_dir]
                r_out = DIRECTIONS[_CW[next_dir]]
                p2 = p1 + d2 * arm
                vol_l = BlockVolume()
                res_l = extrude_profile_section(
                    vol_l,
                    l_section,
                    path=[p0, p1, p2],
                    block=_STONE,
                    corner_mode="miter",
                    source_id=f"extrude.l.{turn_kind}.{direction}.l{length}",
                )
                assert len(res_l.placed_cells) > 0
                # 右折時は s=-1 が外角・s=+1 が内角、左折時は s=+1 が外角・s=-1 が内角
                outer_s = -1 if turn_kind == "right" else 1
                inner_s = -outer_s
                outer_corner = p1 + (r_in * outer_s) + (r_out * outer_s)
                assert vol_l.get(outer_corner) == _STONE, f"外角底面欠落 {turn_kind} dir={direction}"
                assert vol_l.get(outer_corner + Vec3(0, 1, 0)) == _STONE, f"外角立上り欠落 {turn_kind} dir={direction}"
                # 内角立ち上がり (v=1) がマイター交点で正しくトリミングされ、L字通路中央へ突き抜けないこと
                inner_overshoot_1 = p1 + (r_in * inner_s) + Vec3(0, 1, 0)
                inner_overshoot_2 = p1 + (r_out * inner_s) + Vec3(0, 1, 0)
                assert vol_l.get(inner_overshoot_1) is None, f"内角余剰1検出 {turn_kind} dir={direction}"
                assert vol_l.get(inner_overshoot_2) is None, f"内角余剰2検出 {turn_kind} dir={direction}"

                ev_l = _evaluate_basic_shape(
                    vol_l,
                    build_id=f"extrude_l_{turn_kind}_{direction}_{length}",
                    ground_y=0,
                    check_envelope=False,
                    engine=engine,
                )
                assert ev_l.passed, f"L字({turn_kind})押し出し不合格 dir={direction} len={length}: {ev_l}"
                cases += 1

            # C) 閉ループ矩形（全 4 角マイター接続）
            if length >= 4:
                d2 = DIRECTIONS[_CW[direction]]
                d3 = DIRECTIONS[_OPPOSITE[direction]]
                p2 = p1 + d2 * arm
                p3 = p2 + d3 * arm
                vol_loop = BlockVolume()
                extrude_profile_section(
                    vol_loop,
                    ((-1, 0), (0, 0), (0, 1)),
                    path=[p0, p1, p2, p3],
                    block=_STONE,
                    corner_mode="miter",
                    closed_loop=True,
                    source_id=f"extrude.loop.{direction}.l{length}",
                )
                ev_loop = _evaluate_basic_shape(
                    vol_loop,
                    build_id=f"extrude_loop_{direction}_{length}",
                    ground_y=0,
                    check_envelope=False,
                    engine=engine,
                )
                assert ev_loop.passed, f"閉ループ押し出し不合格 dir={direction} len={length}: {ev_loop}"
                cases += 1

    # 方位別プロパティ付きフェンスが 4 方位回転で正しく書き換わることを検証
    fence_east = BlockState.parse("minecraft:oak_fence[east=true,north=false,south=false,west=false]")
    for direction, expected_prop in (("east", "east"), ("south", "south"), ("west", "west"), ("north", "north")):
        vol_f = BlockVolume()
        extrude_profile_section(
            vol_f,
            ((0, 0, fence_east),),
            origin=Vec3(0, 0, 0),
            direction=direction,
            length=2,
            source_id=f"extrude.fence.{direction}",
        )
        st_f = vol_f.get(Vec3(0, 0, 0))
        assert st_f is not None and st_f.get(expected_prop) == "true"

    elapsed_s = time.perf_counter() - t0
    assert cases == 14 * 4 * 3 + 12 * 4
    assert elapsed_s < 40.0, f"断面押し出しスイープ過遅延: {elapsed_s:.2f}s"


# ---------------------------------------------------------------------------
# 5. 陰性評価フィクスチャ（検証の空振り防止: 4 カテゴリ × 意図的欠損 + 埋没シード検査）
# ---------------------------------------------------------------------------


def _inject_floating_and_edge_only_defects(vol: BlockVolume, anchor: Vec3) -> tuple[BlockVolume, BlockVolume]:
    """正常ボリュームを複製し、(1) 空中浮遊セル欠損、(2) 辺のみ接触（斜めエッジのみ）欠損の 2 種を返す。"""
    vol_float = BlockVolume()
    vol_edge = BlockVolume()
    for pos, st in vol:
        sid = vol.source_id_at(pos)
        vol_float.set(pos, st, source_id=sid)
        vol_edge.set(pos, st, source_id=sid)

    bounds = vol.bounds()
    assert bounds is not None
    float_pos = Vec3(bounds.max.x + 3, bounds.max.y + 3, bounds.max.z + 3)
    vol_float.set(float_pos, _STONE, source_id="defect.floating")

    edge_pos = anchor + Vec3(1, 1, 0)
    vol_edge.set(edge_pos, _STONE, source_id="defect.edge_only")
    return vol_float, vol_edge


def test_negative_cavity_seed_guard_prevents_false_pass() -> None:
    """陰性[空振り防止]: 閉殻検査でシード未指定・埋没シードが合格扱いにならないことをアサートする。"""
    vol = BlockVolume()
    generate_disc_floor(vol, Vec3(0, 0, 0), radius=3, block=_STONE, source_id="guard.bot")
    generate_cylinder_wall(vol, Vec3(0, 1, 0), outer_radius=3, height=3, block=_STONE, source_id="guard.wall")
    generate_disc_floor(vol, Vec3(0, 4, 0), radius=3, block=_STONE, source_id="guard.top")

    # シード未指定は MISSING_INTERIOR_SEED で不合格
    ev_none = _evaluate_basic_shape(vol, build_id="guard_none", check_envelope=True, interior_seed=None, require_cavity=True)
    assert not ev_none.passed and "MISSING_INTERIOR_SEED" in ev_none.violation_codes

    # 壁上の埋没シードは SEED_NOT_IN_CAVITY で不合格
    ev_solid = _evaluate_basic_shape(vol, build_id="guard_solid", check_envelope=True, interior_seed=Vec3(0, 0, 0), require_cavity=True)
    assert not ev_solid.passed and "SEED_NOT_IN_CAVITY" in ev_solid.violation_codes


def test_negative_fixtures_curve_revolved_shell_detects_all_defects() -> None:
    """陰性[曲線]: 回転体シェルへの 1マス穴・部分ブロックピンホール・浮遊セル・辺のみ接触を確実に不合格判定する。"""
    engine = VerificationEngine()

    def _make_clean() -> BlockVolume:
        v = BlockVolume()
        generate_revolved_shell(
            v,
            center=Vec3(0, 0, 0),
            height=6,
            radius_fn=(5.2, 5.2, 5.2, 4.2, 3.2, 2.2),
            thickness=1,
            block=_STONE,
            smooth_profile=False,
            backing=True,
            cap_top=True,
            cap_bottom=True,
            source_id="neg.curve",
        )
        return v

    clean = _make_clean()
    assert _evaluate_basic_shape(
        clean, build_id="neg_curve_clean", check_envelope=True, interior_seed=Vec3(0, 1, 0), require_cavity=True, engine=engine,
    ).passed

    # 1. 1マス穴（壁厚 1 の y=1 外壁セル (5, 1, 0) を 1 マス除去）
    v_hole = _make_clean()
    v_hole.set(Vec3(5, 1, 0), _AIR, source_id="defect.hole")
    ev_hole = _evaluate_basic_shape(
        v_hole, build_id="neg_curve_hole", check_envelope=True, interior_seed=Vec3(0, 1, 0), require_cavity=True, engine=engine,
    )
    assert not ev_hole.passed and ev_hole.shell_breach

    # 2. 部分ブロックピンホール（外壁 1 マス (5, 1, 0) をハーフブロックへ置換）
    v_pin = _make_clean()
    v_pin.set(Vec3(5, 1, 0), BlockState.parse("minecraft:stone_brick_slab[type=bottom]"), source_id="defect.pinhole")
    ev_pin = _evaluate_basic_shape(
        v_pin, build_id="neg_curve_pin", check_envelope=True, interior_seed=Vec3(0, 1, 0), require_cavity=True, engine=engine,
    )
    assert not ev_pin.passed and ev_pin.envelope_gaps > 0

    # 3. 浮遊セル & 4. 辺のみ接触
    bounds = clean.bounds()
    assert bounds is not None
    top_max_x = max(p.x for p, _ in clean if p.y == bounds.max.y)
    anchor = Vec3(top_max_x, bounds.max.y, 0)
    v_float, v_edge = _inject_floating_and_edge_only_defects(clean, anchor)

    ev_float = _evaluate_basic_shape(v_float, build_id="neg_curve_float", engine=engine)
    assert not ev_float.passed and ev_float.ungrounded_components > 0

    ev_edge = _evaluate_basic_shape(v_edge, build_id="neg_curve_edge", engine=engine)
    assert not ev_edge.passed and ev_edge.edge_or_point_contacts > 0


def test_negative_fixtures_pitched_plane_detects_all_defects() -> None:
    """陰性[斜面]: 裏打ち欠落斜めピンホール・1マス穴・浮遊セル・辺のみ接触を確実に不合格判定する。"""
    engine = VerificationEngine()

    # 1. 斜めピンホール（backing=False）
    v_unbacked, seed, _ = _build_sealed_pitched_box(
        width=5, run=6, facing="south", slope_ratio=(1, 1), curve="linear", backing=False,
    )
    ev_pin = _evaluate_basic_shape(
        v_unbacked, build_id="neg_pitch_unbacked", check_envelope=True, interior_seed=seed, require_cavity=True, engine=engine,
    )
    assert not ev_pin.passed and ev_pin.envelope_gaps > 0

    # 2. 1マス穴
    v_hole, seed_h, _ = _build_sealed_pitched_box(
        width=5, run=6, facing="south", slope_ratio=(1, 1), curve="linear", backing=True,
    )
    hole_xz = (DIRECTIONS[_CW["south"]] * 2) + (DIRECTIONS[_OPPOSITE["south"]] * 2)
    v_hole.set(Vec3(hole_xz.x, 0, hole_xz.z), _AIR, source_id="defect.hole")
    ev_hole = _evaluate_basic_shape(
        v_hole, build_id="neg_pitch_hole", check_envelope=True, interior_seed=seed_h, require_cavity=True, engine=engine,
    )
    assert not ev_hole.passed and ev_hole.shell_breach

    # 3. 浮遊セル & 4. 辺のみ接触
    v_clean, _, _ = _build_sealed_pitched_box(
        width=5, run=6, facing="south", slope_ratio=(1, 1), curve="linear", backing=True,
    )
    bounds = v_clean.bounds()
    assert bounds is not None
    anchor = Vec3(bounds.max.x, bounds.max.y, bounds.min.z)
    v_float, v_edge = _inject_floating_and_edge_only_defects(v_clean, anchor)

    ev_float = _evaluate_basic_shape(v_float, build_id="neg_pitch_float", engine=engine)
    assert not ev_float.passed and ev_float.ungrounded_components > 0

    ev_edge = _evaluate_basic_shape(v_edge, build_id="neg_pitch_edge", engine=engine)
    assert not ev_edge.passed and ev_edge.edge_or_point_contacts > 0


def test_negative_fixtures_depth_relief_detects_all_defects() -> None:
    """陰性[凹凸]: 裏打ちなし彫込み貫通(1マス穴)・部分ブロックピンホール・浮遊セル・辺のみ接触を確実に不合格判定する。"""
    engine = VerificationEngine()

    # 1. 裏打ちなし彫込み (auto_backing=False) による壁貫通 1 マス穴
    v_breach, origin, seed = _build_sealed_wall_box_for_relief(wall_width=3, wall_height=3, normal="south")
    generate_depth_relief(
        v_breach, origin=origin, width=3, height=3, depth=-1, normal="south", auto_backing=False, source_id="defect.recess",
    )
    ev_breach = _evaluate_basic_shape(
        v_breach, build_id="neg_relief_breach", check_envelope=True, interior_seed=seed, require_cavity=True, engine=engine,
    )
    assert not ev_breach.passed and ev_breach.shell_breach

    # 2. 背面裏打ちの 1 マスをハーフブロックへ置換したサブボクセルピンホール
    v_pin, origin2, seed2 = _build_sealed_wall_box_for_relief(wall_width=3, wall_height=3, normal="south")
    generate_depth_relief(
        v_pin, origin=origin2, width=3, height=3, depth=-1, normal="south", auto_backing=True, source_id="neg.relief",
    )
    v_pin.set(origin2 + Vec3(1, 1, -1), BlockState.parse("minecraft:stone_brick_slab[type=bottom]"), source_id="defect.pinhole")
    ev_pin = _evaluate_basic_shape(
        v_pin, build_id="neg_relief_pin", check_envelope=True, interior_seed=seed2, require_cavity=True, engine=engine,
    )
    assert not ev_pin.passed and ev_pin.envelope_gaps > 0

    # 3. 浮遊セル & 4. 辺のみ接触
    v_clean, origin3, _ = _build_sealed_wall_box_for_relief(wall_width=3, wall_height=3, normal="south")
    generate_depth_relief(
        v_clean, origin=origin3, width=3, height=3, depth=2, normal="south", source_id="neg.relief.clean",
    )
    bounds = v_clean.bounds()
    assert bounds is not None
    anchor = Vec3(bounds.max.x, bounds.max.y, bounds.min.z)
    v_float, v_edge = _inject_floating_and_edge_only_defects(v_clean, anchor)

    ev_float = _evaluate_basic_shape(v_float, build_id="neg_relief_float", engine=engine)
    assert not ev_float.passed and ev_float.ungrounded_components > 0

    ev_edge = _evaluate_basic_shape(v_edge, build_id="neg_relief_edge", engine=engine)
    assert not ev_edge.passed and ev_edge.edge_or_point_contacts > 0


def test_negative_fixtures_section_extrusion_detects_all_defects() -> None:
    """陰性[断面]: 浮遊セル・辺のみ接触・押し出し閉殻チューブへの1マス穴/部分ブロックピンホールを確実に不合格判定する。"""
    engine = VerificationEngine()

    vol = BlockVolume()
    extrude_profile_section(
        vol,
        ((0, 0), (0, 1), (1, 0), (1, 1)),
        origin=Vec3(0, 0, 0),
        direction="east",
        length=6,
        block=_STONE,
        source_id="neg.extrude",
    )
    assert _evaluate_basic_shape(vol, build_id="neg_extrude_clean", engine=engine).passed

    # 1. 浮遊セル & 2. 辺のみ接触
    bounds = vol.bounds()
    assert bounds is not None
    anchor = Vec3(bounds.max.x, bounds.max.y, bounds.min.z)
    v_float, v_edge = _inject_floating_and_edge_only_defects(vol, anchor)

    ev_float = _evaluate_basic_shape(v_float, build_id="neg_extrude_float", engine=engine)
    assert not ev_float.passed and ev_float.ungrounded_components > 0

    ev_edge = _evaluate_basic_shape(v_edge, build_id="neg_extrude_edge", engine=engine)
    assert not ev_edge.passed and ev_edge.edge_or_point_contacts > 0

    # 3. 押し出し閉殻チューブに 1 マス穴 / 部分ブロックピンホールを注入
    tube_section = (
        (-1, 0), (0, 0), (1, 0),
        (-1, 1), (1, 1),
        (-1, 2), (0, 2), (1, 2),
    )
    vol_tube = BlockVolume()
    extrude_profile_section(
        vol_tube, tube_section, origin=Vec3(0, 0, 0), direction="east", length=6, block=_STONE, source_id="neg.tube",
    )
    for x in (0, 5):
        vol_tube.set(Vec3(x, 1, 0), _STONE, source_id="neg.tube.cap")
    assert _evaluate_basic_shape(
        vol_tube, build_id="neg_tube_clean", check_envelope=True, interior_seed=Vec3(2, 1, 0), require_cavity=True, engine=engine,
    ).passed

    vol_tube_pin = BlockVolume()
    for p, s in vol_tube:
        vol_tube_pin.set(p, s, source_id=vol_tube.source_id_at(p))
    vol_tube_pin.set(Vec3(2, 1, 1), BlockState.parse("minecraft:stone_brick_slab[type=bottom]"), source_id="defect.pinhole")
    ev_tpin = _evaluate_basic_shape(
        vol_tube_pin, build_id="neg_tube_pin", check_envelope=True, interior_seed=Vec3(2, 1, 0), require_cavity=True, engine=engine,
    )
    assert not ev_tpin.passed and ev_tpin.envelope_gaps > 0

    vol_tube.set(Vec3(2, 1, 1), _AIR, source_id="defect.hole")
    ev_thole = _evaluate_basic_shape(
        vol_tube, build_id="neg_tube_hole", check_envelope=True, interior_seed=Vec3(2, 1, 0), require_cavity=True, engine=engine,
    )
    assert not ev_thole.passed and ev_thole.shell_breach
