"""WF-31: Stage 0 造成検証ゲート（敷地造成・石垣擁壁・高床基礎の決定論的検証）。

``GradingResult`` と自然標高マップ ``natural_heightmap`` に対し、以下の 4 種の欠陥を
検出し、既存 ``ViolationReport``（``V1..`` バッジ＋``SuggestedCamera`` 自動付与）と
完全互換なレポートを返す:

- ``UNGROUNDED_FOUNDATION``: 建物床・基礎・擁壁底面が自然固体地盤へ 100% 接地していない浮遊・空洞。
- ``ARTIFICIAL_CLIFF_SEAM``: 宣言された擁壁外で造成境界に不自然な垂直切土/盛土断崖が残存。
- ``RETAINING_WALL_GAP``: 擁壁背面の裏込め欠落や擁壁自体の非連結・不安定。
- ``STILT_PIER_UNGROUNDED``: 高床束柱が自然固体地盤（水中含む）へ到達せず空中/水中で浮遊。
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from worldforge.contracts.types import ViolationItem, ViolationReport
from worldforge.ir.grading import (
    SOURCE_ID_CUT_FILL,
    SOURCE_ID_RETAINING_WALL,
    SOURCE_ID_STILTS,
    GradingResult,
    SurfaceHeightmap,
    is_solid_ground_block,
    is_structural_solid_block,
)
from worldforge.model.errors import WorldForgeError
from worldforge.model.transform import DIRECTIONS
from worldforge.model.vec import AABB, Vec3
from worldforge.storage._export_utils import DEFAULT_MINECRAFT_VERSION
from worldforge.storage.volume import Volume
from worldforge.verify.engine import suggest_camera_for_violation

_GRADING_CODE_ORDER: dict[str, int] = {
    "UNGROUNDED_FOUNDATION": 0,
    "ARTIFICIAL_CLIFF_SEAM": 1,
    "RETAINING_WALL_GAP": 2,
    "STILT_PIER_UNGROUNDED": 3,
}

_CARDINAL_4: tuple[tuple[int, int], ...] = ((0, -1), (0, 1), (-1, 0), (1, 0))


def _resolve_natural_heightmap(
    natural_heightmap: np.ndarray | SurfaceHeightmap,
    grading_result: GradingResult,
) -> np.ndarray:
    if isinstance(natural_heightmap, SurfaceHeightmap):
        hmap = natural_heightmap.heights
    else:
        hmap = np.asarray(natural_heightmap, dtype=np.int32)
    if hmap.ndim != 2:
        raise WorldForgeError(
            f"natural_heightmap は 2D 配列である必要があります: shape={hmap.shape}"
        )
    if hmap.shape != grading_result.heightmap.shape:
        raise WorldForgeError(
            f"natural_heightmap の形状 {hmap.shape} が造成結果 {grading_result.heightmap.shape} と一致しません"
        )
    return hmap


def _is_non_air_cell(volume: Volume, pos: Vec3) -> bool:
    state = volume.get(pos)
    if state is None:
        return False
    return state.id.partition(":")[2] not in ("air", "cave_air", "void_air")


def _detect_ungrounded_foundation(
    result: GradingResult,
    natural_h: np.ndarray,
    building_volume: Volume | None,
) -> list[ViolationItem]:
    """建物床・基礎・擁壁底面の自然固体地盤への 100% 接地を検証する。"""
    vol = result.volume
    ox, oz, min_y = result.origin_x, result.origin_z, result.min_y
    pad_y = result.pad_y
    violations: list[ViolationItem] = []

    # 1. パッド・基礎直下の空洞/浮遊チェック（cut_and_fill / retaining_wall）
    bad_foundation: list[Vec3] = []
    if result.strategy in ("cut_and_fill", "retaining_wall"):
        for x, z in sorted(result.footprint_cells):
            lx, lz = x - ox, z - oz
            nat = int(natural_h[lz, lx])
            top_pos = Vec3(x, pad_y, z)
            if not is_structural_solid_block(vol.get(top_pos)):
                bad_foundation.append(top_pos)
                continue
            # 自然地盤（および少なくとも pad_y - 1）から pad_y までの鉛直連続性
            check_bot = max(min_y, min(nat, pad_y - 1))
            for y in range(check_bot, pad_y + 1):
                p = Vec3(x, y, z)
                if not is_structural_solid_block(vol.get(p)):
                    bad_foundation.append(p)
                    break
    else:
        # stilts: foundation_contact_cells 自体が固体で存在すること
        for pos in sorted(result.foundation_contact_cells, key=lambda p: (p.y, p.z, p.x)):
            if not is_structural_solid_block(vol.get(pos)):
                bad_foundation.append(pos)

    if bad_foundation:
        ordered = tuple(sorted(set(bad_foundation), key=lambda p: (p.y, p.z, p.x)))
        bounds = AABB.from_points(ordered)
        assert bounds is not None
        violations.append(
            ViolationItem(
                violation_id="ungrounded_foundation_pad",
                badge="V1",
                code="UNGROUNDED_FOUNDATION",
                severity="error",
                source_id=SOURCE_ID_CUT_FILL,
                bounds=bounds,
                cells=ordered,
                message=(
                    f"建物基礎・パッド直下に自然固体地盤へ接地していない浮遊/空洞セルが "
                    f"{len(ordered)} 箇所検出されました。"
                ),
            )
        )

    # 2. 建物 Volume が明示された場合、最下層セルの支持を確認
    if building_volume is not None:
        b_bounds = building_volume.bounds()
        if b_bounds is not None:
            b_min_y = b_bounds.min.y
            bad_bldg: list[Vec3] = []
            stilt_girders_xz = {
                (p.x, p.z)
                for p in result.foundation_contact_cells
                if is_structural_solid_block(vol.get(p))
            }
            for pos, state in building_volume:
                if not is_structural_solid_block(state):
                    continue
                if pos.y != b_min_y:
                    continue
                below = Vec3(pos.x, pos.y - 1, pos.z)
                if is_structural_solid_block(vol.get(below)):
                    continue
                if result.strategy == "stilts" and pos.y == pad_y + 1:
                    # 高床床スパンは最寄り貫梁/束柱から水平距離 2 以内なら支持済み
                    if stilt_girders_xz:
                        min_d = min(
                            abs(pos.x - gx) + abs(pos.z - gz) for gx, gz in stilt_girders_xz
                        )
                        if min_d <= 2:
                            continue
                bad_bldg.append(pos)

            if bad_bldg:
                ordered = tuple(sorted(set(bad_bldg), key=lambda p: (p.y, p.z, p.x)))
                bounds = AABB.from_points(ordered)
                assert bounds is not None
                violations.append(
                    ViolationItem(
                        violation_id="ungrounded_foundation_building",
                        badge="V1",
                        code="UNGROUNDED_FOUNDATION",
                        severity="error",
                        source_id=SOURCE_ID_CUT_FILL,
                        bounds=bounds,
                        cells=ordered,
                        message=(
                            f"建物最下層（y={b_min_y}）に基礎・地盤支持のない浮遊セルが "
                            f"{len(ordered)} 箇所検出されました。"
                        ),
                    )
                )

    # 3. 擁壁底面の自然地盤接地チェック
    if result.retaining_wall_cells:
        wall_cols: dict[tuple[int, int], list[int]] = defaultdict(list)
        for p in result.retaining_wall_cells:
            wall_cols[(p.x, p.z)].append(p.y)

        bad_wall_base: list[Vec3] = []
        for (x, z), ys in sorted(wall_cols.items()):
            lx, lz = x - ox, z - oz
            if not (0 <= lx < natural_h.shape[1] and 0 <= lz < natural_h.shape[0]):
                continue
            nat = int(natural_h[lz, lx])
            # 実際に存在する最下セルを確認
            present_ys = [y for y in sorted(ys) if is_structural_solid_block(vol.get(Vec3(x, y, z)))]
            if not present_ys:
                bad_wall_base.append(Vec3(x, min(ys), z))
                continue
            y_bot = present_ys[0]
            # 自然地盤より上に浮いている、または直下に自然固体がない場合
            if y_bot > nat + 1:
                bad_wall_base.append(Vec3(x, y_bot, z))
            elif y_bot > min_y and not is_structural_solid_block(vol.get(Vec3(x, y_bot - 1, z))):
                bad_wall_base.append(Vec3(x, y_bot, z))

        if bad_wall_base:
            ordered = tuple(sorted(set(bad_wall_base), key=lambda p: (p.y, p.z, p.x)))
            bounds = AABB.from_points(ordered)
            assert bounds is not None
            violations.append(
                ViolationItem(
                    violation_id="ungrounded_foundation_retaining_wall",
                    badge="V1",
                    code="UNGROUNDED_FOUNDATION",
                    severity="error",
                    source_id=SOURCE_ID_RETAINING_WALL,
                    bounds=bounds,
                    cells=ordered,
                    message=(
                        f"石垣擁壁の底面が自然固体地盤へ接地・根入れされていない箇所が "
                        f"{len(ordered)} 列検出されました。"
                    ),
                )
            )

    return violations


def _extract_actual_terrain_heights(
    result: GradingResult,
    natural_h: np.ndarray,
) -> np.ndarray:
    """Volume の実セルから建物・擁壁・束柱を除いた造成後地表固体高さを抽出する。"""
    sz, sx = natural_h.shape
    ox, oz, min_y = result.origin_x, result.origin_z, result.min_y
    pad_y = result.pad_y
    wall_cells = result.retaining_wall_cells
    stilt_cells = result.stilt_cells
    veg_cells = result.vegetation_cells

    actual = np.full((sz, sx), min_y - 1, dtype=np.int32)
    vol = result.volume

    for pos, state in vol:
        lx = pos.x - ox
        lz = pos.z - oz
        if not (0 <= lx < sx and 0 <= lz < sz):
            continue
        if pos in wall_cells or pos in stilt_cells or pos in veg_cells:
            continue
        # 建物本体（pad_y + 1 以上のパッド上セルや建物 sourceId）は地盤高さに含めない
        if (pos.x, pos.z) in result.pad_cells and pos.y > pad_y:
            continue
        sid = vol.source_id_at(pos)
        if sid is not None and not (sid.startswith("terrain.") or sid.startswith("site.grading.")):
            continue
        if is_solid_ground_block(state):
            if pos.y > actual[lz, lx]:
                actual[lz, lx] = pos.y

    return actual


def _detect_artificial_cliff_seam(
    result: GradingResult,
    natural_h: np.ndarray,
    *,
    max_natural_step: int,
) -> list[ViolationItem]:
    """宣言された擁壁外で造成境界に不自然な垂直切土/盛土断崖が残っていないか検査する。"""
    sz, sx = natural_h.shape
    ox, oz = result.origin_x, result.origin_z
    actual_h = _extract_actual_terrain_heights(result, natural_h)

    # 擁壁列（および控え壁）は意図的な段差として除外
    wall_xz = {(p.x, p.z) for p in result.retaining_wall_cells}
    stilt_xz = {(p.x, p.z) for p in result.stilt_cells}
    pad_cells = result.pad_cells

    cliff_cells: set[Vec3] = set()
    for lz in range(sz):
        wz = oz + lz
        for lx in range(sx):
            wx = ox + lx
            if (wx, wz) in wall_xz or (wx, wz) in stilt_xz:
                continue
            ah = int(actual_h[lz, lx])
            nh = int(natural_h[lz, lx])
            a_changed = (ah != nh) or ((wx, wz) in pad_cells)

            for dx, dz in ((1, 0), (0, 1)):
                nlx, nlz = lx + dx, lz + dz
                if not (0 <= nlx < sx and 0 <= nlz < sz):
                    continue
                nwx, nwz = ox + nlx, oz + nlz
                if (nwx, nwz) in wall_xz or (nwx, nwz) in stilt_xz:
                    continue
                bah = int(actual_h[nlz, nlx])
                bnh = int(natural_h[nlz, nlx])
                b_changed = (bah != bnh) or ((nwx, nwz) in pad_cells)
                if not (a_changed or b_changed):
                    continue

                step = abs(ah - bah)
                nat_step = abs(nh - bnh)
                if step > max_natural_step and step > nat_step:
                    if ah >= bah:
                        cliff_cells.add(Vec3(wx, ah, wz))
                    else:
                        cliff_cells.add(Vec3(nwx, bah, nwz))

    if not cliff_cells:
        return []

    ordered = tuple(sorted(cliff_cells, key=lambda p: (p.y, p.z, p.x)))
    bounds = AABB.from_points(ordered)
    assert bounds is not None
    return [
        ViolationItem(
            violation_id="artificial_cliff_seam_1",
            badge="V1",
            code="ARTIFICIAL_CLIFF_SEAM",
            severity="error",
            source_id=SOURCE_ID_CUT_FILL,
            bounds=bounds,
            cells=ordered,
            message=(
                f"宣言された擁壁外の造成境界に許容段差（{max_natural_step} マス）を超える"
                f"不自然な垂直断崖が {len(ordered)} 箇所検出されました。"
            ),
        )
    ]


def _detect_retaining_wall_gap(
    result: GradingResult,
    natural_h: np.ndarray,
) -> list[ViolationItem]:
    """擁壁背面の裏込め欠落および擁壁自体の鉛直途切れ・孤立を検出する。"""
    if not result.retaining_wall_cells:
        return []

    vol = result.volume
    ox, oz = result.origin_x, result.origin_z
    sz, sx = natural_h.shape
    pad_y = result.pad_y
    pad_cells = result.pad_cells

    wall_cols: dict[tuple[int, int], list[int]] = defaultdict(list)
    for p in result.retaining_wall_cells:
        wall_cols[(p.x, p.z)].append(p.y)

    gap_cells: set[Vec3] = set()

    for (x, z), ys in sorted(wall_cols.items()):
        y_min, y_max = min(ys), max(ys)

        # 1. 擁壁列自体の鉛直連続性チェック（底面〜頂面に空気ギャップがないこと）
        for y in range(y_min, y_max + 1):
            p = Vec3(x, y, z)
            if not is_structural_solid_block(vol.get(p)):
                gap_cells.add(p)

        # 2. 擁壁背面の裏込め充填チェック（隣接するパッド側セルの空洞を検出）
        for dx, dz in _CARDINAL_4:
            px, pz = x + dx, z + dz
            if (px, pz) not in pad_cells:
                continue
            plx, plz = px - ox, pz - oz
            if not (0 <= plx < sx and 0 <= plz < sz):
                continue
            p_nat = int(natural_h[plz, plx])
            fill_top = min(pad_y, y_max)
            fill_bot = max(result.min_y + 1, min(p_nat, fill_top))
            for y in range(fill_bot, fill_top + 1):
                back_pos = Vec3(px, y, pz)
                if not is_structural_solid_block(vol.get(back_pos)):
                    gap_cells.add(back_pos)

        # 3. 擁壁セルの孤立チェック（6近傍に1つも固体がないセル）
        for y in ys:
            p = Vec3(x, y, z)
            if not is_structural_solid_block(vol.get(p)):
                continue
            has_adj = any(
                is_structural_solid_block(vol.get(p + delta))
                for delta in DIRECTIONS.values()
            )
            if not has_adj:
                gap_cells.add(p)

    if not gap_cells:
        return []

    ordered = tuple(sorted(gap_cells, key=lambda p: (p.y, p.z, p.x)))
    bounds = AABB.from_points(ordered)
    assert bounds is not None
    return [
        ViolationItem(
            violation_id="retaining_wall_gap_1",
            badge="V1",
            code="RETAINING_WALL_GAP",
            severity="error",
            source_id=SOURCE_ID_RETAINING_WALL,
            bounds=bounds,
            cells=ordered,
            message=(
                f"石垣擁壁の背面裏込め欠落または擁壁構造の非連結ギャップが "
                f"{len(ordered)} 箇所検出されました。"
            ),
        )
    ]


def _detect_stilt_pier_ungrounded(
    result: GradingResult,
    natural_h: np.ndarray,
) -> list[ViolationItem]:
    """高床束柱が自然固体地盤（水中含む）へ到達せず空中/水中で浮いている欠陥を検出する。"""
    if not result.stilt_cells and result.strategy != "stilts":
        return []

    vol = result.volume
    ox, oz, min_y = result.origin_x, result.origin_z, result.min_y
    sz, sx = natural_h.shape
    pad_y = result.pad_y

    # 束柱列の特定: y < pad_y に階段（方杖）以外の構造固体セルが計画されている列
    pier_cols: dict[tuple[int, int], list[int]] = defaultdict(list)
    for p in result.stilt_cells:
        if p.y >= pad_y:
            continue
        state = vol.get(p)
        if state is not None and state.id.partition(":")[2].endswith("_stairs"):
            continue
        pier_cols[(p.x, p.z)].append(p.y)

    # stilt_cells のうち y < pad_y のセルがすべて削られた場合でも、
    # pad_y にあって柱脚があるべき列（または stilt_cells に y < pad_y が登録されていた列）を検査
    ungrounded_piers: set[Vec3] = set()

    if not pier_cols and result.strategy == "stilts":
        # 高床戦略で自然地形より上にパッドがあるのに束柱が1本もない
        for x, z in sorted(result.footprint_cells):
            lx, lz = x - ox, z - oz
            if 0 <= lx < sx and 0 <= lz < sz:
                if pad_y > int(natural_h[lz, lx]) + 1:
                    ungrounded_piers.add(Vec3(x, pad_y, z))
                    break

    for (x, z), planned_ys in sorted(pier_cols.items()):
        lx, lz = x - ox, z - oz
        if not (0 <= lx < sx and 0 <= lz < sz):
            continue
        nat = int(natural_h[lz, lx])

        # pad_y から下方向へ連続して存在する束柱セルを走査
        present_ys = [
            y
            for y in range(min(planned_ys), pad_y + 1)
            if is_structural_solid_block(vol.get(Vec3(x, y, z)))
        ]
        if not present_ys:
            ungrounded_piers.add(Vec3(x, min(planned_ys), z))
            continue

        y_bot = present_ys[0]
        # 1. 最下セルが自然固体地盤へ到達しているか（空中・水中浮遊を検出）
        if y_bot > nat + 1:
            ungrounded_piers.add(Vec3(x, y_bot, z))
            continue
        if y_bot > min_y and not is_structural_solid_block(vol.get(Vec3(x, y_bot - 1, z))):
            ungrounded_piers.add(Vec3(x, y_bot, z))
            continue

        # 2. y_bot .. pad_y の間に途切れ（空中/水中の欠損）がないか
        for y in range(y_bot, pad_y + 1):
            p = Vec3(x, y, z)
            if not is_structural_solid_block(vol.get(p)):
                ungrounded_piers.add(p)
                break

    if not ungrounded_piers:
        return []

    ordered = tuple(sorted(ungrounded_piers, key=lambda p: (p.y, p.z, p.x)))
    bounds = AABB.from_points(ordered)
    assert bounds is not None
    return [
        ViolationItem(
            violation_id="stilt_pier_ungrounded_1",
            badge="V1",
            code="STILT_PIER_UNGROUNDED",
            severity="error",
            source_id=SOURCE_ID_STILTS,
            bounds=bounds,
            cells=ordered,
            message=(
                f"高床束柱が自然固体地盤（河床含む）へ到達せず空中/水中で浮遊または途切れている箇所が "
                f"{len(ordered)} 箇所検出されました。"
            ),
        )
    ]


def verify_grading(
    grading_result: GradingResult,
    *,
    natural_heightmap: np.ndarray | SurfaceHeightmap,
    building_volume: Volume | None = None,
    max_natural_step: int = 2,
    build_id: str = "site_grading",
    revision: int = 1,
    minecraft_version: str = DEFAULT_MINECRAFT_VERSION,
) -> ViolationReport:
    """Stage 0 造成検証ゲートを実行し、``V1..`` バッジと ``SuggestedCamera`` 付き ``ViolationReport`` を返す。"""
    if max_natural_step < 1:
        raise WorldForgeError(f"max_natural_step は 1 以上である必要があります: {max_natural_step}")

    natural_h = _resolve_natural_heightmap(natural_heightmap, grading_result)

    raw_violations: list[ViolationItem] = []
    raw_violations.extend(
        _detect_ungrounded_foundation(grading_result, natural_h, building_volume)
    )
    raw_violations.extend(
        _detect_artificial_cliff_seam(
            grading_result, natural_h, max_natural_step=max_natural_step
        )
    )
    raw_violations.extend(_detect_retaining_wall_gap(grading_result, natural_h))
    raw_violations.extend(_detect_stilt_pier_ungrounded(grading_result, natural_h))

    raw_violations.sort(
        key=lambda item: (
            _GRADING_CODE_ORDER.get(item.code, 99),
            item.bounds.min.y,
            item.bounds.min.z,
            item.bounds.min.x,
            item.source_id is None,
            item.source_id or "",
        )
    )

    occupied = {
        pos
        for pos, st in grading_result.volume
        if st.id.partition(":")[2] not in ("air", "cave_air", "void_air")
    }
    vol_bounds = grading_result.volume.bounds()

    finalized: list[ViolationItem] = []
    for idx, item in enumerate(raw_violations, start=1):
        cam = suggest_camera_for_violation(item.bounds, occupied, volume_bounds=vol_bounds)
        finalized.append(
            ViolationItem(
                violation_id=f"{item.code.lower()}_{idx}",
                badge=f"V{idx}",
                code=item.code,
                severity=item.severity,
                source_id=item.source_id,
                bounds=item.bounds,
                cells=item.cells,
                message=item.message,
                suggested_camera=cam,
            )
        )

    return ViolationReport(
        build_id=build_id,
        revision=revision,
        violations=tuple(finalized),
        minecraft_version=minecraft_version,
    )
