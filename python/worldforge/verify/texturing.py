"""テクスチャリング品質 7 評価機能エンジン（純 NumPy / 標準ライブラリ・O(N)）。

以下の 7 項目を独立に計測し、重複計上なしで ``TexturingQualityReport`` へ統合する:
1. ``mixing_ratio_score``: 混合比率の保証（実非主材質率誤差・全素材 TV 距離）
2. ``local_density_score``: 面方向別平面分解＋短辺適応スライディング窓による局所密度・ホットスポット検出
3. ``isolation_score``: 面内 4 近傍（および 3D コーナー連続）孤立非主材セル（``0.35*c + 0.65*max(0, v - 0.18)``）
4. ``multi_resolution_score``: 近景 ``1×1`` 隣接 OKLab ``ΔE`` ＋遠景ボックス平均残差 ``ΔE``（端数窓正規化込み）
5. ``boundary_score``: 露出セル単位の年輪木口露出・異種/同ID異軸木目直交衝突・
   目地/模様境界不連続（``border_prominence`` / ``pattern_scale`` / ``pattern_regularity`` 差による属性近似）
6. ``primary_dominance_score``: 明示 ``mix_intensity`` に応じた実現可能主材質支配性・重心色差・連結成分率
7. ``correlation_adjusted_score``: ``palette_resolver.compute_correlated_finish_penalty()`` 共用の相関補正調和度
"""

from __future__ import annotations

import math
from collections import Counter, deque
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

from worldforge.blockdata.index import BlockIndex, default_block_index
from worldforge.ir.distance_fields import (
    AIR_IDS,
    WATER_IDS,
    compute_exposure_mask,
    compute_gradient_potential,
)
from worldforge.ir.palette_resolver import (
    VisualProfile,
    compute_correlated_finish_penalty,
    compute_information_scalar,
    oriented_directionality_diff,
    resolve_visual_profile,
)
from worldforge.ir.orientation import (
    compute_end_face_discord,
    find_six_sided_sibling,
    is_six_face_uniform,
)
from worldforge.ir.shaders import (
    _to_region_tile,
    canonical_side_appearance_id,
    is_opaque_full_cube,
    normalize_block_id,
)
from worldforge.ir.texturing_types import TexturingParams
from worldforge.model.block import BlockState
from worldforge.model.vec import AABB, Vec3
from worldforge.storage.spool import RegionTile
from worldforge.storage.volume import RegionVolume, Volume

if TYPE_CHECKING:
    from worldforge.ir.schema import ClearanceReservation

__all__ = [
    "TexturingQualityReport",
    "evaluate_texturing_quality",
]

_NON_SOLID_IDS: frozenset[str] = AIR_IDS | WATER_IDS
_SUBTLE_PROMINENCE_THRESHOLD: float = 0.18
_DEFAULT_OKLAB: tuple[float, float, float] = (0.55, 0.0, 0.0)


@dataclass(frozen=True, slots=True)
class TexturingQualityReport:
    """7 評価機能によるテクスチャリング品質評価レポート。"""

    overall_score: float
    passed: bool
    evaluated_cells: int
    primary_block: str
    actual_mix_ratio: float
    mixing_ratio_score: float
    local_density_score: float
    isolation_score: float
    multi_resolution_score: float
    boundary_score: float
    primary_dominance_score: float
    correlation_adjusted_score: float
    mixing_ratio_error: float = 0.0
    total_variation_distance: float | None = None
    hotspots: tuple[tuple[int, int, int], ...] = ()
    isolated_cells: tuple[tuple[int, int, int], ...] = ()
    end_grain_exposed_cells: tuple[tuple[int, int, int], ...] = ()
    grain_conflict_edges: int = 0
    correlation_discount: float = 0.0
    centroid_delta_e: float = 0.0
    primary_lcc_ratio: float = 1.0
    issues: tuple[str, ...] = ()
    details: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "overallScore": self.overall_score,
            "passed": self.passed,
            "evaluatedCells": self.evaluated_cells,
            "primaryBlock": self.primary_block,
            "actualMixRatio": self.actual_mix_ratio,
            "scores": {
                "mixingRatio": self.mixing_ratio_score,
                "localDensity": self.local_density_score,
                "isolation": self.isolation_score,
                "multiResolution": self.multi_resolution_score,
                "boundary": self.boundary_score,
                "primaryDominance": self.primary_dominance_score,
                "correlationAdjusted": self.correlation_adjusted_score,
            },
            "mixingRatioError": self.mixing_ratio_error,
            "totalVariationDistance": self.total_variation_distance,
            "hotspots": [list(p) for p in self.hotspots],
            "isolatedCells": [list(p) for p in self.isolated_cells],
            "endGrainExposedCells": [list(p) for p in self.end_grain_exposed_cells],
            "grainConflictEdges": self.grain_conflict_edges,
            "correlationDiscount": self.correlation_discount,
            "centroidDeltaE": self.centroid_delta_e,
            "primaryLccRatio": self.primary_lcc_ratio,
            "issues": list(self.issues),
            "details": dict(self.details),
        }


def _oklab_dist(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


def _state_wood_grain_orientation(
    state: BlockState,
    profile: VisualProfile | None,
) -> str | None:
    """実測 ``profile.directionality_kind`` と回転軸から実効木目方向を返す。

    ``birch_log`` / ``cherry_log`` / ``mangrove_log`` / ``poplar_log`` 等（縦軸 ``axis=y`` で
    水平模様、横倒し ``axis=x/z`` で垂直模様）と ``oak_log`` 等（縦軸で垂直模様、横倒しで
    水平模様）の双方を正確に表現する。
    """
    if profile is None or profile.material != "wood":
        return None
    kind = profile.directionality_kind
    if kind not in ("horizontal", "vertical"):
        return None
    axis_val = state.get("axis")
    if axis_val in ("x", "y", "z") or profile.has_axis:
        eff_axis = axis_val if axis_val in ("x", "y", "z") else "y"
        if kind == "vertical":
            return "vertical" if eff_axis == "y" else f"horizontal_{eff_axis}"
        return "horizontal" if eff_axis == "y" else "vertical"
    return kind


def _has_wood_grain_conflict(
    state_a: BlockState,
    prof_a: VisualProfile | None,
    state_b: BlockState,
    prof_b: VisualProfile | None,
) -> bool:
    """回転後の実測木目方向が直交衝突しているかを判定する（異種・同一 ID 異軸の両方を検査）。"""
    ga = _state_wood_grain_orientation(state_a, prof_a)
    gb = _state_wood_grain_orientation(state_b, prof_b)
    if ga is None or gb is None or ga == gb:
        return False
    if ga == "horizontal" and gb.startswith("horizontal_"):
        return False
    if gb == "horizontal" and ga.startswith("horizontal_"):
        return False
    return True


def _is_same_side_appearance(
    state_a: BlockState,
    prof_a: VisualProfile | None,
    state_b: BlockState,
    prof_b: VisualProfile | None,
    *,
    explicit_split_canons: Collection[str] = (),
) -> bool:
    """同一 ID または木目衝突なしの同一側面木材ペア（個別明示ペアを除く）かを判定する。"""
    if state_a.id == state_b.id:
        return True
    canon_a = canonical_side_appearance_id(state_a.id)
    if canon_a in explicit_split_canons:
        return False
    return (
        canon_a == canonical_side_appearance_id(state_b.id)
        and not _has_wood_grain_conflict(state_a, prof_a, state_b, prof_b)
    )


def _box_sum_2d(arr: np.ndarray, wh: int, ww: int) -> np.ndarray:
    """2D 配列の ``(wh, ww)`` 領域和を積分画像により O(H*W) で算出する。"""
    h, w = arr.shape
    sat = np.zeros((h + 1, w + 1), dtype=np.float64)
    sat[1:, 1:] = np.cumsum(np.cumsum(arr.astype(np.float64, copy=False), axis=0), axis=1)
    return sat[wh:, ww:] - sat[:-wh, ww:] - sat[wh:, :-ww] + sat[:-wh, :-ww]


def _extract_surface_planes(
    cell_coords: list[Vec3],
    pos_to_idx: Mapping[Vec3, int],
    volume: RegionVolume,
    exposure: np.ndarray,
) -> tuple[list[tuple[int, int, list[tuple[int, int, int]]]], list[str]]:
    """各セルの露出面方向（``CellAttributes.face`` または露出法線）と固定軸座標ごとに平面分解する。

    L 字コーナー壁や 3D 立体壁でも各面が細切れにならず、独立した 2D 面グリッドとして評価できる。
    同時に、各セルの評価対象面（水平面なら ``up`` / ``down``、垂直面なら ``side``）を返す。
    """
    raw_groups: dict[tuple[str, int], list[tuple[int, int, int]]] = {}
    cell_eval_faces: list[str] = ["side"] * len(cell_coords)

    for idx, pos in enumerate(cell_coords):
        attrs = volume.attributes(pos)
        face = attrs.face
        flags = int(exposure[volume._offset(pos)])
        plane_kind: str
        if face in ("north", "south"):
            plane_kind = "xy"
            cell_eval_faces[idx] = "side"
        elif face in ("east", "west"):
            plane_kind = "yz"
            cell_eval_faces[idx] = "side"
        elif face in ("up", "down"):
            plane_kind = "xz"
            cell_eval_faces[idx] = face
        else:
            exp_x = bool(flags & ((1 << 0) | (1 << 1)))
            exp_up = bool(flags & (1 << 2))
            exp_down = bool(flags & (1 << 3))
            exp_y = exp_up or exp_down
            exp_z = bool(flags & ((1 << 4) | (1 << 5)))

            nbr_x = int((pos + Vec3(1, 0, 0)) in pos_to_idx) + int((pos + Vec3(-1, 0, 0)) in pos_to_idx)
            nbr_y = int((pos + Vec3(0, 1, 0)) in pos_to_idx) + int((pos + Vec3(0, -1, 0)) in pos_to_idx)
            nbr_z = int((pos + Vec3(0, 0, 1)) in pos_to_idx) + int((pos + Vec3(0, 0, -1)) in pos_to_idx)

            # 露出している法線軸に対応する面を優先し、面内隣接数が多い平面を選ぶ
            candidates: list[tuple[int, int, str]] = [
                (1 if exp_z else 0, nbr_x + nbr_y, "xy"),
                (1 if exp_x else 0, nbr_z + nbr_y, "yz"),
                (1 if exp_y else 0, nbr_x + nbr_z, "xz"),
            ]
            candidates.sort(key=lambda item: (-item[0], -item[1], item[2]))
            plane_kind = candidates[0][2]
            if plane_kind == "xz":
                if exp_down and (not exp_up or attrs.role == "ceiling"):
                    cell_eval_faces[idx] = "down"
                else:
                    cell_eval_faces[idx] = "up"
            else:
                cell_eval_faces[idx] = "side"

        if plane_kind == "xy":
            raw_groups.setdefault(("xy", pos.z), []).append((pos.y, pos.x, idx))
        elif plane_kind == "yz":
            raw_groups.setdefault(("yz", pos.x), []).append((pos.y, pos.z, idx))
        else:
            raw_groups.setdefault(("xz", pos.y), []).append((pos.z, pos.x, idx))

    planes: list[tuple[int, int, list[tuple[int, int, int]]]] = []
    for entries in raw_groups.values():
        min_r = min(r for r, _, _ in entries)
        max_r = max(r for r, _, _ in entries)
        min_c = min(c for _, c, _ in entries)
        max_c = max(c for _, c, _ in entries)
        norm_entries = [(r - min_r, c - min_c, idx) for r, c, idx in entries]
        planes.append((max_r - min_r + 1, max_c - min_c + 1, norm_entries))
    return planes, cell_eval_faces


def _select_downsample_scales(h: int, w: int) -> list[tuple[int, int]]:
    """短辺 1〜3 を含む任意の ``(H, W)`` に対して有効な遠景ダウンサンプル窓列を返す。"""
    candidates: list[tuple[int, int]] = []
    for base in (2, 4):
        sh = min(base, h)
        sw = min(base, w)
        if sh * sw >= 2 and (sh, sw) not in candidates:
            candidates.append((sh, sw))
    return candidates


def _estimate_gradient_expected_prob(
    g_vals: np.ndarray,
    *,
    gradient_strength: float,
    target_mix: float,
) -> np.ndarray:
    """勾配ポテンシャル ``G(x)`` と目標混合比率 ``m`` から局所期待非主材率 ``P(non_primary | G(x))`` を推定する。

    ``Φ(x) = (1 - g_s) * U + g_s * G(x)``（``U ~ Uniform(0, 1)``）に対し、
    全体平均が ``target_mix`` に一致するしきい値 ``τ*`` を二分探索で求めて返す。
    """
    m = max(0.0, min(1.0, float(target_mix)))
    if m <= 0.0:
        return np.zeros_like(g_vals, dtype=np.float64)
    if m >= 1.0:
        return np.ones_like(g_vals, dtype=np.float64)

    g_s = max(0.0, min(1.0, float(gradient_strength)))
    if g_s <= 0.0:
        return np.full_like(g_vals, m, dtype=np.float64)

    if g_s >= 1.0 - 1e-9:
        # g_s == 1.0: G(x) の経験 (1 - m) 分位点でステップ＋同値帯を確率配分
        sorted_g = np.sort(g_vals)
        n = len(sorted_g)
        cut_idx = max(0, min(n - 1, int(math.floor((1.0 - m) * n))))
        tau = float(sorted_g[cut_idx])
        above = g_vals > tau
        equal = g_vals == tau
        n_above = int(np.sum(above))
        n_equal = int(np.sum(equal))
        probs = np.zeros_like(g_vals, dtype=np.float64)
        probs[above] = 1.0
        if n_equal > 0:
            rem = max(0.0, min(float(n_equal), m * n - n_above))
            probs[equal] = rem / float(n_equal)
        return probs

    inv_one_minus_g = 1.0 / (1.0 - g_s)
    lo, hi = 0.0, 1.0
    for _ in range(36):
        mid = 0.5 * (lo + hi)
        p_mid = np.clip((1.0 - g_s + g_s * g_vals - mid) * inv_one_minus_g, 0.0, 1.0)
        if float(p_mid.mean()) > m:
            lo = mid
        else:
            hi = mid
    tau_star = 0.5 * (lo + hi)
    return np.clip((1.0 - g_s + g_s * g_vals - tau_star) * inv_one_minus_g, 0.0, 1.0)


def evaluate_texturing_quality(
    target: Volume | RegionTile,
    *,
    primary_block: str | None = None,
    texturing: TexturingParams | None = None,
    params: TexturingParams | None = None,
    target_weights: Mapping[str, float] | None = None,
    expected_non_primary_prob: np.ndarray | Mapping[Vec3, float] | None = None,
    viewing_distance: float = 16.0,
    target_roles: Collection[str] | None = None,
    ground_height: int | Mapping[tuple[int, int], int] | None = None,
    clearances: Sequence[ClearanceReservation] = (),
    seed: int = 0,
    seed_offset: int = 0,
    rule_index: int = 0,
    water_distances: np.ndarray | None = None,
    block_index: BlockIndex | None = None,
    block_data: Mapping[str, Any] | None = None,
) -> TexturingQualityReport:
    """対象ボリューム（または ``RegionTile``）のテクスチャリング品質を 7 項目で評価する。

    注意:
        - ``texturing`` と ``params`` は同義のエイリアス（両方指定時は ``texturing`` 優先）。
        - ⑤ ``boundary_score`` の目地・模様境界不連続は、ブロック実画像ピクセル比較ではなく
          ``border_prominence`` / ``pattern_scale`` / ``pattern_regularity`` の属性差による近似指標である。
        - ④ ``multi_resolution_score`` の近景評価は ``1×1`` 隣接 OKLab ``ΔE`` のみに専念し、
          ⑦ ``correlation_adjusted_score`` の相関 5 属性減点と二重計上しない。
    """
    eff_tex = texturing if texturing is not None else params
    index = default_block_index() if block_index is None else block_index
    tile, _ = _to_region_tile(target)
    volume: RegionVolume = tile.volume
    core = tile.core
    world_bounds: AABB = tile.world_bounds or volume.region

    if len(volume) == 0:
        return TexturingQualityReport(
            overall_score=1.0,
            passed=True,
            evaluated_cells=0,
            primary_block=normalize_block_id(primary_block) if primary_block else "",
            actual_mix_ratio=0.0,
            mixing_ratio_score=1.0,
            local_density_score=1.0,
            isolation_score=1.0,
            multi_resolution_score=1.0,
            boundary_score=1.0,
            primary_dominance_score=1.0,
            correlation_adjusted_score=1.0,
        )

    role_filter = set(target_roles) if target_roles is not None else None
    bounds = volume.region
    core_lo = core.min - bounds.min
    core_size = core.size
    core_blocks = volume._blocks[
        core_lo.y : core_lo.y + core_size.y,
        core_lo.z : core_lo.z + core_size.z,
        core_lo.x : core_lo.x + core_size.x,
    ]
    nz_y, nz_z, nz_x = np.nonzero(core_blocks)

    coords: list[Vec3] = []
    states: list[BlockState] = []
    pos_to_idx: dict[Vec3, int] = {}

    for ly_i, lz_i, lx_i in zip(nz_y.tolist(), nz_z.tolist(), nz_x.tolist(), strict=True):
        pos = Vec3(core.min.x + lx_i, core.min.y + ly_i, core.min.z + lz_i)
        st = volume.get(pos)
        if st is None or st.id in _NON_SOLID_IDS:
            continue
        if role_filter is not None and volume.attributes(pos).role not in role_filter:
            continue
        pos_to_idx[pos] = len(coords)
        coords.append(pos)
        states.append(st)

    n = len(coords)
    if n == 0:
        return TexturingQualityReport(
            overall_score=1.0,
            passed=True,
            evaluated_cells=0,
            primary_block=normalize_block_id(primary_block) if primary_block else "",
            actual_mix_ratio=0.0,
            mixing_ratio_score=1.0,
            local_density_score=1.0,
            isolation_score=1.0,
            multi_resolution_score=1.0,
            boundary_score=1.0,
            primary_dominance_score=1.0,
            correlation_adjusted_score=1.0,
        )

    id_counts = Counter(st.id for st in states)
    resolved_primary = (
        normalize_block_id(primary_block)
        if primary_block is not None
        else id_counts.most_common(1)[0][0]
    )

    # 露出マスクおよび面方向別 2D 平面分解（L 字・3D 立体壁・水平面 up/down 露出面を保持）
    exposure = compute_exposure_mask(volume, world_bounds)
    planes, cell_eval_faces = _extract_surface_planes(coords, pos_to_idx, volume, exposure)
    dominant_face = Counter(cell_eval_faces).most_common(1)[0][0]

    profile_cache: dict[tuple[str, str], VisualProfile | None] = {}
    oklab_cache: dict[tuple[str, str], tuple[float, float, float]] = {}
    info_cache: dict[tuple[str, str], float | None] = {}

    def _get_profile(block_or_state: str | BlockState, eval_face: str = "side") -> VisualProfile | None:
        key_id = (
            block_or_state.to_string()
            if isinstance(block_or_state, BlockState) and eval_face in ("up", "down")
            else (block_or_state.id if isinstance(block_or_state, BlockState) else block_or_state)
        )
        key = (key_id, eval_face)
        if key not in profile_cache:
            if eval_face in ("up", "down"):
                profile_cache[key] = resolve_visual_profile(block_or_state, index, face=eval_face)
            else:
                profile_cache[key] = resolve_visual_profile(key_id, index)
        return profile_cache[key]

    def _get_info(block_or_state: str | BlockState, eval_face: str = "side") -> float | None:
        key_id = (
            block_or_state.to_string()
            if isinstance(block_or_state, BlockState) and eval_face in ("up", "down")
            else (block_or_state.id if isinstance(block_or_state, BlockState) else block_or_state)
        )
        key = (key_id, eval_face)
        if key not in info_cache:
            prof = _get_profile(block_or_state, eval_face)
            info_cache[key] = compute_information_scalar(prof) if prof is not None else None
        return info_cache[key]

    def _get_oklab(
        block_or_state: str | BlockState, eval_face: str = "side"
    ) -> tuple[float, float, float]:
        key_id = (
            block_or_state.to_string()
            if isinstance(block_or_state, BlockState) and eval_face in ("up", "down")
            else (block_or_state.id if isinstance(block_or_state, BlockState) else block_or_state)
        )
        key = (key_id, eval_face)
        if key not in oklab_cache:
            prof = _get_profile(block_or_state, eval_face)
            if prof is not None:
                lab = prof.target_oklab if prof.target_oklab is not None else prof.side_oklab
                oklab_cache[key] = lab if lab is not None else _DEFAULT_OKLAB
            else:
                oklab_cache[key] = _DEFAULT_OKLAB
        return oklab_cache[key]

    norm_target_weights: dict[str, float] | None = None
    if target_weights is not None:
        raw_sum = sum(float(w) for w in target_weights.values() if float(w) > 0.0)
        if raw_sum > 0.0:
            norm_target_weights = {
                normalize_block_id(bid): float(w) / raw_sum
                for bid, w in target_weights.items()
                if float(w) > 0.0
            }

    # target_weights に同一正規化先を持つ複数実 ID（例: stripped_oak_log と stripped_oak_wood）が
    # 個別明示されたペア単位のみ正規化を解除し、他ペアは主材判定・混合率・TV・孤立・サリエンシーで一貫正規化する
    explicit_split_canons: set[str] = set()
    if norm_target_weights is not None:
        canons_to_raw: dict[str, set[str]] = {}
        for bid in norm_target_weights:
            canons_to_raw.setdefault(canonical_side_appearance_id(bid), set()).add(bid)
        explicit_split_canons = {
            cid for cid, raw_ids in canons_to_raw.items() if len(raw_ids) >= 2
        }

    def _logical_id(bid: str) -> str:
        cid = canonical_side_appearance_id(bid)
        return bid if cid in explicit_split_canons else cid

    primary_logical_id = _logical_id(resolved_primary)
    logical_counts = Counter(_logical_id(st.id) for st in states)
    primary_count = logical_counts.get(primary_logical_id, 0)
    non_primary_count = n - primary_count
    m_hat = non_primary_count / float(n)

    logical_target_weights: dict[str, float] | None = None
    if norm_target_weights is not None:
        logical_target_weights = {}
        for bid, w in norm_target_weights.items():
            lid = _logical_id(bid)
            logical_target_weights[lid] = logical_target_weights.get(lid, 0.0) + w

    # 勾配ポテンシャル G(x)（wave 位相・水距離場を shaders.py と一致させる）
    g_vals: np.ndarray | None = None
    if eff_tex is not None and eff_tex.gradient_strength > 0.0:
        eff_rule_seed = int(seed) + int(seed_offset) + int(rule_index) * 97
        g_field = compute_gradient_potential(
            eff_tex.gradient_direction,
            volume,
            core,
            world_bounds,
            gradient_length=float(eff_tex.gradient_length),
            wave_strength=float(eff_tex.gradient_wave_strength),
            wave_length=float(eff_tex.gradient_wave_length),
            seed=eff_rule_seed,
            ground_height=ground_height,
            clearances=clearances,
            exposure=exposure,
            water_distances=water_distances,
        )
        g_vals = np.array(
            [
                float(g_field[p.y - core.min.y, p.z - core.min.z, p.x - core.min.x])
                for p in coords
            ],
            dtype=np.float64,
        )

    m_star: float | None = None
    if eff_tex is not None and eff_tex.mix_intensity is not None:
        m_star = float(eff_tex.mix_intensity)
    elif logical_target_weights is not None:
        m_star = max(0.0, min(1.0, 1.0 - logical_target_weights.get(primary_logical_id, 0.0)))

    # confine_to_gradient=True 時は実現可能目標比率 m_feasible* = min(m*, |{G > 0}| / N) で評価
    effective_target_weights = logical_target_weights
    if (
        eff_tex is not None
        and eff_tex.confine_to_gradient
        and eff_tex.gradient_strength > 0.0
        and g_vals is not None
    ):
        support_ratio = float(np.mean(g_vals > 0.0))
        if m_star is not None and m_star > support_ratio:
            m_orig = m_star
            m_star = support_ratio
            if logical_target_weights is not None and m_orig > 0.0:
                scale = m_star / m_orig
                rescaled: dict[str, float] = {primary_logical_id: 1.0 - m_star}
                for lid, w in logical_target_weights.items():
                    if lid != primary_logical_id:
                        rescaled[lid] = w * scale
                effective_target_weights = rescaled

    # ---- ① mixing_ratio_score ----
    ratio_tol = max(0.03, 2.0 / float(n))
    mixing_ratio_error = abs(m_hat - m_star) if m_star is not None else 0.0
    tv_distance: float | None = None
    if effective_target_weights is not None:
        all_lids = set(logical_counts.keys()) | set(effective_target_weights.keys())
        tv_distance = 0.5 * sum(
            abs(logical_counts.get(lid, 0) / float(n) - effective_target_weights.get(lid, 0.0))
            for lid in all_lids
        )
    eff_ratio_err = max(mixing_ratio_error, tv_distance if tv_distance is not None else 0.0)
    if eff_ratio_err <= ratio_tol:
        mixing_ratio_score = 1.0
    else:
        mixing_ratio_score = max(0.0, min(1.0, 1.0 - (eff_ratio_err - ratio_tol) / 0.25))

    # 期待非主材率（セル単位）の解決:
    # gradient_strength > 0 かつ expected_non_primary_prob 未指定時は distance_fields から自動推定
    exp_prob_per_cell = np.full(n, m_star if m_star is not None else m_hat, dtype=np.float64)
    has_local_exp_prob = expected_non_primary_prob is not None
    if isinstance(expected_non_primary_prob, Mapping):
        for idx, pos in enumerate(coords):
            if pos in expected_non_primary_prob:
                exp_prob_per_cell[idx] = float(expected_non_primary_prob[pos])
    elif isinstance(expected_non_primary_prob, np.ndarray):
        arr = expected_non_primary_prob
        for idx, pos in enumerate(coords):
            ly, lz, lx = pos.y - core.min.y, pos.z - core.min.z, pos.x - core.min.x
            if arr.ndim == 3 and 0 <= ly < arr.shape[0] and 0 <= lz < arr.shape[1] and 0 <= lx < arr.shape[2]:
                exp_prob_per_cell[idx] = float(arr[ly, lz, lx])
    elif eff_tex is not None and eff_tex.gradient_strength > 0.0 and g_vals is not None:
        target_mix_eff = m_star if m_star is not None else m_hat
        if eff_tex.confine_to_gradient:
            support_mask = g_vals > 0.0
            n_sup = int(np.sum(support_mask))
            exp_prob_per_cell = np.zeros(n, dtype=np.float64)
            if n_sup > 0 and target_mix_eff > 0.0:
                cond_target = min(1.0, (target_mix_eff * float(n)) / float(n_sup))
                exp_prob_per_cell[support_mask] = _estimate_gradient_expected_prob(
                    g_vals[support_mask],
                    gradient_strength=float(eff_tex.gradient_strength),
                    target_mix=cond_target,
                )
        else:
            exp_prob_per_cell = _estimate_gradient_expected_prob(
                g_vals,
                gradient_strength=float(eff_tex.gradient_strength),
                target_mix=target_mix_eff,
            )
        has_local_exp_prob = True

    # ---- ② local_density_score ----
    cluster_c = float(eff_tex.cluster_strength) if eff_tex is not None else 0.30
    cluster_sz = float(eff_tex.cluster_size) if eff_tex is not None else 4.0
    aniso_scale = max(eff_tex.anisotropy) if eff_tex is not None else 1.0
    grad_s = float(eff_tex.gradient_strength) if eff_tex is not None else 0.0

    delta_allow = 0.15 + 0.22 * cluster_c * min(1.0, (cluster_sz * max(1.0, aniso_scale)) / 8.0)
    if not has_local_exp_prob and grad_s > 0.0:
        delta_allow += 0.30 * grad_s

    hotspot_coords: list[tuple[int, int, int]] = []
    weighted_excess_sum = 0.0
    total_window_weight = 0.0
    hotspot_weight_sum = 0.0

    for h, w, entries in planes:
        valid_mask = np.zeros((h, w), dtype=np.float64)
        non_prim_grid = np.zeros((h, w), dtype=np.float64)
        exp_grid = np.zeros((h, w), dtype=np.float64)
        idx_grid = np.full((h, w), -1, dtype=np.int32)
        for r, c_col, cell_idx in entries:
            valid_mask[r, c_col] = 1.0
            if _logical_id(states[cell_idx].id) != primary_logical_id:
                non_prim_grid[r, c_col] = 1.0
            exp_grid[r, c_col] = exp_prob_per_cell[cell_idx]
            idx_grid[r, c_col] = cell_idx

        wh = min(5, h)
        ww = min(5, w)
        cnt_win = _box_sum_2d(valid_mask, wh, ww)
        np_win = _box_sum_2d(non_prim_grid, wh, ww)
        exp_win = _box_sum_2d(exp_grid, wh, ww)

        active = cnt_win > 0.0
        if not np.any(active):
            continue
        local_rate = np.divide(np_win, cnt_win, out=np.zeros_like(np_win), where=active)
        exp_rate = np.divide(exp_win, cnt_win, out=np.zeros_like(exp_win), where=active)
        diff = np.abs(local_rate - exp_rate)
        excess = np.maximum(0.0, diff - delta_allow)

        weights_win = cnt_win[active]
        weighted_excess_sum += float(np.sum(excess[active] * weights_win))
        total_window_weight += float(np.sum(weights_win))

        hs_mask = active & (diff > delta_allow)
        if np.any(hs_mask):
            hotspot_weight_sum += float(np.sum(cnt_win[hs_mask]))
            hs_r, hs_c = np.nonzero(hs_mask)
            for rr, cc in zip(hs_r.tolist(), hs_c.tolist(), strict=True):
                cr = rr + wh // 2
                cc_mid = cc + ww // 2
                c_idx = int(idx_grid[cr, cc_mid])
                if c_idx >= 0:
                    p = coords[c_idx]
                    hotspot_coords.append((p.x, p.y, p.z))

    if total_window_weight > 0.0:
        mean_excess = weighted_excess_sum / total_window_weight
        hotspot_frac = hotspot_weight_sum / total_window_weight
        local_density_score = max(0.0, min(1.0, 1.0 - 2.5 * mean_excess - 0.5 * hotspot_frac))
    else:
        local_density_score = 1.0

    # ---- ③ isolation_score ----
    isolated_coords: list[tuple[int, int, int]] = []
    iso_penalty_sum = 0.0
    for h, w, entries in planes:
        id_grid = np.full((h, w), -1, dtype=np.int32)
        for r, c_col, cell_idx in entries:
            id_grid[r, c_col] = cell_idx
        for r, c_col, cell_idx in entries:
            st_cur = states[cell_idx]
            bid = st_cur.id
            if _logical_id(bid) == primary_logical_id:
                continue
            prof_cur = _get_profile(st_cur, cell_eval_faces[cell_idx])
            has_same_nbr = False
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nr, nc = r + dr, c_col + dc
                if 0 <= nr < h and 0 <= nc < w:
                    n_idx = int(id_grid[nr, nc])
                    if n_idx >= 0 and _is_same_side_appearance(
                        st_cur,
                        prof_cur,
                        states[n_idx],
                        _get_profile(states[n_idx], cell_eval_faces[n_idx]),
                        explicit_split_canons=explicit_split_canons,
                    ):
                        has_same_nbr = True
                        break
            if not has_same_nbr:
                # L 字コーナーを跨ぐ 6 近傍連続も考慮して偽孤立を防止
                p = coords[cell_idx]
                for delta in (
                    Vec3(1, 0, 0),
                    Vec3(-1, 0, 0),
                    Vec3(0, 1, 0),
                    Vec3(0, -1, 0),
                    Vec3(0, 0, 1),
                    Vec3(0, 0, -1),
                ):
                    n_idx = pos_to_idx.get(p + delta)
                    if n_idx is not None and _is_same_side_appearance(
                        st_cur,
                        prof_cur,
                        states[n_idx],
                        _get_profile(states[n_idx], cell_eval_faces[n_idx]),
                        explicit_split_canons=explicit_split_canons,
                    ):
                        has_same_nbr = True
                        break
            if not has_same_nbr:
                p = coords[cell_idx]
                isolated_coords.append((p.x, p.y, p.z))
                eval_f = cell_eval_faces[cell_idx]
                prim_lab_f = _get_oklab(resolved_primary, eval_f)
                prim_prof_f = _get_profile(resolved_primary, eval_f)
                prim_info_f = _get_info(resolved_primary, eval_f)
                v_contrast = _oklab_dist(_get_oklab(st_cur, eval_f), prim_lab_f)
                info_cur = _get_info(st_cur, eval_f)
                di_pos = (
                    max(0.0, info_cur - prim_info_f)
                    if (info_cur is not None and prim_info_f is not None)
                    else 0.0
                )
                drough_pos = (
                    max(0.0, prof_cur.surface_roughness - prim_prof_f.surface_roughness)
                    if (prof_cur is not None and prim_prof_f is not None)
                    else 0.0
                )
                weight = (
                    0.35 * cluster_c
                    + 0.65 * max(0.0, v_contrast - _SUBTLE_PROMINENCE_THRESHOLD)
                    + 0.90 * max(0.0, di_pos - 0.08)
                    + 0.45 * max(0.0, drough_pos - 0.25)
                )
                iso_penalty_sum += weight

    if non_primary_count > 0:
        isolation_score = max(
            0.0,
            min(1.0, 1.0 - 3.5 * (iso_penalty_sum / float(non_primary_count))),
        )
    else:
        isolation_score = 1.0

    # ---- 隣接エッジの一括走査（④ 近景 ΔE・⑤ 境界・⑦ 相関補正） ----
    total_edges = 0
    het_edges = 0
    adj_de_sum = 0.0
    grain_conflict_edges = 0
    seam_diff_sum = 0.0
    corr_penalty_sum = 0.0
    corr_discount_sum = 0.0

    for idx_a, pos_a in enumerate(coords):
        st_a = states[idx_a]
        face_a = cell_eval_faces[idx_a]
        lab_a = _get_oklab(st_a, face_a)
        prof_a = _get_profile(st_a, face_a)
        for delta in (Vec3(1, 0, 0), Vec3(0, 1, 0), Vec3(0, 0, 1)):
            idx_b = pos_to_idx.get(pos_a + delta)
            if idx_b is None:
                continue
            total_edges += 1
            st_b = states[idx_b]
            face_b = cell_eval_faces[idx_b]
            lab_b = _get_oklab(st_b, face_b)
            prof_b = _get_profile(st_b, face_b)

            adj_de_sum += _oklab_dist(lab_a, lab_b)

            has_grain_conflict = _has_wood_grain_conflict(st_a, prof_a, st_b, prof_b)
            if has_grain_conflict:
                grain_conflict_edges += 1

            is_het = not _is_same_side_appearance(
                st_a,
                prof_a,
                st_b,
                prof_b,
                explicit_split_canons=explicit_split_canons,
            )
            if is_het:
                het_edges += 1
                if prof_a is not None and prof_b is not None:
                    seam_diff_sum += (
                        0.45 * abs(prof_a.border_prominence - prof_b.border_prominence)
                        + 0.30 * abs(prof_a.pattern_scale - prof_b.pattern_scale)
                        + 0.25 * abs(prof_a.pattern_regularity - prof_b.pattern_regularity)
                    )
                    pen = compute_correlated_finish_penalty(
                        processing_diff=prof_a.processing_level - prof_b.processing_level,
                        roughness_diff=prof_a.surface_roughness - prof_b.surface_roughness,
                        border_diff=prof_a.border_prominence - prof_b.border_prominence,
                        regularity_diff=prof_a.pattern_regularity - prof_b.pattern_regularity,
                        directionality_diff=oriented_directionality_diff(prof_a, prof_b),
                    )
                    corr_penalty_sum += pen.total
                    corr_discount_sum += pen.correlation_discount

    # ---- ④ multi_resolution_score ----
    mean_adj_de = adj_de_sum / float(total_edges) if total_edges > 0 else 0.0
    near_score = max(0.0, min(1.0, 1.0 - max(0.0, mean_adj_de - 0.04) / 0.22))

    all_labs = np.array(
        [_get_oklab(st, eval_f) for st, eval_f in zip(states, cell_eval_faces, strict=True)],
        dtype=np.float64,
    )
    prim_labs = np.array(
        [_get_oklab(resolved_primary, eval_f) for eval_f in cell_eval_faces],
        dtype=np.float64,
    )
    mean_surface_lab = all_labs.mean(axis=0)
    mean_prim_lab = prim_labs.mean(axis=0)

    # 面ごとの非主材平均色（床 up と天井 down 混在時も同一面同士でトレンド色を算出）
    non_prim_labs_by_face: dict[str, list[tuple[float, float, float]]] = {}
    for st, eval_f in zip(states, cell_eval_faces, strict=True):
        if _logical_id(st.id) != primary_logical_id:
            non_prim_labs_by_face.setdefault(eval_f, []).append(_get_oklab(st, eval_f))
    mean_var_lab_by_face: dict[str, np.ndarray] = {
        eval_f: np.array(labs, dtype=np.float64).mean(axis=0)
        for eval_f, labs in non_prim_labs_by_face.items()
    }
    mean_surface_lab_by_face: dict[str, np.ndarray] = {}
    for eval_f in set(cell_eval_faces):
        f_mask = [f == eval_f for f in cell_eval_faces]
        mean_surface_lab_by_face[eval_f] = all_labs[f_mask].mean(axis=0)

    far_weighted_sum = 0.0
    far_total_weight = 0.0
    for h, w, entries in planes:
        scales = _select_downsample_scales(h, w)
        if not scales:
            continue
        valid_g = np.zeros((h, w), dtype=np.float64)
        actual_lab_g = np.zeros((h, w, 3), dtype=np.float64)
        trend_lab_g = np.zeros((h, w, 3), dtype=np.float64)
        for r, c_col, cell_idx in entries:
            valid_g[r, c_col] = 1.0
            actual_lab_g[r, c_col] = all_labs[cell_idx]
            eval_f = cell_eval_faces[cell_idx]
            if has_local_exp_prob:
                p_np = exp_prob_per_cell[cell_idx]
                p_lab_arr = prim_labs[cell_idx]
                v_lab_arr = mean_var_lab_by_face.get(eval_f, p_lab_arr)
                trend_lab_g[r, c_col] = (1.0 - p_np) * p_lab_arr + p_np * v_lab_arr
            else:
                trend_lab_g[r, c_col] = mean_surface_lab_by_face.get(eval_f, mean_surface_lab)

        plane_scale_scores: list[float] = []
        for sh, sw in scales:
            # 端数セルを切り捨てずゼロパディング＋有効セル数正規化で全エッジ窓を評価する
            bh = math.ceil(h / sh)
            bw = math.ceil(w / sw)
            pad_h = bh * sh - h
            pad_w = bw * sw - w
            v_pad = (
                np.pad(valid_g, ((0, pad_h), (0, pad_w)), mode="constant")
                if (pad_h or pad_w)
                else valid_g
            )
            act_pad = (
                np.pad(actual_lab_g, ((0, pad_h), (0, pad_w), (0, 0)), mode="constant")
                if (pad_h or pad_w)
                else actual_lab_g
            )
            trd_pad = (
                np.pad(trend_lab_g, ((0, pad_h), (0, pad_w), (0, 0)), mode="constant")
                if (pad_h or pad_w)
                else trend_lab_g
            )
            v_blk = v_pad.reshape(bh, sh, bw, sw).sum(axis=(1, 3))
            active_blk = v_blk > 0.0
            if not np.any(active_blk):
                continue
            act_blk = act_pad.reshape(bh, sh, bw, sw, 3).sum(axis=(1, 3))
            trd_blk = trd_pad.reshape(bh, sh, bw, sw, 3).sum(axis=(1, 3))
            act_mean = act_blk[active_blk] / v_blk[active_blk, None]
            trd_mean = trd_blk[active_blk] / v_blk[active_blk, None]
            res_de = np.linalg.norm(act_mean - trd_mean, axis=1)
            blk_weights = v_blk[active_blk]
            mean_res_de = float(np.sum(res_de * blk_weights) / np.sum(blk_weights))
            plane_scale_scores.append(
                max(0.0, min(1.0, 1.0 - max(0.0, mean_res_de - 0.015) / 0.12))
            )

        if plane_scale_scores:
            plane_weight = float(len(entries))
            far_weighted_sum += (sum(plane_scale_scores) / float(len(plane_scale_scores))) * plane_weight
            far_total_weight += plane_weight

    far_score = far_weighted_sum / far_total_weight if far_total_weight > 0.0 else 1.0
    w_far = max(0.20, min(0.80, (float(viewing_distance) - 4.0) / 24.0))
    multi_resolution_score = (1.0 - w_far) * near_score + w_far * far_score

    # ---- ⑤ boundary_score ----
    end_grain_exposed: list[tuple[int, int, int]] = []
    unprotected_end_discord_sum = 0.0
    for pos, st in zip(coords, states, strict=True):
        rec_st = index.get(st.id)
        if rec_st is None or not ("axis" in rec_st.properties or "axis" in rec_st.default_properties):
            continue
        if is_six_face_uniform(st.id, index):
            continue
        d_end = compute_end_face_discord(st.id, index)
        if d_end <= 0.0:
            continue
        axis = st.get("axis") or rec_st.default_properties.get("axis") or "y"
        axis_offsets = (
            (Vec3(1, 0, 0), Vec3(-1, 0, 0))
            if axis == "x"
            else (
                (Vec3(0, 0, 1), Vec3(0, 0, -1))
                if axis == "z"
                else (Vec3(0, 1, 0), Vec3(0, -1, 0))
            )
        )
        exposed_end_count = 0
        for off in axis_offsets:
            nbr_pos = pos + off
            if not world_bounds.contains(nbr_pos) or not is_opaque_full_cube(
                volume.get(nbr_pos), block_index=index, block_data=block_data
            ):
                exposed_end_count += 1
        if exposed_end_count > 0:
            if find_six_sided_sibling(st.id, index) is not None:
                end_grain_exposed.append((pos.x, pos.y, pos.z))
            else:
                unprotected_end_discord_sum += d_end * (exposed_end_count / 2.0)

    end_grain_rate = len(end_grain_exposed) / float(n)
    unprotected_end_penalty = 0.85 * (unprotected_end_discord_sum / float(n))
    grain_conflict_rate = grain_conflict_edges / float(total_edges) if total_edges > 0 else 0.0
    het_mean_seam_diff = seam_diff_sum / float(het_edges) if het_edges > 0 else 0.0
    seam_penalty = 0.75 * max(0.0, het_mean_seam_diff - 0.15)
    boundary_score = max(
        0.0,
        min(
            1.0,
            1.0
            - 3.0 * end_grain_rate
            - unprotected_end_penalty
            - 2.5 * grain_conflict_rate
            - seam_penalty,
        ),
    )

    # ---- ⑥ primary_dominance_score ----
    p_0 = primary_count / float(n)
    non_prim_counts = [cnt for lid, cnt in logical_counts.items() if lid != primary_logical_id]
    p_2 = (max(non_prim_counts) / float(n)) if non_prim_counts else 0.0
    centroid_delta_e = float(np.linalg.norm(mean_surface_lab - mean_prim_lab))

    def _is_core_dominant_block(st_item: BlockState, eval_f: str) -> bool:
        if _logical_id(st_item.id) == primary_logical_id:
            return True
        prim_lab_f = _get_oklab(resolved_primary, eval_f)
        if _oklab_dist(_get_oklab(st_item, eval_f), prim_lab_f) > 0.08:
            return False
        prim_prof_f = _get_profile(resolved_primary, eval_f)
        prim_info_f = _get_info(resolved_primary, eval_f)
        if prim_prof_f is None or prim_info_f is None:
            return True
        prof_b = _get_profile(st_item, eval_f)
        info_b = _get_info(st_item, eval_f)
        if prof_b is None or info_b is None:
            return False
        return (
            prof_b.material == prim_prof_f.material
            and abs(info_b - prim_info_f) <= 0.12
            and abs(prof_b.surface_roughness - prim_prof_f.surface_roughness) <= 0.20
            and abs(prof_b.processing_level - prim_prof_f.processing_level) <= 0.25
            and abs(prof_b.border_prominence - prim_prof_f.border_prominence) <= 0.18
        )

    core_dom_mask = [
        _is_core_dominant_block(st, eval_f)
        for st, eval_f in zip(states, cell_eval_faces, strict=True)
    ]
    visited = [False] * n
    max_comp = 0
    for start_idx in range(n):
        if visited[start_idx] or not core_dom_mask[start_idx]:
            continue
        comp_size = 0
        q: deque[int] = deque([start_idx])
        visited[start_idx] = True
        while q:
            cur = q.popleft()
            comp_size += 1
            cur_pos = coords[cur]
            for delta in (
                Vec3(1, 0, 0),
                Vec3(-1, 0, 0),
                Vec3(0, 1, 0),
                Vec3(0, -1, 0),
                Vec3(0, 0, 1),
                Vec3(0, 0, -1),
            ):
                nxt = pos_to_idx.get(cur_pos + delta)
                if nxt is not None and not visited[nxt] and core_dom_mask[nxt]:
                    visited[nxt] = True
                    q.append(nxt)
        if comp_size > max_comp:
            max_comp = comp_size
    primary_lcc_ratio = max_comp / float(n)

    # セル単位サリエンシー重みによるサリエンシー非主材占有率 m_sal
    total_sal_weight = 0.0
    non_prim_sal_weight = 0.0
    for st, eval_f in zip(states, cell_eval_faces, strict=True):
        if _logical_id(st.id) == primary_logical_id:
            total_sal_weight += 1.0
            continue
        prof_b = _get_profile(st, eval_f)
        info_b = _get_info(st, eval_f)
        prim_prof_f = _get_profile(resolved_primary, eval_f)
        prim_info_f = _get_info(resolved_primary, eval_f)
        if prof_b is not None and prim_prof_f is not None and info_b is not None and prim_info_f is not None:
            di_pos = max(0.0, info_b - prim_info_f)
            db_pos = max(0.0, prof_b.border_prominence - prim_prof_f.border_prominence)
            w_sal = 1.0 + 1.4 * di_pos + 0.9 * db_pos
        else:
            w_sal = 1.0
        total_sal_weight += w_sal
        non_prim_sal_weight += w_sal
    m_sal = (non_prim_sal_weight / total_sal_weight) if total_sal_weight > 0.0 else 0.0

    if m_star is not None and m_star > 0.45:
        p_feasible = max(0.0, 1.0 - m_star)
        dom_ratio_score = max(
            0.0,
            min(1.0, 1.0 - max(0.0, (p_feasible - p_0) - 0.03) / 0.25),
        )
        de_allow = max(0.06, 0.12 * m_star)
        centroid_score = max(
            0.0,
            min(1.0, 1.0 - max(0.0, centroid_delta_e - de_allow) / 0.15),
        )
        lcc_target = max(0.25, p_feasible * 0.70)
        lcc_score = max(0.0, min(1.0, primary_lcc_ratio / lcc_target))
        base_dom_score = 0.45 * dom_ratio_score + 0.30 * centroid_score + 0.25 * lcc_score
        mean_var_sal = (non_prim_sal_weight / float(non_primary_count)) if non_primary_count > 0 else 1.0
        exp_sal_share = (
            (m_star * mean_var_sal) / ((1.0 - m_star) + m_star * mean_var_sal)
            if ((1.0 - m_star) + m_star * mean_var_sal) > 0.0
            else 0.0
        )
        m_allow = exp_sal_share + 0.12
    else:
        req_p0 = max(0.45, p_2 + 0.12)
        mode_score = 1.0 if p_0 >= req_p0 else max(0.0, min(1.0, 1.0 - (req_p0 - p_0) / 0.35))
        centroid_score = (
            1.0
            if centroid_delta_e <= 0.06
            else max(0.0, min(1.0, 1.0 - (centroid_delta_e - 0.06) / 0.15))
        )
        lcc_score = max(0.0, min(1.0, primary_lcc_ratio / 0.50))
        base_dom_score = 0.45 * mode_score + 0.30 * centroid_score + 0.25 * lcc_score
        m_allow = 0.48

    salience_penalty = min(0.45, 1.8 * max(0.0, m_sal - m_allow))
    primary_dominance_score = max(0.0, min(1.0, base_dom_score - salience_penalty))

    # ---- ⑦ correlation_adjusted_score ----
    mean_corr_pen = corr_penalty_sum / float(total_edges) if total_edges > 0 else 0.0
    mean_corr_discount = corr_discount_sum / float(het_edges) if het_edges > 0 else 0.0
    correlation_adjusted_score = max(0.0, min(1.0, 1.0 - mean_corr_pen / 0.35))

    overall_score = (
        0.18 * mixing_ratio_score
        + 0.14 * local_density_score
        + 0.14 * isolation_score
        + 0.14 * multi_resolution_score
        + 0.14 * boundary_score
        + 0.14 * primary_dominance_score
        + 0.12 * correlation_adjusted_score
    )

    issues: list[str] = []
    if m_star is not None and eff_ratio_err > ratio_tol:
        issues.append(f"mixing_ratio_out_of_tolerance(err={eff_ratio_err:.4f} > {ratio_tol:.4f})")
    if hotspot_coords and local_density_score < 0.70:
        issues.append(f"local_density_hotspots(count={len(hotspot_coords)})")
    if isolated_coords and isolation_score < 0.70:
        issues.append(f"isolated_blocks(count={len(isolated_coords)})")
    if multi_resolution_score < 0.70:
        issues.append(f"multi_resolution_mottling(score={multi_resolution_score:.3f})")
    if end_grain_exposed:
        issues.append(f"end_grain_exposed(count={len(end_grain_exposed)})")
    if grain_conflict_edges > 0:
        issues.append(f"wood_grain_orthogonal_conflict(edges={grain_conflict_edges})")
    if primary_dominance_score < 0.65:
        issues.append(f"primary_dominance_weak(p0={p_0:.3f}, deltaE={centroid_delta_e:.4f})")
    if correlation_adjusted_score < 0.65:
        issues.append(f"correlated_finish_mismatch(score={correlation_adjusted_score:.3f})")

    passed = (
        overall_score >= 0.72
        and (m_star is None or eff_ratio_err <= ratio_tol)
        and len(end_grain_exposed) == 0
        and grain_conflict_edges == 0
        and min(
            mixing_ratio_score,
            local_density_score,
            isolation_score,
            multi_resolution_score,
            boundary_score,
            primary_dominance_score,
            correlation_adjusted_score,
        )
        >= 0.50
    )

    return TexturingQualityReport(
        overall_score=round(overall_score, 6),
        passed=passed,
        evaluated_cells=n,
        primary_block=resolved_primary,
        actual_mix_ratio=round(m_hat, 6),
        mixing_ratio_score=round(mixing_ratio_score, 6),
        local_density_score=round(local_density_score, 6),
        isolation_score=round(isolation_score, 6),
        multi_resolution_score=round(multi_resolution_score, 6),
        boundary_score=round(boundary_score, 6),
        primary_dominance_score=round(primary_dominance_score, 6),
        correlation_adjusted_score=round(correlation_adjusted_score, 6),
        mixing_ratio_error=round(mixing_ratio_error, 6),
        total_variation_distance=round(tv_distance, 6) if tv_distance is not None else None,
        hotspots=tuple(hotspot_coords),
        isolated_cells=tuple(isolated_coords),
        end_grain_exposed_cells=tuple(end_grain_exposed),
        grain_conflict_edges=grain_conflict_edges,
        correlation_discount=round(mean_corr_discount, 6),
        centroid_delta_e=round(centroid_delta_e, 6),
        primary_lcc_ratio=round(primary_lcc_ratio, 6),
        issues=tuple(issues),
        details={
            "nearScore": round(near_score, 6),
            "farScore": round(far_score, 6),
            "meanAdjDeltaE": round(mean_adj_de, 6),
            "totalEdges": total_edges,
            "heterogeneousEdges": het_edges,
            "primaryShare": round(p_0, 6),
            "secondMaterialShare": round(p_2, 6),
            "visualSalienceShare": round(m_sal, 6),
            "ratioTolerance": round(ratio_tol, 6),
            "planeCount": len(planes),
            "dominantEvalFace": dominant_face,
        },
    )
