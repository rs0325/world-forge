"""全 74 種 axis ブロック共通の 5 要素統一連続スコア方向最適化エンジン（Issue #60）。

ブロック ID 文字列分岐・ハードコードに一切依存せず、``BlockIndex`` の面別視覚属性と
``resolve_visual_profile`` / ``compute_mixing_compatibility`` のみから以下を算出する:

1. ``is_six_face_uniform``: 側面と端面の視覚プロファイル比較による 6 面同質判定
2. ``find_six_sided_sibling``: 同一 ``(material, sub_material)``・側面特徴一致による
   6 面同質側面材の自動導出（MC 26.4.1 全 24 ペア）
3. ``compute_end_face_discord``: 端面と側面の視覚違和感スカラー ``D_end(b) >= 0``
4. ``evaluate_axis_orientation``: 実露出面ベースの 5 要素統一連続スコアによる最適軸・
   6 面保護昇格評価
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Literal
from weakref import WeakKeyDictionary

from worldforge.blockdata.index import BlockIndex, default_block_index
from worldforge.model.block import BlockState

__all__ = [
    "AxisOrientationEvaluation",
    "OrientationContext",
    "compute_end_face_discord",
    "evaluate_axis_orientation",
    "find_six_sided_sibling",
    "is_six_face_uniform",
]

_UNIFORM_CACHE: WeakKeyDictionary[BlockIndex, dict[str, bool]] = WeakKeyDictionary()
_SIBLING_CACHE: WeakKeyDictionary[BlockIndex, dict[str, str | None]] = WeakKeyDictionary()
_DISCORD_CACHE: WeakKeyDictionary[BlockIndex, dict[str, float]] = WeakKeyDictionary()

_AXIS_END_FACES: Mapping[str, frozenset[str]] = MappingProxyType(
    {
        "x": frozenset({"east", "west"}),
        "y": frozenset({"up", "down"}),
        "z": frozenset({"north", "south"}),
    }
)


@dataclass(frozen=True, slots=True)
class OrientationContext:
    """軸付きブロックの設置方向評価コンテキスト。"""

    role: str
    primary_faces: tuple[str, ...]
    exposed_areas: Mapping[str, float]
    long_horiz_axis: Literal["x", "z"] = "x"
    span_axis: Literal["x", "z"] | None = None
    reference_partner: BlockState | str | None = None
    neighbor_axes: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class AxisOrientationEvaluation:
    """5 要素統一連続スコアによる軸方向評価結果。"""

    resolved_state: BlockState
    chosen_axis: str
    axis_scores: Mapping[str, float]
    end_exposure_ratio: float
    used_six_sided_protection: bool


def _normalize_id(block_id: str) -> str:
    return block_id if ":" in block_id else f"minecraft:{block_id}"


def _parse_block_input(block: BlockState | str) -> BlockState:
    if isinstance(block, BlockState):
        return block
    raw = str(block).strip()
    if "[" in raw:
        return BlockState.parse(raw)
    return BlockState.of(_normalize_id(raw))


def _oklab_delta_e(
    lab_a: tuple[float, float, float] | None,
    lab_b: tuple[float, float, float] | None,
) -> float | None:
    if lab_a is None or lab_b is None:
        return None
    return math.sqrt(
        (lab_a[0] - lab_b[0]) ** 2
        + (lab_a[1] - lab_b[1]) ** 2
        + (lab_a[2] - lab_b[2]) ** 2
    )


def _reference_axis_and_end_face(
    block_id: str,
    index: BlockIndex,
) -> tuple[BlockState, str]:
    """基準軸状態と対応する端面名を返す。"""
    rec = index.get(block_id)
    if rec is not None:
        allowed = rec.properties.get("axis")
        if allowed:
            if "y" in allowed:
                return BlockState.of(block_id, axis="y"), "up"
            ref_axis = "x" if "x" in allowed else str(allowed[0])
            end_face = "east" if ref_axis == "x" else ("south" if ref_axis == "z" else "up")
            return BlockState.of(block_id, axis=ref_axis), end_face
        default_axis = rec.default_properties.get("axis")
        if default_axis in ("x", "y", "z"):
            end_face = "up" if default_axis == "y" else ("east" if default_axis == "x" else "south")
            return BlockState.of(block_id, axis=default_axis), end_face
    return BlockState.of(block_id), "up"


def is_six_face_uniform(
    block_id: str,
    index: BlockIndex | None = None,
) -> bool:
    """基準軸状態での側面と端面の視覚プロファイル比較から 6 面同質かを判定する。"""
    from worldforge.ir.palette_resolver import resolve_visual_profile

    idx = default_block_index() if index is None else index
    norm_id = _normalize_id(block_id)
    cache = _UNIFORM_CACHE.setdefault(idx, {})
    cached = cache.get(norm_id)
    if cached is not None:
        return cached

    ref_state, end_face = _reference_axis_and_end_face(norm_id, idx)
    p_side = resolve_visual_profile(ref_state, idx, face="north")
    p_end = resolve_visual_profile(ref_state, idx, face=end_face)
    if p_side is None or p_end is None:
        cache[norm_id] = False
        return False

    de = _oklab_delta_e(p_side.target_oklab, p_end.target_oklab)
    color_match = (de is not None and de < 1e-3) or (
        p_side.target_oklab is None and p_end.target_oklab is None
    )
    uniform = (
        p_side.directionality_kind == p_end.directionality_kind
        and abs(p_side.directionality_strength - p_end.directionality_strength) < 1e-4
        and abs(p_side.pattern_regularity - p_end.pattern_regularity) < 1e-4
        and abs(p_side.border_prominence - p_end.border_prominence) < 1e-4
        and color_match
    )
    cache[norm_id] = uniform
    return uniform


def find_six_sided_sibling(
    block_id: str,
    index: BlockIndex | None = None,
) -> str | None:
    """同一 ``BlockIndex`` 内から側面外観が一致する 6 面同質側面材を自動導出する。

    ブロック ID 文字列ルールを一切使わず、``(material, sub_material)``・フルブロック・
    不透過・``axis`` 保有・``is_six_face_uniform``・側面 ``VisualProfile`` 一致のみで判定する。
    """
    from worldforge.ir.palette_resolver import resolve_visual_profile

    idx = default_block_index() if index is None else index
    norm_id = _normalize_id(block_id)
    cache = _SIBLING_CACHE.setdefault(idx, {})
    if norm_id in cache:
        return cache[norm_id]

    rec = idx.get(norm_id)
    if rec is None or rec.sub_material is None:
        cache[norm_id] = None
        return None
    if not ("axis" in rec.properties or "axis" in rec.default_properties):
        cache[norm_id] = None
        return None
    if is_six_face_uniform(norm_id, idx):
        cache[norm_id] = None
        return None

    src_state, _ = _reference_axis_and_end_face(norm_id, idx)
    p_src = resolve_visual_profile(src_state, idx, face="north")
    if p_src is None:
        cache[norm_id] = None
        return None

    best_id: str | None = None
    best_dist = float("inf")
    for cand in idx._records:
        if cand.block_id == norm_id:
            continue
        if cand.material != rec.material or cand.sub_material != rec.sub_material:
            continue
        if cand.shape != "full" or cand.translucent:
            continue
        if not ("axis" in cand.properties or "axis" in cand.default_properties):
            continue
        if not is_six_face_uniform(cand.block_id, idx):
            continue

        cand_state, _ = _reference_axis_and_end_face(cand.block_id, idx)
        p_cand = resolve_visual_profile(cand_state, idx, face="north")
        if p_cand is None:
            continue
        if p_cand.directionality_kind != p_src.directionality_kind:
            continue
        d_str = abs(p_cand.directionality_strength - p_src.directionality_strength)
        d_reg = abs(p_cand.pattern_regularity - p_src.pattern_regularity)
        d_brd = abs(p_cand.border_prominence - p_src.border_prominence)
        d_rgh = abs(p_cand.surface_roughness - p_src.surface_roughness)
        d_cmp = abs(p_cand.visual_complexity - p_src.visual_complexity)
        d_prc = abs(p_cand.processing_level - p_src.processing_level)
        if max(d_str, d_reg, d_brd, d_rgh, d_cmp, d_prc) >= 1e-3:
            continue

        de = _oklab_delta_e(p_src.target_oklab, p_cand.target_oklab)
        if de is None or de >= 1e-3:
            continue

        total_dist = de + d_str + d_reg + d_brd + d_rgh + d_cmp + d_prc
        if total_dist < best_dist or (total_dist == best_dist and (best_id is None or cand.block_id < best_id)):
            best_dist = total_dist
            best_id = cand.block_id

    cache[norm_id] = best_id
    return best_id


def compute_end_face_discord(
    block_id: str,
    index: BlockIndex | None = None,
) -> float:
    """側面と端面の視覚違和感スカラー ``D_end(b) >= 0`` を算出する。"""
    from worldforge.ir.palette_resolver import resolve_visual_profile

    idx = default_block_index() if index is None else index
    norm_id = _normalize_id(block_id)
    cache = _DISCORD_CACHE.setdefault(idx, {})
    cached = cache.get(norm_id)
    if cached is not None:
        return cached

    if is_six_face_uniform(norm_id, idx):
        cache[norm_id] = 0.0
        return 0.0

    ref_state, end_face = _reference_axis_and_end_face(norm_id, idx)
    p_s = resolve_visual_profile(ref_state, idx, face="north")
    p_e = resolve_visual_profile(ref_state, idx, face=end_face)
    if p_s is None or p_e is None:
        cache[norm_id] = 0.0
        return 0.0

    de = _oklab_delta_e(p_s.target_oklab, p_e.target_oklab)
    de_val = de if de is not None else 0.0
    grid_ind = 1.0 if p_e.directionality_kind == "grid" else 0.0

    discord = (
        0.35 * p_e.border_prominence
        + 0.25 * max(0.0, p_e.border_prominence - p_s.border_prominence)
        + 0.25 * p_e.directionality_strength * grid_ind
        + 0.20 * max(0.0, p_s.pattern_regularity - p_e.pattern_regularity)
        + 1.20 * min(0.35, de_val)
    )
    val = round(max(0.0, discord), 6)
    cache[norm_id] = val
    return val


def _candidate_axes_for_block(block_id: str, index: BlockIndex) -> tuple[str, ...]:
    rec = index.get(block_id)
    if rec is not None:
        axes = rec.properties.get("axis")
        if axes:
            return tuple(str(a) for a in axes)
        def_axis = rec.default_properties.get("axis")
        if def_axis is not None:
            return ("x", "y", "z")
    return ()


def _end_faces_for_axis(uniform: bool, axis: str) -> frozenset[str]:
    if uniform:
        return frozenset()
    return _AXIS_END_FACES.get(axis, frozenset())


def _wall_tangent_and_normal(
    primary_faces: tuple[str, ...],
    long_horiz_axis: Literal["x", "z"],
) -> tuple[str, str]:
    for f in primary_faces:
        if f in ("north", "south"):
            return "x", "z"
        if f in ("east", "west"):
            return "z", "x"
    a_tan = long_horiz_axis
    a_norm = "z" if a_tan == "x" else "x"
    return a_tan, a_norm


def evaluate_axis_orientation(
    block: BlockState | str,
    ctx: OrientationContext,
    index: BlockIndex | None = None,
) -> AxisOrientationEvaluation:
    """全 74 種 axis ブロック共通の 5 要素統一連続スコアで最適軸と 6 面保護昇格を評価する。"""
    from worldforge.ir.palette_resolver import (
        compute_mixing_compatibility,
        compute_structural_information,
        resolve_visual_profile,
    )

    idx = default_block_index() if index is None else index
    parsed = _parse_block_input(block)
    block_id = parsed.id
    cand_axes = _candidate_axes_for_block(block_id, idx)
    if not cand_axes:
        return AxisOrientationEvaluation(
            resolved_state=parsed,
            chosen_axis=parsed.get("axis") or "",
            axis_scores=MappingProxyType({}),
            end_exposure_ratio=0.0,
            used_six_sided_protection=False,
        )

    uniform = is_six_face_uniform(block_id, idx)
    d_end = compute_end_face_discord(block_id, idx)
    sibling_id = None if uniform else find_six_sided_sibling(block_id, idx)
    eta_protect = 0.12 if sibling_id is not None else 1.00

    # 基準側面からの鉛直フルーティング指標 F_flute(b)
    ref_state, _ = _reference_axis_and_end_face(block_id, idx)
    p_side_ref = resolve_visual_profile(ref_state, idx, face="north")
    if p_side_ref is not None and p_side_ref.directionality_kind == "vertical":
        f_flute = p_side_ref.pattern_regularity * p_side_ref.directionality_strength
    else:
        f_flute = 0.0

    primary_faces = ctx.primary_faces
    if not primary_faces:
        if ctx.exposed_areas:
            top_face = max(ctx.exposed_areas.items(), key=lambda kv: (kv[1], kv[0]))[0]
            primary_faces = (top_face,)
        else:
            primary_faces = ("south",)
    primary_set = frozenset(primary_faces)
    lead_face = primary_faces[0]

    role = ctx.role.strip().lower()
    a_tan, a_norm = _wall_tangent_and_normal(primary_faces, ctx.long_horiz_axis)

    ref_partner_state: BlockState | None = None
    ref_partner_profile_lead = None
    if ctx.reference_partner is not None:
        rp = _parse_block_input(ctx.reference_partner)
        if rp.id != block_id:
            ref_partner_state = rp
            ref_partner_profile_lead = resolve_visual_profile(rp, idx, face=lead_face)

    axis_scores: dict[str, float] = {}
    axis_end_ratios: dict[str, float] = {}
    axis_end_areas: dict[str, float] = {}

    for a in cand_axes:
        st_a = parsed.with_property("axis", a)
        f_end = _end_faces_for_axis(uniform, a)

        # ---- 要素 1: 主露出面スコア E_1(a) ----
        q_vals: list[float] = []
        s_mix_vals: list[float] = []
        all_partner_compat = ref_partner_state is not None
        lead_profile = None

        for f in primary_faces:
            pf = resolve_visual_profile(st_a, idx, face=f)
            if f == lead_face:
                lead_profile = pf
            if pf is None:
                q_vals.append(0.0)
                all_partner_compat = False
                continue
            i_struct = compute_structural_information(pf)
            hv_ind = 1.0 if pf.directionality_kind in ("horizontal", "vertical") else 0.0
            grid_ind = 1.0 if pf.directionality_kind == "grid" else 0.0
            end_ind = 1.0 if f in f_end else 0.0
            q_face = (
                0.35 * pf.pattern_regularity
                + 0.25 * i_struct
                + 0.20 * pf.directionality_strength * hv_ind
                - 0.20 * pf.border_prominence * grid_ind
                - 0.35 * d_end * end_ind
            )
            q_vals.append(q_face)

            if ref_partner_state is not None:
                mix_res = compute_mixing_compatibility(ref_partner_state, st_a, idx, face=f)
                if mix_res.compatible:
                    s_mix_vals.append(mix_res.score)
                else:
                    all_partner_compat = False

        q_bar = sum(q_vals) / float(len(q_vals)) if q_vals else 0.0
        if all_partner_compat and s_mix_vals:
            s_bar = sum(s_mix_vals) / float(len(s_mix_vals))
            e1 = 0.45 * q_bar + 0.55 * s_bar
        else:
            e1 = q_bar

        # ---- 要素 2: 副露出面・端面露出率の連続ペナルティ E_2(a) ----
        a_end = 0.0
        a_primary = 0.0
        for f, raw_area in ctx.exposed_areas.items():
            area = float(raw_area)
            if area <= 0.0:
                continue
            w_f = 2.0 if f in primary_set else 1.0
            if f in f_end:
                a_end += w_f * area
            else:
                a_primary += w_f * area
        denom = a_primary + a_end
        end_ratio = (a_end / denom) if denom > 0.0 else 0.0
        e2 = -0.85 * eta_protect * d_end * end_ratio

        # ---- 要素 3: 構造的役割重み E_3(a) ----
        k_1 = lead_profile.directionality_kind if lead_profile is not None else "isotropic"
        s_1 = lead_profile.directionality_strength if lead_profile is not None else 0.0
        e3 = 0.0
        if role == "pillar":
            if a == "y":
                e3 = 0.35 + (0.20 * s_1 if k_1 == "vertical" else 0.0)
            else:
                e3 = -0.25
        elif role in ("beam", "lintel"):
            if ctx.span_axis is not None and a == ctx.span_axis:
                e3 = 0.40
            elif a != "y":
                e3 = 0.10
            else:
                e3 = -0.25
        elif role in ("floor", "ceiling", "roof"):
            e3 = 0.22 if a != "y" else -0.18
        elif role in ("wall", "foundation", "plinth", "gable_wall"):
            if a == a_norm:
                e3 = -0.30
            elif a == "y":
                if k_1 == "horizontal":
                    e3 = 0.20 * s_1 + 0.08
                elif k_1 == "vertical":
                    e3 = 0.60 * f_flute - 0.15
                else:
                    e3 = 0.0
            elif a == a_tan:
                if k_1 == "horizontal":
                    e3 = 0.12 * s_1 + 0.04
                else:
                    e3 = 0.0
        elif role == "trim":
            if ctx.span_axis is not None and a == ctx.span_axis:
                e3 = 0.18
            elif a == "y":
                e3 = 0.12

        # ---- 要素 4: 周辺との整合性 E_4(a) ----
        e4 = 0.0
        if role in ("floor", "ceiling", "roof") and a == ctx.long_horiz_axis:
            e4 += 0.08
        if ctx.neighbor_axes:
            match_rate = sum(1 for na in ctx.neighbor_axes if na == a) / float(len(ctx.neighbor_axes))
            e4 += 0.14 * match_rate
        if (
            all_partner_compat
            and ref_partner_profile_lead is not None
            and lead_profile is not None
            and ref_partner_profile_lead.directionality_kind in ("horizontal", "vertical")
            and k_1 in ("horizontal", "vertical")
        ):
            s_min = min(ref_partner_profile_lead.directionality_strength, s_1)
            if ref_partner_profile_lead.directionality_kind == k_1:
                e4 += 0.16 * s_min
            else:
                e4 -= 0.16 * s_min

        axis_scores[a] = round(e1 + e2 + e3 + e4, 6)
        axis_end_ratios[a] = round(end_ratio, 6)
        axis_end_areas[a] = a_end

    # ---- 要素 5: 明示指定最優先 ----
    explicit_axis = parsed.get("axis")
    if explicit_axis is not None and explicit_axis in cand_axes:
        return AxisOrientationEvaluation(
            resolved_state=parsed,
            chosen_axis=explicit_axis,
            axis_scores=MappingProxyType(axis_scores),
            end_exposure_ratio=axis_end_ratios.get(explicit_axis, 0.0),
            used_six_sided_protection=False,
        )

    # 最良軸選定（完全同点時は long_horiz_axis 最優先 → x → z → y の決定論的タイブレーク）
    default_tie_order = {"x": 1, "z": 2, "y": 3}
    chosen_axis = max(
        cand_axes,
        key=lambda a: (
            axis_scores[a],
            1 if a == ctx.long_horiz_axis else 0,
            -default_tie_order.get(a, 9),
        ),
    )

    if axis_end_areas.get(chosen_axis, 0.0) > 0.0 and sibling_id is not None:
        resolved_props = parsed.with_property("axis", chosen_axis).properties
        resolved_state = BlockState(sibling_id, resolved_props)
        used_protection = True
    else:
        resolved_state = parsed.with_property("axis", chosen_axis)
        used_protection = False

    return AxisOrientationEvaluation(
        resolved_state=resolved_state,
        chosen_axis=chosen_axis,
        axis_scores=MappingProxyType(axis_scores),
        end_exposure_ratio=axis_end_ratios.get(chosen_axis, 0.0),
        used_six_sided_protection=used_protection,
    )
