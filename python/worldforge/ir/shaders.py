"""空間相関 MaterialShader（WF-12）。

3D 低周波空間相関ノイズ（2オクターブ fBm、波長 6..14 マス）と環境勾配
（接地/基礎湿気・水際隣接・上面露出/法線・高さグラデーション）を統合し、
ゴマ塩ノイズにならない面クラスタ混色と 100% 形状・プロパティ保存置換を提供する。
銅系ブロックの 4 段階酸化ブレンドは既定で ``waxed_*`` を出力する。
"""

from __future__ import annotations

from bisect import bisect_right
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from scipy.special import erf

from worldforge.blockdata.classification import (
    _material,
    _shape_and_base,
    copper_oxidation_chain,
    copper_oxidation_stage,
)
from worldforge.blockdata.index import BlockIndex, default_block_index
from worldforge.blockdata.sidecar import DEFAULT_EXCLUDE_TAGS, _extract_context_tags, _is_nether
from worldforge.contracts.types import FACE_ORDER
from worldforge.ir.auto_state import AutoStateLinker
from worldforge.ir.blue_noise import sample_blue_noise_spatial_gaussian
from worldforge.ir.constraints import PlacementConstraints, _has_support
from worldforge.ir.distance_fields import (
    AIR_IDS as _AIR_IDS,
    NEIGHBORS as _NEIGHBORS,
    WATER_IDS as _WATER_IDS,
    compute_exposure_mask as _compute_exposure_mask,
    compute_gradient_potential,
    compute_ground_distance_factor,
    compute_water_distances as _compute_water_distances,
    compute_water_proximity_factor,
    hash_grid_3d_unit,
    required_gradient_halo,
)
from worldforge.ir.orientation import (
    OrientationContext,
    compute_end_face_discord,
    evaluate_axis_orientation,
)
from worldforge.ir.terrain import fbm_3d
from worldforge.ir.texturing_types import (
    AttributeTolerance,
    CAUSAL_GRADIENT_KINDS,
    TexturingParams,
)
from worldforge.model.block import BlockState
from worldforge.model.errors import WorldForgeError
from worldforge.model.transform import DIRECTIONS
from worldforge.model.vec import AABB, Vec3
from worldforge.storage.spool import RegionTile
from worldforge.storage.volume import BlockVolume, RegionVolume, Volume

if TYPE_CHECKING:
    from worldforge.ir.schema import ClearanceReservation

_DEFAULT_BUILDING_PRESETS_PATH = (
    Path(__file__).resolve().parents[3] / "data" / "shaders" / "building_presets.json"
)

_FANTASY_TAGS: frozenset[str] = frozenset({"NETHER", "END_FANTASY"})
_STRUCTURAL_AXIS_ROLES: frozenset[str] = frozenset({"pillar", "beam", "trim"})
_FBM_3D_SIGMA: float = 0.245


def normalize_block_id(block_id: str) -> str:
    """名前空間省略 ID を ``minecraft:`` 付きへ正規化する。"""
    if ":" in block_id:
        return block_id
    return f"minecraft:{block_id}"


def _strip_block_state(block_spec: str) -> str:
    """ブロック仕様（状態付き文字列を含む）から照合用の正規化ブロック ID を抽出する。"""
    raw = str(block_spec).strip()
    base = raw.split("[", 1)[0]
    return normalize_block_id(base)


def canonical_side_appearance_id(block_id: str) -> str:
    """同一側面外観を持つ 6 面木材を対応する log/stem ID へ正規化する。

    ``(stripped_)X_wood -> (stripped_)X_log``, ``(stripped_)X_hyphae -> (stripped_)X_stem``。
    """
    norm = normalize_block_id(block_id)
    ns, _, path = norm.partition(":")
    if path.endswith("_wood"):
        return f"{ns}:{path[:-5]}_log"
    if path.endswith("_hyphae"):
        return f"{ns}:{path[:-7]}_stem"
    return norm


def resolve_block_shape(
    block_id: str,
    *,
    block_index: BlockIndex | None = None,
    block_data: Mapping[str, Any] | None = None,
) -> str:
    """BlockData v3 または分類器からブロックの形状クラスを返す。"""
    full_id = normalize_block_id(block_id)
    if block_data is not None:
        raw = block_data.get("blocks", {}).get(full_id)
        if isinstance(raw, Mapping) and "shape" in raw:
            return str(raw["shape"])
    if block_index is not None:
        rec = block_index.get(full_id)
        if rec is not None:
            return rec.shape
    path = full_id.partition(":")[2]
    shape, _ = _shape_and_base(path)
    return shape


def resolve_block_tags(
    block_id: str,
    *,
    block_index: BlockIndex | None = None,
    block_data: Mapping[str, Any] | None = None,
) -> frozenset[str]:
    """BlockData v3 またはサイドカー分類器からブロックのコンテキストタグ集合を返す。"""
    full_id = normalize_block_id(block_id)
    path = full_id.partition(":")[2]
    if block_data is not None:
        raw = block_data.get("blocks", {}).get(full_id)
        if isinstance(raw, Mapping) and "contextTags" in raw:
            tags = {str(t) for t in raw["contextTags"]}
            if "NETHER" not in tags and _is_nether(path):
                tags.add("NETHER")
            return frozenset(tags)
    if block_index is not None:
        rec = block_index.get(full_id)
        if rec is not None:
            tags = set(rec.context_tags)
            if "NETHER" not in tags and _is_nether(path):
                tags.add("NETHER")
            return frozenset(tags)
    shape, _ = _shape_and_base(path)
    material = _material(path, set())
    return frozenset(_extract_context_tags(path, shape, material))


def is_block_excluded(
    block_id: str,
    *,
    block_index: BlockIndex | None = None,
    block_data: Mapping[str, Any] | None = None,
    allow_fantasy: bool = False,
    exclude_tags: frozenset[str] = DEFAULT_EXCLUDE_TAGS,
) -> bool:
    """``infested_*`` および ``DEFAULT_EXCLUDE_TAGS`` に該当するブロックを判定する。"""
    full_id = normalize_block_id(block_id)
    path = full_id.partition(":")[2]
    if path.startswith("infested_"):
        return True
    effective = set(exclude_tags)
    if allow_fantasy:
        effective -= _FANTASY_TAGS
    tags = resolve_block_tags(full_id, block_index=block_index, block_data=block_data)
    return bool(tags & effective)


def is_shape_and_property_compatible(
    original: BlockState,
    candidate_id: str,
    *,
    block_index: BlockIndex | None = None,
    block_data: Mapping[str, Any] | None = None,
    allow_fantasy: bool = False,
) -> bool:
    """置換先が除外タグ非該当・形状クラス完全一致・全状態プロパティ保存を満たすか検証する。"""
    cand_id = _strip_block_state(candidate_id)
    orig_id = normalize_block_id(original.id)
    if block_data is not None:
        blocks = block_data.get("blocks", {})
        raw = blocks.get(cand_id)
        if not isinstance(raw, Mapping):
            return False
        props_spec = raw.get("properties", {})
        orig_raw = blocks.get(orig_id)
        orig_props_spec = orig_raw.get("properties", {}) if isinstance(orig_raw, Mapping) else {}
    else:
        if block_index is None:
            block_index = default_block_index()
        rec = block_index.get(cand_id)
        if rec is None:
            return False
        props_spec = rec.properties
        orig_rec = block_index.get(orig_id)
        orig_props_spec = orig_rec.properties if orig_rec is not None else {}
    if is_block_excluded(
        cand_id,
        block_index=block_index,
        block_data=block_data,
        allow_fantasy=allow_fantasy,
    ):
        return False

    orig_prop_keys = {key for key, _ in original.properties}
    if "facing" in props_spec and "facing" not in orig_props_spec and "facing" not in orig_prop_keys:
        return False

    src_shape = resolve_block_shape(
        original.id, block_index=block_index, block_data=block_data
    )
    dst_shape = resolve_block_shape(
        cand_id, block_index=block_index, block_data=block_data
    )
    return src_shape == dst_shape and all(
        key in props_spec and val in props_spec[key] for key, val in original.properties
    )


def derive_shape_variant_id(
    full_block_id: str,
    target_shape: str,
    *,
    block_index: BlockIndex | None = None,
    block_data: Mapping[str, Any] | None = None,
) -> str | None:
    """フルブロック ID から同一ファミリーの指定形状バリアント ID を導出する。"""
    cand_id = normalize_block_id(full_block_id)
    if block_index is None and block_data is None:
        block_index = default_block_index()
    if target_shape == "full":
        if block_data is not None:
            return cand_id if cand_id in block_data.get("blocks", {}) else None
        return cand_id if block_index is not None and cand_id in block_index else None

    # BlockData / BlockIndex のファミリー表を優先参照
    if block_data is not None:
        blocks = block_data.get("blocks", {})
        raw = blocks.get(cand_id)
        if isinstance(raw, Mapping):
            fam = raw.get("family")
            if fam:
                variant = block_data.get("families", {}).get(fam, {}).get(target_shape)
                if isinstance(variant, str) and variant in blocks:
                    return variant
        return None
    if block_index is not None:
        rec = block_index.get(cand_id)
        if rec is not None and target_shape in rec.family_variants:
            variant = rec.family_variants[target_shape]
            return variant if variant in block_index else None

    return None


def _spatial_fbm_unit(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    *,
    seed: int,
    wavelength: float,
    octaves: int = 2,
    persistence: float = 0.5,
    lacunarity: float = 2.0,
) -> np.ndarray:
    """ゼロ平均 3D fBm を滑らかに ``[0, 1)`` へ写像する（世界座標決定論）。"""
    raw = fbm_3d(
        x,
        y,
        z,
        seed=seed,
        octaves=octaves,
        wavelength=wavelength,
        persistence=persistence,
        lacunarity=lacunarity,
    )
    # 2オクターブ 3D 勾配ノイズ（標準偏差 ~0.24）を広域 [0, 1) に展開
    mapped = 0.5 * (1.0 + np.tanh(raw * 2.5))
    return np.clip(mapped, 0.0, np.nextafter(np.float32(1.0), np.float32(0.0))).astype(
        np.float32, copy=False
    )


def _compute_texturing_potential_field(
    tex: TexturingParams,
    volume: RegionVolume,
    core: AABB,
    world_bounds: AABB,
    *,
    seed: int,
    rule_idx: int,
    ground_height: int | Mapping[tuple[int, int], int] | None,
    clearances: Sequence[ClearanceReservation],
    exposure: np.ndarray | None,
    water_distances: np.ndarray | None,
    has_damp: bool = False,
    damp_only_env: bool = False,
    ground_damp_weight: float = 0.0,
    ground_damp_height: int = 0,
    water_weight: float = 0.0,
    water_radius: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
    """2 段階割当て用の第 1 潜在場 ``(phi_tie, u_tie_1)``、第 2 場 ``(upsilon_tie, u_tie_2)``、
    正規化勾配場 ``g_field``（無勾配時は ``None``）、および湿潤独立クラスタ場 ``upsilon_damp``
    （``has_damp=False`` 時は ``None``）を返す。"""
    core_size = core.size
    wy_i = (np.arange(core_size.y, dtype=np.int64) + int(core.min.y))[:, None, None]
    wz_i = (np.arange(core_size.z, dtype=np.int64) + int(core.min.z))[None, :, None]
    wx_i = (np.arange(core_size.x, dtype=np.int64) + int(core.min.x))[None, None, :]

    rule_seed = int(seed) + rule_idx * 97
    c = float(tex.cluster_strength)
    aniso = tex.anisotropy

    # 湿潤層（damp_layers）用独立有機クラスタ場: 通常変化層がマイクロパッチでも苔は有機塊を維持
    upsilon_damp: np.ndarray | None = None
    if has_damp:
        c_damp = max(c, 0.70)
        l_damp = max(float(tex.cluster_size), 7.0)
        z_damp = sample_blue_noise_spatial_gaussian(
            wx_i,
            wy_i,
            wz_i,
            cluster_strength=c_damp,
            cluster_size=l_damp,
            seed=rule_seed + 0xD41B,
            anisotropy=(1.0, 1.0, 1.0),
        )
        upsilon_damp = 0.5 * (1.0 + erf(z_damp / math.sqrt(2.0)))
        upsilon_damp = np.clip(upsilon_damp, 0.0, np.nextafter(1.0, 0.0))

    # 第 1 場: 3D Blue Noise＋マイクロ平滑化＋異方性＋低周波 fBm 空間潜在場
    if damp_only_env and upsilon_damp is not None:
        # 湿潤専用ルールでは Stage 1 マスク自体を有機湿潤クラスタ場（低い upsilon_damp 側）へ一致させる
        u_noise = np.clip(1.0 - upsilon_damp, 0.0, np.nextafter(1.0, 0.0))
    else:
        z_noise = sample_blue_noise_spatial_gaussian(
            wx_i,
            wy_i,
            wz_i,
            cluster_strength=c,
            cluster_size=float(tex.cluster_size),
            seed=rule_seed,
            anisotropy=aniso,
        )
        u_noise = 0.5 * (1.0 + erf(z_noise / math.sqrt(2.0)))
        u_noise = np.clip(u_noise, 0.0, np.nextafter(1.0, 0.0))

        # 通常変化層と damp_layers が混在するルールでは、湿潤環境帯 (damp_env > 0) のみ
        # Stage 1 マスクを有機湿潤クラスタ場 (1 - upsilon_damp) へ連続遷移させ苔塊の穿孔を防ぐ
        if has_damp and upsilon_damp is not None:
            damp_env_arr = np.zeros((core_size.y, core_size.z, core_size.x), dtype=np.float64)
            if ground_damp_weight > 0.0 and ground_damp_height > 0:
                if isinstance(ground_height, Mapping):
                    base_y_2d = np.empty((core_size.z, core_size.x), dtype=np.float64)
                    fallback_y = float(world_bounds.min.y)
                    for lz_idx in range(core_size.z):
                        wz_val = int(core.min.z) + lz_idx
                        for lx_idx in range(core_size.x):
                            wx_val = int(core.min.x) + lx_idx
                            base_y_2d[lz_idx, lx_idx] = float(
                                ground_height.get((wx_val, wz_val), fallback_y)
                            )
                    dy = wy_i.astype(np.float64) - base_y_2d[None, :, :]
                else:
                    base_y_val = (
                        float(world_bounds.min.y)
                        if ground_height is None
                        else float(ground_height)
                    )
                    dy = wy_i.astype(np.float64) - base_y_val
                gf = np.where(
                    dy <= 0.0,
                    1.0,
                    np.maximum(0.0, 1.0 - dy / float(ground_damp_height + 1)),
                )
                np.maximum(damp_env_arr, float(ground_damp_weight) * gf, out=damp_env_arr)
            if water_distances is not None and water_weight > 0.0 and water_radius > 0:
                core_lo = core.min - volume.region.min
                wd_core = water_distances[
                    core_lo.y : core_lo.y + core_size.y,
                    core_lo.z : core_lo.z + core_size.z,
                    core_lo.x : core_lo.x + core_size.x,
                ].astype(np.float64)
                wf = np.where(
                    wd_core > float(water_radius),
                    0.0,
                    np.maximum(0.0, 1.0 - wd_core / float(water_radius + 1)),
                )
                np.maximum(damp_env_arr, float(water_weight) * wf, out=damp_env_arr)
            damp_blend = np.clip(damp_env_arr, 0.0, 1.0)
            u_noise = (1.0 - damp_blend) * u_noise + damp_blend * (1.0 - upsilon_damp)
            u_noise = np.clip(u_noise, 0.0, np.nextafter(1.0, 0.0))

    # 第 2 場: 独立シード (rule_seed + 0x9E37)・波長 max(6.0, 1.4 * cluster_size)
    psi_seed = rule_seed + 0x9E37
    psi_wavelength = max(6.0, 1.4 * float(tex.cluster_size))
    z_noise_2 = sample_blue_noise_spatial_gaussian(
        wx_i,
        wy_i,
        wz_i,
        cluster_strength=c,
        cluster_size=psi_wavelength,
        seed=psi_seed,
        anisotropy=aniso,
    )
    psi = 0.5 * (1.0 + erf(z_noise_2 / math.sqrt(2.0)))
    psi = np.clip(psi, 0.0, np.nextafter(1.0, 0.0))

    g_s = float(tex.gradient_strength)
    g_field: np.ndarray | None = None
    if g_s > 0.0:
        g_field = compute_gradient_potential(
            tex.gradient_direction,
            volume,
            core,
            world_bounds,
            gradient_length=float(tex.gradient_length),
            wave_strength=float(tex.gradient_wave_strength),
            wave_length=float(tex.gradient_wave_length),
            seed=rule_seed,
            ground_height=ground_height,
            clearances=clearances,
            exposure=exposure,
            water_distances=water_distances,
        ).astype(np.float64)
        phi = (1.0 - g_s) * u_noise + g_s * g_field
        g_s2 = g_s * g_s
        upsilon = (1.0 - g_s2) * psi + g_s2 * g_field
        if tex.gradient_direction.kind in CAUSAL_GRADIENT_KINDS:
            causal_support = (g_field > 0.0).astype(np.float64)
            upsilon = upsilon * ((1.0 - g_s) + g_s * causal_support)
    else:
        phi = u_noise
        upsilon = psi

    # 独立した世界座標決定論ハッシュによる厳密全順序タイブレーク場
    u_tie_1 = hash_grid_3d_unit(wx_i, wy_i, wz_i, rule_seed, 0x71EBA4).astype(np.float64)
    phi_tie = (1.0 - 1e-6) * phi + 1e-6 * u_tie_1
    u_tie_2 = hash_grid_3d_unit(wx_i, wy_i, wz_i, psi_seed, 0x82FCB5).astype(np.float64)
    upsilon_tie = (1.0 - 1e-6) * upsilon + 1e-6 * u_tie_2
    if upsilon_damp is not None:
        upsilon_damp = (1.0 - 1e-6) * upsilon_damp + 1e-6 * u_tie_2
    return phi_tie, u_tie_1, upsilon_tie, u_tie_2, g_field, upsilon_damp


_OrderKey = tuple[float, float, int, int, int]
_RuleMaterialCutoffs = tuple[tuple[str, _OrderKey], ...]


@dataclass(frozen=True, slots=True)
class _TwoStageRuleCutoffs:
    """2 段階割当ての共有しきい値（RegionTile ビット完全一致再生用）。"""

    non_primary_min_phi_key: _OrderKey
    var_psi_cutoffs: _RuleMaterialCutoffs
    capped_by_causal_support: bool = False
    requested_non_primary: int = 0
    support_cells: int = 0
    total_cells: int = 0


_DEG_TIER_BY_KIND: Mapping[str, float] = {
    "none": 0.0,
    "cracked": 0.30,
    "chipped": 0.30,
    "damaged": 0.30,
    "weathered": 0.55,
    "aged": 0.55,
    "exposed": 0.55,
    "mossy": 0.78,
    "oxidized": 1.00,
    "rusted": 1.00,
}


def _deg_tier(block_id: str, profile: Any | None = None) -> float:
    """``degradation_kind`` および明示接頭辞から風化段階ティアを確定定義する。

    26.4.1 では ``cracked`` と ``mossy`` が共に ``degradation_level=0.6`` のため、
    生 ``degradation_level`` ではなく種別・接頭辞で ``none < cracked < weathered < mossy < oxidized`` を保証する。
    """
    path = normalize_block_id(block_id).partition(":")[2].removeprefix("waxed_")
    if path.startswith(("oxidized_", "rusted_")):
        return 1.00
    if path.startswith("mossy_"):
        return 0.78
    if path.startswith(("weathered_", "aged_", "exposed_")):
        return 0.55
    if path.startswith(("cracked_", "chipped_", "damaged_")):
        return 0.30
    if profile is not None:
        return float(_DEG_TIER_BY_KIND.get(str(profile.degradation_kind), 0.0))
    return 0.0


def _variation_tier_and_visual_distance(
    primary_id: str,
    variation_id: str,
    *,
    block_index: BlockIndex | None = None,
) -> tuple[float, float]:
    """変化材の風化段階ティア ``deg_tier`` と正規化視覚距離 ``visual_term ∈ [0, 1]`` を返す。"""
    from worldforge.ir.palette_resolver import compute_information_scalar, resolve_visual_profile

    idx = default_block_index() if block_index is None else block_index
    p_prim = resolve_visual_profile(primary_id, idx)
    p_var = resolve_visual_profile(variation_id, idx)
    tier = _deg_tier(variation_id, p_var)
    if p_prim is None or p_var is None:
        return tier, 0.0

    if p_prim.side_oklab is not None and p_var.side_oklab is not None:
        de = math.sqrt(
            (p_prim.side_oklab[0] - p_var.side_oklab[0]) ** 2
            + (p_prim.side_oklab[1] - p_var.side_oklab[1]) ** 2
            + (p_prim.side_oklab[2] - p_var.side_oklab[2]) ** 2
        )
    else:
        de = 0.0
    di = abs(compute_information_scalar(p_var) - compute_information_scalar(p_prim))
    drough = abs(p_var.surface_roughness - p_prim.surface_roughness)
    dproc = abs(p_var.processing_level - p_prim.processing_level)
    visual_term = max(0.0, min(1.0, 1.8 * de + 0.45 * di + 0.25 * drough + 0.20 * dproc))
    return tier, visual_term


def _variation_severity(
    primary_id: str,
    variation_id: str,
    *,
    block_index: BlockIndex | None = None,
) -> float:
    """変化材の風化度・視覚差に基づくスカラー強度 ``severity(v)`` を算出する。"""
    tier, visual_term = _variation_tier_and_visual_distance(
        primary_id, variation_id, block_index=block_index
    )
    return 0.55 * tier + 0.45 * visual_term


def _stage2_priority_key(
    primary_id: str,
    variation_id: str,
    var_index: int,
    *,
    gradient_enabled: bool,
    block_index: BlockIndex | None = None,
) -> tuple[float, float, float]:
    """一括・共有しきい値・単一パス共通の Stage 2 優先順ソートキー（小さいほど高優先＝シード近傍）。

    - 第 1 キー: ``-deg_tier``（視覚差による風化段階の逆転を構造的に防止）
    - 第 2 キー:
      - 勾配有効時（``gradient_strength > 0``）: 明示指定順（``base_layers`` 後半＝シード近傍強変化を優先）
      - 無勾配時: 視覚距離降順（同値は ``base_layers`` 前方優先）
    """
    tier, visual_term = _variation_tier_and_visual_distance(
        primary_id, variation_id, block_index=block_index
    )
    if gradient_enabled:
        return (-tier, -float(var_index), -visual_term)
    return (-tier, -visual_term, float(var_index))


def _uses_texturing_pipeline(rule: MaterialLayerRule) -> bool:
    """ルールが TexturingParams 10 パラメータ新経路を使用するか判定する（銅酸化ルールは従来経路）。"""
    return rule.texturing is not None and rule.copper_oxidation is None


def _canonicalize_active_layers(
    rule: MaterialLayerRule,
    tex: TexturingParams,
) -> list[tuple[str, float]]:
    """``material_diversity`` を反映し、同一ブロック ID の重みを統合した正規化層一覧を返す。"""
    sliced = (
        rule.base_layers[: tex.material_diversity]
        if tex.material_diversity is not None
        else rule.base_layers
    )
    merged: dict[str, float] = {}
    for bid, w in sliced:
        norm = normalize_block_id(bid)
        merged[norm] = merged.get(norm, 0.0) + float(w)
    return list(merged.items())


def _extract_non_primary_env_layers(
    layers: Sequence[tuple[str, float]],
    primary_id: str,
) -> tuple[tuple[str, float], ...]:
    """環境層から主材を除外して重複排除した非主材候補列を返す。"""
    merged: dict[str, float] = {}
    for bid, w in layers:
        norm = normalize_block_id(bid)
        if norm == primary_id:
            continue
        merged[norm] = merged.get(norm, 0.0) + float(w)
    return tuple(merged.items())


def _resolve_rule_texturing_layers(
    rule: MaterialLayerRule,
    tex: TexturingParams,
) -> tuple[
    list[tuple[str, float]],
    list[tuple[str, float]],
    tuple[tuple[str, float], ...],
    tuple[tuple[str, float], ...],
]:
    """TexturingParams 経路用の ``(base_layers, resolution_layers, damp_cands, top_cands)`` を構築する。

    ``base_layers`` は ``rule.base_layers`` 由来のみを保持し、環境層専用の候補を混入させない。
    """
    base_layers = _canonicalize_active_layers(rule, tex)
    primary_id = base_layers[0][0]
    damp_active = (
        (rule.ground_damp_weight > 0.0 and rule.ground_damp_height > 0)
        or (rule.water_weight > 0.0 and rule.water_radius > 0)
    )
    top_active = rule.top_exposure_weight > 0.0
    damp_cands = (
        _extract_non_primary_env_layers(rule.damp_layers, primary_id) if damp_active else ()
    )
    top_cands = (
        _extract_non_primary_env_layers(rule.top_layers, primary_id) if top_active else ()
    )

    if not damp_cands and not top_cands:
        return base_layers, base_layers, (), ()

    resolution_layers = list(base_layers)
    seen = {bid for bid, _ in resolution_layers}
    for group in (damp_cands, top_cands):
        for bid, w in group:
            if bid not in seen:
                seen.add(bid)
                resolution_layers.append((bid, w))

    return base_layers, resolution_layers, damp_cands, top_cands


def _compute_cell_env_strengths(
    pos: Vec3,
    vol_idx: tuple[int, int, int],
    rule: MaterialLayerRule,
    *,
    default_base_y: int | Mapping[tuple[int, int], int],
    fallback_y: int,
    water_distances: np.ndarray | None,
    exposure_bits: int,
    has_damp: bool,
    has_top: bool,
) -> tuple[float, float]:
    """1 セルの湿潤環境強度 ``damp_env`` と上面露出環境強度 ``top_env`` を算出する。"""
    damp_env = 0.0
    if has_damp:
        gf = 0.0
        if rule.ground_damp_weight > 0.0 and rule.ground_damp_height > 0:
            base_y = (
                int(default_base_y.get((pos.x, pos.z), fallback_y))
                if isinstance(default_base_y, Mapping)
                else int(default_base_y)
            )
            gf = compute_ground_distance_factor(pos.y, base_y, rule.ground_damp_height)
        wf = (
            compute_water_proximity_factor(float(water_distances[vol_idx]), rule.water_radius)
            if water_distances is not None and rule.water_weight > 0.0 and rule.water_radius > 0
            else 0.0
        )
        damp_env = max(rule.ground_damp_weight * gf, rule.water_weight * wf)
    top_env = (
        rule.top_exposure_weight
        if (has_top and bool(exposure_bits & (1 << 2)))
        else 0.0
    )
    return damp_env, top_env


def _prepare_shader_spatial_fields(
    volume: RegionVolume,
    shader: MaterialShader,
    world_bounds: AABB,
) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    """``compute_rule_ratio_thresholds`` と ``apply_material_shader`` で共用する距離場・露出マスク準備。

    旧経路・銅酸化用 L1 水距離場と、``TexturingParams`` 新経路用ユークリッド水距離場を分離して算出する。
    """
    max_water_radius_l1 = max(
        (
            max(
                r.water_radius if not _uses_texturing_pipeline(r) else 0,
                r.copper_oxidation.water_radius if r.copper_oxidation is not None else 0,
            )
            for r in shader.rules
        ),
        default=0,
    )
    max_water_radius_euclid = max(
        (
            max(
                (
                    r.water_radius
                    if (_uses_texturing_pipeline(r) and r.damp_layers and r.water_weight > 0.0)
                    else 0
                ),
                (
                    required_gradient_halo(r.texturing)
                    if _uses_texturing_pipeline(r)
                    and r.texturing is not None
                    and r.texturing.gradient_strength > 0.0
                    and r.texturing.gradient_direction.kind == "water_distance"
                    else 0
                ),
            )
            for r in shader.rules
        ),
        default=0,
    )
    water_distances_l1 = _compute_water_distances(volume, max_water_radius_l1, metric="l1")
    water_distances_euclid = _compute_water_distances(
        volume, max_water_radius_euclid, metric="euclidean"
    )
    needs_exposure = any(
        r.top_exposure_weight > 0.0
        or bool(r.top_layers)
        or _rule_uses_axis_block(r)
        or (r.copper_oxidation is not None and r.copper_oxidation.top_exposure_boost > 0.0)
        or (
            r.texturing is not None
            and r.texturing.gradient_strength > 0.0
            and r.texturing.gradient_direction.kind == "boundary_distance"
        )
        for r in shader.rules
    )
    exposure = _compute_exposure_mask(volume, world_bounds) if needs_exposure else None
    return water_distances_l1, water_distances_euclid, exposure


def _is_compatible_for_cell(
    original: BlockState,
    resolved_id: str,
    *,
    attr: Any,
    block_index: BlockIndex | None,
    block_data: Mapping[str, Any] | None,
    allow_fantasy: bool,
) -> bool:
    """セル属性を考慮した形状・プロパティ互換性判定（非構造面の軸材→無軸フルブロック置換を許容）。"""
    if is_shape_and_property_compatible(
        original,
        resolved_id,
        block_index=block_index,
        block_data=block_data,
        allow_fantasy=allow_fantasy,
    ):
        return True
    if (
        not _is_structural_axis_cell(attr)
        and original.get("axis") is not None
        and resolve_block_shape(original.id, block_index=block_index, block_data=block_data) == "full"
        and resolve_block_shape(_strip_block_state(resolved_id), block_index=block_index, block_data=block_data) == "full"
    ):
        stripped_orig = BlockState(
            original.id, tuple((k, v) for k, v in original.properties if k != "axis")
        )
        return is_shape_and_property_compatible(
            stripped_orig,
            resolved_id,
            block_index=block_index,
            block_data=block_data,
            allow_fantasy=allow_fantasy,
        )
    return False


def _placement_candidate(
    state: BlockState,
    pos: Vec3,
    volume: Volume,
    index: BlockIndex,
    constraints: PlacementConstraints,
    *,
    explicit: bool = False,
    layer_spec: str | None = None,
) -> BlockState | None:
    state = constraints.copper_variant(state, index)
    if layer_spec is not None and "[" in layer_spec:
        authored = BlockState.parse(layer_spec)
        record = index.get(state.id)
        if authored.id == state.id and record is not None and record.dynamic_degradation.get("kind") == "leaf_decay":
            persistent = authored.get("persistent")
            if persistent is not None:
                state = state.with_property("persistent", persistent)
    original = volume.get(pos)
    vacant = state.id in _AIR_IDS
    neighbors = {
        face: block for face, offset in DIRECTIONS.items()
        if (block := volume.get(pos + offset)) is not None
    }
    if vacant:
        allowed = True
    elif explicit:
        allowed = constraints._rejection(state, index, neighbors) is None
    else:
        allowed = constraints.allows_candidate(state, index, neighbors=neighbors)
    if not allowed:
        return None
    if not vacant and original is not None and original.id not in _AIR_IDS and original != state:
        if index.visual_shape(original).vis_boxes16 != index.visual_shape(state).vis_boxes16:
            return None

    if constraints.normal_placement_only or constraints.survival_state_only or constraints.respect_physics:
        def read(point: Vec3) -> BlockState | None:
            return state if point == pos else volume.get(point)

        check_connections = constraints.normal_placement_only or constraints.survival_state_only
        if check_connections:
            linker = AutoStateLinker(runtime_shapes={})
            if linker.resolve_local_state(pos, state, read) != state:
                return None
        for face, block in neighbors.items():
            point = pos + DIRECTIONS[face]
            if check_connections and (
                linker.resolve_local_state(point, block, read)
                != linker.resolve_local_state(point, block, volume.get)
            ):
                return None
            if constraints.respect_physics and (record := index.get(block.id)) is not None:
                resolved = block.with_defaults(record.default_properties)
                if record.survival_rule.get("kind", "none") != "none" or record.physics_flags.get("gravity"):
                    before = {
                        direction: neighbor for direction, offset in DIRECTIONS.items()
                        if (neighbor := volume.get(point + offset)) is not None
                    }
                    after = {
                        direction: neighbor for direction, offset in DIRECTIONS.items()
                        if (neighbor := read(point + offset)) is not None
                    }
                    if _has_support(resolved, record, index, before) and not _has_support(
                        resolved, record, index, after,
                    ):
                        return None
    return state


def _resolve_texturing_cell_candidates(
    original: BlockState,
    canonical_layers: Sequence[tuple[str, float]],
    *,
    rule: MaterialLayerRule,
    pos: Vec3,
    volume: RegionVolume,
    world_bounds: AABB,
    attr: Any,
    exposure_bits: int,
    block_index: BlockIndex | None,
    block_data: Mapping[str, Any] | None,
    allow_fantasy: bool,
    compat_cache: dict[tuple[BlockState, int, str], tuple[list[tuple[str, str, float]], int]],
    rule_idx: int,
    constraints: PlacementConstraints | None = None,
    explicit_layers: bool = False,
) -> tuple[BlockState, dict[str, BlockState], dict[str, float], int, bool]:
    """1 セルの形状互換性・構造軸保護・方向最適化を評価し、解決後実素材 ID 基準の配置可能候補と端面ペナルティを返す。

    Returns:
        ``(primary_state, placeable_variations_by_id, var_end_penalties, skipped_count, has_any_compatible)``
    """
    is_struct = _is_structural_axis_cell(attr)
    cache_key = (original, rule_idx, "texturing_struct" if is_struct else "texturing_canonical")
    cached = compat_cache.get(cache_key)
    if cached is None:
        src_shape = resolve_block_shape(
            original.id, block_index=block_index, block_data=block_data
        )
        compat_triples: list[tuple[str, str, float]] = []
        skipped = 0
        for base_id, weight in canonical_layers:
            resolved_id = base_id
            base_clean_id = _strip_block_state(base_id)
            if src_shape != "full" and rule.match_family_shapes:
                cand_shape = resolve_block_shape(
                    base_clean_id, block_index=block_index, block_data=block_data
                )
                if cand_shape == "full":
                    derived = derive_shape_variant_id(
                        base_clean_id, src_shape, block_index=block_index, block_data=block_data
                    )
                    if derived is None:
                        skipped += 1
                        continue
                    resolved_id = derived
            if _is_compatible_for_cell(
                original,
                resolved_id,
                attr=attr,
                block_index=block_index,
                block_data=block_data,
                allow_fantasy=allow_fantasy,
            ):
                compat_triples.append((base_id, resolved_id, weight))
            else:
                skipped += 1
        cached = (compat_triples, skipped)
        compat_cache[cache_key] = cached

    compat_triples, skipped = cached
    if not compat_triples:
        return original, {}, {}, skipped, False

    primary_base_id = canonical_layers[0][0]
    canonical_ids = {bid for bid, _ in canonical_layers}
    valid_layers_for_orient = [(derived_id, w) for _, derived_id, w in compat_triples]
    primary_state = original
    placed = False
    placeable_vars: dict[str, BlockState] = {}
    var_end_penalties: dict[str, float] = {}

    for base_id, derived_id, _ in compat_triples:
        resolved_st, end_pen = _evaluate_oriented_replacement_state(
            original,
            derived_id,
            pos=pos,
            volume=volume,
            world_bounds=world_bounds,
            attr=attr,
            exposure_bits=exposure_bits,
            candidate_layers=valid_layers_for_orient,
            block_index=block_index,
            block_data=block_data,
        )
        if constraints is not None:
            assert block_index is not None
            candidate = _placement_candidate(
                resolved_st, pos, volume, block_index, constraints,
                explicit=explicit_layers, layer_spec=derived_id,
            )
            if candidate is None:
                skipped += 1
                continue
            resolved_st = candidate
        placed = True
        if base_id == primary_base_id:
            primary_state = resolved_st
            continue
        # 変化材が構造軸保護で元ブロックへ差し戻された場合は配置不可
        if resolved_st == original and derived_id != original.id:
            continue
        # 6 面兄弟切替先が canonical_layers に独立指定されていなければ論理素材キー (base_id) を維持する
        if resolved_st.id == derived_id or resolved_st.id not in canonical_ids:
            actual_key = base_id
        else:
            actual_key = resolved_st.id
        if actual_key == primary_base_id:
            continue
        if actual_key not in placeable_vars:
            placeable_vars[actual_key] = resolved_st
            var_end_penalties[actual_key] = end_pen

    return primary_state, placeable_vars, var_end_penalties, skipped, placed


def _validate_explicit_layers(
    rule: MaterialLayerRule, constraints: PlacementConstraints, index: BlockIndex, source_id: str | None,
) -> None:
    # 周囲に依存する条件は、派生形状の解決後に判定する。
    material = replace(constraints, respect_physics=False, normal_placement_only=False, survival_state_only=False)
    for spec, _ in (*rule.base_layers, *rule.damp_layers, *rule.top_layers):
        try:
            material.resolve_explicit(BlockState.parse(spec), index)
        except WorldForgeError as exc:
            raise WorldForgeError(f"出典 {source_id or '未指定'} のシェーダ {rule.name} に指定された {spec}。{exc}") from exc


@dataclass(frozen=True, slots=True)
class _TexturingCellRecord:
    pos: Vec3
    original: BlockState
    attr: Any
    source_id: str | None
    phi_key: _OrderKey
    psi_key: _OrderKey
    primary_state: BlockState
    placeable_vars: dict[str, BlockState]
    var_end_penalties: Mapping[str, float] = field(default_factory=dict)
    min_var_end_penalty: float = 0.0
    in_gradient_support: bool = True
    damp_env: float = 0.0
    top_env: float = 0.0
    damp_u: float | None = None


def _compute_min_var_end_penalty(
    base_layers: Sequence[tuple[str, float]],
    placeable_vars: Mapping[str, BlockState],
    var_end_penalties: Mapping[str, float],
) -> float:
    """セルで配置可能な通常変化材の最小端面ペナルティを算出する（生成側・再生側共通）。"""
    pens = [
        var_end_penalties.get(bid, 0.0)
        for bid, _ in base_layers[1:]
        if bid in placeable_vars
    ]
    return min(pens) if pens else 0.0


def _effective_stage1_phi_key(cell: _TexturingCellRecord) -> _OrderKey:
    """順位比較経路（一括・共有しきい値）専用の Stage 1 優先キーを返す。"""
    if cell.min_var_end_penalty <= 0.0:
        return cell.phi_key
    return (
        cell.phi_key[0] - 1.0 - cell.min_var_end_penalty,
        cell.phi_key[1],
        cell.phi_key[2],
        cell.phi_key[3],
        cell.phi_key[4],
    )


def _effective_var_psi_key(cell: _TexturingCellRecord, bid: str) -> _OrderKey:
    """変化材 ``bid`` のセル端面ペナルティを反映した Stage 2 優先キーを返す。"""
    pen = cell.var_end_penalties.get(bid, 0.0)
    if pen <= 0.0:
        return cell.psi_key
    return (
        cell.psi_key[0] - 1.0 - pen,
        cell.psi_key[1],
        cell.psi_key[2],
        cell.psi_key[3],
        cell.psi_key[4],
    )


def _cell_can_place_non_primary(
    cell: _TexturingCellRecord,
    base_variation_ids: Sequence[str],
    damp_cands: Sequence[tuple[str, float]],
    top_cands: Sequence[tuple[str, float]],
) -> bool:
    """セルに通常変化材または環境強度 > 0 に対応する環境材を配置可能かを判定する。"""
    if not cell.placeable_vars:
        return False
    if base_variation_ids and any(bid in cell.placeable_vars for bid in base_variation_ids):
        return True
    if damp_cands and cell.damp_env > 0.0 and any(bid in cell.placeable_vars for bid, _ in damp_cands):
        return True
    if top_cands and cell.top_env > 0.0 and any(bid in cell.placeable_vars for bid, _ in top_cands):
        return True
    return False


def _select_env_variation_for_cell(
    cell: _TexturingCellRecord,
    damp_cands: Sequence[tuple[str, float]],
    top_cands: Sequence[tuple[str, float]],
    *,
    allow_env_fallback: bool = False,
) -> BlockState | None:
    """湿潤独立クラスタ場 ``damp_u``（未設定時は ``psi_key[0]``）および ``psi_key[0]`` と
    環境強度 ``damp_env`` / ``top_env`` から環境層を優先選択する。

    ``damp_env == 0`` / ``top_env == 0`` のセルへ環境材は絶対に割り当てない。
    """
    u_damp = cell.damp_u if cell.damp_u is not None else cell.psi_key[0]
    u_top = cell.psi_key[0]
    avail_damp = (
        [(bid, w) for bid, w in damp_cands if bid in cell.placeable_vars]
        if (damp_cands and cell.damp_env > 0.0)
        else []
    )
    avail_top = (
        [(bid, w) for bid, w in top_cands if bid in cell.placeable_vars]
        if (top_cands and cell.top_env > 0.0)
        else []
    )
    if avail_damp and u_damp < cell.damp_env:
        chosen_bid = _select_weighted_layer(avail_damp, min(0.999999, u_damp / cell.damp_env))
        return cell.placeable_vars[chosen_bid]
    if avail_top and u_top < cell.top_env:
        chosen_bid = _select_weighted_layer(avail_top, min(0.999999, u_top / cell.top_env))
        return cell.placeable_vars[chosen_bid]
    if allow_env_fallback:
        if avail_damp and (not avail_top or cell.damp_env >= cell.top_env):
            chosen_bid = _select_weighted_layer(avail_damp, min(0.999999, u_damp))
            return cell.placeable_vars[chosen_bid]
        if avail_top:
            chosen_bid = _select_weighted_layer(avail_top, min(0.999999, u_top))
            return cell.placeable_vars[chosen_bid]
    return None


def _compute_env_only_mix_ratio(rule: MaterialLayerRule, tex: TexturingParams) -> float:
    """主材単独 ``base_layers`` ＋環境層のみ構成時の目標非主材比率を算出する。"""
    if tex.mix_intensity is not None:
        return max(0.0, min(1.0, float(tex.mix_intensity)))
    return min(
        0.45,
        max(rule.ground_damp_weight, rule.water_weight, rule.top_exposure_weight) * 0.5,
    )


def _assign_texturing_monolithic_and_cutoffs(
    cells: Sequence[_TexturingCellRecord],
    canonical_layers: Sequence[tuple[str, float]],
    tex: TexturingParams,
    *,
    rule: MaterialLayerRule | None = None,
    block_index: BlockIndex | None = None,
    damp_cands: Sequence[tuple[str, float]] = (),
    top_cands: Sequence[tuple[str, float]] = (),
) -> tuple[list[BlockState], _TwoStageRuleCutoffs]:
    """2 段階割当て（Stage 1: 非主材マスク確定 → Stage 2: 第 2 場による変化材・環境層配分）を実行する。

    返却する ``_TwoStageRuleCutoffs`` を ``RegionTile`` 分割時に再生することで、
    制約多素材・不足再配分・木口ガード・構造軸保護・環境層・因果限定・同値潜在場を含む全ケースで
    一括適用と 100% ビット完全一致および厳密比率保証を両立する。
    """
    n = len(cells)
    primary_id = canonical_layers[0][0]
    variation_ids = [bid for bid, _ in canonical_layers[1:]]
    has_env = bool(damp_cands or top_cands)

    if variation_ids:
        weights, exact_counts = _compute_target_weights_and_counts(canonical_layers, tex, n)
        m_raw = sum(exact_counts[1:])
    elif has_env:
        m_eff = (
            _compute_env_only_mix_ratio(rule, tex)
            if rule is not None
            else (float(tex.mix_intensity) if tex.mix_intensity is not None else 0.25)
        )
        weights = [1.0 - m_eff]
        m_raw = int(math.floor(m_eff * n + 0.5))
    else:
        weights = [1.0]
        m_raw = 0

    # Stage 1: 配置可能セル集合 E（環境専用ルールは env > 0 限定、confine_to_gradient 時は G > 0 限定）
    support_cells = sum(1 for c in cells if c.in_gradient_support)
    eligible_before_causal = [
        i
        for i, c in enumerate(cells)
        if _cell_can_place_non_primary(c, variation_ids, damp_cands, top_cands)
    ]
    eligible_indices = [i for i in eligible_before_causal if cells[i].in_gradient_support]
    m_target = min(len(eligible_indices), m_raw)
    capped_by_causal = bool(
        tex.confine_to_gradient
        and float(tex.gradient_strength) > 0.0
        and len(eligible_indices) < min(m_raw, len(eligible_before_causal))
    )
    if m_target <= 0 or (not variation_ids and not has_env):
        return (
            [c.primary_state for c in cells],
            _TwoStageRuleCutoffs(
                non_primary_min_phi_key=(math.inf, math.inf, 0, 0, 0),
                var_psi_cutoffs=(),
                capped_by_causal_support=capped_by_causal,
                requested_non_primary=m_raw,
                support_cells=support_cells,
                total_cells=n,
            ),
        )

    eligible_desc = sorted(
        eligible_indices,
        key=lambda idx: _effective_stage1_phi_key(cells[idx]),
        reverse=True,
    )
    s_np = eligible_desc[:m_target]
    non_primary_min_phi_key = _effective_stage1_phi_key(cells[s_np[-1]])

    # Stage 2 前段: 環境近傍セルを damp_layers / top_layers へ優先割当て（世界座標決定論・追加 fBm なし）
    env_assigned: dict[int, BlockState] = {}
    s_np_base: list[int] = []
    if has_env:
        env_only = not variation_ids
        for idx in s_np:
            env_st = _select_env_variation_for_cell(
                cells[idx], damp_cands, top_cands, allow_env_fallback=env_only
            )
            if env_st is not None:
                env_assigned[idx] = env_st
            elif variation_ids:
                s_np_base.append(idx)
    else:
        s_np_base = list(s_np)

    if not s_np_base or not variation_ids:
        assigned_states = [
            env_assigned[i] if i in env_assigned else cells[i].primary_state
            for i in range(n)
        ]
        return (
            assigned_states,
            _TwoStageRuleCutoffs(
                non_primary_min_phi_key=non_primary_min_phi_key,
                var_psi_cutoffs=(),
                capped_by_causal_support=capped_by_causal,
                requested_non_primary=m_raw,
                support_cells=support_cells,
                total_cells=n,
            ),
        )

    # Stage 2: 残余 S_np 内変化材割当て（制約強素材最優先・同条件は severity 降順で psi_key 降順走査）
    var_counts = _largest_remainder_counts(weights[1:], len(s_np_base))
    raw_targets = {bid: var_counts[i] for i, bid in enumerate(variation_ids)}
    eligible_in_np = {
        bid: sum(1 for idx in s_np_base if bid in cells[idx].placeable_vars)
        for bid in variation_ids
    }
    gradient_enabled = float(tex.gradient_strength) > 0.0
    priority_keys = {
        bid: _stage2_priority_key(
            primary_id,
            bid,
            idx_v,
            gradient_enabled=gradient_enabled,
            block_index=block_index,
        )
        for idx_v, bid in enumerate(variation_ids)
    }
    stage2_order = sorted(
        variation_ids,
        key=lambda bid: (
            0 if eligible_in_np[bid] < len(s_np_base) else 1,
            eligible_in_np[bid] if eligible_in_np[bid] < len(s_np_base) else 0,
            priority_keys[bid],
        ),
    )

    np_psi_desc = sorted(
        s_np_base,
        key=lambda idx: cells[idx].psi_key,
        reverse=True,
    )

    def _simulate_stage2(
        targets: Mapping[str, int],
    ) -> tuple[dict[int, str | None], dict[str, int], dict[str, _OrderKey]]:
        assigned_in_np: dict[int, str | None] = {idx: None for idx in s_np_base}
        actual_given: dict[str, int] = {bid: 0 for bid in stage2_order}
        cutoffs: dict[str, _OrderKey] = {}
        for bid in stage2_order:
            need = targets.get(bid, 0)
            if need <= 0:
                cutoffs[bid] = (math.inf, math.inf, 0, 0, 0)
                continue
            has_any_pen = any(cells[idx].var_end_penalties.get(bid, 0.0) > 0.0 for idx in s_np_base)
            ordered_idx = (
                sorted(
                    s_np_base,
                    key=lambda idx: _effective_var_psi_key(cells[idx], bid),
                    reverse=True,
                )
                if has_any_pen
                else np_psi_desc
            )
            given = 0
            last_key: _OrderKey = (math.inf, math.inf, 0, 0, 0)
            for idx in ordered_idx:
                if assigned_in_np[idx] is not None:
                    continue
                if bid in cells[idx].placeable_vars:
                    assigned_in_np[idx] = bid
                    given += 1
                    last_key = _effective_var_psi_key(cells[idx], bid)
                    if given >= need:
                        break
            actual_given[bid] = given
            if given < need:
                cutoffs[bid] = (-math.inf, -math.inf, 0, 0, 0)
            else:
                cutoffs[bid] = last_key
        return assigned_in_np, actual_given, cutoffs

    assigned_in_np, actual_given, cutoffs = _simulate_stage2(raw_targets)

    # 不足再配分: 全目標充足または進展停止まで収束させ、確定結果からカットオフを生成する
    seen_targets: set[tuple[int, ...]] = {
        tuple(raw_targets.get(bid, 0) for bid in stage2_order)
    }
    while True:
        unassigned = [idx for idx in np_psi_desc if assigned_in_np[idx] is None]
        if not unassigned:
            break
        adjusted_targets = dict(actual_given)
        expandable = [
            bid
            for bid in reversed(stage2_order)
            if eligible_in_np[bid] > actual_given[bid]
        ]
        added = 0
        for idx in unassigned:
            for bid in expandable:
                if bid in cells[idx].placeable_vars:
                    adjusted_targets[bid] += 1
                    added += 1
                    break
        if added == 0:
            break
        target_sig = tuple(adjusted_targets.get(bid, 0) for bid in stage2_order)
        if target_sig in seen_targets:
            break
        seen_targets.add(target_sig)
        assigned_in_np, actual_given, cutoffs = _simulate_stage2(adjusted_targets)

    assigned_states = [
        (
            env_assigned[i]
            if i in env_assigned
            else (
                cells[i].placeable_vars[assigned_in_np[i]]
                if assigned_in_np.get(i) is not None
                else cells[i].primary_state
            )
        )
        for i in range(n)
    ]
    cutoff_spec = _TwoStageRuleCutoffs(
        non_primary_min_phi_key=non_primary_min_phi_key,
        var_psi_cutoffs=tuple((bid, cutoffs[bid]) for bid in stage2_order),
        capped_by_causal_support=capped_by_causal,
        requested_non_primary=m_raw,
        support_cells=support_cells,
        total_cells=n,
    )
    return assigned_states, cutoff_spec


def _select_texturing_state_from_thresholds(
    cell: _TexturingCellRecord,
    canonical_layers: Sequence[tuple[str, float]],
    weights: Sequence[float],
    rule_thresholds: Any | None,
    *,
    streaming_severity_asc: Sequence[tuple[str, float]] | None = None,
    damp_cands: Sequence[tuple[str, float]] = (),
    top_cands: Sequence[tuple[str, float]] = (),
) -> BlockState:
    """共有しきい値または単一パスストリーミング条件付き区間から 1 セルの割当て状態を選択する。"""
    variation_ids = [bid for bid, _ in canonical_layers[1:]]
    has_env = bool(damp_cands or top_cands)
    if (
        (not variation_ids and not has_env)
        or not cell.in_gradient_support
        or not _cell_can_place_non_primary(cell, variation_ids, damp_cands, top_cands)
    ):
        return cell.primary_state

    # 形式 A: 2 段階共有しきい値（一括適用と 100% ビット完全一致）
    if isinstance(rule_thresholds, _TwoStageRuleCutoffs):
        if _effective_stage1_phi_key(cell) < rule_thresholds.non_primary_min_phi_key:
            return cell.primary_state
        if has_env:
            env_st = _select_env_variation_for_cell(
                cell, damp_cands, top_cands, allow_env_fallback=(not variation_ids)
            )
            if env_st is not None:
                return env_st
        if not variation_ids:
            return cell.primary_state
        for bid, min_psi_key in rule_thresholds.var_psi_cutoffs:
            if bid in cell.placeable_vars and _effective_var_psi_key(cell, bid) >= min_psi_key:
                return cell.placeable_vars[bid]
        return cell.primary_state

    # 形式 B: レガシー優先順 (material_id, min_order_key) ペア列互換
    if (
        rule_thresholds is not None
        and len(rule_thresholds) > 0
        and isinstance(rule_thresholds[0], tuple)
        and len(rule_thresholds[0]) == 2
        and isinstance(rule_thresholds[0][0], str)
    ):
        for bid, min_key in rule_thresholds:
            if bid in cell.placeable_vars and cell.phi_key >= min_key:
                return cell.placeable_vars[bid]
        return cell.primary_state

    # 形式 C: 外部指定スカラーしきい値列互換
    if rule_thresholds is not None:
        cuts = list(rule_thresholds)
        bucket = min(bisect_right(cuts, cell.phi_key[0]), len(canonical_layers) - 1)
        if bucket == 0:
            return cell.primary_state
        target_bid = canonical_layers[bucket][0]
        if target_bid in cell.placeable_vars:
            return cell.placeable_vars[target_bid]
        for alt_bid in reversed(variation_ids):
            if alt_bid in cell.placeable_vars:
                return cell.placeable_vars[alt_bid]
        return cell.primary_state

    # 形式 D: 単一パスストリーミング（Stage 1: phi_key[0] >= 1 - m_eff / Stage 2: 環境層優先 + psi_key[0] 累積区間）
    m_eff = max(0.0, min(1.0, 1.0 - float(weights[0])))
    if m_eff <= 0.0 or cell.phi_key[0] < 1.0 - m_eff:
        return cell.primary_state

    if has_env:
        env_st = _select_env_variation_for_cell(
            cell, damp_cands, top_cands, allow_env_fallback=(not variation_ids)
        )
        if env_st is not None:
            return env_st
    if not variation_ids:
        return cell.primary_state

    ordered_vars = (
        list(streaming_severity_asc)
        if streaming_severity_asc is not None
        else list(zip(variation_ids, weights[1:], strict=True))
    )
    var_w_sum = sum(w for _, w in ordered_vars)
    if var_w_sum <= 0.0:
        return cell.primary_state

    cuts_psi: list[float] = []
    acc = 0.0
    for _, w in ordered_vars[:-1]:
        acc += w / var_w_sum
        cuts_psi.append(acc)
    v_idx = min(bisect_right(cuts_psi, cell.psi_key[0]), len(ordered_vars) - 1)
    target_bid = ordered_vars[v_idx][0]
    if target_bid in cell.placeable_vars:
        return cell.placeable_vars[target_bid]
    for alt_bid, _ in reversed(ordered_vars):
        if alt_bid in cell.placeable_vars:
            return cell.placeable_vars[alt_bid]
    return cell.primary_state


def _largest_remainder_counts(weights: Sequence[float], total: int) -> list[int]:
    """最大剰余法（Hamilton 法）で非負整数カウント列を割り当てる。"""
    if total <= 0 or not weights:
        return [0] * len(weights)
    w_sum = sum(weights)
    if w_sum <= 0.0:
        counts = [0] * len(weights)
        counts[0] = total
        return counts
    exact = [(w / w_sum) * total for w in weights]
    counts = [int(math.floor(e)) for e in exact]
    rem = total - sum(counts)
    if rem > 0:
        order = sorted(
            range(len(weights)),
            key=lambda i: (-(exact[i] - counts[i]), i),
        )
        for idx in order[:rem]:
            counts[idx] += 1
    return counts


def _compute_target_weights_and_counts(
    base_layers: Sequence[tuple[str, float]],
    tex: TexturingParams,
    total_cells: int,
) -> tuple[list[float], list[int]]:
    """``TexturingParams`` から目標重み列と厳密比率保証カウント列を算出する。

    主材と変化材合計の境界を ``floor(m * N + 0.5)`` で確定した上で変化材内を
    最大剰余法で配分し、任意の ``K >= 2`` で ``|m̂ - m| <= 1/(2N)`` を厳密に保証する。
    """
    k = len(base_layers)
    if k <= 1:
        return [1.0], [total_cells]

    if tex.mix_intensity is not None:
        m = float(tex.mix_intensity)
        var_raw = [float(w) for _, w in base_layers[1:]]
        var_sum = sum(var_raw)
        if var_sum <= 0.0:
            weights = [1.0] + [0.0] * (k - 1)
        else:
            weights = [1.0 - m] + [m * (v / var_sum) for v in var_raw]
    else:
        raw = [float(w) for _, w in base_layers]
        total_w = sum(raw)
        weights = [v / total_w for v in raw] if total_w > 0.0 else [1.0] + [0.0] * (k - 1)

    m_eff = max(0.0, min(1.0, 1.0 - weights[0]))
    var_total = int(math.floor(m_eff * total_cells + 0.5))
    primary_count = total_cells - var_total
    var_counts = _largest_remainder_counts(weights[1:], var_total)
    return weights, [primary_count, *var_counts]


@dataclass(frozen=True, slots=True)
class CopperOxidationRule:
    """銅系ブロックの 4 段階酸化ブレンド規則（既定で ``waxed_*`` を出力）。"""

    intensity: float = 0.6
    waxed: bool = True
    top_exposure_boost: float = 0.25
    water_boost: float = 0.30
    water_radius: int = 4
    height_boost: float = 0.10
    noise_weight: float = 0.45
    stage_thresholds: tuple[float, float, float] = (0.25, 0.55, 0.80)

    def __post_init__(self) -> None:
        if not (0.0 <= self.intensity <= 1.0):
            raise WorldForgeError(f"copper_oxidation.intensity は 0..1 である必要があります: {self.intensity}")
        if self.water_radius < 0:
            raise WorldForgeError("copper_oxidation.water_radius は 0 以上である必要があります")
        if len(self.stage_thresholds) != 3 or not (
            0.0 <= self.stage_thresholds[0] <= self.stage_thresholds[1] <= self.stage_thresholds[2] <= 1.0
        ):
            raise WorldForgeError(
                f"stage_thresholds は 0..1 の昇順 3 要素である必要があります: {self.stage_thresholds}"
            )


@dataclass(frozen=True, slots=True)
class MaterialLayerRule:
    """対象ブロック群へ適用する空間相関クラスタ混色＋環境勾配ルール。"""

    name: str
    target_blocks: tuple[str, ...] = ()
    target_roles: tuple[str, ...] = ()
    base_layers: tuple[tuple[str, float], ...] = ()
    damp_layers: tuple[tuple[str, float], ...] = ()
    top_layers: tuple[tuple[str, float], ...] = ()
    ground_damp_weight: float = 0.0
    ground_damp_height: int = 0
    water_weight: float = 0.0
    water_radius: int = 0
    top_exposure_weight: float = 0.0
    height_gradient_weight: float = 0.0
    height_min: int | None = None
    height_max: int | None = None
    match_family_shapes: bool = True
    copper_oxidation: CopperOxidationRule | None = None
    texturing: TexturingParams | None = None
    mixing_tolerance: AttributeTolerance | None = None

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any],
        *,
        default_name: str = "rule_0",
    ) -> MaterialLayerRule:
        ox_raw = data.get("copper_oxidation")
        ox_rule: CopperOxidationRule | None = None
        if isinstance(ox_raw, CopperOxidationRule):
            ox_rule = ox_raw
        elif isinstance(ox_raw, Mapping):
            ox_rule = CopperOxidationRule(
                intensity=float(ox_raw.get("intensity", 0.6)),
                waxed=bool(ox_raw.get("waxed", True)),
                top_exposure_boost=float(ox_raw.get("top_exposure_boost", 0.25)),
                water_boost=float(ox_raw.get("water_boost", 0.30)),
                water_radius=int(ox_raw.get("water_radius", 4)),
                height_boost=float(ox_raw.get("height_boost", 0.10)),
                noise_weight=float(ox_raw.get("noise_weight", 0.45)),
                stage_thresholds=tuple(
                    float(v) for v in ox_raw.get("stage_thresholds", (0.25, 0.55, 0.80))
                ),  # type: ignore[arg-type]
            )
        tex_raw = data.get("texturing")
        tex_params: TexturingParams | None = None
        if isinstance(tex_raw, TexturingParams):
            tex_params = tex_raw
        elif isinstance(tex_raw, Mapping):
            tex_params = TexturingParams.from_dict(tex_raw)
        tol_raw = data.get("mixing_tolerance", data.get("mixingTolerance"))
        mix_tol: AttributeTolerance | None = None
        if isinstance(tol_raw, AttributeTolerance):
            mix_tol = tol_raw
        elif isinstance(tol_raw, Mapping):
            mix_tol = AttributeTolerance.from_dict(tol_raw)
        elif tol_raw is not None:
            mix_tol = AttributeTolerance.from_scalar(float(tol_raw))
        return cls(
            name=str(data.get("name", default_name)),
            target_blocks=tuple(normalize_block_id(b) for b in data.get("target_blocks", ())),
            target_roles=tuple(str(r) for r in data.get("target_roles", ())),
            base_layers=tuple(
                (normalize_block_id(str(item[0])), float(item[1]))
                for item in data.get("base_layers", ())
            ),
            damp_layers=tuple(
                (normalize_block_id(str(item[0])), float(item[1]))
                for item in data.get("damp_layers", ())
            ),
            top_layers=tuple(
                (normalize_block_id(str(item[0])), float(item[1]))
                for item in data.get("top_layers", ())
            ),
            ground_damp_weight=float(data.get("ground_damp_weight", 0.0)),
            ground_damp_height=int(data.get("ground_damp_height", 0)),
            water_weight=float(data.get("water_weight", 0.0)),
            water_radius=int(data.get("water_radius", 0)),
            top_exposure_weight=float(data.get("top_exposure_weight", 0.0)),
            height_gradient_weight=float(data.get("height_gradient_weight", 0.0)),
            height_min=(
                int(data["height_min"]) if data.get("height_min") is not None else None
            ),
            height_max=(
                int(data["height_max"]) if data.get("height_max") is not None else None
            ),
            match_family_shapes=bool(data.get("match_family_shapes", True)),
            copper_oxidation=ox_rule,
            texturing=tex_params,
            mixing_tolerance=mix_tol,
        )

    def to_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {
            "name": self.name,
            "target_blocks": list(self.target_blocks),
            "target_roles": list(self.target_roles),
            "base_layers": [[bid, float(w)] for bid, w in self.base_layers],
            "damp_layers": [[bid, float(w)] for bid, w in self.damp_layers],
            "top_layers": [[bid, float(w)] for bid, w in self.top_layers],
            "ground_damp_weight": float(self.ground_damp_weight),
            "ground_damp_height": int(self.ground_damp_height),
            "water_weight": float(self.water_weight),
            "water_radius": int(self.water_radius),
            "top_exposure_weight": float(self.top_exposure_weight),
            "height_gradient_weight": float(self.height_gradient_weight),
            "match_family_shapes": bool(self.match_family_shapes),
        }
        if self.height_min is not None:
            result["height_min"] = int(self.height_min)
        if self.height_max is not None:
            result["height_max"] = int(self.height_max)
        if self.copper_oxidation is not None:
            ox = self.copper_oxidation
            result["copper_oxidation"] = {
                "intensity": float(ox.intensity),
                "waxed": bool(ox.waxed),
                "top_exposure_boost": float(ox.top_exposure_boost),
                "water_boost": float(ox.water_boost),
                "water_radius": int(ox.water_radius),
                "height_boost": float(ox.height_boost),
                "noise_weight": float(ox.noise_weight),
                "stage_thresholds": list(ox.stage_thresholds),
            }
        if self.texturing is not None:
            result["texturing"] = self.texturing.to_dict()
        if self.mixing_tolerance is not None:
            result["mixing_tolerance"] = self.mixing_tolerance.to_dict()
        return result

    def __post_init__(self) -> None:
        if self.ground_damp_height < 0 or self.water_radius < 0:
            raise WorldForgeError("ground_damp_height / water_radius は 0 以上である必要があります")
        if not self.base_layers and self.copper_oxidation is None:
            raise WorldForgeError(
                f"ルール {self.name!r} には base_layers または copper_oxidation が必要です"
            )
        for group_name, layers in (
            ("base_layers", self.base_layers),
            ("damp_layers", self.damp_layers),
            ("top_layers", self.top_layers),
        ):
            for bid, w in layers:
                if w <= 0.0:
                    raise WorldForgeError(f"{self.name}.{group_name} の重みは正である必要があります: {bid}")
                if normalize_block_id(bid).partition(":")[2].startswith("infested_"):
                    raise WorldForgeError(f"除外対象ブロックは指定できません: {bid}")

    def matches(
        self, state: BlockState, role: str | None, *,
        block_index: BlockIndex | None = None, block_data: Mapping[str, Any] | None = None,
    ) -> bool:
        if self.target_roles and role not in self.target_roles:
            return False
        if not self.target_blocks:
            if self.copper_oxidation is not None:
                return copper_oxidation_stage(state.id) is not None
            return bool(self.target_roles)
        normalized_targets = {_strip_block_state(t) for t in self.target_blocks}
        if state.id in normalized_targets:
            return True
        if self.match_family_shapes:
            src_shape = resolve_block_shape(state.id, block_index=block_index, block_data=block_data)
            # 2 ブロック対構造（door / bed）はセル単位の独立置換で上下・前後ペアが分断されるため
            # 明示 target_blocks 指定時のみ対象とし、family 自動展開からは除外する
            if src_shape not in ("full", "door", "bed"):
                for target in normalized_targets:
                    if derive_shape_variant_id(
                        target, src_shape, block_index=block_index, block_data=block_data,
                    ) == state.id:
                        return True
        return False


@dataclass(frozen=True, slots=True)
class MaterialShader:
    """建築向け 3D 空間相関 MaterialShader 定義。"""

    name: str
    rules: tuple[MaterialLayerRule, ...]
    wavelength: float = 10.0
    octaves: int = 2
    persistence: float = 0.5
    lacunarity: float = 2.0
    allow_fantasy: bool = False
    seed_offset: int = 0
    explicit_layers: bool = field(default=False, repr=False, compare=False, kw_only=True)

    def __post_init__(self) -> None:
        if not (6.0 <= self.wavelength <= 14.0):
            raise WorldForgeError(
                f"MaterialShader の 3D ノイズ波長は 6..14 マスである必要があります: {self.wavelength}"
            )
        if self.octaves < 1:
            raise WorldForgeError(f"octaves は 1 以上である必要があります: {self.octaves}")
        if not self.rules:
            raise WorldForgeError("MaterialShader には 1 つ以上のルールが必要です")
        seen_rule_names: set[str] = set()
        for rule in self.rules:
            if rule.name in seen_rule_names:
                raise WorldForgeError(
                    f"MaterialShader 内のルール名が重複しています: {rule.name!r}"
                )
            seen_rule_names.add(rule.name)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], *, explicit_layers: bool = True) -> MaterialShader:
        noise = data.get("noise", {})
        rules = [
            MaterialLayerRule.from_dict(raw_rule, default_name=f"rule_{idx}")
            for idx, raw_rule in enumerate(data.get("rules", ()))
        ]
        return cls(
            name=str(data.get("name", "custom_shader")),
            rules=tuple(rules),
            wavelength=float(noise.get("wavelength", 10.0)),
            octaves=int(noise.get("octaves", 2)),
            persistence=float(noise.get("persistence", 0.5)),
            lacunarity=float(noise.get("lacunarity", 2.0)),
            allow_fantasy=bool(data.get("allow_fantasy", False)),
            seed_offset=int(data.get("seed_offset", 0)),
            explicit_layers=explicit_layers,
        )


@dataclass(frozen=True, slots=True)
class MixingNotice:
    """カスタム MaterialShader 内の異加工度・異明度混合に対する構造化警告。"""

    rule_name: str
    block_a: str
    block_b: str
    score: float
    reasons: tuple[str, ...]
    message: str
    severity: str = "warning"

    def to_dict(self) -> dict[str, Any]:
        return {
            "severity": self.severity,
            "ruleName": self.rule_name,
            "blockA": self.block_a,
            "blockB": self.block_b,
            "score": self.score,
            "reasons": list(self.reasons),
            "message": self.message,
        }


@dataclass(frozen=True, slots=True)
class ShaderApplyReport:
    """MaterialShader 適用結果サマリー。"""

    evaluated_cells: int
    replaced_cells: int
    skipped_incompatible: int
    diagnostics: tuple[dict[str, Any], ...] = ()
    warnings: tuple[MixingNotice, ...] = ()


def inspect_shader_mixing(
    shader: MaterialShader,
    *,
    block_index: BlockIndex | None = None,
) -> tuple[MixingNotice, ...]:
    """MaterialShader 全ルールの層グループ・銅酸化連鎖を全ペア検査し、混合不適合の警告一覧を返す。"""
    from worldforge.ir.palette_resolver import (
        FAMILY_MAX_AUTO_MIX_INTENSITY,
        classify_material_freedom_family,
        validate_layer_group_mixing,
    )

    index = default_block_index() if block_index is None else block_index
    notices: list[MixingNotice] = []
    for rule in shader.rules:
        eff_tolerance = rule.mixing_tolerance
        if eff_tolerance is None and rule.texturing is not None:
            eff_tolerance = rule.texturing.resolved_tolerance()
        layer_ids: list[str] = []
        for group in (rule.base_layers, rule.damp_layers, rule.top_layers):
            for bid, _ in group:
                layer_ids.append(bid)
        if len(layer_ids) >= 2:
            report = validate_layer_group_mixing(
                layer_ids,
                index,
                tolerance=eff_tolerance,
                allow_fantasy=shader.allow_fantasy,
            )
            for pair in report.incompatible_pairs:
                reasons_str = ", ".join(pair.reasons)
                notices.append(
                    MixingNotice(
                        rule_name=rule.name,
                        block_a=pair.block_a,
                        block_b=pair.block_b,
                        score=pair.score,
                        reasons=pair.reasons,
                        message=(
                            f"ルール {rule.name!r} に混合不適合ペアが含まれています: "
                            f"{pair.block_a} x {pair.block_b} (reasons={reasons_str})"
                        ),
                    )
                )

        if (
            _uses_texturing_pipeline(rule)
            and rule.texturing is not None
            and rule.texturing.mix_intensity is not None
        ):
            active_layers = _canonicalize_active_layers(rule, rule.texturing)
            if len(active_layers) >= 2:
                m_val = float(rule.texturing.mix_intensity)
                primary_id = active_layers[0][0]
                family = classify_material_freedom_family(primary_id, index).family
                m_max = float(FAMILY_MAX_AUTO_MIX_INTENSITY.get(family, 0.30))
                base_report = validate_layer_group_mixing(
                    [bid for bid, _ in active_layers],
                    index,
                    tolerance=eff_tolerance,
                    allow_fantasy=shader.allow_fantasy,
                )
                delta_l_max = 0.0
                worst_pair = base_report.pair_results[0] if base_report.pair_results else None
                for pr in base_report.pair_results:
                    pr_dl = pr.lightness_diff if pr.lightness_diff is not None else 0.0
                    if pr_dl > delta_l_max:
                        delta_l_max = pr_dl
                        worst_pair = pr
                    elif pr_dl == delta_l_max and worst_pair is not None and pr.score < worst_pair.score:
                        worst_pair = pr
                if m_val > m_max + 0.10 or (delta_l_max > 0.10 and m_val > 0.25):
                    block_a = worst_pair.block_a if worst_pair is not None else primary_id
                    block_b = worst_pair.block_b if worst_pair is not None else active_layers[1][0]
                    pair_score = worst_pair.score if worst_pair is not None else 0.0
                    notices.append(
                        MixingNotice(
                            rule_name=rule.name,
                            block_a=block_a,
                            block_b=block_b,
                            score=pair_score,
                            reasons=("high_contrast_mix_intensity",),
                            message=(
                                f"ルール {rule.name!r} の明示 mix_intensity={m_val:.3f} は "
                                f"材質系統 {family!r} の推奨上限 ({m_max:.2f}) または最大明度差 "
                                f"(ΔL_max={delta_l_max:.3f}) に対して過剰です"
                            ),
                            severity="warning",
                        )
                    )

        if rule.copper_oxidation is not None:
            seen_chains: set[tuple[str, str, str, str]] = set()
            for tb in rule.target_blocks:
                chain = copper_oxidation_chain(tb, waxed=rule.copper_oxidation.waxed)
                if chain is None or chain in seen_chains:
                    continue
                seen_chains.add(chain)
                ox_report = validate_layer_group_mixing(
                    chain,
                    index,
                    tolerance=eff_tolerance,
                    allow_fantasy=shader.allow_fantasy,
                )
                for pair in ox_report.incompatible_pairs:
                    reasons_str = ", ".join(pair.reasons)
                    notices.append(
                        MixingNotice(
                            rule_name=rule.name,
                            block_a=pair.block_a,
                            block_b=pair.block_b,
                            score=pair.score,
                            reasons=pair.reasons,
                            message=(
                                f"ルール {rule.name!r} の銅酸化連鎖に混合不適合ペアが含まれています: "
                                f"{pair.block_a} x {pair.block_b} (reasons={reasons_str})"
                            ),
                        )
                    )
    return tuple(notices)


def _rule_uses_axis_block(
    rule: MaterialLayerRule,
    *,
    block_index: BlockIndex | None = None,
    block_data: Mapping[str, Any] | None = None,
) -> bool:
    """ルールの対象または層定義に任意の axis ブロック（全 74 種）が含まれるか判定する。"""
    for tb in rule.target_blocks:
        if _block_has_axis_property(tb, block_index=block_index, block_data=block_data):
            return True
    for group in (rule.base_layers, rule.damp_layers, rule.top_layers):
        for bid, _ in group:
            if _block_has_axis_property(bid, block_index=block_index, block_data=block_data):
                return True
    return False


def _block_has_axis_property(
    block_id: str,
    *,
    block_index: BlockIndex | None = None,
    block_data: Mapping[str, Any] | None = None,
) -> bool:
    cand_id = _strip_block_state(block_id)
    if block_data is not None:
        raw = block_data.get("blocks", {}).get(cand_id)
        if isinstance(raw, Mapping):
            props = raw.get("properties", {})
            return isinstance(props, Mapping) and "axis" in props
        return False
    idx = default_block_index() if block_index is None else block_index
    rec = idx.get(cand_id)
    if rec is None:
        return False
    return "axis" in rec.properties or "axis" in rec.default_properties


def _is_structural_axis_cell(attr: Any) -> bool:
    """pillar / beam / trim 等の構造軸ロール・要素かを判定する。"""
    for field_name in ("role", "element"):
        raw = str(getattr(attr, field_name, None) or "").strip().lower()
        if not raw:
            continue
        if raw in _STRUCTURAL_AXIS_ROLES:
            return True
        if any(tok in _STRUCTURAL_AXIS_ROLES for tok in raw.replace("-", "_").split("_")):
            return True
    return False


def _has_all_six_full_support(
    state: BlockState,
    support_profiles: Sequence[Mapping[str, Any]],
) -> bool:
    """BlockState のプロパティに一致する support_profile で全 6 面 full 支持を満たすか判定する。"""
    if not support_profiles:
        return True
    props = dict(state.properties)
    matched_faces: Mapping[str, Any] | None = None
    fallback_faces: Mapping[str, Any] | None = None
    for prof in support_profiles:
        if not isinstance(prof, Mapping):
            continue
        when = prof.get("when")
        faces = prof.get("faces")
        if not isinstance(faces, Mapping):
            continue
        if not when:
            if fallback_faces is None:
                fallback_faces = faces
            continue
        if isinstance(when, Mapping) and all(props.get(str(k)) == str(v) for k, v in when.items()):
            matched_faces = faces
            break
    target_faces = matched_faces if matched_faces is not None else fallback_faces
    if target_faces is None:
        return False
    for face in FACE_ORDER:
        f_info = target_faces.get(face)
        if not isinstance(f_info, Mapping) or not bool(f_info.get("full", False)):
            return False
    return True


def is_opaque_full_cube(
    state: BlockState | None,
    *,
    block_index: BlockIndex | None = None,
    block_data: Mapping[str, Any] | None = None,
) -> bool:
    """隣接セルが木口（年輪断面）を完全に遮蔽する不透過フルキューブかを判定する。

    ``shape == "full"`` だけでなく ``modelFlags.fullCube`` および全 6 面の ``full`` 支持・
    不透明性を確認し、``candle``・``oak_shelf``・``anvil`` 等の非フルキューブを除外する。
    """
    if state is None or state.id in _AIR_IDS or state.id in _WATER_IDS:
        return False
    norm_id = normalize_block_id(state.id)
    path = norm_id.partition(":")[2]
    if (
        path == "glass"
        or path == "ice"
        or path.endswith(("_glass", "_grate", "_leaves", "_spawner"))
    ):
        return False
    if block_data is not None:
        raw = block_data.get("blocks", {}).get(norm_id)
        if not isinstance(raw, Mapping):
            return False
        if (
            str(raw.get("shape", "")) != "full"
            or bool(raw.get("translucent", False))
            or str(raw.get("material", "")) == "glass"
        ):
            return False
        model_flags = raw.get("modelFlags")
        if isinstance(model_flags, Mapping) and "fullCube" in model_flags:
            if not bool(model_flags["fullCube"]):
                return False
        faces = raw.get("faces")
        if isinstance(faces, Mapping):
            for f_data in faces.values():
                if isinstance(f_data, Mapping) and float(f_data.get("alpha", 1.0)) < 0.99:
                    return False
        support_profiles = raw.get("supportProfiles")
        if isinstance(support_profiles, Sequence) and support_profiles:
            if not _has_all_six_full_support(state, support_profiles):
                return False
        return True
    idx = default_block_index() if block_index is None else block_index
    rec = idx.get(norm_id)
    if rec is None:
        return False
    if rec.shape != "full" or rec.translucent or rec.material == "glass":
        return False
    if rec.face_alpha and any(alpha < 0.99 for alpha in rec.face_alpha.values()):
        return False
    if rec.support_profiles and not _has_all_six_full_support(state, rec.support_profiles):
        return False
    return True


def _resolve_index_for_orientation(
    block_index: BlockIndex | None,
    block_data: Mapping[str, Any] | None,
) -> BlockIndex:
    if block_index is not None:
        return block_index
    if block_data is not None:
        return BlockIndex.from_blockdata_v3(block_data)
    return default_block_index()


_FACE_DELTAS: tuple[tuple[str, Vec3], ...] = (
    ("east", Vec3(1, 0, 0)),
    ("west", Vec3(-1, 0, 0)),
    ("up", Vec3(0, 1, 0)),
    ("down", Vec3(0, -1, 0)),
    ("south", Vec3(0, 0, 1)),
    ("north", Vec3(0, 0, -1)),
)


def _evaluate_oriented_replacement_state(
    original: BlockState,
    chosen_id: str,
    *,
    pos: Vec3,
    volume: RegionVolume,
    world_bounds: AABB,
    attr: Any,
    exposure_bits: int = 0,
    candidate_layers: Sequence[tuple[str, float]] = (),
    block_index: BlockIndex | None = None,
    block_data: Mapping[str, Any] | None = None,
) -> tuple[BlockState, float]:
    """全 74 種 axis ブロック共通の 5 要素統一連続スコアによる置換状態と端面ペナルティを返す。"""
    _ = exposure_bits, candidate_layers
    raw_chosen = str(chosen_id).strip()
    if "[" in raw_chosen:
        chosen_parsed = BlockState.parse(raw_chosen)
        norm_chosen = chosen_parsed.id
    else:
        norm_chosen = normalize_block_id(raw_chosen)
        chosen_parsed = BlockState.of(norm_chosen)

    orig_props = dict(original.properties)
    chosen_has_axis = _block_has_axis_property(
        norm_chosen, block_index=block_index, block_data=block_data
    )
    if "axis" in orig_props and getattr(attr, "element", None) == "basic_shape" and not attr.axis_auto:
        return (BlockState(norm_chosen, original.properties) if chosen_has_axis else original), 0.0

    # 要素 5（明示 axis 最優先）: 置換先側の明示 [axis=...] を構造ロール判定より先に最優先で維持する
    explicit_chosen_axis = chosen_parsed.get("axis")
    if explicit_chosen_axis is not None and chosen_has_axis:
        merged = tuple(sorted({**orig_props, **dict(chosen_parsed.properties)}.items()))
        return BlockState(norm_chosen, merged), 0.0

    # pillar / beam / trim 構造ロールは axis 省略時でも構造軸を保護する
    if _is_structural_axis_cell(attr):
        if _block_has_axis_property(
            original.id, block_index=block_index, block_data=block_data
        ) and not chosen_has_axis:
            return original, 0.0
        return BlockState(norm_chosen, original.properties), 0.0

    # 元セルに明示 axis がある場合:
    # - 同一ブロック維持時は明示軸を保持し、仮軸は実露出面で再評価する
    # - 無軸フルブロックへの置換は axis を除去して引き継ぐ
    # - 別種の軸付き変化材への置換は早期 return せず下の 5 要素実露出面評価へ進む
    if "axis" in orig_props:
        if original.id == norm_chosen and not getattr(attr, "axis_auto", False):
            return BlockState(norm_chosen, original.properties), 0.0
        if not chosen_has_axis:
            non_axis_props = tuple(sorted((k, v) for k, v in orig_props.items() if k != "axis"))
            return BlockState(norm_chosen, non_axis_props), 0.0

    if not chosen_has_axis:
        return BlockState(norm_chosen, original.properties), 0.0

    idx = _resolve_index_for_orientation(block_index, block_data)
    chosen_rec = idx.get(norm_chosen)

    # 実露出面（空気・水・ガラス・階段・非フルキューブ隣接を含む 6 方向露出）および
    # 更新前スナップショット（halo >= 1 範囲内）の隣接同系統軸ブロックの軸集合を収集
    exposed_areas: dict[str, float] = {}
    neighbor_axes: list[str] = []
    for face_name, delta in _FACE_DELTAS:
        nbr_pos = pos + delta
        if not world_bounds.contains(nbr_pos):
            exposed_areas[face_name] = 1.0
            continue
        nbr_st = volume.get(nbr_pos)
        if not is_opaque_full_cube(nbr_st, block_index=idx, block_data=block_data):
            exposed_areas[face_name] = 1.0
        if nbr_st is not None:
            nbr_axis = nbr_st.get("axis")
            if nbr_axis in ("x", "y", "z") and not volume.attributes(nbr_pos).axis_auto:
                if nbr_st.id == norm_chosen:
                    neighbor_axes.append(nbr_axis)
                elif chosen_rec is not None:
                    nbr_rec = idx.get(nbr_st.id)
                    if (
                        nbr_rec is not None
                        and nbr_rec.material == chosen_rec.material
                        and (
                            chosen_rec.sub_material is None
                            or nbr_rec.sub_material is None
                            or nbr_rec.sub_material == chosen_rec.sub_material
                        )
                    ):
                        neighbor_axes.append(nbr_axis)

    face_attr = getattr(attr, "face", None)
    raw_role = str(getattr(attr, "role", None) or "").strip().lower()
    long_horiz_axis = "x" if world_bounds.size.x >= world_bounds.size.z else "z"

    if face_attr in ("north", "south", "east", "west", "up", "down"):
        primary_faces: tuple[str, ...] = (str(face_attr),)
    elif "floor" in raw_role or "roof" in raw_role:
        primary_faces = ("up",)
    elif "ceiling" in raw_role:
        primary_faces = ("down",)
    else:
        horiz_exposed = [f for f in ("south", "north", "east", "west") if f in exposed_areas]
        if horiz_exposed:
            primary_faces = tuple(horiz_exposed)
        elif "up" in exposed_areas:
            primary_faces = ("up",)
        elif "down" in exposed_areas:
            primary_faces = ("down",)
        else:
            primary_faces = ("south",)

    if "floor" in raw_role:
        eff_role = "floor"
    elif "roof" in raw_role:
        eff_role = "roof"
    elif "ceiling" in raw_role:
        eff_role = "ceiling"
    elif "foundation" in raw_role or "plinth" in raw_role:
        eff_role = "foundation"
    elif "gable" in raw_role:
        eff_role = "gable_wall"
    elif raw_role:
        eff_role = raw_role
    else:
        eff_role = "floor" if primary_faces[0] in ("up", "down") else "wall"

    ref_partner: BlockState | None = original if original.id != norm_chosen else None
    ctx = OrientationContext(
        role=eff_role,
        primary_faces=primary_faces,
        exposed_areas=exposed_areas,
        long_horiz_axis=long_horiz_axis,  # type: ignore[arg-type]
        reference_partner=ref_partner,
        neighbor_axes=tuple(neighbor_axes),
    )
    eval_res = evaluate_axis_orientation(norm_chosen, ctx, idx)
    target_id = eval_res.resolved_state.id
    chosen_axis = eval_res.chosen_axis

    rec_target = idx.get(target_id)
    default_axis = rec_target.default_properties.get("axis", "y") if rec_target is not None else "y"
    base_non_axis_props = {k: v for k, v in orig_props.items() if k != "axis"}
    if (
        not eval_res.used_six_sided_protection
        and chosen_axis == default_axis
        and chosen_axis == "y"
        and "axis" not in orig_props
    ):
        resolved_state = BlockState(target_id, original.properties)
    else:
        merged_props = tuple(sorted({**base_non_axis_props, "axis": chosen_axis}.items()))
        resolved_state = BlockState(target_id, merged_props)

    end_penalty = 0.0
    if eval_res.end_exposure_ratio > 0.0 and not eval_res.used_six_sided_protection:
        d_end = compute_end_face_discord(target_id, idx)
        end_penalty = round(d_end * eval_res.end_exposure_ratio, 6)

    return resolved_state, end_penalty


def resolve_oriented_replacement_state(
    original: BlockState,
    chosen_id: str,
    *,
    pos: Vec3,
    volume: RegionVolume,
    world_bounds: AABB,
    attr: Any,
    exposure_bits: int = 0,
    candidate_layers: Sequence[tuple[str, float]] = (),
    block_index: BlockIndex | None = None,
    block_data: Mapping[str, Any] | None = None,
) -> BlockState:
    """全 74 種 axis ブロック共通の 5 要素統一連続スコアで最適軸と 6 面保護昇格を決定する。"""
    resolved_state, _ = _evaluate_oriented_replacement_state(
        original,
        chosen_id,
        pos=pos,
        volume=volume,
        world_bounds=world_bounds,
        attr=attr,
        exposure_bits=exposure_bits,
        candidate_layers=candidate_layers,
        block_index=block_index,
        block_data=block_data,
    )
    return resolved_state


def shader_required_halo(shader: MaterialShader) -> int:
    """MaterialShader がタイル分割適用時に参照する最小 halo 半径を返す。"""
    radius = 0
    needs_exposure = False
    for rule in shader.rules:
        radius = max(radius, rule.water_radius)
        if rule.top_exposure_weight > 0.0 or rule.top_layers or _rule_uses_axis_block(rule):
            needs_exposure = True
        if rule.copper_oxidation is not None:
            radius = max(radius, rule.copper_oxidation.water_radius)
            if rule.copper_oxidation.top_exposure_boost > 0.0:
                needs_exposure = True
        if rule.texturing is not None:
            grad_halo = required_gradient_halo(rule.texturing)
            radius = max(radius, grad_halo)
            if (
                rule.texturing.gradient_strength > 0.0
                and rule.texturing.gradient_direction.kind == "boundary_distance"
            ):
                needs_exposure = True
    return max(radius, 1 if needs_exposure else 0)


def _select_weighted_layer(
    layers: Sequence[tuple[str, float]],
    u: float,
) -> str:
    total = sum(w for _, w in layers)
    acc = 0.0
    for bid, w in layers[:-1]:
        acc += w / total
        if u < acc:
            return bid
    return layers[-1][0]


def _resolve_compatible_layers(
    original: BlockState,
    layers: Sequence[tuple[str, float]],
    *,
    match_family_shapes: bool,
    block_index: BlockIndex | None,
    block_data: Mapping[str, Any] | None,
    allow_fantasy: bool,
) -> tuple[list[tuple[str, float]], int]:
    """元ブロックの形状クラス・全プロパティを 100% 保持できる候補層のみを抽出する。"""
    src_shape = resolve_block_shape(original.id, block_index=block_index, block_data=block_data)
    valid: list[tuple[str, float]] = []
    skipped = 0
    for cand_id, weight in layers:
        resolved_id = cand_id
        if src_shape != "full" and match_family_shapes:
            base_id = _strip_block_state(cand_id)
            cand_shape = resolve_block_shape(base_id, block_index=block_index, block_data=block_data)
            if cand_shape == "full":
                derived = derive_shape_variant_id(
                    base_id, src_shape, block_index=block_index, block_data=block_data
                )
                if derived is None:
                    skipped += 1
                    continue
                resolved_id = derived
        if is_shape_and_property_compatible(
            original,
            resolved_id,
            block_index=block_index,
            block_data=block_data,
            allow_fantasy=allow_fantasy,
        ):
            valid.append((resolved_id, weight))
        else:
            skipped += 1
    return valid, skipped


def _apply_copper_oxidation(
    original: BlockState,
    ox_rule: CopperOxidationRule,
    *,
    noise_u: float,
    top_exposed: bool,
    water_factor: float,
    height_norm: float,
    block_index: BlockIndex | None,
    block_data: Mapping[str, Any] | None,
    allow_fantasy: bool,
    constraints: PlacementConstraints | None = None,
) -> BlockState | None:
    waxed = ox_rule.waxed if constraints is None else not constraints.use_degrading_blocks
    chain = copper_oxidation_chain(original.id, waxed=waxed)
    if chain is None:
        return None
    # 低周波空間ノイズ + 環境勾配から酸化度 [0, 1] を算出
    noise_delta = (noise_u - 0.5) * 2.0 * ox_rule.noise_weight
    env_boost = (
        (ox_rule.top_exposure_boost if top_exposed else 0.0)
        + ox_rule.water_boost * water_factor
        + ox_rule.height_boost * height_norm
    )
    score = max(0.0, min(1.0, ox_rule.intensity + env_boost + noise_delta))
    t0, t1, t2 = ox_rule.stage_thresholds
    if score < t0:
        stage_idx = 0
    elif score < t1:
        stage_idx = 1
    elif score < t2:
        stage_idx = 2
    else:
        stage_idx = 3
    target_id = chain[stage_idx]
    if not is_shape_and_property_compatible(
        original,
        target_id,
        block_index=block_index,
        block_data=block_data,
        allow_fantasy=allow_fantasy,
    ):
        return None
    return BlockState(target_id, original.properties)


def _to_region_tile(target: RegionTile | Volume) -> tuple[RegionTile, BlockVolume | None]:
    """BlockVolume / RegionVolume / RegionTile を統一的に RegionTile へ正規化する。"""
    if isinstance(target, RegionTile):
        return target, None
    if isinstance(target, RegionVolume):
        return RegionTile(target.region, target, target.region), None
    bounds = target.bounds()
    if bounds is None:
        empty = RegionVolume(AABB(Vec3(0, 0, 0), Vec3(0, 0, 0)))
        return RegionTile(empty.region, empty, empty.region), target
    region_vol = target.crop(bounds)
    return RegionTile(bounds, region_vol, bounds), target


def compute_rule_ratio_thresholds(
    target: RegionTile | Volume,
    shader: MaterialShader,
    *,
    seed: int = 0,
    ground_height: int | Mapping[tuple[int, int], int] | None = None,
    clearances: Sequence[ClearanceReservation] = (),
    block_index: BlockIndex | None = None,
    block_data: Mapping[str, Any] | None = None,
    constraints: PlacementConstraints | None = None,
    explicit_layers: bool | None = None,
) -> dict[str, _TwoStageRuleCutoffs]:
    """``TexturingParams`` 付き各ルールの 2 段階共有しきい値 ``ratio_thresholds`` を事前集計する。

    一括適用と完全に同一の候補確定（形状互換性・構造軸保護・木口ガード）・
    Stage 1 非主材マスク確定・Stage 2 制約優先／severity 降順配分（不足再配分含む）を
    使用してカットオフキーを算出するため、``RegionTile`` 分割時の
    ``apply_material_shader(..., ratio_thresholds=...)`` で一括適用との
    100% ビット完全一致および厳密比率保証を両立する。
    """
    index = _resolve_index_for_orientation(block_index, block_data)
    if constraints is not None and index is None:
        index = default_block_index()
    explicit_layers = shader.explicit_layers if explicit_layers is None else explicit_layers
    tile, _ = _to_region_tile(target)
    volume = tile.volume
    if len(volume) == 0:
        return {}

    bounds = volume.region
    core = tile.core
    world_bounds = tile.world_bounds or bounds
    default_base_y = world_bounds.min.y if ground_height is None else ground_height

    _, water_distances_euclid, exposure = _prepare_shader_spatial_fields(
        volume, shader, world_bounds
    )

    core_lo = core.min - bounds.min
    core_size = core.size
    core_blocks = volume._blocks[
        core_lo.y : core_lo.y + core_size.y,
        core_lo.z : core_lo.z + core_size.z,
        core_lo.x : core_lo.x + core_size.x,
    ]
    nz_y, nz_z, nz_x = np.nonzero(core_blocks)

    potential_cache: dict[
        int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]
    ] = {}
    layers_cache: dict[
        int,
        tuple[
            list[tuple[str, float]],
            list[tuple[str, float]],
            tuple[tuple[str, float], ...],
            tuple[tuple[str, float], ...],
        ],
    ] = {}
    compat_cache: dict[tuple[BlockState, int, str], tuple[list[tuple[str, str, float]], int]] = {}
    cells_by_rule: dict[int, list[_TexturingCellRecord]] = {}

    for ly_i, lz_i, lx_i in zip(nz_y.tolist(), nz_z.tolist(), nz_x.tolist(), strict=True):
        pos = Vec3(core.min.x + lx_i, core.min.y + ly_i, core.min.z + lz_i)
        original = volume.get(pos)
        if original is None or original.id in _AIR_IDS or original.id in _WATER_IDS:
            continue
        attr = volume.attributes(pos)
        if attr.reserved == "circulation":
            continue
        matched_idx: int | None = None
        for r_idx, rule in enumerate(shader.rules):
            if rule.matches(original, attr.role, block_index=index, block_data=block_data):
                matched_idx = r_idx
                break
        if matched_idx is None:
            continue
        rule = shader.rules[matched_idx]
        if not _uses_texturing_pipeline(rule):
            continue
        tex = rule.texturing
        assert tex is not None
        if matched_idx not in potential_cache:
            if constraints is not None and explicit_layers:
                assert index is not None
                _validate_explicit_layers(rule, constraints, index, volume.source_id_at(pos))
            layers_entry = _resolve_rule_texturing_layers(rule, tex)
            layers_cache[matched_idx] = layers_entry
            base_layers_r, _, damp_cands_r, top_cands_r = layers_entry
            potential_cache[matched_idx] = _compute_texturing_potential_field(
                tex,
                volume,
                core,
                world_bounds,
                seed=seed + shader.seed_offset,
                rule_idx=matched_idx,
                ground_height=default_base_y,
                clearances=clearances,
                exposure=exposure,
                water_distances=water_distances_euclid,
                has_damp=bool(damp_cands_r),
                damp_only_env=(len(base_layers_r) <= 1 and bool(damp_cands_r) and not top_cands_r),
                ground_damp_weight=rule.ground_damp_weight,
                ground_damp_height=rule.ground_damp_height,
                water_weight=rule.water_weight,
                water_radius=rule.water_radius,
            )

        base_layers_r, resolution_layers, damp_cands, top_cands = layers_cache[matched_idx]
        vol_idx = volume._offset(pos)
        exposure_bits = int(exposure[vol_idx]) if exposure is not None else 0
        primary_st, placeable_vars, var_end_penalties, _, has_compat = _resolve_texturing_cell_candidates(
            original,
            resolution_layers,
            rule=rule,
            pos=pos,
            volume=volume,
            world_bounds=world_bounds,
            attr=attr,
            exposure_bits=exposure_bits,
            block_index=index,
            block_data=block_data,
            allow_fantasy=shader.allow_fantasy,
            compat_cache=compat_cache,
            rule_idx=matched_idx,
            constraints=constraints,
            explicit_layers=explicit_layers,
        )
        if not has_compat:
            continue

        phi_arr, tie1_arr, upsilon_arr, tie2_arr, g_arr, damp_arr = potential_cache[matched_idx]
        in_support = True
        if tex.confine_to_gradient and g_arr is not None:
            in_support = float(g_arr[ly_i, lz_i, lx_i]) > 0.0
        damp_env, top_env = _compute_cell_env_strengths(
            pos,
            vol_idx,
            rule,
            default_base_y=default_base_y,
            fallback_y=world_bounds.min.y,
            water_distances=water_distances_euclid,
            exposure_bits=exposure_bits,
            has_damp=bool(damp_cands),
            has_top=bool(top_cands),
        )
        min_var_pen = _compute_min_var_end_penalty(
            base_layers_r, placeable_vars, var_end_penalties
        )
        phi_key: _OrderKey = (
            float(phi_arr[ly_i, lz_i, lx_i]),
            float(tie1_arr[ly_i, lz_i, lx_i]),
            pos.y,
            pos.z,
            pos.x,
        )
        psi_key: _OrderKey = (
            float(upsilon_arr[ly_i, lz_i, lx_i]),
            float(tie2_arr[ly_i, lz_i, lx_i]),
            pos.y,
            pos.z,
            pos.x,
        )
        cells_by_rule.setdefault(matched_idx, []).append(
            _TexturingCellRecord(
                pos=pos,
                original=original,
                attr=attr,
                source_id=volume.source_id_at(pos),
                phi_key=phi_key,
                psi_key=psi_key,
                primary_state=primary_st,
                placeable_vars=placeable_vars,
                var_end_penalties=var_end_penalties,
                min_var_end_penalty=min_var_pen,
                in_gradient_support=in_support,
                damp_env=damp_env,
                top_env=top_env,
                damp_u=float(damp_arr[ly_i, lz_i, lx_i]) if damp_arr is not None else None,
            )
        )

    thresholds_out: dict[str, _TwoStageRuleCutoffs] = {}
    for r_idx, cells in cells_by_rule.items():
        rule = shader.rules[r_idx]
        tex = rule.texturing
        assert tex is not None
        base_layers, _, damp_cands, top_cands = layers_cache[r_idx]
        if (len(base_layers) <= 1 and not damp_cands and not top_cands) or not cells:
            continue
        _, cutoff_spec = _assign_texturing_monolithic_and_cutoffs(
            cells,
            base_layers,
            tex,
            rule=rule,
            block_index=index,
            damp_cands=damp_cands,
            top_cands=top_cands,
        )
        thresholds_out[rule.name] = cutoff_spec
    return thresholds_out


def apply_material_shader(
    target: RegionTile | Volume,
    shader: MaterialShader,
    *,
    seed: int = 0,
    ground_height: int | Mapping[tuple[int, int], int] | None = None,
    clearances: Sequence[ClearanceReservation] = (),
    ratio_thresholds: Mapping[str, Any] | None = None,
    block_index: BlockIndex | None = None,
    block_data: Mapping[str, Any] | None = None,
    warnings_out: list[MixingNotice] | None = None,
    constraints: PlacementConstraints | None = None,
    explicit_layers: bool | None = None,
) -> ShaderApplyReport:
    """空間相関 MaterialShader を対象領域へ適用する。

    - ``rule.texturing is None``（または銅酸化ルール）は従来経路を 100% 維持する。
    - ``rule.texturing`` 指定ルールは以下の 2 モードを明確に区別する:
      1. **厳密比率保証モード（2 段階割当て）**（既定: 一括 Volume / ``tile.core == tile.world_bounds``、
         または事前集計 ``ratio_thresholds`` 渡し時）:
         Stage 1 で第 1 潜在場 ``phi_key`` 上位から非主材マスクを厳密確定し、
         Stage 2 で独立第 2 場 ``psi_key`` と制約優先／``severity`` 降順で変化材を割り当てる。
         共有しきい値（``compute_rule_ratio_thresholds``）渡し時は、制約多素材＋再配分ケースを含む
         全ケースで一括適用と **100% ビット完全一致**および ``|m̂ - m| <= 1/(2N)`` を保証する。
      2. **単一パス ``RegionTile`` ストリーミングモード**（``tile.core != tile.world_bounds`` かつ
         ``ratio_thresholds is None``）:
         Stage 1 を ``phi_key[0] >= 1 - m_eff``、Stage 2 を ``psi_key[0]`` の条件付き累積重み区間で
         世界座標＋halo のみから単一パス判定し、異なるタイル分割間で **100% ビット完全一致**
         （統計近似比率）を保証する。
    - ``sourceId`` および ``CellAttributes`` は 100% 保持される。
    - 明示カスタムシェーダに異加工度混合が含まれる場合も適用は遮断せず、
      構造化警告（``MixingNotice``）を ``report.warnings`` および ``warnings_out`` へ返す。
    - 配置制約を渡すと、各セルで候補を検証し銅の錆止めをそろえる。
      辞書から読み込んだカスタムルールの素材違反はエラーにする。``explicit_layers`` で上書きできる。
    """
    index = _resolve_index_for_orientation(block_index, block_data)
    if constraints is not None and index is None:
        index = default_block_index()
    explicit_layers = shader.explicit_layers if explicit_layers is None else explicit_layers
    mixing_warnings = inspect_shader_mixing(shader, block_index=index)
    if warnings_out is not None and mixing_warnings:
        warnings_out.extend(mixing_warnings)

    high_contrast_diags: list[dict[str, Any]] = [
        {
            "code": "MIX_HIGH_CONTRAST_INTENSITY_WARNING",
            "rule": notice.rule_name,
            "block_a": notice.block_a,
            "block_b": notice.block_b,
            "score": notice.score,
            "reasons": list(notice.reasons),
            "severity": notice.severity,
            "message": notice.message,
        }
        for notice in mixing_warnings
        if "high_contrast_mix_intensity" in notice.reasons
    ]

    tile, source_block_vol = _to_region_tile(target)
    volume = tile.volume
    if len(volume) == 0:
        return ShaderApplyReport(
            0, 0, 0, diagnostics=tuple(high_contrast_diags), warnings=mixing_warnings
        )

    bounds = volume.region
    core = tile.core
    world_bounds = tile.world_bounds or bounds
    is_monolithic = core == world_bounds

    water_distances_l1, water_distances_euclid, exposure = _prepare_shader_spatial_fields(
        volume, shader, world_bounds
    )

    # core 範囲の世界座標 3D 配列で 2オクターブ低周波 fBm を一括評価（従来経路・銅酸化ルール用）
    core_lo = core.min - bounds.min
    core_size = core.size
    has_legacy_rule = any(not _uses_texturing_pipeline(r) for r in shader.rules)
    primary_u: np.ndarray | None = None
    secondary_u: np.ndarray | None = None
    if has_legacy_rule:
        ys = (np.arange(core_size.y, dtype=np.float32) + float(core.min.y))[:, None, None]
        zs = (np.arange(core_size.z, dtype=np.float32) + float(core.min.z))[None, :, None]
        xs = (np.arange(core_size.x, dtype=np.float32) + float(core.min.x))[None, None, :]
        primary_u = _spatial_fbm_unit(
            xs,
            ys,
            zs,
            seed=seed + shader.seed_offset + 0x51A7,
            wavelength=shader.wavelength,
            octaves=shader.octaves,
            persistence=shader.persistence,
            lacunarity=shader.lacunarity,
        )
        secondary_u = _spatial_fbm_unit(
            xs,
            ys,
            zs,
            seed=seed + shader.seed_offset + 0x9E37,
            wavelength=max(6.0, min(14.0, shader.wavelength * 0.85)),
            octaves=shader.octaves,
            persistence=shader.persistence,
            lacunarity=shader.lacunarity,
        )

    default_base_y = world_bounds.min.y if ground_height is None else ground_height

    # TexturingParams 付きルールの潜在場・正規化層・セル収集キャッシュ
    texturing_potential_cache: dict[
        int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]
    ] = {}
    texturing_layers_cache: dict[
        int,
        tuple[
            list[tuple[str, float]],
            list[tuple[str, float]],
            tuple[tuple[str, float], ...],
            tuple[tuple[str, float], ...],
        ],
    ] = {}
    texturing_compat_cache: dict[
        tuple[BlockState, int, str], tuple[list[tuple[str, str, float]], int]
    ] = {}
    texturing_cells_by_rule: dict[int, list[_TexturingCellRecord]] = {}

    # 従来経路用候補解決キャッシュ（(original_state, rule_idx, layer_kind) -> (valid_layers, skipped)）
    compat_cache: dict[tuple[BlockState, int, str], tuple[list[tuple[str, float]], int]] = {}
    updates: list[tuple[Vec3, BlockState, Any, str | None]] = []
    diagnostics: list[dict[str, Any]] = list(high_contrast_diags)
    evaluated = 0
    skipped_incompatible = 0
    validated_rules: set[int] = set()

    core_blocks = volume._blocks[
        core_lo.y : core_lo.y + core_size.y,
        core_lo.z : core_lo.z + core_size.z,
        core_lo.x : core_lo.x + core_size.x,
    ]
    nz_y, nz_z, nz_x = np.nonzero(core_blocks)

    for ly_i, lz_i, lx_i in zip(nz_y.tolist(), nz_z.tolist(), nz_x.tolist(), strict=True):
        wx = core.min.x + lx_i
        wy = core.min.y + ly_i
        wz = core.min.z + lz_i
        pos = Vec3(wx, wy, wz)
        original = volume.get(pos)
        if original is None or original.id in _AIR_IDS or original.id in _WATER_IDS:
            continue

        attr = volume.attributes(pos)
        if attr.reserved == "circulation":
            continue

        matched_idx: int | None = None
        for r_idx, rule in enumerate(shader.rules):
            if rule.matches(original, attr.role, block_index=index, block_data=block_data):
                matched_idx = r_idx
                break
        if matched_idx is None:
            continue

        evaluated += 1
        rule = shader.rules[matched_idx]
        if constraints is not None and explicit_layers and matched_idx not in validated_rules:
            assert index is not None
            _validate_explicit_layers(rule, constraints, index, volume.source_id_at(pos))
            validated_rules.add(matched_idx)
        vol_idx = volume._offset(pos)

        # ---- 新経路: TexturingParams 10 パラメータ分散/クラスタ＋共通距離場グラデーション ----
        if _uses_texturing_pipeline(rule):
            tex = rule.texturing
            assert tex is not None
            if matched_idx not in texturing_potential_cache:
                layers_entry = _resolve_rule_texturing_layers(rule, tex)
                texturing_layers_cache[matched_idx] = layers_entry
                base_layers_r, _, damp_cands_r, top_cands_r = layers_entry
                texturing_potential_cache[matched_idx] = _compute_texturing_potential_field(
                    tex,
                    volume,
                    core,
                    world_bounds,
                    seed=seed + shader.seed_offset,
                    rule_idx=matched_idx,
                    ground_height=default_base_y,
                    clearances=clearances,
                    exposure=exposure,
                    water_distances=water_distances_euclid,
                    has_damp=bool(damp_cands_r),
                    damp_only_env=(len(base_layers_r) <= 1 and bool(damp_cands_r) and not top_cands_r),
                    ground_damp_weight=rule.ground_damp_weight,
                    ground_damp_height=rule.ground_damp_height,
                    water_weight=rule.water_weight,
                    water_radius=rule.water_radius,
                )

            base_layers_r, resolution_layers, damp_cands, top_cands = texturing_layers_cache[matched_idx]
            exposure_bits = int(exposure[vol_idx]) if exposure is not None else 0
            primary_st, placeable_vars, var_end_penalties, sk, has_compat = _resolve_texturing_cell_candidates(
                original,
                resolution_layers,
                rule=rule,
                pos=pos,
                volume=volume,
                world_bounds=world_bounds,
                attr=attr,
                exposure_bits=exposure_bits,
                block_index=index,
                block_data=block_data,
                allow_fantasy=shader.allow_fantasy,
                compat_cache=texturing_compat_cache,
                rule_idx=matched_idx,
                constraints=constraints,
                explicit_layers=explicit_layers,
            )
            if not has_compat:
                skipped_incompatible += max(1, sk)
                diagnostics.append(
                    {
                        "code": "shader_incompatible_layers",
                        "rule": rule.name,
                        "position": pos.to_list(),
                        "source": original.to_string(),
                    }
                )
                continue

            phi_arr, tie1_arr, upsilon_arr, tie2_arr, g_arr, damp_arr = texturing_potential_cache[
                matched_idx
            ]
            in_support = True
            if tex.confine_to_gradient and g_arr is not None:
                in_support = float(g_arr[ly_i, lz_i, lx_i]) > 0.0
            damp_env, top_env = _compute_cell_env_strengths(
                pos,
                vol_idx,
                rule,
                default_base_y=default_base_y,
                fallback_y=world_bounds.min.y,
                water_distances=water_distances_euclid,
                exposure_bits=exposure_bits,
                has_damp=bool(damp_cands),
                has_top=bool(top_cands),
            )
            min_var_pen = _compute_min_var_end_penalty(
                base_layers_r, placeable_vars, var_end_penalties
            )
            phi_key: _OrderKey = (
                float(phi_arr[ly_i, lz_i, lx_i]),
                float(tie1_arr[ly_i, lz_i, lx_i]),
                pos.y,
                pos.z,
                pos.x,
            )
            psi_key: _OrderKey = (
                float(upsilon_arr[ly_i, lz_i, lx_i]),
                float(tie2_arr[ly_i, lz_i, lx_i]),
                pos.y,
                pos.z,
                pos.x,
            )
            texturing_cells_by_rule.setdefault(matched_idx, []).append(
                _TexturingCellRecord(
                    pos=pos,
                    original=original,
                    attr=attr,
                    source_id=volume.source_id_at(pos),
                    phi_key=phi_key,
                    psi_key=psi_key,
                    primary_state=primary_st,
                    placeable_vars=placeable_vars,
                    var_end_penalties=var_end_penalties,
                    min_var_end_penalty=min_var_pen,
                    in_gradient_support=in_support,
                    damp_env=damp_env,
                    top_env=top_env,
                    damp_u=float(damp_arr[ly_i, lz_i, lx_i]) if damp_arr is not None else None,
                )
            )
            continue

        # ---- 従来経路（texturing is None、既存テスト・ビット完全一致 100% 維持） ----
        assert primary_u is not None and secondary_u is not None
        u_main = float(primary_u[ly_i, lz_i, lx_i])
        u_sec = float(secondary_u[ly_i, lz_i, lx_i])

        # 環境勾配の算出（distance_fields 共通ヘルパーを利用）
        base_y = (
            int(default_base_y.get((wx, wz), world_bounds.min.y))
            if isinstance(default_base_y, Mapping)
            else int(default_base_y)
        )
        ground_factor = compute_ground_distance_factor(wy, base_y, rule.ground_damp_height)

        water_factor = 0.0
        rule_water_radius = max(
            rule.water_radius,
            rule.copper_oxidation.water_radius if rule.copper_oxidation is not None else 0,
        )
        if water_distances_l1 is not None and rule_water_radius > 0:
            dist = int(water_distances_l1[vol_idx])
            water_factor = compute_water_proximity_factor(dist, rule_water_radius)

        top_exposed = False
        if exposure is not None:
            # bit 2 が "up" (+Y)
            top_exposed = bool(int(exposure[vol_idx]) & (1 << 2))

        h_lo = world_bounds.min.y if rule.height_min is None else rule.height_min
        h_hi = world_bounds.max.y if rule.height_max is None else rule.height_max
        height_norm = max(0.0, min(1.0, (wy - h_lo) / float(max(1, h_hi - h_lo))))

        # 銅 4 段階酸化ブレンド（既定 waxed_*）
        if rule.copper_oxidation is not None and copper_oxidation_stage(original.id) is not None:
            ox_state = _apply_copper_oxidation(
                original,
                rule.copper_oxidation,
                noise_u=u_main,
                top_exposed=top_exposed,
                water_factor=water_factor,
                height_norm=height_norm,
                block_index=index,
                block_data=block_data,
                allow_fantasy=shader.allow_fantasy,
                constraints=constraints,
            )
            if constraints is not None:
                assert index is not None
                if ox_state is not None:
                    ox_state = _placement_candidate(ox_state, pos, volume, index, constraints)
                if ox_state is None:
                    ox_state = _placement_candidate(original, pos, volume, index, constraints)
            if ox_state is not None and ox_state != original:
                updates.append((pos, ox_state, attr, volume.source_id_at(pos)))
            continue

        # 湿気・上面露出専用層またはベース層の選択
        damp_strength = max(
            rule.ground_damp_weight * ground_factor,
            rule.water_weight * water_factor,
        )
        top_strength = rule.top_exposure_weight if top_exposed else 0.0

        selected_kind = "base"
        active_layers: Sequence[tuple[str, float]] = rule.base_layers
        if rule.damp_layers and damp_strength > 0.0 and u_sec < damp_strength:
            selected_kind = "damp"
            active_layers = rule.damp_layers
        elif rule.top_layers and top_strength > 0.0 and u_sec < top_strength:
            selected_kind = "top"
            active_layers = rule.top_layers

        cache_key = (original, matched_idx, selected_kind)
        cached = compat_cache.get(cache_key)
        if cached is None:
            cached = _resolve_compatible_layers(
                original,
                active_layers,
                match_family_shapes=rule.match_family_shapes,
                block_index=index,
                block_data=block_data,
                allow_fantasy=shader.allow_fantasy,
            )
            compat_cache[cache_key] = cached
        valid_layers, sk = cached
        if constraints is not None:
            assert index is not None
            resolved_layers = {}
            for bid, weight in valid_layers:
                candidate = resolve_oriented_replacement_state(
                    original, bid, pos=pos, volume=volume, world_bounds=world_bounds, attr=attr,
                    exposure_bits=int(exposure[vol_idx]) if exposure is not None else 0,
                    candidate_layers=valid_layers, block_index=index, block_data=block_data,
                )
                candidate = _placement_candidate(
                    candidate, pos, volume, index, constraints, explicit=explicit_layers, layer_spec=bid,
                )
                if candidate is not None:
                    resolved_layers[bid] = candidate
            valid_layers = [(bid, weight) for bid, weight in valid_layers if bid in resolved_layers]
        if not valid_layers:
            skipped_incompatible += max(1, sk)
            diagnostics.append(
                {
                    "code": "shader_incompatible_layers",
                    "rule": rule.name,
                    "position": pos.to_list(),
                    "source": original.to_string(),
                }
            )
            continue

        # 環境勾配でノイズ空間を滑らかにシフト（湿気・接地は暗色/前半側、高さ・露出は後半側へ寄せる）
        u_shifted = (
            u_main
            - 0.35 * (rule.ground_damp_weight * ground_factor + rule.water_weight * water_factor)
            + 0.25 * (rule.top_exposure_weight if top_exposed else 0.0)
            + 0.30 * rule.height_gradient_weight * (height_norm - 0.5)
        )
        u_clamped = max(0.0, min(0.999999, u_shifted))
        chosen_id = _select_weighted_layer(valid_layers, u_clamped)
        exposure_bits = int(exposure[vol_idx]) if exposure is not None else 0
        new_state = resolved_layers[chosen_id] if constraints is not None else resolve_oriented_replacement_state(
            original,
            chosen_id,
            pos=pos,
            volume=volume,
            world_bounds=world_bounds,
            attr=attr,
            exposure_bits=exposure_bits,
            candidate_layers=valid_layers,
            block_index=index,
            block_data=block_data,
        )
        if new_state != original:
            updates.append((pos, new_state, attr, volume.source_id_at(pos)))

    # TexturingParams 付きルールの割当て実行（事前確定済み実素材 ID 候補のみを使用）
    for r_idx, cells in texturing_cells_by_rule.items():
        rule = shader.rules[r_idx]
        tex = rule.texturing
        assert tex is not None
        canonical_layers, _, damp_cands, top_cands = texturing_layers_cache[r_idx]
        has_env = bool(damp_cands or top_cands)
        if len(canonical_layers) <= 1 and not has_env:
            if tex.mix_intensity is not None and tex.mix_intensity > 0.0:
                diagnostics.append(
                    {
                        "code": "MIX_NO_VARIATIONS_AVAILABLE",
                        "rule": rule.name,
                        "mix_intensity": float(tex.mix_intensity),
                        "message": (
                            f"ルール {rule.name!r} に変化材が存在しないため "
                            f"mix_intensity={tex.mix_intensity} は変化材ゼロとして扱われました"
                        ),
                    }
                )
            for cell in cells:
                if cell.primary_state != cell.original:
                    updates.append((cell.pos, cell.primary_state, cell.attr, cell.source_id))
            continue

        rule_thresholds = (
            ratio_thresholds.get(rule.name) if ratio_thresholds is not None else None
        )
        if rule_thresholds is not None:
            if (
                isinstance(rule_thresholds, _TwoStageRuleCutoffs)
                and rule_thresholds.capped_by_causal_support
            ):
                diagnostics.append(
                    {
                        "code": "MIX_CAPPED_BY_CAUSAL_SUPPORT",
                        "rule": rule.name,
                        "requested_non_primary": rule_thresholds.requested_non_primary,
                        "support_cells": rule_thresholds.support_cells,
                        "total_cells": rule_thresholds.total_cells,
                        "message": (
                            f"ルール {rule.name!r} は confine_to_gradient=True により "
                            f"G>0 サポート数 ({rule_thresholds.support_cells}/{rule_thresholds.total_cells}) へ上限クリップされました"
                        ),
                    }
                )
            weights = (
                _compute_target_weights_and_counts(canonical_layers, tex, len(cells))[0]
                if len(canonical_layers) > 1
                else [1.0 - _compute_env_only_mix_ratio(rule, tex)]
            )
            for cell in cells:
                chosen_st = _select_texturing_state_from_thresholds(
                    cell,
                    canonical_layers,
                    weights,
                    rule_thresholds,
                    damp_cands=damp_cands,
                    top_cands=top_cands,
                )
                if chosen_st != cell.original:
                    updates.append((cell.pos, chosen_st, cell.attr, cell.source_id))
        elif is_monolithic:
            assigned_states, cutoff_spec = _assign_texturing_monolithic_and_cutoffs(
                cells,
                canonical_layers,
                tex,
                rule=rule,
                block_index=index,
                damp_cands=damp_cands,
                top_cands=top_cands,
            )
            if cutoff_spec.capped_by_causal_support:
                diagnostics.append(
                    {
                        "code": "MIX_CAPPED_BY_CAUSAL_SUPPORT",
                        "rule": rule.name,
                        "requested_non_primary": cutoff_spec.requested_non_primary,
                        "support_cells": cutoff_spec.support_cells,
                        "total_cells": cutoff_spec.total_cells,
                        "message": (
                            f"ルール {rule.name!r} は confine_to_gradient=True により "
                            f"G>0 サポート数 ({cutoff_spec.support_cells}/{cutoff_spec.total_cells}) へ上限クリップされました"
                        ),
                    }
                )
            for cell, chosen_st in zip(cells, assigned_states, strict=True):
                if chosen_st != cell.original:
                    updates.append((cell.pos, chosen_st, cell.attr, cell.source_id))
        else:
            if len(canonical_layers) > 1:
                weights, _ = _compute_target_weights_and_counts(canonical_layers, tex, len(cells))
                primary_id = canonical_layers[0][0]
                gradient_enabled = float(tex.gradient_strength) > 0.0
                var_pairs = [
                    (
                        bid,
                        w,
                        _stage2_priority_key(
                            primary_id,
                            bid,
                            idx_v,
                            gradient_enabled=gradient_enabled,
                            block_index=index,
                        ),
                    )
                    for idx_v, (bid, w) in enumerate(
                        zip((b for b, _ in canonical_layers[1:]), weights[1:], strict=True)
                    )
                ]
                # 一括・共有しきい値と同一の共通ソートキーで高優先→低優先へ並べ、反転して
                # psi_key[0] が大きいほど高優先（シード近傍）へ対応させる
                var_pairs.sort(key=lambda item: item[2])
                streaming_asc: list[tuple[str, float]] | None = [
                    (bid, w) for bid, w, _ in reversed(var_pairs)
                ]
            else:
                weights = [1.0 - _compute_env_only_mix_ratio(rule, tex)]
                streaming_asc = None
            for cell in cells:
                chosen_st = _select_texturing_state_from_thresholds(
                    cell,
                    canonical_layers,
                    weights,
                    None,
                    streaming_severity_asc=streaming_asc,
                    damp_cands=damp_cands,
                    top_cands=top_cands,
                )
                if chosen_st != cell.original:
                    updates.append((cell.pos, chosen_st, cell.attr, cell.source_id))

    # core 一括反映（BlockVolume 入力時は元コンテナにも反映）
    for pos, state, attr, sid in updates:
        volume.set(pos, state, attr, source_id=sid)
        if source_block_vol is not None:
            source_block_vol.set(pos, state, attr, source_id=sid)

    return ShaderApplyReport(
        evaluated_cells=evaluated,
        replaced_cells=len(updates),
        skipped_incompatible=skipped_incompatible,
        diagnostics=tuple(diagnostics),
        warnings=mixing_warnings,
    )


def load_building_presets(path: Path | str | None = None) -> dict[str, dict[str, Any]]:
    """建築マテリアル/風化プリセット JSON を読み込む。"""
    preset_path = _DEFAULT_BUILDING_PRESETS_PATH if path is None else Path(path)
    if not preset_path.is_file():
        raise WorldForgeError(f"建築シェーダプリセットが見つかりません: {preset_path}")
    raw = json.loads(preset_path.read_text(encoding="utf-8"))
    presets = raw.get("presets")
    if not isinstance(presets, Mapping) or not presets:
        raise WorldForgeError("建築シェーダプリセットの presets 定義が不正です")
    return {str(k): dict(v) for k, v in presets.items()}


def list_building_presets(path: Path | str | None = None) -> tuple[str, ...]:
    """利用可能な建築プリセット名一覧を返す。"""
    return tuple(sorted(load_building_presets(path).keys()))


def load_building_shader_preset(
    name: str,
    *,
    path: Path | str | None = None,
    validate_mixing: bool = True,
    block_index: BlockIndex | None = None,
) -> tuple[MaterialShader, dict[str, Any]]:
    """指定名の建築プリセットから ``(MaterialShader, weathering_config)`` を返す。"""
    presets = load_building_presets(path)
    if name not in presets:
        raise WorldForgeError(
            f"未知の建築プリセットです: {name!r}（利用可能: {sorted(presets)}）"
        )
    entry = presets[name]
    shader = MaterialShader.from_dict(entry["shader"], explicit_layers=False)
    if validate_mixing:
        notices = inspect_shader_mixing(shader, block_index=block_index)
        if notices:
            detail = "; ".join(n.message for n in notices)
            raise WorldForgeError(
                f"建築プリセット {name!r} に混合不適合な層定義が含まれています: {detail}"
            )
    weathering = dict(entry.get("weathering", {}))
    return shader, weathering
