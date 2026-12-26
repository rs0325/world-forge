"""2D テクスチャからの視覚・質感 9 属性抽出（NumPy のみ）および規則ベース推定・同梱 JSON 読込。

新規外部依存を追加せず、2D RGBA 配列と可視マスクから OKLab 明度・色空間に基づく
9 属性を算出する。アニメーション PNG の先頭フレーム切り出し、単色/透過のエッジケース、
実 JAR とオフライン代表生成で共有するテーマ適性純関数を提供する。
"""

from __future__ import annotations

import importlib.resources
import json
import math
from collections.abc import Mapping, Sequence
from functools import cache
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np

from worldforge.blockdata.colors import srgb_to_oklab
from worldforge.contracts.types import FACE_ORDER
from worldforge.model.errors import WorldForgeError
from worldforge.storage._export_utils import DEFAULT_MINECRAFT_VERSION

VISUAL_ATTRIBUTES_SCHEMA_VERSION = "worldforge.visual_attributes.v1"
VISUAL_ATTRIBUTES_COMPACT_ENCODING = "compact_v1"

FACE_ATTRIBUTE_KEYS: tuple[str, ...] = (
    "side",
    "end",
    "down",
    "up",
    "north",
    "south",
    "west",
    "east",
)

DIRECTIONALITY_KINDS: tuple[str, ...] = (
    "isotropic",
    "horizontal",
    "vertical",
    "grid",
    "diagonal",
)

VISUAL_ATTRIBUTE_SOURCES: tuple[str, ...] = (
    "measured",
    "estimated",
)

THEME_NAMES: tuple[str, ...] = (
    "medieval",
    "modern",
    "industrial",
    "rustic",
    "classical",
    "gothic",
    "organic",
    "coastal",
)

_SIDE_FACES: frozenset[str] = frozenset({"north", "south", "east", "west"})
_PACKAGE_DATA_DIR = Path(__file__).resolve().parent / "data"


def _clamp01(value: float) -> float:
    if not math.isfinite(value):
        return 0.0
    return max(0.0, min(1.0, float(value)))


def normalize_texture_frame(rgba: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """2D RGBA 配列を 0..1 float64 へ正規化し、縦長アニメーション PNG は先頭 1 フレームへ切り出す。

    戻り値は ``(rgba_01, visible_mask)``。
    """
    arr = np.asarray(rgba, dtype=np.float64)
    if arr.ndim != 3 or arr.shape[2] != 4:
        raise WorldForgeError(f"RGBA 配列の形状は (H, W, 4) である必要があります: {arr.shape}")
    h, w, _ = arr.shape
    if h > w and w > 0 and h % w == 0:
        arr = arr[:w, :w, :]
    if arr.max(initial=0.0) > 1.0:
        arr = arr / 255.0
    arr = np.clip(arr, 0.0, 1.0)
    visible_mask = arr[:, :, 3] > (1.0 / 255.0)
    return arr, visible_mask


def extract_2d_texture_features(
    rgba: np.ndarray,
    visible_mask: np.ndarray | None = None,
) -> dict[str, Any] | None:
    """単一面の 2D RGBA 配列から画像由来の生特徴量を算出する。

    可視画素不足・極小解像度などで 2D 統計算出不能な場合は ``None`` を返す。
    縦長アニメーション PNG の先頭フレーム切り出し時は ``visible_mask`` も同一範囲で切り出す。
    """
    orig_arr = np.asarray(rgba)
    if orig_arr.ndim != 3 or orig_arr.shape[2] != 4:
        raise WorldForgeError(f"RGBA 配列の形状は (H, W, 4) である必要があります: {orig_arr.shape}")
    orig_h, orig_w, _ = orig_arr.shape
    is_anim = orig_h > orig_w and orig_w > 0 and orig_h % orig_w == 0

    arr, default_mask = normalize_texture_frame(orig_arr)
    if visible_mask is None:
        mask = default_mask
    else:
        raw_mask = np.asarray(visible_mask, dtype=bool)
        if is_anim and raw_mask.shape == (orig_h, orig_w):
            raw_mask = raw_mask[:orig_w, :orig_w]
        mask = raw_mask if raw_mask.shape == arr.shape[:2] else default_mask

    h, w = mask.shape
    vis_count = int(np.count_nonzero(mask))
    if h < 4 or w < 4 or vis_count < 16 or (vis_count / float(h * w)) < 0.25:
        return None

    oklab = srgb_to_oklab(arr[:, :, :3])
    L = oklab[:, :, 0]
    a_ch = oklab[:, :, 1]
    b_ch = oklab[:, :, 2]

    L_vis = L[mask]
    a_vis = a_ch[mask]
    b_vis = b_ch[mask]
    var_L = float(np.var(L_vis))

    # --- 1. 隣接 1 次勾配・ラプラシアン（surfaceRoughness & directionality 用） ---
    gx_mask = mask[:, 1:] & mask[:, :-1]
    gy_mask = mask[1:, :] & mask[:-1, :]

    if np.any(gx_mask):
        dL_x = L[:, 1:][gx_mask] - L[:, :-1][gx_mask]
        da_x = a_ch[:, 1:][gx_mask] - a_ch[:, :-1][gx_mask]
        db_x = b_ch[:, 1:][gx_mask] - b_ch[:, :-1][gx_mask]
        mag_x = np.sqrt(dL_x * dL_x + 0.5 * (da_x * da_x + db_x * db_x))
    else:
        dL_x = np.empty((0,), dtype=np.float64)
        mag_x = np.empty((0,), dtype=np.float64)

    if np.any(gy_mask):
        dL_y = L[1:, :][gy_mask] - L[:-1, :][gy_mask]
        da_y = a_ch[1:, :][gy_mask] - a_ch[:-1, :][gy_mask]
        db_y = b_ch[1:, :][gy_mask] - b_ch[:-1, :][gy_mask]
        mag_y = np.sqrt(dL_y * dL_y + 0.5 * (da_y * da_y + db_y * db_y))
    else:
        dL_y = np.empty((0,), dtype=np.float64)
        mag_y = np.empty((0,), dtype=np.float64)

    all_mag = np.concatenate((mag_x, mag_y)) if (mag_x.size or mag_y.size) else np.zeros((1,), dtype=np.float64)
    grad_rms = float(np.sqrt(np.mean(all_mag * all_mag)))

    # 4 近傍ラプラシアン（5 点すべて可視）
    lap_mask = (
        mask[1:-1, 1:-1]
        & mask[:-2, 1:-1]
        & mask[2:, 1:-1]
        & mask[1:-1, :-2]
        & mask[1:-1, 2:]
    )
    if np.any(lap_mask):
        lap = (
            4.0 * L[1:-1, 1:-1][lap_mask]
            - L[:-2, 1:-1][lap_mask]
            - L[2:, 1:-1][lap_mask]
            - L[1:-1, :-2][lap_mask]
            - L[1:-1, 2:][lap_mask]
        )
        lap_std = float(np.std(lap))
    else:
        lap_std = 0.0

    surface_roughness = _clamp01(0.55 * (grad_rms / 0.14) + 0.45 * (lap_std / 0.24))

    # --- 2. 巡回自己相関による patternRegularity（周期 2/4/8px、分散 0 安全処理） ---
    pattern_regularity, seam_energy = _compute_regularity_and_seam_energy(L, mask, var_L)

    # --- 3. 多重解像度ボックスプーリング 1x1/2x2/4x4/8x8 の分散保持率 (patternScale) ---
    pattern_scale = _compute_pattern_scale(L, mask, var_L)

    # --- 4. 2x2 構造テンソル異方性＋水平/垂直勾配比 (directionality) ---
    directionality = _compute_directionality(L, mask, var_L, seam_energy)

    # --- 5. visualComplexity（表面粗さと直交する構造モチーフ複雑度） ---
    visual_complexity = _compute_visual_complexity(
        L,
        mask,
        L_vis,
        a_vis,
        b_vis,
        var_L,
        lap_std * lap_std,
        all_mag,
        grad_rms,
        surface_roughness,
    )

    # --- 6. 画像由来の光沢指標（ハイライト尖度・鏡面勾配） ---
    raw_gloss = _compute_raw_gloss(L_vis, L, mask)

    # --- 7. borderProminence（外周 1px と内部の色差＋周期境界段差） ---
    border_prominence = _compute_border_prominence(oklab, mask)

    return {
        "patternRegularity": pattern_regularity,
        "surfaceRoughness": surface_roughness,
        "patternScale": pattern_scale,
        "directionality": directionality,
        "visualComplexity": visual_complexity,
        "rawGloss": raw_gloss,
        "borderProminence": border_prominence,
        "seamEnergy": seam_energy,
        "medianL": float(np.median(L_vis)),
    }


def _masked_autocorr(
    centered: np.ndarray,
    mask: np.ndarray,
    shift_y: int,
    shift_x: int,
) -> float:
    shifted = np.roll(np.roll(centered, shift_y, axis=0), shift_x, axis=1)
    shifted_mask = np.roll(np.roll(mask, shift_y, axis=0), shift_x, axis=1)
    pair = mask & shifted_mask
    if int(np.count_nonzero(pair)) < 8:
        return 0.0
    a = centered[pair]
    b = shifted[pair]
    denom = float(math.sqrt(float(np.sum(a * a)) * float(np.sum(b * b))))
    if denom <= 1e-12:
        return 0.0
    return float(np.sum(a * b)) / denom


def _compute_regularity_and_seam_energy(
    L: np.ndarray,
    mask: np.ndarray,
    var_L: float,
) -> tuple[float, float]:
    h, w = L.shape
    if var_L < 1e-7:
        return 0.0, 0.0

    mean_L = float(np.mean(L[mask]))
    centered = np.where(mask, L - mean_L, 0.0)

    # 周期 2 / 4 / 8px の水平・垂直・ランニングボンド（レンガ半周期ずらし）自己相関
    periodic_corrs: list[float] = []
    for p in (2, 4, 8):
        if p < w:
            periodic_corrs.append(max(0.0, _masked_autocorr(centered, mask, 0, p)))
        if p < h:
            periodic_corrs.append(max(0.0, _masked_autocorr(centered, mask, p, 0)))
        if p >= 4 and p < h and (p // 2) < w:
            periodic_corrs.append(max(0.0, _masked_autocorr(centered, mask, p, p // 2)))

    # 対照用の非周期シフト（ランダムノイズや単純グラデーションの底上げを差し引く）
    off_corrs: list[float] = []
    for sy, sx in ((3, 3), (5, 3), (3, 5)):
        if sy < h and sx < w:
            off_corrs.append(max(0.0, _masked_autocorr(centered, mask, sy, sx)))

    best_periodic = max(periodic_corrs) if periodic_corrs else 0.0
    mean_top2 = (
        sum(sorted(periodic_corrs, reverse=True)[:2]) / min(2, len(periodic_corrs))
        if periodic_corrs
        else 0.0
    )
    off_baseline = (sum(off_corrs) / len(off_corrs)) if off_corrs else 0.0

    # 行・列プロファイル分散比（直線目地エネルギー: レンガ・タイル・板材・磨き枠で高い）
    row_counts = np.sum(mask, axis=1)
    col_counts = np.sum(mask, axis=0)
    valid_rows = row_counts > 0
    valid_cols = col_counts > 0
    row_means = np.where(valid_rows, np.sum(np.where(mask, L, 0.0), axis=1) / np.maximum(row_counts, 1), mean_L)
    col_means = np.where(valid_cols, np.sum(np.where(mask, L, 0.0), axis=0) / np.maximum(col_counts, 1), mean_L)
    row_var_ratio = float(np.var(row_means[valid_rows])) / var_L if np.any(valid_rows) else 0.0
    col_var_ratio = float(np.var(col_means[valid_cols])) / var_L if np.any(valid_cols) else 0.0
    seam_energy = _clamp01(row_var_ratio + col_var_ratio)

    # 周期相関の突出度＋直線目地エネルギーから規則性を合成
    contrast = max(0.0, best_periodic - 0.5 * off_baseline)
    regularity = _clamp01(0.45 * best_periodic + 0.30 * contrast + 0.25 * min(1.0, seam_energy * 1.15))
    # 上位2周期がともに弱い場合は控えめにする
    regularity = _clamp01(0.75 * regularity + 0.25 * mean_top2)
    return regularity, seam_energy


def _compute_pattern_scale(L: np.ndarray, mask: np.ndarray, var_L: float) -> float:
    if var_L < 1e-7:
        return 0.0
    h, w = L.shape
    ratios: list[tuple[float, float]] = []
    for block_size, weight in ((2, 0.25), (4, 0.35), (8, 0.40)):
        nh = h // block_size
        nw = w // block_size
        if nh < 2 or nw < 2:
            continue
        sub_L = L[: nh * block_size, : nw * block_size].reshape(nh, block_size, nw, block_size)
        sub_m = mask[: nh * block_size, : nw * block_size].reshape(nh, block_size, nw, block_size)
        counts = np.sum(sub_m, axis=(1, 3))
        valid = counts > 0
        if int(np.count_nonzero(valid)) < 2:
            continue
        sums = np.sum(np.where(sub_m, sub_L, 0.0), axis=(1, 3))
        means = sums[valid] / counts[valid]
        ratio = _clamp01(float(np.var(means)) / var_L)
        ratios.append((ratio, weight))

    if not ratios:
        return 0.0
    total_w = sum(w for _, w in ratios)
    return _clamp01(sum(r * w for r, w in ratios) / total_w)


def _compute_directionality(
    L: np.ndarray,
    mask: np.ndarray,
    var_L: float,
    seam_energy: float,
) -> dict[str, Any]:
    if var_L < 1e-7:
        return {"kind": "isotropic", "strength": 0.0}

    # 中心差分構造テンソル J^(c) と 2x2 可視クワッド双線形セル勾配 J^(2) を合成し、
    # 1px 交互縞（周期 2px）でのナイキスト零点による方向性欠落を解消する。
    vc = mask[1:-1, 1:-1] & mask[1:-1, :-2] & mask[1:-1, 2:] & mask[:-2, 1:-1] & mask[2:, 1:-1]
    v2 = mask[:-1, :-1] & mask[:-1, 1:] & mask[1:, :-1] & mask[1:, 1:]
    n_vc = int(np.count_nonzero(vc))
    n_v2 = int(np.count_nonzero(v2))

    if n_vc < 4 and n_v2 < 4:
        return {"kind": "isotropic", "strength": 0.0}

    if n_v2 >= 4:
        gx2 = (0.5 * ((L[:-1, 1:] - L[:-1, :-1]) + (L[1:, 1:] - L[1:, :-1])))[v2]
        gy2 = (0.5 * ((L[1:, :-1] - L[:-1, :-1]) + (L[1:, 1:] - L[:-1, 1:])))[v2]
        jxx2 = float(np.mean(gx2 * gx2))
        jyy2 = float(np.mean(gy2 * gy2))
        jxy2 = float(np.mean(gx2 * gy2))
    else:
        jxx2 = jyy2 = jxy2 = 0.0

    if n_vc >= 4:
        gxc = 0.5 * (L[1:-1, 2:] - L[1:-1, :-2])[vc]
        gyc = 0.5 * (L[2:, 1:-1] - L[:-2, 1:-1])[vc]
        jxxc = float(np.mean(gxc * gxc))
        jyyc = float(np.mean(gyc * gyc))
        jxyc = float(np.mean(gxc * gyc))
        if n_v2 >= 4:
            jxx = 0.75 * jxxc + (0.25 / 4.0) * jxx2
            jyy = 0.75 * jyyc + (0.25 / 4.0) * jyy2
            jxy = 0.75 * jxyc + (0.25 / 4.0) * jxy2
        else:
            jxx, jyy, jxy = jxxc, jyyc, jxyc
    else:
        jxx = 0.25 * jxx2
        jyy = 0.25 * jyy2
        jxy = 0.25 * jxy2

    trace = jxx + jyy
    if trace <= 1e-10:
        return {"kind": "isotropic", "strength": 0.0}

    # 固有値差 / 固有値和（構造テンソル異方性 coherence）
    diff = jxx - jyy
    disc = math.sqrt(diff * diff + 4.0 * jxy * jxy)
    coherence = _clamp01(disc / (trace + 1e-12))

    # 水平/垂直勾配比（水平線が多いと垂直勾配 gy が大きく、垂直線が多いと水平勾配 gx が大きい）
    hv_ratio = abs(jyy - jxx) / (trace + 1e-12)
    diag_ratio = abs(2.0 * jxy) / (trace + 1e-12)

    # 軸射影（行・列プロファイル）
    row_counts = np.sum(mask, axis=1)
    col_counts = np.sum(mask, axis=0)
    mean_L = float(np.mean(L[mask]))
    valid_r = row_counts > 0
    valid_c = col_counts > 0
    row_means = np.where(valid_r, np.sum(np.where(mask, L, 0.0), axis=1) / np.maximum(row_counts, 1), mean_L)
    col_means = np.where(valid_c, np.sum(np.where(mask, L, 0.0), axis=0) / np.maximum(col_counts, 1), mean_L)
    row_var_ratio = float(np.var(row_means[valid_r])) / var_L if np.any(valid_r) else 0.0
    col_var_ratio = float(np.var(col_means[valid_c])) / var_L if np.any(valid_c) else 0.0

    # 方向分類:
    # 1) 対角成分が明確に強い -> diagonal
    if diag_ratio >= 0.38 and diag_ratio >= hv_ratio:
        return {"kind": "diagonal", "strength": _clamp01(coherence)}

    # 2) 水平線優勢 (gy >> gx かつ行プロファイル優勢) -> horizontal
    if jyy > jxx * 1.45 and (hv_ratio >= 0.22 or row_var_ratio > col_var_ratio * 1.8):
        strength = _clamp01(0.65 * coherence + 0.35 * min(1.0, row_var_ratio * 1.5))
        return {"kind": "horizontal", "strength": strength}

    # 3) 垂直線優勢 (gx >> gy かつ列プロファイル優勢) -> vertical
    if jxx > jyy * 1.45 and (hv_ratio >= 0.22 or col_var_ratio > row_var_ratio * 1.8):
        strength = _clamp01(0.65 * coherence + 0.35 * min(1.0, col_var_ratio * 1.5))
        return {"kind": "vertical", "strength": strength}

    # 4) 水平・垂直の直線目地が双方に存在 -> grid
    if seam_energy >= 0.32 and min(row_var_ratio, col_var_ratio) >= 0.06:
        strength = _clamp01(seam_energy * 0.85 + 0.15 * (1.0 - hv_ratio))
        return {"kind": "grid", "strength": strength}

    # 5) それ以外は等方性
    return {"kind": "isotropic", "strength": _clamp01(coherence * 0.5)}


def _masked_pair_corr(
    a_arr: np.ndarray,
    a_mask: np.ndarray,
    b_arr: np.ndarray,
    b_mask: np.ndarray,
) -> float:
    pair = a_mask & b_mask
    if int(np.count_nonzero(pair)) < 8:
        return 0.0
    va = a_arr[pair]
    vb = b_arr[pair]
    denom = math.sqrt(float(np.sum(va * va)) * float(np.sum(vb * vb)))
    if denom <= 1e-12:
        return 0.0
    return float(np.sum(va * vb)) / denom


def _compute_visual_complexity(
    L: np.ndarray,
    mask: np.ndarray,
    L_vis: np.ndarray,
    a_vis: np.ndarray,
    b_vis: np.ndarray,
    var_L: float,
    var_lap: float,
    all_mag: np.ndarray,
    grad_rms: float,
    surface_roughness: float,
) -> float:
    n = L_vis.size
    if n <= 1:
        return 0.0

    # (a) 鏡映・180°回転・1pxシフト反転モチーフ対称度 M_sym
    if var_L >= 1e-7:
        mean_L = float(np.mean(L_vis))
        L_c = np.where(mask, L - mean_L, 0.0)
        flip_x = L_c[:, ::-1]
        mask_fx = mask[:, ::-1]
        flip_y = L_c[::-1, :]
        mask_fy = mask[::-1, :]
        rot_180 = L_c[::-1, ::-1]
        mask_r180 = mask[::-1, ::-1]

        sym_corrs = (
            _masked_pair_corr(L_c, mask, flip_x, mask_fx),
            _masked_pair_corr(L_c, mask, flip_y, mask_fy),
            _masked_pair_corr(L_c, mask, rot_180, mask_r180),
            _masked_pair_corr(L_c, mask, np.roll(flip_x, 1, axis=1), np.roll(mask_fx, 1, axis=1)),
            _masked_pair_corr(L_c, mask, np.roll(flip_x, -1, axis=1), np.roll(mask_fx, -1, axis=1)),
            _masked_pair_corr(L_c, mask, np.roll(flip_y, 1, axis=0), np.roll(mask_fy, 1, axis=0)),
            _masked_pair_corr(L_c, mask, np.roll(flip_y, -1, axis=0), np.roll(mask_fy, -1, axis=0)),
        )
        m_sym = _clamp01(max(0.0, *sym_corrs))
    else:
        m_sym = 0.0

    # (b) 対ラプラシアン空間コヒーレンス C_spatial
    c_spatial = _clamp01(1.0 - min(1.0, var_lap / (16.0 * var_L + 1e-7)))

    # (c) 勾配輪郭局在度 E_loc
    if all_mag.size:
        q45, q90 = np.quantile(all_mag, (0.45, 0.90))
        e_loc = _clamp01(((float(q90 - q45)) / (grad_rms + 0.012)) / 1.55)
    else:
        e_loc = 0.0

    # (d) 色度構成多様度 D_chroma
    var_a = float(np.var(a_vis))
    var_b = float(np.var(b_vis))
    total_amp_var = var_L + 2.0 * (var_a + var_b)
    if total_amp_var < 1e-12:
        return 0.0
    d_chroma = _clamp01(math.sqrt(var_a + var_b) / 0.042)

    # (e) 振幅ゲート G_amp・非対称粒子減衰 G_grain
    g_amp = _clamp01(math.sqrt(total_amp_var) / 0.045)
    g_grain = 1.0 - 0.42 * surface_roughness * (1.0 - m_sym)

    return _clamp01(
        g_amp * g_grain * (0.36 * m_sym + 0.28 * c_spatial + 0.18 * e_loc + 0.18 * d_chroma)
    )


def _compute_raw_gloss(L_vis: np.ndarray, L: np.ndarray, mask: np.ndarray) -> float:
    if L_vis.size < 8:
        return 0.0
    std_L = float(np.std(L_vis))
    if std_L < 1e-5:
        return 0.25

    q50, q95 = np.quantile(L_vis, (0.50, 0.95))
    highlight_lift = _clamp01(float(q95 - q50) / 0.22)

    # 過剰尖度（正のハイライト尖り）
    z = (L_vis - float(np.mean(L_vis))) / std_L
    kurtosis = float(np.mean(z * z * z * z))
    kurt_score = _clamp01((kurtosis - 1.8) / 4.0)

    # ハイライト領域近傍の鏡面勾配
    hi_mask = mask & (L >= q95 - 0.02)
    gx_m = hi_mask[:, :-1] & mask[:, 1:]
    gy_m = hi_mask[:-1, :] & mask[1:, :]
    grads: list[np.ndarray] = []
    if np.any(gx_m):
        grads.append(np.abs(L[:, 1:][gx_m] - L[:, :-1][gx_m]))
    if np.any(gy_m):
        grads.append(np.abs(L[1:, :][gy_m] - L[:-1, :][gy_m]))
    spec_grad = _clamp01(float(np.mean(np.concatenate(grads))) / 0.14) if grads else 0.0

    return _clamp01(0.45 * highlight_lift + 0.25 * kurt_score + 0.30 * spec_grad)


def _compute_border_prominence(oklab: np.ndarray, mask: np.ndarray) -> float:
    h, w, _ = oklab.shape
    if h < 4 or w < 4:
        return 0.0

    border_mask = np.zeros((h, w), dtype=bool)
    border_mask[0, :] = True
    border_mask[-1, :] = True
    border_mask[:, 0] = True
    border_mask[:, -1] = True

    inner_mask = mask & (~border_mask)
    outer_mask = mask & border_mask

    if np.any(outer_mask) and np.any(inner_mask):
        outer_med = np.median(oklab[outer_mask], axis=0)
        inner_med = np.median(oklab[inner_mask], axis=0)
        frame_diff = float(np.linalg.norm(outer_med - inner_med))
        # 外周ピクセルの内部中央値からの平均距離も加味（明暗両縁取りを捉える）
        outer_dev = float(np.mean(np.linalg.norm(oklab[outer_mask] - inner_med, axis=1)))
        inner_dev = float(np.mean(np.linalg.norm(oklab[inner_mask] - inner_med, axis=1)))
        frame_excess = max(0.0, outer_dev - inner_dev)
        frame_score = _clamp01((frame_diff * 0.65 + frame_excess * 0.35) / 0.14)
    else:
        frame_score = 0.0

    # 周期境界段差（上端 vs 下端、左端 vs 右端）
    seam_diffs: list[float] = []
    tb_mask = mask[0, :] & mask[-1, :]
    if np.any(tb_mask):
        seam_diffs.append(float(np.mean(np.linalg.norm(oklab[0, tb_mask] - oklab[-1, tb_mask], axis=1))))
    lr_mask = mask[:, 0] & mask[:, -1]
    if np.any(lr_mask):
        seam_diffs.append(float(np.mean(np.linalg.norm(oklab[lr_mask, 0] - oklab[lr_mask, -1], axis=1))))
    wrap_score = _clamp01((sum(seam_diffs) / len(seam_diffs)) / 0.16) if seam_diffs else 0.0

    return _clamp01(0.65 * frame_score + 0.35 * wrap_score)


def _material_gloss_prior(
    material: str,
    sub_material: str | None,
    texture: str,
    degradation_stage: str,
) -> float:
    if material == "metal":
        if sub_material == "copper":
            return {
                "clean": 0.90,
                "exposed": 0.62,
                "weathered": 0.32,
                "oxidized": 0.14,
            }.get(degradation_stage, 0.75)
        if sub_material in {"gold", "iron"}:
            return 0.94
        if sub_material == "netherite":
            return 0.72
        return 0.85
    if material == "glass":
        return 0.72
    if material == "mineral":
        return 0.76 if texture in {"polished", "cut", "chiseled"} else 0.45
    if material == "ice_snow":
        return 0.68 if sub_material == "ice" else 0.12
    if material in {"stone", "brick"}:
        if texture == "polished":
            return 0.34
        if texture in {"cut", "chiseled", "tile"}:
            return 0.22
        return 0.10
    if material == "terracotta" and sub_material == "glazed_terracotta":
        return 0.58
    if material == "light":
        return 0.45
    if material in {"concrete", "terracotta", "plaster"}:
        return 0.12
    if material == "wood":
        return 0.14 if texture == "planks" else 0.08
    return 0.06


def _base_processing_level(
    material: str,
    texture: str,
    degradation_kind: str,
) -> float:
    """自然岩/土 0.0、丸石 0.25、切石/板材 0.55、レンガ/タイル 0.75、磨き/彫刻 1.0 を基準とする。"""
    if texture in {"polished", "chiseled"}:
        base = 0.95
    elif texture in {"brick", "tile"}:
        base = 0.75
    elif texture in {"cut", "planks"}:
        base = 0.55
    elif texture == "cobbled":
        base = 0.25
    elif texture in {"metallic", "glass"}:
        base = 0.70
    elif texture in {"matte", "fabric"}:
        base = 0.60
    elif texture in {"rough", "organic", "log"}:
        base = 0.05 if material in {"stone", "soil", "sand", "plant", "ore", "ice_snow"} else 0.15
    else:
        base = 0.20

    if degradation_kind in {"cracked", "mossy"}:
        base = max(0.0, base - 0.06)
    return base


def compute_theme_affinity(
    *,
    material: str,
    sub_material: str | None,
    texture: str,
    degradation_kind: str,
    degradation_stage: str,
    processing_level: float,
    surface_roughness: float,
    metallic_gloss: float,
    median_oklab: Sequence[float] | None = None,
) -> dict[str, float]:
    """実 JAR 生成とオフライン代表生成で共有するテーマ適性スコアマップ純関数。"""
    L = float(median_oklab[0]) if median_oklab is not None and len(median_oklab) >= 3 else 0.55
    a = float(median_oklab[1]) if median_oklab is not None and len(median_oklab) >= 3 else 0.0
    b = float(median_oklab[2]) if median_oklab is not None and len(median_oklab) >= 3 else 0.0
    is_dark = L < 0.42
    is_bright = L > 0.75
    is_warm = (a > 0.02 or b > 0.04)
    is_cool = (a < -0.02 or b < -0.03)
    is_weathered = degradation_kind != "none"

    scores: dict[str, float] = {k: 0.25 for k in THEME_NAMES}

    # medieval: 石・レンガ・丸石・木材・金属
    med = 0.25
    if material in {"stone", "brick", "wood"}:
        med += 0.45
    elif material == "metal":
        med += 0.30
    elif material == "terracotta":
        med += 0.20
    if texture in {"brick", "cobbled", "planks", "log", "chiseled"}:
        med += 0.18
    if is_weathered:
        med += 0.08
    if material == "concrete":
        med -= 0.15
    scores["medieval"] = _clamp01(med)

    # modern: コンクリート・ガラス・滑らかな石/磨き・金属・高加工度・低粗さ
    mod = 0.20 + 0.30 * processing_level + 0.20 * (1.0 - surface_roughness)
    if material in {"concrete", "glass", "plaster"}:
        mod += 0.32
    elif material == "metal" and degradation_stage == "clean":
        mod += 0.22
    elif sub_material in {"quartz", "calcite", "andesite"} and texture == "polished":
        mod += 0.22
    if is_weathered or texture == "cobbled":
        mod -= 0.25
    scores["modern"] = _clamp01(mod)

    # industrial: 金属・銅・レンガ・ディープスレート・ブラックストーン・コンクリート
    ind = 0.20 + 0.30 * metallic_gloss
    if material == "metal":
        ind += 0.42
    elif material in {"brick", "concrete"}:
        ind += 0.28
    elif sub_material in {"deepslate", "blackstone", "andesite"}:
        ind += 0.28
    if texture in {"brick", "tile", "cut", "metallic"}:
        ind += 0.12
    if degradation_kind == "oxidation":
        ind += 0.12
    scores["industrial"] = _clamp01(ind)

    # rustic: 木材・丸石・土/苔・テラコッタ・素朴な粗さ
    rus = 0.22 + 0.25 * surface_roughness
    if material in {"wood", "soil", "terracotta"}:
        rus += 0.38
    elif material in {"stone", "brick"} and texture in {"cobbled", "rough", "brick"}:
        rus += 0.30
    if degradation_kind in {"mossy", "cracked"}:
        rus += 0.15
    if material in {"concrete", "glass"}:
        rus -= 0.18
    scores["rustic"] = _clamp01(rus)

    # classical: クォーツ・砂岩・方解石・磨き/彫刻石・明るい色調
    cls_score = 0.18 + 0.32 * processing_level
    if sub_material in {"quartz", "sandstone", "calcite", "diorite"}:
        cls_score += 0.38
    elif material in {"stone", "mineral", "plaster"} and texture in {"polished", "chiseled", "cut"}:
        cls_score += 0.25
    if is_bright:
        cls_score += 0.12
    if texture in {"cobbled", "organic"}:
        cls_score -= 0.20
    scores["classical"] = _clamp01(cls_score)

    # gothic: 暗色石材・ディープスレート・ブラックストーン・ステンドグラス・レンガ
    goth = 0.18
    if is_dark:
        goth += 0.32
    if sub_material in {"deepslate", "blackstone", "obsidian"}:
        goth += 0.35
    elif material in {"stone", "brick"} and texture in {"brick", "tile", "chiseled"}:
        goth += 0.20
    elif material == "glass" and sub_material == "stained_glass":
        goth += 0.30
    if is_bright:
        goth -= 0.15
    scores["gothic"] = _clamp01(goth)

    # organic: 植物・土・木材・自然石・苔・低加工度
    org = 0.20 + 0.30 * (1.0 - processing_level)
    if material in {"plant", "soil", "sand", "wood"}:
        org += 0.42
    elif material == "stone" and texture in {"rough", "cobbled"}:
        org += 0.20
    if degradation_kind == "mossy":
        org += 0.18
    if material in {"metal", "concrete"}:
        org -= 0.20
    scores["organic"] = _clamp01(org)

    # coastal: プリズマリン・砂岩・白系漆喰/コンクリート・青緑酸化銅・明るい寒色/暖色
    coast = 0.20
    if sub_material in {"prismarine", "sandstone", "calcite"}:
        coast += 0.42
    elif sub_material == "copper" and degradation_stage in {"weathered", "oxidized"}:
        coast += 0.45
    elif material in {"concrete", "plaster", "terracotta", "sand"} and (is_bright or is_cool or is_warm):
        coast += 0.25
    if is_dark and sub_material not in {"prismarine"}:
        coast -= 0.12
    scores["coastal"] = _clamp01(coast)

    return {k: round(v, 4) for k, v in scores.items()}


def compose_measured_visual_attributes(
    face_features: Mapping[str, dict[str, Any]],
    *,
    material: str,
    sub_material: str | None,
    texture: str,
    degradation_kind: str,
    degradation_stage: str,
    median_oklab: Sequence[float] | None = None,
    minecraft_version: str = DEFAULT_MINECRAFT_VERSION,
) -> dict[str, Any]:
    """複数面の実測 2D 特徴量を集約し、9 属性＋メタデータ辞書を組み立てる。

    実測面が 0 件の場合は規則推定へフォールバックする。
    """
    if not face_features:
        return estimate_visual_attributes(
            material=material,
            sub_material=sub_material,
            texture=texture,
            degradation_kind=degradation_kind,
            degradation_stage=degradation_stage,
            median_oklab=median_oklab,
            minecraft_version=minecraft_version,
        )

    # 側面を優先重み 2.0、上下面を 1.0 で加重平均
    weighted: list[tuple[dict[str, Any], float]] = []
    for face_name, feat in face_features.items():
        w = 2.0 if face_name in _SIDE_FACES else 1.0
        weighted.append((feat, w))
    total_w = sum(w for _, w in weighted)

    def _wavg(key: str) -> float:
        return sum(float(feat[key]) * w for feat, w in weighted) / total_w

    pattern_regularity = _clamp01(_wavg("patternRegularity"))
    surface_roughness = _clamp01(_wavg("surfaceRoughness"))
    pattern_scale = _clamp01(_wavg("patternScale"))
    visual_complexity = _clamp01(_wavg("visualComplexity"))
    raw_gloss = _clamp01(_wavg("rawGloss"))
    border_prominence = _clamp01(_wavg("borderProminence"))
    seam_energy = _clamp01(_wavg("seamEnergy"))

    # directionality: 側面があれば側面から、なければ全面から最大重み付き強度の kind を採用
    side_feats = [feat for fname, feat in face_features.items() if fname in _SIDE_FACES]
    dir_pool = side_feats if side_feats else list(face_features.values())
    kind_scores: dict[str, float] = {}
    kind_counts: dict[str, int] = {}
    for feat in dir_pool:
        d = feat["directionality"]
        k = str(d["kind"])
        s = float(d["strength"])
        kind_scores[k] = kind_scores.get(k, 0.0) + s + (0.05 if k != "isotropic" else 0.0)
        kind_counts[k] = kind_counts.get(k, 0) + 1
    best_kind = max(kind_scores.items(), key=lambda item: (item[1], item[0]))[0]
    best_strength = sum(
        float(feat["directionality"]["strength"])
        for feat in dir_pool
        if feat["directionality"]["kind"] == best_kind
    ) / max(1, kind_counts[best_kind])
    directionality = {"kind": best_kind, "strength": round(_clamp01(best_strength), 4)}

    # processingLevel: 基準値 ± 直線目地エネルギー微補正
    base_proc = _base_processing_level(material, texture, degradation_kind)
    seam_delta = (seam_energy - 0.25) * 0.14
    processing_level = _clamp01(base_proc + seam_delta)

    # metallicGloss: 画像光沢 × 材質事前分布
    gloss_prior = _material_gloss_prior(material, sub_material, texture, degradation_stage)
    metallic_gloss = _clamp01(gloss_prior * (0.45 + 0.55 * raw_gloss))

    theme_affinity = compute_theme_affinity(
        material=material,
        sub_material=sub_material,
        texture=texture,
        degradation_kind=degradation_kind,
        degradation_stage=degradation_stage,
        processing_level=processing_level,
        surface_roughness=surface_roughness,
        metallic_gloss=metallic_gloss,
        median_oklab=median_oklab,
    )

    result: dict[str, Any] = {
        "processingLevel": round(processing_level, 4),
        "patternRegularity": round(pattern_regularity, 4),
        "surfaceRoughness": round(surface_roughness, 4),
        "patternScale": round(pattern_scale, 4),
        "directionality": directionality,
        "visualComplexity": round(visual_complexity, 4),
        "metallicGloss": round(metallic_gloss, 4),
        "borderProminence": round(border_prominence, 4),
        "themeAffinity": theme_affinity,
        "visualAttributeSource": "measured",
        "minecraftVersion": minecraft_version,
    }
    face_diff = compose_face_visual_attributes_diff(
        face_features,
        aggregate_attrs=result,
        material=material,
        sub_material=sub_material,
        texture=texture,
        degradation_kind=degradation_kind,
        degradation_stage=degradation_stage,
    )
    if face_diff:
        result["faceAttributes"] = face_diff
    return result


def _compose_single_face_compact(
    feat: Mapping[str, Any],
    *,
    base_proc: float,
    gloss_prior: float,
) -> list[Any]:
    seam_energy = _clamp01(float(feat["seamEnergy"]))
    proc = round(_clamp01(base_proc + (seam_energy - 0.25) * 0.14), 4)
    reg = round(_clamp01(float(feat["patternRegularity"])), 4)
    rough = round(_clamp01(float(feat["surfaceRoughness"])), 4)
    scale = round(_clamp01(float(feat["patternScale"])), 4)
    d = feat["directionality"]
    dir_kind = str(d["kind"])
    dir_strength = round(_clamp01(float(d["strength"])), 4)
    comp = round(_clamp01(float(feat["visualComplexity"])), 4)
    raw_gloss = _clamp01(float(feat["rawGloss"]))
    gloss = round(_clamp01(gloss_prior * (0.45 + 0.55 * raw_gloss)), 4)
    border = round(_clamp01(float(feat["borderProminence"])), 4)
    return [proc, reg, rough, scale, dir_kind, dir_strength, comp, gloss, border]


def _aggregate_compact_array(attrs: Mapping[str, Any]) -> list[Any]:
    d = attrs["directionality"]
    return [
        round(float(attrs["processingLevel"]), 4),
        round(float(attrs["patternRegularity"]), 4),
        round(float(attrs["surfaceRoughness"]), 4),
        round(float(attrs["patternScale"]), 4),
        str(d["kind"]),
        round(float(d["strength"]), 4),
        round(float(attrs["visualComplexity"]), 4),
        round(float(attrs["metallicGloss"]), 4),
        round(float(attrs["borderProminence"]), 4),
    ]


def compose_face_visual_attributes_diff(
    face_features: Mapping[str, Mapping[str, Any]],
    *,
    aggregate_attrs: Mapping[str, Any],
    material: str,
    sub_material: str | None,
    texture: str,
    degradation_kind: str,
    degradation_stage: str,
) -> dict[str, list[Any]] | None:
    """実測面間で 8 視覚属性が異なる多面ブロックのみ、コンパクト差分辞書を返す。

    戻り値のキーは ``side / end / down / up / north / south / west / east`` のうち差分のみ、
    値は 9 要素配列 ``[proc, reg, rough, scale, dirKind, dirStrength, comp, gloss, border]``。
    全実測面が同一（単一テクスチャ等）または実測面 1 面以下の場合は ``None`` を返す。
    """
    if len(face_features) < 2:
        return None

    base_proc = _base_processing_level(material, texture, degradation_kind)
    gloss_prior = _material_gloss_prior(material, sub_material, texture, degradation_stage)

    per_face: dict[str, list[Any]] = {}
    for face_name in FACE_ORDER:
        feat = face_features.get(face_name)
        if feat is not None:
            per_face[face_name] = _compose_single_face_compact(
                feat,
                base_proc=base_proc,
                gloss_prior=gloss_prior,
            )

    if len(per_face) < 2:
        return None

    unique_vecs = {tuple(v) for v in per_face.values()}
    if len(unique_vecs) <= 1:
        return None

    agg_vec = tuple(_aggregate_compact_array(aggregate_attrs))
    out: dict[str, list[Any]] = {}

    side_names = ("north", "south", "west", "east")
    if all(f in per_face for f in side_names) and len({tuple(per_face[f]) for f in side_names}) == 1:
        if tuple(per_face["north"]) != agg_vec:
            out["side"] = list(per_face["north"])
    else:
        for f in side_names:
            if f in per_face and tuple(per_face[f]) != agg_vec:
                out[f] = list(per_face[f])

    if "up" in per_face and "down" in per_face and per_face["up"] == per_face["down"]:
        if tuple(per_face["up"]) != agg_vec:
            out["end"] = list(per_face["up"])
    else:
        for f in ("down", "up"):
            if f in per_face and tuple(per_face[f]) != agg_vec:
                out[f] = list(per_face[f])

    if not out:
        return None
    return {k: out[k] for k in FACE_ATTRIBUTE_KEYS if k in out}


def decode_face_visual_entry(
    raw: Sequence[Any] | Mapping[str, Any],
    base: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """面単位視覚属性（9 要素コンパクト配列または互換部分辞書）を 8 属性辞書へ展開する。"""
    if isinstance(raw, Mapping):
        merged: dict[str, Any] = {}
        if base is not None:
            for k in (
                "processingLevel",
                "patternRegularity",
                "surfaceRoughness",
                "patternScale",
                "visualComplexity",
                "metallicGloss",
                "borderProminence",
            ):
                if k in base:
                    merged[k] = float(base[k])
            base_dir = base.get("directionality")
            if isinstance(base_dir, Mapping):
                merged["directionality"] = {
                    "kind": str(base_dir.get("kind", "isotropic")),
                    "strength": float(base_dir.get("strength", 0.0)),
                }
        for k in (
            "processingLevel",
            "patternRegularity",
            "surfaceRoughness",
            "patternScale",
            "visualComplexity",
            "metallicGloss",
            "borderProminence",
        ):
            if k in raw:
                merged[k] = float(raw[k])
        if isinstance(raw.get("directionality"), Mapping):
            cur_dir = dict(merged.get("directionality", {}))
            cur_dir.update(
                {
                    "kind": str(raw["directionality"].get("kind", cur_dir.get("kind", "isotropic"))),
                    "strength": float(
                        raw["directionality"].get("strength", cur_dir.get("strength", 0.0))
                    ),
                }
            )
            merged["directionality"] = cur_dir
        return merged

    if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)) and len(raw) == 9:
        return {
            "processingLevel": float(raw[0]),
            "patternRegularity": float(raw[1]),
            "surfaceRoughness": float(raw[2]),
            "patternScale": float(raw[3]),
            "directionality": {
                "kind": str(raw[4]),
                "strength": float(raw[5]),
            },
            "visualComplexity": float(raw[6]),
            "metallicGloss": float(raw[7]),
            "borderProminence": float(raw[8]),
        }

    raise WorldForgeError(f"不正な faceAttributes エントリ形式です: {raw!r}")


def estimate_visual_attributes(
    *,
    material: str,
    sub_material: str | None,
    texture: str,
    degradation_kind: str,
    degradation_stage: str,
    median_oklab: Sequence[float] | None = None,
    minecraft_version: str = DEFAULT_MINECRAFT_VERSION,
) -> dict[str, Any]:
    """2D テクスチャ実測値が得られないブロック向けの規則ベース 9 属性推定。"""
    processing_level = _base_processing_level(material, texture, degradation_kind)

    regularity_map = {
        "brick": 0.72,
        "tile": 0.76,
        "planks": 0.65,
        "chiseled": 0.68,
        "cut": 0.60,
        "polished": 0.45,
        "cobbled": 0.22,
        "rough": 0.15,
        "log": 0.55,
        "metallic": 0.35,
        "matte": 0.10,
        "fabric": 0.25,
        "glass": 0.20,
        "organic": 0.15,
        "other": 0.20,
    }
    roughness_map = {
        "cobbled": 0.68,
        "rough": 0.48,
        "organic": 0.55,
        "log": 0.50,
        "brick": 0.38,
        "tile": 0.34,
        "chiseled": 0.36,
        "planks": 0.30,
        "cut": 0.26,
        "fabric": 0.28,
        "polished": 0.18,
        "metallic": 0.22,
        "matte": 0.10,
        "glass": 0.12,
        "other": 0.30,
    }
    scale_map = {
        "brick": 0.58,
        "tile": 0.48,
        "cobbled": 0.42,
        "planks": 0.55,
        "log": 0.60,
        "chiseled": 0.52,
        "cut": 0.55,
        "polished": 0.62,
        "rough": 0.28,
        "metallic": 0.50,
        "matte": 0.15,
        "fabric": 0.25,
        "glass": 0.30,
        "organic": 0.35,
        "other": 0.30,
    }
    dir_map: dict[str, tuple[str, float]] = {
        "brick": ("grid", 0.55),
        "tile": ("grid", 0.60),
        "cut": ("grid", 0.50),
        "planks": ("horizontal", 0.65),
        "log": ("vertical", 0.65),
        "chiseled": ("grid", 0.55),
        "polished": ("grid", 0.35),
        "cobbled": ("isotropic", 0.15),
        "rough": ("isotropic", 0.12),
        "metallic": ("isotropic", 0.20),
        "matte": ("isotropic", 0.05),
        "fabric": ("isotropic", 0.15),
        "glass": ("diagonal", 0.25),
        "organic": ("isotropic", 0.15),
        "other": ("isotropic", 0.10),
    }
    complexity_map = {
        "chiseled": 0.55,
        "brick": 0.54,
        "cut": 0.52,
        "planks": 0.52,
        "metallic": 0.50,
        "polished": 0.44,
        "tile": 0.40,
        "organic": 0.34,
        "fabric": 0.32,
        "rough": 0.30,
        "log": 0.30,
        "cobbled": 0.24,
        "matte": 0.10,
        "glass": 0.08,
        "other": 0.34,
    }
    border_map = {
        "polished": 0.48,
        "cut": 0.45,
        "chiseled": 0.52,
        "glass": 0.45,
        "metallic": 0.35,
        "brick": 0.22,
        "tile": 0.26,
        "planks": 0.18,
        "cobbled": 0.16,
        "rough": 0.12,
        "matte": 0.08,
        "fabric": 0.10,
        "organic": 0.14,
        "log": 0.18,
        "other": 0.15,
    }

    pattern_regularity = regularity_map.get(texture, 0.20)
    surface_roughness = roughness_map.get(texture, 0.30)
    if degradation_kind in {"cracked", "mossy"}:
        surface_roughness = _clamp01(surface_roughness + 0.08)
    pattern_scale = scale_map.get(texture, 0.30)
    dir_kind, dir_strength = dir_map.get(texture, ("isotropic", 0.10))
    visual_complexity = complexity_map.get(texture, complexity_map["other"])
    border_prominence = border_map.get(texture, 0.15)

    gloss_prior = _material_gloss_prior(material, sub_material, texture, degradation_stage)
    metallic_gloss = _clamp01(gloss_prior * 0.72)

    theme_affinity = compute_theme_affinity(
        material=material,
        sub_material=sub_material,
        texture=texture,
        degradation_kind=degradation_kind,
        degradation_stage=degradation_stage,
        processing_level=processing_level,
        surface_roughness=surface_roughness,
        metallic_gloss=metallic_gloss,
        median_oklab=median_oklab,
    )

    return {
        "processingLevel": round(_clamp01(processing_level), 4),
        "patternRegularity": round(_clamp01(pattern_regularity), 4),
        "surfaceRoughness": round(_clamp01(surface_roughness), 4),
        "patternScale": round(_clamp01(pattern_scale), 4),
        "directionality": {"kind": dir_kind, "strength": round(_clamp01(dir_strength), 4)},
        "visualComplexity": round(_clamp01(visual_complexity), 4),
        "metallicGloss": round(_clamp01(metallic_gloss), 4),
        "borderProminence": round(_clamp01(border_prominence), 4),
        "themeAffinity": theme_affinity,
        "visualAttributeSource": "estimated",
        "minecraftVersion": minecraft_version,
    }


def aggregate_face_texture_features(
    weighted_features: Sequence[tuple[int, Mapping[str, Any]]],
) -> dict[str, Any] | None:
    """同一面内の複数テクスチャ特徴量を可視面積（可視画素数）で順序非依存に加重集約する。"""
    valid = [(int(area), feat) for area, feat in weighted_features if int(area) > 0]
    if not valid:
        return None
    if len(valid) == 1:
        feat = valid[0][1]
        return {
            **feat,
            "directionality": dict(feat["directionality"]),
        }

    total_area = float(sum(area for area, _ in valid))

    def _wavg(key: str) -> float:
        return sum(float(feat[key]) * float(area) for area, feat in valid) / total_area

    kind_weight_sum: dict[str, float] = {}
    kind_strength_weighted: dict[str, float] = {}
    for area, feat in valid:
        d = feat["directionality"]
        k = str(d["kind"])
        s = float(d["strength"])
        w = float(area)
        kind_weight_sum[k] = kind_weight_sum.get(k, 0.0) + w * (s + (0.05 if k != "isotropic" else 0.0))
        kind_strength_weighted[k] = kind_strength_weighted.get(k, 0.0) + w * s

    best_kind = max(kind_weight_sum.items(), key=lambda item: (round(item[1], 12), item[0]))[0]
    best_kind_area = sum(
        float(area) for area, feat in valid if str(feat["directionality"]["kind"]) == best_kind
    )
    best_strength = _clamp01(kind_strength_weighted[best_kind] / max(1.0, best_kind_area))

    return {
        "patternRegularity": _clamp01(_wavg("patternRegularity")),
        "surfaceRoughness": _clamp01(_wavg("surfaceRoughness")),
        "patternScale": _clamp01(_wavg("patternScale")),
        "directionality": {"kind": best_kind, "strength": best_strength},
        "visualComplexity": _clamp01(_wavg("visualComplexity")),
        "rawGloss": _clamp01(_wavg("rawGloss")),
        "borderProminence": _clamp01(_wavg("borderProminence")),
        "seamEnergy": _clamp01(_wavg("seamEnergy")),
        "medianL": _clamp01(_wavg("medianL")),
    }


def _median_oklab_from_faces(faces: Mapping[str, Any] | None) -> tuple[float, float, float] | None:
    if not isinstance(faces, Mapping):
        return None
    side = [
        faces[f]["median"]
        for f in ("north", "south", "east", "west")
        if f in faces and isinstance(faces[f], Mapping) and "median" in faces[f]
    ]
    pool = (
        side
        if side
        else [v["median"] for v in faces.values() if isinstance(v, Mapping) and "median" in v]
    )
    if not pool:
        return None
    n = float(len(pool))
    return (
        sum(float(v[0]) for v in pool) / n,
        sum(float(v[1]) for v in pool) / n,
        sum(float(v[2]) for v in pool) / n,
    )


def attach_visual_attributes_to_blocks(
    blocks: Mapping[str, dict[str, Any]],
    *,
    faces_by_block: Mapping[str, Mapping[str, Any]],
    features_by_block: Mapping[str, Mapping[str, dict[str, Any]]],
    minecraft_version: str = DEFAULT_MINECRAFT_VERSION,
) -> tuple[int, int]:
    """抽出済みの 6 面色・2D 特徴量から各ブロックの ``attributes`` へ 9 属性を共通組立・反映する。

    戻り値は ``(measured_count, estimated_count)``。
    """
    measured_count = 0
    estimated_count = 0
    for block_id, entry in blocks.items():
        attrs = entry.get("attributes")
        if not isinstance(attrs, dict):
            continue
        deg = attrs.get("degradation", {})
        median_oklab = _median_oklab_from_faces(faces_by_block.get(block_id) or entry.get("faces"))
        face_feats = features_by_block.get(block_id, {})
        if face_feats:
            visual = compose_measured_visual_attributes(
                face_feats,
                material=str(entry.get("material", "other")),
                sub_material=attrs.get("subMaterial"),
                texture=str(attrs.get("texture", "other")),
                degradation_kind=str(deg.get("kind", "none")),
                degradation_stage=str(deg.get("stage", "clean")),
                median_oklab=median_oklab,
                minecraft_version=minecraft_version,
            )
            measured_count += 1
        else:
            visual = estimate_visual_attributes(
                material=str(entry.get("material", "other")),
                sub_material=attrs.get("subMaterial"),
                texture=str(attrs.get("texture", "other")),
                degradation_kind=str(deg.get("kind", "none")),
                degradation_stage=str(deg.get("stage", "clean")),
                median_oklab=median_oklab,
                minecraft_version=minecraft_version,
            )
            estimated_count += 1
        attrs.update(visual)
    return measured_count, estimated_count


def bundled_visual_attributes_path(version: str = DEFAULT_MINECRAFT_VERSION) -> Path:
    """パッケージ同梱の視覚属性数値統計 JSON のパスを返す（別バージョンへ流用しない）。"""
    normalized = version.replace(".", "_")
    return _PACKAGE_DATA_DIR / f"visual_attributes_{normalized}.json"


def encode_visual_attributes_table_compact(table: Mapping[str, Any]) -> dict[str, Any]:
    """視覚属性数値統計テーブルを ``compact_v1`` 配列エンコーディングへ変換する。

    トップレベルメタ（``schemaVersion`` / ``minecraftVersion`` / ``blockCount`` /
    ``measuredCount`` / ``estimatedCount``）を維持しつつ、各ブロックの 10 属性を固定長配列へ、
    面差分を持つ多面ブロックのみ ``faceAttributes`` マップへ圧縮格納する。
    """
    themes = list(THEME_NAMES)
    dir_kinds = list(DIRECTIONALITY_KINDS)
    sources = list(VISUAL_ATTRIBUTE_SOURCES)
    dir_idx = {k: i for i, k in enumerate(dir_kinds)}
    src_idx = {k: i for i, k in enumerate(sources)}

    compact_blocks: dict[str, list[Any]] = {}
    face_attrs_map: dict[str, dict[str, Any]] = {}
    blocks_raw = table.get("blocks", {})
    for bid in sorted(blocks_raw.keys()):
        attrs = blocks_raw[bid]
        d = attrs["directionality"]
        t_map = attrs["themeAffinity"]
        compact_blocks[str(bid)] = [
            round(float(attrs["processingLevel"]), 4),
            round(float(attrs["patternRegularity"]), 4),
            round(float(attrs["surfaceRoughness"]), 4),
            round(float(attrs["patternScale"]), 4),
            dir_idx[str(d["kind"])],
            round(float(d["strength"]), 4),
            round(float(attrs["visualComplexity"]), 4),
            round(float(attrs["metallicGloss"]), 4),
            round(float(attrs["borderProminence"]), 4),
            src_idx[str(attrs["visualAttributeSource"])],
            [round(float(t_map.get(t, 0.0)), 4) for t in themes],
        ]
        fa = attrs.get("faceAttributes")
        if isinstance(fa, Mapping) and fa:
            face_attrs_map[str(bid)] = {str(fk): list(fv) if isinstance(fv, Sequence) and not isinstance(fv, (str, bytes)) else dict(fv) for fk, fv in fa.items()}

    out: dict[str, Any] = {
        "schemaVersion": str(table.get("schemaVersion", VISUAL_ATTRIBUTES_SCHEMA_VERSION)),
        "minecraftVersion": str(table.get("minecraftVersion", DEFAULT_MINECRAFT_VERSION)),
        "encoding": VISUAL_ATTRIBUTES_COMPACT_ENCODING,
        "blockCount": int(table.get("blockCount", len(compact_blocks))),
        "measuredCount": int(table.get("measuredCount", 0)),
        "estimatedCount": int(table.get("estimatedCount", 0)),
        "themes": themes,
        "directionalityKinds": dir_kinds,
        "sources": sources,
        "blocks": compact_blocks,
    }
    if face_attrs_map:
        out["faceAttributes"] = face_attrs_map
    return out


def _freeze_mapping_deep(value: Any) -> Any:
    """共有キャッシュ格納用にネストした Mapping/Sequence を再帰的に不変化する。"""
    if isinstance(value, Mapping):
        return MappingProxyType({str(k): _freeze_mapping_deep(v) for k, v in value.items()})
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return tuple(_freeze_mapping_deep(v) for v in value)
    return value


def _freeze_face_attr_map(f_map: Mapping[str, Any]) -> Mapping[str, Any]:
    return MappingProxyType(
        {str(fk): _freeze_mapping_deep(fv) for fk, fv in f_map.items()}
    )


def _decode_visual_attributes_payload(
    raw: Mapping[str, Any],
    fallback_version: str,
) -> tuple[str, dict[str, Mapping[str, Any]], dict[str, Mapping[str, Any]]]:
    """旧辞書形式および ``compact_v1`` 形式の双方を透過デコードする。"""
    mc_ver = str(raw.get("minecraftVersion", fallback_version))
    blocks_raw = raw.get("blocks", {})
    if not isinstance(blocks_raw, Mapping):
        return mc_ver, {}, {}

    encoding = raw.get("encoding")
    frozen_blocks: dict[str, Mapping[str, Any]] = {}
    frozen_faces: dict[str, Mapping[str, Any]] = {}

    if encoding == VISUAL_ATTRIBUTES_COMPACT_ENCODING:
        themes = tuple(str(t) for t in raw.get("themes", THEME_NAMES))
        dir_kinds = tuple(str(k) for k in raw.get("directionalityKinds", DIRECTIONALITY_KINDS))
        sources = tuple(str(s) for s in raw.get("sources", VISUAL_ATTRIBUTE_SOURCES))
        for bid, row in blocks_raw.items():
            if not isinstance(row, Sequence) or isinstance(row, (str, bytes)) or len(row) < 11:
                continue
            dir_k = dir_kinds[int(row[4])] if isinstance(row[4], int) else str(row[4])
            src = sources[int(row[9])] if isinstance(row[9], int) else str(row[9])
            t_vals = row[10]
            theme_dict = {
                t: float(t_vals[i]) if i < len(t_vals) else 0.0
                for i, t in enumerate(themes)
            }
            frozen_blocks[str(bid)] = MappingProxyType(
                {
                    "processingLevel": float(row[0]),
                    "patternRegularity": float(row[1]),
                    "surfaceRoughness": float(row[2]),
                    "patternScale": float(row[3]),
                    "directionality": MappingProxyType({"kind": dir_k, "strength": float(row[5])}),
                    "visualComplexity": float(row[6]),
                    "metallicGloss": float(row[7]),
                    "borderProminence": float(row[8]),
                    "themeAffinity": MappingProxyType(theme_dict),
                    "visualAttributeSource": src,
                }
            )
        raw_fa = raw.get("faceAttributes", {})
        if isinstance(raw_fa, Mapping):
            for bid, f_map in raw_fa.items():
                if isinstance(f_map, Mapping) and f_map:
                    frozen_faces[str(bid)] = _freeze_face_attr_map(f_map)
        return mc_ver, frozen_blocks, frozen_faces

    # 旧形式（ブロックごとに属性辞書を保持）
    for bid, attrs in blocks_raw.items():
        if not isinstance(attrs, Mapping):
            continue
        clean = {str(k): _freeze_mapping_deep(v) for k, v in attrs.items() if k != "faceAttributes"}
        frozen_blocks[str(bid)] = MappingProxyType(clean)
        fa = attrs.get("faceAttributes")
        if isinstance(fa, Mapping) and fa:
            frozen_faces[str(bid)] = _freeze_face_attr_map(fa)
    return mc_ver, frozen_blocks, frozen_faces


@cache
def _load_bundled_visual_attributes_bundle(
    version: str = DEFAULT_MINECRAFT_VERSION,
) -> tuple[str, Mapping[str, Mapping[str, Any]], Mapping[str, Mapping[str, Any]]]:
    normalized = version.replace(".", "_")
    filename = f"visual_attributes_{normalized}.json"
    resource = importlib.resources.files("worldforge.blockdata").joinpath("data", filename)
    if not resource.is_file():
        return version, MappingProxyType({}), MappingProxyType({})
    raw = json.loads(resource.read_text(encoding="utf-8"))
    mc_ver, frozen_blocks, frozen_faces = _decode_visual_attributes_payload(raw, version)
    return mc_ver, MappingProxyType(frozen_blocks), MappingProxyType(frozen_faces)


def load_bundled_visual_attributes(
    version: str = DEFAULT_MINECRAFT_VERSION,
) -> tuple[str, Mapping[str, Mapping[str, Any]]]:
    """パッケージ同梱の視覚属性数値統計 JSON を ``importlib.resources`` 経由で読み込む。

    旧辞書形式・``compact_v1`` 配列エンコーディングの双方を透過デコードし、
    従来と同一キー辞書を返す。指定バージョンに一致する JSON が存在しない場合は
    別バージョンを流用せず空のマップを返す。
    """
    mc_ver, frozen_blocks, _ = _load_bundled_visual_attributes_bundle(version)
    return mc_ver, frozen_blocks


def load_bundled_face_visual_attributes(
    version: str = DEFAULT_MINECRAFT_VERSION,
) -> tuple[str, Mapping[str, Mapping[str, Any]]]:
    """パッケージ同梱の面単位視覚属性差分マップ（多面ブロックのみ）を読み込む。"""
    mc_ver, _, frozen_faces = _load_bundled_visual_attributes_bundle(version)
    return mc_ver, frozen_faces
