"""周期 16^3 Void-and-Cluster 3D Blue Noise ランク場＋マイクロ平滑化＋異方性空間潜在場。

- wheel 同梱・ディスク I/O ゼロ・scipy 非依存（純 NumPy ＋標準ライブラリ）。
- ``BLUE_NOISE_3D_RANK_16``（形状 ``(16, 16, 16)``, ``dtype=np.uint16``, 8,192 bytes = 8 KiB）を
  モジュール内定数として保持し、``generate_void_and_cluster_3d_ranks()`` による決定論的再生成と
  ビット完全一致する。
- 異方性スケーリング ``anisotropy=(a_x, a_y, a_z)``、シード別ハッシュ直交対称変換＋長波長低歪み
  共変位相ワープ（``λ_w=32.0, A_w=2.2``）、トーラス上マイクロ平滑化（``σ_micro=0.72``）＋
  厳密分散補償三線形補間、および 2 オクターブ低周波 fBm との連続補間を ``halo=0`` の純粋座標関数で提供する。
"""

from __future__ import annotations

import base64
import math
import zlib

import numpy as np

from worldforge.ir.terrain import fbm_3d, gradient_noise_3d

__all__ = [
    "BLUE_NOISE_3D_RANK_16",
    "BLUE_NOISE_3D_SEED",
    "BLUE_NOISE_3D_SIGMA",
    "BLUE_NOISE_3D_SIZE",
    "MICRO_SMOOTH_SIGMA",
    "WARP_AMPLITUDE",
    "WARP_WAVELENGTH",
    "generate_void_and_cluster_3d_ranks",
    "sample_blue_noise_spatial_gaussian",
]

BLUE_NOISE_3D_SIZE: int = 16
BLUE_NOISE_3D_SIGMA: float = 1.9
BLUE_NOISE_3D_SEED: int = 0x5746_424E
MICRO_SMOOTH_SIGMA: float = 0.72
WARP_WAVELENGTH: float = 32.0
WARP_AMPLITUDE: float = 2.2
_FBM_3D_SIGMA: float = 0.245

_AXIS_PERMUTATIONS: tuple[tuple[int, int, int], ...] = (
    (0, 1, 2),
    (0, 2, 1),
    (1, 0, 2),
    (1, 2, 0),
    (2, 0, 1),
    (2, 1, 0),
)


def generate_void_and_cluster_3d_ranks(
    size: int = BLUE_NOISE_3D_SIZE,
    sigma: float = BLUE_NOISE_3D_SIGMA,
    seed: int = BLUE_NOISE_3D_SEED,
) -> np.ndarray:
    """純 NumPy による決定論的 3D Void-and-Cluster 全単射ランク表（``0..size^3-1``）を生成する。

    Args:
        size: 周期サイズ ``M``（既定 ``16``、``size >= 2``）。
        sigma: トーラス周期ガウスフィルタ標準偏差（既定 ``1.9``、``> 0``）。
        seed: 初期二値パターン生成シード（既定 ``0x5746_424E``）。

    Returns:
        形状 ``(size, size, size)``, ``dtype=np.uint16``（``size^3 <= 65536`` 時）の全単射ランク配列。
    """
    if size < 2:
        raise ValueError(f"size は 2 以上である必要があります: {size}")
    if not math.isfinite(sigma) or sigma <= 0.0:
        raise ValueError(f"sigma は正の有限値である必要があります: {sigma}")

    n = size * size * size
    coords = np.arange(size, dtype=np.float64)
    d = np.minimum(coords, size - coords)
    k1d = np.exp(-(d * d) / (2.0 * sigma * sigma))
    kernel = k1d[:, None, None] * k1d[None, :, None] * k1d[None, None, :]
    k_tiled = np.tile(kernel, (2, 2, 2))
    k_total = float(kernel.sum())
    plane_n = size * size

    def _k_at(idx: int) -> np.ndarray:
        z = idx // plane_n
        rem = idx - z * plane_n
        y = rem // size
        x = rem - y * size
        return k_tiled[
            size - z : 2 * size - z,
            size - y : 2 * size - y,
            size - x : 2 * size - x,
        ].ravel()

    rng = np.random.Generator(np.random.PCG64(int(seed) & 0xFFFFFFFFFFFFFFFF))
    m_init = max(1, n // 10)
    pattern = np.zeros(n, dtype=bool)
    init_indices = rng.choice(n, size=m_init, replace=False)
    pattern[init_indices] = True

    energy = np.zeros(n, dtype=np.float64)
    for idx in init_indices.tolist():
        energy += _k_at(idx)

    # Phase 0: 初期二値パターンのクラスタ・ボイド交換緩和
    for _ in range(4 * n):
        c_idx = int(np.argmax(np.where(pattern, energy, -np.inf)))
        pattern[c_idx] = False
        energy -= _k_at(c_idx)

        v_idx = int(np.argmin(np.where(pattern, np.inf, energy)))
        pattern[v_idx] = True
        energy += _k_at(v_idx)
        if v_idx == c_idx:
            break

    out_dtype = np.uint16 if n <= 65536 else np.uint32
    ranks = np.empty(n, dtype=out_dtype)

    # Phase 1: ランク m_init - 1 -> 0（最密クラスタ除去順）
    p1 = pattern.copy()
    e1 = energy.copy()
    for rank in range(m_init - 1, -1, -1):
        c_idx = int(np.argmax(np.where(p1, e1, -np.inf)))
        ranks[c_idx] = rank
        p1[c_idx] = False
        e1 -= _k_at(c_idx)

    # Phase 2: ランク m_init -> n // 2 - 1（最大ボイド挿入順）
    p2 = pattern.copy()
    e2 = energy.copy()
    half = n // 2
    for rank in range(m_init, half):
        v_idx = int(np.argmin(np.where(p2, np.inf, e2)))
        ranks[v_idx] = rank
        p2[v_idx] = True
        e2 += _k_at(v_idx)

    # Phase 3: ランク n // 2 -> n - 1（反転パターンの最密クラスタ除去順）
    p3 = ~p2
    e3 = k_total - e2
    for rank in range(half, n):
        c_idx = int(np.argmax(np.where(p3, e3, -np.inf)))
        ranks[c_idx] = rank
        p3[c_idx] = False
        e3 -= _k_at(c_idx)

    return ranks.reshape((size, size, size))


# wheel 同梱 16^3 uint16 ランク表（zlib + base64、ディスク I/O ゼロ）
_BLUE_NOISE_3D_RANK_16_B64: str = (
    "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"
)


def _decode_rank_table_16() -> np.ndarray:
    raw = zlib.decompress(base64.b64decode(_BLUE_NOISE_3D_RANK_16_B64))
    arr = np.frombuffer(raw, dtype="<u2").astype(np.uint16, copy=True).reshape((16, 16, 16))
    arr.setflags(write=False)
    return arr


BLUE_NOISE_3D_RANK_16: np.ndarray = _decode_rank_table_16()


def _norm_ppf_scalar(p: float) -> float:
    """標準正規分位点 ``sqrt(2) * erfinv(2p - 1)``（Acklam 近似 + 2 回 Newton 精密化、scipy 不要）。"""
    # Acklam rational approximation
    a = (
        -3.969683028665376e01,
        2.209460984245205e02,
        -2.759285104469687e02,
        1.383577518672690e02,
        -3.066479806614716e01,
        2.506628277459239e00,
    )
    b = (
        -5.447609879822406e01,
        1.615858368580409e02,
        -1.556989798598866e02,
        6.680131188771972e01,
        -1.328068155288572e01,
    )
    c = (
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e00,
        -2.549732539343734e00,
        4.374664141464968e00,
        2.938163982698783e00,
    )
    d = (
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e00,
        3.754408661907416e00,
    )
    p_low = 0.02425
    p_high = 1.0 - p_low
    if p < p_low:
        q = math.sqrt(-2.0 * math.log(p))
        z = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )
    elif p <= p_high:
        q = p - 0.5
        r = q * q
        z = (
            (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5])
            * q
            / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)
        )
    else:
        q = math.sqrt(-2.0 * math.log(1.0 - p))
        z = -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )

    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    inv_sqrt2pi = 1.0 / math.sqrt(2.0 * math.pi)
    for _ in range(2):
        cdf = 0.5 * math.erfc(-z * inv_sqrt2)
        pdf = inv_sqrt2pi * math.exp(-0.5 * z * z)
        z -= (cdf - p) / pdf
    return z


def _torus_separable_gaussian(arr: np.ndarray, sigma: float) -> np.ndarray:
    """周期 ``M^3`` トーラス上の 3 軸分離ガウス畳み込み。"""
    m = arr.shape[0]
    coords = np.arange(m, dtype=np.float64)
    d = np.minimum(coords, m - coords)
    k1 = np.exp(-(d * d) / (2.0 * sigma * sigma))
    k1 /= k1.sum()
    active = [(shift, float(k1[shift])) for shift in range(m) if k1[shift] > 1e-12]

    out = arr
    for axis in (0, 1, 2):
        acc = np.zeros_like(out)
        for shift, w in active:
            acc += w * np.roll(out, shift, axis=axis)
        out = acc
    return out


def _torus_directional_correlations(
    table: np.ndarray,
) -> tuple[float, float, float, float, float, float, float]:
    """標準化済み ``16^3`` トーラス場の方向別隣接相関 ``(r1_0, r1_1, r1_2, r2_01, r2_02, r2_12, r3)`` を返す。"""
    var = float(np.mean(table * table))
    inv_var = 1.0 / var if var > 1e-12 else 1.0
    r1_0 = float(np.mean(table * np.roll(table, 1, axis=0))) * inv_var
    r1_1 = float(np.mean(table * np.roll(table, 1, axis=1))) * inv_var
    r1_2 = float(np.mean(table * np.roll(table, 1, axis=2))) * inv_var
    r2_01 = (
        0.5
        * (
            float(np.mean(table * np.roll(np.roll(table, 1, axis=0), 1, axis=1)))
            + float(np.mean(table * np.roll(np.roll(table, 1, axis=0), -1, axis=1)))
        )
        * inv_var
    )
    r2_02 = (
        0.5
        * (
            float(np.mean(table * np.roll(np.roll(table, 1, axis=0), 1, axis=2)))
            + float(np.mean(table * np.roll(np.roll(table, 1, axis=0), -1, axis=2)))
        )
        * inv_var
    )
    r2_12 = (
        0.5
        * (
            float(np.mean(table * np.roll(np.roll(table, 1, axis=1), 1, axis=2)))
            + float(np.mean(table * np.roll(np.roll(table, 1, axis=1), -1, axis=2)))
        )
        * inv_var
    )
    r3 = (
        float(
            np.mean(
                [
                    np.mean(
                        table
                        * np.roll(np.roll(np.roll(table, 1, axis=0), s1, axis=1), s2, axis=2)
                    )
                    for s1 in (1, -1)
                    for s2 in (1, -1)
                ]
            )
        )
        * inv_var
    )
    return r1_0, r1_1, r1_2, r2_01, r2_02, r2_12, r3


def _torus_neighbor_correlations(table: np.ndarray) -> tuple[float, float, float]:
    """標準化済み ``16^3`` トーラス場の距離 ``1, sqrt(2), sqrt(3)`` 平均隣接相関 ``(ρ_1, ρ_2, ρ_3)`` を返す。"""
    r1_0, r1_1, r1_2, r2_01, r2_02, r2_12, r3 = _torus_directional_correlations(table)
    return (r1_0 + r1_1 + r1_2) / 3.0, (r2_01 + r2_02 + r2_12) / 3.0, r3


def _build_base_gaussian_tables() -> tuple[np.ndarray, np.ndarray, float]:
    n = BLUE_NOISE_3D_RANK_16.size
    lut = np.fromiter(
        (_norm_ppf_scalar((r + 0.5) / float(n)) for r in range(n)),
        dtype=np.float64,
        count=n,
    )
    z0 = lut[BLUE_NOISE_3D_RANK_16]
    z0 = (z0 - float(z0.mean())) / float(z0.std())
    z0.setflags(write=False)

    z_micro = _torus_separable_gaussian(z0, MICRO_SMOOTH_SIGMA)
    z_micro = (z_micro - float(z_micro.mean())) / float(z_micro.std())
    z_micro.setflags(write=False)

    rho_01 = float(np.mean(z0 * z_micro))
    return z0, z_micro, rho_01


_Z0_TABLE, _Z_MICRO_TABLE, _RHO_01 = _build_base_gaussian_tables()
_BLENDED_TABLE_CACHE: dict[
    float, tuple[np.ndarray, float, float, float, float, float, float, float]
] = {}


def _get_blended_table(
    alpha: float,
) -> tuple[np.ndarray, float, float, float, float, float, float, float]:
    key = float(alpha)
    cached = _BLENDED_TABLE_CACHE.get(key)
    if cached is not None:
        return cached
    a = key
    one_minus_a = 1.0 - a
    denom = math.sqrt(
        one_minus_a * one_minus_a + a * a + 2.0 * a * one_minus_a * _RHO_01
    )
    z_tbl = (one_minus_a * _Z0_TABLE + a * _Z_MICRO_TABLE) / denom
    z_tbl.setflags(write=False)
    r1_0, r1_1, r1_2, r2_01, r2_02, r2_12, r3 = _torus_directional_correlations(z_tbl)
    entry = (z_tbl, r1_0, r1_1, r1_2, r2_01, r2_02, r2_12, r3)
    if len(_BLENDED_TABLE_CACHE) < 128:
        _BLENDED_TABLE_CACHE[key] = entry
    return entry


def _splitmix64(x: int) -> int:
    z = (x + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return (z ^ (z >> 31)) & 0xFFFFFFFFFFFFFFFF


def _seed_symmetry_transform(
    seed: int,
) -> tuple[tuple[int, int, int], tuple[float, float, float], tuple[int, int, int]]:
    """シードから 16^3 トーラスの直交対称変換（軸置換・符号反転）と整数シフト ``δ ∈ {0..15}^3`` を決定する。"""
    h = _splitmix64(int(seed) ^ 0x5746_424E_9E3779B9)
    perm = _AXIS_PERMUTATIONS[h % 6]
    signs = (
        -1.0 if ((h >> 3) & 1) else 1.0,
        -1.0 if ((h >> 4) & 1) else 1.0,
        -1.0 if ((h >> 5) & 1) else 1.0,
    )
    shift = (
        int((h >> 8) & 15),
        int((h >> 12) & 15),
        int((h >> 16) & 15),
    )
    return perm, signs, shift


def sample_blue_noise_spatial_gaussian(
    wx: np.ndarray,
    wy: np.ndarray,
    wz: np.ndarray,
    *,
    cluster_strength: float,
    cluster_size: float,
    seed: int,
    anisotropy: tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> np.ndarray:
    """異方性 3D Blue Noise＋マイクロ平滑化＋低周波 fBm の標準正規空間潜在場 ``Z_spatial`` を評価する。

    - ``halo=0`` の純粋座標関数であり、``RegionTile`` 分割でも一括評価とビット完全一致する。
    - ``cluster_strength == 1.0`` のとき ``β(1.0) = 1.0`` となり ``Z_high`` 項は厳密に 0 となるため、
      ``cluster_size <= 1.0`` の定数同値場契約を維持する。
    """
    c = float(cluster_strength)
    length = float(cluster_size)
    ax, ay, az = float(anisotropy[0]), float(anisotropy[1]), float(anisotropy[2])
    if not (
        math.isfinite(ax)
        and ax > 0.0
        and math.isfinite(ay)
        and ay > 0.0
        and math.isfinite(az)
        and az > 0.0
    ):
        raise ValueError(f"anisotropy の各成分は正の有限値である必要があります: {anisotropy!r}")

    px = np.asarray(wx, dtype=np.float64) / ax
    py = np.asarray(wy, dtype=np.float64) / ay
    pz = np.asarray(wz, dtype=np.float64) / az
    px, py, pz = np.broadcast_arrays(px, py, pz)

    # c >= 1.0 かつ cluster_size <= 1.0 は anisotropy によらず厳密にゼロ定数場を返す
    if c >= 1.0 and length <= 1.0:
        return np.zeros(px.shape, dtype=np.float64)

    beta = max(0.0, (c - 0.15) / 0.85) ** 1.15

    z_high: np.ndarray | None = None
    if beta < 1.0:
        alpha = min(1.0, c / 0.30)
        z_tbl, r1_0, r1_1, r1_2, r2_01, r2_02, r2_12, r3 = _get_blended_table(alpha)

        # 長波長低歪み共変位相ワープ（λ_w = 32.0, A_w = 2.2）
        inv_lw = 1.0 / WARP_WAVELENGTH
        lx = (px * inv_lw).astype(np.float32)
        ly = (py * inv_lw).astype(np.float32)
        lz = (pz * inv_lw).astype(np.float32)
        s_int = int(seed)
        ux_w = px + WARP_AMPLITUDE * gradient_noise_3d(
            lx, ly, lz, s_int + 0x13579BDF
        ).astype(np.float64)
        uy_w = py + WARP_AMPLITUDE * gradient_noise_3d(
            lx, ly, lz, s_int + 0x2468ACE1
        ).astype(np.float64)
        uz_w = pz + WARP_AMPLITUDE * gradient_noise_3d(
            lx, ly, lz, s_int + 0x369CF258
        ).astype(np.float64)

        # シード別ハッシュ直交対称変換（軸置換・符号反転）＋整数シフト δ ∈ {0..15}^3
        perm, signs, shift = _seed_symmetry_transform(s_int)
        axes_w = (ux_w, uy_w, uz_w)
        u0 = signs[0] * axes_w[perm[0]] + float(shift[0])
        u1 = signs[1] * axes_w[perm[1]] + float(shift[1])
        u2 = signs[2] * axes_w[perm[2]] + float(shift[2])

        # トーラス三線形補間（16^3 周期）＋厳密分散補償
        i0 = np.floor(u0).astype(np.int64)
        f0 = u0 - i0
        i1 = np.floor(u1).astype(np.int64)
        f1 = u1 - i1
        i2 = np.floor(u2).astype(np.int64)
        f2 = u2 - i2

        i0_a = i0 & 15
        i0_b = (i0_a + 1) & 15
        i1_a = i1 & 15
        i1_b = (i1_a + 1) & 15
        i2_a = i2 & 15
        i2_b = (i2_a + 1) & 15

        w0_a = 1.0 - f0
        w0_b = f0
        w1_a = 1.0 - f1
        w1_b = f1
        w2_a = 1.0 - f2
        w2_b = f2

        z_tri = (
            z_tbl[i0_a, i1_a, i2_a] * (w0_a * w1_a * w2_a)
            + z_tbl[i0_a, i1_a, i2_b] * (w0_a * w1_a * w2_b)
            + z_tbl[i0_a, i1_b, i2_a] * (w0_a * w1_b * w2_a)
            + z_tbl[i0_a, i1_b, i2_b] * (w0_a * w1_b * w2_b)
            + z_tbl[i0_b, i1_a, i2_a] * (w0_b * w1_a * w2_a)
            + z_tbl[i0_b, i1_a, i2_b] * (w0_b * w1_a * w2_b)
            + z_tbl[i0_b, i1_b, i2_a] * (w0_b * w1_b * w2_a)
            + z_tbl[i0_b, i1_b, i2_b] * (w0_b * w1_b * w2_b)
        )

        s0 = w0_a * w0_a + w0_b * w0_b
        p0 = 2.0 * w0_a * w0_b
        s1 = w1_a * w1_a + w1_b * w1_b
        p1 = 2.0 * w1_a * w1_b
        s2 = w2_a * w2_a + w2_b * w2_b
        p2 = 2.0 * w2_a * w2_b

        v_tri = (
            s0 * s1 * s2
            + r1_0 * (p0 * s1 * s2)
            + r1_1 * (s0 * p1 * s2)
            + r1_2 * (s0 * s1 * p2)
            + r2_01 * (p0 * p1 * s2)
            + r2_02 * (p0 * s1 * p2)
            + r2_12 * (s0 * p1 * p2)
            + r3 * (p0 * p1 * p2)
        )
        z_high = z_tri / np.sqrt(np.maximum(1e-6, v_tri))

    z_low: np.ndarray | None = None
    if beta > 0.0:
        z_low = (
            fbm_3d(
                px.astype(np.float32),
                py.astype(np.float32),
                pz.astype(np.float32),
                seed=int(seed) + 0x51A7,
                octaves=2,
                wavelength=length,
            )
            / np.float32(_FBM_3D_SIGMA)
        ).astype(np.float64)

    if beta <= 0.0:
        assert z_high is not None
        return z_high
    if beta >= 1.0:
        assert z_low is not None
        return z_low
    assert z_high is not None and z_low is not None
    return ((1.0 - beta) * z_high + beta * z_low) / math.hypot(1.0 - beta, beta)
