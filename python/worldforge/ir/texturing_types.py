"""テクスチャリング・スケール適応パレット解決用の共通型定義（リーフモジュール）。

循環依存を避けるため標準ライブラリのみに依存する。
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

__all__ = [
    "CAUSAL_GRADIENT_KINDS",
    "GRADIENT_DIRECTION_KINDS",
    "AttributeTolerance",
    "GradientDirectionKind",
    "GradientDirectionSpec",
    "MaterialFreedomProfile",
    "SurfaceScaleContext",
    "TexturingParams",
]

GradientDirectionKind = Literal[
    "vertical",
    "horizontal",
    "radial",
    "vector",
    "ground_distance",
    "water_distance",
    "opening_distance",
    "pillar_distance",
    "boundary_distance",
]

GRADIENT_DIRECTION_KINDS: tuple[GradientDirectionKind, ...] = (
    "vertical",
    "horizontal",
    "radial",
    "vector",
    "ground_distance",
    "water_distance",
    "opening_distance",
    "pillar_distance",
    "boundary_distance",
)

CAUSAL_GRADIENT_KINDS: frozenset[GradientDirectionKind] = frozenset(
    {
        "ground_distance",
        "water_distance",
        "opening_distance",
        "pillar_distance",
        "boundary_distance",
    }
)


def _get_field(data: Mapping[str, Any], snake: str, camel: str, default: Any = None) -> Any:
    if snake in data:
        return data[snake]
    if camel in data:
        return data[camel]
    return default


def _parse_vec3_tuple(
    raw: Any,
    field_name: str,
    *,
    allow_none: bool = True,
) -> tuple[float, float, float] | None:
    if raw is None:
        if allow_none:
            return None
        raise ValueError(f"{field_name} に None は指定できません")
    if not isinstance(raw, (list, tuple)) or len(raw) != 3:
        raise ValueError(f"{field_name} は長さ 3 の数値列である必要があります: {raw!r}")
    if any(isinstance(v, bool) for v in raw):
        raise ValueError(f"{field_name} に bool は指定できません: {raw!r}")
    vals = (float(raw[0]), float(raw[1]), float(raw[2]))
    if not all(math.isfinite(v) for v in vals):
        raise ValueError(f"{field_name} は有限値である必要があります: {raw!r}")
    return vals


@dataclass(frozen=True, slots=True)
class SurfaceScaleContext:
    """対象面の物理寸法と視認距離から実効スケールを算出するための文脈情報。"""

    short_side: float
    long_side: float
    viewing_distance: float = 16.0

    def __post_init__(self) -> None:
        if not math.isfinite(self.short_side) or self.short_side <= 0.0:
            raise ValueError(f"short_side は正の有限値である必要があります: {self.short_side}")
        if not math.isfinite(self.long_side) or self.long_side <= 0.0:
            raise ValueError(f"long_side は正の有限値である必要があります: {self.long_side}")
        if not math.isfinite(self.viewing_distance) or self.viewing_distance <= 0.0:
            raise ValueError(
                f"viewing_distance は正の有限値である必要があります: {self.viewing_distance}"
            )

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> SurfaceScaleContext:
        short_side = _get_field(data, "short_side", "shortSide")
        long_side = _get_field(data, "long_side", "longSide")
        if short_side is None or long_side is None:
            raise ValueError("SurfaceScaleContext には short_side と long_side が必要です")
        viewing_distance = _get_field(data, "viewing_distance", "viewingDistance", 16.0)
        return cls(
            short_side=float(short_side),
            long_side=float(long_side),
            viewing_distance=float(viewing_distance),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "shortSide": float(self.short_side),
            "longSide": float(self.long_side),
            "viewingDistance": float(self.viewing_distance),
        }


@dataclass(frozen=True, slots=True)
class AttributeTolerance:
    """混合適性評価の属性許容差（加工度ハード上限は持たない）。"""

    scalar: float
    max_lightness_diff: float
    max_chroma_diff: float
    min_mixing_score: float

    def __post_init__(self) -> None:
        if not math.isfinite(self.scalar) or not (0.0 <= self.scalar <= 1.0):
            raise ValueError(f"scalar は 0..1 である必要があります: {self.scalar}")
        if not math.isfinite(self.max_lightness_diff) or self.max_lightness_diff <= 0.0:
            raise ValueError(
                f"max_lightness_diff は正の有限値である必要があります: {self.max_lightness_diff}"
            )
        if not math.isfinite(self.max_chroma_diff) or self.max_chroma_diff <= 0.0:
            raise ValueError(
                f"max_chroma_diff は正の有限値である必要があります: {self.max_chroma_diff}"
            )
        if not math.isfinite(self.min_mixing_score) or not (0.0 <= self.min_mixing_score <= 1.0):
            raise ValueError(
                f"min_mixing_score は 0..1 である必要があります: {self.min_mixing_score}"
            )

    @classmethod
    def from_scalar(cls, scalar: float) -> AttributeTolerance:
        """スカラー許容度 τ ∈ [0, 1] から連続閾値を導出する。"""
        tau = float(scalar)
        if not math.isfinite(tau) or not (0.0 <= tau <= 1.0):
            raise ValueError(f"attribute_tolerance スカラーは 0..1 である必要があります: {scalar}")
        return cls(
            scalar=round(tau, 6),
            max_lightness_diff=round(0.10 + 0.12 * tau, 6),
            max_chroma_diff=round(0.020 + 0.022 * tau, 6),
            min_mixing_score=round(0.78 - 0.38 * tau, 6),
        )

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> AttributeTolerance:
        scalar = float(data["scalar"])
        max_l = _get_field(data, "max_lightness_diff", "maxLightnessDiff")
        max_c = _get_field(data, "max_chroma_diff", "maxChromaDiff")
        min_s = _get_field(data, "min_mixing_score", "minMixingScore")
        if max_l is None and max_c is None and min_s is None:
            return cls.from_scalar(scalar)
        base = cls.from_scalar(scalar)
        return cls(
            scalar=base.scalar,
            max_lightness_diff=float(max_l) if max_l is not None else base.max_lightness_diff,
            max_chroma_diff=float(max_c) if max_c is not None else base.max_chroma_diff,
            min_mixing_score=float(min_s) if min_s is not None else base.min_mixing_score,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "scalar": float(self.scalar),
            "maxLightnessDiff": float(self.max_lightness_diff),
            "maxChromaDiff": float(self.max_chroma_diff),
            "minMixingScore": float(self.min_mixing_score),
        }


@dataclass(frozen=True, slots=True)
class MaterialFreedomProfile:
    """材質系統ごとの混色自由度と最大素材種数上限。"""

    family: str
    freedom: float
    max_diversity: int

    def __post_init__(self) -> None:
        if not self.family:
            raise ValueError("family は空でない文字列である必要があります")
        if not math.isfinite(self.freedom) or not (0.0 <= self.freedom <= 1.0):
            raise ValueError(f"freedom は 0..1 である必要があります: {self.freedom}")
        if self.max_diversity < 1:
            raise ValueError(f"max_diversity は 1 以上である必要があります: {self.max_diversity}")


@dataclass(frozen=True, slots=True)
class GradientDirectionSpec:
    """グラデーション方向および距離場ソース仕様。"""

    kind: GradientDirectionKind = "vertical"
    invert: bool = False
    vector: tuple[float, float, float] | None = None
    center: tuple[float, float, float] | None = None

    def __post_init__(self) -> None:
        if self.kind not in GRADIENT_DIRECTION_KINDS:
            raise ValueError(
                f"未対応の gradient_direction.kind です: {self.kind!r} "
                f"(利用可能: {GRADIENT_DIRECTION_KINDS})"
            )
        if self.vector is not None:
            if len(self.vector) != 3 or not all(math.isfinite(v) for v in self.vector):
                raise ValueError(f"vector は有限の 3 要素タプルである必要があります: {self.vector!r}")
            if self.vector == (0.0, 0.0, 0.0):
                raise ValueError("vector にゼロベクトルは指定できません")
        if self.center is not None and (
            len(self.center) != 3 or not all(math.isfinite(v) for v in self.center)
        ):
            raise ValueError(f"center は有限の 3 要素タプルである必要があります: {self.center!r}")

    @classmethod
    def from_dict(
        cls,
        data: str | list[float] | tuple[float, float, float] | Mapping[str, Any] | GradientDirectionSpec,
    ) -> GradientDirectionSpec:
        if isinstance(data, GradientDirectionSpec):
            return data
        if isinstance(data, str):
            return cls(kind=data)  # type: ignore[arg-type]
        if isinstance(data, (list, tuple)):
            vec = _parse_vec3_tuple(data, "gradient_direction")
            return cls(kind="vector", vector=vec)
        kind = str(data.get("kind", "vertical"))
        invert = bool(data.get("invert", False))
        vector = _parse_vec3_tuple(data.get("vector"), "gradient_direction.vector")
        center = _parse_vec3_tuple(data.get("center"), "gradient_direction.center")
        return cls(
            kind=kind,  # type: ignore[arg-type]
            invert=invert,
            vector=vector,
            center=center,
        )

    def to_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {
            "kind": self.kind,
            "invert": self.invert,
        }
        if self.vector is not None:
            result["vector"] = list(self.vector)
        if self.center is not None:
            result["center"] = list(self.center)
        return result


_UNSET: Any = object()


@dataclass(frozen=True, slots=True, init=False)
class TexturingParams:
    """テクスチャリング パラメータ仕様（3D Blue Noise マイクロパッチ＋異方性スケール対応）。"""

    mix_intensity: float | None = None
    cluster_strength: float = 0.30
    cluster_size: float = 4.0
    gradient_strength: float = 0.0
    gradient_length: float = 6.0
    gradient_direction: GradientDirectionSpec = field(default_factory=GradientDirectionSpec)
    gradient_wave_strength: float = 0.0
    gradient_wave_length: float = 8.0
    material_diversity: int | None = None
    attribute_tolerance: float | AttributeTolerance | None = None
    confine_to_gradient: bool = False
    anisotropy: tuple[float, float, float] = (1.0, 1.0, 1.0)
    cluster_strength_explicit: bool = field(default=False, repr=False, compare=False)
    _auto_cluster_strength: float | None = field(default=None, repr=False, compare=False)

    def __init__(
        self,
        mix_intensity: float | None = None,
        cluster_strength: float = _UNSET,  # type: ignore[assignment]
        cluster_size: float = 4.0,
        gradient_strength: float = 0.0,
        gradient_length: float = 6.0,
        gradient_direction: GradientDirectionSpec = _UNSET,  # type: ignore[assignment]
        gradient_wave_strength: float = 0.0,
        gradient_wave_length: float = 8.0,
        material_diversity: int | None = None,
        attribute_tolerance: float | AttributeTolerance | None = None,
        confine_to_gradient: bool = False,
        anisotropy: tuple[float, float, float] = (1.0, 1.0, 1.0),
        cluster_strength_explicit: bool = _UNSET,  # type: ignore[assignment]
        _auto_cluster_strength: float | None = _UNSET,  # type: ignore[assignment]
    ) -> None:
        raw_auto_cs: float | None = (
            None if _auto_cluster_strength is _UNSET else _auto_cluster_strength
        )
        if cluster_strength is _UNSET:
            eff_cs = 0.30
            eff_explicit = (
                False if cluster_strength_explicit is _UNSET else bool(cluster_strength_explicit)
            )
            eff_auto_cs = None
        else:
            eff_cs = float(cluster_strength)
            if cluster_strength_explicit is _UNSET:
                eff_explicit = True
                eff_auto_cs = None
            elif not cluster_strength_explicit:
                # dataclasses.replace で無関係なフィールドを変更した場合は未明示状態を維持し、
                # cluster_strength 自体が既定値（または自動クランプ値）から変更された場合のみ明示昇格する
                expected_unexplicit = 0.30 if raw_auto_cs is None else float(raw_auto_cs)
                if eff_cs != expected_unexplicit:
                    eff_explicit = True
                    eff_auto_cs = None
                else:
                    eff_explicit = False
                    eff_auto_cs = raw_auto_cs
            else:
                eff_explicit = True
                eff_auto_cs = None
        eff_gd = GradientDirectionSpec() if gradient_direction is _UNSET else gradient_direction
        parsed_aniso = _parse_vec3_tuple(anisotropy, "anisotropy", allow_none=False)
        assert parsed_aniso is not None
        object.__setattr__(self, "mix_intensity", mix_intensity)
        object.__setattr__(self, "cluster_strength", eff_cs)
        object.__setattr__(self, "cluster_size", cluster_size)
        object.__setattr__(self, "gradient_strength", gradient_strength)
        object.__setattr__(self, "gradient_length", gradient_length)
        object.__setattr__(self, "gradient_direction", eff_gd)
        object.__setattr__(self, "gradient_wave_strength", gradient_wave_strength)
        object.__setattr__(self, "gradient_wave_length", gradient_wave_length)
        object.__setattr__(self, "material_diversity", material_diversity)
        object.__setattr__(self, "attribute_tolerance", attribute_tolerance)
        object.__setattr__(self, "confine_to_gradient", confine_to_gradient)
        object.__setattr__(self, "anisotropy", parsed_aniso)
        object.__setattr__(self, "cluster_strength_explicit", eff_explicit)
        object.__setattr__(self, "_auto_cluster_strength", eff_auto_cs)
        self.__post_init__()

    def with_auto_cluster_strength(self, value: float) -> TexturingParams:
        """未明示フラグを維持したまま自動クランプ後の cluster_strength を適用した複製を返す。"""
        clamped = float(value)
        obj = object.__new__(TexturingParams)
        object.__setattr__(obj, "mix_intensity", self.mix_intensity)
        object.__setattr__(obj, "cluster_strength", clamped)
        object.__setattr__(obj, "cluster_size", self.cluster_size)
        object.__setattr__(obj, "gradient_strength", self.gradient_strength)
        object.__setattr__(obj, "gradient_length", self.gradient_length)
        object.__setattr__(obj, "gradient_direction", self.gradient_direction)
        object.__setattr__(obj, "gradient_wave_strength", self.gradient_wave_strength)
        object.__setattr__(obj, "gradient_wave_length", self.gradient_wave_length)
        object.__setattr__(obj, "material_diversity", self.material_diversity)
        object.__setattr__(obj, "attribute_tolerance", self.attribute_tolerance)
        object.__setattr__(obj, "confine_to_gradient", self.confine_to_gradient)
        object.__setattr__(obj, "anisotropy", self.anisotropy)
        object.__setattr__(obj, "cluster_strength_explicit", False)
        object.__setattr__(obj, "_auto_cluster_strength", clamped)
        obj.__post_init__()
        return obj

    def __post_init__(self) -> None:
        if self.mix_intensity is not None and (
            not math.isfinite(self.mix_intensity) or not (0.0 <= self.mix_intensity <= 1.0)
        ):
            raise ValueError(f"mix_intensity は 0..1 である必要があります: {self.mix_intensity}")
        if not math.isfinite(self.cluster_strength) or not (0.0 <= self.cluster_strength <= 1.0):
            raise ValueError(
                f"cluster_strength は 0..1 である必要があります: {self.cluster_strength}"
            )
        if not math.isfinite(self.cluster_size) or self.cluster_size <= 0.0:
            raise ValueError(f"cluster_size は正の有限値である必要があります: {self.cluster_size}")
        if not math.isfinite(self.gradient_strength) or not (0.0 <= self.gradient_strength <= 1.0):
            raise ValueError(
                f"gradient_strength は 0..1 である必要があります: {self.gradient_strength}"
            )
        if not math.isfinite(self.gradient_length) or self.gradient_length <= 0.0:
            raise ValueError(
                f"gradient_length は正の有限値である必要があります: {self.gradient_length}"
            )
        if not math.isfinite(self.gradient_wave_strength) or not (
            0.0 <= self.gradient_wave_strength <= 1.0
        ):
            raise ValueError(
                f"gradient_wave_strength は 0..1 である必要があります: {self.gradient_wave_strength}"
            )
        if not math.isfinite(self.gradient_wave_length) or self.gradient_wave_length <= 0.0:
            raise ValueError(
                f"gradient_wave_length は正の有限値である必要があります: {self.gradient_wave_length}"
            )
        if self.material_diversity is not None and self.material_diversity < 1:
            raise ValueError(
                f"material_diversity は 1 以上である必要があります: {self.material_diversity}"
            )
        if isinstance(self.attribute_tolerance, (int, float)):
            tau = float(self.attribute_tolerance)
            if not math.isfinite(tau) or not (0.0 <= tau <= 1.0):
                raise ValueError(
                    f"attribute_tolerance は 0..1 である必要があります: {self.attribute_tolerance}"
                )
        if len(self.anisotropy) != 3 or not all(
            math.isfinite(v) and v > 0.0 for v in self.anisotropy
        ):
            raise ValueError(
                f"anisotropy は全成分が正の有限値である 3 要素タプルである必要があります: {self.anisotropy!r}"
            )

    def resolved_tolerance(self) -> AttributeTolerance | None:
        """設定された attribute_tolerance を ``AttributeTolerance`` へ正規化する。"""
        if self.attribute_tolerance is None:
            return None
        if isinstance(self.attribute_tolerance, AttributeTolerance):
            return self.attribute_tolerance
        return AttributeTolerance.from_scalar(float(self.attribute_tolerance))

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> TexturingParams:
        raw_mix = _get_field(data, "mix_intensity", "mixIntensity")
        has_cs = "cluster_strength" in data or "clusterStrength" in data
        raw_cs = _get_field(data, "cluster_strength", "clusterStrength", 0.30)
        raw_cz = _get_field(data, "cluster_size", "clusterSize", 4.0)
        raw_gs = _get_field(data, "gradient_strength", "gradientStrength", 0.0)
        raw_gl = _get_field(data, "gradient_length", "gradientLength", 6.0)
        raw_gd = _get_field(data, "gradient_direction", "gradientDirection")
        raw_gws = _get_field(data, "gradient_wave_strength", "gradientWaveStrength", 0.0)
        raw_gwl = _get_field(data, "gradient_wave_length", "gradientWaveLength", 8.0)
        raw_div = _get_field(data, "material_diversity", "materialDiversity")
        raw_tol = _get_field(data, "attribute_tolerance", "attributeTolerance")
        raw_confine = _get_field(data, "confine_to_gradient", "confineToGradient", False)
        aniso_arg: Any = data["anisotropy"] if "anisotropy" in data else (1.0, 1.0, 1.0)

        tol: float | AttributeTolerance | None = None
        if isinstance(raw_tol, AttributeTolerance):
            tol = raw_tol
        elif isinstance(raw_tol, Mapping):
            tol = AttributeTolerance.from_dict(raw_tol)
        elif raw_tol is not None:
            tol = float(raw_tol)

        return cls(
            mix_intensity=float(raw_mix) if raw_mix is not None else None,
            cluster_strength=float(raw_cs),
            cluster_size=float(raw_cz),
            gradient_strength=float(raw_gs),
            gradient_length=float(raw_gl),
            gradient_direction=(
                GradientDirectionSpec.from_dict(raw_gd)
                if raw_gd is not None
                else GradientDirectionSpec()
            ),
            gradient_wave_strength=float(raw_gws),
            gradient_wave_length=float(raw_gwl),
            material_diversity=int(raw_div) if raw_div is not None else None,
            attribute_tolerance=tol,
            confine_to_gradient=bool(raw_confine),
            anisotropy=aniso_arg,
            cluster_strength_explicit=has_cs,
        )

    def to_dict(self) -> dict[str, Any]:
        """JSON Schema（``additionalProperties: false``）準拠の辞書へ変換する。

        未明示の既定値（``0.30``）では ``clusterStrength`` を省略し、
        明示指定値または自動クランプ値（``!= 0.30``）では値を保持するため出力する。
        """
        result: dict[str, Any] = {
            "clusterSize": float(self.cluster_size),
            "gradientStrength": float(self.gradient_strength),
            "gradientLength": float(self.gradient_length),
            "gradientDirection": self.gradient_direction.to_dict(),
            "gradientWaveStrength": float(self.gradient_wave_strength),
            "gradientWaveLength": float(self.gradient_wave_length),
            "confineToGradient": bool(self.confine_to_gradient),
        }
        if self.cluster_strength_explicit or self.cluster_strength != 0.30:
            result["clusterStrength"] = float(self.cluster_strength)
        if self.anisotropy != (1.0, 1.0, 1.0):
            result["anisotropy"] = [
                float(self.anisotropy[0]),
                float(self.anisotropy[1]),
                float(self.anisotropy[2]),
            ]
        if self.mix_intensity is not None:
            result["mixIntensity"] = float(self.mix_intensity)
        if self.material_diversity is not None:
            result["materialDiversity"] = int(self.material_diversity)
        if self.attribute_tolerance is not None:
            if isinstance(self.attribute_tolerance, AttributeTolerance):
                result["attributeTolerance"] = self.attribute_tolerance.to_dict()
            else:
                result["attributeTolerance"] = float(self.attribute_tolerance)
        return result
