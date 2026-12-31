"""建築・地形の装飾密度制御（統一スケール 0.00..1.00 × テーマ別内部適用基準）。

共通 5 点アンカー ``DECORATION_ANCHORS = (0.0, 0.2, 0.45, 0.8, 1.0)`` に基づく
区分線形補間、建築/地形プロファイル解決、ユニット単位の安全検証付き建築自動装飾、
および密度連動マテリアルシェーダ・風化（気密保証）を提供する。
"""

from __future__ import annotations

import copy
import math
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from worldforge.blockdata.geometry import contact_pixels
from worldforge.blockdata.index import BlockIndex, default_block_index
from worldforge.contracts.types import OPPOSITE_FACE, BlockPhysicalShape
from worldforge.ir.micro_ops import (
    ProfileElement,
    _is_full_opaque,
    _linked_states,
    _prepare_states,
    _write_cell,
    profile_sweep,
    relief_recess,
    surface_pattern,
)
from worldforge.ir.normalizer import CARDINAL_HOSTS, make_wall_frame
from worldforge.ir.orientation import find_six_sided_sibling, is_six_face_uniform
from worldforge.ir.palette_resolver import (
    MaterialPaletteResolver,
    PaletteIntent,
    PaletteResolutionError,
    ResolvedPalette,
    SlotIntent,
    validate_layer_group_mixing,
)
from worldforge.ir.parts import (
    _expand_backed_bargeboard,
    _expand_beam_corbel,
    _expand_column_capital,
    _expand_compound_cornice,
    _expand_curved_column_capital,
    _resolve_derived_slab,
    resolve_role_block,
)
from worldforge.ir.primitives import _is_full_opaque_cell, expand_large_building_part
from worldforge.ir.schema import (
    ClearanceReservation,
    LocalFrame,
    NormalizedBuilding,
    NormalizedIR,
    NormalizedPart,
    load_parts_catalog,
)
from worldforge.ir.shaders import (
    MaterialShader,
    _spatial_fbm_unit,
    apply_material_shader,
    derive_shape_variant_id,
    is_block_excluded,
    load_building_presets,
    load_building_shader_preset,
    normalize_block_id,
)
from worldforge.ir.weather import apply_weather
from worldforge.ir.constraints import PlacementConstraints
from worldforge.model.block import BlockState
from worldforge.model.errors import WorldForgeError
from worldforge.model.transform import DIRECTIONS
from worldforge.model.vec import AABB, Vec3
from worldforge.storage.volume import BlockVolume, CellAttributes

DECORATION_ANCHORS: tuple[float, float, float, float, float] = (0.0, 0.2, 0.45, 0.8, 1.0)
COMPOUND_PROMOTION_DENSITY: float = 0.65
PLAIN_WALL_BAY_DENSITY: float = 0.35

_AIR_IDS: frozenset[str] = frozenset({"minecraft:air", "minecraft:cave_air", "minecraft:void_air"})
_DEFAULT_BUILDING_PROFILE_DATA: dict[str, Any] = {
    "shaderPreset": "timber_cottage",
    "shaderMix": [0.0, 0.20, 0.55, 0.85, 1.0],
    "weatheringScale": [0.0, 0.0, 0.25, 0.60, 0.90],
    "baySpacing": 4,
    "corbelStep": 3,
    "thresholds": {
        "windowTrim": 0.15,
        "beamCorbel": 0.20,
        "shutter": 0.30,
        "bargeboard": 0.30,
        "columnCapital": 0.35,
        "wallLantern": 0.35,
        "plinth": 0.45,
        "rafterTails": 0.45,
        "planterBox": 0.45,
        "ridgeFinial": 0.55,
        "beltCourse": 0.60,
        "columnBase": 0.65,
        "kneeBrace": 0.70,
        "wallTrim": 0.75,
        "denseBand": 0.90,
    },
}

_DEFAULT_TERRAIN_PROFILE_DATA: dict[str, Any] = {
    "enableSlabsAt": 0.15,
    "enableSnowLayersAt": 0.15,
    "enableTreesAt": 0.15,
    "treeMinDistance": [999.0, 14.0, 9.0, 6.2, 4.8],
    "floraCoverRate": [0.0, 0.05, 0.16, 0.34, 0.52],
    "pebbleCoverRate": [0.0, 0.015, 0.04, 0.08, 0.14],
    "boulderRate": [0.0, 0.002, 0.006, 0.013, 0.022],
}


def validate_decoration_density(value: Any, name: str = "decorationDensity") -> float:
    """装飾密度値 ``0.00..1.00`` を検証して float として返す。"""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise WorldForgeError(f"{name} は有限の数値 (0.00..1.00) である必要があります: {value!r}")
    val = float(value)
    if val < 0.0 or val > 1.0:
        raise WorldForgeError(f"{name} は 0.00..1.00 の範囲である必要があります: {value!r}")
    return val


def eval_profile_curve(values: Sequence[float], density: float) -> float:
    """5 点アンカー ``DECORATION_ANCHORS`` に対する区分線形補間値を返す。"""
    if len(values) != len(DECORATION_ANCHORS):
        raise WorldForgeError(
            f"プロファイルカーブは {len(DECORATION_ANCHORS)} 点の配列が必要です: len={len(values)}"
        )
    d = validate_decoration_density(density)
    if d <= DECORATION_ANCHORS[0]:
        return float(values[0])
    if d >= DECORATION_ANCHORS[-1]:
        return float(values[-1])
    for idx in range(len(DECORATION_ANCHORS) - 1):
        x0 = DECORATION_ANCHORS[idx]
        x1 = DECORATION_ANCHORS[idx + 1]
        if x0 <= d <= x1:
            t = (d - x0) / (x1 - x0)
            y0 = float(values[idx])
            y1 = float(values[idx + 1])
            return y0 + (y1 - y0) * t
    return float(values[-1])


def _parse_curve5(raw: Sequence[Any], name: str) -> tuple[float, float, float, float, float]:
    if len(raw) != 5:
        raise WorldForgeError(f"{name} は 5 点の数値配列である必要があります: {raw!r}")
    return tuple(float(v) for v in raw)  # type: ignore[return-value]


@dataclass(frozen=True, slots=True)
class BuildingDecorationProfile:
    """建築テーマ別の装飾密度適用基準。"""

    style: str
    shader_preset: str
    shader_mix: tuple[float, float, float, float, float]
    weathering_scale: tuple[float, float, float, float, float]
    bay_spacing: int
    corbel_step: int
    thresholds: Mapping[str, float]


@dataclass(frozen=True, slots=True)
class ResolvedBuildingDecoration:
    """指定密度で評価済みの建築装飾パラメータ。"""

    style: str
    density: float
    shader_preset: str
    shader_mix: float
    weathering_scale: float
    bay_spacing: int
    corbel_step: int
    thresholds: Mapping[str, float]

    def enabled(self, feature: str) -> bool:
        if self.density <= 0.0:
            return False
        return self.density + 1e-9 >= float(self.thresholds.get(feature, 1.01))


@dataclass(frozen=True, slots=True)
class TerrainDecorationProfile:
    """地形テーマ別の装飾密度適用基準。"""

    enable_slabs_at: float
    enable_snow_layers_at: float
    enable_trees_at: float
    tree_min_distance: tuple[float, float, float, float, float]
    flora_cover_rate: tuple[float, float, float, float, float]
    pebble_cover_rate: tuple[float, float, float, float, float]
    boulder_rate: tuple[float, float, float, float, float]


@dataclass(frozen=True, slots=True)
class ResolvedTerrainDecoration:
    """指定密度で評価済みの地形装飾パラメータ。"""

    density: float
    enable_slabs: bool
    enable_snow_layers: bool
    enable_trees: bool
    tree_min_distance: float | None
    flora_cover_rate: float
    pebble_cover_rate: float
    boulder_rate: float


def resolve_building_decoration_profile(
    style: str,
    catalog: Mapping[str, Any] | None = None,
) -> BuildingDecorationProfile:
    """部品カタログの ``styles.<style>.decorationProfile`` から建築装飾プロファイルを解決する。"""
    resolved_catalog = catalog if catalog is not None else load_parts_catalog()
    style_entry = resolved_catalog.get("styles", {}).get(style, {})
    raw = style_entry.get("decorationProfile") if isinstance(style_entry, Mapping) else None
    data = raw if isinstance(raw, Mapping) else _DEFAULT_BUILDING_PROFILE_DATA
    thresholds = {
        str(k): float(v)
        for k, v in data.get("thresholds", _DEFAULT_BUILDING_PROFILE_DATA["thresholds"]).items()
    }
    return BuildingDecorationProfile(
        style=style,
        shader_preset=str(data.get("shaderPreset", _DEFAULT_BUILDING_PROFILE_DATA["shaderPreset"])),
        shader_mix=_parse_curve5(
            data.get("shaderMix", _DEFAULT_BUILDING_PROFILE_DATA["shaderMix"]),
            f"{style}.decorationProfile.shaderMix",
        ),
        weathering_scale=_parse_curve5(
            data.get("weatheringScale", _DEFAULT_BUILDING_PROFILE_DATA["weatheringScale"]),
            f"{style}.decorationProfile.weatheringScale",
        ),
        bay_spacing=max(2, int(data.get("baySpacing", 4))),
        corbel_step=max(1, int(data.get("corbelStep", 3))),
        thresholds=thresholds,
    )


def evaluate_building_decoration(
    profile: BuildingDecorationProfile,
    density: float,
) -> ResolvedBuildingDecoration:
    """建築装飾プロファイルを密度 ``density`` で評価する。"""
    d = validate_decoration_density(density)
    return ResolvedBuildingDecoration(
        style=profile.style,
        density=d,
        shader_preset=profile.shader_preset,
        shader_mix=0.0 if d <= 0.0 else eval_profile_curve(profile.shader_mix, d),
        weathering_scale=0.0 if d <= 0.0 else eval_profile_curve(profile.weathering_scale, d),
        bay_spacing=profile.bay_spacing,
        corbel_step=profile.corbel_step,
        thresholds=profile.thresholds,
    )


def parse_terrain_decoration_profile(raw: Mapping[str, Any] | None) -> TerrainDecorationProfile:
    """JSON 辞書から地形装飾プロファイルを構築する。"""
    data = raw if isinstance(raw, Mapping) else _DEFAULT_TERRAIN_PROFILE_DATA
    return TerrainDecorationProfile(
        enable_slabs_at=float(data.get("enableSlabsAt", _DEFAULT_TERRAIN_PROFILE_DATA["enableSlabsAt"])),
        enable_snow_layers_at=float(
            data.get("enableSnowLayersAt", _DEFAULT_TERRAIN_PROFILE_DATA["enableSnowLayersAt"])
        ),
        enable_trees_at=float(data.get("enableTreesAt", _DEFAULT_TERRAIN_PROFILE_DATA["enableTreesAt"])),
        tree_min_distance=_parse_curve5(
            data.get("treeMinDistance", _DEFAULT_TERRAIN_PROFILE_DATA["treeMinDistance"]),
            "decorationProfile.treeMinDistance",
        ),
        flora_cover_rate=_parse_curve5(
            data.get("floraCoverRate", _DEFAULT_TERRAIN_PROFILE_DATA["floraCoverRate"]),
            "decorationProfile.floraCoverRate",
        ),
        pebble_cover_rate=_parse_curve5(
            data.get("pebbleCoverRate", _DEFAULT_TERRAIN_PROFILE_DATA["pebbleCoverRate"]),
            "decorationProfile.pebbleCoverRate",
        ),
        boulder_rate=_parse_curve5(
            data.get("boulderRate", _DEFAULT_TERRAIN_PROFILE_DATA["boulderRate"]),
            "decorationProfile.boulderRate",
        ),
    )


def evaluate_terrain_decoration(
    profile: TerrainDecorationProfile,
    density: float,
) -> ResolvedTerrainDecoration:
    """地形装飾プロファイルを密度 ``density`` で評価する。"""
    d = validate_decoration_density(density, "decoration_density")
    if d <= 0.0:
        return ResolvedTerrainDecoration(
            density=0.0,
            enable_slabs=False,
            enable_snow_layers=False,
            enable_trees=False,
            tree_min_distance=None,
            flora_cover_rate=0.0,
            pebble_cover_rate=0.0,
            boulder_rate=0.0,
        )
    enable_trees = d + 1e-9 >= profile.enable_trees_at
    return ResolvedTerrainDecoration(
        density=d,
        enable_slabs=d + 1e-9 >= profile.enable_slabs_at,
        enable_snow_layers=d + 1e-9 >= profile.enable_snow_layers_at,
        enable_trees=enable_trees,
        tree_min_distance=eval_profile_curve(profile.tree_min_distance, d) if enable_trees else None,
        flora_cover_rate=max(0.0, min(1.0, eval_profile_curve(profile.flora_cover_rate, d))),
        pebble_cover_rate=max(0.0, min(1.0, eval_profile_curve(profile.pebble_cover_rate, d))),
        boulder_rate=max(0.0, min(1.0, eval_profile_curve(profile.boulder_rate, d))),
    )


def resolve_effective_building_density(
    normalized: NormalizedIR,
    building: NormalizedBuilding,
) -> float | None:
    """建物に適用される実効 ``decoration_density`` を返す（建物指定優先、未指定時は IR 既定）。"""
    if building.decoration_density is not None:
        return building.decoration_density
    return normalized.decoration_density


# ---------------------------------------------------------------------------
# ユニット単位の安全検証付き建築自動装飾
# ---------------------------------------------------------------------------


def _is_empty_cell(volume: BlockVolume, pos: Vec3) -> bool:
    st = volume.get(pos)
    return st is None or st.id in _AIR_IDS


def _is_full_wall_support(state: BlockState | None, index: BlockIndex | None = None) -> bool:
    """6 面が不透過かつ全面支持できる壁面アンカーを判定する。"""
    return _is_full_opaque(state, index if index is not None else default_block_index())


_UnitCell = tuple[BlockState, str | None] | tuple[BlockState, str | None, CellAttributes]


class _UnitProbeVolume:
    """既存部品展開関数の出力を元ボリュームを汚さずに捕捉する軽量プローブ。"""

    def __init__(self, base: BlockVolume) -> None:
        self._base = base
        self.pending: dict[Vec3, _UnitCell] = {}

    def get(self, pos: Vec3) -> BlockState | None:
        hit = self.pending.get(pos)
        if hit is not None:
            return hit[0]
        return self._base.get(pos)

    def source_id_at(self, pos: Vec3) -> str | None:
        hit = self.pending.get(pos)
        if hit is not None:
            return hit[1]
        return self._base.source_id_at(pos)

    def attributes(self, pos: Vec3) -> CellAttributes:
        hit = self.pending.get(pos)
        if hit is not None and len(hit) == 3:
            return hit[2]
        return self._base.attributes(pos)

    def bounds(self) -> AABB | None:
        return self._base.bounds()

    def set(
        self,
        pos: Vec3,
        state: BlockState,
        attrs: CellAttributes | None = None,
        *,
        source_id: str | None = None,
    ) -> None:
        self.pending[pos] = (state, source_id, attrs if attrs is not None else self.attributes(pos))


def _collect_protected_clearances(
    building: NormalizedBuilding,
    clearances: Sequence[ClearanceReservation],
) -> tuple[AABB, ...]:
    boxes: list[AABB] = [c.bounds for c in clearances]
    if building.facing in CARDINAL_HOSTS:
        front = building.entry_anchor + DIRECTIONS[building.facing]
        boxes.append(AABB.of(front, front + Vec3(0, 1, 0)))
        boxes.append(AABB.of(building.entry_anchor, building.entry_anchor + Vec3(0, 1, 0)))
    return tuple(boxes)


def _pos_in_clearances(pos: Vec3, protected: Sequence[AABB]) -> bool:
    return any(box.contains(pos) for box in protected)


def _collect_concave_pocket_xz(
    outline: Mapping[tuple[int, int], tuple[str, ...]],
) -> frozenset[tuple[int, int]]:
    """L字・T字など多翼建築の入隅（2方向以上が外壁に接する外部列）と隣接閉鎖危険列を収集する。"""
    pockets: set[tuple[int, int]] = set()
    checked: set[tuple[int, int]] = set()
    for (x, z), faces in outline.items():
        for face in faces:
            d = DIRECTIONS[face]
            nx, nz = x + d.x, z + d.z
            if (nx, nz) in outline or (nx, nz) in checked:
                continue
            checked.add((nx, nz))
            adj_outline = sum(
                1 for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1)) if (nx + dx, nz + dz) in outline
            )
            if adj_outline >= 2:
                pockets.add((nx, nz))
                # 入隅ポケットを部分ブロックで囲み擬似室内空間にしないよう隣接1マスも開放保持
                for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    if (nx + dx, nz + dz) not in outline:
                        pockets.add((nx + dx, nz + dz))
    return frozenset(pockets)


def _constrain_unit(
    volume: BlockVolume,
    pending: dict[Vec3, _UnitCell],
    constraints: PlacementConstraints,
) -> bool:
    """ユニットの仮配置に対して各候補を検証し、銅の錆止めをそろえる。"""
    proposed = _prepare_states(
        volume, {pos: entry[0] for pos, entry in pending.items()}, constraints, None, set(),
    )
    if not proposed:
        return False
    _update_unit_states(pending, proposed)
    return True


def _update_unit_states(pending: dict[Vec3, _UnitCell], states: Mapping[Vec3, BlockState]) -> None:
    for pos, state in states.items():
        entry = pending[pos]
        pending[pos] = (state, entry[1], entry[2]) if len(entry) == 3 else (state, entry[1])


def _can_commit_unit(
    volume: BlockVolume,
    pending: dict[Vec3, _UnitCell],
    protected: Sequence[AABB],
    *,
    allow_overwrite: frozenset[Vec3] = frozenset(),
    partial_support: frozenset[Vec3] = frozenset(),
    forbidden_xz: frozenset[tuple[int, int]] = frozenset(),
    constraints: PlacementConstraints | None = None,
    index: BlockIndex | None = None,
) -> bool:
    """予約と衝突せず、すべての装飾セルが面接触で既存の壁に繋がることを確認する。"""
    from worldforge.verify.contact import has_canonical_support

    if not pending:
        return False
    for pos in pending:
        if (
            (pos.x, pos.z) in forbidden_xz or _pos_in_clearances(pos, protected)
            or volume.attributes(pos).reserved
            or (pos not in allow_overwrite and not _is_empty_cell(volume, pos))
        ):
            return False

    index = index if index is not None else default_block_index()
    states = {pos: entry[0] for pos, entry in pending.items()}
    if constraints is not None:
        linked = _prepare_states(volume, states, constraints, index, set())
        if not linked:
            return False
    else:
        locked = {pos for pos, state in states.items() if state.id.endswith("_stairs")}
        linked = _linked_states(volume, states, locked)

    edges: dict[Vec3, list[Vec3]] = {pos: [] for pos in linked}
    grounded: set[Vec3] = set()
    for pos, state in linked.items():
        if state.id in _AIR_IDS or index.get(state.id) is None:
            return False
        shape = index.visual_shape(state)
        for face, delta in DIRECTIONS.items():
            neighbor_pos = pos + delta
            neighbor = linked.get(neighbor_pos)
            in_unit = neighbor is not None
            if neighbor is None:
                neighbor = volume.get(neighbor_pos)
                if neighbor is None or neighbor.id in _AIR_IDS or (
                    neighbor_pos not in partial_support and not _is_full_wall_support(neighbor, index)
                ):
                    continue
            if index.get(neighbor.id) is None:
                continue
            pixels = contact_pixels(shape, face, index.visual_shape(neighbor))
            if (
                pixels < 16 and not has_canonical_support(state, face, pixels)
                and not has_canonical_support(neighbor, OPPOSITE_FACE[face], pixels)
            ):
                continue
            if in_unit:
                edges[pos].append(neighbor_pos)
            else:
                grounded.add(pos)

    queue = list(grounded)
    for pos in queue:
        for neighbor in edges[pos]:
            if neighbor not in grounded:
                grounded.add(neighbor)
                queue.append(neighbor)
    if len(grounded) != len(pending):
        return False
    if constraints is not None:
        _update_unit_states(pending, linked)
    return True


def _update_locked_stairs(
    locked_stairs_out: set[Vec3] | None,
    written_positions: Iterable[Vec3],
    new_locked: Collection[Vec3] = (),
) -> None:
    """セル書込みに伴うロック階段座標の上書き整合を更新する。"""
    if locked_stairs_out is None:
        return
    new_locked_set = set(new_locked)
    overwritten = set(written_positions) - new_locked_set
    locked_stairs_out.difference_update(overwritten)
    locked_stairs_out.update(new_locked_set)


def _commit_unit(
    volume: BlockVolume,
    pending: Mapping[Vec3, _UnitCell],
    source_id: str,
    *,
    locked_stairs_out: set[Vec3] | None = None,
    locked_positions: Collection[Vec3] = (),
) -> int:
    for pos, entry in pending.items():
        attrs = entry[2] if len(entry) == 3 else None
        _write_cell(volume, pos, entry[0], "trim", None, source_id, attrs)
    _update_locked_stairs(locked_stairs_out, pending.keys(), locked_positions)
    return len(pending)


def _make_decor_part(
    source_id: str,
    host: str,
    part_type: str,
    roles: Mapping[str, str],
    *,
    u: int = 0,
    v: int = 0,
    w: int = 0,
    size: tuple[int, int] = (1, 1),
    props: Mapping[str, Any] | None = None,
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
        structural=False,
        stage="props_weathering",
    )


_PaletteCache = dict[
    tuple[str, str | None, str | None, str | None, str | None],
    ResolvedPalette | None,
]

_DECOR_FILL_ROLES: tuple[str, ...] = (
    "trim",
    "accent",
    "secondary",
)


def _make_fixed_slot_intent(
    raw_block: str | None,
    index: BlockIndex,
    *,
    relax_required_shapes: bool = False,
) -> SlotIntent:
    """ロール値から ``MaterialPaletteResolver`` 向けの安全な ``SlotIntent`` を生成する。"""
    if not raw_block:
        return SlotIntent()
    try:
        block_id = normalize_block_id(BlockState.parse(raw_block).id)
    except WorldForgeError:
        return SlotIntent()
    rec = index.get(block_id)
    if rec is None or rec.shape != "full" or is_block_excluded(block_id, block_index=index):
        return SlotIntent()
    if relax_required_shapes:
        return SlotIntent(fixed_block=block_id, required_family_shapes=())
    return SlotIntent(fixed_block=block_id)


def _resolve_building_palette(
    style: str,
    roles: Mapping[str, str],
    palette_cache: _PaletteCache | None,
    constraints: PlacementConstraints | None,
) -> ResolvedPalette | None:
    """建物/階層の確定主材質を固定指定として ``MaterialPaletteResolver`` を建物単位キャッシュ付きで解決する。"""
    wall_raw = roles.get("wall")
    foundation_raw = roles.get("foundation")
    floor_raw = roles.get("floor")
    roof_raw = roles.get("roof")
    cache_key = (style, wall_raw, foundation_raw, floor_raw, roof_raw)
    if palette_cache is not None and cache_key in palette_cache:
        return palette_cache[cache_key]

    index = default_block_index()
    resolver = MaterialPaletteResolver(index, constraints=constraints)
    wall_intent = _make_fixed_slot_intent(wall_raw, index)
    foundation_intent = _make_fixed_slot_intent(foundation_raw, index)
    floor_intent = _make_fixed_slot_intent(floor_raw, index)
    roof_intent = _make_fixed_slot_intent(roof_raw, index, relax_required_shapes=True)

    resolved: ResolvedPalette | None = None
    for candidate_theme in (style, "medieval"):
        try:
            resolved = resolver.resolve(
                PaletteIntent(
                    theme=candidate_theme,
                    wall=wall_intent,
                    foundation=foundation_intent,
                    floor=floor_intent,
                    roof=roof_intent,
                )
            )
            break
        except (PaletteResolutionError, WorldForgeError):
            if candidate_theme == "medieval":
                resolved = None
                break

    if palette_cache is not None:
        palette_cache[cache_key] = resolved
    return resolved


def _decor_variant(
    raw: str | None, shape: str, constraints: PlacementConstraints | None,
) -> str | None:
    if raw is None:
        return None
    index = default_block_index()
    record = index.get(BlockState.parse(raw).id)
    if record is None:
        return None
    family_full = record.family_variants.get("full", record.block_id)
    if record.material == "wood" and "axis" in record.properties and record.sub_material:
        family_full = f"minecraft:{record.sub_material}_planks"
    candidate = family_full if shape == "full" else derive_shape_variant_id(family_full, shape)
    if candidate is None or (variant := index.get(candidate)) is None or variant.shape != shape:
        return None
    state = BlockState.of(candidate)
    if constraints is not None:
        state = constraints.copper_variant(state, index)
        if not constraints.allows_candidate(state, index):
            return None
    if not validate_layer_group_mixing((family_full, state.id), index).compatible:
        return None
    return state.id


def _derive_decor_roles(
    building: NormalizedBuilding,
    story_roles: Mapping[str, str],
    *,
    style: str | None = None,
    palette_cache: _PaletteCache | None = None,
    constraints: PlacementConstraints | None = None,
) -> dict[str, str]:
    """躯体の部位ごとに材質を引き継ぎ、自動装飾の不足ロールを補う。"""
    roles = {**building.roles, **story_roles}
    if any(key not in roles for key in _DECOR_FILL_ROLES):
        palette = _resolve_building_palette(style or "medieval", roles, palette_cache, constraints)
        if palette is not None:
            roles.setdefault("trim", palette.decor.trim)
            roles.setdefault("accent", palette.decor.accent)
            roles.setdefault(
                "secondary", palette.wall.variations[0] if palette.wall.variations else palette.decor.trim
            )

    wall = roles.get("wall")
    pillar = roles.get("pillar", wall)
    beam = roles.get("beam", pillar)
    roof = roles.get("roof_ridge_cap", roles.get("roof_stairs", beam))
    foundation = roles.get("foundation", wall)
    trim_stairs = roles.get("trim_stairs")
    for key, shape, sources in (
        ("trim_stairs", "stairs", (wall, beam)),
        ("trim_slab", "slab", (trim_stairs, wall, beam)),
        ("belt_stairs", "stairs", (wall, trim_stairs, beam)),
        ("corbel_stairs", "stairs", (beam, trim_stairs, wall)),
        ("capital_stairs", "stairs", (pillar,)),
        ("brace_stairs", "stairs", (beam,)),
        ("rafter_slab", "slab", (roof,)),
        ("roof_backing", "stairs", (roof,)),
        ("door_step", "slab", (foundation,)),
        ("column_base_slab", "slab", (roles.get("column_base", foundation),)),
        ("lantern_bracket", "full", (beam, wall)),
    ):
        if key not in roles:
            for source in sources:
                if (variant := _decor_variant(source, shape, constraints)) is not None:
                    roles[key] = variant
                    break

    if foundation is not None:
        roles.setdefault("column_base", foundation)
    if wall is not None:
        roles.setdefault("backing", wall)
    roles.setdefault("lantern", "minecraft:lantern")
    roles.setdefault("planter_soil", "minecraft:dirt")
    roles.setdefault("planter_plant", "minecraft:oak_leaves")
    roles.setdefault("planter_trim", roles.get("shutter", "minecraft:spruce_trapdoor"))
    return roles


def _split_straight_spans(
    face: str,
    cols: Sequence[tuple[int, int]],
) -> list[list[tuple[int, int]]]:
    """同一方位の直線壁列 ``(x, z)`` を、局所 ``u`` 軸方向の連続スパンへ分割する。"""
    if not cols:
        return []
    sample_frame = _make_column_frame(face, cols[0][0], 0, cols[0][1])
    ux, uz = sample_frame.u_axis.x, sample_frame.u_axis.z
    wx, wz = sample_frame.w_axis.x, sample_frame.w_axis.z
    by_plane: dict[int, list[tuple[int, tuple[int, int]]]] = {}
    for x, z in cols:
        w_coord = x * wx + z * wz
        u_coord = x * ux + z * uz
        by_plane.setdefault(w_coord, []).append((u_coord, (x, z)))
    spans: list[list[tuple[int, int]]] = []
    for w_coord in sorted(by_plane):
        ordered = sorted(by_plane[w_coord], key=lambda item: item[0])
        current: list[tuple[int, int]] = []
        prev_u: int | None = None
        for u_coord, col in ordered:
            if prev_u is not None and u_coord != prev_u + 1:
                spans.append(current)
                current = []
            current.append(col)
            prev_u = u_coord
        if current:
            spans.append(current)
    return spans


def _is_full_opaque_state(state: BlockState | None) -> bool:
    """``primitives._is_full_opaque_cell`` 正本判定で単一 ``BlockState`` の 6 面 256px フル不透過性を判定する。"""
    if state is None or state.id in _AIR_IDS:
        return False
    probe = _UnitProbeVolume(BlockVolume())
    origin = Vec3(0, 0, 0)
    probe.set(origin, state)
    return _is_full_opaque_cell(probe, origin)  # type: ignore[arg-type]


def _select_frieze_material(
    wall: BlockState,
    roles: Mapping[str, str],
    constraints: PlacementConstraints | None,
) -> BlockState | None:
    index = default_block_index()
    wall_record = index.get(wall.id)
    if wall_record is None:
        return None

    for raw in (roles.get("accent"), roles.get("secondary"), roles.get("trim")):
        if raw is None:
            continue
        state = BlockState.parse(raw)
        record = index.get(state.id)
        if record is None or record.shape != "full":
            continue
        if wall_record.material == "wood" and (
            record.material != "wood" or record.sub_material != wall_record.sub_material
        ):
            continue
        if record.material == "wood" and "axis" in record.properties:
            if not is_six_face_uniform(state.id, index):
                sibling = find_six_sided_sibling(state.id, index)
                if sibling is None:
                    continue
                state = BlockState.of(sibling)
            # フレームの東西方向を木目の基準にする。
            state = state.with_property("axis", "x")
        if constraints is not None:
            state = constraints.copper_variant(state, index)
            if not constraints.allows_candidate(state, index):
                continue
        if (
            state.id != wall.id
            and not is_block_excluded(state.id, block_index=index)
            and _is_full_opaque_state(state)
            and validate_layer_group_mixing((wall.id, state.id), index).compatible
        ):
            return state
    return None


def _iter_straight_wall_columns(
    building: NormalizedBuilding,
    outline: Mapping[tuple[int, int], tuple[str, ...]],
) -> dict[str, list[tuple[int, int]]]:
    """方位ごとの直線外壁列 ``(x, z)`` を決定論的順序で収集する。"""
    by_face: dict[str, list[tuple[int, int]]] = {f: [] for f in CARDINAL_HOSTS}
    for (x, z), faces in sorted(outline.items()):
        if len(faces) == 1:
            by_face[faces[0]].append((x, z))
    return by_face


def _iter_corner_columns(
    outline: Mapping[tuple[int, int], tuple[str, ...]],
) -> list[tuple[int, int, tuple[str, ...]]]:
    """外角柱セル ``(x, z, faces)`` を決定論的順序で返す。"""
    return [(x, z, faces) for (x, z), faces in sorted(outline.items()) if len(faces) > 1]


def _make_column_frame(face: str, x: int, y: int, z: int) -> LocalFrame:
    """単一壁列 ``(x, y, z)`` を原点 (u=0, v=0, w=0) とする局所フレームを生成する。"""
    base = make_wall_frame(face, (x, z), (1, 1), y)
    return base


def _try_run_part_expander(
    volume: BlockVolume,
    protected: Sequence[AABB],
    source_id: str,
    expander: Any,
    *,
    forbidden_xz: frozenset[tuple[int, int]] = frozenset(),
    locked_stairs_out: set[Vec3] | None = None,
    constraints: PlacementConstraints | None = None,
) -> int:
    probe = _UnitProbeVolume(volume)
    expander(probe)
    if _can_commit_unit(volume, probe.pending, protected, forbidden_xz=forbidden_xz, constraints=constraints):
        return _commit_unit(
            volume,
            probe.pending,
            source_id,
            locked_stairs_out=locked_stairs_out,
        )
    return 0


def _apply_auto_plinth(
    volume: BlockVolume,
    building: NormalizedBuilding,
    outline: Mapping[tuple[int, int], tuple[str, ...]],
    roles: Mapping[str, str],
    protected: Sequence[AABB],
    forbidden_xz: frozenset[tuple[int, int]] = frozenset(),
    locked_stairs_out: set[Vec3] | None = None,
    constraints: PlacementConstraints | None = None,
) -> int:
    """基壇水切り帯（y = base_y, w = +1）を安全な外周位置に配置する。"""
    if building.plinth is not None or "door_step" not in roles:
        return 0
    sid = f"{building.source_id}.decor.plinth"
    foundation_st = resolve_role_block(roles, "foundation", "minecraft:stone_bricks")
    wt_slab = _resolve_derived_slab(
        roles, "door_step", "foundation", "minecraft:stone_brick_slab", slab_type="bottom"
    )
    added = 0
    for (x, z), faces in sorted(outline.items()):
        if not faces:
            continue
        base_pos = Vec3(x, building.base_y, z)
        if not _is_full_wall_support(volume.get(base_pos)):
            continue
        for face in faces:
            frame = _make_column_frame(face, x, building.base_y, z)
            probe = _UnitProbeVolume(volume)
            pos = frame.to_world(0, 0, 1)
            probe.set(pos, frame.transform_state(wt_slab), source_id=sid)
            if _can_commit_unit(
                volume, probe.pending, protected, forbidden_xz=forbidden_xz, constraints=constraints,
            ):
                added += _commit_unit(volume, probe.pending, sid, locked_stairs_out=locked_stairs_out)
        if len(faces) == 2:
            d0 = DIRECTIONS[faces[0]]
            d1 = DIRECTIONS[faces[1]]
            diag_pos = Vec3(x + d0.x + d1.x, building.base_y, z + d0.z + d1.z)
            pending = {diag_pos: (wt_slab if wt_slab.id.endswith("_slab") else foundation_st, sid)}
            if _can_commit_unit(
                volume, pending, protected, partial_support=frozenset((base_pos + d0, base_pos + d1)),
                forbidden_xz=forbidden_xz, constraints=constraints,
            ):
                added += _commit_unit(volume, pending, sid, locked_stairs_out=locked_stairs_out)
    return added


def _apply_auto_ridge_finials(
    volume: BlockVolume,
    building: NormalizedBuilding,
    roles: Mapping[str, str],
    protected: Sequence[AABB],
    locked_stairs_out: set[Vec3] | None = None,
    constraints: PlacementConstraints | None = None,
) -> int:
    """切妻・入母屋の棟両端へ直下フルブロック支持を確認して鬼瓦/棟飾りを配置する。"""
    roof = building.roof
    if roof is None or roof.roof_type not in ("gable", "gable_multi", "irimoya"):
        return 0
    bounds = volume.bounds()
    if bounds is None:
        return 0

    sid = f"{building.source_id}.decor.ridge_finial"
    roof_material = roles.get("roof_ridge_cap", roles.get("roof_stairs"))
    post_id = _decor_variant(roof_material, "full", constraints)
    cap_id = _decor_variant(roof_material, "slab", constraints)
    if post_id is None or cap_id is None:
        return 0
    post = BlockState.of(post_id)
    finial = BlockState.of(cap_id, type="bottom")

    ox, oz = building.origin
    bw, bd = building.size
    oh = roof.overhang
    if roof.axis == "x":
        s_mid = oz + bd // 2
        end_coords = [
            (ox - oh, s_mid),
            (ox + bw - 1 + oh, s_mid),
        ]
    else:
        s_mid = ox + bw // 2
        end_coords = [
            (s_mid, oz - oh),
            (s_mid, oz + bd - 1 + oh),
        ]

    added = 0
    for rx, rz in end_coords:
        # 棟端列の最高固体セルと直下フルブロックを探索
        top_y: int | None = None
        for y in range(bounds.max.y, roof.base_y - 1, -1):
            st = volume.get(Vec3(rx, y, rz))
            if st is not None and st.id not in _AIR_IDS:
                top_y = y
                break
        if top_y is None:
            continue

        top_pos = Vec3(rx, top_y, rz)
        top_st = volume.get(top_pos)
        if top_st is None:
            continue

        if _is_full_wall_support(top_st):
            # 最高セルがフルブロックなら直上に post + finial を積む
            p1 = Vec3(rx, top_y + 1, rz)
            p2 = Vec3(rx, top_y + 2, rz)
            pending = {p1: (post, sid), p2: (finial, sid)}
            if _can_commit_unit(volume, pending, protected, constraints=constraints):
                added += _commit_unit(volume, pending, sid, locked_stairs_out=locked_stairs_out)
        elif top_st.id.endswith("_slab") and top_st.get("type") == "bottom":
            # 棟キャップ (bottom slab) の直下がフルブロック (ridge_beam) なら、
            # 棟端キャップを鬼瓦 post に昇格し、直上に finial を載せる（面接触 64px >= 16px 保証）
            below_pos = Vec3(rx, top_y - 1, rz)
            if _is_full_wall_support(volume.get(below_pos)):
                p_top = Vec3(rx, top_y + 1, rz)
                pending = {top_pos: (post, sid), p_top: (finial, sid)}
                if _can_commit_unit(volume, pending, protected, allow_overwrite=frozenset({top_pos}), constraints=constraints):
                    added += _commit_unit(volume, pending, sid, locked_stairs_out=locked_stairs_out)
    return added


def _collect_op_hosts(
    node: Any,
    *,
    eave_hosts: tuple[str, ...] = (),
    gable_hosts: tuple[str, ...] = (),
) -> set[str]:
    """ops ノード内で明示参照されている壁面 host 集合を収集する（eaves/gable 展開対応）。"""
    hosts: set[str] = set()
    if isinstance(node, Mapping):
        raw_host = node.get("host")
        if isinstance(raw_host, str):
            if raw_host in CARDINAL_HOSTS:
                hosts.add(raw_host)
            elif raw_host == "eaves":
                hosts.update(eave_hosts)
            elif raw_host == "gable":
                hosts.update(gable_hosts)
        for v in node.values():
            if isinstance(v, (Mapping, list, tuple)):
                hosts.update(_collect_op_hosts(v, eave_hosts=eave_hosts, gable_hosts=gable_hosts))
    elif isinstance(node, (list, tuple)):
        for item in node:
            if isinstance(item, (Mapping, list, tuple)):
                hosts.update(_collect_op_hosts(item, eave_hosts=eave_hosts, gable_hosts=gable_hosts))
    return hosts


def _detect_plain_wall_faces(building: NormalizedBuilding) -> frozenset[str]:
    """明示 parts / ops / roof.parts / secondaryMasses / chimneys が一切ない無地壁面のみを返す。

    明示部品・開口・屋根面部品・従属マス・煙突が 1 つでもある壁面は除外し完全不干渉を保証する。
    """
    occupied_faces: set[str] = set()
    eave_hosts: tuple[str, ...] = ()
    gable_hosts: tuple[str, ...] = ()
    if building.roof is not None:
        eave_hosts = ("north", "south") if building.roof.axis == "x" else ("west", "east")
        gable_hosts = ("west", "east") if building.roof.axis == "x" else ("north", "south")
        for rpart in building.roof.parts:
            if rpart.host == "eaves":
                occupied_faces.update(eave_hosts)
            elif rpart.host == "gable":
                occupied_faces.update(gable_hosts)
            elif rpart.host in CARDINAL_HOSTS:
                occupied_faces.add(rpart.host)
        for rop in building.roof.ops:
            occupied_faces.update(
                _collect_op_hosts(rop, eave_hosts=eave_hosts, gable_hosts=gable_hosts)
            )
    for story in building.stories:
        for part in story.parts:
            if part.host in CARDINAL_HOSTS:
                occupied_faces.add(part.host)
        for op in story.ops:
            occupied_faces.update(
                _collect_op_hosts(op, eave_hosts=eave_hosts, gable_hosts=gable_hosts)
            )
    for op in building.ops:
        occupied_faces.update(
            _collect_op_hosts(op, eave_hosts=eave_hosts, gable_hosts=gable_hosts)
        )
    for mass in building.secondary_masses:
        if mass.attach_face in CARDINAL_HOSTS:
            occupied_faces.add(mass.attach_face)
    for chimney in building.chimneys:
        if chimney.face in CARDINAL_HOSTS:
            occupied_faces.add(chimney.face)
    return frozenset(face for face in CARDINAL_HOSTS if face not in occupied_faces)


def _symmetric_bay_groups(span_len: int, bay_spacing: int) -> tuple[tuple[int, ...], ...]:
    """直線壁スパン長 ``span_len`` に対して ``bay_spacing`` 周期の鏡像ペア単位ベイ列を返す。"""
    if span_len < 3:
        return ()
    step = max(3, int(bay_spacing))
    groups: list[tuple[int, ...]] = []
    if span_len % 2 == 1:
        center = span_len // 2
        groups.append((center,))
        k = 1
        while True:
            left = center - k * step
            right = center + k * step
            if left < 1 or right > span_len - 2:
                break
            groups.append((left, right))
            k += 1
    else:
        half_step = max(1, (step - 1) // 2)
        k = 0
        while True:
            offset = half_step + k * step
            left = (span_len // 2 - 1) - offset
            right = (span_len // 2) + offset
            if left < 1 or right > span_len - 2:
                break
            groups.append((left, right))
            k += 1
        if not groups and span_len >= 4:
            groups.append((1, span_len - 2))
    return tuple(groups)


def _apply_plain_wall_bay_allocations(
    volume: BlockVolume,
    building: NormalizedBuilding,
    plain_faces: frozenset[str],
    straight_by_face: Mapping[str, list[tuple[int, int]]],
    resolved: ResolvedBuildingDecoration,
    protected: Sequence[AABB],
    concave_xz: frozenset[tuple[int, int]],
    palette_cache: _PaletteCache,
    locked_stairs_out: set[Vec3] | None = None,
    constraints: PlacementConstraints | None = None,
) -> tuple[int, dict[str, set[tuple[int, int]]]]:
    """Track A-3: 無地壁面のみを対象に bay_spacing 周期の対称ブラインドレリーフを自動割付する。

    鏡像ペアは両側の非干渉を確認してから同時確定し、片側のみの非対称残存を防ぐ。
    永続 IR（NormalizedIR / NormalizedBuilding.parts / next_part_seq）は一切改変しない。
    """
    if not plain_faces or resolved.density + 1e-9 < PLAIN_WALL_BAY_DENSITY:
        return 0, {}

    bay_spacing = (
        building.composition.bay_spacing
        if (building.composition is not None and building.composition.enabled)
        else resolved.bay_spacing
    )
    sid = f"{building.source_id}.decor.plain_bay"
    added = 0
    bay_cols_by_face: dict[str, set[tuple[int, int]]] = {f: set() for f in plain_faces}

    for story in building.stories:
        wall_h = story.height - 1
        if wall_h < 2:
            continue
        s_roles = _derive_decor_roles(
            building, story.roles, style=resolved.style, palette_cache=palette_cache, constraints=constraints,
        )
        lintel_stair = resolve_role_block(
            s_roles,
            "trim_stairs",
            "minecraft:stone_brick_stairs",
            facing="north",
            half="top",
            shape="straight",
        )
        sill_stair = resolve_role_block(
            s_roles,
            "trim_stairs",
            "minecraft:stone_brick_stairs",
            facing="north",
            half="bottom",
            shape="straight",
        )
        blind_panel = resolve_role_block(
            s_roles,
            "shutter",
            "minecraft:spruce_trapdoor",
            facing="south",
            half="bottom",
            open="true",
        )
        y_sill = story.base_y + 1
        y_lintel = story.base_y + wall_h

        for face in sorted(plain_faces):
            for span in _split_straight_spans(face, straight_by_face[face]):
                for group in _symmetric_bay_groups(len(span), bay_spacing):
                    group_pending: dict[Vec3, _UnitCell] = {}
                    group_locked: set[Vec3] = set()
                    group_cols: list[tuple[int, int]] = []
                    group_ok = True

                    for idx in group:
                        x, z = span[idx]
                        if not (
                            _is_full_wall_support(volume.get(Vec3(x, y_sill, z)))
                            and _is_full_wall_support(volume.get(Vec3(x, y_lintel, z)))
                        ):
                            group_ok = False
                            break
                        frame = _make_column_frame(face, x, y_sill, z)
                        probe = _UnitProbeVolume(volume)
                        unit_locked: set[Vec3] = set()

                        p_sill = frame.to_world(0, 0, 1)
                        st_sill = frame.transform_state(sill_stair)
                        probe.set(p_sill, st_sill, source_id=sid)
                        if st_sill.id.endswith("_stairs"):
                            unit_locked.add(p_sill)

                        p_lintel = frame.to_world(0, wall_h - 1, 1)
                        st_lintel = frame.transform_state(lintel_stair)
                        probe.set(p_lintel, st_lintel, source_id=sid)
                        if st_lintel.id.endswith("_stairs"):
                            unit_locked.add(p_lintel)

                        # 高密度帯では中間段へブラインドパネルを追加し、単調非減少の立体感を強化
                        if wall_h >= 3 and resolved.density + 1e-9 >= 0.70:
                            for dv in range(1, wall_h - 1):
                                if _is_full_wall_support(volume.get(Vec3(x, y_sill + dv, z))):
                                    probe.set(
                                        frame.to_world(0, dv, 1),
                                        frame.transform_state(blind_panel),
                                        source_id=sid,
                                    )

                        if not _can_commit_unit(
                            volume, probe.pending, protected, forbidden_xz=concave_xz,
                            constraints=constraints,
                        ):
                            group_ok = False
                            break
                        if any(pos in group_pending for pos in probe.pending):
                            group_ok = False
                            break
                        group_pending.update(probe.pending)
                        group_locked.update(unit_locked & probe.pending.keys())
                        group_cols.append((x, z))

                    if group_ok and group_pending:
                        added += _commit_unit(
                            volume,
                            group_pending,
                            sid,
                            locked_stairs_out=locked_stairs_out,
                            locked_positions=group_locked,
                        )
                        bay_cols_by_face[face].update(group_cols)

    return added, bay_cols_by_face


def apply_building_decorations(
    volume: BlockVolume,
    building: NormalizedBuilding,
    outline: Mapping[tuple[int, int], tuple[str, ...]],
    resolved: ResolvedBuildingDecoration,
    clearances: Sequence[ClearanceReservation],
    *,
    locked_stairs_out: set[Vec3] | None = None,
    constraints: PlacementConstraints | None = None,
) -> int:
    """全開口・クリアランス確定後に、テーマプロファイルと密度に応じた自動装飾をユニット単位で適用する。"""
    if resolved.density <= 0.0 or not building.stories:
        return 0

    protected = _collect_protected_clearances(building, clearances)
    concave_xz = _collect_concave_pocket_xz(outline)
    palette_cache: _PaletteCache = {}
    base_roles = _derive_decor_roles(
        building,
        building.stories[0].roles,
        style=resolved.style,
        palette_cache=palette_cache,
        constraints=constraints,
    )
    straight_by_face = _iter_straight_wall_columns(building, outline)
    corners = _iter_corner_columns(outline)
    plain_faces = _detect_plain_wall_faces(building)
    roof = building.roof
    added = 0

    # 1. 基壇・水切り (y = base_y, w = +1)
    if resolved.enabled("plinth"):
        added += _apply_auto_plinth(
            volume,
            building,
            outline,
            base_roles,
            protected,
            concave_xz,
            locked_stairs_out=locked_stairs_out,
            constraints=constraints,
        )

    # 2. 軒垂木（高密度帯 d >= 0.65 は複合軒を先に試行し、不成立区間のみ従来垂木へフォールバック）
    promote_compound = resolved.density + 1e-9 >= COMPOUND_PROMOTION_DENSITY
    if resolved.enabled("rafterTails") and roof is not None:
        eave_faces = ("north", "south") if roof.axis == "x" else ("west", "east")
        beam_y = roof.base_y - 1
        sid = f"{building.source_id}.decor.rafter_tails"
        cornice_sid = f"{building.source_id}.decor.compound_cornice"
        rafter_roles = _derive_decor_roles(
            building, roof.roles, style=resolved.style, palette_cache=palette_cache, constraints=constraints,
        )
        rafter_stair = resolve_role_block(
            rafter_roles, "roof_backing", "minecraft:spruce_stairs",
            facing="north", half="top", shape="straight",
        )
        rafter_slab = resolve_role_block(
            rafter_roles, "rafter_slab", "minecraft:spruce_slab", type="top"
        )
        for face in eave_faces:
            if "roof_backing" not in rafter_roles or "rafter_slab" not in rafter_roles:
                break
            cols = straight_by_face[face]
            promoted_cols: set[tuple[int, int]] = set()
            if promote_compound and "corbel_stairs" in rafter_roles:
                for span in _split_straight_spans(face, cols):
                    if not span:
                        continue
                    x0, z0 = span[0]
                    frame = _make_column_frame(face, x0, beam_y, z0)
                    part = _make_decor_part(
                        cornice_sid,
                        face,
                        "eave.compound_cornice",
                        rafter_roles,
                        size=(len(span), 1),
                        props={
                            "corbelStep": max(2, resolved.corbel_step),
                            "rafterStep": 2,
                            "rafterTails": roof.overhang >= 2,
                            "requireRoofSupport": True,
                        },
                    )
                    probe = _UnitProbeVolume(volume)
                    unit_locked: set[Vec3] = set()
                    _expand_compound_cornice(
                        probe,  # type: ignore[arg-type]
                        part,
                        frame,
                        0,
                        0,
                        0,
                        (len(span), 1),
                        existing_clearances=clearances,
                        locked_stairs_out=unit_locked,
                    )
                    safe_pending = {
                        pos: entry
                        for pos, entry in probe.pending.items()
                        if (pos.x, pos.z) not in concave_xz
                        and not _pos_in_clearances(pos, protected)
                        and _is_empty_cell(volume, pos)
                    }
                    if safe_pending and _can_commit_unit(
                        volume, safe_pending, protected, forbidden_xz=concave_xz,
                        constraints=constraints,
                    ):
                        # 連続コーニス (y=beam_y 階段) と 周期持ち送り/垂木 (下段彫刻階段・垂木スラブ) を重複なく一括確定
                        cornice_line_pending = {
                            pos: entry
                            for pos, entry in safe_pending.items()
                            if pos.y == beam_y and entry[0].id.endswith("_stairs")
                        }
                        detail_pending = {
                            pos: entry
                            for pos, entry in safe_pending.items()
                            if pos not in cornice_line_pending
                        }
                        if cornice_line_pending:
                            added += _commit_unit(
                                volume,
                                cornice_line_pending,
                                sid,
                                locked_stairs_out=locked_stairs_out,
                            )
                        if detail_pending:
                            added += _commit_unit(
                                volume,
                                detail_pending,
                                cornice_sid,
                                locked_stairs_out=locked_stairs_out,
                                locked_positions=unit_locked & detail_pending.keys(),
                            )
                        promoted_cols.update(span)

            for idx, (x, z) in enumerate(cols):
                if (x, z) in promoted_cols:
                    continue
                if not _is_full_wall_support(volume.get(Vec3(x, beam_y, z))):
                    continue
                frame = _make_column_frame(face, x, beam_y, z)
                probe = _UnitProbeVolume(volume)
                if idx % 2 == 0:
                    probe.set(frame.to_world(0, 0, 1), frame.transform_state(rafter_stair), source_id=sid)
                    # overhang >= 2 かつ直上に屋根ブロックがある場合のみ w=+2 へ垂木先を延長
                    if roof.overhang >= 2 and not _is_empty_cell(volume, frame.to_world(0, 1, 2)):
                        probe.set(frame.to_world(0, 0, 2), frame.transform_state(rafter_slab), source_id=sid)
                else:
                    probe.set(frame.to_world(0, 0, 1), frame.transform_state(rafter_slab), source_id=sid)
                if _can_commit_unit(volume, probe.pending, protected, forbidden_xz=concave_xz, constraints=constraints):
                    added += _commit_unit(
                        volume, probe.pending, sid, locked_stairs_out=locked_stairs_out
                    )

    # 3. 破風装飾 (妻側梁高さ y = roof.base_y - 1、既存 _expand_backed_bargeboard 再利用)
    if resolved.enabled("bargeboard") and roof is not None:
        gable_faces = ("west", "east") if roof.axis == "x" else ("north", "south")
        beam_y = roof.base_y - 1
        sid = f"{building.source_id}.decor.bargeboard"
        barge_roles = _derive_decor_roles(
            building, roof.roles, style=resolved.style, palette_cache=palette_cache, constraints=constraints,
        )
        for face in gable_faces:
            if "roof_backing" not in barge_roles:
                break
            cols = straight_by_face[face]
            for idx, (x, z) in enumerate(cols):
                if idx % 2 != 0 and resolved.density < 0.80:
                    continue
                if not _is_full_wall_support(volume.get(Vec3(x, beam_y, z))):
                    continue
                frame = _make_column_frame(face, x, beam_y, z)
                part = _make_decor_part(sid, face, "eave.backed_bargeboard", barge_roles)
                added += _try_run_part_expander(
                    volume,
                    protected,
                    sid,
                    lambda pr, p=part, fr=frame: _expand_backed_bargeboard(pr, p, fr, 0, 0, 0, (1, 1)),
                    forbidden_xz=concave_xz,
                    locked_stairs_out=locked_stairs_out,
                    constraints=constraints,
                )

    # 4. 棟飾り・鬼瓦
    if resolved.enabled("ridgeFinial") and roof is not None:
        finial_roles = _derive_decor_roles(
            building, roof.roles, style=resolved.style, palette_cache=palette_cache, constraints=constraints,
        )
        added += _apply_auto_ridge_finials(
            volume, building, finial_roles, protected, locked_stairs_out=locked_stairs_out,
            constraints=constraints,
        )

    # 5. 柱脚 (1 階角柱の足元、既存 joint.column_base 再利用)
    if resolved.enabled("columnBase"):
        first_story = building.stories[0]
        sid = f"{building.source_id}.decor.column_base"
        s_roles = _derive_decor_roles(
            building, first_story.roles, style=resolved.style, palette_cache=palette_cache, constraints=constraints,
        )
        base_stair = _decor_variant(s_roles.get("column_base"), "stairs", constraints)
        if base_stair is not None:
            s_roles["capital_stairs"] = base_stair
        for x, z, faces in corners:
            if base_stair is None or "column_base_slab" not in s_roles:
                break
            if not _is_full_wall_support(volume.get(Vec3(x, first_story.base_y + 1, z))):
                continue
            for face in faces:
                frame = _make_column_frame(face, x, first_story.base_y + 1, z)
                part = _make_decor_part(sid, face, "joint.column_base", s_roles)
                added += _try_run_part_expander(
                    volume,
                    protected,
                    sid,
                    lambda pr, p=part, fr=frame: expand_large_building_part(
                        pr, p, fr, (1, 1), u0=0, v0=0, w0=0  # type: ignore[arg-type]
                    ),
                    forbidden_xz=concave_xz,
                    locked_stairs_out=locked_stairs_out,
                    constraints=constraints,
                )

    # 6. 柱頭（高密度の大きな階では複合曲面柱頭を試す）
    if resolved.enabled("columnCapital"):
        sid = f"{building.source_id}.decor.column_capital"
        for story in building.stories:
            cap_y = story.base_y + story.height - 1
            s_roles = _derive_decor_roles(
                building, story.roles, style=resolved.style, palette_cache=palette_cache, constraints=constraints,
            )
            if "capital_stairs" not in s_roles:
                continue
            capital_slab = _decor_variant(s_roles["capital_stairs"], "slab", constraints)
            for x, z, faces in corners:
                if not _is_full_wall_support(volume.get(Vec3(x, cap_y, z))):
                    continue
                promoted_corner = False
                if (
                    promote_compound
                    and capital_slab is not None
                    and story.height >= 6
                    and min(building.size) >= 13
                    and _is_full_wall_support(volume.get(Vec3(x, cap_y - 1, z)))
                ):
                    frame = _make_column_frame(faces[0], x, cap_y - 1, z)
                    curved_sid = f"{building.source_id}.decor.curved_column_capital"
                    part = _make_decor_part(
                        curved_sid, faces[0], "joint.curved_column_capital",
                        {**s_roles, "trim": capital_slab}, size=(1, 2),
                    )
                    probe = _UnitProbeVolume(volume)
                    unit_locked: set[Vec3] = set()
                    _expand_curved_column_capital(
                        probe,  # type: ignore[arg-type]
                        part,
                        frame,
                        0,
                        0,
                        0,
                        (1, 2),
                        existing_clearances=clearances,
                        locked_stairs_out=unit_locked,
                    )
                    if _can_commit_unit(volume, probe.pending, protected, forbidden_xz=concave_xz, constraints=constraints):
                        added += _commit_unit(
                            volume,
                            probe.pending,
                            curved_sid,
                            locked_stairs_out=locked_stairs_out,
                            locked_positions=unit_locked & probe.pending.keys(),
                        )
                        promoted_corner = True
                if promoted_corner:
                    continue
                for face in faces:
                    frame = _make_column_frame(face, x, cap_y, z)
                    part = _make_decor_part(sid, face, "joint.column_capital", s_roles)
                    added += _try_run_part_expander(
                        volume,
                        protected,
                        sid,
                        lambda pr, p=part, fr=frame: _expand_column_capital(pr, p, fr, 0, 0, 0, (1, 1)),
                        forbidden_xz=concave_xz,
                        locked_stairs_out=locked_stairs_out,
                        constraints=constraints,
                    )

    # 7. 梁持ち送り (各階上端 v = wall_h - 1、既存 _expand_beam_corbel 再利用)
    if resolved.enabled("beamCorbel"):
        sid = f"{building.source_id}.decor.beam_corbel"
        step = resolved.corbel_step
        for story in building.stories:
            corbel_y = story.base_y + story.height - 1
            s_roles = _derive_decor_roles(
                building, story.roles, style=resolved.style, palette_cache=palette_cache, constraints=constraints,
            )
            lower = _decor_variant(s_roles.get("corbel_stairs"), "slab", constraints)
            if lower is None:
                continue
            s_roles.setdefault("corbel_lower", lower)
            for face in CARDINAL_HOSTS:
                cols = straight_by_face[face]
                for idx, (x, z) in enumerate(cols):
                    if idx % step != 0:
                        continue
                    if not _is_full_wall_support(volume.get(Vec3(x, corbel_y, z))):
                        continue
                    frame = _make_column_frame(face, x, corbel_y, z)
                    part = _make_decor_part(sid, face, "joint.beam_corbel", s_roles)
                    added += _try_run_part_expander(
                        volume,
                        protected,
                        sid,
                        lambda pr, p=part, fr=frame: _expand_beam_corbel(pr, p, fr, 0, 0, 0, (1, 1)),
                        forbidden_xz=concave_xz,
                        locked_stairs_out=locked_stairs_out,
                        constraints=constraints,
                    )

    # 9.5. Track A-3: 無地壁面のみへの対称・反復ベイ自動割付（永続 IR 非改変）
    plain_bay_added, plain_bay_cols = _apply_plain_wall_bay_allocations(
        volume,
        building,
        plain_faces,
        straight_by_face,
        resolved,
        protected,
        concave_xz,
        palette_cache,
        locked_stairs_out=locked_stairs_out,
        constraints=constraints,
    )
    added += plain_bay_added

    # 10. 壁掛けランタン (既存 prop.wall_lantern 再利用、無地壁面は片側ワンポイント統合で二重配置防止)
    plain_prop_used_xz: dict[str, set[tuple[int, int]]] = {f: set() for f in plain_faces}
    if resolved.enabled("wallLantern"):
        first_story = building.stories[0]
        if first_story.height >= 3:
            sid = f"{building.source_id}.decor.wall_lantern"
            s_roles = _derive_decor_roles(
                building, first_story.roles, style=resolved.style, palette_cache=palette_cache, constraints=constraints,
            )
            bracket_id = s_roles.get("lantern_bracket")
            if bracket_id is None or BlockState.parse(bracket_id).id.endswith(("_fence", "_wall", "_bars")):
                bracket_id = _decor_variant(s_roles.get("beam", s_roles.get("wall")), "full", constraints)
            if bracket_id is not None:
                s_roles["lantern_bracket"] = bracket_id
            lantern_v_y = first_story.base_y + min(2, first_story.height - 2)
            bracket_y = lantern_v_y + 1
            for face in CARDINAL_HOSTS:
                cols = straight_by_face[face]
                if bracket_id is None or not cols:
                    continue
                if face in plain_faces:
                    # 無地壁面では片側 1 箇所のみ非対称ワンポイント配置（ベイ列と重複させない）
                    bay_cols = plain_bay_cols.get(face, set())
                    preferred = [
                        i for i in range(len(cols)) if cols[i] not in bay_cols
                    ] or [0]
                    for idx in preferred:
                        x, z = cols[idx]
                        if not _is_full_wall_support(volume.get(Vec3(x, bracket_y, z))):
                            continue
                        frame = _make_column_frame(face, x, lantern_v_y, z)
                        part = _make_decor_part(sid, face, "prop.wall_lantern", s_roles, size=(1, 2))
                        placed = _try_run_part_expander(
                            volume,
                            protected,
                            sid,
                            lambda pr, p=part, fr=frame: expand_large_building_part(
                                pr, p, fr, (1, 2), u0=0, v0=0, w0=0  # type: ignore[arg-type]
                            ),
                            forbidden_xz=concave_xz,
                            locked_stairs_out=locked_stairs_out,
                            constraints=constraints,
                        )
                        if placed > 0:
                            added += placed
                            plain_prop_used_xz[face].add((x, z))
                            break
                    continue

                pick_indices = sorted({1, max(0, len(cols) - 2)}) if len(cols) >= 3 else [0]
                for idx in pick_indices:
                    x, z = cols[idx]
                    if not _is_full_wall_support(volume.get(Vec3(x, bracket_y, z))):
                        continue
                    frame = _make_column_frame(face, x, lantern_v_y, z)
                    part = _make_decor_part(sid, face, "prop.wall_lantern", s_roles, size=(1, 2))
                    added += _try_run_part_expander(
                        volume,
                        protected,
                        sid,
                        lambda pr, p=part, fr=frame: expand_large_building_part(
                            pr, p, fr, (1, 2), u0=0, v0=0, w0=0  # type: ignore[arg-type]
                        ),
                        forbidden_xz=concave_xz,
                        locked_stairs_out=locked_stairs_out,
                        constraints=constraints,
                    )

    # 11. プランターボックス (1 階空き外壁の v=0、既存 prop.planter_box 再利用、無地壁面は反対側ワンポイント統合)
    if resolved.enabled("planterBox"):
        first_story = building.stories[0]
        sid = f"{building.source_id}.decor.planter_box"
        s_roles = _derive_decor_roles(
            building, first_story.roles, style=resolved.style, palette_cache=palette_cache, constraints=constraints,
        )
        soil_y = first_story.base_y + 1
        step = max(3, resolved.bay_spacing)
        for face in CARDINAL_HOSTS:
            cols = straight_by_face[face]
            if len(cols) < 2:
                continue
            is_plain = face in plain_faces
            used_cols = (
                plain_prop_used_xz.get(face, set()) | plain_bay_cols.get(face, set())
                if is_plain
                else set()
            )
            candidate_starts = (
                range(len(cols) - 2, -1, -1)
                if is_plain
                else range(1, len(cols) - 1, step)
            )
            wall_sid = f"{first_story.source_id}.walls.{face}"
            for idx in candidate_starts:
                if any(i % resolved.bay_spacing == 0 for i in (idx, idx + 1)):
                    continue
                x0, z0 = cols[idx]
                x1, z1 = cols[idx + 1]
                if is_plain and ((x0, z0) in used_cols or (x1, z1) in used_cols):
                    continue
                if abs(x1 - x0) + abs(z1 - z0) != 1:
                    continue
                if not all(
                    volume.source_id_at(Vec3(x, soil_y + 1, z)) == wall_sid
                    and _is_full_wall_support(volume.get(Vec3(x, soil_y, z)))
                    for x, z in ((x0, z0), (x1, z1))
                ):
                    continue
                frame = _make_column_frame(face, x0, soil_y, z0)
                if frame.to_world(1, 0, 0) != Vec3(x1, soil_y, z1):
                    frame = _make_column_frame(face, x1, soil_y, z1)
                    if frame.to_world(1, 0, 0) != Vec3(x0, soil_y, z0):
                        continue
                part = _make_decor_part(sid, face, "prop.planter_box", s_roles, size=(2, 2))
                placed = _try_run_part_expander(
                    volume,
                    protected,
                    sid,
                    lambda pr, p=part, fr=frame: expand_large_building_part(
                        pr, p, fr, (2, 2), u0=0, v0=0, w0=0  # type: ignore[arg-type]
                    ),
                    forbidden_xz=concave_xz,
                    locked_stairs_out=locked_stairs_out,
                    constraints=constraints,
                )
                if placed > 0:
                    added += placed
                    if is_plain:
                        plain_prop_used_xz[face].update(((x0, z0), (x1, z1)))
                        break

    # 12. 高密度縦トリム・鉛直フルーティング (d >= thresholds["wallTrim"], relief_recess 統合)
    if resolved.enabled("wallTrim"):
        sid = f"{building.source_id}.decor.wall_trim"
        for story in building.stories:
            for face in CARDINAL_HOSTS:
                wall_sid = f"{story.source_id}.walls.{face}"
                out_delta = DIRECTIONS[face]
                cols = straight_by_face[face]
                wall_rows = range(story.base_y + 1, story.base_y + story.height)
                budget = sum(volume.source_id_at(Vec3(x, y, z)) == wall_sid for x, z in cols for y in wall_rows) // 5
                for idx, (x, z) in enumerate(cols):
                    if budget == 0:
                        break
                    if idx % resolved.bay_spacing != 0:
                        continue
                    if (x, z) in concave_xz:
                        continue
                    # 無地外壁・外側空き・気密周囲支持・真裏空きセルである連続鉛直区間を抽出
                    v_segments: list[list[int]] = []
                    cur_ys: list[int] = []
                    col_frame = _make_column_frame(face, x, story.base_y + 1, z)
                    u_delta = col_frame.u_axis
                    for y in wall_rows:
                        wall_pos = Vec3(x, y, z)
                        out_pos = wall_pos + out_delta
                        back_pos = wall_pos - out_delta
                        # 左右隣接壁が 6 面 256px フル不透過なら真裏 1 列裏打ちのみで完全気密が成立する
                        if (
                            volume.source_id_at(wall_pos) == wall_sid
                            and _is_full_opaque_cell(volume, wall_pos)
                            and _is_full_opaque_cell(volume, wall_pos - u_delta)
                            and _is_full_opaque_cell(volume, wall_pos + u_delta)
                            and not _pos_in_clearances(wall_pos, protected)
                            and _is_empty_cell(volume, out_pos)
                            and (back_pos.x, back_pos.z) not in concave_xz
                            and not _pos_in_clearances(back_pos, protected)
                            and _is_empty_cell(volume, back_pos)
                        ):
                            cur_ys.append(y)
                        else:
                            if cur_ys:
                                v_segments.append(cur_ys)
                                cur_ys = []
                    if cur_ys:
                        v_segments.append(cur_ys)

                    for ys in v_segments:
                        y0 = ys[0]
                        seg_h = len(ys)
                        if seg_h > budget:
                            continue
                        # 上下端隣接も 6 面 256px フル不透過であることを確認し、真裏 1 列裏打ちで完全気密を保証
                        if not (
                            _is_full_opaque_cell(volume, Vec3(x, y0 - 1, z))
                            and _is_full_opaque_cell(volume, Vec3(x, y0 + seg_h, z))
                        ):
                            continue
                        wall_st = volume.get(Vec3(x, y0, z))
                        if wall_st is None:
                            continue
                        groove_id = _decor_variant(wall_st.id, "stairs", constraints)
                        if groove_id is None:
                            continue
                        backing_id = find_six_sided_sibling(wall_st.id) or wall_st.id
                        frame = _make_column_frame(face, x, y0, z)
                        probe = _UnitProbeVolume(volume)
                        res = relief_recess(
                            probe,  # type: ignore[arg-type]
                            frame,
                            u0=0,
                            v0=0,
                            w0=0,
                            width=1,
                            height=seg_h,
                            mode="shadow_groove",
                            groove_style="stairs",
                            groove_axis="horizontal",
                            groove_block=groove_id,
                            block=wall_st.id,
                            backing_block=backing_id,
                            auto_backing=True,
                            clearances=protected,
                            source_id=sid,
                        )
                        if res.skipped_clearance_cells:
                            continue
                        # 6 面 256px 正本判定で真裏裏打ちの気密性を保証し、余分な側面・上下裏打ちを除外
                        groove_cells = frozenset(frame.to_world(0, dv, 0) for dv in range(seg_h))
                        backing_cells = tuple(frame.to_world(0, dv, -1) for dv in range(seg_h))
                        if not all(
                            _is_full_opaque_cell(probe, bpos)  # type: ignore[arg-type]
                            for bpos in backing_cells
                        ):
                            continue
                        minimal_pending = {
                            pos: probe.pending[pos]
                            for pos in (*groove_cells, *backing_cells)
                            if pos in probe.pending
                        }
                        for pos in groove_cells & minimal_pending.keys():
                            state, source = minimal_pending[pos][:2]
                            minimal_pending[pos] = (state, source, replace(probe.attributes(pos), role="trim"))
                        # 階段頭上空間（直下 1..3 マス・近傍）および狭い室内通路（有効幅・2 マス高さ連続性）の侵食を防止
                        blocks_passage = False
                        walk_y = story.base_y + 1
                        for bpos in backing_cells:
                            # 階段頭上空間（直下 1..3 マスに階段がある全段）を保護
                            for dy in (1, 2, 3):
                                below = volume.get(bpos - Vec3(0, dy, 0))
                                if below is not None and below.id.endswith("_stairs"):
                                    blocks_passage = True
                                    break
                            if blocks_passage:
                                break
                            # 水平隣接（±1 マス × 頭上含む dy in -1..1）の階段・扉を保護
                            for hdir in CARDINAL_HOSTS:
                                hdelta = DIRECTIONS[hdir]
                                for dy in (-1, 0, 1):
                                    nbr = volume.get(bpos + hdelta + Vec3(0, dy, 0))
                                    if nbr is not None and (
                                        nbr.id.endswith("_stairs") or nbr.id.endswith("_door")
                                    ):
                                        blocks_passage = True
                                        break
                                if blocks_passage:
                                    break
                            if blocks_passage:
                                break
                            # 裏打ちのすぐ内側 (w=-2) の有効幅と 2 マス高さ通行連続性を確認
                            inner_pos = bpos - out_delta
                            if not _is_empty_cell(volume, inner_pos):
                                blocks_passage = True
                                break
                            for du in (-1, 0, 1):
                                pass_low = Vec3(
                                    inner_pos.x + u_delta.x * du,
                                    walk_y,
                                    inner_pos.z + u_delta.z * du,
                                )
                                pass_high = pass_low + Vec3(0, 1, 0)
                                if not (
                                    _is_empty_cell(volume, pass_low)
                                    and _is_empty_cell(volume, pass_high)
                                ):
                                    blocks_passage = True
                                    break
                            if blocks_passage:
                                break
                        if blocks_passage:
                            continue
                        if _can_commit_unit(
                            volume,
                            minimal_pending,
                            protected,
                            allow_overwrite=groove_cells,
                            forbidden_xz=concave_xz,
                            constraints=constraints,
                        ):
                            budget -= seg_h
                            added += _commit_unit(
                                volume,
                                minimal_pending,
                                sid,
                                locked_stairs_out=locked_stairs_out,
                                locked_positions=res.locked_stair_positions & minimal_pending.keys(),
                            )

    # 胴差しは階の境目に一段だけ置く。平屋では基壇、腰壁、軒下と高さを分ける。
    if resolved.enabled("beltCourse"):
        sid = f"{building.source_id}.decor.belt_course"
        belt_profile = (
            ProfileElement(
                dv=0,
                dw=1,
                block_shape="stairs_top",
                facing_mode="inward",
                role="belt_stairs",
            ),
        )
        belt_stories = building.stories[1:] if len(building.stories) > 1 else building.stories
        for story in belt_stories:
            s_roles = _derive_decor_roles(
                building, story.roles, style=resolved.style, palette_cache=palette_cache, constraints=constraints,
            )
            if "belt_stairs" not in s_roles:
                continue
            belt_y = story.base_y if len(building.stories) > 1 else story.base_y + 3
            if len(building.stories) == 1 and story.height < 5:
                continue
            for face in CARDINAL_HOSTS:
                out_delta = DIRECTIONS[face]
                for span in _split_straight_spans(face, straight_by_face[face]):
                    # 既存占有・クリアランス・入隅を避けた連続無地外壁サブスパンごとに掃引
                    sub_spans: list[list[tuple[int, int]]] = []
                    cur_seg: list[tuple[int, int]] = []
                    for x, z in span:
                        wall_pos = Vec3(x, belt_y, z)
                        out_pos = wall_pos + out_delta
                        if (
                            _is_full_wall_support(volume.get(wall_pos))
                            and (out_pos.x, out_pos.z) not in concave_xz
                            and not _pos_in_clearances(out_pos, protected)
                            and _is_empty_cell(volume, out_pos)
                        ):
                            cur_seg.append((x, z))
                        else:
                            if cur_seg:
                                sub_spans.append(cur_seg)
                                cur_seg = []
                    if cur_seg:
                        sub_spans.append(cur_seg)

                    for seg in sub_spans:
                        x0, z0 = seg[0]
                        frame = _make_column_frame(face, x0, belt_y, z0)
                        probe = _UnitProbeVolume(volume)
                        res = profile_sweep(
                            probe,  # type: ignore[arg-type]
                            frame,
                            belt_profile,
                            path_kind="line",
                            u0=0,
                            v0=0,
                            w0=0,
                            width=len(seg),
                            roles=s_roles,
                            clearances=protected,
                            lock_stairs=True,
                            source_id=sid,
                        )
                        if _can_commit_unit(volume, probe.pending, protected, forbidden_xz=concave_xz, constraints=constraints):
                            added += _commit_unit(
                                volume,
                                probe.pending,
                                sid,
                                locked_stairs_out=locked_stairs_out,
                                locked_positions=res.locked_stair_positions,
                            )

    # 9. 方杖 (軒下・梁直下のベイ位置、既存 joint.knee_brace 再利用)
    if resolved.enabled("kneeBrace"):
        sid = f"{building.source_id}.decor.knee_brace"
        for story in building.stories:
            if story.height < 3:
                continue
            brace_y = story.base_y + story.height - 1
            s_roles = _derive_decor_roles(
                building, story.roles, style=resolved.style, palette_cache=palette_cache, constraints=constraints,
            )
            for face in CARDINAL_HOSTS:
                cols = straight_by_face[face]
                for idx, (x, z) in enumerate(cols):
                    if idx not in (0, len(cols) - 1) and idx % resolved.bay_spacing != 0:
                        continue
                    if not (
                        _is_full_wall_support(volume.get(Vec3(x, brace_y, z)))
                        and _is_full_wall_support(volume.get(Vec3(x, brace_y - 1, z)))
                    ):
                        continue
                    frame = _make_column_frame(face, x, brace_y, z)
                    brace = s_roles.get("brace_stairs")
                    post = _decor_variant(brace, "full", constraints)
                    slab = _decor_variant(brace, "slab", constraints)
                    if post is None or slab is None:
                        continue
                    brace_roles = {**s_roles, "knee_brace_post": post, "rafter_slab": slab}
                    part = _make_decor_part(sid, face, "joint.knee_brace", brace_roles)
                    added += _try_run_part_expander(
                        volume,
                        protected,
                        sid,
                        lambda pr, p=part, fr=frame: expand_large_building_part(
                            pr, p, fr, (1, 1), u0=0, v0=0, w0=0  # type: ignore[arg-type]
                        ),
                        forbidden_xz=concave_xz,
                        locked_stairs_out=locked_stairs_out,
                        constraints=constraints,
                    )

    # 壁面の空いた区間を中央揃えの一段の幕板に使う。
    if resolved.enabled("denseBand"):
        sid = f"{building.source_id}.decor.dense_band"
        for story in building.stories:
            if story.height < 4:
                continue
            s_roles = _derive_decor_roles(
                building, story.roles, style=resolved.style, palette_cache=palette_cache, constraints=constraints,
            )
            wall = resolve_role_block(s_roles, "wall", "minecraft:stone_bricks")
            band = _select_frieze_material(wall, s_roles, constraints)
            if band is None:
                continue
            band_roles = {"band": str(band)}

            for face in CARDINAL_HOSTS:
                wall_sid = f"{story.source_id}.walls.{face}"
                out_delta = DIRECTIONS[face]
                y_range = range(story.base_y + 1, story.base_y + story.height)
                cols = straight_by_face[face]
                visible_wall_cells = sum(
                    volume.source_id_at(Vec3(x, y, z)) == wall_sid
                    for x, z in cols for y in y_range
                )
                budget = visible_wall_cells // 5
                # 軒下を残し、腰壁までの平らな壁面から帯を選ぶ。
                band_rows = range(story.base_y + 1, story.base_y + story.height - 1)
                runs_by_row = {}
                for y in band_rows:
                    supported_cols = []
                    for x, z in cols:
                        pos = Vec3(x, y, z)
                        if (
                            volume.source_id_at(pos) == wall_sid
                            and (state := volume.get(pos)) is not None
                            and state.id == wall.id
                            and _is_full_opaque_cell(volume, pos)
                            and _is_empty_cell(volume, pos + out_delta)
                            and (x, z) not in concave_xz
                            and not _pos_in_clearances(pos, protected)
                            and not volume.attributes(pos).reserved
                        ):
                            supported_cols.append((x, z))
                    runs_by_row[y] = [
                        run for run in _split_straight_spans(face, supported_cols) if len(run) >= 3
                    ]
                y = max(runs_by_row, key=lambda row: sum(map(len, runs_by_row[row])))
                for run in runs_by_row[y]:
                    if budget < 3:
                        break
                    width = min(len(run), budget)
                    x, z = run[(len(run) - width) // 2]
                    frame = _make_column_frame(face, x, y, z)
                    probe = _UnitProbeVolume(volume)
                    surface_pattern(
                        probe,  # type: ignore[arg-type]
                        frame,
                        u0=0,
                        v0=0,
                        w0=0,
                        width=width,
                        height=1,
                        pattern="band",
                        roles=band_roles,
                        primary_role="band",
                        secondary_role="band",
                        clearances=protected,
                        source_id=sid,
                    )
                    if len(probe.pending) == width and _can_commit_unit(
                        volume, probe.pending, protected,
                        allow_overwrite=frozenset(probe.pending),
                        forbidden_xz=concave_xz,
                        constraints=constraints,
                    ):
                        added += _commit_unit(
                            volume, probe.pending, sid, locked_stairs_out=locked_stairs_out,
                        )
                        budget -= width

    if locked_stairs_out is not None:
        stale = {
            pos
            for pos in locked_stairs_out
            if (st := volume.get(pos)) is None or not st.id.endswith("_stairs")
        }
        locked_stairs_out.difference_update(stale)

    return added


# ---------------------------------------------------------------------------
# 密度連動マテリアルシェーダ & 風化（Stage 4、気密保証）
# ---------------------------------------------------------------------------


def _cleanup_weather_plants_against_clearances(
    volume: BlockVolume,
    before_positions: set[Vec3],
    protected: Sequence[AABB],
    decor_weather_sid: str,
) -> None:
    """風化で新規追加されたツタ・草からクリアランス干渉・支持喪失セルを安全除去し sourceId を付与する。"""
    added_plants: list[Vec3] = []
    for pos, state in list(volume):
        if pos in before_positions:
            continue
        name = state.id.partition(":")[2]
        if name in ("vine", "short_grass", "fern"):
            added_plants.append(pos)

    if not added_plants:
        return

    # 1. クリアランス内または開口直近の追加植物を除去
    removed: set[Vec3] = set()
    for pos in added_plants:
        if _pos_in_clearances(pos, protected):
            volume.delete(pos)
            removed.add(pos)

    # 2. 残ったツタに有効な壁面または直上ツタ支持があるか上から下へ連鎖検証
    remaining_vines = sorted(
        (p for p in added_plants if p not in removed and (st := volume.get(p)) is not None and st.id == "minecraft:vine"),
        key=lambda v: (-v.y, v.z, v.x),
    )
    for pos in remaining_vines:
        state = volume.get(pos)
        if state is None:
            continue
        above = volume.get(pos + Vec3(0, 1, 0))
        valid = False
        for face in ("north", "south", "east", "west", "up"):
            if state.get(face) != "true":
                continue
            if face != "up" and above is not None and above.id == "minecraft:vine" and above.get(face) == "true":
                valid = True
                break
            nbr = volume.get(pos + DIRECTIONS[face])
            if _is_full_wall_support(nbr):
                valid = True
                break
        if not valid:
            volume.delete(pos)
            removed.add(pos)

    # 3. 生存確定した新規植物セルに予約 sourceId を付与
    for pos in added_plants:
        if pos in removed:
            continue
        state = volume.get(pos)
        if state is not None:
            volume.set(pos, state, volume.attributes(pos), source_id=decor_weather_sid)


def _belongs_to_building(source_id: str | None, building_source_id: str) -> bool:
    """セルの ``sourceId`` が指定建物（自動装飾含む）に属するか判定する。"""
    if source_id is None:
        return False
    return source_id == building_source_id or source_id.startswith(f"{building_source_id}.")


def apply_building_density_shader_and_weather(
    volume: BlockVolume,
    normalized: NormalizedIR,
    resolved_by_building: Mapping[str, ResolvedBuildingDecoration],
    clearances: Sequence[ClearanceReservation],
    physical_shapes: Mapping[str, BlockPhysicalShape],
    *,
    palette_shaders_by_building: Mapping[str, MaterialShader] | None = None,
    constraints: PlacementConstraints | None = None,
) -> None:
    """``palette`` / ``decoration_density`` に基づくシェーダ混色と風化を建物単位の局所領域へ適用する。

    Stage 4 シェーダ優先順位:
    1. 明示 ``normalized.material_shader``（呼び出し元で適用済み、ここではスキップ）
    2. ``palette`` 由来の動的 ``ResolvedPalette.to_material_shader()``（``decorationDensity`` 指定時は空間ブレンド連動）
    3. 既存テーマプリセットシェーダ
    """
    pal_shaders = palette_shaders_by_building or {}
    if not resolved_by_building and not pal_shaders:
        return

    presets_raw = load_building_presets()

    # 対象棟に属するセルだけを 1 パスで棟別に振り分け、他棟への干渉および全体コピー反復を防ぐ
    active_building_sids: set[str] = set()
    for b in normalized.buildings:
        r = resolved_by_building.get(b.id)
        has_density = r is not None and r.density > 0.0
        has_pal_shader = (
            normalized.material_shader is None
            and b.id in pal_shaders
            and (r is None or (r.density > 0.0 and r.shader_mix > 0.0))
        )
        if has_density or has_pal_shader:
            active_building_sids.add(b.source_id)
    if not active_building_sids:
        return

    sorted_building_sids = tuple(
        sorted((b.source_id for b in normalized.buildings), key=len, reverse=True)
    )
    cells_by_building: dict[str, list[Vec3]] = {sid: [] for sid in active_building_sids}
    for pos, _ in volume:
        cell_sid = volume.source_id_at(pos)
        if cell_sid is None:
            continue
        owner_sid: str | None = None
        for b_sid in sorted_building_sids:
            if _belongs_to_building(cell_sid, b_sid):
                owner_sid = b_sid
                break
        if owner_sid is None:
            continue
        bucket = cells_by_building.get(owner_sid)
        if bucket is not None:
            bucket.append(pos)

    for building in normalized.buildings:
        if building.source_id not in active_building_sids:
            continue
        resolved = resolved_by_building.get(building.id)
        pal_shader = pal_shaders.get(building.id)
        b_cells = cells_by_building.get(building.source_id)
        if not b_cells:
            continue

        preset_entry = presets_raw.get(resolved.shader_preset) if resolved is not None else None
        protected = _collect_protected_clearances(building, clearances)
        ground_y = building.base_y

        # 対象棟のセルのみを格納した局所ボリュームを構築
        local_vol = BlockVolume()
        decor_prefix = f"{building.source_id}.decor."
        explicit_decor_sources = {
            part.source_id
            for scope in (*building.stories, building.roof)
            if scope is not None
            for part in scope.parts
            if part.part_type.startswith("decor.")
        }
        decor_cells: set[Vec3] = set()
        for pos in b_cells:
            st = volume.get(pos)
            sid = volume.source_id_at(pos)
            if st is not None:
                local_vol.set(pos, st, volume.attributes(pos), source_id=sid)
            if sid is not None and (sid.startswith(decor_prefix) or sid in explicit_decor_sources):
                decor_cells.add(pos)

        # 1. 空間相関 MaterialShader（palette 由来シェーダ > テーマプリセット、decorationDensity 指定時は空間ブレンド連動）
        if normalized.material_shader is None:
            shader_to_apply: MaterialShader | None = None
            eff_shader_mix = 0.0
            if pal_shader is not None:
                shader_to_apply = pal_shader
                eff_shader_mix = 1.0 if resolved is None else resolved.shader_mix
            elif resolved is not None and preset_entry is not None and resolved.shader_mix > 0.0:
                shader_to_apply, _ = load_building_shader_preset(resolved.shader_preset)
                eff_shader_mix = resolved.shader_mix

            if shader_to_apply is not None and eff_shader_mix > 0.0:
                # 幾何装飾で選んだ材質と木目は、密度連動の自動シェーダから保護する。
                if eff_shader_mix >= 0.999:
                    apply_material_shader(
                        local_vol,
                        shader_to_apply,
                        seed=0,
                        ground_height=ground_y,
                        clearances=clearances,
                        constraints=constraints,
                    )
                    for pos in b_cells:
                        new_st = local_vol.get(pos)
                        orig_st = volume.get(pos)
                        if new_st == orig_st:
                            continue
                        if pos in decor_cells:
                            if orig_st is not None:
                                local_vol.set(
                                    pos, orig_st, volume.attributes(pos), source_id=volume.source_id_at(pos),
                                )
                        elif new_st is not None:
                            volume.set(
                                pos,
                                new_st,
                                volume.attributes(pos),
                                source_id=volume.source_id_at(pos),
                            )
                else:
                    shader_vol = BlockVolume()
                    for pos in b_cells:
                        st = local_vol.get(pos)
                        if st is not None:
                            shader_vol.set(
                                pos, st, local_vol.attributes(pos), source_id=local_vol.source_id_at(pos)
                            )
                    apply_material_shader(
                        shader_vol,
                        shader_to_apply,
                        seed=0,
                        ground_height=ground_y,
                        clearances=clearances,
                        constraints=constraints,
                    )
                    diff_positions = [
                        pos for pos in b_cells
                        if pos not in decor_cells and local_vol.get(pos) != shader_vol.get(pos)
                    ]
                    if diff_positions:
                        xs = np.array([p.x for p in diff_positions], dtype=np.float32)
                        ys = np.array([p.y for p in diff_positions], dtype=np.float32)
                        zs = np.array([p.z for p in diff_positions], dtype=np.float32)
                        blend_u = _spatial_fbm_unit(
                            xs, ys, zs, seed=0xD3C0, wavelength=9.0, octaves=2
                        )
                        for pos, u_val in zip(diff_positions, blend_u.tolist(), strict=True):
                            new_st = shader_vol.get(pos)
                            if new_st is None:
                                continue
                            orig_st = local_vol.get(pos)
                            orig_attr = local_vol.attributes(pos)
                            if u_val >= eff_shader_mix and not (
                                orig_attr.axis_auto
                                and orig_st is not None
                                and (
                                    new_st.id == orig_st.id
                                    or find_six_sided_sibling(orig_st.id) == new_st.id
                                )
                            ):
                                continue
                            sid = local_vol.source_id_at(pos)
                            local_vol.set(pos, new_st, orig_attr, source_id=sid)
                            volume.set(pos, new_st, orig_attr, source_id=sid)

        # 2. 空間相関風化（missing_blocks=0.0 固定で外皮気密保証、対象棟のみ適用）
        if (
            normalized.weathering is None
            and resolved is not None
            and preset_entry is not None
            and resolved.weathering_scale > 0.0
        ):
            scaling = preset_entry.get("decorationScaling", {})
            base_weather = copy.deepcopy(preset_entry.get("weathering", {}))
            w_scale = resolved.weathering_scale
            lock_missing = bool(scaling.get("lockMissingBlocksZero", True))
            max_veg = float(scaling.get("maxVegetation", 0.65))
            moss_scale = float(scaling.get("mossScale", 1.0))
            crack_scale = float(scaling.get("crackScale", 1.0))

            scaled_weather = copy.deepcopy(base_weather)
            scaled_weather["age"] = min(1.0, float(base_weather.get("age", 0.3)) * w_scale)
            if "moss" in scaled_weather and isinstance(scaled_weather["moss"], dict):
                scaled_weather["moss"]["amount"] = min(
                    1.0, float(scaled_weather["moss"].get("amount", 0.0)) * moss_scale * w_scale
                )
            if "cracks" in scaled_weather and isinstance(scaled_weather["cracks"], dict):
                scaled_weather["cracks"]["amount"] = min(
                    1.0, float(scaled_weather["cracks"].get("amount", 0.0)) * crack_scale * w_scale
                )
            if "oxidation" in scaled_weather and isinstance(scaled_weather["oxidation"], dict):
                scaled_weather["oxidation"]["amount"] = min(
                    1.0, float(scaled_weather["oxidation"].get("amount", 0.0)) * w_scale
                )
            if lock_missing:
                scaled_weather["missing_blocks"] = 0.0
            scaled_weather["vegetation"] = min(
                max_veg, float(base_weather.get("vegetation", 0.0)) * w_scale
            )

            before_positions = set(b_cells)
            apply_weather(
                local_vol,
                seed=0,
                config=scaled_weather,
                ground_height=ground_y,
                randomness=0.0,
                physical_shapes=physical_shapes,
                constraints=constraints,
            )
            # 元 volume で他棟ブロックが既占有のセルへ新規植物が重なる場合は除去
            for pos, _ in list(local_vol):
                if pos not in before_positions and not _is_empty_cell(volume, pos):
                    local_vol.delete(pos)

            decor_weather_sid = f"{building.source_id}.decor.weather"
            _cleanup_weather_plants_against_clearances(
                local_vol,
                before_positions,
                protected,
                decor_weather_sid,
            )

            # 対象棟の更新セルと新規植物セルだけを全体 volume へ反映
            for pos, st in local_vol:
                if pos in before_positions:
                    if pos not in decor_cells and st != volume.get(pos):
                        volume.set(
                            pos,
                            st,
                            volume.attributes(pos),
                            source_id=volume.source_id_at(pos),
                        )
                elif _is_empty_cell(volume, pos):
                    volume.set(pos, st, local_vol.attributes(pos), source_id=decor_weather_sid)


# ---------------------------------------------------------------------------
# 地形向け空間相関地表装飾（絶対世界座標 (wx, wz) 純関数）
# ---------------------------------------------------------------------------


def _hash_grid_2d_unit(
    wx: np.ndarray,
    wz: np.ndarray,
    seed: int,
    salt: int,
) -> np.ndarray:
    """絶対世界座標配列 ``(wx, wz)`` から決定論的 ``[0, 1)`` float32 配列を算出する。"""
    mask64 = np.uint64(0xFFFFFFFFFFFFFFFF)
    c1 = np.uint64(0x9E3779B97F4A7C15)
    c2 = np.uint64(0xBF58476D1CE4E5B9)
    c3 = np.uint64(0x94D049BB133111EB)

    def _mix(v: np.ndarray) -> np.ndarray:
        z = (v + c1) & mask64
        z = ((z ^ (z >> np.uint64(30))) * c2) & mask64
        z = ((z ^ (z >> np.uint64(27))) * c3) & mask64
        return (z ^ (z >> np.uint64(31))) & mask64

    base = np.uint64((int(seed) ^ int(salt)) & 0xFFFFFFFFFFFFFFFF)
    h = _mix(np.full(wx.shape, base, dtype=np.uint64))
    h = _mix(h ^ (wx.astype(np.int64).astype(np.uint64)))
    h = _mix(h ^ (wz.astype(np.int64).astype(np.uint64)))
    return ((h & np.uint64(0xFFFFFF)).astype(np.float32) / np.float32(0x1000000)).astype(
        np.float32, copy=False
    )


def compute_surface_decor_masks(
    origin_x: int,
    origin_z: int,
    size_x: int,
    size_z: int,
    seed: int,
    *,
    valid_support: np.ndarray,
    is_soil_surface: np.ndarray,
    is_rocky_or_shore: np.ndarray,
    flora_rate: float,
    pebble_rate: float,
    boulder_rate: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """絶対世界座標 ``(wx, wz)`` 純関数で空間相関地表装飾マスクとパレット選択値 ``pick_u`` を算出する。

    Returns:
        ``(flora_mask, pebble_mask, boulder_mask, pick_u)``（すべて shape ``(size_z, size_x)``）
    """
    from worldforge.ir.terrain import fbm_2d

    shape = (size_z, size_x)
    empty = np.zeros(shape, dtype=bool)
    if flora_rate <= 0.0 and pebble_rate <= 0.0 and boulder_rate <= 0.0:
        return empty, empty.copy(), empty.copy(), np.zeros(shape, dtype=np.float32)

    xs_i = np.arange(size_x, dtype=np.int64) + int(origin_x)
    zs_i = np.arange(size_z, dtype=np.int64) + int(origin_z)
    gx_i, gz_i = np.meshgrid(xs_i, zs_i)
    gx_f = gx_i.astype(np.float32)
    gz_f = gz_i.astype(np.float32)

    def _correlated_score(fbm_salt: int, hash_salt: int, wavelength: float, cluster_w: float) -> np.ndarray:
        raw = fbm_2d(gx_f, gz_f, int(seed) + fbm_salt, octaves=2, wavelength=wavelength)
        cluster = (0.5 * (1.0 + np.tanh(raw * 2.2))).astype(np.float32)
        jitter = _hash_grid_2d_unit(gx_i, gz_i, seed, hash_salt)
        # 空間クラスタに偏らせつつ [0, 1) で rate に比例して単調増加するスコア
        return np.clip(cluster_w * cluster + (1.0 - cluster_w) * jitter, 0.0, 0.999999).astype(
            np.float32, copy=False
        )

    boulder_mask = empty.copy()
    if boulder_rate > 0.0:
        b_score = _correlated_score(7103, 0xB01D, wavelength=12.0, cluster_w=0.40)
        b_eff = np.where(is_rocky_or_shore, boulder_rate * 1.25, boulder_rate * 0.75).astype(np.float32)
        boulder_mask = valid_support & (b_score < b_eff)

    pebble_mask = empty.copy()
    if pebble_rate > 0.0:
        p_score = _correlated_score(7207, 0x9EB1, wavelength=10.0, cluster_w=0.45)
        p_eff = np.where(is_rocky_or_shore, pebble_rate * 1.30, pebble_rate * 0.55).astype(np.float32)
        pebble_mask = valid_support & (~boulder_mask) & (p_score < p_eff)

    flora_mask = empty.copy()
    if flora_rate > 0.0:
        f_score = _correlated_score(7309, 0xF10A, wavelength=10.0, cluster_w=0.50)
        flora_mask = valid_support & (~boulder_mask) & (~pebble_mask) & is_soil_surface & (f_score < flora_rate)

    pick_u = _hash_grid_2d_unit(gx_i, gz_i, seed, 0x91CC)
    return flora_mask, pebble_mask, boulder_mask, pick_u
