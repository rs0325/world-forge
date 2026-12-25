"""Authoring IR 正規化器、不変 sourceId 発番、および統一局所座標 (u, v, w) 変換。"""

from __future__ import annotations

import copy
import re
from collections.abc import Mapping, MutableMapping
from typing import Any

from worldforge.ir.compound_roof import RoofWing, wing_footprint
from worldforge.ir.parts import resolve_part_template
from worldforge.ir.schema import (
    AUTHORING_IR_VERSION,
    NORMALIZED_IR_VERSION,
    ChimneySpec,
    CompositionSpec,
    LocalFrame,
    NormalizedBuilding,
    NormalizedIR,
    NormalizedPart,
    NormalizedRoof,
    NormalizedStory,
    PlinthSpec,
    SecondaryMassSpec,
    load_parts_catalog,
)
from worldforge.model.errors import WorldForgeError
from worldforge.model.transform import DIRECTIONS, Transform
from worldforge.model.vec import Vec3

CARDINAL_HOSTS = ("north", "south", "east", "west")
HORIZONTAL_HOSTS = ("floor", "ceiling")
ALL_HOSTS = (*CARDINAL_HOSTS, *HORIZONTAL_HOSTS, "eaves", "gable")
SUPPORTED_ROOF_TYPES = ("gable", "hip", "gable_multi", "irimoya")
SUPPORTED_ROOF_PITCHES = ("standard", "steep", "shallow")
SUPPORTED_ROOF_PROFILES = ("linear", "curved")
SUPPORTED_RIDGE_STYLES = ("auto", "beam_and_cap", "compact_slab")
SUPPORTED_SECONDARY_MASS_KINDS = ("lean_to", "porch", "bay_projection")
SUPPORTED_CHIMNEY_FACES = (*CARDINAL_HOSTS, "interior")

# 基準方位 south (+Z) から各方位への Y 軸時計回り回転角（度）
_FACING_ROTATION_DEG: dict[str, int] = {
    "south": 0,
    "west": 90,
    "north": 180,
    "east": 270,
}

_TRAILING_SEQ_RE = re.compile(r"_(\d+)$")


def _cross(a: Vec3, b: Vec3) -> Vec3:
    return Vec3(
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x,
    )


def make_wall_frame(
    host: str,
    origin_xz: tuple[int, int],
    size_wd: tuple[int, int],
    wall_base_y: int,
) -> LocalFrame:
    """壁面・軒面ホスト（north/south/east/west）の統一局所座標フレームを返す。

    規約: ``v = +Y``, ``w = 外向き法線``, ``u = v × w``（屋外正対時の左→右）。
    ``w > 0`` が屋外突出、``w < 0`` が壁内後退。
    """
    if host not in CARDINAL_HOSTS:
        raise WorldForgeError(f"壁面ホストは north/south/east/west のいずれかが必要です: {host!r}")
    ox, oz = origin_xz
    width, depth = size_wd
    x_min, x_max = ox, ox + width - 1
    z_min, z_max = oz, oz + depth - 1

    w_axis = DIRECTIONS[host]
    v_axis = Vec3(0, 1, 0)
    u_axis = _cross(v_axis, w_axis)

    if host == "south":
        origin = Vec3(x_min, wall_base_y, z_max)
    elif host == "north":
        origin = Vec3(x_max, wall_base_y, z_min)
    elif host == "east":
        origin = Vec3(x_max, wall_base_y, z_max)
    else:  # west
        origin = Vec3(x_min, wall_base_y, z_min)

    state_transform = Transform.rotation(_FACING_ROTATION_DEG[host], Vec3(0, 0, 0))
    return LocalFrame(
        host=host,
        origin=origin,
        u_axis=u_axis,
        v_axis=v_axis,
        w_axis=w_axis,
        state_transform=state_transform,
    )


def make_horizontal_frame(
    host: str,
    facing: str,
    origin_xz: tuple[int, int],
    size_wd: tuple[int, int],
    surface_y: int,
) -> LocalFrame:
    """水平面ホスト（floor: ``w = +Y``, ceiling: ``w = -Y``）の統一局所座標フレームを返す。

    親 ``Building.facing`` の方位ベクトル ``f`` から ``v = -f``, ``u = v × w`` を一意決定し、
    外積ゼロ特異点を防ぐ。
    """
    if host not in HORIZONTAL_HOSTS:
        raise WorldForgeError(f"水平面ホストは floor/ceiling のいずれかが必要です: {host!r}")
    if facing not in CARDINAL_HOSTS:
        raise WorldForgeError(f"facing は north/south/east/west のいずれかが必要です: {facing!r}")

    ox, oz = origin_xz
    width, depth = size_wd
    x_min, x_max = ox, ox + width - 1
    z_min, z_max = oz, oz + depth - 1

    w_axis = Vec3(0, 1, 0) if host == "floor" else Vec3(0, -1, 0)
    f_vec = DIRECTIONS[facing]
    v_axis = -f_vec
    u_axis = _cross(v_axis, w_axis)

    origin_x = x_min if (u_axis.x > 0 or v_axis.x > 0) else x_max
    origin_z = z_min if (u_axis.z > 0 or v_axis.z > 0) else z_max
    origin = Vec3(origin_x, surface_y, origin_z)

    # 水平面部品は上下 (+Y) を維持したまま親 facing に合わせて水平回転する
    state_transform = Transform.rotation(_FACING_ROTATION_DEG[facing], Vec3(0, 0, 0))
    return LocalFrame(
        host=host,
        origin=origin,
        u_axis=u_axis,
        v_axis=v_axis,
        w_axis=w_axis,
        state_transform=state_transform,
    )


def wall_host_span(host: str, size_wd: tuple[int, int], wall_height: int) -> tuple[int, int]:
    """壁面ホストの有効 ``(u幅, v高さ)`` を返す。"""
    width, depth = size_wd
    if host in ("north", "south"):
        return (width, wall_height)
    if host in ("east", "west"):
        return (depth, wall_height)
    raise WorldForgeError(f"壁面ホストではありません: {host!r}")


def horizontal_host_span(facing: str, size_wd: tuple[int, int]) -> tuple[int, int]:
    """水平面ホストの有効 ``(u幅, v奥行)`` を返す。"""
    width, depth = size_wd
    if facing in ("north", "south"):
        return (width, depth)
    return (depth, width)


class _PartIdAllocator:
    """BuildState / next_part_seq マップの双方を透過的に扱う不変 sourceId 発番器。"""

    def __init__(
        self,
        state_store: Any | None,
        seed_seq: Mapping[str, int] | None = None,
    ) -> None:
        self._state_store = state_store
        if state_store is not None and hasattr(state_store, "next_part_seq"):
            self._seq_map: MutableMapping[str, int] = state_store.next_part_seq
        elif isinstance(state_store, MutableMapping):
            self._seq_map = state_store
        else:
            self._seq_map = {}
        if seed_seq:
            for scope, seq in seed_seq.items():
                if seq > self._seq_map.get(scope, 0):
                    self._seq_map[scope] = int(seq)

    def observe(self, parent_path: str, source_id: str) -> None:
        """既存 sourceId の連番を観測し、後続発番との衝突を防ぐ。"""
        prefix = f"{parent_path}." if parent_path else ""
        if prefix and not source_id.startswith(prefix):
            return
        match = _TRAILING_SEQ_RE.search(source_id)
        if match is None:
            return
        seq = int(match.group(1))
        if seq > self._seq_map.get(parent_path, 0):
            self._seq_map[parent_path] = seq

    def allocate(self, parent_path: str, short_type: str) -> str:
        if self._state_store is not None:
            if hasattr(self._state_store, "allocate_part_id"):
                return str(self._state_store.allocate_part_id(parent_path, short_type))
            if hasattr(self._state_store, "allocate_source_id"):
                return str(self._state_store.allocate_source_id(parent_path, short_type))
        seq = self._seq_map.get(parent_path, 0) + 1
        self._seq_map[parent_path] = seq
        return f"{parent_path}.{short_type}_{seq}" if parent_path else f"{short_type}_{seq}"

    def snapshot(self) -> dict[str, int]:
        return {str(k): int(v) for k, v in self._seq_map.items()}


def _merge_roles(base: Mapping[str, str], override: Mapping[str, Any] | None) -> dict[str, str]:
    merged = dict(base)
    if not override:
        return merged
    for key, value in override.items():
        val_str = str(value)
        # 役割の別名参照（例: glazing -> tinted_pane）を既定ロール辞書から解決する
        merged[str(key)] = merged.get(val_str, val_str)
    return merged


def _short_type_of(part_type: str, catalog_parts: Mapping[str, Any]) -> str:
    spec = catalog_parts.get(part_type)
    if isinstance(spec, Mapping) and "shortType" in spec:
        return str(spec["shortType"])
    return part_type.rsplit(".", 1)[-1]


def _validate_unique_source_ids(ir: NormalizedIR) -> None:
    """建物・階層・屋根・全部品の sourceId が一意であることを検証する。"""
    seen: set[str] = set()

    def _register(source_id: str) -> None:
        if source_id in seen:
            raise WorldForgeError(f"sourceId が重複しています: {source_id!r}")
        seen.add(source_id)

    for building in ir.buildings:
        _register(building.source_id)
        for story in building.stories:
            _register(story.source_id)
            for part in story.parts:
                _register(part.source_id)
        if building.roof is not None:
            _register(building.roof.source_id)
            for part in building.roof.parts:
                _register(part.source_id)


def _index_existing_parts(
    existing_ir: NormalizedIR | Mapping[str, Any] | None,
) -> dict[str, list[NormalizedPart]]:
    """既存 NormalizedIR から親スコープ別の既存部品一覧を構築する。"""
    if existing_ir is None:
        return {}
    resolved = existing_ir if isinstance(existing_ir, NormalizedIR) else NormalizedIR.from_dict(existing_ir)
    by_scope: dict[str, list[NormalizedPart]] = {}
    for building in resolved.buildings:
        for story in building.stories:
            by_scope[story.source_id] = list(story.parts)
        if building.roof is not None:
            by_scope[building.roof.source_id] = list(building.roof.parts)
    return by_scope


def _match_existing_source_id(
    raw: Mapping[str, Any],
    *,
    inherited_roles: Mapping[str, str],
    candidates: list[NormalizedPart],
    claimed_ids: set[str],
) -> str | None:
    """ID 省略部品を同一スコープの未割当既存部品と決定論的に照合して既存 sourceId を返す。"""
    if not candidates:
        return None
    host = str(raw["host"])
    part_type = str(raw["type"])
    u = int(raw["u"]) if raw.get("u") is not None else None
    v = int(raw["v"]) if raw.get("v") is not None else None
    w = int(raw.get("w", 0))
    size_raw = raw.get("size")
    size = (int(size_raw[0]), int(size_raw[1])) if size_raw is not None and len(size_raw) == 2 else None
    roles = _merge_roles(inherited_roles, raw.get("roles"))
    props = dict(raw.get("props", {}))

    # 1. 全属性一致を最優先
    for existing in candidates:
        if existing.source_id in claimed_ids:
            continue
        if (
            existing.host == host
            and existing.part_type == part_type
            and existing.u == u
            and existing.v == v
            and existing.w == w
            and existing.size == size
            and existing.roles == roles
            and existing.props == props
        ):
            claimed_ids.add(existing.source_id)
            return existing.source_id

    # 2. 同一配置・同一タイプ（size/roles/props のみ変更された既存部品）を次点で保持
    for existing in candidates:
        if existing.source_id in claimed_ids:
            continue
        if (
            existing.host == host
            and existing.part_type == part_type
            and existing.u == u
            and existing.v == v
            and existing.w == w
        ):
            claimed_ids.add(existing.source_id)
            return existing.source_id

    return None


def _normalize_part(
    raw: Mapping[str, Any],
    *,
    parent_path: str,
    inherited_roles: Mapping[str, str],
    catalog_parts: Mapping[str, Any],
    allocator: _PartIdAllocator,
    existing_candidates: list[NormalizedPart] = (),  # type: ignore[assignment]
    claimed_ids: set[str] | None = None,
) -> NormalizedPart:
    host = str(raw["host"])
    if host not in ALL_HOSTS:
        raise WorldForgeError(f"未対応の host です: {host!r}")
    part_type = str(raw["type"])
    spec = catalog_parts.get(part_type)
    if not isinstance(spec, Mapping):
        raise WorldForgeError(f"未知の建築部品タイプです: {part_type!r}")

    allowed_hosts = spec.get("allowedHosts", ())
    if allowed_hosts and host not in allowed_hosts:
        raise WorldForgeError(
            f"部品 {part_type!r} は host={host!r} に配置できません（許可: {list(allowed_hosts)}）"
        )

    part_id = raw.get("id")
    explicit_source_id = raw.get("sourceId")
    if explicit_source_id:
        source_id = str(explicit_source_id)
        allocator.observe(parent_path, source_id)
    elif part_id:
        source_id = f"{parent_path}.{part_id}"
        allocator.observe(parent_path, source_id)
    else:
        matched_id = (
            _match_existing_source_id(
                raw,
                inherited_roles=inherited_roles,
                candidates=list(existing_candidates),
                claimed_ids=claimed_ids if claimed_ids is not None else set(),
            )
            if existing_candidates
            else None
        )
        if matched_id is not None:
            source_id = matched_id
            allocator.observe(parent_path, source_id)
        else:
            short_type = _short_type_of(part_type, catalog_parts)
            source_id = allocator.allocate(parent_path, short_type)

    size_raw = raw.get("size")
    size: tuple[int, int] | None = None
    if size_raw is not None:
        if len(size_raw) != 2 or int(size_raw[0]) < 1 or int(size_raw[1]) < 1:
            raise WorldForgeError(f"部品 {source_id} の size は正整数2要素が必要です: {size_raw!r}")
        size = (int(size_raw[0]), int(size_raw[1]))

    roles = _merge_roles(inherited_roles, raw.get("roles"))
    raw_min_d = raw.get("minDensity", raw.get("min_density"))
    min_density: float | None = None
    if raw_min_d is not None:
        from worldforge.ir.decoration import validate_decoration_density

        min_density = validate_decoration_density(raw_min_d, f"部品 {source_id} の minDensity")
    return NormalizedPart(
        source_id=source_id,
        id=str(part_id) if part_id is not None else None,
        host=host,
        part_type=part_type,
        u=int(raw["u"]) if raw.get("u") is not None else None,
        v=int(raw["v"]) if raw.get("v") is not None else None,
        w=int(raw.get("w", 0)),
        size=size,
        roles=roles,
        props=dict(raw.get("props", {})),
        structural=bool(spec.get("structural", False)),
        stage=str(spec.get("stage", "openings_trims")),
        min_density=min_density,
    )


def _infer_entry_anchor(
    origin_xz: tuple[int, int],
    base_y: int,
    size_wd: tuple[int, int],
    facing: str,
    stories: tuple[NormalizedStory, ...],
) -> Vec3:
    """entryAnchor 未指定時、1階玄関扉または正面壁中央から自動算出する。"""
    if stories:
        first_story = stories[0]
        for part in first_story.parts:
            if (
                part.part_type in ("opening.framed_door", "opening.portico_entry")
                and part.host in CARDINAL_HOSTS
            ):
                frame = make_wall_frame(part.host, origin_xz, size_wd, first_story.base_y + 1)
                span_u, _ = wall_host_span(part.host, size_wd, max(1, first_story.height - 1))
                default_w = 3 if part.part_type == "opening.portico_entry" else 1
                eff_w = min(part.size[0] if part.size is not None else default_w, max(1, span_u))
                u0 = part.u if part.u is not None else max(0, (span_u - eff_w) // 2)
                u = u0 + eff_w // 2
                v = part.v if part.v is not None else 0
                return frame.to_world(u, v, part.w)
    frame = make_wall_frame(facing, origin_xz, size_wd, base_y + 1)
    span_u, _ = wall_host_span(facing, size_wd, 1)
    return frame.to_world(span_u // 2, 0, 0)


def _wing_pair(raw: Mapping[str, Any], pair: str, a: str, b: str) -> tuple[int, int]:
    values = raw.get(pair, (raw.get(a), raw.get(b)))
    if (pair in raw and (a in raw or b in raw)) or not (
        isinstance(values, (list, tuple)) and len(values) == 2 and all(type(n) is int for n in values)
    ):
        raise WorldForgeError(f"屋根 wing には {pair} または {a}, {b} の整数2要素が必要です")
    return values[0], values[1]


def building_wings(building: NormalizedBuilding) -> tuple[RoofWing, ...]:
    """屋根と躯体で共有する翼を返す。省略時は建物の矩形を使う。"""
    if building.roof and building.roof.wings:
        return tuple(
            RoofWing(w["x0"], w["z0"], w["width"], w["depth"], axis=w.get("axis"),
                     overhang=w.get("overhang"), wing_id=w.get("wingId", ""), pitch=w.get("pitch"))
            for w in building.roof.wings
        )
    return (RoofWing(*building.origin, *building.size, axis=building.roof.axis if building.roof else None, wing_id=building.id),)


def _validate_wing_parts(building: NormalizedBuilding, catalog: Mapping[str, Any]) -> None:
    roof = building.roof
    if not roof or not roof.wings:
        return
    mask = wing_footprint(building_wings(building))
    eaves = ("north", "south") if roof.axis == "x" else ("east", "west")
    gables = ("east", "west") if roof.axis == "x" else ("north", "south")
    for scope in (*building.stories, roof):
        for part in scope.parts:
            hosts = {"eaves": eaves, "gable": gables}.get(part.host, (part.host,))
            for host in hosts:
                horizontal = host in HORIZONTAL_HOSTS
                if horizontal:
                    frame = make_horizontal_frame(host, building.facing, building.origin, building.size, 0)
                    span = horizontal_host_span(building.facing, building.size)
                else:
                    frame = make_wall_frame(host, building.origin, building.size, 0)
                    span = wall_host_span(host, building.size, 1 if scope is roof else scope.height - 1)
                _, (width, depth), _ = resolve_part_template(part, span, catalog)
                starts = (part.u if part.u is not None else (span[0] - width) // 2,)
                if part.host in ("eaves", "gable") and part.u is None:
                    starts = (0, span[0] // 2, span[0] - 1)
                v = part.v if part.v is not None else span[1] // 2
                for start in starts:
                    for u in range(start, start + width):
                        for offset in range(depth if horizontal else 1):
                            pos = frame.to_world(u, v + offset, 0)
                            outside = pos + frame.w_axis
                            if (pos.x, pos.z) not in mask or (not horizontal and (outside.x, outside.z) in mask):
                                raise WorldForgeError(f"部品 {part.source_id} の配置先が翼のホスト範囲外です")


def normalize_authoring_ir(
    ir_data: Mapping[str, Any] | NormalizedIR,
    *,
    state_store: Any | None = None,
    catalog: Mapping[str, Any] | None = None,
    existing_ir: NormalizedIR | Mapping[str, Any] | None = None,
) -> NormalizedIR:
    """簡潔入力 Authoring IR（または正規化 IR 辞書）を内部8層正規化 IR へ補完・変換する。

    - ``style`` プリセットから材質役割と既定屋根仕様を自動補完する。
    - ``id`` / ``sourceId`` 未指定の部品ノードには ``state_store`` の親別単調増加カウンタで
      不変 ``sourceId`` を確定し、既存 ``sourceId`` は絶対に再採番しない。
    - ``existing_ir`` が与えられた場合、既存ビルド更新時に同一部品の確定 ``sourceId`` を
      保持し、新規部品のみ ``next_part_seq`` から採番する。
    """
    if isinstance(ir_data, NormalizedIR):
        _validate_unique_source_ids(ir_data)
        return ir_data

    resolved_catalog = catalog if catalog is not None else load_parts_catalog()
    ir_version = str(ir_data.get("irVersion", AUTHORING_IR_VERSION))
    if ir_version == NORMALIZED_IR_VERSION:
        parsed = NormalizedIR.from_dict(ir_data)
        _validate_unique_source_ids(parsed)
        return parsed
    if ir_version != AUTHORING_IR_VERSION:
        raise WorldForgeError(f"未対応の irVersion です: {ir_version!r}")

    style = str(ir_data.get("style", "medieval_cottage"))
    styles = resolved_catalog.get("styles", {})
    if style not in styles:
        raise WorldForgeError(f"未知の style プリセットです: {style!r}")
    style_preset = styles[style]
    catalog_parts = resolved_catalog.get("parts", {})

    global_roles = _merge_roles(style_preset.get("roles", {}), ir_data.get("roles"))
    allocator = _PartIdAllocator(state_store, seed_seq=ir_data.get("nextPartSeq"))
    existing_by_scope = _index_existing_parts(existing_ir)

    raw_buildings = ir_data.get("buildings")
    if not isinstance(raw_buildings, list) or not raw_buildings:
        raise WorldForgeError("buildings は 1 件以上の配列である必要があります")

    buildings: list[NormalizedBuilding] = []
    seen_building_ids: set[str] = set()
    for raw_b in raw_buildings:
        b_id = str(raw_b["id"])
        if b_id in seen_building_ids:
            raise WorldForgeError(f"建物 id が重複しています: {b_id!r}")
        seen_building_ids.add(b_id)

        raw_size = raw_b["size"]
        if len(raw_size) != 2 or int(raw_size[0]) < 3 or int(raw_size[1]) < 3:
            raise WorldForgeError(f"建物 {b_id} の size は [W>=3, D>=3] が必要です: {raw_size!r}")
        size_wd = (int(raw_size[0]), int(raw_size[1]))

        raw_origin = raw_b.get("origin", (0, 0))
        origin_xz = (int(raw_origin[0]), int(raw_origin[1]))
        base_y = int(raw_b.get("baseY", 0))
        facing = str(raw_b.get("facing", "south"))
        if facing not in CARDINAL_HOSTS:
            raise WorldForgeError(f"建物 {b_id} の facing が不正です: {facing!r}")

        b_roles = _merge_roles(global_roles, raw_b.get("roles"))

        raw_stories = raw_b.get("stories")
        if not isinstance(raw_stories, list) or not raw_stories:
            raise WorldForgeError(f"建物 {b_id} には 1 階以上の stories が必要です")

        stories: list[NormalizedStory] = []
        cursor_y = base_y
        seen_story_ids: set[str] = set()
        for raw_s in raw_stories:
            s_id = str(raw_s["id"])
            if s_id in seen_story_ids:
                raise WorldForgeError(f"建物 {b_id} 内で story id が重複しています: {s_id!r}")
            seen_story_ids.add(s_id)
            height = int(raw_s["height"])
            if height < 2:
                raise WorldForgeError(f"階層 {b_id}.{s_id} の height は 2 以上が必要です: {height}")

            story_source_id = f"{b_id}.{s_id}"
            s_roles = _merge_roles(b_roles, raw_s.get("roles"))

            # 先に既存 sourceId を観測してから新規発番する（途中挿入時の衝突防止）
            raw_parts = raw_s.get("parts", ())
            claimed_story_ids: set[str] = set()
            for rp in raw_parts:
                if rp.get("sourceId"):
                    sid = str(rp["sourceId"])
                    allocator.observe(story_source_id, sid)
                    claimed_story_ids.add(sid)
                elif rp.get("id"):
                    sid = f"{story_source_id}.{rp['id']}"
                    allocator.observe(story_source_id, sid)
                    claimed_story_ids.add(sid)

            existing_story_parts = existing_by_scope.get(story_source_id, [])
            parts = tuple(
                _normalize_part(
                    rp,
                    parent_path=story_source_id,
                    inherited_roles=s_roles,
                    catalog_parts=catalog_parts,
                    allocator=allocator,
                    existing_candidates=existing_story_parts,
                    claimed_ids=claimed_story_ids,
                )
                for rp in raw_parts
            )
            stories.append(
                NormalizedStory(
                    id=s_id,
                    source_id=story_source_id,
                    base_y=cursor_y,
                    height=height,
                    roles=s_roles,
                    parts=parts,
                )
            )
            cursor_y += height

        raw_roof = raw_b.get("roof")
        if raw_roof is None:
            raw_roof = dict(style_preset.get("defaultRoof", {}))
        roof: NormalizedRoof | None = None
        if raw_roof:
            roof_type = str(raw_roof.get("type", "gable"))
            if roof_type not in SUPPORTED_ROOF_TYPES:
                raise WorldForgeError(f"未対応の屋根タイプです: {roof_type!r}")
            axis = str(raw_roof.get("axis", "x"))
            if axis not in ("x", "z"):
                raise WorldForgeError(f"屋根 axis は 'x' または 'z' が必要です: {axis!r}")
            overhang = int(raw_roof.get("overhang", 1))
            if overhang < 0:
                raise WorldForgeError(f"屋根 overhang は 0 以上が必要です: {overhang}")
            backing = bool(raw_roof.get("backing", True))
            roof_pitch = str(raw_roof.get("pitch", "standard"))
            if roof_pitch not in SUPPORTED_ROOF_PITCHES:
                raise WorldForgeError(
                    f"屋根 pitch は 'standard' / 'steep' / 'shallow' のいずれかが必要です: {roof_pitch!r}"
                )
            roof_profile = str(raw_roof.get("profile", "linear"))
            if roof_profile not in SUPPORTED_ROOF_PROFILES:
                raise WorldForgeError(
                    f"屋根 profile は 'linear' / 'curved' のいずれかが必要です: {roof_profile!r}"
                )
            ridge_style = str(raw_roof.get("ridgeStyle", raw_roof.get("ridge_style", "auto")))
            if ridge_style not in SUPPORTED_RIDGE_STYLES:
                raise WorldForgeError(
                    f"屋根 ridgeStyle は 'auto' / 'beam_and_cap' / 'compact_slab' のいずれかが必要です: {ridge_style!r}"
                )
            raw_hip_h = raw_roof.get("irimoyaHipHeight", raw_roof.get("irimoya_hip_height"))
            irimoya_hip_height: int | None = None
            if raw_hip_h is not None:
                irimoya_hip_height = int(raw_hip_h)
                if irimoya_hip_height < 1:
                    raise WorldForgeError(
                        f"屋根 irimoyaHipHeight は 1 以上が必要です: {irimoya_hip_height}"
                    )

            normalized_wings: list[dict[str, Any]] = []
            for w_idx, raw_w in enumerate(raw_roof.get("wings", ()), start=1):
                if not isinstance(raw_w, Mapping):
                    raise WorldForgeError("屋根 wing はオブジェクトで指定してください")
                w_x0, w_z0 = _wing_pair(raw_w, "origin", "x0", "z0")
                w_width, w_depth = _wing_pair(raw_w, "size", "width", "depth")
                if w_width < 3 or w_depth < 3:
                    raise WorldForgeError(
                        f"屋根 wing の幅・奥行は 3 以上が必要です: width={w_width}, depth={w_depth}"
                    )
                wing_entry: dict[str, Any] = {
                    "x0": w_x0,
                    "z0": w_z0,
                    "width": w_width,
                    "depth": w_depth,
                    "wingId": str(raw_w.get("wingId", raw_w.get("wing_id", raw_w.get("id", f"wing_{w_idx}")))),
                }
                if raw_w.get("axis") is not None:
                    w_axis = str(raw_w["axis"])
                    if w_axis not in ("x", "z"):
                        raise WorldForgeError(f"屋根 wing axis は 'x' または 'z' が必要です: {w_axis!r}")
                    wing_entry["axis"] = w_axis
                if raw_w.get("overhang") is not None:
                    w_oh = int(raw_w["overhang"])
                    if w_oh < 0:
                        raise WorldForgeError(f"屋根 wing overhang は 0 以上が必要です: {w_oh}")
                    wing_entry["overhang"] = w_oh
                if raw_w.get("pitch") is not None:
                    w_pitch = str(raw_w["pitch"])
                    if w_pitch not in SUPPORTED_ROOF_PITCHES:
                        raise WorldForgeError(
                            f"屋根 wing pitch は 'standard' / 'steep' / 'shallow' のいずれかが必要です: {w_pitch!r}"
                        )
                    wing_entry["pitch"] = w_pitch
                normalized_wings.append(wing_entry)

            normalized_dormers: list[dict[str, Any]] = []
            for d_idx, raw_d in enumerate(raw_roof.get("dormers", ()), start=1):
                d_face = str(raw_d["face"])
                if d_face not in CARDINAL_HOSTS:
                    raise WorldForgeError(f"ドーマー face が不正です: {d_face!r}")
                raw_cu = raw_d.get("centerU", raw_d.get("center_u", raw_d.get("u")))
                if raw_cu is not None:
                    center_u = int(raw_cu)
                else:
                    center_u = (
                        origin_xz[0] + size_wd[0] // 2
                        if d_face in ("north", "south")
                        else origin_xz[1] + size_wd[1] // 2
                    )
                d_width = int(raw_d.get("width", 3))
                if d_width < 3:
                    raise WorldForgeError(f"ドーマー width は 3 以上が必要です: {d_width}")
                d_win_h = int(raw_d.get("windowHeight", raw_d.get("window_height", 2)))
                if d_win_h < 1:
                    raise WorldForgeError(f"ドーマー windowHeight は 1 以上が必要です: {d_win_h}")
                d_oh = int(raw_d.get("overhang", 1))
                if d_oh < 0:
                    raise WorldForgeError(f"ドーマー overhang は 0 以上が必要です: {d_oh}")
                dormer_entry: dict[str, Any] = {
                    "face": d_face,
                    "centerU": center_u,
                    "width": d_width,
                    "windowHeight": d_win_h,
                    "overhang": d_oh,
                    "dormerId": str(raw_d.get("dormerId", raw_d.get("dormer_id", raw_d.get("id", f"dormer_{d_idx}")))),
                }
                raw_fc = raw_d.get("frontCoord", raw_d.get("front_coord"))
                if raw_fc is not None:
                    dormer_entry["frontCoord"] = int(raw_fc)
                raw_by = raw_d.get("baseY", raw_d.get("base_y"))
                if raw_by is not None:
                    dormer_entry["baseY"] = int(raw_by)
                normalized_dormers.append(dormer_entry)

            roof_source_id = f"{b_id}.roof"
            r_roles = _merge_roles(b_roles, raw_roof.get("roles"))
            raw_roof_parts = raw_roof.get("parts", ())
            claimed_roof_ids: set[str] = set()
            for rp in raw_roof_parts:
                if rp.get("sourceId"):
                    sid = str(rp["sourceId"])
                    allocator.observe(roof_source_id, sid)
                    claimed_roof_ids.add(sid)
                elif rp.get("id"):
                    sid = f"{roof_source_id}.{rp['id']}"
                    allocator.observe(roof_source_id, sid)
                    claimed_roof_ids.add(sid)
            existing_roof_parts = existing_by_scope.get(roof_source_id, [])
            roof_parts = tuple(
                _normalize_part(
                    rp,
                    parent_path=roof_source_id,
                    inherited_roles=r_roles,
                    catalog_parts=catalog_parts,
                    allocator=allocator,
                    existing_candidates=existing_roof_parts,
                    claimed_ids=claimed_roof_ids,
                )
                for rp in raw_roof_parts
            )
            roof = NormalizedRoof(
                source_id=roof_source_id,
                roof_type=roof_type,
                axis=axis,
                overhang=overhang,
                backing=backing,
                base_y=cursor_y + 1,
                roles=r_roles,
                parts=roof_parts,
                irimoya_hip_height=irimoya_hip_height,
                wings=tuple(normalized_wings),
                dormers=tuple(normalized_dormers),
                pitch=roof_pitch,
                profile=roof_profile,
                ridge_style=ridge_style,
            )

        stories_tuple = tuple(stories)
        entry_raw = raw_b.get("entryAnchor")
        entry_anchor = (
            Vec3.from_seq(entry_raw)
            if entry_raw is not None
            else _infer_entry_anchor(origin_xz, base_y, size_wd, facing, stories_tuple)
        )

        raw_comp = raw_b.get("composition", style_preset.get("defaultComposition"))
        composition: CompositionSpec | None = None
        if raw_comp is not None:
            from worldforge.ir.composition import resolve_composition_spec

            composition = resolve_composition_spec(raw_comp)

        raw_plinth = raw_b.get("plinth")
        plinth: PlinthSpec | None = None
        if raw_plinth is not None:
            if isinstance(raw_plinth, PlinthSpec):
                plinth = raw_plinth
            elif isinstance(raw_plinth, Mapping):
                plinth = PlinthSpec.from_dict(raw_plinth)
            else:
                raise WorldForgeError(f"plinth の形式が不正です: {type(raw_plinth).__name__}")
            if plinth.height < 1:
                raise WorldForgeError(f"plinth.height は 1 以上が必要です: {plinth.height}")

        raw_masses = raw_b.get("secondaryMasses", raw_b.get("secondary_masses"))
        secondary_masses_list: list[SecondaryMassSpec] = []
        if raw_masses is not None:
            seen_mass_ids: set[str] = set()
            for raw_m in raw_masses:
                if isinstance(raw_m, SecondaryMassSpec):
                    mass = raw_m
                elif isinstance(raw_m, Mapping):
                    mass = SecondaryMassSpec.from_dict(raw_m)
                else:
                    raise WorldForgeError(f"secondaryMasses の要素形式が不正です: {type(raw_m).__name__}")
                if mass.id in seen_mass_ids:
                    raise WorldForgeError(f"建物 {b_id} 内で secondaryMass id が重複しています: {mass.id!r}")
                seen_mass_ids.add(mass.id)
                if mass.kind not in SUPPORTED_SECONDARY_MASS_KINDS:
                    raise WorldForgeError(f"未対応の secondaryMass kind です: {mass.kind!r}")
                if mass.attach_face not in CARDINAL_HOSTS:
                    raise WorldForgeError(f"secondaryMass attachFace が不正です: {mass.attach_face!r}")
                if mass.width < 3:
                    raise WorldForgeError(f"secondaryMass width は 3 以上が必要です: {mass.width}")
                if mass.depth < 1:
                    raise WorldForgeError(f"secondaryMass depth は 1 以上が必要です: {mass.depth}")
                if mass.kind == "bay_projection" and mass.depth > 2:
                    raise WorldForgeError(
                        f"bay_projection の depth は 1〜2 の範囲が必要です: {mass.depth}"
                    )
                min_mass_h = 3 if mass.kind == "porch" else 2
                if mass.height is not None and mass.height < min_mass_h:
                    raise WorldForgeError(
                        f"secondaryMass ({mass.kind}) の height は {min_mass_h} 以上が必要です: {mass.height}"
                    )
                if mass.roof_pitch not in SUPPORTED_ROOF_PITCHES:
                    raise WorldForgeError(f"secondaryMass roofPitch が不正です: {mass.roof_pitch!r}")
                secondary_masses_list.append(mass)

        raw_chimneys = raw_b.get("chimneys")
        chimneys_list: list[ChimneySpec] = []
        if raw_chimneys is not None:
            seen_chimney_ids: set[str] = set()
            for raw_c in raw_chimneys:
                if isinstance(raw_c, ChimneySpec):
                    chimney = raw_c
                elif isinstance(raw_c, Mapping):
                    chimney = ChimneySpec.from_dict(raw_c)
                else:
                    raise WorldForgeError(f"chimneys の要素形式が不正です: {type(raw_c).__name__}")
                if chimney.id in seen_chimney_ids:
                    raise WorldForgeError(f"建物 {b_id} 内で chimney id が重複しています: {chimney.id!r}")
                seen_chimney_ids.add(chimney.id)
                if chimney.face not in SUPPORTED_CHIMNEY_FACES:
                    raise WorldForgeError(f"chimney face が不正です: {chimney.face!r}")
                if chimney.width < 1:
                    raise WorldForgeError(f"chimney width は 1 以上が必要です: {chimney.width}")
                if chimney.top_offset < 0:
                    raise WorldForgeError(f"chimney topOffset は 0 以上が必要です: {chimney.top_offset}")
                chimneys_list.append(chimney)

        raw_b_dd = raw_b.get("decorationDensity", raw_b.get("decoration_density"))
        b_decoration_density: float | None = None
        if raw_b_dd is not None:
            from worldforge.ir.decoration import validate_decoration_density

            b_decoration_density = validate_decoration_density(
                raw_b_dd, f"建物 {b_id} の decorationDensity"
            )

        buildings.append(
            NormalizedBuilding(
                id=b_id,
                source_id=b_id,
                origin=origin_xz,
                base_y=base_y,
                size=size_wd,
                facing=facing,
                entry_anchor=entry_anchor,
                roles=b_roles,
                stories=stories_tuple,
                roof=roof,
                composition=composition,
                plinth=plinth,
                secondary_masses=tuple(secondary_masses_list),
                chimneys=tuple(chimneys_list),
                decoration_density=b_decoration_density,
            )
        )

        _validate_wing_parts(buildings[-1], resolved_catalog)

    site_base_y = min(b.base_y for b in buildings)
    site: dict[str, Any] = {"mode": "flat_virtual", "groundY": site_base_y}
    raw_site = ir_data.get("site")
    if isinstance(raw_site, Mapping) and isinstance(raw_site.get("contextPolicy"), Mapping):
        site["contextPolicy"] = copy.deepcopy(dict(raw_site["contextPolicy"]))
    raw_shader = ir_data.get("materialShader")
    material_shader: dict[str, Any] | str | None
    if isinstance(raw_shader, Mapping):
        material_shader = dict(raw_shader)
    elif isinstance(raw_shader, str):
        material_shader = raw_shader
    else:
        material_shader = None
    raw_weather = ir_data.get("weathering")
    weathering = dict(raw_weather) if isinstance(raw_weather, Mapping) else None
    raw_root_dd = ir_data.get("decorationDensity", ir_data.get("decoration_density"))
    root_decoration_density: float | None = None
    if raw_root_dd is not None:
        from worldforge.ir.decoration import validate_decoration_density

        root_decoration_density = validate_decoration_density(raw_root_dd, "decorationDensity")

    result = NormalizedIR(
        ir_version=NORMALIZED_IR_VERSION,
        style=style,
        site=site,
        district={"id": "default", "style": style},
        roles=global_roles,
        buildings=tuple(buildings),
        next_part_seq=allocator.snapshot(),
        material_shader=material_shader,
        weathering=weathering,
        decoration_density=root_decoration_density,
    )
    _validate_unique_source_ids(result)
    return result
