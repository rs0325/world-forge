"""Authoring IR 正規化器、不変 sourceId 発番、および統一局所座標 (u, v, w) 変換。"""

from __future__ import annotations

import copy
import re
from collections.abc import Mapping, MutableMapping, Sequence
from dataclasses import replace
from typing import Any

from worldforge.blockdata.index import default_block_index
from worldforge.ir.compound_roof import RoofWing, wing_footprint
from worldforge.ir.constraints import PlacementConstraints
from worldforge.ir.palette_resolver import MaterialPaletteResolver, PaletteIntent
from worldforge.ir.parts import resolve_part_template
from worldforge.ir.schema import (
    AUTHORING_IR_VERSION,
    NORMALIZED_IR_VERSION,
    ChimneySpec,
    ClearanceReservation,
    CompositionSpec,
    LocalFrame,
    NormalizedBuilding,
    NormalizedIR,
    NormalizedPart,
    NormalizedRoof,
    NormalizedStory,
    PlinthSpec,
    SecondaryMassSpec,
    basic_decor_spec,
    basic_shape_args,
    basic_shape_spec,
    building_envelope,
    load_parts_catalog,
    roof_is_disabled,
    validate_basic_decor_props,
    validate_basic_shape_coordinates,
)
from worldforge.ir.symmetry_ops import (
    ExpandedPart,
    SymmetryContext,
    expand_symmetry_ops,
    is_derived_source_id,
    parent_source_id,
)
from worldforge.model.block import BlockState
from worldforge.model.errors import WorldForgeError
from worldforge.model.transform import DIRECTIONS, Transform
from worldforge.model.vec import AABB, Vec3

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
        """既存 sourceId の親 ID 連番のみを観測し、派生 ID による採番汚染と後続衝突を防ぐ。"""
        base_id = parent_source_id(source_id) if is_derived_source_id(source_id) else source_id
        prefix = f"{parent_path}." if parent_path else ""
        if prefix and not base_id.startswith(prefix):
            return
        match = _TRAILING_SEQ_RE.search(base_id)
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


def _merge_roles(
    base: Mapping[str, str], override: Mapping[str, Any] | None, *,
    constraints: PlacementConstraints | None = None, source_id: str = "IR",
) -> dict[str, str]:
    merged = dict(base)
    if not override:
        return merged
    check_material = constraints is not None and (
        constraints.survival_obtainable_only or constraints.survival_constructible_only
        or constraints.denied_blocks or constraints.denied_tags
    )
    for key, value in override.items():
        val_str = str(value)
        # 役割の別名参照（例: glazing -> tinted_pane）を既定ロール辞書から解決する
        block = merged.get(val_str, val_str)
        if constraints is not None:
            try:
                state = BlockState.parse(block)
                index = default_block_index()
                resolved = (
                    constraints.resolve_explicit(state, index) if check_material
                    else constraints.copper_variant(state, index)
                )
            except WorldForgeError as exc:
                raise WorldForgeError(f"{source_id} の roles.{key} に指定された {block} を配置できません。{exc}") from exc
            if resolved != state:
                block = resolved.to_string()
        merged[str(key)] = block
    return merged


def _shape_role_blocks(roles: Mapping[str, str], auto_axis_roles: frozenset[str]) -> dict[str, str]:
    # パレットが補った初期軸を除き、Stage 4 で実際の露出面から評価する。
    result = dict(roles)
    for role in auto_axis_roles & roles.keys():
        state = BlockState.parse(roles[role])
        result[role] = str(BlockState(state.id, tuple(p for p in state.properties if p[0] != "axis")))
    return result


def _parse_palette_intent(raw: Any, label: str) -> PaletteIntent | None:
    if raw is None:
        return None
    if isinstance(raw, PaletteIntent):
        return raw
    if isinstance(raw, Mapping):
        return PaletteIntent.from_dict(raw)
    raise WorldForgeError(f"{label} はオブジェクトである必要があります: {type(raw).__name__}")


def _short_type_of(part_type: str, catalog_parts: Mapping[str, Any]) -> str:
    spec = catalog_parts.get(part_type)
    if isinstance(spec, Mapping) and "shortType" in spec:
        return str(spec["shortType"])
    return part_type.rsplit(".", 1)[-1]


def _parse_defs(raw_defs: Any, label: str) -> dict[str, dict[str, Any]]:
    """``defs`` 辞書を検証して深いコピーを返す。"""
    if raw_defs is None:
        return {}
    if not isinstance(raw_defs, Mapping):
        raise WorldForgeError(f"{label} はオブジェクトである必要があります: {type(raw_defs).__name__}")
    result: dict[str, dict[str, Any]] = {}
    for key, val in raw_defs.items():
        if not isinstance(val, Mapping):
            raise WorldForgeError(f"{label}.{key} はオブジェクトである必要があります")
        result[str(key)] = copy.deepcopy(dict(val))
    return result


def _validate_optional_min_density(raw: Mapping[str, Any], label: str) -> float | None:
    """部品ノードの optional ``minDensity`` を既存検証ロジックで検証して返す。"""
    raw_min_d = raw.get("minDensity", raw.get("min_density"))
    if raw_min_d is None:
        return None
    from worldforge.ir.decoration import validate_decoration_density

    return validate_decoration_density(raw_min_d, label)


def _parse_part_clearances(raw: Mapping[str, Any], owner_id: str) -> tuple[ClearanceReservation, ...]:
    raw_clearances = raw.get("clearances")
    if not raw_clearances:
        return ()
    parsed: list[ClearanceReservation] = []
    for item in raw_clearances:
        if isinstance(item, ClearanceReservation):
            parsed.append(ClearanceReservation(owner_id=owner_id, kind=item.kind, bounds=item.bounds))
        elif isinstance(item, Mapping):
            b = item["bounds"]
            parsed.append(
                ClearanceReservation(
                    owner_id=owner_id,
                    kind=str(item["kind"]),
                    bounds=AABB.of(Vec3.from_seq(b[0]), Vec3.from_seq(b[1])),
                )
            )
        else:
            raise WorldForgeError(f"部品 {owner_id} の clearances 形式が不正です: {type(item).__name__}")
    return tuple(parsed)


def _collect_leaf_hosts(
    node: Mapping[str, Any],
    defs: Mapping[str, Mapping[str, Any]],
    visited: frozenset[str] = frozenset(),
) -> set[str]:
    """操作ノード配下の全葉ノードが参照する host 集合を収集する。"""
    if "host" in node and node["host"] is not None:
        return {str(node["host"])}
    op = node.get("op")
    if op == "instance":
        ref = node.get("ref")
        if isinstance(ref, str) and ref in defs and ref not in visited:
            return _collect_leaf_hosts(defs[ref], defs, visited | {ref})
        return set()
    target = node.get("target")
    hosts: set[str] = set()
    if isinstance(target, Mapping):
        hosts.update(_collect_leaf_hosts(target, defs, visited))
    elif isinstance(target, Sequence) and not isinstance(target, (str, bytes)):
        for item in target:
            if isinstance(item, Mapping):
                hosts.update(_collect_leaf_hosts(item, defs, visited))
    return hosts


def _split_op_by_host(
    node: Mapping[str, Any],
    defs: Mapping[str, Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """異壁面混在の target 配列を host ごとの独立サブツリーへ分割し、葉ごとの座標系整合を保証する。"""
    op = node.get("op")
    if op is None or op == "instance" or "target" not in node:
        return [dict(node)]

    target = node["target"]
    if isinstance(target, Mapping):
        sub_targets = _split_op_by_host(target, defs)
        if len(sub_targets) <= 1:
            return [dict(node)]
        return [{**node, "target": sub} for sub in sub_targets]

    if isinstance(target, Sequence) and not isinstance(target, (str, bytes)):
        expanded_items: list[dict[str, Any]] = []
        for item in target:
            if isinstance(item, Mapping):
                expanded_items.extend(_split_op_by_host(item, defs))
            else:
                expanded_items.append(item)
        item_hosts = [
            _collect_leaf_hosts(item, defs) if isinstance(item, Mapping) else set()
            for item in expanded_items
        ]
        all_hosts: set[str] = set().union(*item_hosts) if item_hosts else set()
        if len(all_hosts) <= 1:
            return [{**node, "target": expanded_items}]
        return [{**node, "target": item} for item in expanded_items]

    return [dict(node)]


def _resolve_def_leaf_info(
    ref: str,
    defs: Mapping[str, Mapping[str, Any]],
    visited: frozenset[str] = frozenset(),
) -> tuple[str | None, float | None, bool]:
    """defs 参照先から (leaf_type, min_density, is_op_template) を解決する。"""
    if ref not in defs or ref in visited:
        return None, None, False
    tpl = defs[ref]
    if "op" in tpl:
        if tpl.get("op") == "instance" and isinstance(tpl.get("ref"), str):
            sub_type, sub_md, _ = _resolve_def_leaf_info(str(tpl["ref"]), defs, visited | {ref})
            own_md = _validate_optional_min_density(tpl, f"defs.{ref} の minDensity")
            return sub_type, own_md if own_md is not None else sub_md, True
        return None, _validate_optional_min_density(tpl, f"defs.{ref} の minDensity"), True
    leaf_type = str(tpl["type"]) if tpl.get("type") is not None else None
    md = _validate_optional_min_density(tpl, f"defs.{ref} の minDensity")
    return leaf_type, md, False


def _prepare_op_node(
    node: Mapping[str, Any],
    *,
    parent_path: str,
    defs: Mapping[str, Mapping[str, Any]],
    catalog_parts: Mapping[str, Any],
    allocator: _PartIdAllocator,
    min_density_by_parent: MutableMapping[str, float],
    instance_parent_ids: set[str] | None = None,
) -> dict[str, Any]:
    """ops 内の葉・instance へ親 sourceId と minDensity を事前確定し、派生 ID 衝突と採番汚染を防ぐ。"""
    prepared = dict(node)
    if "op" in prepared:
        if prepared["op"] == "instance":
            ref = str(prepared.get("ref", ""))
            leaf_type, def_md, is_op_tpl = _resolve_def_leaf_info(ref, defs)
            own_md = _validate_optional_min_density(prepared, f"{parent_path}.instance({ref}) の minDensity")
            effective_md = own_md if own_md is not None else def_md

            explicit_sid = prepared.get("sourceId")
            part_id = prepared.get("id")
            if explicit_sid:
                sid = str(explicit_sid)
                allocator.observe(parent_path, sid)
            elif part_id:
                sid = f"{parent_path}.{part_id}" if parent_path else str(part_id)
                allocator.observe(parent_path, sid)
                if not is_op_tpl:
                    prepared["sourceId"] = sid
            else:
                # 匿名テンプレートの複数 instance が衝突しないよう一意な親 ID を採番する
                short_type = (
                    _short_type_of(leaf_type, catalog_parts)
                    if leaf_type is not None
                    else (ref if re.fullmatch(r"[A-Za-z0-9_-]{1,64}", ref) else "instance")
                )
                sid = allocator.allocate(parent_path, short_type)
                if is_op_tpl:
                    prepared["id"] = sid.rsplit(".", 1)[-1]
                else:
                    prepared["sourceId"] = sid
            if effective_md is not None:
                min_density_by_parent[sid] = effective_md
            if instance_parent_ids is not None:
                instance_parent_ids.add(sid)
            return prepared

        if "target" in prepared:
            target = prepared["target"]
            if isinstance(target, Mapping):
                prepared["target"] = _prepare_op_node(
                    target,
                    parent_path=parent_path,
                    defs=defs,
                    catalog_parts=catalog_parts,
                    allocator=allocator,
                    min_density_by_parent=min_density_by_parent,
                    instance_parent_ids=instance_parent_ids,
                )
            elif isinstance(target, Sequence) and not isinstance(target, (str, bytes)):
                prepared["target"] = [
                    _prepare_op_node(
                        item,
                        parent_path=parent_path,
                        defs=defs,
                        catalog_parts=catalog_parts,
                        allocator=allocator,
                        min_density_by_parent=min_density_by_parent,
                        instance_parent_ids=instance_parent_ids,
                    )
                    if isinstance(item, Mapping)
                    else item
                    for item in target
                ]
        for rule_key in ("overrides", "rules"):
            raw_rules = prepared.get(rule_key)
            if isinstance(raw_rules, Sequence) and not isinstance(raw_rules, (str, bytes)):
                new_rules: list[Any] = []
                for rule in raw_rules:
                    if isinstance(rule, Mapping) and ("replaceWith" in rule or "replace_with" in rule):
                        r_copy = dict(rule)
                        rw_key = "replaceWith" if "replaceWith" in r_copy else "replace_with"
                        if isinstance(r_copy[rw_key], Mapping):
                            r_copy[rw_key] = _prepare_op_node(
                                r_copy[rw_key],
                                parent_path=parent_path,
                                defs=defs,
                                catalog_parts=catalog_parts,
                                allocator=allocator,
                                min_density_by_parent=min_density_by_parent,
                                instance_parent_ids=instance_parent_ids,
                            )
                        new_rules.append(r_copy)
                    else:
                        new_rules.append(rule)
                prepared[rule_key] = new_rules
        for rw_key in ("replaceWith", "replace_with"):
            if isinstance(prepared.get(rw_key), Mapping):
                prepared[rw_key] = _prepare_op_node(
                    prepared[rw_key],
                    parent_path=parent_path,
                    defs=defs,
                    catalog_parts=catalog_parts,
                    allocator=allocator,
                    min_density_by_parent=min_density_by_parent,
                    instance_parent_ids=instance_parent_ids,
                )
        return prepared

    # 葉ノード: 親 ID のみを採番対象とし、派生 ID 展開前に基底 sourceId と minDensity を確定する
    explicit_sid = prepared.get("sourceId")
    part_id = prepared.get("id")
    sid: str | None = None
    if explicit_sid:
        sid = str(explicit_sid)
        allocator.observe(parent_path, sid)
    elif part_id:
        sid = f"{parent_path}.{part_id}" if parent_path else str(part_id)
        allocator.observe(parent_path, sid)
        prepared["sourceId"] = sid
    elif "type" in prepared:
        short_type = _short_type_of(str(prepared["type"]), catalog_parts)
        sid = allocator.allocate(parent_path, short_type)
        prepared["sourceId"] = sid

    if sid is not None:
        md = _validate_optional_min_density(prepared, f"部品 {sid} の minDensity")
        if md is not None:
            min_density_by_parent[sid] = md
    return prepared


def _roof_shorthand_along_axis(host: str, roof_axis: str) -> str:
    """``eaves`` / ``gable`` の ``u`` 軸が沿うワールド軸（``'x'`` / ``'z'``）を返す。"""
    if (host == "eaves" and roof_axis == "x") or (host == "gable" and roof_axis == "z"):
        return "x"
    return "z"


def _validate_roof_shorthand_ops(
    node: Mapping[str, Any],
    host: str,
    roof_axis: str,
) -> None:
    """``eaves`` / ``gable`` に対して未対応の座標変換（交差軸鏡映・90°/45°回転・放射）を明示拒否する。"""
    op = node.get("op")
    if op is None:
        return
    along_axis = _roof_shorthand_along_axis(host, roof_axis)
    if op == "mirror":
        axis = str(node.get("axis", "u"))
        if axis not in ("u", along_axis):
            raise WorldForgeError(
                f"host={host!r} (roof.axis={roof_axis!r}) に対して mirror(axis={axis!r}) は未対応です。"
                f"axis='u' または axis={along_axis!r} を使用するか、個別面 (north/south/east/west) を指定してください"
            )
    elif op == "rotate":
        steps = int(node.get("steps", 4))
        if steps != 2:
            raise WorldForgeError(
                f"host={host!r} に対して rotate(steps={steps}) は未対応です。"
                "steps=2（180°対称）または個別面 (north/south/east/west) を指定してください"
            )
    elif op == "radial":
        raise WorldForgeError(
            f"host={host!r} に対して radial 操作は未対応です。個別面または水平面ホストを指定してください"
        )
    target = node.get("target")
    if isinstance(target, Mapping):
        _validate_roof_shorthand_ops(target, host, roof_axis)
    elif isinstance(target, Sequence) and not isinstance(target, (str, bytes)):
        for item in target:
            if isinstance(item, Mapping):
                _validate_roof_shorthand_ops(item, host, roof_axis)


def _make_op_context(
    host: str | None,
    *,
    origin_xz: tuple[int, int],
    size_wd: tuple[int, int],
    facing: str,
    wall_base_y: int,
    wall_height: int,
    roof_axis: str = "x",
) -> tuple[SymmetryContext, LocalFrame | None]:
    """操作対象の host に応じた SymmetryContext と基準 LocalFrame を生成する。"""
    center_xz = (
        origin_xz[0] + (size_wd[0] - 1) / 2.0,
        origin_xz[1] + (size_wd[1] - 1) / 2.0,
    )
    if host in CARDINAL_HOSTS:
        span_u = wall_host_span(host, size_wd, wall_height)[0]
        frame = make_wall_frame(host, origin_xz, size_wd, wall_base_y)
        return (
            SymmetryContext(
                center_u=(span_u - 1) / 2.0,
                center_xz=center_xz,
                host_span_u=span_u,
                local_frame=frame,
            ),
            frame,
        )
    if host in HORIZONTAL_HOSTS:
        span_u = horizontal_host_span(facing, size_wd)[0]
        frame = make_horizontal_frame(host, facing, origin_xz, size_wd, wall_base_y)
        return (
            SymmetryContext(
                center_u=(span_u - 1) / 2.0,
                center_xz=center_xz,
                host_span_u=span_u,
                local_frame=frame,
            ),
            frame,
        )
    if host in ("eaves", "gable"):
        along_axis = _roof_shorthand_along_axis(host, roof_axis)
        span_u = size_wd[0] if along_axis == "x" else size_wd[1]
        rep_face = "south" if along_axis == "x" else "west"
        frame = make_wall_frame(rep_face, origin_xz, size_wd, wall_base_y)
        return (
            SymmetryContext(
                center_u=(span_u - 1) / 2.0,
                center_xz=center_xz,
                host_span_u=span_u,
                local_frame=frame,
            ),
            frame,
        )
    span_u = wall_host_span(facing, size_wd, wall_height)[0]
    return SymmetryContext(center_u=(span_u - 1) / 2.0, center_xz=center_xz, host_span_u=span_u), None


def _dot_xz(a: Vec3, b: Vec3) -> int:
    return a.x * b.x + a.z * b.z


def _project_expanded_coords(
    expanded: ExpandedPart,
    *,
    old_frame: LocalFrame | None,
    origin_xz: tuple[int, int],
    size_wd: tuple[int, int],
    facing: str,
    surface_y: int,
    catalog_parts: Mapping[str, Any],
    roof_axis: str = "x",
) -> tuple[int | None, int | None, int]:
    """展開済み部品のワールド座標を移動先 host の局所 (u, v, w) へ整合射影する。"""
    if expanded.position is None or expanded.host is None:
        return expanded.u, expanded.v, expanded.w

    spec = catalog_parts.get(expanded.part_type, {})
    uses_local_origin = (
        basic_shape_spec(expanded.part_type) is not None or basic_decor_spec(expanded.part_type) is not None
    )
    origin_y = old_frame.origin.y if uses_local_origin and old_frame is not None else surface_y
    default_size = spec.get("defaultSize") if isinstance(spec, Mapping) else None
    part_w = (
        expanded.size[0]
        if expanded.size is not None
        else (int(default_size[0]) if isinstance(default_size, Sequence) and len(default_size) == 2 else 1)
    )

    if expanded.host in CARDINAL_HOSTS or expanded.host in ("eaves", "gable"):
        if expanded.host in ("eaves", "gable"):
            along_axis = _roof_shorthand_along_axis(expanded.host, roof_axis)
            rep_face = "south" if along_axis == "x" else "west"
            new_frame = make_wall_frame(rep_face, origin_xz, size_wd, surface_y)
        else:
            new_frame = make_wall_frame(expanded.host, origin_xz, size_wd, origin_y)
        q0 = expanded.position
        if uses_local_origin:
            delta = q0 - new_frame.origin
            return _dot_xz(delta, new_frame.u_axis), delta.y, _dot_xz(delta, new_frame.w_axis)
        if old_frame is not None and expanded.u is not None:
            zero = expanded.transform.apply(Vec3(0, 0, 0))
            u_dir_after = expanded.transform.apply(old_frame.u_axis) - zero
            q1 = q0 + u_dir_after * (part_w - 1)
            u0 = _dot_xz(q0 - new_frame.origin, new_frame.u_axis)
            u1 = _dot_xz(q1 - new_frame.origin, new_frame.u_axis)
            return min(u0, u1), expanded.v, expanded.w
        if expanded.u is None:
            u0 = _dot_xz(q0 - new_frame.origin, new_frame.u_axis)
            v0 = expanded.v if expanded.v is not None else (q0.y - new_frame.origin.y)
            return u0, v0, expanded.w
        return expanded.u, expanded.v, expanded.w

    if expanded.host in HORIZONTAL_HOSTS:
        new_frame = make_horizontal_frame(expanded.host, facing, origin_xz, size_wd, origin_y)
        q0 = expanded.position
        if uses_local_origin:
            delta = q0 - new_frame.origin
            return _dot_xz(delta, new_frame.u_axis), _dot_xz(delta, new_frame.v_axis), delta.y * new_frame.w_axis.y
        if old_frame is not None and expanded.u is not None and expanded.v is not None:
            part_d = (
                expanded.size[1]
                if expanded.size is not None
                else (int(default_size[1]) if isinstance(default_size, Sequence) and len(default_size) == 2 else 1)
            )
            zero = expanded.transform.apply(Vec3(0, 0, 0))
            u_dir_after = expanded.transform.apply(old_frame.u_axis) - zero
            v_dir_after = expanded.transform.apply(old_frame.v_axis) - zero
            corners = (
                q0,
                q0 + u_dir_after * (part_w - 1),
                q0 + v_dir_after * (part_d - 1),
                q0 + u_dir_after * (part_w - 1) + v_dir_after * (part_d - 1),
            )
            us = [_dot_xz(c - new_frame.origin, new_frame.u_axis) for c in corners]
            vs = [_dot_xz(c - new_frame.origin, new_frame.v_axis) for c in corners]
            return min(us), min(vs), expanded.w
        if expanded.u is None or expanded.v is None:
            u0 = _dot_xz(q0 - new_frame.origin, new_frame.u_axis)
            v0 = _dot_xz(q0 - new_frame.origin, new_frame.v_axis)
            return u0, v0, expanded.w
        return expanded.u, expanded.v, expanded.w

    return expanded.u, expanded.v, expanded.w


def _expanded_to_normalized_part(
    expanded: ExpandedPart,
    *,
    parent_path: str,
    inherited_roles: Mapping[str, str],
    auto_axis_roles: frozenset[str],
    catalog_parts: Mapping[str, Any],
    allocator: _PartIdAllocator,
    u: int | None,
    v: int | None,
    w: int,
    min_density: float | None = None,
    explicit_instance: bool = False,
    constraints: PlacementConstraints | None = None,
) -> NormalizedPart:
    """``ExpandedPart`` を検証済み ``NormalizedPart``（変換済み clearances・minDensity 含む）へ変換する。"""
    if expanded.host is None:
        raise WorldForgeError(f"展開済み部品 {expanded.source_id!r} に host が指定されていません")
    host = str(expanded.host)
    if host not in ALL_HOSTS:
        raise WorldForgeError(f"未対応の host です: {host!r}")
    part_type = str(expanded.part_type)
    spec = catalog_parts.get(part_type)
    if not isinstance(spec, Mapping):
        raise WorldForgeError(f"未知の建築部品タイプです: {part_type!r}")
    allowed_hosts = spec.get("allowedHosts", ())
    if allowed_hosts and host not in allowed_hosts:
        raise WorldForgeError(
            f"部品 {part_type!r} は host={host!r} に配置できません（許可: {list(allowed_hosts)}）"
        )

    raw_sid = expanded.source_id
    prefix = f"{parent_path}." if parent_path else ""
    full_sid = raw_sid if (not prefix or raw_sid.startswith(prefix)) else f"{prefix}{raw_sid}"
    allocator.observe(parent_path, full_sid)

    rebound_clearances = tuple(
        ClearanceReservation(owner_id=full_sid, kind=c.kind, bounds=c.bounds)
        for c in expanded.clearances
    )
    if basic_shape_spec(part_type) is not None:
        inherited_roles = _shape_role_blocks(inherited_roles, auto_axis_roles)
    roles = _merge_roles(inherited_roles, expanded.roles, constraints=constraints, source_id=full_sid)
    return NormalizedPart(
        source_id=full_sid,
        id=(
            expanded.reference_id
            if parent_source_id(full_sid) != f"{prefix}{expanded.reference_id}"
            else None
        ),
        host=host,
        part_type=part_type,
        u=u,
        v=v,
        w=w,
        size=expanded.size,
        roles=roles,
        props=dict(expanded.props),
        structural=bool(spec.get("structural", False)),
        stage=str(spec.get("stage", "openings_trims")),
        min_density=min_density,
        clearances=rebound_clearances,
        mirrored=bool(expanded.mirrored),
        explicit_instance=explicit_instance,
        geometry_pose=expanded.geometry_pose,
        decor_rotation=expanded.decor_rotation,
    )


def _expand_op_with_frames(
    raw_op: Mapping[str, Any],
    *,
    parent_path: str,
    defs: Mapping[str, Mapping[str, Any]],
    inherited_roles: Mapping[str, str],
    auto_axis_roles: frozenset[str],
    catalog_parts: Mapping[str, Any],
    allocator: _PartIdAllocator,
    origin_xz: tuple[int, int],
    size_wd: tuple[int, int],
    facing: str,
    surface_y: int,
    wall_height: int,
    roof_axis: str = "x",
    roof_beam_y: int | None = None,
) -> list[tuple[ExpandedPart, LocalFrame | None, float | None, bool]]:
    """単一操作ノードを host ごとの正確な座標系で展開し ``(ExpandedPart, old_frame, min_density, explicit_instance)`` 列を返す。"""
    min_density_by_parent: dict[str, float] = {}
    instance_parent_ids: set[str] = set()
    prepared = _prepare_op_node(
        raw_op,
        parent_path=parent_path,
        defs=defs,
        catalog_parts=catalog_parts,
        allocator=allocator,
        min_density_by_parent=min_density_by_parent,
        instance_parent_ids=instance_parent_ids,
    )
    results: list[tuple[ExpandedPart, LocalFrame | None, float | None, bool]] = []
    for branch in _split_op_by_host(prepared, defs):
        hosts = _collect_leaf_hosts(branch, defs)
        branch_host = next(iter(hosts)) if len(hosts) == 1 else None
        if branch_host in ("eaves", "gable"):
            _validate_roof_shorthand_ops(branch, branch_host, roof_axis)
        ctx, old_frame = _make_op_context(
            branch_host,
            origin_xz=origin_xz,
            size_wd=size_wd,
            facing=facing,
            wall_base_y=surface_y,
            wall_height=wall_height,
            roof_axis=roof_axis,
        )
        ctx = replace(ctx, part_roles=_shape_role_blocks(inherited_roles, auto_axis_roles))
        shape_y = roof_beam_y
        if shape_y is None and branch_host == "ceiling":
            shape_y = surface_y + wall_height - 1
        if shape_y is not None and old_frame is not None:
            ctx = replace(ctx, basic_shape_frame=replace(old_frame, origin=old_frame.origin.with_axis("y", shape_y)))
        res = expand_symmetry_ops(branch, defs=defs, context=ctx)
        for item in res.parts:
            p_sid = parent_source_id(item.source_id)
            prefix = f"{parent_path}." if parent_path else ""
            full_parent = p_sid if (not prefix or p_sid.startswith(prefix)) else f"{prefix}{p_sid}"
            md = min_density_by_parent.get(full_parent, min_density_by_parent.get(p_sid))
            from_instance = (
                full_parent in instance_parent_ids
                or p_sid in instance_parent_ids
                or any(full_parent.startswith(f"{ins}.") for ins in instance_parent_ids)
            )
            uses_local_origin = basic_shape_spec(item.part_type) or basic_decor_spec(item.part_type)
            frame = (ctx.basic_shape_frame or old_frame) if uses_local_origin else old_frame
            results.append((item, frame, md, from_instance))
    return results


def _expand_scope_ops(
    raw_ops: Sequence[Mapping[str, Any]],
    *,
    parent_path: str,
    defs: Mapping[str, Mapping[str, Any]],
    inherited_roles: Mapping[str, str],
    auto_axis_roles: frozenset[str],
    catalog_parts: Mapping[str, Any],
    allocator: _PartIdAllocator,
    origin_xz: tuple[int, int],
    size_wd: tuple[int, int],
    facing: str,
    surface_y: int,
    wall_height: int,
    roof_axis: str = "x",
    roof_beam_y: int | None = None,
    constraints: PlacementConstraints | None = None,
) -> list[NormalizedPart]:
    """Story / Roof スコープの ``ops`` を ``symmetry_ops`` で展開し ``NormalizedPart`` 列を返す。"""
    expanded_parts: list[NormalizedPart] = []
    for raw_op in raw_ops:
        if not isinstance(raw_op, Mapping):
            raise WorldForgeError(f"{parent_path}.ops の要素はオブジェクトである必要があります")
        for item, old_frame, md, from_instance in _expand_op_with_frames(
            raw_op,
            parent_path=parent_path,
            defs=defs,
            inherited_roles=inherited_roles,
            auto_axis_roles=auto_axis_roles,
            catalog_parts=catalog_parts,
            allocator=allocator,
            origin_xz=origin_xz,
            size_wd=size_wd,
            facing=facing,
            surface_y=surface_y,
            wall_height=wall_height,
            roof_axis=roof_axis,
            roof_beam_y=roof_beam_y,
        ):
            u_val, v_val, w_val = _project_expanded_coords(
                item,
                old_frame=old_frame,
                origin_xz=origin_xz,
                size_wd=size_wd,
                facing=facing,
                surface_y=surface_y,
                catalog_parts=catalog_parts,
                roof_axis=roof_axis,
            )
            expanded_parts.append(
                _expanded_to_normalized_part(
                    item,
                    parent_path=parent_path,
                    inherited_roles=inherited_roles,
                    auto_axis_roles=auto_axis_roles,
                    catalog_parts=catalog_parts,
                    allocator=allocator,
                    u=u_val,
                    v=v_val,
                    w=w_val,
                    min_density=md,
                    explicit_instance=from_instance,
                    constraints=constraints,
                )
            )
    return expanded_parts


def _validate_unique_source_ids(ir: NormalizedIR) -> None:
    """建物・階層・屋根・全部品の sourceId が一意であることを検証する。"""
    seen: set[str] = set()

    def _register(source_id: str) -> None:
        if source_id in seen:
            raise WorldForgeError(f"sourceId が重複しています: {source_id!r}")
        seen.add(source_id)

    def _register_part(part: NormalizedPart) -> None:
        _register(part.source_id)
        if basic_shape_spec(part.part_type) is not None:
            basic_shape_args(part.part_type, part.props, part.size, part.host, part.source_id)
        elif basic_decor_spec(part.part_type) is not None:
            validate_basic_decor_props(part.part_type, part.props, part.source_id)

    for building in ir.buildings:
        _register(building.source_id)
        for story in building.stories:
            _register(story.source_id)
            for part in story.parts:
                _register_part(part)
        if building.roof is not None:
            _register(building.roof.source_id)
            for part in building.roof.parts:
                _register_part(part)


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
    auto_axis_roles: frozenset[str],
    catalog_parts: Mapping[str, Any],
    allocator: _PartIdAllocator,
    existing_candidates: list[NormalizedPart] = (),  # type: ignore[assignment]
    claimed_ids: set[str] | None = None,
    constraints: PlacementConstraints | None = None,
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

    is_shape = basic_shape_spec(part_type) is not None
    uses_local_origin = is_shape or basic_decor_spec(part_type) is not None
    if uses_local_origin:
        validate_basic_shape_coordinates(raw, str(raw.get("sourceId") or f"{parent_path}.{raw.get('id', part_type)}"))
    if is_shape:
        inherited_roles = _shape_role_blocks(inherited_roles, auto_axis_roles)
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
    props = raw.get("props", {})
    if uses_local_origin:
        if size_raw is not None and (
            not isinstance(size_raw, (list, tuple)) or any(type(v) is not int for v in size_raw)
        ):
            raise WorldForgeError(f"{source_id} の size は正の整数2要素が必要です")
        if not isinstance(props, Mapping):
            raise WorldForgeError(f"{source_id} の props はオブジェクトが必要です")
    if size_raw is not None:
        if len(size_raw) != 2 or int(size_raw[0]) < 1 or int(size_raw[1]) < 1:
            raise WorldForgeError(f"部品 {source_id} の size は正整数2要素が必要です: {size_raw!r}")
        size = (int(size_raw[0]), int(size_raw[1]))

    roles = _merge_roles(inherited_roles, raw.get("roles"), constraints=constraints, source_id=source_id)
    min_density = _validate_optional_min_density(raw, f"部品 {source_id} の minDensity")
    clearances = _parse_part_clearances(raw, source_id)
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
        props=dict(props),
        structural=bool(spec.get("structural", False)),
        stage=str(spec.get("stage", "openings_trims")),
        min_density=min_density,
        clearances=clearances,
        mirrored=bool(raw.get("mirrored", False)),
        explicit_instance=bool(
            raw.get("explicitInstance", raw.get("explicit_instance", False))
        ),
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


def _validate_normalized_roles(
    ir: NormalizedIR, constraints: PlacementConstraints | None, catalog: Mapping[str, Any] | None,
) -> NormalizedIR:
    if constraints is None:
        return ir

    resolved_catalog = catalog if catalog is not None else load_parts_catalog()
    preset = resolved_catalog.get("styles", {}).get(ir.style, {}).get("roles", {})

    def resolve(roles: Mapping[str, str], source_id: str) -> dict[str, str]:
        # 正規化済み IR には指定元の区別がない。プリセットと同じ値は既定ロールとして扱う。
        overrides = {role: block for role, block in roles.items() if preset.get(role) != block}
        return _merge_roles(roles, overrides, constraints=constraints, source_id=source_id)

    def parts(items: Sequence[NormalizedPart]) -> tuple[NormalizedPart, ...]:
        return tuple(replace(part, roles=resolve(part.roles, part.source_id)) for part in items)

    buildings = []
    for building in ir.buildings:
        stories = tuple(
            replace(story, roles=resolve(story.roles, story.source_id), parts=parts(story.parts))
            for story in building.stories
        )
        roof = building.roof
        if roof is not None:
            roof = replace(roof, roles=resolve(roof.roles, roof.source_id), parts=parts(roof.parts))
        buildings.append(replace(
            building, roles=resolve(building.roles, building.source_id), stories=stories, roof=roof,
        ))
    return replace(ir, roles=resolve(ir.roles, "IR"), buildings=tuple(buildings))


def normalize_authoring_ir(
    ir_data: Mapping[str, Any] | NormalizedIR,
    *,
    state_store: Any | None = None,
    catalog: Mapping[str, Any] | None = None,
    existing_ir: NormalizedIR | Mapping[str, Any] | None = None,
    constraints: PlacementConstraints | None = None,
) -> NormalizedIR:
    """簡潔入力 Authoring IR（または正規化 IR 辞書）を内部8層正規化 IR へ補完・変換する。

    - ``style`` プリセットから材質役割と既定屋根仕様を自動補完する。
    - ``id`` / ``sourceId`` 未指定の部品ノードには ``state_store`` の親別単調増加カウンタで
      不変 ``sourceId`` を確定し、既存 ``sourceId`` は絶対に再採番しない。
    - ``existing_ir`` が与えられた場合、既存ビルド更新時に同一部品の確定 ``sourceId`` を
      保持し、新規部品のみ ``next_part_seq`` から採番する。
    """
    # ロール解決時には配置セルが未確定のため、支持と近傍状態の判定はここでは行わない。
    if constraints is not None:
        role_constraints = replace(
            constraints, normal_placement_only=False, survival_state_only=False, respect_physics=False,
        )
    else:
        role_constraints = None

    if isinstance(ir_data, NormalizedIR):
        _validate_unique_source_ids(ir_data)
        return _validate_normalized_roles(ir_data, role_constraints, catalog)

    resolved_catalog = catalog if catalog is not None else load_parts_catalog()
    ir_version = str(ir_data.get("irVersion", AUTHORING_IR_VERSION))
    if ir_version == NORMALIZED_IR_VERSION:
        parsed = NormalizedIR.from_dict(ir_data)
        _validate_unique_source_ids(parsed)
        return _validate_normalized_roles(parsed, role_constraints, resolved_catalog)
    if ir_version != AUTHORING_IR_VERSION:
        raise WorldForgeError(f"未対応の irVersion です: {ir_version!r}")

    style = str(ir_data.get("style", "medieval_cottage"))
    styles = resolved_catalog.get("styles", {})
    if style not in styles:
        raise WorldForgeError(f"未知の style プリセットです: {style!r}")
    style_preset = styles[style]
    catalog_parts = resolved_catalog.get("parts", {})

    style_roles = style_preset.get("roles", {})
    root_palette = _parse_palette_intent(ir_data.get("palette"), "palette")
    palette_resolver = MaterialPaletteResolver(constraints=constraints) if root_palette is not None else None
    root_auto_axis_roles: frozenset[str] = frozenset()
    root_roles = ir_data.get("roles")
    if root_palette is not None:
        assert palette_resolver is not None
        resolved_root_palette = palette_resolver.resolve(root_palette)
        root_base_roles = _merge_roles(style_roles, resolved_root_palette.roles)
        root_auto_axis_roles = resolved_root_palette.auto_axis_roles.difference(root_roles or ())
    else:
        root_base_roles = dict(style_roles)
    global_roles = _merge_roles(root_base_roles, root_roles, constraints=role_constraints)
    root_defs = _parse_defs(ir_data.get("defs"), "defs")
    seed_seq: dict[str, int] = {}
    existing_seq = (
        existing_ir.next_part_seq
        if isinstance(existing_ir, NormalizedIR)
        else (existing_ir.get("nextPartSeq") if isinstance(existing_ir, Mapping) else None)
    )
    for src_seq in (ir_data.get("nextPartSeq"), existing_seq):
        if isinstance(src_seq, Mapping):
            for scope, seq in src_seq.items():
                seq_int = int(seq)
                if seq_int > seed_seq.get(str(scope), 0):
                    seed_seq[str(scope)] = seq_int
    allocator = _PartIdAllocator(state_store, seed_seq=seed_seq)
    existing_by_scope = _index_existing_parts(existing_ir)
    for scope, scope_parts in existing_by_scope.items():
        for existing_part in scope_parts:
            allocator.observe(scope, existing_part.source_id)

    raw_buildings = ir_data.get("buildings")
    if not isinstance(raw_buildings, list) or not raw_buildings:
        raise WorldForgeError("buildings は 1 件以上の配列である必要があります")

    buildings: list[NormalizedBuilding] = []
    seen_building_ids: set[str] = set()
    for raw_b in raw_buildings:
        b_id = str(raw_b["id"])
        envelope = building_envelope(raw_b)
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

        b_palette = _parse_palette_intent(raw_b.get("palette"), f"建物 {b_id} の palette")
        b_role_overrides = raw_b.get("roles")
        if b_palette is not None:
            if palette_resolver is None:
                palette_resolver = MaterialPaletteResolver(constraints=constraints)
            resolved_b_palette = palette_resolver.resolve(b_palette, source_id=b_id)
            b_base_roles = _merge_roles(style_roles, resolved_b_palette.roles)
            b_with_root_explicit = _merge_roles(b_base_roles, root_roles, constraints=role_constraints)
            b_auto_axis_roles = resolved_b_palette.auto_axis_roles.difference(root_roles or ())
        else:
            b_with_root_explicit = global_roles
            b_auto_axis_roles = root_auto_axis_roles
        b_roles = _merge_roles(b_with_root_explicit, b_role_overrides, constraints=role_constraints, source_id=b_id)
        b_auto_axis_roles = b_auto_axis_roles.difference(b_role_overrides or ())
        b_defs = _parse_defs(raw_b.get("defs"), f"{b_id}.defs")
        effective_defs: dict[str, dict[str, Any]] = {**root_defs, **b_defs}
        raw_b_ops = raw_b.get("ops", ())
        if not isinstance(raw_b_ops, Sequence) or isinstance(raw_b_ops, (str, bytes)):
            raise WorldForgeError(f"建物 {b_id} の ops は配列である必要があります")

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
            s_role_overrides = raw_s.get("roles")
            s_roles = _merge_roles(b_roles, s_role_overrides, constraints=role_constraints, source_id=story_source_id)
            s_auto_axis_roles = b_auto_axis_roles.difference(s_role_overrides or ())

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
            story_parts_list = [
                _normalize_part(
                    rp,
                    parent_path=story_source_id,
                    inherited_roles=s_roles,
                    auto_axis_roles=s_auto_axis_roles,
                    catalog_parts=catalog_parts,
                    allocator=allocator,
                    existing_candidates=existing_story_parts,
                    claimed_ids=claimed_story_ids,
                    constraints=role_constraints,
                )
                for rp in raw_parts
            ]
            raw_s_ops = raw_s.get("ops", ())
            if not isinstance(raw_s_ops, Sequence) or isinstance(raw_s_ops, (str, bytes)):
                raise WorldForgeError(f"階層 {story_source_id} の ops は配列である必要があります")
            if raw_s_ops:
                story_parts_list.extend(
                    _expand_scope_ops(
                        raw_s_ops,
                        parent_path=story_source_id,
                        defs=effective_defs,
                        inherited_roles=s_roles,
                        auto_axis_roles=s_auto_axis_roles,
                        catalog_parts=catalog_parts,
                        allocator=allocator,
                        origin_xz=origin_xz,
                        size_wd=size_wd,
                        facing=facing,
                        surface_y=cursor_y + 1,
                        wall_height=max(1, height - 1),
                        constraints=role_constraints,
                    )
                )
            stories.append(
                NormalizedStory(
                    id=s_id,
                    source_id=story_source_id,
                    base_y=cursor_y,
                    height=height,
                    roles=s_roles,
                    parts=tuple(story_parts_list),
                    ops=tuple(copy.deepcopy(dict(op)) for op in raw_s_ops),
                    auto_axis_roles=s_auto_axis_roles,
                )
            )
            cursor_y += height

        if "roof" in raw_b:
            raw_roof = raw_b["roof"]
        else:
            default_roof = style_preset.get("defaultRoof")
            raw_roof = {"type": "gable", **default_roof} if default_roof else {"type": "none"}
        roof: NormalizedRoof | None = None
        if not roof_is_disabled(raw_roof):
            roof_type = str(raw_roof["type"])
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
            r_role_overrides = raw_roof.get("roles")
            r_roles = _merge_roles(b_roles, r_role_overrides, constraints=role_constraints, source_id=roof_source_id)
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
            roof_parts_list = [
                _normalize_part(
                    rp,
                    parent_path=roof_source_id,
                    inherited_roles=r_roles,
                    auto_axis_roles=b_auto_axis_roles.difference(r_role_overrides or ()),
                    catalog_parts=catalog_parts,
                    allocator=allocator,
                    existing_candidates=existing_roof_parts,
                    claimed_ids=claimed_roof_ids,
                    constraints=role_constraints,
                )
                for rp in raw_roof_parts
            ]
            raw_roof_ops = raw_roof.get("ops", ())
            if not isinstance(raw_roof_ops, Sequence) or isinstance(raw_roof_ops, (str, bytes)):
                raise WorldForgeError(f"屋根 {roof_source_id} の ops は配列である必要があります")
            if raw_roof_ops:
                roof_parts_list.extend(
                    _expand_scope_ops(
                        raw_roof_ops,
                        parent_path=roof_source_id,
                        defs=effective_defs,
                        inherited_roles=r_roles,
                        auto_axis_roles=b_auto_axis_roles.difference(r_role_overrides or ()),
                        catalog_parts=catalog_parts,
                        allocator=allocator,
                        origin_xz=origin_xz,
                        size_wd=size_wd,
                        facing=facing,
                        surface_y=cursor_y + 1,
                        wall_height=1,
                        roof_axis=axis,
                        roof_beam_y=cursor_y,
                        constraints=role_constraints,
                    )
                )
            roof = NormalizedRoof(
                source_id=roof_source_id,
                roof_type=roof_type,
                axis=axis,
                overhang=overhang,
                backing=backing,
                base_y=cursor_y + 1,
                roles=r_roles,
                parts=tuple(roof_parts_list),
                irimoya_hip_height=irimoya_hip_height,
                wings=tuple(normalized_wings),
                dormers=tuple(normalized_dormers),
                pitch=roof_pitch,
                profile=roof_profile,
                ridge_style=ridge_style,
                ops=tuple(copy.deepcopy(dict(op)) for op in raw_roof_ops),
                auto_axis_roles=b_auto_axis_roles.difference(r_role_overrides or ()),
            )

        # Building レベルの ops を対象 Story / Roof へ展開・配線
        b_ops_stored: tuple[dict[str, Any], ...] = tuple(copy.deepcopy(dict(op)) for op in raw_b_ops)
        if raw_b_ops:
            story_index_by_id = {s.id: idx for idx, s in enumerate(stories)}
            story_extra_parts: list[list[NormalizedPart]] = [[] for _ in stories]
            roof_extra_parts: list[NormalizedPart] = []

            for raw_op in raw_b_ops:
                if not isinstance(raw_op, Mapping):
                    raise WorldForgeError(f"建物 {b_id} の ops 要素はオブジェクトである必要があります")
                raw_story_ref = raw_op.get("story", 0)
                if isinstance(raw_story_ref, int):
                    base_story_idx = raw_story_ref
                elif isinstance(raw_story_ref, str):
                    if raw_story_ref not in story_index_by_id:
                        raise WorldForgeError(
                            f"建物 {b_id}.ops の対象 story が存在しません: {raw_story_ref!r}"
                        )
                    base_story_idx = story_index_by_id[raw_story_ref]
                else:
                    raise WorldForgeError(
                        f"建物 {b_id}.ops の story 指定が不正です: {raw_story_ref!r}"
                    )
                if base_story_idx < 0 or base_story_idx >= len(stories):
                    raise WorldForgeError(
                        f"建物 {b_id}.ops の story インデックスが範囲外です: {base_story_idx}"
                    )

                base_story = stories[base_story_idx]
                roof_axis_val = roof.axis if roof is not None else "x"
                for item, old_frame, md, from_instance in _expand_op_with_frames(
                    raw_op,
                    parent_path=b_id,
                    defs=effective_defs,
                    inherited_roles=base_story.roles,
                    auto_axis_roles=base_story.auto_axis_roles,
                    catalog_parts=catalog_parts,
                    allocator=allocator,
                    origin_xz=origin_xz,
                    size_wd=size_wd,
                    facing=facing,
                    surface_y=base_story.base_y + 1,
                    wall_height=max(1, base_story.height - 1),
                    roof_axis=roof_axis_val,
                ):
                    if item.host in ("eaves", "gable"):
                        if roof is None:
                            raise WorldForgeError(
                                f"屋根が存在しない建物 {b_id} に対して host={item.host!r} の ops は指定できません"
                            )
                        u_val, v_val, w_val = _project_expanded_coords(
                            item,
                            old_frame=old_frame,
                            origin_xz=origin_xz,
                            size_wd=size_wd,
                            facing=facing,
                            surface_y=roof.base_y,
                            catalog_parts=catalog_parts,
                            roof_axis=roof_axis_val,
                        )
                        roof_extra_parts.append(
                            _expanded_to_normalized_part(
                                item,
                                parent_path=b_id,
                                inherited_roles=roof.roles,
                                auto_axis_roles=roof.auto_axis_roles,
                                catalog_parts=catalog_parts,
                                allocator=allocator,
                                u=u_val,
                                v=v_val,
                                w=w_val,
                                min_density=md,
                                explicit_instance=from_instance,
                                constraints=role_constraints,
                            )
                        )
                    else:
                        target_idx = base_story_idx + item.story_offset
                        if target_idx < 0 or target_idx >= len(stories):
                            raise WorldForgeError(
                                f"建物 {b_id}.ops の展開先階層インデックスが範囲外です: "
                                f"{target_idx}（総階層数={len(stories)}）"
                            )
                        target_story = stories[target_idx]
                        u_val, v_val, w_val = _project_expanded_coords(
                            item,
                            old_frame=old_frame,
                            origin_xz=origin_xz,
                            size_wd=size_wd,
                            facing=facing,
                            surface_y=target_story.base_y + 1,
                            catalog_parts=catalog_parts,
                            roof_axis=roof_axis_val,
                        )
                        story_extra_parts[target_idx].append(
                            _expanded_to_normalized_part(
                                item,
                                parent_path=b_id,
                                inherited_roles=target_story.roles,
                                auto_axis_roles=target_story.auto_axis_roles,
                                catalog_parts=catalog_parts,
                                allocator=allocator,
                                u=u_val,
                                v=v_val,
                                w=w_val,
                                min_density=md,
                                explicit_instance=from_instance,
                                constraints=role_constraints,
                            )
                        )

            for s_idx, extra in enumerate(story_extra_parts):
                if extra:
                    stories[s_idx] = replace(stories[s_idx], parts=(*stories[s_idx].parts, *extra))
            if roof_extra_parts and roof is not None:
                roof = replace(roof, parts=(*roof.parts, *roof_extra_parts))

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
                envelope=envelope,
                entry_anchor_authored=envelope == "none" and (
                    entry_raw is not None or any(
                        part.part_type in ("opening.framed_door", "opening.portico_entry")
                        and part.host in CARDINAL_HOSTS
                        for part in stories_tuple[0].parts
                    )
                ),
                composition=composition,
                plinth=plinth,
                secondary_masses=tuple(secondary_masses_list),
                chimneys=tuple(chimneys_list),
                decoration_density=b_decoration_density,
                defs=b_defs,
                ops=b_ops_stored,
                palette=b_palette,
                auto_axis_roles=b_auto_axis_roles,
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
        defs=root_defs,
        palette=root_palette,
    )
    _validate_unique_source_ids(result)
    return result
