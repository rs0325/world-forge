"""TOML で指定する配置制約と、局所的なブロック候補の判定。"""

from __future__ import annotations

import tomllib
from collections.abc import Mapping
from dataclasses import dataclass, fields
from pathlib import Path

from worldforge.blockdata.index import BlockIndex, BlockRecordV3
from worldforge.contracts.types import FACE_INDEX, OPPOSITE_FACE
from worldforge.ir.auto_state import AutoStateLinker
from worldforge.model.block import BlockState
from worldforge.model.errors import WorldForgeError
from worldforge.model.transform import DIRECTIONS
from worldforge.model.vec import Vec3

_FILENAME = "worldforge.constraints.toml"
_AIR = frozenset({"minecraft:air", "minecraft:cave_air", "minecraft:void_air"})
_PISTON_PARTS = frozenset({"minecraft:moving_piston", "minecraft:piston_head"})


@dataclass(frozen=True, slots=True)
class PlacementConstraints:
    """配置制約。禁止 ID とタグは名前空間付きの集合として保持する。"""

    survival_obtainable_only: bool = False
    survival_constructible_only: bool = False
    normal_placement_only: bool = False
    survival_state_only: bool = False
    respect_physics: bool = False
    use_degrading_blocks: bool = False
    denied_blocks: frozenset[str] = frozenset()
    denied_tags: frozenset[str] = frozenset()

    def copper_variant(self, state: BlockState, index: BlockIndex) -> BlockState:
        """酸化段階と BlockState を保ち、設定に対応する錆止めの有無へ切り替える。"""
        record = index.get(state.id)
        if record is None or record.dynamic_degradation.get("kind") != "copper_oxidation":
            return state
        key = "degradingBlock" if self.use_degrading_blocks else "stableBlock"
        return BlockState(record.dynamic_degradation[key], state.properties)

    def resolve_explicit(
        self,
        state: BlockState,
        index: BlockIndex,
        *,
        neighbors: Mapping[str, BlockState] | None = None,
    ) -> BlockState:
        """明示指定を検証し、銅だけを設定に合わせて切り替える。

        neighbors は対象セルから見た方向と隣接状態の対応。省略方向は空気として扱う。
        指定元または切り替え先が制約に反する場合は WorldForgeError を送出する。
        """
        variant = self.copper_variant(state, index)
        for candidate in (state,) if state == variant else (state, variant):
            reason = self._rejection(candidate, index, neighbors or {})
            if reason is not None:
                raise WorldForgeError(f"{candidate}: {reason}")
        return variant

    def allows_candidate(
        self,
        state: BlockState,
        index: BlockIndex,
        *,
        neighbors: Mapping[str, BlockState] | None = None,
    ) -> bool:
        """指定状態が自動選出の候補になるかを判定する。省略方向は空気として扱う。"""
        adjacent = neighbors or {}
        if self._rejection(state, index, adjacent) is not None:
            return False
        record = index.get(state.id)
        assert record is not None
        degradation = record.dynamic_degradation
        kind = degradation.get("kind")
        if kind == "copper_oxidation":
            return self.copper_variant(state, index) == state
        if kind == "leaf_decay":
            persistent = state.with_defaults(record.default_properties).get("persistent")
            return persistent == degradation["stableValue"]
        if kind == "coral_dry" and state.id == degradation["degradingBlock"]:
            if state.with_defaults(record.default_properties).get("waterlogged") == "true":
                return True
            for block in adjacent.values():
                if block.id in {"minecraft:water", "minecraft:bubble_column"}:
                    return True
                waterlogged = block.get("waterlogged")
                if waterlogged is None and (neighbor_record := index.get(block.id)) is not None:
                    waterlogged = neighbor_record.default_properties.get("waterlogged")
                if waterlogged == "true":
                    return True
            return False
        return kind != "ice_melt" or self.use_degrading_blocks

    def _rejection(
        self, state: BlockState, index: BlockIndex, neighbors: Mapping[str, BlockState]
    ) -> str | None:
        record = index.get(state.id)
        if record is None:
            return "未登録のブロックです"
        if state.id in self.denied_blocks:
            return "禁止ブロックです"
        denied_tags = self.denied_tags & index.block_tags_for(state.id)
        if denied_tags:
            tags = ", ".join(f"#{tag}" for tag in sorted(denied_tags))
            return f"禁止タグに所属しています ({tags})"
        if self.survival_obtainable_only and not record.survival_meta.get("obtainable"):
            return "サバイバルでアイテムとして入手できません"
        if self.survival_constructible_only and not record.survival_meta.get("constructible"):
            return "サバイバルで建築できません"
        for name, value in state.properties:
            if value not in record.properties.get(name, ()):
                return f"不正なブロック状態です ({name}={value})"

        resolved = state.with_defaults(record.default_properties)
        if self.normal_placement_only or self.survival_state_only:
            if not _is_local_state(state, resolved, record, neighbors):
                return "周囲のブロックと両立する状態ではありません"
        if self.normal_placement_only and not _is_normal_placement(resolved, record):
            return "通常の操作で直接成立する状態ではありません"
        if self.respect_physics and not _has_support(resolved, record, index, neighbors):
            return "配置に必要な支持がありません"
        return None


def load_placement_constraints(
    project_root: Path | None = None,
    overrides: Path | str | Mapping[str, object] | None = None,
) -> PlacementConstraints:
    """真偽値は組込み既定値、プロジェクト TOML、明示設定の順に上書きする。

    プロジェクトルートの既定値は作業ディレクトリ。禁止リストは全層の和集合を取る。
    明示ファイルと辞書の形式はそれぞれ [constraints] とその中身。
    読み取りや形式のエラーは WorldForgeError として報告する。
    """
    project_file = (project_root if project_root is not None else Path.cwd()) / _FILENAME
    values = _validate_values(_read_toml(project_file, missing_ok=True))
    if isinstance(overrides, Mapping):
        explicit = _validate_values(overrides)
    elif isinstance(overrides, (Path, str)):
        explicit = _validate_values(_read_toml(Path(overrides)))
    elif overrides is None:
        return PlacementConstraints(**values)
    else:
        raise WorldForgeError("明示設定には TOML のパスまたは辞書を指定してください")
    for key, value in explicit.items():
        previous = values.get(key)
        if isinstance(value, frozenset) and isinstance(previous, frozenset):
            value = previous | value
        values[key] = value
    return PlacementConstraints(**values)


def _read_toml(path: Path, *, missing_ok: bool = False) -> Mapping[str, object]:
    try:
        with path.open("rb") as stream:
            data = tomllib.load(stream)
    except FileNotFoundError as error:
        if missing_ok:
            return {}
        raise WorldForgeError(f"配置制約ファイルが見つかりません: {path}") from error
    except (OSError, ValueError) as error:
        raise WorldForgeError(f"配置制約ファイルを読み込めません: {path}: {error}") from error
    if data.keys() != {"constraints"} or not isinstance(data["constraints"], dict):
        raise WorldForgeError(f"[constraints] テーブルを指定してください: {path}")
    return data["constraints"]


def _validate_values(values: Mapping[str, object]) -> dict[str, bool | frozenset[str]]:
    known_keys = {field.name for field in fields(PlacementConstraints)}
    result: dict[str, bool | frozenset[str]] = {}
    for key, value in values.items():
        if key not in known_keys:
            raise WorldForgeError(f"不明な配置制約です: {key!r}")
        if key in {"denied_blocks", "denied_tags"}:
            if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
                raise WorldForgeError(f"{key} には文字列のリストを指定してください")
            entries = (
                BlockState.parse(item.removeprefix("#") if key == "denied_tags" else item)
                for item in value
            )
            ids = set()
            for entry in entries:
                if entry.properties:
                    raise WorldForgeError(f"{key} には状態を含まない ID を指定してください")
                ids.add(entry.id)
            result[key] = frozenset(ids)
        elif type(value) is bool:
            result[key] = value
        else:
            raise WorldForgeError(f"{key} には真偽値を指定してください")
    return result


def _is_local_state(
    requested: BlockState,
    state: BlockState,
    record: BlockRecordV3,
    neighbors: Mapping[str, BlockState],
) -> bool:
    if record.shape == "slab" and state.get("type") == "double":
        return state.get("waterlogged") != "true"
    if state.id in {"minecraft:iron_door", "minecraft:iron_trapdoor"}:
        return state.get("open") == state.get("powered")
    shape = requested.get("shape")
    if record.shape == "stairs" and shape is not None:
        adjacent = {DIRECTIONS[face]: neighbor for face, neighbor in neighbors.items()}
        linker = AutoStateLinker(runtime_shapes={})
        return linker.stair_shape(Vec3(0, 0, 0), state, adjacent.get) == shape
    if state.id == "minecraft:moving_piston":
        return False
    if state.get("extended") == "true" and state.id in {"minecraft:piston", "minecraft:sticky_piston"}:
        facing = state.get("facing") or "north"
        head = neighbors.get(facing)
        piston_type = "sticky" if state.id == "minecraft:sticky_piston" else "normal"
        return head is not None and head.id == "minecraft:piston_head" and (
            head.get("facing") or "north", head.get("type") or "normal", head.get("short") or "false",
        ) == (facing, piston_type, "false")
    if state.id == "minecraft:piston_head":
        facing = state.get("facing") or "north"
        base = neighbors.get(OPPOSITE_FACE[facing])
        base_id = "minecraft:sticky_piston" if state.get("type") == "sticky" else "minecraft:piston"
        return base is not None and base.id == base_id and base.get("extended") == "true" and (
            base.get("facing") or "north"
        ) == facing and state.get("short") != "true"
    return True


def _is_normal_placement(state: BlockState, record: BlockRecordV3) -> bool:
    if state.id in _PISTON_PARTS or state.get("extended") == "true":
        return False
    return record.shape not in {"door", "trapdoor", "fence_gate"} or state.get("powered") != "true"


def _has_support(
    state: BlockState,
    record: BlockRecordV3,
    index: BlockIndex,
    neighbors: Mapping[str, BlockState],
) -> bool:
    rule = record.survival_rule
    kind = rule.get("kind", "none")
    if kind == "none":
        if not record.physics_flags.get("gravity"):
            return True
        kind = "gravity"
    face = rule.get("face", "down")
    if face == "facing_opposite":
        face = OPPOSITE_FACE[state.get("facing") or "north"]
    if state.get("hanging") == "true":
        face = "up"
    if kind == "multiblock_partner":
        half = state.get("half")
        partner = neighbors.get("down" if half == "upper" else "up")
        if partner is None or partner.id != state.id:
            return False
        partner = partner.with_defaults(record.default_properties)
        if partner != state.with_property("half", "lower" if half == "upper" else "upper"):
            return False
        if half == "upper":
            return True

    support = neighbors.get(face)
    if support is None or support.id in _AIR:
        return False
    if kind == "carpet_like":
        return True
    support_record = index.get(support.id)
    if support_record is None:
        return False
    if kind == "gravity":
        return not support_record.physics_flags.get("replaceable", False)

    support_face = OPPOSITE_FACE[face]
    props = dict(support_record.default_properties) | dict(support.properties)
    for profile in support_record.support_profiles:
        if all(props.get(key) == value for key, value in profile["when"].items()):
            return bool(profile["faces"].get(support_face, {}).get(rule["requiredSupport"]))
    return index.physical_shape(support).sturdy_faces[FACE_INDEX[support_face]]
