"""Ported/Adapted from mc-blueprint/src/mcblueprint/v2/state_store.py and viewer_input.py (MIT License).

ビルド状態の永続化（buildId + revision 楽観ロック、原子的 os.replace、
親スコープ別単調増加 nextPartSeq による不変 sourceId 発番、MCP/CLI 共通 InspectionState）。
"""

from __future__ import annotations

import json
import math
import os
import re
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path, PureWindowsPath
from typing import Any

from worldforge.model.errors import WorldForgeError
from worldforge.storage._export_utils import DEFAULT_DATA_VERSION, DEFAULT_MINECRAFT_VERSION
from worldforge.storage.output_lock import lock_paths


def identifier(value: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,96}", value) or PureWindowsPath(value).is_reserved():
        raise WorldForgeError("識別子には英数字・ハイフン・下線のみ使用できます（予約名を除く）")
    return value


def confined(root: Path, *parts: str) -> Path:
    path = root.joinpath(*parts)
    if not path.is_relative_to(root) or path.resolve() != path:
        raise WorldForgeError("保存先のリンクや相対参照は使用できません")
    return path


def atomic_write(path: Path, raw: bytes) -> None:
    """同一ディレクトリへ一時ファイルを作成し、``os.replace`` で原子的に置換する。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=f".{path.name}-", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(raw)
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


@dataclass
class InspectionState:
    """MCP / CLI 共通の最小視覚検査状態スロット。"""

    revision: int = 0
    rendered_shots: dict[str, str] = field(default_factory=dict)
    delivered_shots: list[str] = field(default_factory=list)
    l1_emitted: bool = False
    vanilla_delivered_shots: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if type(self.revision) is not int or self.revision < 0:
            raise WorldForgeError("inspection.revision は 0 以上の整数である必要があります")
        if not isinstance(self.rendered_shots, dict) or not all(
            isinstance(k, str) and isinstance(v, str) for k, v in self.rendered_shots.items()
        ):
            raise WorldForgeError("inspection.renderedShots は str -> str 辞書である必要があります")
        if not isinstance(self.delivered_shots, list) or not all(
            isinstance(item, str) for item in self.delivered_shots
        ):
            raise WorldForgeError("inspection.deliveredShots は文字列リストである必要があります")
        if not isinstance(self.l1_emitted, bool):
            raise WorldForgeError("inspection.l1Emitted は真偽値である必要があります")
        if not isinstance(self.vanilla_delivered_shots, list) or not all(
            isinstance(item, str) for item in self.vanilla_delivered_shots
        ):
            raise WorldForgeError("inspection.vanillaDeliveredShots は文字列のリストである必要があります")

    def to_dict(self) -> dict[str, Any]:
        return {
            "revision": self.revision,
            "renderedShots": dict(self.rendered_shots),
            "deliveredShots": list(self.delivered_shots),
            "l1Emitted": self.l1_emitted,
            "vanillaDeliveredShots": list(self.vanilla_delivered_shots),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> InspectionState:
        allowed = {"revision", "renderedShots", "deliveredShots", "l1Emitted", "vanillaDeliveredShots"}
        extra = set(data) - allowed
        if extra:
            raise WorldForgeError(f"inspection に未知のキーがあります: {sorted(extra)}")
        return cls(
            revision=data.get("revision", 0),
            rendered_shots=dict(data.get("renderedShots", {})),
            delivered_shots=list(data.get("deliveredShots", [])),
            l1_emitted=bool(data.get("l1Emitted", False)),
            vanilla_delivered_shots=list(data.get("vanillaDeliveredShots", [])),
        )


@dataclass
class BuildState:
    """1ビルドの現在状態。不変 sourceId 用の親スコープ別単調増加カウンタを保持する。"""

    build_id: str
    revision: int
    format_version: int = 1
    minecraft_version: str = DEFAULT_MINECRAFT_VERSION
    data_version: int = DEFAULT_DATA_VERSION
    stage: str = "site_anchor"
    ir: dict[str, Any] = field(default_factory=dict)
    next_part_seq: dict[str, int] = field(default_factory=dict)
    inspection: InspectionState = field(default_factory=InspectionState)
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        identifier(self.build_id)
        if self.format_version != 1:
            raise WorldForgeError(f"未対応の formatVersion です: {self.format_version}")
        if type(self.revision) is not int or self.revision < 1:
            raise WorldForgeError("revision は 1 以上の整数である必要があります")
        if not isinstance(self.minecraft_version, str) or not self.minecraft_version:
            raise WorldForgeError("minecraftVersion が不正です")
        if type(self.data_version) is not int or self.data_version < 1:
            raise WorldForgeError("dataVersion は正の整数である必要があります")
        if not isinstance(self.stage, str) or not self.stage:
            raise WorldForgeError("stage が不正です")
        if not isinstance(self.ir, dict):
            raise WorldForgeError("ir は辞書である必要があります")
        if not isinstance(self.next_part_seq, dict) or not all(
            isinstance(scope, str) and type(seq) is int and seq >= 0
            for scope, seq in self.next_part_seq.items()
        ):
            raise WorldForgeError("nextPartSeq は str -> 非負整数の辞書である必要があります")
        if not isinstance(self.inspection, InspectionState):
            raise WorldForgeError("inspection は InspectionState である必要があります")
        if not isinstance(self.metadata, dict):
            raise WorldForgeError("metadata は辞書である必要があります")

    def allocate_source_id(self, parent_path: str, short_type: str) -> str:
        """親スコープ別の単調増加カウンタから再採番禁止の不変 sourceId を発番する。"""
        if not isinstance(parent_path, str):
            raise WorldForgeError("parent_path は文字列である必要があります")
        if not isinstance(short_type, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", short_type):
            raise WorldForgeError(f"short_type が不正です: {short_type!r}")
        seq = self.next_part_seq.get(parent_path, 0) + 1
        self.next_part_seq[parent_path] = seq
        if parent_path:
            return f"{parent_path}.{short_type}_{seq}"
        return f"{short_type}_{seq}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "formatVersion": self.format_version,
            "buildId": self.build_id,
            "revision": self.revision,
            "minecraftVersion": self.minecraft_version,
            "dataVersion": self.data_version,
            "stage": self.stage,
            "ir": self.ir,
            "nextPartSeq": dict(self.next_part_seq),
            "inspection": self.inspection.to_dict(),
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BuildState:
        allowed = {
            "formatVersion",
            "buildId",
            "revision",
            "minecraftVersion",
            "dataVersion",
            "stage",
            "ir",
            "nextPartSeq",
            "inspection",
            "metadata",
        }
        extra = set(data) - allowed
        if extra:
            raise WorldForgeError(f"保存状態に未知のキーがあります: {sorted(extra)}")
        inspection_raw = data.get("inspection")
        inspection = (
            InspectionState.from_dict(inspection_raw)
            if isinstance(inspection_raw, dict)
            else InspectionState()
        )
        return cls(
            format_version=data.get("formatVersion", 1),
            build_id=data["buildId"],
            revision=data["revision"],
            minecraft_version=data.get("minecraftVersion", DEFAULT_MINECRAFT_VERSION),
            data_version=data.get("dataVersion", DEFAULT_DATA_VERSION),
            stage=data.get("stage", "site_anchor"),
            ir=data.get("ir", {}),
            next_part_seq=dict(data.get("nextPartSeq", {})),
            inspection=inspection,
            metadata=data.get("metadata", {}),
        )


class RevisionConflict(WorldForgeError):
    """期待リビジョンと現在の保存リビジョンが一致しない場合の競合例外。"""

    def __init__(self, current: BuildState | None) -> None:
        self.revision = current.revision if current else 0
        self.summary = current.metadata if current else {}
        super().__init__("リビジョンが一致しません")


def _unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    data = dict(pairs)
    if len(data) != len(pairs):
        raise WorldForgeError("状態に重複キーがあります")
    return data


def _finite(value: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise WorldForgeError("状態に非有限数があります")
    return number


class StateStore:
    """ビルドごとの最新状態を保存する。新規作成時の期待リビジョンは 0。"""

    def __init__(self, root: str | Path, *, lock_dir: Path | None = None) -> None:
        self.root = Path(root).resolve()
        self._lock_dir = lock_dir

    def _path(self, build_id: str) -> Path:
        return confined(self.root, "builds", identifier(build_id), "state.json")

    def load(self, build_id: str, expected_revision: int | None = None) -> BuildState | None:
        """未作成なら None。``expected_revision`` と一致しない場合は ``RevisionConflict``。"""
        path = self._path(build_id)
        state: BuildState | None = None
        if path.exists():
            raw = json.loads(
                path.read_bytes(),
                object_pairs_hook=_unique,
                parse_constant=_finite,
                parse_float=_finite,
            )
            if raw.get("formatVersion") != 1 or raw.get("buildId") != build_id:
                raise WorldForgeError("保存状態の形式または識別子が一致しません")
            state = BuildState.from_dict(raw)
        if expected_revision is not None and expected_revision != (state.revision if state else 0):
            raise RevisionConflict(state)
        return state

    def save(self, state: BuildState, expected_revision: int) -> None:
        """連続する次のリビジョンだけを楽観ロック付きで原子的に保存する。"""
        path = self._path(state.build_id)
        if state.revision != expected_revision + 1:
            raise WorldForgeError("次のリビジョンを指定してください")
        raw = json.dumps(state.to_dict(), allow_nan=False, ensure_ascii=False)
        try:
            with lock_paths(path, lock_dir=self._lock_dir):
                current = self.load(state.build_id, expected_revision)
                if current is not None:
                    if current.minecraft_version != state.minecraft_version:
                        raise WorldForgeError("同一ビルドの Minecraft 版は変更できません")
                    if current.data_version != state.data_version:
                        raise WorldForgeError("同一ビルドの DataVersion は変更できません")
                    for scope, prev_seq in current.next_part_seq.items():
                        new_seq = state.next_part_seq.get(scope)
                        if new_seq is None or new_seq < prev_seq:
                            raise WorldForgeError(
                                f"nextPartSeq は単調増加である必要があります: {scope} ({prev_seq} -> {new_seq})"
                            )
                atomic_write(path, raw.encode("utf-8"))
        except BlockingIOError as exc:
            raise RevisionConflict(self.load(state.build_id)) from exc

    def update_inspection(
        self,
        build_id: str,
        expected_revision: int,
        inspection: InspectionState,
    ) -> BuildState:
        """同一 revision の単一 InspectionState のみを楽観ロック付きで原子的に更新する。"""
        if inspection.revision != expected_revision:
            raise WorldForgeError(
                f"inspection.revision ({inspection.revision}) は expected_revision ({expected_revision}) と一致する必要があります"
            )
        path = self._path(build_id)
        try:
            with lock_paths(path, lock_dir=self._lock_dir):
                current = self.load(build_id, expected_revision)
                if current is None:
                    raise RevisionConflict(None)
                current.inspection = inspection
                raw = json.dumps(current.to_dict(), allow_nan=False, ensure_ascii=False)
                atomic_write(path, raw.encode("utf-8"))
                return current
        except BlockingIOError as exc:
            raise RevisionConflict(self.load(build_id)) from exc

    def merge_inspection(
        self,
        build_id: str,
        expected_revision: int,
        *,
        rendered_shots: Mapping[str, str],
        delivered_shots: Sequence[str],
        l1_emitted: bool = True,
        synthetic: bool = False,
    ) -> InspectionState:
        """ロック内で最新の永続化状態を読み込み、同一 revision の配信履歴を差分マージ・保存する。"""
        path = self._path(build_id)
        try:
            with lock_paths(path, lock_dir=self._lock_dir):
                current = self.load(build_id, expected_revision)
                if current is None:
                    raise RevisionConflict(None)
                if current.inspection.revision == expected_revision:
                    merged_rendered = dict(current.inspection.rendered_shots)
                    merged_delivered = list(current.inspection.delivered_shots)
                    merged_l1 = current.inspection.l1_emitted or l1_emitted
                    vanilla_delivered = list(current.inspection.vanilla_delivered_shots)
                else:
                    merged_rendered = {}
                    merged_delivered = []
                    merged_l1 = l1_emitted
                    vanilla_delivered = []

                merged_rendered.update(rendered_shots)
                for shot_id in delivered_shots:
                    if shot_id not in merged_delivered:
                        merged_delivered.append(shot_id)
                    if not synthetic and l1_emitted and shot_id not in vanilla_delivered:
                        vanilla_delivered.append(shot_id)

                updated = InspectionState(
                    revision=expected_revision,
                    rendered_shots=merged_rendered,
                    delivered_shots=merged_delivered,
                    l1_emitted=merged_l1,
                    vanilla_delivered_shots=vanilla_delivered,
                )
                current.inspection = updated
                raw = json.dumps(current.to_dict(), allow_nan=False, ensure_ascii=False)
                atomic_write(path, raw.encode("utf-8"))
                return updated
        except BlockingIOError as exc:
            raise RevisionConflict(self.load(build_id)) from exc
