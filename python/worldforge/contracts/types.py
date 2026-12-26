"""WorldForge トラック間最小共有契約の型定義と JSON シリアライズ。

WF-03 (Viewer)・検証エンジン・IR コンパイラ・LiveWorldBridge 間で共有する
ViolationItem / ViolationReport / SuggestedCamera / ShotSpec / OverlayRequest /
OverlayLegend / BlockVisualShape / BlockPhysicalShape を定義する。
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from worldforge.model.block import BlockState
from worldforge.model.errors import WorldForgeError
from worldforge.model.vec import AABB, Vec3
from worldforge.storage._export_utils import DEFAULT_MINECRAFT_VERSION

ViolationSeverity = Literal["error", "warning", "notice"]
ShotKind = Literal[
    "orbit",
    "elevation",
    "eave_upward",
    "section",
    "violation_closeup",
    "top",
]
ShotPreset = Literal["vanilla", "soft", "cinematic", "inspection_edge"]

VIOLATION_SEVERITIES: tuple[str, ...] = ("error", "warning", "notice")
SHOT_KINDS: tuple[str, ...] = (
    "orbit",
    "elevation",
    "eave_upward",
    "section",
    "violation_closeup",
    "top",
)
SHOT_PRESETS: tuple[str, ...] = ("vanilla", "soft", "cinematic", "inspection_edge")

# 6面の正準順序。対向面同士は同一の世界軸 (u, v) を共有し O(1) ビット積できる。
FACE_ORDER: tuple[str, ...] = ("down", "up", "north", "south", "west", "east")
FACE_INDEX: dict[str, int] = {name: i for i, name in enumerate(FACE_ORDER)}
OPPOSITE_FACE: dict[str, str] = {
    "down": "up",
    "up": "down",
    "north": "south",
    "south": "north",
    "west": "east",
    "east": "west",
}
OPPOSITE_FACE_INDEX: tuple[int, ...] = tuple(FACE_INDEX[OPPOSITE_FACE[name]] for name in FACE_ORDER)


def _float_vec3(values: Sequence[float], field_name: str) -> tuple[float, float, float]:
    if len(values) != 3:
        raise WorldForgeError(f"{field_name} は長さ 3 の数値配列である必要があります: {values!r}")
    out = tuple(float(v) for v in values)
    if not all(math.isfinite(v) for v in out):
        raise WorldForgeError(f"{field_name} に非有限数が含まれています: {values!r}")
    return out


def _aabb_to_json(box: AABB) -> list[list[int]]:
    return [box.min.to_list(), box.max.to_list()]


def _aabb_from_json(raw: Any, field_name: str) -> AABB:
    if not isinstance(raw, Sequence) or len(raw) != 2:
        raise WorldForgeError(f"{field_name} は [[minX,minY,minZ],[maxX,maxY,maxZ]] 形式が必要です")
    return AABB(Vec3.from_seq(raw[0]), Vec3.from_seq(raw[1]))


@dataclass(frozen=True, slots=True)
class ResolvedCell:
    """座標・確定 BlockState・不変 sourceId の最小セル表現。"""

    pos: Vec3
    state: BlockState
    source_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "pos": self.pos.to_list(),
            "state": self.state.to_string(),
            "sourceId": self.source_id,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ResolvedCell:
        return cls(
            pos=Vec3.from_seq(data["pos"]),
            state=BlockState.parse(str(data["state"])),
            source_id=data.get("sourceId"),
        )


@dataclass(frozen=True, slots=True)
class SuggestedCamera:
    """カメラ位置・注視点・任意断面 clipBox の共通仕様。"""

    target: tuple[float, float, float]
    position: tuple[float, float, float]
    clip_box: AABB | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "target", _float_vec3(self.target, "target"))
        object.__setattr__(self, "position", _float_vec3(self.position, "position"))

    def to_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {
            "target": list(self.target),
            "position": list(self.position),
        }
        if self.clip_box is not None:
            result["clipBox"] = _aabb_to_json(self.clip_box)
        return result

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> SuggestedCamera:
        clip_raw = data.get("clipBox")
        clip_box = _aabb_from_json(clip_raw, "clipBox") if clip_raw is not None else None
        return cls(
            target=_float_vec3(data["target"], "target"),
            position=_float_vec3(data["position"], "position"),
            clip_box=clip_box,
        )


@dataclass(frozen=True, slots=True)
class ViolationItem:
    """検証エンジンと Viewer で共有する単一違反項目。"""

    violation_id: str
    badge: str
    code: str
    severity: ViolationSeverity
    source_id: str | None
    bounds: AABB
    cells: tuple[Vec3, ...]
    message: str
    suggested_camera: SuggestedCamera | None = None

    def __post_init__(self) -> None:
        if not self.violation_id:
            raise WorldForgeError("violationId は空でない文字列である必要があります")
        if not self.badge:
            raise WorldForgeError("badge は空でない文字列である必要があります")
        if not self.code:
            raise WorldForgeError("code は空でない文字列である必要があります")
        if self.severity not in VIOLATION_SEVERITIES:
            raise WorldForgeError(f"未対応の severity です: {self.severity!r}")
        if not self.message:
            raise WorldForgeError("message は空でない文字列である必要があります")

    def to_dict(self) -> dict[str, Any]:
        return {
            "violationId": self.violation_id,
            "badge": self.badge,
            "code": self.code,
            "severity": self.severity,
            "sourceId": self.source_id,
            "bounds": _aabb_to_json(self.bounds),
            "cells": [cell.to_list() for cell in self.cells],
            "message": self.message,
            "suggestedCamera": (
                self.suggested_camera.to_dict() if self.suggested_camera is not None else None
            ),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ViolationItem:
        cam_raw = data.get("suggestedCamera")
        return cls(
            violation_id=str(data["violationId"]),
            badge=str(data["badge"]),
            code=str(data["code"]),
            severity=data["severity"],
            source_id=data.get("sourceId"),
            bounds=_aabb_from_json(data["bounds"], "bounds"),
            cells=tuple(Vec3.from_seq(cell) for cell in data["cells"]),
            message=str(data["message"]),
            suggested_camera=(
                SuggestedCamera.from_dict(cam_raw) if cam_raw is not None else None
            ),
        )


@dataclass(frozen=True, slots=True)
class ViolationReport:
    """ビルドに対する検証結果レポート。"""

    build_id: str
    revision: int
    violations: tuple[ViolationItem, ...] = ()
    minecraft_version: str = DEFAULT_MINECRAFT_VERSION
    schema_version: str = "worldforge.violation_report.v1"

    def __post_init__(self) -> None:
        if not self.build_id:
            raise WorldForgeError("buildId は空でない文字列である必要があります")
        if type(self.revision) is not int or self.revision < 0:
            raise WorldForgeError("revision は 0 以上の整数である必要があります")

    @property
    def error_count(self) -> int:
        return sum(1 for item in self.violations if item.severity == "error")

    @property
    def warning_count(self) -> int:
        return sum(1 for item in self.violations if item.severity == "warning")

    @property
    def notice_count(self) -> int:
        return sum(1 for item in self.violations if item.severity == "notice")

    @property
    def passed(self) -> bool:
        return self.error_count == 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "schemaVersion": self.schema_version,
            "buildId": self.build_id,
            "revision": self.revision,
            "minecraftVersion": self.minecraft_version,
            "summary": {
                "passed": self.passed,
                "errorCount": self.error_count,
                "warningCount": self.warning_count,
                "noticeCount": self.notice_count,
            },
            "violations": [item.to_dict() for item in self.violations],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ViolationReport:
        return cls(
            schema_version=str(data.get("schemaVersion", "worldforge.violation_report.v1")),
            build_id=str(data["buildId"]),
            revision=int(data["revision"]),
            minecraft_version=str(data.get("minecraftVersion", DEFAULT_MINECRAFT_VERSION)),
            violations=tuple(
                ViolationItem.from_dict(item) for item in data.get("violations", ())
            ),
        )


@dataclass(frozen=True, slots=True)
class OverlayRequest:
    """Viewer 撮影時に重畳するバッジ・sourceId ラベルの指定。"""

    show_violation_badges: bool = True
    show_source_labels: bool = False
    violation_ids: tuple[str, ...] = ()
    source_ids: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "showViolationBadges": self.show_violation_badges,
            "showSourceLabels": self.show_source_labels,
            "violationIds": list(self.violation_ids),
            "sourceIds": list(self.source_ids),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> OverlayRequest:
        return cls(
            show_violation_badges=bool(data.get("showViolationBadges", True)),
            show_source_labels=bool(data.get("showSourceLabels", False)),
            violation_ids=tuple(str(v) for v in data.get("violationIds", ())),
            source_ids=tuple(str(s) for s in data.get("sourceIds", ())),
        )


@dataclass(frozen=True, slots=True)
class ShotSpec:
    """Viewer への単一ショット撮影要求仕様。"""

    shot_id: str
    kind: ShotKind
    preset: ShotPreset = "vanilla"
    width: int = 1024
    height: int = 768
    camera: SuggestedCamera | None = None
    clip_box: AABB | None = None
    overlays: OverlayRequest | None = None

    def __post_init__(self) -> None:
        if not self.shot_id:
            raise WorldForgeError("shotId は空でない文字列である必要があります")
        if self.kind not in SHOT_KINDS:
            raise WorldForgeError(f"未対応の ShotSpec.kind です: {self.kind!r}")
        if self.preset not in SHOT_PRESETS:
            raise WorldForgeError(f"未対応の ShotSpec.preset です: {self.preset!r}")
        if type(self.width) is not int or self.width <= 0:
            raise WorldForgeError("width は正の整数である必要があります")
        if type(self.height) is not int or self.height <= 0:
            raise WorldForgeError("height は正の整数である必要があります")

    def to_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {
            "shotId": self.shot_id,
            "kind": self.kind,
            "preset": self.preset,
            "width": self.width,
            "height": self.height,
        }
        if self.camera is not None:
            result["camera"] = self.camera.to_dict()
        if self.clip_box is not None:
            result["clipBox"] = _aabb_to_json(self.clip_box)
        if self.overlays is not None:
            result["overlays"] = self.overlays.to_dict()
        return result

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ShotSpec:
        cam_raw = data.get("camera")
        clip_raw = data.get("clipBox")
        ov_raw = data.get("overlays")
        return cls(
            shot_id=str(data["shotId"]),
            kind=data["kind"],
            preset=data.get("preset", "vanilla"),
            width=int(data["width"]),
            height=int(data["height"]),
            camera=SuggestedCamera.from_dict(cam_raw) if cam_raw is not None else None,
            clip_box=_aabb_from_json(clip_raw, "clipBox") if clip_raw is not None else None,
            overlays=OverlayRequest.from_dict(ov_raw) if ov_raw is not None else None,
        )


@dataclass(frozen=True, slots=True)
class OverlayBadge:
    """撮影結果に重畳された違反バッジの凡例エントリ。"""

    badge: str
    violation_id: str
    code: str
    severity: ViolationSeverity
    position: tuple[float, float, float]
    source_id: str | None = None

    def __post_init__(self) -> None:
        if self.severity not in VIOLATION_SEVERITIES:
            raise WorldForgeError(f"未対応の severity です: {self.severity!r}")
        object.__setattr__(self, "position", _float_vec3(self.position, "position"))

    def to_dict(self) -> dict[str, Any]:
        return {
            "badge": self.badge,
            "violationId": self.violation_id,
            "code": self.code,
            "severity": self.severity,
            "position": list(self.position),
            "sourceId": self.source_id,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> OverlayBadge:
        return cls(
            badge=str(data["badge"]),
            violation_id=str(data["violationId"]),
            code=str(data["code"]),
            severity=data["severity"],
            position=_float_vec3(data["position"], "position"),
            source_id=data.get("sourceId"),
        )


@dataclass(frozen=True, slots=True)
class OverlaySourceLabel:
    """撮影結果に重畳された不変 sourceId ラベル（例: ``[S1]``）の凡例エントリ。"""

    label: str
    source_id: str
    bounds: AABB | None = None

    def to_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {
            "label": self.label,
            "sourceId": self.source_id,
        }
        if self.bounds is not None:
            result["bounds"] = _aabb_to_json(self.bounds)
        return result

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> OverlaySourceLabel:
        bounds_raw = data.get("bounds")
        return cls(
            label=str(data["label"]),
            source_id=str(data["sourceId"]),
            bounds=_aabb_from_json(bounds_raw, "bounds") if bounds_raw is not None else None,
        )


@dataclass(frozen=True, slots=True)
class OverlayLegend:
    """Viewer 撮影結果に付随する重畳凡例と描画完了メタデータ。"""

    shot_id: str
    revision: int
    pending_chunk_count: int
    badges: tuple[OverlayBadge, ...] = ()
    source_labels: tuple[OverlaySourceLabel, ...] = ()

    def __post_init__(self) -> None:
        if not self.shot_id:
            raise WorldForgeError("shotId は空でない文字列である必要があります")
        if type(self.revision) is not int or self.revision < 0:
            raise WorldForgeError("revision は 0 以上の整数である必要があります")
        if type(self.pending_chunk_count) is not int or self.pending_chunk_count < 0:
            raise WorldForgeError("pendingChunkCount は 0 以上の整数である必要があります")

    def to_dict(self) -> dict[str, Any]:
        return {
            "shotId": self.shot_id,
            "revision": self.revision,
            "pendingChunkCount": self.pending_chunk_count,
            "badges": [badge.to_dict() for badge in self.badges],
            "sourceLabels": [label.to_dict() for label in self.source_labels],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> OverlayLegend:
        return cls(
            shot_id=str(data["shotId"]),
            revision=int(data["revision"]),
            pending_chunk_count=int(data["pendingChunkCount"]),
            badges=tuple(OverlayBadge.from_dict(item) for item in data.get("badges", ())),
            source_labels=tuple(
                OverlaySourceLabel.from_dict(item) for item in data.get("sourceLabels", ())
            ),
        )


def _format_box16(box: tuple[float, float, float, float, float, float]) -> list[int | float]:
    return [int(v) if float(v).is_integer() else float(v) for v in box]


@dataclass(frozen=True, slots=True)
class BlockVisualShape:
    """単一ブロック状態の描画形状（16x16 6面境界ビットマスク正本＋0..16 AABB 群）。

    ``vis_face16`` は ``shape=(6, 4), dtype=np.uint64``。面順は ``FACE_ORDER``
    (down, up, north, south, west, east)。各面の 256 bit は ``idx = v * 16 + u`` で
    ``word = idx >> 6, bit = idx & 63`` に格納される。
    """

    state_key: str
    vis_face16: np.ndarray
    vis_boxes16: tuple[tuple[float, float, float, float, float, float], ...]

    def __post_init__(self) -> None:
        arr = np.asarray(self.vis_face16, dtype=np.uint64)
        if arr.shape != (6, 4):
            raise WorldForgeError(f"visFace16 の形状は (6, 4) である必要があります: {arr.shape}")
        arr = arr.copy()
        arr.setflags(write=False)
        object.__setattr__(self, "vis_face16", arr)

    def face_pixel_count(self, face: str) -> int:
        idx = FACE_INDEX[face]
        return sum(int(word).bit_count() for word in self.vis_face16[idx])

    def face_area(self, face: str) -> float:
        return self.face_pixel_count(face) / 256.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "stateKey": self.state_key,
            "faceOrder": list(FACE_ORDER),
            "visFace16": [
                [f"{int(word):016x}" for word in self.vis_face16[face_idx]]
                for face_idx in range(6)
            ],
            "visBoxes16": [_format_box16(box) for box in self.vis_boxes16],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> BlockVisualShape:
        face_raw = data["visFace16"]
        if len(face_raw) != 6 or any(len(words) != 4 for words in face_raw):
            raise WorldForgeError("visFace16 は 6x4 の 16 進文字列配列である必要があります")
        arr = np.array(
            [[int(str(word), 16) for word in words] for words in face_raw],
            dtype=np.uint64,
        )
        boxes = tuple(
            (
                float(b[0]),
                float(b[1]),
                float(b[2]),
                float(b[3]),
                float(b[4]),
                float(b[5]),
            )
            for b in data.get("visBoxes16", ())
        )
        return cls(state_key=str(data["stateKey"]), vis_face16=arr, vis_boxes16=boxes)


@dataclass(frozen=True, slots=True)
class BlockPhysicalShape:
    """単一ブロック状態の衝突・支持形状契約（M1後半で Java 実行時抽出へ接続）。

    ``sturdy_faces`` は ``FACE_ORDER`` 順の 6 面支持フラグ。
    ``collision_boxes24`` / ``open_collision_boxes24`` は 0..24 量子化 AABB 群。
    """

    state_key: str
    sturdy_faces: tuple[bool, bool, bool, bool, bool, bool]
    collision_boxes24: tuple[tuple[int, int, int, int, int, int], ...]
    open_collision_boxes24: tuple[tuple[int, int, int, int, int, int], ...] | None = None
    support_tags: tuple[str, ...] = ()
    outline_boxes24: tuple[tuple[int, int, int, int, int, int], ...] | None = None

    def __post_init__(self) -> None:
        if len(self.sturdy_faces) != 6:
            raise WorldForgeError("sturdyFaces は長さ 6 の真偽値配列である必要があります")

    def to_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {
            "stateKey": self.state_key,
            "faceOrder": list(FACE_ORDER),
            "sturdyFaces": list(self.sturdy_faces),
            "collisionBoxes24": [list(box) for box in self.collision_boxes24],
            "supportTags": list(self.support_tags),
        }
        if self.open_collision_boxes24 is not None:
            result["openCollisionBoxes24"] = [list(box) for box in self.open_collision_boxes24]
        if self.outline_boxes24 is not None:
            result["outlineBoxes24"] = [list(box) for box in self.outline_boxes24]
        return result

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> BlockPhysicalShape:
        sturdy_raw = data["sturdyFaces"]
        if len(sturdy_raw) != 6:
            raise WorldForgeError("sturdyFaces は長さ 6 の真偽値配列である必要があります")
        open_raw = data.get("openCollisionBoxes24")
        outline_raw = data.get("outlineBoxes24")
        return cls(
            state_key=str(data["stateKey"]),
            sturdy_faces=tuple(bool(v) for v in sturdy_raw),  # type: ignore[arg-type]
            collision_boxes24=tuple(
                tuple(int(v) for v in box)  # type: ignore[misc]
                for box in data.get("collisionBoxes24", ())
            ),
            open_collision_boxes24=(
                tuple(tuple(int(v) for v in box) for box in open_raw)  # type: ignore[misc]
                if open_raw is not None
                else None
            ),
            support_tags=tuple(str(tag) for tag in data.get("supportTags", ())),
            outline_boxes24=(
                tuple(tuple(int(v) for v in box) for box in outline_raw)  # type: ignore[misc]
                if outline_raw is not None
                else None
            ),
        )
