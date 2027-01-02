"""WorldForge Authoring IR / 内部8層正規化 IR / コンパイラ出力データ型。"""

from __future__ import annotations

import copy
import json
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal, NoReturn

from jsonschema import Draft202012Validator, validators
from jsonschema.exceptions import ValidationError

from worldforge.ir.constraints import PlacementConstraints
from worldforge.ir.palette_resolver import PaletteIntent
from worldforge.model.block import BlockState
from worldforge.model.errors import WorldForgeError
from worldforge.model.transform import Transform
from worldforge.model.vec import AABB, Vec3
from worldforge.storage.volume import BlockVolume

RoofPitch = Literal["standard", "steep", "shallow"]
RoofProfile = Literal["linear", "curved"]
RidgeStyle = Literal["auto", "beam_and_cap", "compact_slab"]
CardinalFace = Literal["north", "south", "east", "west"]
SecondaryMassKind = Literal["lean_to", "porch", "bay_projection"]
ChimneyFace = Literal["north", "south", "east", "west", "interior"]

AUTHORING_IR_VERSION = "worldforge.authoring.v1"
NORMALIZED_IR_VERSION = "worldforge.normalized.v1"

STAGES: tuple[str, ...] = (
    "site_anchor",
    "structural_frame",
    "envelope_roof",
    "openings_trims",
    "props_weathering",
)
STAGE_INDEX: dict[str, int] = {name: idx for idx, name in enumerate(STAGES)}

_IR_PATH = Path(__file__).resolve().parent
_PACKAGED_DATA = _IR_PATH / "data"
_DATA_PATH = _PACKAGED_DATA if _PACKAGED_DATA.is_dir() else _IR_PATH.parents[2] / "data"
DEFAULT_CATALOG_PATH = _DATA_PATH / "parts" / "cottage_core.json"
LARGE_BUILDING_CATALOG_PATH = _DATA_PATH / "parts" / "large_building.json"
COMPOUND_ROOF_CATALOG_PATH = _DATA_PATH / "parts" / "compound_roof_parts.json"
BASIC_SHAPES_CATALOG_PATH = _DATA_PATH / "parts" / "basic_shapes.json"
BASIC_DECORATIONS_CATALOG_PATH = _DATA_PATH / "parts" / "basic_decorations.json"


@lru_cache(maxsize=8)
def _load_catalog_cached(path_str: str) -> dict[str, Any]:
    path = Path(path_str)
    if not path.exists():
        raise WorldForgeError(f"部品カタログが見つかりません: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def _load_merged_default_catalog() -> dict[str, Any]:
    base = _load_catalog_cached(str(DEFAULT_CATALOG_PATH.resolve()))
    merged: dict[str, Any] = {
        "catalogVersion": base.get("catalogVersion", "worldforge.parts.v1"),
        "styles": dict(base.get("styles", {})),
        "parts": dict(base.get("parts", {})),
    }
    for extra_path in (
        LARGE_BUILDING_CATALOG_PATH, COMPOUND_ROOF_CATALOG_PATH,
        BASIC_SHAPES_CATALOG_PATH, BASIC_DECORATIONS_CATALOG_PATH,
    ):
        resolved_extra = extra_path.resolve()
        if resolved_extra.exists():
            extra = _load_catalog_cached(str(resolved_extra))
            for style_name, style_spec in extra.get("styles", {}).items():
                merged["styles"].setdefault(style_name, style_spec)
            for part_name, part_spec in extra.get("parts", {}).items():
                merged["parts"].setdefault(part_name, part_spec)
    return merged


def load_parts_catalog(path: Path | str | None = None) -> dict[str, Any]:
    """実行可能パラメトリック建築部品カタログを読み込む。

    ``path`` 省略時は ``cottage_core.json``・``large_building.json``・
    ``compound_roof_parts.json``・``basic_shapes.json``・``basic_decorations.json`` を統合ロードする。
    """
    if path is None:
        return _load_merged_default_catalog()
    resolved = Path(path).resolve()
    return _load_catalog_cached(str(resolved))


def basic_shape_spec(part_type: str) -> Mapping[str, Any] | None:
    """基本形状のカタログ定義を返す。"""
    if not part_type.startswith("shape."):
        return None
    return _load_catalog_cached(str(BASIC_SHAPES_CATALOG_PATH))["parts"].get(part_type)


def basic_decor_spec(part_type: str) -> Mapping[str, Any] | None:
    """基本装飾のカタログ定義を返す。"""
    if not part_type.startswith("decor."):
        return None
    return _load_catalog_cached(str(BASIC_DECORATIONS_CATALOG_PATH))["parts"].get(part_type)


def validate_basic_shape_coordinates(fields: Mapping[str, Any], source_id: str) -> None:
    """基本形状の配置座標を整数変換前に検証する。u と v の None は省略を表す。"""
    def is_integer(value: Any) -> bool:
        return isinstance(value, int) and not isinstance(value, bool)

    for key in ("u", "v", "w"):
        if key in fields and not (key != "w" and fields[key] is None) and not is_integer(fields[key]):
            raise WorldForgeError(f"{source_id} の {key} は整数が必要です")
    if "position" in fields:
        position = fields["position"]
        if isinstance(position, Vec3):
            position = tuple(position)
        if (
            not isinstance(position, (list, tuple))
            or len(position) != 3
            or not all(is_integer(value) for value in position)
        ):
            raise WorldForgeError(f"{source_id} の position は整数3要素が必要です")


_SHAPE_VALIDATOR = validators.extend(
    Draft202012Validator,
    type_checker=Draft202012Validator.TYPE_CHECKER.redefine_many({
        "integer": lambda _checker, value: type(value) is int,
        "number": lambda _checker, value: type(value) is int or (
            type(value) is float and math.isfinite(value)
        ),
    }),
)


@lru_cache(maxsize=1)
def _load_authoring_schema() -> dict[str, Any]:
    path = (
        _PACKAGED_DATA / "authoring_ir.schema.json" if _PACKAGED_DATA.is_dir()
        else _DATA_PATH / "schemas" / "authoring_ir.schema.json"
    )
    return json.loads(path.read_text(encoding="utf-8"))


@lru_cache(maxsize=8)
def _part_props_validator(name: str) -> Draft202012Validator:
    defs = _load_authoring_schema()["$defs"]
    return _SHAPE_VALIDATOR({"$defs": defs, "$ref": f"#/$defs/{name}"})


def _geometry_validation_error(error: ValidationError) -> ValidationError:
    while error.validator == "oneOf" and isinstance(error.instance, Mapping):
        kind = error.instance.get("type")
        for i, branch in enumerate(error.schema["oneOf"]):
            types = branch.get("properties", {}).get("type", {})
            if ("const" in types and kind == types["const"]) or kind in types.get("enum", ()):
                error = next(child for child in error.context if child.schema_path[0] == i)
                break
        else:
            break
    return error


def basic_shape_args(
    part_type: str, props: Any, size: tuple[int, int] | None, host: str, source_id: str,
) -> dict[str, Any]:
    """基本形状の props と size を検証し、生成用の寸法・方向を補完する。"""
    spec = basic_shape_spec(part_type)
    assert spec is not None

    def fail(field: str, reason: str) -> NoReturn:
        raise WorldForgeError(f"{source_id} ({part_type}) の {field}: {reason}")

    error = next(_part_props_validator(spec["propsSchema"]).iter_errors(props), None)
    if error is not None:
        if part_type == "shape.geometry":
            error = _geometry_validation_error(error)
        field = ".".join(map(str, error.absolute_path))
        fail(f"props.{field}" if field else "props", error.message)
    if size is not None and (len(size) != 2 or any(type(v) is not int or v < 1 for v in size)):
        fail("size", "正の整数2要素が必要です")

    args = dict(props)
    width, height = size if size is not None else spec["defaultSize"]
    kind = spec["generator"]
    if "defaultSolver" in spec:
        args.setdefault("solver", spec["defaultSolver"])
    normal = host if host in ("north", "south", "east", "west") else "south"
    if kind == "geometry":
        from worldforge.ir.geometry_field import build_geometry_field

        try:
            args["field"] = build_geometry_field(args["geometry"])
        except WorldForgeError as exc:
            fail("props.geometry", str(exc))
        if args.get("carve_host") and args.get("mode") == "place":
            fail("props.mode", "carve_host には difference を指定してください")
    elif kind == "arch":
        args.setdefault("span", width)
        args.setdefault("height", height)
        args.setdefault("normal", normal)
        if args["span"] < 3 or args["height"] < 2:
            fail("span / height", "span は3以上、height は2以上が必要です")
        if args.get("spring_height", 0) >= args["height"]:
            fail("spring_height", "height 未満が必要です")
    elif kind == "cylinder_wall":
        args.setdefault("height", height)
        for opening in args.get("openings", ()):
            if not opening["y_start"] <= opening["y_end"] < args["height"]:
                fail("openings", "0 <= y_start <= y_end < height が必要です")
    elif kind == "disc_floor":
        if args.get("inner_hole_radius", 0) >= args["radius"]:
            fail("inner_hole_radius", "radius 未満が必要です")
    elif kind in ("pitched_plane", "pitched_join"):
        args.setdefault("facing", normal)
        if kind == "pitched_plane":
            args.setdefault("width", width)
            args.setdefault("run", height)
        else:
            args.setdefault("run", width)
            args.setdefault("cross_run", height)
            axis = ("north", "south")
            args.setdefault("cross_facing", "east" if args["facing"] in axis else "north")
            if (args["facing"] in axis) == (args["cross_facing"] in axis):
                fail("cross_facing", "facing と直交する方向が必要です")
        ratio = args.get("slope_ratio")
        if isinstance(ratio, list):
            rise, run = ratio
            if rise * 3 < run or rise > run * 3:
                fail("slope_ratio", "1:3 から 3:1 の範囲が必要です")
    elif kind == "depth_relief":
        args.setdefault("width", width)
        args.setdefault("height", height)
        args.setdefault("depth", 1)
        args.setdefault("normal", normal)
        insets = args.get("insets")
        if insets is not None and (
            len(insets) != abs(args["depth"])
            or any(2 * u >= args["width"] or 2 * v >= args["height"] for u, v in insets)
        ):
            fail("insets", "段数は abs(depth) と一致し、各段に幅と高さが必要です")
    elif kind == "profile_extrusion":
        points = args["path"]
        if args.get("closedLoop") and points[-1] != points[0]:
            points = [*points, points[0]]
        if any(a[1] != b[1] or (a[0] != b[0]) == (a[2] != b[2]) for a, b in zip(points, points[1:])):
            fail("path", "各区間は長さが正で、水平な X 軸または Z 軸に沿う必要があります")
        section = [(cell["s"], cell["v"]) for cell in args["section"]]
        if len(set(section)) != len(section):
            fail("section", "断面の座標が重複しています")

    states = [(key, value) for key, value in args.items() if key == "block" or key.endswith("_block")]
    states.extend(("section.block", cell["block"]) for cell in args.get("section", ()) if "block" in cell)
    for field, value in states:
        try:
            BlockState.parse(value)
        except WorldForgeError as exc:
            fail(field, str(exc))
    return args


class DecorParamsError(WorldForgeError):
    """寸法に連動するパラメータ定義が無効。"""


def validate_resolved_decor_geometry(geometry: Any, source_id: str) -> None:
    """参照を展開した局所幾何を既存の数値制約で検証する。"""
    error = next(_part_props_validator("GeometryNode").iter_errors(geometry), None)
    if error is not None:
        error = _geometry_validation_error(error)
        field = ".".join(("geometry", *map(str, error.absolute_path)))
        raise WorldForgeError(f"{source_id} の {field}: {error.message}")


def validate_basic_decor_props(part_type: str, props: Any, source_id: str) -> None:
    """上書き適用後の基本装飾の入力を検証する。"""
    spec = basic_decor_spec(part_type)
    assert spec is not None
    if part_type == "decor.spiral_wrap" and isinstance(props, Mapping):
        for key in ("total_twist_deg", "pitch", "start_angle_deg"):
            value = props.get(key)
            if isinstance(value, (int, float)):
                try:
                    finite = math.isfinite(value)
                except OverflowError:
                    finite = False
                if not finite:
                    raise WorldForgeError(f"{source_id} の props.{key} は有限数が必要です")
    error = next(_part_props_validator(spec["propsSchema"]).iter_errors(props), None)
    if error is not None:
        field = ".".join(("props", *map(str, error.absolute_path)))
        if part_type == "decor.compose" and tuple(error.absolute_path)[:1] == ("params",):
            raise DecorParamsError(f"{source_id} ({part_type}) の {field}: {error.message}")
        raise WorldForgeError(f"{source_id} ({part_type}) の {field}: {error.message}")
    mask = props.get("inlay_mask")
    if mask is not None and any(len(row) != len(mask[0]) for row in mask):
        raise WorldForgeError(f"{source_id} の props.inlay_mask の全行は同一幅が必要です")
    if part_type == "decor.compose":
        ids = [step["id"] for step in props.get("steps", ())]
        if len(set(ids)) != len(ids):
            raise WorldForgeError(f"{source_id} の props.steps の id が重複しています")


def update_part_props(props: dict[str, Any], patch: Mapping[str, Any]) -> None:
    """部品の props を上書きし、装飾工程の編集だけは ID ごとに上書きする。"""
    previous, edits = props.get("step_edits"), patch.get("step_edits")
    props.update(patch)
    if isinstance(previous, Mapping) and isinstance(edits, Mapping):
        props["step_edits"] = {**previous, **edits}


@dataclass(frozen=True, slots=True)
class ClearanceReservation:
    """開口・採光・動線などのクリアランス予約箱。"""

    owner_id: str
    kind: str
    bounds: AABB

    def to_dict(self) -> dict[str, Any]:
        return {
            "ownerId": self.owner_id,
            "kind": self.kind,
            "bounds": [self.bounds.min.to_list(), self.bounds.max.to_list()],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ClearanceReservation:
        b = data["bounds"]
        return cls(
            owner_id=str(data["ownerId"]),
            kind=str(data["kind"]),
            bounds=AABB(Vec3.from_seq(b[0]), Vec3.from_seq(b[1])),
        )


@dataclass(frozen=True, slots=True)
class CompileNotice:
    """縮退や自動補完などのコンパイラ通知。"""

    code: str
    source_id: str | None
    message: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "sourceId": self.source_id,
            "message": self.message,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CompileNotice:
        return cls(
            code=str(data["code"]),
            source_id=data.get("sourceId"),
            message=str(data["message"]),
        )


@dataclass(frozen=True, slots=True)
class LocalFrame:
    """壁面・軒面・水平面を統一する局所座標系 ``(u, v, w)``。"""

    host: str
    origin: Vec3
    u_axis: Vec3
    v_axis: Vec3
    w_axis: Vec3
    state_transform: Transform

    def to_world(self, u: int, v: int, w: int = 0) -> Vec3:
        """局所整数座標 ``(u, v, w)`` をワールド座標へ変換する。"""
        return self.origin + (self.u_axis * u) + (self.v_axis * v) + (self.w_axis * w)

    def transform_state(self, state: BlockState) -> BlockState:
        """基準向きで記述された BlockState をこのフレームのワールド向きへ回転する。"""
        return self.state_transform.apply_state(state)

    def to_world_aabb(
        self,
        u_range: tuple[int, int],
        v_range: tuple[int, int],
        w_range: tuple[int, int],
    ) -> AABB:
        """局所区間からワールド AABB を生成する。"""
        p0 = self.to_world(u_range[0], v_range[0], w_range[0])
        p1 = self.to_world(u_range[1], v_range[1], w_range[1])
        return AABB.of(p0, p1)


@dataclass(frozen=True, slots=True)
class NormalizedPart:
    """正規化済みの単一建築部品ノード（不変 sourceId 確定済み）。"""

    source_id: str
    host: str
    part_type: str
    u: int | None
    v: int | None
    w: int
    size: tuple[int, int] | None
    roles: dict[str, str]
    props: dict[str, Any]
    structural: bool
    stage: str
    id: str | None = None
    min_density: float | None = None
    clearances: tuple[ClearanceReservation, ...] = ()
    mirrored: bool = False
    explicit_instance: bool = False
    geometry_pose: tuple[float, float, float, float] | None = None
    decor_rotation: int = 0

    def to_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {
            "sourceId": self.source_id,
            "host": self.host,
            "type": self.part_type,
            "u": self.u,
            "v": self.v,
            "w": self.w,
            "size": list(self.size) if self.size is not None else None,
            "roles": dict(self.roles),
            "props": dict(self.props),
            "structural": self.structural,
            "stage": self.stage,
        }
        if self.id is not None:
            result["id"] = self.id
        if self.min_density is not None:
            result["minDensity"] = self.min_density
        if self.clearances:
            result["clearances"] = [c.to_dict() for c in self.clearances]
        if self.mirrored:
            result["mirrored"] = True
        if self.explicit_instance:
            result["explicitInstance"] = True
        if self.geometry_pose is not None:
            result["geometryPose"] = list(self.geometry_pose)
        if self.decor_rotation:
            result["decorRotation"] = self.decor_rotation
        return result

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> NormalizedPart:
        part_type = str(data["type"])
        decor = basic_decor_spec(part_type)
        if basic_shape_spec(part_type) is not None or decor is not None:
            validate_basic_shape_coordinates(data, str(data["sourceId"]))
        size_raw = data.get("size")
        if decor is not None and size_raw is not None and (
            not isinstance(size_raw, (list, tuple))
            or len(size_raw) != 2
            or any(type(value) is not int or value < 1 for value in size_raw)
        ):
            raise WorldForgeError(f"{data['sourceId']} の size は正の整数2要素が必要です")
        if decor is not None:
            validate_basic_decor_props(part_type, data.get("props", {}), str(data["sourceId"]))
        size = (int(size_raw[0]), int(size_raw[1])) if size_raw is not None else None
        raw_min_d = data.get("minDensity", data.get("min_density"))
        raw_clearances = data.get("clearances", ())
        return cls(
            source_id=str(data["sourceId"]),
            id=data.get("id"),
            host=str(data["host"]),
            part_type=part_type,
            u=int(data["u"]) if data.get("u") is not None else None,
            v=int(data["v"]) if data.get("v") is not None else None,
            w=int(data.get("w", 0)),
            size=size,
            roles={str(k): str(v) for k, v in data.get("roles", {}).items()},
            props=dict(data.get("props", {})),
            structural=bool(data.get("structural", False)),
            stage=str(data.get("stage", "openings_trims")),
            min_density=float(raw_min_d) if raw_min_d is not None else None,
            clearances=tuple(ClearanceReservation.from_dict(c) for c in raw_clearances),
            mirrored=bool(data.get("mirrored", False)),
            explicit_instance=bool(
                data.get("explicitInstance", data.get("explicit_instance", False))
            ),
            geometry_pose=tuple(data["geometryPose"]) if "geometryPose" in data else None,
            decor_rotation=data.get("decorRotation", 0),
        )


@dataclass(frozen=True, slots=True)
class NormalizedStory:
    """正規化済みの階層ノード。"""

    id: str
    source_id: str
    base_y: int
    height: int
    roles: dict[str, str]
    parts: tuple[NormalizedPart, ...] = ()
    ops: tuple[dict[str, Any], ...] = ()
    auto_axis_roles: frozenset[str] = frozenset()

    def to_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {
            "id": self.id,
            "sourceId": self.source_id,
            "baseY": self.base_y,
            "height": self.height,
            "roles": dict(self.roles),
            "parts": [p.to_dict() for p in self.parts],
        }
        if self.auto_axis_roles:
            result["autoAxisRoles"] = sorted(self.auto_axis_roles)
        if self.ops:
            result["ops"] = [copy.deepcopy(op) for op in self.ops]
        return result

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> NormalizedStory:
        return cls(
            id=str(data["id"]),
            source_id=str(data["sourceId"]),
            base_y=int(data["baseY"]),
            height=int(data["height"]),
            roles={str(k): str(v) for k, v in data.get("roles", {}).items()},
            parts=tuple(NormalizedPart.from_dict(p) for p in data.get("parts", ())),
            ops=tuple(copy.deepcopy(dict(op)) for op in data.get("ops", ())),
            auto_axis_roles=frozenset(data.get("autoAxisRoles", ())),
        )


@dataclass(frozen=True, slots=True)
class CompositionSpec:
    """建築コンポジション層の設定仕様。"""

    enabled: bool = False
    depth_layering: bool = False
    bay_spacing: int = 4
    auto_size_openings: bool = False
    auto_align_openings: bool = False
    min_delta_l: float = 0.08
    min_delta_e: float = 0.10
    max_opening_ratio: float = 0.45

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "depthLayering": self.depth_layering,
            "baySpacing": self.bay_spacing,
            "autoSizeOpenings": self.auto_size_openings,
            "autoAlignOpenings": self.auto_align_openings,
            "minDeltaL": self.min_delta_l,
            "minDeltaE": self.min_delta_e,
            "maxOpeningRatio": self.max_opening_ratio,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CompositionSpec:
        return cls(
            enabled=bool(data.get("enabled", False)),
            depth_layering=bool(
                data.get("depthLayering", data.get("depth_layering", False))
            ),
            bay_spacing=int(data.get("baySpacing", data.get("bay_spacing", 4))),
            auto_size_openings=bool(
                data.get("autoSizeOpenings", data.get("auto_size_openings", False))
            ),
            auto_align_openings=bool(
                data.get("autoAlignOpenings", data.get("auto_align_openings", False))
            ),
            min_delta_l=float(data.get("minDeltaL", data.get("min_delta_l", 0.08))),
            min_delta_e=float(data.get("minDeltaE", data.get("min_delta_e", 0.10))),
            max_opening_ratio=float(
                data.get("maxOpeningRatio", data.get("max_opening_ratio", 0.45))
            ),
        )


@dataclass(frozen=True, slots=True)
class PlinthSpec:
    """建物の基壇・水切り仕様。"""

    height: int = 1
    water_table: bool = True
    role: str = "foundation"

    def to_dict(self) -> dict[str, Any]:
        return {
            "height": self.height,
            "waterTable": self.water_table,
            "role": self.role,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PlinthSpec:
        return cls(
            height=int(data.get("height", 1)),
            water_table=bool(data.get("waterTable", data.get("water_table", True))),
            role=str(data.get("role", "foundation")),
        )


@dataclass(frozen=True, slots=True)
class SecondaryMassSpec:
    """主棟に付随する副ボリューム（下屋・ポーチ・出窓ベイ）仕様。"""

    id: str
    kind: SecondaryMassKind
    attach_face: CardinalFace
    width: int
    depth: int = 2
    u_offset: int | None = None
    height: int | None = None
    roof_pitch: RoofPitch = "shallow"

    def to_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {
            "id": self.id,
            "kind": self.kind,
            "attachFace": self.attach_face,
            "width": self.width,
            "depth": self.depth,
            "roofPitch": self.roof_pitch,
        }
        if self.u_offset is not None:
            result["uOffset"] = self.u_offset
        if self.height is not None:
            result["height"] = self.height
        return result

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> SecondaryMassSpec:
        raw_attach = data["attachFace"] if "attachFace" in data else data["attach_face"]
        raw_u_offset = data.get("uOffset", data.get("u_offset"))
        raw_height = data.get("height")
        return cls(
            id=str(data["id"]),
            kind=data["kind"],
            attach_face=raw_attach,
            width=int(data["width"]),
            depth=int(data.get("depth", 2)),
            u_offset=int(raw_u_offset) if raw_u_offset is not None else None,
            height=int(raw_height) if raw_height is not None else None,
            roof_pitch=data.get("roofPitch", data.get("roof_pitch", "shallow")),
        )


@dataclass(frozen=True, slots=True)
class ChimneySpec:
    """屋根貫通煙突の仕様。"""

    id: str
    face: ChimneyFace = "north"
    u: int | None = None
    width: int = 1
    top_offset: int = 2
    role: str = "foundation"

    def to_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {
            "id": self.id,
            "face": self.face,
            "width": self.width,
            "topOffset": self.top_offset,
            "role": self.role,
        }
        if self.u is not None:
            result["u"] = self.u
        return result

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ChimneySpec:
        raw_u = data.get("u")
        return cls(
            id=str(data["id"]),
            face=data.get("face", "north"),
            u=int(raw_u) if raw_u is not None else None,
            width=int(data.get("width", 1)),
            top_offset=int(data.get("topOffset", data.get("top_offset", 2))),
            role=str(data.get("role", "foundation")),
        )


@dataclass(frozen=True, slots=True)
class NormalizedRoof:
    """正規化済みの屋根ノード。"""

    source_id: str
    roof_type: str
    axis: str
    overhang: int
    backing: bool
    base_y: int
    roles: dict[str, str]
    parts: tuple[NormalizedPart, ...] = ()
    irimoya_hip_height: int | None = None
    wings: tuple[dict[str, Any], ...] = ()
    dormers: tuple[dict[str, Any], ...] = ()
    pitch: str = "standard"
    profile: str = "linear"
    ridge_style: str = "auto"
    ops: tuple[dict[str, Any], ...] = ()
    auto_axis_roles: frozenset[str] = frozenset()

    def to_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {
            "sourceId": self.source_id,
            "type": self.roof_type,
            "axis": self.axis,
            "overhang": self.overhang,
            "backing": self.backing,
            "baseY": self.base_y,
            "roles": dict(self.roles),
            "parts": [p.to_dict() for p in self.parts],
        }
        if self.auto_axis_roles:
            result["autoAxisRoles"] = sorted(self.auto_axis_roles)
        if self.irimoya_hip_height is not None:
            result["irimoyaHipHeight"] = self.irimoya_hip_height
        if self.wings:
            result["wings"] = [dict(w) for w in self.wings]
        if self.dormers:
            result["dormers"] = [dict(d) for d in self.dormers]
        if self.pitch != "standard":
            result["pitch"] = self.pitch
        if self.profile != "linear":
            result["profile"] = self.profile
        if self.ridge_style != "auto":
            result["ridgeStyle"] = self.ridge_style
        if self.ops:
            result["ops"] = [copy.deepcopy(op) for op in self.ops]
        return result

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> NormalizedRoof:
        raw_hip_h = data.get("irimoyaHipHeight", data.get("irimoya_hip_height"))
        raw_ridge_style = data.get("ridgeStyle", data.get("ridge_style", "auto"))
        return cls(
            source_id=str(data["sourceId"]),
            roof_type=str(data["type"]),
            axis=str(data["axis"]),
            overhang=int(data["overhang"]),
            backing=bool(data.get("backing", True)),
            base_y=int(data["baseY"]),
            roles={str(k): str(v) for k, v in data.get("roles", {}).items()},
            parts=tuple(NormalizedPart.from_dict(p) for p in data.get("parts", ())),
            irimoya_hip_height=int(raw_hip_h) if raw_hip_h is not None else None,
            wings=tuple(dict(w) for w in data.get("wings", ())),
            dormers=tuple(dict(d) for d in data.get("dormers", ())),
            pitch=str(data.get("pitch", "standard")),
            profile=str(data.get("profile", "linear")),
            ridge_style=str(raw_ridge_style),
            ops=tuple(copy.deepcopy(dict(op)) for op in data.get("ops", ())),
            auto_axis_roles=frozenset(data.get("autoAxisRoles", ())),
        )


def building_envelope(data: Mapping[str, Any]) -> Literal["box", "none"]:
    envelope = data.get("envelope", "box")
    if envelope not in ("box", "none"):
        raise WorldForgeError(f"建物 envelope は 'box' または 'none' が必要です: {envelope!r}")
    return envelope


def roof_is_disabled(roof: Any) -> bool:
    if not isinstance(roof, Mapping):
        raise WorldForgeError("建物 roof はオブジェクトで指定してください")
    if "type" not in roof:
        raise WorldForgeError("建物 roof を指定する場合は roof.type が必要です")
    if roof.get("type") != "none":
        return False
    if roof.keys() != {"type"}:
        raise WorldForgeError("roof.type が 'none' のときは type のみ指定できます")
    return True


@dataclass(frozen=True, slots=True)
class NormalizedBuilding:
    """正規化済みの建物ノード。"""

    id: str
    source_id: str
    origin: tuple[int, int]
    base_y: int
    size: tuple[int, int]
    facing: str
    entry_anchor: Vec3
    roles: dict[str, str]
    stories: tuple[NormalizedStory, ...]
    roof: NormalizedRoof | None
    composition: CompositionSpec | None = None
    plinth: PlinthSpec | None = None
    secondary_masses: tuple[SecondaryMassSpec, ...] = ()
    chimneys: tuple[ChimneySpec, ...] = ()
    decoration_density: float | None = None
    defs: dict[str, dict[str, Any]] = field(default_factory=dict)
    ops: tuple[dict[str, Any], ...] = ()
    palette: PaletteIntent | None = None
    auto_axis_roles: frozenset[str] = frozenset()
    envelope: Literal["box", "none"] = "box"
    entry_anchor_authored: bool = False

    @property
    def traversal_entry_anchor(self) -> Vec3 | None:
        """自動外皮の玄関位置、または明示された玄関位置を返す。"""
        return self.entry_anchor if self.envelope == "box" or self.entry_anchor_authored else None

    def to_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {
            "id": self.id,
            "sourceId": self.source_id,
            "origin": list(self.origin),
            "baseY": self.base_y,
            "size": list(self.size),
            "facing": self.facing,
            "entryAnchor": self.entry_anchor.to_list(),
            "roles": dict(self.roles),
            "stories": [s.to_dict() for s in self.stories],
            "roof": self.roof.to_dict() if self.roof is not None else {"type": "none"},
        }
        if self.envelope != "box":
            result["envelope"] = self.envelope
            if self.entry_anchor_authored:
                result["entryAnchorAuthored"] = True
        if self.auto_axis_roles:
            result["autoAxisRoles"] = sorted(self.auto_axis_roles)
        if self.composition is not None:
            result["composition"] = self.composition.to_dict()
        if self.plinth is not None:
            result["plinth"] = self.plinth.to_dict()
        if self.secondary_masses:
            result["secondaryMasses"] = [m.to_dict() for m in self.secondary_masses]
        if self.chimneys:
            result["chimneys"] = [c.to_dict() for c in self.chimneys]
        if self.decoration_density is not None:
            result["decorationDensity"] = self.decoration_density
        if self.defs:
            result["defs"] = {str(k): copy.deepcopy(v) for k, v in self.defs.items()}
        if self.ops:
            result["ops"] = [copy.deepcopy(op) for op in self.ops]
        if self.palette is not None:
            result["palette"] = self.palette.to_dict()
        return result

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> NormalizedBuilding:
        envelope = building_envelope(data)
        roof_raw = data.get("roof", {"type": "none"})
        no_roof = roof_is_disabled(roof_raw)
        comp_raw = data.get("composition")
        plinth_raw = data.get("plinth")
        masses_raw = data.get("secondaryMasses", data.get("secondary_masses", ()))
        chimneys_raw = data.get("chimneys", ())
        raw_dd = data.get("decorationDensity", data.get("decoration_density"))
        raw_defs = data.get("defs")
        defs = (
            {str(k): copy.deepcopy(dict(v)) for k, v in raw_defs.items()}
            if isinstance(raw_defs, Mapping)
            else {}
        )
        raw_palette = data.get("palette")
        palette = (
            raw_palette
            if isinstance(raw_palette, PaletteIntent)
            else PaletteIntent.from_dict(raw_palette)
            if isinstance(raw_palette, Mapping)
            else None
        )
        return cls(
            id=str(data["id"]),
            source_id=str(data["sourceId"]),
            origin=(int(data["origin"][0]), int(data["origin"][1])),
            base_y=int(data["baseY"]),
            size=(int(data["size"][0]), int(data["size"][1])),
            facing=str(data["facing"]),
            entry_anchor=Vec3.from_seq(data["entryAnchor"]),
            roles={str(k): str(v) for k, v in data.get("roles", {}).items()},
            stories=tuple(NormalizedStory.from_dict(s) for s in data["stories"]),
            roof=None if no_roof else NormalizedRoof.from_dict(roof_raw),
            envelope=envelope,
            entry_anchor_authored=data.get("entryAnchorAuthored", False),
            composition=(
                comp_raw
                if isinstance(comp_raw, CompositionSpec)
                else CompositionSpec.from_dict(comp_raw)
                if isinstance(comp_raw, Mapping)
                else None
            ),
            plinth=(
                plinth_raw
                if isinstance(plinth_raw, PlinthSpec)
                else PlinthSpec.from_dict(plinth_raw)
                if isinstance(plinth_raw, Mapping)
                else None
            ),
            secondary_masses=tuple(
                m if isinstance(m, SecondaryMassSpec) else SecondaryMassSpec.from_dict(m)
                for m in masses_raw
            ),
            chimneys=tuple(
                c if isinstance(c, ChimneySpec) else ChimneySpec.from_dict(c)
                for c in chimneys_raw
            ),
            decoration_density=float(raw_dd) if raw_dd is not None else None,
            defs=defs,
            ops=tuple(copy.deepcopy(dict(op)) for op in data.get("ops", ())),
            palette=palette,
            auto_axis_roles=frozenset(data.get("autoAxisRoles", ())),
        )


@dataclass(frozen=True, slots=True)
class NormalizedIR:
    """内部8層正規化 IR（Site -> District -> Building -> Story -> Envelope/Roof -> Part -> Roles）。"""

    ir_version: str
    style: str
    site: dict[str, Any]
    district: dict[str, Any]
    roles: dict[str, str]
    buildings: tuple[NormalizedBuilding, ...]
    next_part_seq: dict[str, int] = field(default_factory=dict)
    material_shader: dict[str, Any] | str | None = None
    weathering: dict[str, Any] | None = None
    decoration_density: float | None = None
    defs: dict[str, dict[str, Any]] = field(default_factory=dict)
    palette: PaletteIntent | None = None

    def to_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {
            "irVersion": self.ir_version,
            "style": self.style,
            "site": dict(self.site),
            "district": dict(self.district),
            "roles": dict(self.roles),
            "buildings": [b.to_dict() for b in self.buildings],
            "nextPartSeq": dict(self.next_part_seq),
        }
        if self.material_shader is not None:
            result["materialShader"] = (
                dict(self.material_shader)
                if isinstance(self.material_shader, Mapping)
                else self.material_shader
            )
        if self.weathering is not None:
            result["weathering"] = dict(self.weathering)
        if self.decoration_density is not None:
            result["decorationDensity"] = self.decoration_density
        if self.defs:
            result["defs"] = {str(k): copy.deepcopy(v) for k, v in self.defs.items()}
        if self.palette is not None:
            result["palette"] = self.palette.to_dict()
        return result

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> NormalizedIR:
        raw_shader = data.get("materialShader")
        material_shader: dict[str, Any] | str | None
        if isinstance(raw_shader, Mapping):
            material_shader = dict(raw_shader)
        elif isinstance(raw_shader, str):
            material_shader = raw_shader
        else:
            material_shader = None
        raw_weather = data.get("weathering")
        weathering = dict(raw_weather) if isinstance(raw_weather, Mapping) else None
        raw_dd = data.get("decorationDensity", data.get("decoration_density"))
        raw_defs = data.get("defs")
        defs = (
            {str(k): copy.deepcopy(dict(v)) for k, v in raw_defs.items()}
            if isinstance(raw_defs, Mapping)
            else {}
        )
        raw_palette = data.get("palette")
        palette = (
            raw_palette
            if isinstance(raw_palette, PaletteIntent)
            else PaletteIntent.from_dict(raw_palette)
            if isinstance(raw_palette, Mapping)
            else None
        )
        return cls(
            ir_version=str(data.get("irVersion", NORMALIZED_IR_VERSION)),
            style=str(data["style"]),
            site=dict(data.get("site", {})),
            district=dict(data.get("district", {})),
            roles={str(k): str(v) for k, v in data.get("roles", {}).items()},
            buildings=tuple(NormalizedBuilding.from_dict(b) for b in data["buildings"]),
            next_part_seq={str(k): int(v) for k, v in data.get("nextPartSeq", {}).items()},
            material_shader=material_shader,
            weathering=weathering,
            decoration_density=float(raw_dd) if raw_dd is not None else None,
            defs=defs,
            palette=palette,
        )


@dataclass(frozen=True, slots=True)
class CompileResult:
    """Authoring IR / Normalized IR コンパイル結果一式。"""

    volume: BlockVolume
    normalized_ir: NormalizedIR
    clearances: tuple[ClearanceReservation, ...]
    notices: tuple[CompileNotice, ...]
    entry_anchor: Vec3 | None
    stage: str
    structural_source_ids: frozenset[str] = frozenset()
    traversal_targets: tuple[Vec3, ...] = ()
    locked_stair_positions: frozenset[Vec3] = frozenset()
    metadata: Mapping[str, Any] = field(default_factory=dict)
    placement_constraints: PlacementConstraints | None = None
