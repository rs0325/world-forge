"""ROI 優先カメラ計画器（WF-15a）。

パッチ直後の変更 AABB・未解決違反 ROI クローズアップ計画（1〜4枚）と、
Stage 確定時の必須視点差分計画（6枚上限）を、同一 revision の既配信ショットを
除外しながら決定論的に生成する。
"""

from __future__ import annotations

import math
from collections.abc import Collection

from worldforge.contracts.types import (
    SHOT_PRESETS,
    OverlayRequest,
    ShotPreset,
    ShotSpec,
    SuggestedCamera,
    ViolationItem,
    ViolationReport,
)
from worldforge.model.errors import WorldForgeError
from worldforge.model.vec import AABB, Vec3
from worldforge.storage.volume import Volume

MAX_STAGE_SHOTS = 6
MAX_ROI_SHOTS = 4

_STAGE_REQUIRED_SHOTS: dict[str, tuple[str, ...]] = {
    "site_anchor": ("orbit_south_east",),
    "structural_frame": ("orbit_south_east", "orbit_north_west", "section_z_mid"),
    "envelope_roof": (
        "elevation_south",
        "elevation_north",
        "elevation_east",
        "elevation_west",
        "eave_upward",
    ),
    "openings_trims": (
        "elevation_south",
        "elevation_north",
        "elevation_east",
        "elevation_west",
        "eave_upward",
        "section_z_mid",
    ),
    "props_weathering": (
        "orbit_south_east",
        "elevation_south",
        "elevation_north",
        "eave_upward",
        "section_y_floor1",
        "section_z_mid",
    ),
}

_SEVERITY_RANK: dict[str, int] = {"error": 0, "warning": 1, "notice": 2}


def required_stage_shot_ids(stage: str | None = None) -> tuple[str, ...]:
    """指定ステージの確定に必要な必須ショット ID 一覧を返す。"""
    if stage is None:
        return _STAGE_REQUIRED_SHOTS["props_weathering"]
    if stage not in _STAGE_REQUIRED_SHOTS:
        raise WorldForgeError(f"未対応の stage です: {stage!r}")
    return _STAGE_REQUIRED_SHOTS[stage]


def _center_of(bounds: AABB) -> tuple[float, float, float]:
    return (
        round((bounds.min.x + bounds.max.x + 1) / 2.0, 3),
        round((bounds.min.y + bounds.max.y + 1) / 2.0, 3),
        round((bounds.min.z + bounds.max.z + 1) / 2.0, 3),
    )


def _camera_from_direction(
    bounds: AABB,
    direction: tuple[float, float, float],
    *,
    distance_scale: float = 1.6,
    min_distance: float = 6.0,
    clip_box: AABB | None = None,
) -> SuggestedCamera:
    tx, ty, tz = _center_of(bounds)
    dx, dy, dz = direction
    length = math.sqrt(dx * dx + dy * dy + dz * dz)
    ux, uy, uz = dx / length, dy / length, dz / length
    span = max(bounds.size.x, bounds.size.y, bounds.size.z)
    dist = max(min_distance, span * distance_scale + 3.0)
    pos = (
        round(tx + ux * dist, 3),
        round(ty + uy * dist, 3),
        round(tz + uz * dist, 3),
    )
    return SuggestedCamera(target=(tx, ty, tz), position=pos, clip_box=clip_box)


def _collect_source_ids_in_bounds(
    volume: Volume,
    bounds: AABB,
    *,
    limit: int = 8,
) -> tuple[str, ...]:
    seen: list[str] = []
    seen_set: set[str] = set()
    for pos, state in volume:
        if state.id == "minecraft:air" or not bounds.contains(pos):
            continue
        sid = volume.source_id_at(pos)
        if sid is not None and sid not in seen_set:
            seen_set.add(sid)
            seen.append(sid)
            if len(seen) >= limit:
                break
    return tuple(seen)


def plan_decor_shots(
    bounds: AABB,
    *,
    u_axis: Vec3,
    w_axis: Vec3,
    prefix: str = "decor",
    section: bool = False,
    section_bounds: AABB | None = None,
) -> tuple[ShotSpec, ...]:
    """装飾の局所正面と斜め45度を撮る。section では横半分を切って奥行きを見せる。"""
    horizontal = u_axis if not u_axis.y else Vec3(w_axis.z, 0, -w_axis.x)
    front = tuple(w_axis)
    if w_axis.y:
        front = (0, w_axis.y, 0.01)
    diagonal = tuple(w_axis + horizontal + (Vec3(0, 1, 0) if not w_axis.y else Vec3(0, 0, 0)))
    if not w_axis.y:
        diagonal = (diagonal[0], 0.32, diagonal[2])
    overlays = OverlayRequest(show_violation_badges=False, show_source_labels=False)
    shots = [
        ShotSpec(f"{prefix}_front", "elevation", camera=_camera_from_direction(bounds, front), overlays=overlays),
        ShotSpec(f"{prefix}_oblique", "orbit", camera=_camera_from_direction(bounds, diagonal), overlays=overlays),
    ]
    if section:
        axis = next(i for i, component in enumerate(horizontal) if component)
        if section_bounds is None:
            behind = w_axis * 2
            section_bounds = AABB(Vec3.min(bounds.min, bounds.min - behind), Vec3.max(bounds.max, bounds.max - behind))
        lo, hi = list(section_bounds.min), list(section_bounds.max)
        mid = (lo[axis] + hi[axis]) // 2
        if horizontal[axis] > 0:
            hi[axis] = mid
        else:
            lo[axis] = mid
        clip = AABB(Vec3.from_seq(lo), Vec3.from_seq(hi))
        direction = tuple(side + forward * 0.72 for side, forward in zip(horizontal, w_axis, strict=True))
        shots.append(ShotSpec(
            f"{prefix}_section", "section",
            camera=_camera_from_direction(clip, direction, distance_scale=1.32, clip_box=clip),
            clip_box=clip, overlays=overlays,
        ))
    return tuple(shots)


def _build_violation_shot(item: ViolationItem, *, preset: ShotPreset = "vanilla") -> ShotSpec:
    camera = item.suggested_camera or _camera_from_direction(
        item.bounds,
        (0.7, 0.35, 0.7),
        distance_scale=2.0,
        min_distance=5.5,
    )
    source_ids = (item.source_id,) if item.source_id is not None else ()
    return ShotSpec(
        shot_id=f"roi_{item.violation_id}",
        kind="violation_closeup",
        preset=preset,
        camera=camera,
        clip_box=camera.clip_box,
        overlays=OverlayRequest(
            show_violation_badges=True,
            show_source_labels=True,
            violation_ids=(item.violation_id,),
            source_ids=source_ids,
        ),
    )


def _build_standard_shot(
    shot_id: str,
    volume_bounds: AABB,
    report: ViolationReport,
    *,
    preset: ShotPreset = "vanilla",
) -> ShotSpec:
    mid_z = (volume_bounds.min.z + volume_bounds.max.z) // 2
    floor1_max_y = min(volume_bounds.max.y, volume_bounds.min.y + 2)
    violation_sources = tuple(
        dict.fromkeys(v.source_id for v in report.violations if v.source_id is not None)
    )

    if shot_id == "orbit_south_east":
        return ShotSpec(
            shot_id=shot_id,
            kind="orbit",
            preset=preset,
            camera=_camera_from_direction(volume_bounds, (0.7, 0.45, 0.7)),
            overlays=OverlayRequest(
                show_violation_badges=True,
                show_source_labels=True,
                source_ids=violation_sources,
            ),
        )
    if shot_id == "orbit_north_west":
        return ShotSpec(
            shot_id=shot_id,
            kind="orbit",
            preset=preset,
            camera=_camera_from_direction(volume_bounds, (-0.7, 0.45, -0.7)),
            overlays=OverlayRequest(
                show_violation_badges=True,
                show_source_labels=True,
                source_ids=violation_sources,
            ),
        )
    if shot_id == "elevation_south":
        return ShotSpec(
            shot_id=shot_id,
            kind="elevation",
            preset=preset,
            camera=_camera_from_direction(volume_bounds, (0.0, 0.15, 1.0)),
            overlays=OverlayRequest(
                show_violation_badges=True,
                show_source_labels=True,
                source_ids=violation_sources,
            ),
        )
    if shot_id == "elevation_north":
        return ShotSpec(
            shot_id=shot_id,
            kind="elevation",
            preset=preset,
            camera=_camera_from_direction(volume_bounds, (0.0, 0.15, -1.0)),
            overlays=OverlayRequest(
                show_violation_badges=True,
                show_source_labels=False,
            ),
        )
    if shot_id == "elevation_east":
        return ShotSpec(
            shot_id=shot_id,
            kind="elevation",
            preset=preset,
            camera=_camera_from_direction(volume_bounds, (1.0, 0.15, 0.0)),
            overlays=OverlayRequest(
                show_violation_badges=True,
                show_source_labels=False,
            ),
        )
    if shot_id == "elevation_west":
        return ShotSpec(
            shot_id=shot_id,
            kind="elevation",
            preset=preset,
            camera=_camera_from_direction(volume_bounds, (-1.0, 0.15, 0.0)),
            overlays=OverlayRequest(
                show_violation_badges=True,
                show_source_labels=False,
            ),
        )
    if shot_id == "eave_upward":
        return ShotSpec(
            shot_id=shot_id,
            kind="eave_upward",
            preset=preset,
            camera=_camera_from_direction(volume_bounds, (0.65, -0.35, 0.65)),
            overlays=OverlayRequest(
                show_violation_badges=True,
                show_source_labels=False,
            ),
        )
    if shot_id == "section_z_mid":
        clip = AABB(
            volume_bounds.min,
            Vec3(volume_bounds.max.x, volume_bounds.max.y, mid_z),
        )
        return ShotSpec(
            shot_id=shot_id,
            kind="section",
            preset=preset,
            camera=_camera_from_direction(clip, (0.0, 0.15, 1.0), clip_box=clip),
            clip_box=clip,
            overlays=OverlayRequest(
                show_violation_badges=True,
                show_source_labels=True,
                source_ids=violation_sources,
            ),
        )
    if shot_id == "section_y_floor1":
        clip = AABB(
            volume_bounds.min,
            Vec3(volume_bounds.max.x, floor1_max_y, volume_bounds.max.z),
        )
        return ShotSpec(
            shot_id=shot_id,
            kind="top",
            preset=preset,
            camera=_camera_from_direction(clip, (0.0, 1.0, 0.01), clip_box=clip),
            clip_box=clip,
            overlays=OverlayRequest(
                show_violation_badges=True,
                show_source_labels=True,
                source_ids=violation_sources,
            ),
        )
    raise WorldForgeError(f"未知の標準ショット ID です: {shot_id!r}")


def plan_inspection_shots(
    volume: Volume,
    report: ViolationReport,
    *,
    changed_bounds: AABB | None = None,
    stage_lock: bool = False,
    delivered_shot_ids: Collection[str] = (),
    max_shots: int = MAX_STAGE_SHOTS,
    stage: str | None = None,
    preset: ShotPreset = "vanilla",
) -> tuple[ShotSpec, ...]:
    """ROI 優先または Stage 確定差分の検査ショット列を決定論的に計画する。

    - ``stage_lock=False``: ``changed_bounds`` 近接と未解決 ``ViolationItem`` の
      ROI クローズアップ（最大 4 枚、かつ ``max_shots`` 以下）を優先計画する。
    - ``stage_lock=True``: 対象ステージの必須視点のうち ``delivered_shot_ids`` に
      含まれない不足分のみを差分計画し、``max_shots <= 6`` 上限内に収める。
    """
    if type(max_shots) is not int or max_shots < 1 or max_shots > MAX_STAGE_SHOTS:
        raise WorldForgeError(f"max_shots は 1..{MAX_STAGE_SHOTS} の整数である必要があります: {max_shots!r}")
    if preset not in SHOT_PRESETS:
        raise WorldForgeError(f"未対応の preset です: {preset!r}")

    volume_bounds = volume.bounds()
    if volume_bounds is None:
        raise WorldForgeError("空の Volume に対して検査ショットを計画できません")

    delivered = set(delivered_shot_ids)
    planned: list[ShotSpec] = []
    seen_ids: set[str] = set()

    def _try_add(spec: ShotSpec, limit: int) -> None:
        if len(planned) >= limit:
            return
        if spec.shot_id in delivered or spec.shot_id in seen_ids:
            return
        seen_ids.add(spec.shot_id)
        planned.append(spec)

    if stage_lock:
        for shot_id in required_stage_shot_ids(stage):
            _try_add(_build_standard_shot(shot_id, volume_bounds, report, preset=preset), max_shots)
        return tuple(planned)

    roi_limit = min(max_shots, MAX_ROI_SHOTS)

    ordered_violations = sorted(
        report.violations,
        key=lambda item: (_SEVERITY_RANK.get(item.severity, 9), item.badge, item.violation_id),
    )
    for item in ordered_violations:
        _try_add(_build_violation_shot(item, preset=preset), roi_limit)

    if changed_bounds is not None:
        changed_sources = _collect_source_ids_in_bounds(volume, changed_bounds)
        changed_spec = ShotSpec(
            shot_id="roi_changed_bounds",
            kind="orbit",
            preset=preset,
            camera=_camera_from_direction(
                changed_bounds,
                (0.7, 0.35, 0.7),
                distance_scale=1.8,
                min_distance=5.5,
            ),
            overlays=OverlayRequest(
                show_violation_badges=True,
                show_source_labels=True,
                source_ids=changed_sources,
            ),
        )
        _try_add(changed_spec, roi_limit)

    if not planned and not ordered_violations and changed_bounds is None:
        _try_add(_build_standard_shot("orbit_south_east", volume_bounds, report, preset=preset), roi_limit)

    return tuple(planned)
