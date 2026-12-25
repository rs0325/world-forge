"""3トラック共通の「小住宅リファレンス fixture」（正常・欠陥）の決定論的ビルダーと I/O。

基準版 26.4.1 (DataVersion 5141)。不変 sourceId 付き BlockVolume と期待 ViolationReport、
推奨 ShotSpec 一式を提供する。
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from worldforge.contracts.types import (
    OverlayRequest,
    ResolvedCell,
    ShotSpec,
    SuggestedCamera,
    ViolationItem,
    ViolationReport,
)
from worldforge.model.block import BlockState
from worldforge.model.errors import WorldForgeError
from worldforge.model.vec import AABB, Vec3
from worldforge.storage._export_utils import DEFAULT_DATA_VERSION, DEFAULT_MINECRAFT_VERSION
from worldforge.storage.volume import BlockVolume

SMALL_HOUSE_SCHEMA_VERSION = "worldforge.small_house_fixture.v1"

# 玄関扉（南面 x=4, z=6）の屋内外クリアランス予約箱
DOOR_EXTERIOR_CLEARANCE = AABB(Vec3(4, 1, 7), Vec3(4, 2, 7))
DOOR_INTERIOR_CLEARANCE = AABB(Vec3(4, 1, 5), Vec3(4, 2, 5))


@dataclass(frozen=True, slots=True)
class SmallHouseFixture:
    """正常または欠陥の小住宅リファレンス fixture 一式。"""

    name: str
    minecraft_version: str
    data_version: int
    entry_anchor: Vec3
    door_clearances: tuple[AABB, ...]
    volume: BlockVolume
    expected_report: ViolationReport
    recommended_shots: tuple[ShotSpec, ...]

    @property
    def bounds(self) -> AABB:
        b = self.volume.bounds()
        if b is None:
            raise WorldForgeError("空の fixture は bounds を持ちません")
        return b

    @property
    def source_ids(self) -> tuple[str, ...]:
        return tuple(sorted(sid for sid in self.volume.source_id_table if sid is not None))

    def to_dict(self) -> dict[str, Any]:
        cells = sorted(
            (
                ResolvedCell(pos=pos, state=state, source_id=self.volume.source_id_at(pos))
                for pos, state in self.volume
            ),
            key=lambda c: (c.pos.y, c.pos.z, c.pos.x),
        )
        b = self.bounds
        return {
            "schemaVersion": SMALL_HOUSE_SCHEMA_VERSION,
            "name": self.name,
            "minecraftVersion": self.minecraft_version,
            "dataVersion": self.data_version,
            "entryAnchor": self.entry_anchor.to_list(),
            "bounds": [b.min.to_list(), b.max.to_list()],
            "doorClearances": [
                [box.min.to_list(), box.max.to_list()] for box in self.door_clearances
            ],
            "sourceIds": list(self.source_ids),
            "cells": [cell.to_dict() for cell in cells],
            "expectedReport": self.expected_report.to_dict(),
            "recommendedShots": [shot.to_dict() for shot in self.recommended_shots],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> SmallHouseFixture:
        if data.get("schemaVersion") != SMALL_HOUSE_SCHEMA_VERSION:
            raise WorldForgeError(f"未対応の fixture schemaVersion です: {data.get('schemaVersion')!r}")
        vol = BlockVolume()
        for raw_cell in data["cells"]:
            cell = ResolvedCell.from_dict(raw_cell)
            vol.set(cell.pos, cell.state, source_id=cell.source_id)
        clearances = tuple(
            AABB(Vec3.from_seq(item[0]), Vec3.from_seq(item[1]))
            for item in data.get("doorClearances", ())
        )
        return cls(
            name=str(data["name"]),
            minecraft_version=str(data["minecraftVersion"]),
            data_version=int(data["dataVersion"]),
            entry_anchor=Vec3.from_seq(data["entryAnchor"]),
            door_clearances=clearances,
            volume=vol,
            expected_report=ViolationReport.from_dict(data["expectedReport"]),
            recommended_shots=tuple(
                ShotSpec.from_dict(item) for item in data.get("recommendedShots", ())
            ),
        )


def _recommended_shots(include_violation_closeup: bool) -> tuple[ShotSpec, ...]:
    shots: list[ShotSpec] = [
        ShotSpec(
            shot_id="south_elevation",
            kind="elevation",
            preset="vanilla",
            width=1024,
            height=768,
            camera=SuggestedCamera(target=(4.0, 4.0, 3.0), position=(4.0, 4.5, 19.0)),
            overlays=OverlayRequest(
                show_violation_badges=include_violation_closeup,
                show_source_labels=True,
            ),
        ),
        ShotSpec(
            shot_id="eave_upward",
            kind="eave_upward",
            preset="inspection_edge",
            width=1024,
            height=768,
            camera=SuggestedCamera(target=(4.0, 5.2, 6.5), position=(9.5, 2.2, 12.5)),
            overlays=OverlayRequest(show_violation_badges=include_violation_closeup),
        ),
        ShotSpec(
            shot_id="section_z_mid",
            kind="section",
            preset="inspection_edge",
            width=1024,
            height=768,
            camera=SuggestedCamera(target=(4.0, 4.5, 3.0), position=(4.0, 5.0, 17.0)),
            clip_box=AABB(Vec3(-1, 0, -1), Vec3(9, 11, 3)),
            overlays=OverlayRequest(
                show_violation_badges=include_violation_closeup,
                show_source_labels=True,
            ),
        ),
    ]
    if include_violation_closeup:
        shots.append(
            ShotSpec(
                shot_id="violation_v3_roof_pinhole",
                kind="violation_closeup",
                preset="inspection_edge",
                width=1024,
                height=768,
                camera=SuggestedCamera(
                    target=(4.5, 6.5, 5.5),
                    position=(8.5, 5.0, 2.5),
                    clip_box=AABB(Vec3(1, 3, 2), Vec3(7, 9, 7)),
                ),
                clip_box=AABB(Vec3(1, 3, 2), Vec3(7, 9, 7)),
                overlays=OverlayRequest(
                    show_violation_badges=True,
                    show_source_labels=True,
                    violation_ids=("v3_roof_pinhole",),
                ),
            )
        )
    return tuple(shots)


def _build_base_small_house_volume() -> BlockVolume:
    """接地・接触・裏打ち・扉クリアランスを満たす 9x7 切妻小住宅 BlockVolume を構築する。"""
    vol = BlockVolume()

    stone_bricks = BlockState.parse("minecraft:stone_bricks")
    oak_planks = BlockState.parse("minecraft:oak_planks")
    oak_log_y = BlockState.parse("minecraft:oak_log[axis=y]")
    oak_log_x = BlockState.parse("minecraft:oak_log[axis=x]")
    oak_log_z = BlockState.parse("minecraft:oak_log[axis=z]")
    pane_ew = BlockState.parse("minecraft:glass_pane[east=true,north=false,south=false,west=true]")
    pane_ns = BlockState.parse("minecraft:glass_pane[east=false,north=true,south=true,west=false]")

    # 1. 石基礎 (y=0 外周) と床 (y=0 内部)
    for x in range(0, 9):
        for z in range(0, 7):
            if x in (0, 8) or z in (0, 6):
                vol.set(Vec3(x, 0, z), stone_bricks, source_id="cottage.foundation")
            else:
                vol.set(Vec3(x, 0, z), oak_planks, source_id="cottage.s1.floor")
    # 玄関踏段
    vol.set(
        Vec3(4, 0, 7),
        BlockState.parse("minecraft:stone_brick_slab[type=bottom]"),
        source_id="cottage.s1.opening.framed_door_1",
    )

    # 2. 四隅の柱 (y=1..4)
    for cx, cz in ((0, 0), (8, 0), (0, 6), (8, 6)):
        for y in range(1, 5):
            vol.set(Vec3(cx, y, cz), oak_log_y, source_id="cottage.s1.frame.pillars")

    # 3. 1階外壁 (y=1..3)
    for x in range(1, 8):
        for y in range(1, 4):
            vol.set(Vec3(x, y, 6), oak_planks, source_id="cottage.s1.walls.south")
            vol.set(Vec3(x, y, 0), oak_planks, source_id="cottage.s1.walls.north")
    for z in range(1, 6):
        for y in range(1, 4):
            vol.set(Vec3(0, y, z), oak_planks, source_id="cottage.s1.walls.west")
            vol.set(Vec3(8, y, z), oak_planks, source_id="cottage.s1.walls.east")

    # 4. 玄関扉（南面 x=4, z=6）
    vol.set(
        Vec3(4, 1, 6),
        BlockState.parse("minecraft:oak_door[facing=north,half=lower,hinge=left,open=false]"),
        source_id="cottage.s1.opening.framed_door_1",
    )
    vol.set(
        Vec3(4, 2, 6),
        BlockState.parse("minecraft:oak_door[facing=north,half=upper,hinge=left,open=false]"),
        source_id="cottage.s1.opening.framed_door_1",
    )
    vol.set(
        Vec3(4, 3, 6),
        BlockState.parse("minecraft:oak_stairs[facing=north,half=top,shape=straight]"),
        source_id="cottage.s1.opening.framed_door_1",
    )

    # 5. 南面両脇の鎧戸付き窓（後退ガラス＋上下階段枠＋両脇トラップドア鎧戸）
    shutter_south = BlockState.parse("minecraft:spruce_trapdoor[facing=south,half=bottom,open=true]")
    sill_south = BlockState.parse("minecraft:oak_stairs[facing=north,half=top,shape=straight]")
    lintel_south = BlockState.parse("minecraft:oak_stairs[facing=north,half=bottom,shape=straight]")
    for win_idx, wx in ((1, 2), (2, 6)):
        sid = f"cottage.s1.opening.shuttered_window_{win_idx}"
        vol.set(Vec3(wx, 1, 6), sill_south, source_id=sid)
        vol.set(Vec3(wx, 2, 6), pane_ew, source_id=sid)
        vol.set(Vec3(wx, 3, 6), lintel_south, source_id=sid)
        vol.set(Vec3(wx - 1, 2, 7), shutter_south, source_id=sid)
        vol.set(Vec3(wx + 1, 2, 7), shutter_south, source_id=sid)

    # 北面中央の鎧戸付き窓
    sid_north = "cottage.s1.opening.shuttered_window_3"
    shutter_north = BlockState.parse("minecraft:spruce_trapdoor[facing=north,half=bottom,open=true]")
    vol.set(
        Vec3(4, 1, 0),
        BlockState.parse("minecraft:oak_stairs[facing=south,half=top,shape=straight]"),
        source_id=sid_north,
    )
    vol.set(Vec3(4, 2, 0), pane_ew, source_id=sid_north)
    vol.set(
        Vec3(4, 3, 0),
        BlockState.parse("minecraft:oak_stairs[facing=south,half=bottom,shape=straight]"),
        source_id=sid_north,
    )
    vol.set(Vec3(3, 2, -1), shutter_north, source_id=sid_north)
    vol.set(Vec3(5, 2, -1), shutter_north, source_id=sid_north)

    # 東西面の小窓
    vol.set(Vec3(0, 2, 3), pane_ns, source_id="cottage.s1.opening.side_window_west")
    vol.set(Vec3(8, 2, 3), pane_ns, source_id="cottage.s1.opening.side_window_east")

    # 6. 桁・梁 (y=4)
    for x in range(1, 8):
        vol.set(Vec3(x, 4, 0), oak_log_x, source_id="cottage.s1.frame.beams")
        vol.set(Vec3(x, 4, 6), oak_log_x, source_id="cottage.s1.frame.beams")
    for z in range(1, 6):
        vol.set(Vec3(0, 4, z), oak_log_z, source_id="cottage.s1.frame.beams")
        vol.set(Vec3(8, 4, z), oak_log_z, source_id="cottage.s1.frame.beams")

    # 7. 軒持ち送り (beam_corbel, y=4)
    corbel_south = BlockState.parse("minecraft:oak_stairs[facing=north,half=top,shape=straight]")
    corbel_north = BlockState.parse("minecraft:oak_stairs[facing=south,half=top,shape=straight]")
    for cx in (0, 4, 8):
        vol.set(Vec3(cx, 4, 7), corbel_south, source_id="cottage.roof.corbels")
        vol.set(Vec3(cx, 4, -1), corbel_north, source_id="cottage.roof.corbels")

    # 8. 妻壁（x=0, x=8 の三角形）
    for gx in (0, 8):
        for z in range(1, 6):
            vol.set(Vec3(gx, 5, z), oak_planks, source_id="cottage.roof.gable_wall")
        for z in range(2, 5):
            vol.set(Vec3(gx, 6, z), oak_planks, source_id="cottage.roof.gable_wall")
        vol.set(Vec3(gx, 7, 3), oak_planks, source_id="cottage.roof.gable_wall")

    # 9. 切妻屋根（X軸棟 z=3、オーバーハング 1、全段に逆さ階段裏打ち付き）
    slope_north = BlockState.parse("minecraft:spruce_stairs[facing=south,half=bottom,shape=straight]")
    slope_south = BlockState.parse("minecraft:spruce_stairs[facing=north,half=bottom,shape=straight]")
    back_north = BlockState.parse("minecraft:spruce_stairs[facing=north,half=top,shape=straight]")
    back_south = BlockState.parse("minecraft:spruce_stairs[facing=south,half=top,shape=straight]")
    ridge_cap = BlockState.parse("minecraft:spruce_slab[type=bottom]")

    for x in range(-1, 10):
        # 軒先 (y=5, z=-1 / z=7)
        vol.set(Vec3(x, 5, -1), slope_north, source_id="cottage.roof.gable")
        vol.set(Vec3(x, 5, 7), slope_south, source_id="cottage.roof.gable")

        # 1段目裏打ち (y=5, z=0 / z=6)
        if x in (-1, 9):
            vol.set(Vec3(x, 5, 0), back_north, source_id="cottage.roof.bargeboard")
            vol.set(Vec3(x, 5, 6), back_south, source_id="cottage.roof.bargeboard")
        else:
            vol.set(Vec3(x, 5, 0), oak_planks, source_id="cottage.roof.gable")
            vol.set(Vec3(x, 5, 6), oak_planks, source_id="cottage.roof.gable")

        # 1段目屋根面 (y=6, z=0 / z=6)
        vol.set(Vec3(x, 6, 0), slope_north, source_id="cottage.roof.gable")
        vol.set(Vec3(x, 6, 6), slope_south, source_id="cottage.roof.gable")

        # 2段目裏打ち (y=6, z=1 / z=5)
        if x not in (0, 8):
            sid = "cottage.roof.bargeboard" if x in (-1, 9) else "cottage.roof.backing"
            vol.set(Vec3(x, 6, 1), back_north, source_id=sid)
            vol.set(Vec3(x, 6, 5), back_south, source_id=sid)
        else:
            vol.set(Vec3(x, 6, 1), oak_planks, source_id="cottage.roof.gable_wall")
            vol.set(Vec3(x, 6, 5), oak_planks, source_id="cottage.roof.gable_wall")

        # 2段目屋根面 (y=7, z=1 / z=5)
        vol.set(Vec3(x, 7, 1), slope_north, source_id="cottage.roof.gable")
        vol.set(Vec3(x, 7, 5), slope_south, source_id="cottage.roof.gable")

        # 3段目裏打ち (y=7, z=2 / z=4)
        if x not in (0, 8):
            sid = "cottage.roof.bargeboard" if x in (-1, 9) else "cottage.roof.backing"
            vol.set(Vec3(x, 7, 2), back_north, source_id=sid)
            vol.set(Vec3(x, 7, 4), back_south, source_id=sid)
        else:
            vol.set(Vec3(x, 7, 2), oak_planks, source_id="cottage.roof.gable_wall")
            vol.set(Vec3(x, 7, 4), oak_planks, source_id="cottage.roof.gable_wall")

        # 3段目屋根面 (y=8, z=2 / z=4)
        vol.set(Vec3(x, 8, 2), slope_north, source_id="cottage.roof.gable")
        vol.set(Vec3(x, 8, 4), slope_south, source_id="cottage.roof.gable")

        # 棟木と棟冠 (z=3, y=8..9)
        vol.set(Vec3(x, 8, 3), oak_log_x, source_id="cottage.roof.ridge")
        vol.set(Vec3(x, 9, 3), ridge_cap, source_id="cottage.roof.ridge")

    # 10. 室内吊りランタン（棟木直下へ正接続）
    vol.set(
        Vec3(4, 7, 3),
        BlockState.parse("minecraft:lantern[hanging=true]"),
        source_id="cottage.s1.props.lantern_1",
    )

    return vol


def build_normal_small_house() -> SmallHouseFixture:
    """接触不良・浮遊・ピンホール・クリアランス侵入 0 件の正常小住宅 fixture を返す。"""
    vol = _build_base_small_house_volume()
    report = ViolationReport(
        build_id="normal_small_house",
        revision=1,
        minecraft_version=DEFAULT_MINECRAFT_VERSION,
        violations=(),
    )
    return SmallHouseFixture(
        name="normal_small_house",
        minecraft_version=DEFAULT_MINECRAFT_VERSION,
        data_version=DEFAULT_DATA_VERSION,
        entry_anchor=Vec3(4, 1, 6),
        door_clearances=(DOOR_EXTERIOR_CLEARANCE, DOOR_INTERIOR_CLEARANCE),
        volume=vol,
        expected_report=report,
        recommended_shots=_recommended_shots(include_violation_closeup=False),
    )


def build_defective_small_house() -> SmallHouseFixture:
    """意図的な 4 種欠陥（浮遊塊・斜め辺接触軒・屋根裏打ち欠落ピンホール・扉侵入）を含む欠陥小住宅 fixture を返す。"""
    base = _build_base_small_house_volume()
    vol = BlockVolume()

    # 欠陥 3（屋根裏打ち欠落によるピンホール）対象セルを除いてベースを複製し、既存 sourceId を厳密維持する。
    pinhole_pos = Vec3(4, 6, 5)
    for pos, state in base:
        if pos == pinhole_pos:
            continue
        vol.set(pos, state, source_id=base.source_id_at(pos))

    # 欠陥 1: 空中浮遊ブロック塊 (UNGROUNDED_COMPONENT)
    cobble = BlockState.parse("minecraft:cobblestone")
    floating_cells = (Vec3(2, 11, 3), Vec3(3, 11, 3))
    for pos in floating_cells:
        vol.set(pos, cobble, source_id="cottage.defect.floating_cluster_1")

    # 欠陥 2: 斜め辺接触のみの擬似浮遊軒階段 (EDGE_OR_POINT_ONLY_CONTACT)
    pseudo_eave_pos = Vec3(10, 5, 8)
    vol.set(
        pseudo_eave_pos,
        BlockState.parse("minecraft:spruce_stairs[facing=north,half=bottom,shape=straight]"),
        source_id="cottage.defect.pseudo_floating_eave_1",
    )

    # 欠陥 4: 扉クリアランスへ侵入するブロック (CLEARANCE_INTRUSION)
    intrusion_pos = Vec3(4, 1, 5)
    vol.set(intrusion_pos, cobble, source_id="cottage.defect.door_intrusion_1")

    violations = (
        ViolationItem(
            violation_id="v1_floating_cluster",
            badge="V1",
            code="UNGROUNDED_COMPONENT",
            severity="error",
            source_id="cottage.defect.floating_cluster_1",
            bounds=AABB(Vec3(2, 11, 3), Vec3(3, 11, 3)),
            cells=floating_cells,
            message="地盤および支持構造から孤立した空中浮遊ブロック塊が検出されました。",
            suggested_camera=SuggestedCamera(target=(2.5, 11.5, 3.5), position=(8.0, 13.5, 9.5)),
        ),
        ViolationItem(
            violation_id="v2_pseudo_floating_eave",
            badge="V2",
            code="EDGE_OR_POINT_ONLY_CONTACT",
            severity="error",
            source_id="cottage.defect.pseudo_floating_eave_1",
            bounds=AABB(pseudo_eave_pos, pseudo_eave_pos),
            cells=(pseudo_eave_pos,),
            message="6近傍の面接触がなく斜め辺のみで隣接する擬似浮遊軒階段が検出されました。",
            suggested_camera=SuggestedCamera(target=(10.5, 5.5, 8.5), position=(14.5, 4.0, 12.5)),
        ),
        ViolationItem(
            violation_id="v3_roof_pinhole",
            badge="V3",
            code="ENVELOPE_GAP",
            severity="error",
            source_id="cottage.roof.backing",
            bounds=AABB(pinhole_pos, pinhole_pos),
            cells=(pinhole_pos,),
            message="屋根裏打ち階段の欠落により室内と外気を貫通するピンホール隙間が発生しています。",
            suggested_camera=SuggestedCamera(
                target=(4.5, 6.5, 5.5),
                position=(8.5, 5.0, 2.5),
                clip_box=AABB(Vec3(1, 3, 2), Vec3(7, 9, 7)),
            ),
        ),
        ViolationItem(
            violation_id="v4_door_clearance_intrusion",
            badge="V4",
            code="CLEARANCE_INTRUSION",
            severity="error",
            source_id="cottage.defect.door_intrusion_1",
            bounds=AABB(intrusion_pos, intrusion_pos),
            cells=(intrusion_pos,),
            message="玄関扉の内側クリアランス領域へブロックが侵入しています。",
            suggested_camera=SuggestedCamera(
                target=(4.5, 1.5, 5.5),
                position=(4.5, 3.0, 1.5),
                clip_box=AABB(Vec3(2, 0, 2), Vec3(6, 4, 7)),
            ),
        ),
    )

    report = ViolationReport(
        build_id="defective_small_house",
        revision=1,
        minecraft_version=DEFAULT_MINECRAFT_VERSION,
        violations=violations,
    )
    return SmallHouseFixture(
        name="defective_small_house",
        minecraft_version=DEFAULT_MINECRAFT_VERSION,
        data_version=DEFAULT_DATA_VERSION,
        entry_anchor=Vec3(4, 1, 6),
        door_clearances=(DOOR_EXTERIOR_CLEARANCE, DOOR_INTERIOR_CLEARANCE),
        volume=vol,
        expected_report=report,
        recommended_shots=_recommended_shots(include_violation_closeup=True),
    )


def save_small_house_fixture(fixture: SmallHouseFixture, path: Path) -> Path:
    """小住宅 fixture を決定論的 JSON として保存する。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(fixture.to_dict(), ensure_ascii=False, indent=2) + "\n"
    path.write_text(text, encoding="utf-8")
    return path


def load_small_house_fixture(path: Path) -> SmallHouseFixture:
    """JSON ファイルから小住宅 fixture を復元する。"""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return SmallHouseFixture.from_dict(raw)
