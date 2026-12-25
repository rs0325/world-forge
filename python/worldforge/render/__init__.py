"""検査用 scene・カメラ計画・ヘッドレス静止画出力の公開 API。"""

from worldforge.render.camera_planner import (
    MAX_ROI_SHOTS,
    MAX_STAGE_SHOTS,
    plan_inspection_shots,
    required_stage_shot_ids,
)
from worldforge.render.headless import ShotSpec, render_shots, shot_from_contract
from worldforge.render.scene import MINECRAFT_VERSION, export_scene

__all__ = [
    "MAX_ROI_SHOTS",
    "MAX_STAGE_SHOTS",
    "MINECRAFT_VERSION",
    "ShotSpec",
    "export_scene",
    "plan_inspection_shots",
    "render_shots",
    "required_stage_shot_ids",
    "shot_from_contract",
]
