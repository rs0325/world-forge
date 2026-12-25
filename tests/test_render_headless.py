"""合成アセットによる検査撮影。ビルド後に WF_RENDER_SMOKE=1 で実行する。"""

import json
import os

import pytest

from worldforge.model.block import BlockState
from worldforge.model.vec import Vec3
from worldforge.render.headless import ShotSpec, render_shots
from worldforge.render.scene import export_scene
from worldforge.storage.volume import BlockVolume


@pytest.mark.skipif(os.getenv("WF_RENDER_SMOKE") != "1", reason="Chromium を使う統合試験")
def test_render_shots(tmp_path):
    from PIL import Image

    volume = BlockVolume()
    for x in range(-2, 3):
        for z in range(5):
            for y in range(3):
                if x in (-2, 2) or z in (0, 4) or y == 0:
                    volume.set(Vec3(x, y, z), BlockState.parse("stone"), source_id="house.wall_9")
            volume.set(Vec3(x, 3, z), BlockState.parse("oak_stairs" if x else "oak_slab"),
                       source_id="house.roof_3")
    volume.set(Vec3(15, 0, 0), BlockState.parse("air"))
    violation = dict(violationId="test", badge="V1", code="TEST", severity="error",
                     sourceId="house.wall_9", bounds=[[-2, 1, 0], [-2, 1, 0]])
    shots = [
        ShotSpec(name, 7, view=view, clip_box=clip, violations=[violation],
                 label_source_ids=["house.wall_9"])
        for name, view, clip in [
            ("front", "north", None),
            ("x", "east", ((-2, 0, 0), (-2, 3, 4))),
            ("y", "top", ((-2, 1, 0), (2, 1, 4))),
            ("z", "north", ((-2, 0, 0), (2, 3, 0))),
            ("eave", "eave_upward", None),
        ]
    ]
    shots.append(ShotSpec("roi", 7, bounds=((-2, 1, 0), (-2, 1, 0)), violations=[violation]))
    legends = render_shots(export_scene(volume), shots, tmp_path, synthetic=True, width=480, height=360)
    for shot, legend in zip(shots, legends, strict=True):
        assert json.loads((tmp_path / f"{shot.shot_id}.json").read_text("utf-8")) == legend
        assert legend["pendingChunkCount"] == 0
        assert legend["badges"] == [violation]
        assert legend["sourceLabels"] == [{"label": "[S1]", "sourceId": "house.wall_9"}]
        with Image.open(tmp_path / f"{shot.shot_id}.png") as image:
            colors = image.convert("RGB").getcolors(480 * 360)
            counts = {color: count for count, color in colors}
            assert counts.get((255, 59, 48), 0) > 100
            assert counts.get((125, 228, 255), 0) > 100
            assert sum(n for (r, g, b), n in counts.items() if r > g > b and b > 45) > 1000
