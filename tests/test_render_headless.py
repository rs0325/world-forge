"""合成アセットによる検査撮影。ビルド後に WF_RENDER_SMOKE=1 で実行する。"""

import json
import os

import pytest

from worldforge.contracts.types import ShotSpec as ContractShotSpec
from worldforge.model.block import BlockState
from worldforge.model.vec import Vec3
from worldforge.render.headless import ShotSpec, render_shots, shot_from_contract
from worldforge.render.scene import export_scene
from worldforge.storage.volume import BlockVolume


def test_shot_from_contract_preserves_preset():
    contract = ContractShotSpec(shot_id="s1", kind="orbit", preset="inspection_edge")
    shot = shot_from_contract(contract, revision=3)
    assert shot.preset == "inspection_edge"
    assert shot.revision == 3


def test_render_shots_validates_preset_fov_and_scale(tmp_path):
    volume = BlockVolume()
    volume.set(Vec3(0, 0, 0), BlockState.parse("stone"))
    scene = export_scene(volume)
    base_shot = [ShotSpec("s1", 1)]

    with pytest.raises(ValueError, match="preset"):
        render_shots(scene, base_shot, tmp_path, synthetic=True, preset="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="shot.preset"):
        render_shots(scene, [ShotSpec("s1", 1, preset="bad")], tmp_path, synthetic=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="fov"):
        render_shots(scene, base_shot, tmp_path, synthetic=True, fov=0.0)
    with pytest.raises(ValueError, match="fov"):
        render_shots(scene, base_shot, tmp_path, synthetic=True, fov=180.0)
    with pytest.raises(ValueError, match="shot.fov"):
        render_shots(scene, [ShotSpec("s1", 1, fov=-10.0)], tmp_path, synthetic=True)
    with pytest.raises(ValueError, match="device_scale_factor"):
        render_shots(scene, base_shot, tmp_path, synthetic=True, device_scale_factor=3)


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


@pytest.mark.skipif(os.getenv("WF_RENDER_SMOKE") != "1", reason="Chromium を使う統合試験")
def test_render_shots_preset_switch_fov_camera_and_hidpi(tmp_path):
    from PIL import Image

    volume = BlockVolume()
    for x in range(3):
        for z in range(3):
            volume.set(Vec3(x, 0, z), BlockState.parse("stone"), source_id="floor")
            if x == 1 and z == 1:
                volume.set(Vec3(x, 1, z), BlockState.parse("oak_slab"), source_id="center")
    scene = export_scene(volume)

    shots = [
        ShotSpec("vanilla_default", 1, view="south_east", preset="vanilla", fov=45.0),
        ShotSpec("edge_switched", 1, view="south_east", preset="inspection_edge", fov=60.0),
        ShotSpec(
            "custom_camera",
            1,
            preset="vanilla",
            fov=50.0,
            camera=((6.0, 4.0, 6.0), (1.5, 1.0, 1.5)),
        ),
    ]
    out_2x = tmp_path / "hidpi"
    legends = render_shots(
        scene,
        shots,
        out_2x,
        synthetic=True,
        width=320,
        height=240,
        device_scale_factor=2,
    )
    assert len(legends) == 3
    images = []
    for shot, legend in zip(shots, legends, strict=True):
        assert legend["pendingChunkCount"] == 0
        with Image.open(out_2x / f"{shot.shot_id}.png") as img:
            assert img.size == (320, 240)
            images.append(img.convert("RGB").tobytes())
    # preset/fov が異なるショットは同一バイト列にならない
    assert images[0] != images[1]
    assert images[0] != images[2]
