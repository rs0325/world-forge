"""既定モデルの面カットアウト率と 26.4.1 同梱データを検証する。"""

import hashlib
import io
import json
import zipfile

import numpy as np
import pytest
from PIL import Image

from worldforge.blockdata import default_block_index, load_bundle_meta
from worldforge.blockdata.classification import classify_blocks
from worldforge.blockdata.colors import extract_faces_from_client_jar
from worldforge.blockdata.generator import build_representative_blockdata_v3, validate_blockdata_v3
from worldforge.blockdata.store import load_full_blockdata_v3
from worldforge.ir.primitives import _is_wood_block
from worldforge.model.errors import WorldForgeError


def _extract_south(tmp_path, layers, *, alternatives=False):
    model_id = "minecraft:block/sample"
    state = {"variants": {"": {"model": model_id}}}
    elements = []
    jar = tmp_path / "client.jar"
    with zipfile.ZipFile(jar, "w") as archive:
        for i, (alpha, start, end, face_options) in enumerate(layers):
            texture = f"block/sample_{i}"
            rgba = np.full((*alpha.shape, 4), 255, dtype=np.uint8)
            rgba[:, :, 3] = alpha
            image = io.BytesIO()
            Image.fromarray(rgba).save(image, format="PNG")
            archive.writestr(f"assets/minecraft/textures/{texture}.png", image.getvalue())
            elements.append({
                "from": start,
                "to": end,
                "faces": {"south": {"texture": texture, **face_options}},
            })
        if alternatives:
            state["variants"][""] = [{"model": model_id}, {"model": f"{model_id}_alt"}]
            archive.writestr("assets/minecraft/models/block/sample_alt.json", json.dumps({
                "elements": elements[1:],
            }))
            elements = elements[:1]
        archive.writestr("assets/minecraft/models/block/sample.json", json.dumps({"elements": elements}))
        archive.writestr("assets/minecraft/blockstates/sample.json", json.dumps(state))
    return extract_faces_from_client_jar(jar, {"minecraft:sample": {}})["minecraft:sample"]["south"]


@pytest.mark.parametrize(("alpha", "cutout", "mean_alpha", "translucent"), [
    (255, None, 1.0, False),
    (0, 1.0, 1.0, False),
    (1, 1.0, 1.0, False),
    (128, None, 0.834, True),
    ([[0, 255], [255, 0]], 0.5, 1.0, False),
])
def test_face_cutout_respects_uv_and_preserves_color_stats(
    tmp_path, alpha, cutout, mean_alpha, translucent,
):
    # UV が左上 2×2 のみを使用し、右半分は旧色統計のみに現れる。
    atlas = np.full((4, 4), 255, dtype=np.uint8)
    atlas[:, :2] = 0
    atlas[:2, :2] = alpha
    face = _extract_south(tmp_path, [(atlas, (0, 8, 0), (8, 16, 16), {})])
    assert face.get("cutout") == cutout
    assert face["alpha"] == mean_alpha
    assert face["translucent"] is translucent


def test_face_cutout_composites_overlap_and_weights_separate_quads(tmp_path):
    bottom = np.array([[255, 0], [0, 0]], dtype=np.uint8)
    top = np.array([[0, 255], [1, 0]], dtype=np.uint8)
    low_alpha = np.array([[0, 0], [1, 0]], dtype=np.uint8)
    bounds = ((0, 0, 0), (16, 16, 8))
    layers = [
        (bottom, *bounds, {}),
        (top, *bounds, {}),
        (low_alpha, *bounds, {}),
        (bottom, (0, 0, 8), (16, 16, 16), {"uv": [16, 0, 8, 8]}),
    ]
    # 重畳面は 4 画素中 1 画素、別位置の 1 画素は完全透明。
    assert _extract_south(tmp_path, layers)["cutout"] == 0.4


def test_alternative_model_is_not_an_overlay(tmp_path):
    bounds = ((0, 0, 0), (16, 16, 16))
    cutout = np.array([[255, 0], [0, 255]], dtype=np.uint8)
    opaque = np.full((2, 2), 255, dtype=np.uint8)
    face = _extract_south(tmp_path, [(cutout, *bounds, {}), (opaque, *bounds, {})], alternatives=True)
    assert face["cutout"] == 0.5


@pytest.mark.parametrize("invalid", [-0.01, 1.01, "0.5", True, None])
def test_validator_rejects_invalid_cutout(invalid):
    bundle = build_representative_blockdata_v3()
    bundle["blocks"]["minecraft:stone"]["faces"]["up"]["cutout"] = invalid
    with pytest.raises(WorldForgeError, match="cutout"):
        validate_blockdata_v3(bundle)


def test_bundle_bamboo_and_poplar_classification():
    index = default_block_index()
    assert (index.get("minecraft:bamboo").family, index.get("minecraft:bamboo").material) == (None, "plant")
    planks = index.get("minecraft:bamboo_planks")
    parts = (
        "button", "door", "fence", "fence_gate", "hanging_sign", "pressure_plate",
        "sign", "slab", "stairs", "trapdoor",
    )
    assert planks.family_variants["full"] == "minecraft:bamboo_planks"
    assert len(planks.family_variants) == len(parts) + 1
    for path in ("planks", *parts):
        record = index.get(f"minecraft:bamboo_{path}")
        assert (record.family, record.material) == ("bamboo_planks", "wood")
    poplar = {f"minecraft:poplar_{part}": {} for part in ("planks", "wall_sign", "wall_hanging_sign")}
    classify_blocks(poplar)
    for block_id, entry in poplar.items():
        assert entry["material"] == index.get(block_id).material == "wood"
        assert _is_wood_block(block_id)


def test_bundle_trapdoor_cutouts():
    assert load_bundle_meta("26.4.1")[0] == "package"
    index = default_block_index()
    transparent_pixels = {
        "acacia": 60, "bamboo": 44, "birch": 0, "cherry": 36, "crimson": 40,
        "dark_oak": 0, "iron": 36, "jungle": 42, "mangrove": 32, "oak": 36,
        "pale_oak": 0, "poplar": 24, "spruce": 0, "warped": 55,
    }
    for wax in ("", "waxed_"):
        for oxidation in ("", "exposed_", "weathered_", "oxidized_"):
            transparent_pixels[f"{wax}{oxidation}copper"] = 52
    block_ids = {f"minecraft:{name}_trapdoor" for name in transparent_pixels}
    bundle = load_full_blockdata_v3("26.4.1", require_full=True)
    assert {block_id for block_id in bundle["blocks"] if block_id.endswith("_trapdoor")} == block_ids
    for name, count in transparent_pixels.items():
        record = index.get(f"minecraft:{name}_trapdoor")
        cutout = round(count / 256, 4)
        assert record.has_cutout is (cutout > 0)
        assert dict(record.face_cutout) == ({"down": cutout, "up": cutout} if cutout else {})
        for side in ("north", "south", "east", "west"):
            assert record.face_cutout.get(side, 0.0) == 0.0
    for name in ("bamboo_fence", "bamboo_fence_gate", "grass_block"):
        assert index.get(f"minecraft:{name}").has_cutout is False


def test_bundle_legacy_face_stats_are_unchanged():
    bundle = load_full_blockdata_v3("26.4.1", require_full=True)
    faces = {
        block_id: {
            direction: {key: value for key, value in face.items() if key != "cutout"}
            for direction, face in entry.get("faces", {}).items()
        }
        for block_id, entry in bundle["blocks"].items()
    }
    assert len(faces) == 1311
    # 起点 76a8e46 の全ブロックの既存面統計を正規化した SHA-256。
    payload = json.dumps(faces, sort_keys=True, separators=(",", ":")).encode()
    assert hashlib.sha256(payload).hexdigest() == "051d37b6f3ee3f874098735500dc22ff92e4aeec58928f8dea8346ac99284a07"
