import base64
import gzip
import json
import struct

import pytest

from worldforge.model.block import BlockState
from worldforge.model.errors import WorldForgeError
from worldforge.model.vec import Vec3
from worldforge.render.scene import export_scene
from worldforge.storage.volume import BlockVolume


def test_scene_preserves_source_codes_and_edge_chunks():
    volume = BlockVolume()
    volume.intern_source_id("retired")
    volume.set(Vec3(-3, 2, 8), BlockState.parse("air"))
    volume.set(Vec3(-2, 3, 9), BlockState.parse("stone"), source_id="棟.wall_9")
    volume.set(Vec3(13, 3, 9), BlockState.parse("oak_slab[type=bottom]"), source_id="棟.wall_9")
    before = volume.source_id_table
    raw = export_scene(volume)
    assert volume.source_id_table == before
    assert export_scene(volume) == raw
    scene = json.loads(gzip.decompress(raw))
    assert scene["minecraftVersion"] == "26.4.1"
    assert scene["origin"] == [-3, 2, 8]
    assert scene["size"] == [17, 2, 2]
    assert scene["sources"][1] == {"id": 2, "sourceId": "棟.wall_9"}
    first, edge = scene["chunks"]
    assert edge["at"] == [16, 0, 0]
    assert struct.unpack("<4I", base64.b64decode(edge["sources"])) == (0, 0, 0, 2)
    assert struct.unpack("<64I", base64.b64decode(first["sources"]))[49] == 2
    index = struct.unpack("<4H", base64.b64decode(edge["blocks"]))[-1]
    assert scene["palette"][index]["state"] == "minecraft:oak_slab[type=bottom]"


def test_empty_scene():
    with pytest.raises(WorldForgeError):
        export_scene(BlockVolume())
