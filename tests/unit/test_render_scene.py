import base64
import gzip
import json
import struct

import pytest

from worldforge.blockdata.colors import hex_to_oklab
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


def test_scene_exports_invisible_vanilla_light():
    volume = BlockVolume()
    volume.set(Vec3(0, 0, 0), BlockState.of("light", level="13", waterlogged="false"))
    entry = json.loads(gzip.decompress(export_scene(volume)))["palette"][1]
    assert entry == {
        "state": "minecraft:light[level=13,waterlogged=false]",
        "render": "invisible", "emission": 13, "opacity": 0, "tint": "none",
    }


def test_empty_scene():
    with pytest.raises(WorldForgeError):
        export_scene(BlockVolume())


def test_scene_tints_emission_and_opacity():
    states = (
        "grass_block", "grass_block[snowy=true]", "oak_leaves", "spruce_leaves", "birch_leaves", "water",
        "lantern", "soul_lantern", "torch", "campfire[lit=false]",
        "redstone_lamp[lit=true]", "redstone_lamp[lit=false]", "glass",
        "oak_stairs", "oak_slab", "oak_fence", "oak_door", "oak_trapdoor",
        "poppy", "vine", "stone",
    )
    volume = BlockVolume()
    for x, state in enumerate(states):
        volume.set(Vec3(x, 0, 0), BlockState.parse(state))
    scene = json.loads(gzip.decompress(export_scene(volume)))
    entries = {entry["state"]: entry for entry in scene["palette"]}
    for name, tint in (("grass_block[snowy=false]", "grass"), ("oak_leaves", "foliage"),
                       ("water", "water")):
        assert entries[f"minecraft:{name}"]["tint"] == tint
    assert entries["minecraft:grass_block[snowy=true]"]["tint"] == "grass"
    for name, color in (("spruce_leaves", "#619961"), ("birch_leaves", "#80A755")):
        entry = entries[f"minecraft:{name}"]
        assert entry["tint"] == "fixed"
        assert entry["tintColor"] == pytest.approx(hex_to_oklab(color))
        assert entry["opacity"] == 1
    for name, color in (("grass", "#91BD59"), ("foliage", "#77AB2F"), ("water", "#3F76E4")):
        tint = scene["environment"]["tints"][name]
        assert [tint["l"], tint["a"], tint["b"]] == pytest.approx(hex_to_oklab(color))
        assert 0 <= tint["l"] <= 1 and -0.5 <= tint["a"] <= 0.5 and -0.5 <= tint["b"] <= 0.5
    assert entries["minecraft:lantern"]["emission"] == 15
    assert entries["minecraft:soul_lantern"]["emission"] == 10
    assert entries["minecraft:torch"]["emission"] == 14
    assert entries["minecraft:campfire[lit=false]"]["emission"] == 0
    assert entries["minecraft:redstone_lamp[lit=true]"]["emission"] == 15
    assert entries["minecraft:redstone_lamp[lit=false]"]["emission"] == 0
    for name in ("lantern", "glass", "oak_stairs", "oak_slab", "oak_fence", "oak_door",
                 "oak_trapdoor", "poppy", "vine"):
        assert entries[f"minecraft:{name}"]["opacity"] == 0
    assert entries["minecraft:oak_leaves"]["opacity"] == 1
    assert entries["minecraft:water"]["opacity"] == 1
    assert entries["minecraft:stone"]["opacity"] == 15
