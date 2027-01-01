"""mc-blueprint/src/mcblueprint/scene.py (MIT) を BlockVolume 向けに移植。"""

import base64
import gzip
import json
from hashlib import sha256

import numpy as np

from worldforge import __version__
from worldforge.blockdata.colors import hex_to_oklab
from worldforge.model.block import BlockState
from worldforge.model.errors import WorldForgeError
from worldforge.storage.volume import MAX_VOLUME, BlockVolume

MINECRAFT_VERSION = "26.4.1"

_TINTS = {name: dict(zip(("l", "a", "b"), hex_to_oklab(color))) for name, color in (
    ("grass", "#91BD59"), ("foliage", "#77AB2F"), ("water", "#3F76E4"),
)}
_FIXED_TINTS = {name: hex_to_oklab(color) for name, color in (
    ("spruce_leaves", "#619961"), ("birch_leaves", "#80A755"),
)}
_GRASS = {"grass_block", "short_grass", "tall_grass", "fern", "large_fern", "bush",
          "sugar_cane", "pink_petals", "wildflowers"}
_FOLIAGE = {"oak_leaves", "jungle_leaves", "acacia_leaves", "dark_oak_leaves",
            "mangrove_leaves", "vine", "lily_pad"}
_EMISSION = {
    "lava": 15, "lantern": 15, "torch": 14, "wall_torch": 14,
    "campfire": 15, "soul_campfire": 10, "soul_lantern": 10,
    "soul_torch": 10, "soul_wall_torch": 10, "glowstone": 15,
    "sea_lantern": 15, "jack_o_lantern": 15, "redstone_lamp": 15,
}
_PARTIAL = {
    "short_grass", "tall_grass", "fern", "large_fern", "bush", "sugar_cane",
    "pink_petals", "wildflowers", "vine", "lily_pad", "glass", "glass_pane",
    "torch", "wall_torch", "soul_torch", "soul_wall_torch", "lantern", "soul_lantern",
    "campfire", "soul_campfire", "ladder", "scaffolding", "iron_bars",
    "dandelion", "poppy", "blue_orchid", "allium", "azure_bluet", "oxeye_daisy",
    "cornflower", "lily_of_the_valley", "wither_rose", "sunflower", "lilac",
    "rose_bush", "peony", "dead_bush", "seagrass", "tall_seagrass",
}
_PARTIAL_SUFFIXES = ("_stairs", "_slab", "_fence", "_fence_gate", "_door", "_trapdoor",
                     "_pane", "_wall", "_tulip", "_sapling", "_flower", "_carpet")


def _palette_entry(state: BlockState) -> dict:
    name = state.id.removeprefix("minecraft:")
    minecraft = state.id.startswith("minecraft:")
    if minecraft and name == "light":
        return dict(state=state.to_string(), render="invisible", emission=int(state.get("level") or "15"),
                    opacity=0, tint="none")
    fluid = minecraft and name in ("water", "lava")
    tint = "none"
    if minecraft:
        if name in _GRASS:
            tint = "grass"
        elif name in _FOLIAGE:
            tint = "foliage"
        elif name in _FIXED_TINTS:
            tint = "fixed"
        elif name == "water":
            tint = "water"
    emission = _EMISSION.get(name, 0) if minecraft else 0
    if name in ("campfire", "soul_campfire", "redstone_lamp") and state.get("lit") == "false":
        emission = 0
    if name == "redstone_lamp" and state.get("lit") != "true":
        emission = 0
    opacity = 15
    if fluid or (minecraft and name.endswith("_leaves")):
        opacity = 1
    elif minecraft and (name in _PARTIAL or name.endswith(_PARTIAL_SUFFIXES)):
        opacity = 0
    model_state = state.with_defaults({"snowy": "false"}) if minecraft and name == "grass_block" else state
    entry = dict(state=model_state.to_string(), render="fluid" if fluid else "model",
                 emission=emission, opacity=opacity, tint=tint)
    if tint == "fixed":
        entry["tintColor"] = list(_FIXED_TINTS[name])
    return entry


def export_scene(volume: BlockVolume) -> bytes:
    """scene.json.gz の内容を決定的に返す。空または光計算の容量上限を超える領域は拒否する。

    座標は origin からの相対値、生成元コードは元の uint32 辞書を維持する。
    """
    bounds = volume.bounds()
    if bounds is None or bounds.volume > MAX_VOLUME:
        raise WorldForgeError("scene の領域が空か、容量上限を超えています")
    size = bounds.size
    states = sorted({s for _, s in volume if s.id != "minecraft:air"}, key=str)
    indexes = {s: i for i, s in enumerate(states, 1)}
    palette = [dict(state="minecraft:air", render="invisible", emission=0, opacity=0, tint="none")]
    for state in states:
        palette.append(_palette_entry(state))
    width = 32 if len(palette) > 65536 else 16
    chunks = {}
    for pos, state in volume:
        x, y, z = pos - bounds.min
        at = x // 16 * 16, y // 16 * 16, z // 16 * 16
        if at not in chunks:
            sx, sy, sz = (min(16, n - start) for n, start in zip(size, at))
            shape = (sy, sz, sx)
            chunks[at] = np.zeros(shape, dtype=f"<u{width // 8}"), np.zeros(shape, dtype="<u4")
        blocks, sources = chunks[at]
        i = y % 16, z % 16, x % 16
        blocks[i] = indexes.get(state, 0)
        sources[i] = volume.source_code_at(pos)

    data = {
        "size": size.to_list(),
        "origin": bounds.min.to_list(),
        "palette": palette,
        "indexWidth": width,
        "chunks": [
            dict(at=at, blocks=base64.b64encode(blocks).decode(),
                 sources=base64.b64encode(sources).decode())
            for at, (blocks, sources) in sorted(chunks.items())
        ],
        "sources": [
            dict(id=i, sourceId=source_id)
            for i, source_id in enumerate(volume.source_id_table) if source_id is not None
        ],
    }
    digest = sha256(json.dumps(data, separators=(",", ":")).encode()).hexdigest()
    data.update(
        formatVersion=1, minecraftVersion=MINECRAFT_VERSION,
        engine=dict(version=__version__, commit="unknown"),
        source=dict(kind="blueprint", path="BlockVolume", sha256=digest),
        blockEntities=[], environment=dict(biome="minecraft:plains", tints=_TINTS),
        preview=dict(enabled=True, shader="vanilla", shadows=False,
                     brightness=1, timeOfDay=6000, blockLight=True, quality="high"),
    )
    return gzip.compress(json.dumps(data, separators=(",", ":")).encode(), mtime=0)
