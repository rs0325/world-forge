"""mc-blueprint/src/mcblueprint/scene.py (MIT) を BlockVolume 向けに移植。"""

import base64
import gzip
import json
from hashlib import sha256

import numpy as np

from worldforge import __version__
from worldforge.model.errors import WorldForgeError
from worldforge.storage.volume import MAX_VOLUME, BlockVolume

MINECRAFT_VERSION = "26.4.1"


def export_scene(volume: BlockVolume) -> bytes:
    """scene.json.gz の内容を決定的に返す。空または光計算の容量上限を超える領域は拒否する。

    座標は origin からの相対値、生成元コードは元の uint32 辞書を維持する。
    M0 の通常モデルは非発光・不透明として扱う。
    """
    bounds = volume.bounds()
    if bounds is None or bounds.volume > MAX_VOLUME:
        raise WorldForgeError("scene の領域が空か、容量上限を超えています")
    size = bounds.size
    states = sorted({s for _, s in volume if s.id != "minecraft:air"}, key=str)
    indexes = {s: i for i, s in enumerate(states, 1)}
    palette = [dict(state="minecraft:air", render="invisible", emission=0, opacity=0, tint="none")]
    for state in states:
        fluid = state.id in ("minecraft:water", "minecraft:lava")
        palette.append(dict(
            state=state.to_string(), render="fluid" if fluid else "model",
            emission=15 if state.id == "minecraft:lava" else 0,
            opacity=1 if fluid else 15, tint="none",
        ))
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
        blockEntities=[], environment=dict(biome="minecraft:plains"),
        preview=dict(enabled=True, shader="inspection_edge", shadows=False,
                     brightness=1, timeOfDay=6000, blockLight=True, quality="high"),
    )
    return gzip.compress(json.dumps(data, separators=(",", ":")).encode(), mtime=0)
