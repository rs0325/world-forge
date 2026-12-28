"""完全版バンドルの配置用メタデータを検証する。"""

import json
from copy import deepcopy
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator

from worldforge.blockdata.classification import COPPER_OXIDATION_STAGES, read_block_tags
from worldforge.blockdata.generator import validate_blockdata_v3
from worldforge.blockdata.index import load_full_block_index
from worldforge.blockdata.jars import cache_dir
from worldforge.blockdata.store import load_full_blockdata_v3
from worldforge.ir.constraints import PlacementConstraints
from worldforge.model.block import BlockState
from worldforge.model.errors import WorldForgeError


@pytest.fixture(scope="module")
def bundle():
    return load_full_blockdata_v3("26.4.1", require_full=True)


def test_bundle_schema_and_survival_metadata(bundle):
    schema_path = Path(__file__).resolve().parents[2] / "data/schemas/blockdata_v3.schema.json"
    Draft202012Validator(json.loads(schema_path.read_bytes())).validate(bundle)
    validate_blockdata_v3(bundle)
    assert len(bundle["blocks"]) == 1311
    unavailable = {
        "bedrock", "barrier", "command_block", "spawner", "reinforced_deepslate",
        "budding_amethyst", "end_portal_frame", "jigsaw", "light",
    }
    for block_id, entry in bundle["blocks"].items():
        path = block_id.removeprefix("minecraft:")
        if path in unavailable or path.startswith(("infested_", "structure_")):
            assert entry["survivalMeta"] == {"obtainable": False, "constructible": False}


@pytest.mark.parametrize(("path", "field"), [
    (("blockTags",), "blockTags"),
    (("blocks", "minecraft:stone_bricks", "survivalMeta"), "survivalMeta"),
    (("blocks", "minecraft:stone_bricks", "survivalMeta", "constructible"), "survivalMeta"),
    (("blocks", "minecraft:copper_block", "dynamicDegradation", "stableBlock"), "dynamicDegradation"),
    (("blocks", "minecraft:tube_coral", "dynamicDegradation", "stableBlock"), "dynamicDegradation"),
    (("blocks", "minecraft:oak_leaves", "dynamicDegradation", "stateProperty"), "dynamicDegradation"),
    (("blocks", "minecraft:oak_leaves", "dynamicDegradation", "stableValue"), "dynamicDegradation"),
    (("blocks", "minecraft:oak_leaves", "dynamicDegradation", "degradingValue"), "dynamicDegradation"),
    (("blocks", "minecraft:ice", "dynamicDegradation", "degradingBlock"), "dynamicDegradation"),
])
def test_validator_rejects_missing_placement_metadata_fields(bundle, path, field):
    broken = deepcopy(bundle)
    owner = broken
    for key in path[:-1]:
        owner = owner[key]
    del owner[path[-1]]
    with pytest.raises(WorldForgeError, match=field):
        validate_blockdata_v3(broken)


def test_all_waxed_copper_pairs_and_chains(bundle):
    blocks = bundle["blocks"]
    waxed_ids = [block_id for block_id in blocks if block_id.startswith("minecraft:waxed_")]
    assert len(waxed_ids) == 60
    index = load_full_block_index()
    for waxed in waxed_ids:
        unwaxed = waxed.replace(":waxed_", ":", 1)
        waxed_oxidation, unwaxed_oxidation = (blocks[key]["oxidation"] for key in (waxed, unwaxed))
        assert waxed_oxidation["waxed"] is True and unwaxed_oxidation["waxed"] is False
        chain = waxed_oxidation["waxedChain"]
        assert chain == unwaxed_oxidation["waxedChain"]
        assert chain[COPPER_OXIDATION_STAGES.index(waxed_oxidation["stage"])] == waxed
        assert waxed_oxidation["stage"] == unwaxed_oxidation["stage"]
        for stage, member in zip(COPPER_OXIDATION_STAGES, chain, strict=True):
            assert blocks[member]["oxidation"]["stage"] == stage
        expected = {"kind": "copper_oxidation", "stableBlock": waxed, "degradingBlock": unwaxed}
        assert blocks[waxed]["dynamicDegradation"] == expected
        position = chain.index(waxed)
        if position < len(chain) - 1:
            expected["nextBlock"] = chain[position + 1].replace(":waxed_", ":", 1)
        assert blocks[unwaxed]["dynamicDegradation"] == expected
        assert PlacementConstraints().resolve_explicit(BlockState.parse(unwaxed), index).id == waxed
        assert PlacementConstraints(use_degrading_blocks=True).resolve_explicit(
            BlockState.parse(waxed), index,
        ).id == unwaxed


def test_official_tag_expansion(bundle):
    tags = bundle["blockTags"]
    assert len(tags) == 318
    assert set(tags["minecraft:oak_logs"]) <= set(tags["minecraft:logs"])
    assert "minecraft:oak_log" in tags["minecraft:oak_logs"]
    assert all(members == sorted(set(members)) for members in tags.values())
    server_jar = cache_dir() / "server-26.4.1.jar"
    if server_jar.is_file():
        assert {tag: set(ids) for tag, ids in tags.items()} == read_block_tags(server_jar)


def test_dynamic_degradation_is_distinct_from_visual_degradation(bundle):
    blocks = bundle["blocks"]
    assert blocks["minecraft:mossy_stone_bricks"]["attributes"]["degradation"]["kind"] == "mossy"
    assert "dynamicDegradation" not in blocks["minecraft:mossy_stone_bricks"]
    leaves = blocks["minecraft:oak_leaves"]["dynamicDegradation"]
    assert (leaves["kind"], leaves["stateProperty"], leaves["stableValue"]) == (
        "leaf_decay", "persistent", "true",
    )
    coral = blocks["minecraft:tube_coral"]["dynamicDegradation"]
    assert coral == blocks["minecraft:dead_tube_coral"]["dynamicDegradation"]
    assert coral["stableBlock"] == "minecraft:dead_tube_coral"
    assert blocks["minecraft:ice"]["dynamicDegradation"]["kind"] == "ice_melt"
    assert "dynamicDegradation" not in blocks["minecraft:packed_ice"]
