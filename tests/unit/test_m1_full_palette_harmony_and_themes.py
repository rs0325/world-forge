"""完全版ブロックデータを用いたパレット調和の検証。"""

import pytest

from test_block_selection_constraints import _assert_five_benchmarks
from worldforge.blockdata.index import BlockSelectionQuery, HardConstraints, SoftConstraints, default_block_index
from worldforge.ir.palette_resolver import (
    PaletteIntent,
    SlotIntent,
    compute_mixing_compatibility,
    resolve_material_palette,
    validate_layer_group_mixing,
)
from worldforge.ir.shaders import inspect_shader_mixing, load_building_presets
from worldforge.model.errors import WorldForgeError


def test_five_queries_on_full_index() -> None:
    _assert_five_benchmarks(default_block_index("26.4.1"))


def test_fantasy_is_a_permission_not_a_theme() -> None:
    palette = resolve_material_palette(PaletteIntent(theme="medieval", allow_fantasy=True))
    assert palette.theme == "medieval"
    assert palette.allow_fantasy
    with pytest.raises(WorldForgeError, match="fantasy"):
        resolve_material_palette(PaletteIntent(theme="fantasy"))


@pytest.mark.parametrize(
    "theme",
    ("medieval", "classical", "gothic", "rustic", "japanese", "desert", "red_sandstone", "industrial"),
)
def test_full_index_resolves_harmonious_themes(theme: str) -> None:
    index = default_block_index("26.4.1")
    assert len(index) == 1311
    assert not index.is_representative
    palette = resolve_material_palette(PaletteIntent(theme=theme, weathering=0.45), index=index)
    for slot in (palette.wall, palette.roof, palette.foundation, palette.floor):
        assert slot.mixing_report.compatible
    assert all(shape in palette.roof.family_variants for shape in ("stairs", "slab"))
    assert palette.decor.trim_stairs != palette.decor.trim
    assert palette.decor.trim_slab != palette.decor.trim
    assert palette.decor.contrast_score <= 0.25
    assert inspect_shader_mixing(palette.to_material_shader(), block_index=index) == ()


@pytest.mark.parametrize(
    ("theme", "wall", "roof", "pillar"),
    (
        ("medieval", "stone_bricks", "spruce_planks", "oak_log"),
        ("classical", "smooth_quartz", "bricks", "polished_diorite"),
        ("gothic", "deepslate_bricks", "deepslate_tiles", "polished_blackstone"),
        ("japanese", "calcite", "deepslate_tiles", "spruce_log"),
        ("desert", "smooth_sandstone", "smooth_sandstone", "sandstone"),
        ("red_sandstone", "smooth_red_sandstone", "smooth_red_sandstone", "red_sandstone"),
        ("industrial", "bricks", "waxed_cut_copper", "polished_deepslate"),
    ),
)
def test_theme_structural_materials(theme: str, wall: str, roof: str, pillar: str) -> None:
    palette = resolve_material_palette(PaletteIntent(theme=theme))
    assert palette.wall.primary == f"minecraft:{wall}"
    assert palette.roof.primary == f"minecraft:{roof}"
    assert palette.decor.pillar == palette.decor.beam == f"minecraft:{pillar}"


@pytest.mark.parametrize(
    "wall",
    ("stone_bricks", "smooth_sandstone", "quartz_block", "calcite", "white_concrete", "oak_planks"),
)
def test_light_walls_have_moderate_trim_contrast(wall: str) -> None:
    index = default_block_index("26.4.1")
    assert not index.is_representative
    palette = resolve_material_palette(
        PaletteIntent(theme="medieval", wall=SlotIntent(fixed_block=f"minecraft:{wall}")),
        index=index,
    )
    assert "blackstone" not in palette.decor.trim
    assert palette.decor.contrast_score <= 0.25


@pytest.mark.parametrize(
    ("first", "second", "compatible"),
    (
        ("stone_bricks", "tuff_bricks", True),
        ("stone_bricks", "mossy_stone_bricks", True),
        ("waxed_copper_block", "waxed_oxidized_copper", True),
        ("quartz_block", "smooth_quartz", True),
        ("deepslate_bricks", "cracked_deepslate_bricks", True),
        ("smooth_sandstone", "chiseled_sandstone", True),
        ("smooth_sandstone", "sandstone", True),
        ("bricks", "mud_bricks", False),
        ("white_concrete", "white_terracotta", False),
        ("jungle_planks", "acacia_planks", False),
        ("stone_bricks", "cobblestone", True),
        ("stone_bricks", "andesite", True),
        ("stone_bricks", "quartz_block", False),
        ("stone_bricks", "polished_blackstone_bricks", False),
    ),
)
def test_full_index_mixing_pairs(first: str, second: str, compatible: bool) -> None:
    result = compute_mixing_compatibility(first, second, default_block_index("26.4.1"))
    assert result.compatible is compatible


def test_unrelated_mossy_material_is_rejected_by_chroma() -> None:
    result = compute_mixing_compatibility("mossy_stone_bricks", "cut_red_sandstone")
    assert not result.compatible
    assert "chroma_mismatch" in result.reasons


def test_log_wall_variations_exclude_foreign_axis_and_functional_blocks() -> None:
    index = default_block_index("26.4.1")
    palette = resolve_material_palette(
        PaletteIntent(theme="medieval", weathering=0.8, wall=SlotIntent(fixed_block="minecraft:oak_log")),
        index=index,
    )
    assert "minecraft:jukebox" not in set(palette.wall.variations)
    for block in palette.wall.variations:
        rec = index.get(block)
        assert rec is not None
        if "axis" in rec.default_properties:
            assert rec.material == "wood" and rec.sub_material == "oak"


def test_structural_queries_exclude_functional_blocks() -> None:
    index = default_block_index("26.4.1")
    functional = (
        "enchanting_table", "crafting_table", "furnace", "lodestone", "jukebox", "waxed_copper_bulb",
        "waxed_copper_grate", "copper_chest", "waxed_oxidized_copper_chest", "redstone_lamp", "target",
        "oak_shelf", "shulker_box", "ender_chest", "trapped_chest", "decorated_pot", "trial_spawner",
        "vault", "creaking_heart", "dried_ghast",
    )
    for usage in ("wall", "roof", "foundation"):
        for block in functional:
            rec = index.get(f"minecraft:{block}")
            assert rec is not None
            single = type(index)(index.version, (rec,))
            assert not single.select(BlockSelectionQuery(
                hard=HardConstraints(require_self_supporting=False, forbid_gravity=False,
                                     forbid_replaceable=False, allow_translucent=True, allow_fantasy=True),
                soft=SoftConstraints(usage=usage),
            ))
    roof = index.select(BlockSelectionQuery(
        hard=HardConstraints(shapes=("full", "stairs", "slab")),
        soft=SoftConstraints(usage="roof", target_color="black", material="stone"), limit=5,
    ))
    assert len(roof) == 5
    assert "minecraft:enchanting_table" not in {candidate.block_id for candidate in roof}
    copper = index.select(BlockSelectionQuery(
        hard=HardConstraints(shapes=("full",)),
        soft=SoftConstraints(material="metal", sub_material="copper", degradation="degraded"), limit=5,
    ))
    assert len(copper) == 5
    assert all(not candidate.block_id.endswith(("_bulb", "_grate")) for candidate in copper)


@pytest.mark.parametrize("theme", ("medieval", "classical", "gothic", "rustic", "japanese", "desert", "red_sandstone", "industrial"))
def test_surface_variations_exclude_sculptural_blocks(theme: str) -> None:
    palette = resolve_material_palette(PaletteIntent(theme=theme, weathering=0.45))
    for slot in (palette.wall, palette.roof, palette.foundation, palette.floor):
        for block in slot.variations:
            assert "chiseled" not in block
            assert not block.endswith(("_pillar", "_bulb", "_grate"))


def test_all_presets_use_compatible_layers() -> None:
    index = default_block_index("26.4.1")
    for name, preset in load_building_presets().items():
        for rule in preset["shader"]["rules"]:
            blocks = [block for key in ("base_layers", "damp_layers", "top_layers") for block, _ in rule.get(key, ())]
            report = validate_layer_group_mixing(blocks, index)
            assert report.compatible, (name, rule["name"], report.incompatible_pairs)
