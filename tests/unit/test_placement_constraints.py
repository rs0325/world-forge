"""配置制約の設定と局所判定を完全版ブロックデータで検証する。"""

import tomllib
from pathlib import Path

import pytest

from worldforge.blockdata.index import load_full_block_index
from worldforge.ir.constraints import PlacementConstraints, load_placement_constraints
from worldforge.model.block import BlockState
from worldforge.model.errors import WorldForgeError


@pytest.fixture(scope="module")
def index():
    return load_full_block_index()


def test_load_defaults_and_merge_project_file_with_explicit_overrides(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    (home / "worldforge.constraints.toml").write_text(
        "[constraints]\nrespect_physics = true\n", encoding="utf-8",
    )
    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.chdir(project)
    assert load_placement_constraints() == PlacementConstraints()

    (project / "worldforge.constraints.toml").write_text(
        '[constraints]\nsurvival_obtainable_only = true\nrespect_physics = true\n'
        'denied_blocks = ["bedrock"]\ndenied_tags = ["#minecraft:logs"]\n',
        encoding="utf-8",
    )
    explicit = tmp_path / "explicit.toml"
    explicit.write_text(
        '[constraints]\nrespect_physics = false\ndenied_blocks = ["barrier", "minecraft:bedrock"]\n'
        'denied_tags = ["#minecraft:planks", "minecraft:logs"]\n',
        encoding="utf-8",
    )
    assert load_placement_constraints(project, explicit) == PlacementConstraints(
        survival_obtainable_only=True,
        denied_blocks=frozenset({"minecraft:barrier", "minecraft:bedrock"}),
        denied_tags=frozenset({"minecraft:logs", "minecraft:planks"}),
    )
    assert load_placement_constraints(project, {"denied_blocks": [], "denied_tags": []}) == (
        PlacementConstraints(
            survival_obtainable_only=True,
            respect_physics=True,
            denied_blocks=frozenset({"minecraft:bedrock"}),
            denied_tags=frozenset({"minecraft:logs"}),
        )
    )


@pytest.mark.parametrize("overrides", [
    {"unknown": False}, {"respect_physics": 1}, {"use_degrading_blocks": "false"},
    {"denied_tags": "#minecraft:logs"}, {"denied_blocks": [False]},
    {"denied_blocks": ["sand[foo=bar]"]},
])
def test_invalid_overrides_fail(tmp_path, overrides):
    with pytest.raises(WorldForgeError):
        load_placement_constraints(tmp_path, overrides)


@pytest.mark.parametrize("content", [
    "[unknown]\n", "constraints = true\n", "[constraints]\nrespect_physics =\n",
    "[constraints]\nunknown = true\n", "[constraints]\n[unrelated]\n",
])
def test_invalid_toml_fails_even_with_explicit_settings(tmp_path, content):
    (tmp_path / "worldforge.constraints.toml").write_text(content, encoding="utf-8")
    with pytest.raises(WorldForgeError):
        load_placement_constraints(tmp_path, {"respect_physics": True})
    with pytest.raises(WorldForgeError, match="見つかりません"):
        load_placement_constraints(tmp_path / "other", tmp_path / "missing.toml")


@pytest.mark.parametrize(("block", "obtainable", "constructible"), [
    ("stone_bricks", True, True), ("dirt_path", False, True), ("farmland", False, True),
    ("bedrock", False, False), ("barrier", False, False),
])
def test_survival_item_and_construction_flags_are_independent(index, block, obtainable, constructible):
    state = BlockState.parse(block)
    assert PlacementConstraints(survival_state_only=True).allows_candidate(state, index)
    assert PlacementConstraints(survival_obtainable_only=True).allows_candidate(state, index) == obtainable
    assert PlacementConstraints(survival_constructible_only=True).allows_candidate(state, index) == constructible
    assert PlacementConstraints(
        survival_obtainable_only=True, survival_constructible_only=True,
    ).allows_candidate(state, index) == (obtainable and constructible)


@pytest.mark.parametrize("flag", ["normal_placement_only", "survival_state_only"])
def test_trapdoor_and_corner_stairs(index, flag):
    constraints = PlacementConstraints(**{flag: True})
    assert constraints.allows_candidate(BlockState.parse("oak_trapdoor[open=true]"), index)
    corner = BlockState.parse("oak_stairs[facing=north,shape=outer_left]")
    assert not constraints.allows_candidate(corner, index)
    neighbor = BlockState.parse("stone_brick_stairs[facing=west]")
    assert constraints.allows_candidate(corner, index, neighbors={"north": neighbor})
    blocker = BlockState.parse("oak_stairs[facing=north]")
    assert not constraints.allows_candidate(
        corner, index, neighbors={"north": neighbor, "east": blocker},
    )


def test_normal_placement_uses_direct_interaction(index):
    iron = BlockState.parse("iron_trapdoor[open=true,powered=true]")
    assert PlacementConstraints(survival_state_only=True).allows_candidate(iron, index)
    assert not PlacementConstraints(normal_placement_only=True).allows_candidate(iron, index)
    piston = BlockState.parse("piston[extended=true,facing=east]")
    head = BlockState.parse("piston_head[facing=east]")
    survival = PlacementConstraints(survival_state_only=True)
    assert not survival.allows_candidate(piston, index)
    assert survival.allows_candidate(piston, index, neighbors={"east": head})
    assert not PlacementConstraints(normal_placement_only=True).allows_candidate(
        piston, index, neighbors={"east": head},
    )


def test_physics_checks_support_and_support_faces(index):
    sand = BlockState.parse("sand")
    stone = BlockState.parse("stone")
    constraints = PlacementConstraints(respect_physics=True)
    assert PlacementConstraints().allows_candidate(sand, index)
    assert not constraints.allows_candidate(sand, index)
    assert constraints.allows_candidate(sand, index, neighbors={"down": stone})
    assert not constraints.allows_candidate(sand, index, neighbors={"down": BlockState.parse("water")})
    torch = BlockState.parse("wall_torch[facing=east]")
    assert constraints.allows_candidate(torch, index, neighbors={"west": stone})
    assert not constraints.allows_candidate(torch, index, neighbors={"east": stone})
    assert not constraints.allows_candidate(torch, index, neighbors={"west": BlockState.parse("torch")})
    hanging = BlockState.parse("lantern[hanging=true]")
    assert constraints.allows_candidate(hanging, index, neighbors={"up": stone})
    assert not constraints.allows_candidate(hanging, index, neighbors={"down": stone})


@pytest.mark.parametrize("use_degrading", [False, True])
def test_dry_coral_and_natural_leaves_need_explicit_selection(index, use_degrading):
    constraints = PlacementConstraints(use_degrading_blocks=use_degrading)
    dry = BlockState.parse("tube_coral[waterlogged=false]")
    leaves = BlockState.parse("oak_leaves[persistent=false]")
    for state in (dry, leaves):
        assert constraints.resolve_explicit(state, index) == state
        assert not constraints.allows_candidate(state, index)
    assert constraints.allows_candidate(dry, index, neighbors={"west": BlockState.parse("water")})
    assert constraints.allows_candidate(BlockState.parse("tube_coral_block"), index, neighbors={
        "down": BlockState.parse("water"),
    })
    assert not constraints.allows_candidate(BlockState.parse("tube_coral_block"), index)
    assert constraints.allows_candidate(BlockState.parse("oak_leaves[persistent=true]"), index)
    assert constraints.allows_candidate(BlockState.parse("dead_tube_coral"), index)
    assert constraints.allows_candidate(BlockState.parse("ice"), index) == use_degrading


@pytest.mark.parametrize(("neighbor", "eligible"), [
    ("tube_coral", True),
    ("tube_coral[waterlogged=true]", True),
    ("tube_coral[waterlogged=false]", False),
    ("oak_slab", False),
])
def test_coral_hydration_uses_neighbor_defaults(index, neighbor, eligible):
    coral = BlockState.parse("tube_coral_block")
    adjacent = {"west": BlockState.parse(neighbor)}
    assert PlacementConstraints().allows_candidate(coral, index, neighbors=adjacent) == eligible


def test_explicit_conflicts_and_copper_switch(index, tmp_path):
    copper = BlockState.parse("weathered_copper_lantern[hanging=true]")
    waxed = BlockState.parse("waxed_weathered_copper_lantern[hanging=true]")
    stable = PlacementConstraints()
    degrading = PlacementConstraints(use_degrading_blocks=True)
    assert stable.resolve_explicit(copper, index) == waxed
    assert degrading.resolve_explicit(waxed, index) == copper
    assert not stable.allows_candidate(copper, index)
    assert stable.allows_candidate(waxed, index)
    assert degrading.allows_candidate(copper, index)
    assert not degrading.allows_candidate(waxed, index)

    for blocked in (copper, waxed):
        constraints = load_placement_constraints(tmp_path, {"denied_blocks": [blocked.id]})
        with pytest.raises(WorldForgeError, match="禁止ブロック"):
            constraints.resolve_explicit(copper, index)
    with pytest.raises(WorldForgeError, match="入手"):
        PlacementConstraints(survival_obtainable_only=True).resolve_explicit(
            BlockState.parse("dirt_path"), index,
        )
    with pytest.raises(WorldForgeError, match="建築"):
        PlacementConstraints(survival_constructible_only=True).resolve_explicit(
            BlockState.parse("barrier"), index,
        )
    denied_logs = load_placement_constraints(tmp_path, {"denied_tags": ["#minecraft:logs"]})
    assert "minecraft:oak_log" in index.expand_block_tag("#minecraft:logs")
    assert not denied_logs.allows_candidate(BlockState.parse("oak_log"), index)
    with pytest.raises(WorldForgeError, match="#minecraft:logs"):
        denied_logs.resolve_explicit(BlockState.parse("oak_log"), index)
    assert denied_logs.allows_candidate(BlockState.parse("oak_planks"), index)


def test_wheel_config_mapping_and_defaults():
    root = Path(__file__).resolve().parents[2]
    with (root / "pyproject.toml").open("rb") as stream:
        project = tomllib.load(stream)
    includes = project["tool"]["hatch"]["build"]["targets"]["wheel"]["force-include"]
    assert includes["data/config"] == "worldforge/ir/data/config"
    assert load_placement_constraints(root / "data/config") == PlacementConstraints()
