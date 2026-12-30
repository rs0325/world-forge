"""Issue #13 単体テスト: MaterialPaletteResolver・混合適性分離・パレット連動 MaterialShader。"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from worldforge.blockdata.generator import build_representative_blockdata_v3
from worldforge.blockdata.index import BlockIndex, representative_block_index
from worldforge.ir.palette_resolver import (
    DEFAULT_MIN_MIXING_SCORE,
    MAX_LIGHTNESS_DIFF,
    MaterialPaletteResolver,
    PaletteIntent,
    PaletteResolutionError,
    SlotIntent,
    compute_mixing_compatibility,
    resolve_material_palette,
    validate_layer_group_mixing,
)
from worldforge.ir.shaders import (
    CopperOxidationRule,
    MaterialLayerRule,
    MaterialShader,
    MixingNotice,
    apply_material_shader,
    inspect_shader_mixing,
    list_building_presets,
    load_building_presets,
    load_building_shader_preset,
    normalize_block_id,
)
from worldforge.model.block import BlockState
from worldforge.model.errors import WorldForgeError
from worldforge.model.vec import AABB, Vec3
from worldforge.storage.volume import CellAttributes, RegionVolume


# ---------------------------------------------------------------------------
# 1. MC 26.4.1 実測数値テーブル上の正例・負例混合適性校正テスト
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("block_a", "block_b", "min_expected"),
    [
        # 自然石系
        ("minecraft:stone", "minecraft:andesite", 0.70),
        ("minecraft:stone", "minecraft:cobblestone", 0.60),
        ("minecraft:andesite", "minecraft:cobblestone", 0.65),
        ("minecraft:cobblestone", "minecraft:mossy_cobblestone", 0.80),
        # 同系石積み（石レンガ）
        ("minecraft:stone_bricks", "minecraft:cracked_stone_bricks", 0.70),
        ("minecraft:stone_bricks", "minecraft:mossy_stone_bricks", 0.80),
        ("minecraft:cracked_stone_bricks", "minecraft:mossy_stone_bricks", 0.80),
        # 深層岩レンガ系（同梱 26.4.1 テーブル補完含む）
        ("minecraft:deepslate_bricks", "minecraft:cracked_deepslate_bricks", 0.80),
        ("minecraft:deepslate_bricks", "minecraft:deepslate_tiles", 0.75),
        # 銅酸化 4 段階（全隣接・両端ペア）
        ("minecraft:waxed_copper_block", "minecraft:waxed_exposed_copper", 0.85),
        ("minecraft:waxed_exposed_copper", "minecraft:waxed_weathered_copper", 0.80),
        ("minecraft:waxed_weathered_copper", "minecraft:waxed_oxidized_copper", 0.85),
        ("minecraft:waxed_copper_block", "minecraft:waxed_oxidized_copper", 0.75),
        # 加工度横断の同系統石材・木材（加工度ハードゲート廃止＋相関補正で適合）
        ("minecraft:stone_bricks", "minecraft:cobblestone", 0.55),
        ("minecraft:stone_bricks", "minecraft:andesite", 0.65),
        ("minecraft:stone_bricks", "minecraft:stone", 0.70),
        ("minecraft:mossy_stone_bricks", "minecraft:mossy_cobblestone", 0.60),
        ("minecraft:deepslate_bricks", "minecraft:cobbled_deepslate", 0.65),
        # 木材板材
        ("minecraft:oak_planks", "minecraft:spruce_planks", 0.65),
    ],
)
def test_mixing_compatibility_positive_pairs_pass_with_calibrated_scores(
    block_a: str,
    block_b: str,
    min_expected: float,
) -> None:
    idx = representative_block_index()
    res_ab = compute_mixing_compatibility(block_a, block_b, idx)
    res_ba = compute_mixing_compatibility(block_b, block_a, idx)

    assert res_ab.compatible is True, f"正例が遮断されました: {res_ab}"
    assert res_ab.score >= min_expected, f"正例スコアが低すぎます: {res_ab}"
    assert res_ab.reasons == ()
    assert res_ab.score == pytest.approx(res_ba.score, abs=1e-6)
    assert res_ab.compatible == res_ba.compatible


@pytest.mark.parametrize(
    ("block_a", "block_b", "expected_reason"),
    [
        ("minecraft:stone_bricks", "minecraft:deepslate_bricks", "lightness_mismatch"),
        ("minecraft:stone_bricks", "minecraft:oak_planks", "material_mismatch"),
        ("minecraft:white_concrete", "minecraft:cobblestone", "lightness_mismatch"),
        ("minecraft:white_concrete", "minecraft:white_terracotta", "chroma_mismatch"),
        ("minecraft:oak_planks", "minecraft:oak_log", "wood_bark_mismatch"),
        ("minecraft:stone_bricks", "minecraft:infested_stone_bricks", "excluded_block"),
    ],
)
def test_mixing_compatibility_negative_pairs_hard_blocked_with_reason(
    block_a: str,
    block_b: str,
    expected_reason: str,
) -> None:
    idx = representative_block_index()
    res = compute_mixing_compatibility(block_a, block_b, idx)

    assert res.compatible is False
    assert res.score == 0.0
    assert expected_reason in res.reasons


def test_continuous_penalties_rank_closer_textures_higher() -> None:
    idx = representative_block_index()
    # 同系石積み: 苔石レンガ（方向性・規則性が近い） > ひび石レンガ（規則性差・方向性差あり）
    sb_mossy = compute_mixing_compatibility("minecraft:stone_bricks", "minecraft:mossy_stone_bricks", idx)
    sb_cracked = compute_mixing_compatibility("minecraft:stone_bricks", "minecraft:cracked_stone_bricks", idx)
    assert sb_mossy.score > sb_cracked.score > DEFAULT_MIN_MIXING_SCORE

    # 自然石系: stone x andesite（粗さ・境界差が小さい） > stone x cobblestone（粗さ・境界差が大きい）
    st_and = compute_mixing_compatibility("minecraft:stone", "minecraft:andesite", idx)
    st_cob = compute_mixing_compatibility("minecraft:stone", "minecraft:cobblestone", idx)
    assert st_and.score > st_cob.score > DEFAULT_MIN_MIXING_SCORE


# ---------------------------------------------------------------------------
# 2. 全採用候補ペアワイズ検査（1 対多だけでは漏れる B x C 不適合の検出）
# ---------------------------------------------------------------------------


def test_validate_layer_group_mixing_checks_all_pairs_not_only_primary() -> None:
    base_data = build_representative_blockdata_v3()
    template = base_data["blocks"]["minecraft:stone_bricks"]

    def _make_block(proc: float, lightness: float) -> dict:
        entry = json.loads(json.dumps(template))
        entry["attributes"]["processingLevel"] = proc
        for f in ("up", "down", "north", "south", "west", "east"):
            entry["faces"][f]["median"] = [lightness, 0.0, 0.0]
        return entry

    # A(L=0.55) は B(L=0.42) とも C(L=0.68) とも |ΔL|=0.13 <= 0.18 で適合
    # しかし B x C は |ΔL|=0.26 > 0.18 で不適合 -> 全ペア検査で確実に検出されること
    test_data = {
        **base_data,
        "blocks": {
            "minecraft:test_mid": _make_block(0.50, 0.55),
            "minecraft:test_low": _make_block(0.50, 0.42),
            "minecraft:test_high": _make_block(0.50, 0.68),
        },
        "families": {},
    }
    test_index = BlockIndex.from_blockdata_v3(test_data)

    assert compute_mixing_compatibility("minecraft:test_mid", "minecraft:test_low", test_index).compatible
    assert compute_mixing_compatibility("minecraft:test_mid", "minecraft:test_high", test_index).compatible
    assert not compute_mixing_compatibility("minecraft:test_low", "minecraft:test_high", test_index).compatible

    report = validate_layer_group_mixing(
        ("minecraft:test_mid", "minecraft:test_low", "minecraft:test_high"),
        test_index,
    )
    assert report.compatible is False
    assert len(report.pair_results) == 3
    assert len(report.incompatible_pairs) == 1
    bad = report.incompatible_pairs[0]
    assert {bad.block_a, bad.block_b} == {"minecraft:test_low", "minecraft:test_high"}
    assert "lightness_mismatch" in bad.reasons
    assert bad.lightness_diff == pytest.approx(0.26, abs=1e-4)
    assert MAX_LIGHTNESS_DIFF < 0.26


# ---------------------------------------------------------------------------
# 3. MaterialPaletteResolver: 主材質・変化材質・装飾材質・動的 MaterialShader
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "theme",
    ("medieval", "gothic", "modern", "coastal", "rustic", "industrial", "medieval_cottage", "stone_keep"),
)
def test_palette_resolver_produces_consistent_slots_and_zero_warning_shader(theme: str) -> None:
    palette = resolve_material_palette(PaletteIntent(theme=theme, weathering=0.45))

    for slot in (palette.wall, palette.roof, palette.foundation, palette.floor):
        assert slot.mixing_report.compatible is True, f"{theme}.{slot.slot} が混合不適合です"
        assert slot.primary not in slot.variations

    # 屋根・トリムの派生形状整合
    assert "roof_stairs" in palette.roles
    assert "trim_stairs" in palette.roles
    assert "trim_slab" in palette.roles
    assert "door" in palette.roles
    assert palette.decor.door.endswith("_door")

    # 動的 MaterialShader 生成と混合検査ゼロ警告
    shader = palette.to_material_shader()
    assert inspect_shader_mixing(shader) == ()

    # 論理ロール指定モードでも正常合成
    role_shader = palette.to_material_shader(use_target_roles=True)
    assert inspect_shader_mixing(role_shader) == ()
    assert any(r.target_roles for r in role_shader.rules)


def test_palette_resolver_returns_empty_variations_when_no_compatible_candidate() -> None:
    base_data = build_representative_blockdata_v3()
    # 高加工・高明度の孤立ブロック（他は低加工・低明度の丸石のみ）
    isolated_data = {
        **base_data,
        "blocks": {
            "minecraft:quartz_block": base_data["blocks"]["minecraft:quartz_block"],
            "minecraft:cobblestone": base_data["blocks"]["minecraft:cobblestone"],
            "minecraft:andesite": base_data["blocks"]["minecraft:andesite"],
            "minecraft:oak_planks": base_data["blocks"]["minecraft:oak_planks"],
            "minecraft:oak_stairs": base_data["blocks"]["minecraft:oak_stairs"],
            "minecraft:oak_slab": base_data["blocks"]["minecraft:oak_slab"],
            "minecraft:oak_door": base_data["blocks"]["minecraft:oak_door"],
        },
        "families": {
            "oak_planks": {
                "full": "minecraft:oak_planks",
                "stairs": "minecraft:oak_stairs",
                "slab": "minecraft:oak_slab",
                "door": "minecraft:oak_door",
            }
        },
    }
    isolated_index = BlockIndex.from_blockdata_v3(isolated_data)

    palette = MaterialPaletteResolver(isolated_index).resolve(
        PaletteIntent(
            theme="classical",
            weathering=0.5,
            wall=SlotIntent(fixed_block="minecraft:quartz_block"),
        )
    )
    assert palette.wall.primary == "minecraft:quartz_block"
    assert palette.wall.variations == ()
    assert palette.wall.damp_layers == ()
    assert palette.wall.mixing_report.compatible is True

    # 単一主材質のまま動的 MaterialShader を生成しても警告ゼロで成立する
    shader = palette.to_material_shader()
    assert inspect_shader_mixing(shader, block_index=isolated_index) == ()


def test_palette_resolver_decor_prefers_processing_advantage_and_contrast_on_rough_wall() -> None:
    palette = resolve_material_palette(
        PaletteIntent(
            theme="medieval",
            wall=SlotIntent(fixed_block="minecraft:cobblestone"),
        )
    )
    # 粗石壁（proc ~ 0.23）に対して装飾トリムは加工度優位を持つこと
    assert palette.wall.primary == "minecraft:cobblestone"
    assert palette.decor.processing_advantage > 0.25
    assert palette.decor.trim != palette.wall.primary


def test_dynamic_shader_works_for_arbitrary_custom_wall_materials() -> None:
    for custom_wall in ("minecraft:stone_bricks", "minecraft:deepslate_bricks", "minecraft:waxed_copper_block"):
        palette = resolve_material_palette(
            PaletteIntent(
                theme="medieval",
                weathering=0.60,
                wall=SlotIntent(fixed_block=custom_wall),
            )
        )
        shader = palette.to_material_shader()
        assert inspect_shader_mixing(shader) == ()

        bounds = AABB(Vec3(0, 0, 0), Vec3(23, 9, 2))
        vol = RegionVolume(bounds)
        for y in range(10):
            for x in range(24):
                vol.set(
                    Vec3(x, y, 1),
                    BlockState.of(custom_wall),
                    CellAttributes(role="wall"),
                    source_id=f"w.{x}.{y}",
                )

        report = apply_material_shader(vol, shader, seed=17, ground_height=0)
        assert report.evaluated_cells == 240
        assert report.warnings == ()
        emitted = {vol.get(Vec3(x, y, 1)).id for y in range(10) for x in range(24)}  # type: ignore[union-attr]
        assert len(emitted) >= 2, f"{custom_wall} の動的シェーダで変化が発生しませんでした: {emitted}"
        # 出力された全ブロックペアも混合適性を満たすこと
        assert validate_layer_group_mixing(sorted(emitted)).compatible is True


# ---------------------------------------------------------------------------
# 4. 明示カスタムシェーダの警告付き適用許可 & 既定プリセット厳格検査
# ---------------------------------------------------------------------------


def test_explicit_custom_shader_with_incompatible_layers_is_allowed_with_structured_warnings() -> None:
    custom_shader = MaterialShader(
        name="user_explicit_mix",
        wavelength=9.0,
        rules=(
            MaterialLayerRule(
                name="mixed_stone",
                target_blocks=("minecraft:stone_bricks",),
                base_layers=(
                    ("minecraft:stone_bricks", 0.55),
                    ("minecraft:deepslate_bricks", 0.45),
                ),
            ),
        ),
    )

    notices = inspect_shader_mixing(custom_shader)
    assert len(notices) == 1
    assert isinstance(notices[0], MixingNotice)
    assert notices[0].rule_name == "mixed_stone"
    assert "lightness_mismatch" in notices[0].reasons
    assert notices[0].to_dict()["severity"] == "warning"

    bounds = AABB(Vec3(0, 0, 0), Vec3(19, 7, 2))
    vol = RegionVolume(bounds)
    for y in range(8):
        for x in range(20):
            vol.set(Vec3(x, y, 1), BlockState.of("minecraft:stone_bricks"), source_id=f"w.{x}.{y}")

    warnings_out: list[MixingNotice] = []
    report = apply_material_shader(vol, custom_shader, seed=3, ground_height=0, warnings_out=warnings_out)

    # 遮断せず適用される
    assert report.evaluated_cells == 160
    assert report.replaced_cells > 0
    emitted = {vol.get(Vec3(x, y, 1)).id for y in range(8) for x in range(20)}  # type: ignore[union-attr]
    assert "minecraft:deepslate_bricks" in emitted
    # 構造化警告が report.warnings と warnings_out の双方へ返される
    assert len(report.warnings) == 1
    assert warnings_out == list(report.warnings)


def test_all_builtin_building_presets_have_zero_mixing_warnings_and_reject_broken_preset(
    tmp_path: Path,
) -> None:
    for preset_name in list_building_presets():
        shader, _ = load_building_shader_preset(preset_name, validate_mixing=True)
        assert inspect_shader_mixing(shader) == (), f"プリセット {preset_name!r} に混合警告があります"

    # 明度差不適合を含む不正プリセット JSON は validate_mixing=True で厳格拒否される
    broken_path = tmp_path / "broken_presets.json"
    broken_path.write_text(
        json.dumps(
            {
                "version": 1,
                "presets": {
                    "bad_stone": {
                        "shader": {
                            "name": "bad_stone",
                            "noise": {"wavelength": 10.0},
                            "rules": [
                                {
                                    "name": "bad_rule",
                                    "target_blocks": ["minecraft:stone_bricks"],
                                    "base_layers": [
                                        ["minecraft:stone_bricks", 0.5],
                                        ["minecraft:deepslate_bricks", 0.5],
                                    ],
                                }
                            ],
                        },
                        "weathering": {},
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(WorldForgeError, match="混合不適合"):
        load_building_shader_preset("bad_stone", path=broken_path, validate_mixing=True)


# ---------------------------------------------------------------------------
# 5. 重点監査フィードバック 5 件の回帰テスト
# ---------------------------------------------------------------------------


def test_unknown_color_is_hard_blocked_in_mixing_compatibility() -> None:
    # 代表 BlockIndex 未登録（同梱 26.4.1 にのみ存在し side_oklab=None）のブロックは明度不明で遮断
    res = compute_mixing_compatibility(
        "minecraft:stone_bricks",
        "minecraft:chiseled_stone_bricks",
        representative_block_index(),
    )
    assert res.compatible is False
    assert res.score == 0.0
    assert res.reasons == ("unknown_color",)
    assert res.lightness_diff is None

    # faces 欠落ブロックも同様に unknown_color で遮断される
    base_data = build_representative_blockdata_v3()
    no_color_entry = json.loads(json.dumps(base_data["blocks"]["minecraft:stone_bricks"]))
    no_color_entry.pop("faces", None)
    test_data = {
        **base_data,
        "blocks": {
            "minecraft:stone_bricks": base_data["blocks"]["minecraft:stone_bricks"],
            "minecraft:test_colorless_bricks": no_color_entry,
        },
        "families": {},
    }
    idx = BlockIndex.from_blockdata_v3(test_data)
    res2 = compute_mixing_compatibility("minecraft:stone_bricks", "minecraft:test_colorless_bricks", idx)
    assert res2.compatible is False
    assert res2.score == 0.0
    assert res2.reasons == ("unknown_color",)


def test_all_building_presets_blocks_registered_with_side_oklab_in_representative_index() -> None:
    idx = representative_block_index()
    presets = load_building_presets()
    for preset_name, entry in presets.items():
        for rule in entry["shader"]["rules"]:
            referenced: list[str] = list(rule.get("target_blocks", ()))
            for group_key in ("base_layers", "damp_layers", "top_layers"):
                referenced.extend(str(item[0]) for item in rule.get(group_key, ()))
            for raw_id in referenced:
                bid = normalize_block_id(raw_id)
                rec = idx.get(bid)
                assert rec is not None, f"{preset_name}.{rule['name']}: 代表 Index 未登録 {bid}"
                assert rec.face_oklab.get("side") is not None, (
                    f"{preset_name}.{rule['name']}: side_oklab 欠落 {bid}"
                )


def test_pinned_roof_and_trim_allow_missing_family_shapes_by_default() -> None:
    palette = resolve_material_palette(
        PaletteIntent(
            theme="medieval",
            roof=SlotIntent(fixed_block="minecraft:smooth_stone"),
            decor=SlotIntent(fixed_block="minecraft:iron_block"),
        )
    )
    assert palette.roof.primary == palette.roles["roof_stairs"] == "minecraft:smooth_stone"
    assert palette.roles["roof_slab"] == "minecraft:smooth_stone_slab"
    assert palette.decor.trim == palette.decor.trim_stairs == palette.decor.trim_slab == "minecraft:iron_block"


@pytest.mark.parametrize(("slot", "block_id"), [("roof", "smooth_stone"), ("decor", "iron_block")])
def test_pinned_material_enforces_explicit_required_family_shapes(slot: str, block_id: str) -> None:
    options = {slot: SlotIntent(fixed_block=f"minecraft:{block_id}", required_family_shapes=("stairs",))}
    with pytest.raises(PaletteResolutionError, match="必須派生形状"):
        resolve_material_palette(PaletteIntent(theme="medieval", **options))


def test_automatic_roof_and_trim_enforce_only_explicit_required_family_shapes() -> None:
    base_data = build_representative_blockdata_v3()
    no_stairs_data = {
        **base_data,
        "blocks": {
            "minecraft:stone_bricks": base_data["blocks"]["minecraft:stone_bricks"],
            "minecraft:cobblestone": base_data["blocks"]["minecraft:cobblestone"],
            "minecraft:oak_planks": base_data["blocks"]["minecraft:oak_planks"],
            "minecraft:oak_door": base_data["blocks"]["minecraft:oak_door"],
        },
        "families": {},
    }
    resolver = MaterialPaletteResolver(BlockIndex.from_blockdata_v3(no_stairs_data))
    palette = resolver.resolve(PaletteIntent(theme="medieval"))
    assert palette.roles["roof_stairs"] == palette.roof.primary
    assert palette.decor.trim_stairs == palette.decor.trim

    for slot in ("roof", "decor"):
        options = {slot: SlotIntent(required_family_shapes=("stairs", "slab"))}
        with pytest.raises(PaletteResolutionError, match="必須派生形状"):
            resolver.resolve(PaletteIntent(theme="medieval", **options))


def test_incompatible_copper_oxidation_chain_falls_back_to_single_primary_and_is_detected() -> None:
    base_data = build_representative_blockdata_v3()
    # waxed_oxidized_copper の明度を極端に暗く改変し、酸化連鎖内の混合不適合を誘発
    tampered = json.loads(json.dumps(base_data))
    for face in ("up", "down", "north", "south", "west", "east"):
        tampered["blocks"]["minecraft:waxed_oxidized_copper"]["faces"][face]["median"] = [0.15, -0.05, 0.01]
    tampered_idx = BlockIndex.from_blockdata_v3(tampered)

    # 1) 自動解決では不適合な酸化チェーンを採用せず単一主材質へフォールバック
    palette = MaterialPaletteResolver(tampered_idx).resolve(
        PaletteIntent(
            theme="industrial",
            weathering=0.6,
            wall=SlotIntent(fixed_block="minecraft:waxed_copper_block"),
        )
    )
    assert palette.wall.primary == "minecraft:waxed_copper_block"
    assert palette.wall.copper_oxidation_enabled is False
    assert palette.wall.mixing_report.compatible is True

    shader = palette.to_material_shader()
    wall_rules = [r for r in shader.rules if r.name.startswith("wall_")]
    assert len(wall_rules) == 1
    assert wall_rules[0].copper_oxidation is None
    assert wall_rules[0].base_layers == (("minecraft:waxed_copper_block", 1.0),)
    assert inspect_shader_mixing(shader, block_index=tampered_idx) == ()

    # 2) 明示カスタムシェーダで不適合な銅酸化ルールを指定した場合は inspect_shader_mixing が警告を返す
    custom_copper = MaterialShader(
        name="custom_copper_mix",
        wavelength=10.0,
        rules=(
            MaterialLayerRule(
                name="copper_patina",
                target_blocks=("minecraft:waxed_copper_block",),
                copper_oxidation=CopperOxidationRule(intensity=0.5, waxed=True),
            ),
        ),
    )
    notices = inspect_shader_mixing(custom_copper, block_index=tampered_idx)
    assert len(notices) >= 1
    assert any("lightness_mismatch" in n.reasons for n in notices)


def test_duplicate_primary_across_slots_preserves_per_slot_rules_via_target_roles() -> None:
    palette = resolve_material_palette(
        PaletteIntent(
            theme="medieval",
            weathering=0.55,
            wall=SlotIntent(fixed_block="minecraft:stone_bricks"),
            foundation=SlotIntent(fixed_block="minecraft:stone_bricks"),
        )
    )
    shader = palette.to_material_shader()
    by_name = {r.name: r for r in shader.rules}
    assert "wall_material" in by_name
    assert "foundation_material" in by_name

    wall_rule = by_name["wall_material"]
    found_rule = by_name["foundation_material"]
    # 同一主材質の部位は target_roles で分離され、それぞれの湿潤高さ・上面設定が保持される
    assert "wall" in wall_rule.target_roles
    assert "foundation" in found_rule.target_roles
    assert wall_rule.ground_damp_height == 3
    assert found_rule.ground_damp_height == 2
    assert wall_rule.ground_damp_weight != found_rule.ground_damp_weight
    assert inspect_shader_mixing(shader) == ()
