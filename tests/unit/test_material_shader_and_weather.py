"""WF-12 ユニットテスト: 空間相関 MaterialShader & バグ修正版ストリーミング weather.py。"""

from __future__ import annotations

import numpy as np
import pytest

from worldforge.blockdata.classification import copper_oxidation_stage
from worldforge.blockdata.generator import build_representative_blockdata_v3
from worldforge.blockdata.index import representative_block_index
from worldforge.ir.shaders import (
    CopperOxidationRule,
    MaterialLayerRule,
    MaterialShader,
    apply_material_shader,
    compute_rule_ratio_thresholds,
    derive_shape_variant_id,
    is_block_excluded,
    is_shape_and_property_compatible,
    list_building_presets,
    load_building_shader_preset,
    resolve_block_shape,
    shader_required_halo,
)
from worldforge.ir.weather import apply_weather, required_halo
from worldforge.model.block import BlockState
from worldforge.model.errors import WorldForgeError
from worldforge.model.vec import AABB, Vec3
from worldforge.verify.semantic import detect_vanilla_survival_violations
from worldforge.storage.spool import RegionTile
from worldforge.storage.volume import BlockVolume, CellAttributes, RegionVolume


def _adjacency_match_rate(grid: np.ndarray) -> float:
    """2D ラベル配列の 4 近傍同一ラベル率（空間自己相関指標）を算出する。"""
    same_x = grid[:, :-1] == grid[:, 1:]
    same_y = grid[:-1, :] == grid[1:, :]
    return float((np.sum(same_x) + np.sum(same_y)) / (same_x.size + same_y.size))


def _make_stone_wall_volume(width: int, height: int, *, block_id: str = "minecraft:stone_bricks") -> RegionVolume:
    bounds = AABB(Vec3(0, 0, 0), Vec3(width - 1, height - 1, 2))
    vol = RegionVolume(bounds)
    state = BlockState.parse(block_id)
    for y in range(height):
        for x in range(width):
            vol.set(
                Vec3(x, y, 1),
                state,
                CellAttributes(role="wall", element="facade"),
                source_id=f"cottage.s1.wall_{x}_{y}",
            )
    return vol


def _snapshot_cells(vol: RegionVolume, core: AABB) -> dict[Vec3, tuple[BlockState | None, CellAttributes, str | None]]:
    out: dict[Vec3, tuple[BlockState | None, CellAttributes, str | None]] = {}
    for y in range(core.min.y, core.max.y + 1):
        for z in range(core.min.z, core.max.z + 1):
            for x in range(core.min.x, core.max.x + 1):
                pos = Vec3(x, y, z)
                out[pos] = (vol.get(pos), vol.attributes(pos), vol.source_id_at(pos))
    return out


def _iter_tiles_3d(
    bounds: AABB,
    step_x: int,
    step_y: int,
    step_z: int,
    *,
    reverse: bool = False,
) -> list[AABB]:
    boxes: list[AABB] = []
    for y0 in range(bounds.min.y, bounds.max.y + 1, step_y):
        y1 = min(y0 + step_y - 1, bounds.max.y)
        for z0 in range(bounds.min.z, bounds.max.z + 1, step_z):
            z1 = min(z0 + step_z - 1, bounds.max.z)
            for x0 in range(bounds.min.x, bounds.max.x + 1, step_x):
                x1 = min(x0 + step_x - 1, bounds.max.x)
                boxes.append(AABB(Vec3(x0, y0, z0), Vec3(x1, y1, z1)))
    if reverse:
        boxes.reverse()
    return boxes


# ---------------------------------------------------------------------------
# 1. 空間自己相関（ゴマ塩ノイズ反証）
# ---------------------------------------------------------------------------


def test_material_shader_spatial_autocorrelation_beats_white_noise() -> None:
    shader, _ = load_building_shader_preset("medieval_stone")
    vol = _make_stone_wall_volume(44, 20)
    report = apply_material_shader(vol, shader, seed=42, ground_height=0)
    assert report.evaluated_cells == 44 * 20
    assert report.replaced_cells > 0

    ids = sorted({vol.get(Vec3(x, y, 1)).id for y in range(20) for x in range(44)})  # type: ignore[union-attr]
    assert len(ids) >= 3, f"複数ブロックのクラスタ混色が起きるべき: {ids}"

    id_to_int = {bid: i for i, bid in enumerate(ids)}
    grid = np.array(
        [[id_to_int[vol.get(Vec3(x, y, 1)).id] for x in range(44)] for y in range(20)],  # type: ignore[union-attr]
        dtype=np.int32,
    )
    shader_corr = _adjacency_match_rate(grid)
    corr_x = float(np.mean(grid[:, :-1] == grid[:, 1:]))
    corr_y = float(np.mean(grid[:-1, :] == grid[1:, :]))

    # 同一頻度分布の独立ホワイトノイズ（シャッフル）と比較
    rng = np.random.default_rng(12345)
    flat = grid.ravel().copy()
    rng.shuffle(flat)
    white_corr = _adjacency_match_rate(flat.reshape(grid.shape))

    assert shader_corr - white_corr >= 0.06, (
        f"ホワイトノイズを有意に上回る必要があります: shader={shader_corr:.3f}, white={white_corr:.3f}"
    )
    assert corr_x > corr_y, (
        f"水平コース異方性 (corr_x > corr_y) が維持される必要があります: corr_x={corr_x:.3f}, corr_y={corr_y:.3f}"
    )

    # 過大ブロブ不在（5x5 窓局所密度標準偏差 <= 0.16）
    primary_int = id_to_int["minecraft:stone_bricks"]
    non_primary = (grid != primary_int).astype(np.float64)
    win_means = np.lib.stride_tricks.sliding_window_view(non_primary, (5, 5)).mean(axis=(2, 3))
    local_density_std = float(win_means.std())
    assert local_density_std <= 0.16, (
        f"5x5 窓局所密度標準偏差が大きすぎます（過大ブロブの疑い）: {local_density_std:.3f}"
    )

    # 16 マス周期非反復
    shift16_match = float(np.mean(grid[:, :-16] == grid[:, 16:]))
    assert shift16_match < 0.85, f"16 マス周期反復が検出されました: {shift16_match:.3f}"


def test_weather_spatial_autocorrelation_beats_white_noise() -> None:
    vol = _make_stone_wall_volume(44, 20, block_id="minecraft:cobblestone")
    tile = RegionTile(vol.region, vol, vol.region)
    apply_weather(
        tile,
        seed=77,
        config={"age": 0.6, "noise_wavelength": 9.0, "moss": {"amount": 0.8}},
        ground_height=0,
        randomness=0.5,
    )
    grid = np.array(
        [[1 if vol.get(Vec3(x, y, 1)).id == "minecraft:mossy_cobblestone" else 0 for x in range(44)] for y in range(20)],  # type: ignore[union-attr]
        dtype=np.int32,
    )
    moss_rate = float(grid.mean())
    assert 0.20 <= moss_rate <= 0.80

    weather_corr = _adjacency_match_rate(grid)
    rng = np.random.default_rng(99)
    flat = grid.ravel().copy()
    rng.shuffle(flat)
    white_corr = _adjacency_match_rate(flat.reshape(grid.shape))

    assert weather_corr - white_corr >= 0.25, (
        f"風化の空間自己相関がホワイトノイズを有意に上回る必要があります: "
        f"weather={weather_corr:.3f}, white={white_corr:.3f}"
    )


# ---------------------------------------------------------------------------
# 2. 形状クラス・向きプロパティ 100% 保存 & infested_* ゼロ検証
# ---------------------------------------------------------------------------


def test_shader_preserves_shape_properties_source_id_and_forbids_infested() -> None:
    # infested_* をルールへ直接指定すると初期化時点で拒否される
    with pytest.raises(WorldForgeError, match="除外対象"):
        MaterialLayerRule(
            name="bad",
            target_blocks=("minecraft:stone_bricks",),
            base_layers=(("minecraft:infested_stone_bricks", 1.0),),
        )

    vol = BlockVolume()
    samples = [
        (
            Vec3(0, 0, 0),
            BlockState.parse("minecraft:stone_brick_stairs[facing=east,half=top,shape=inner_left,waterlogged=false]"),
            "b1.stairs",
        ),
        (
            Vec3(1, 0, 0),
            BlockState.parse("minecraft:stone_brick_slab[type=top,waterlogged=true]"),
            "b1.slab",
        ),
        (
            Vec3(2, 0, 0),
            BlockState.parse("minecraft:stone_brick_wall[east=tall,north=low,south=none,up=true,waterlogged=false,west=none]"),
            "b1.wall",
        ),
        (
            Vec3(3, 0, 0),
            BlockState.parse("minecraft:oak_log[axis=x]"),
            "b1.beam",
        ),
    ]
    for pos, st, sid in samples:
        vol.set(pos, st, CellAttributes(role="trim", element="e"), source_id=sid)

    # 意図的に形状混在・非互換（oak_log に対する oak_planks 等）を含むルール
    shader = MaterialShader(
        name="compat_test",
        wavelength=8.0,
        rules=(
            MaterialLayerRule(
                name="stone_mix",
                target_blocks=("minecraft:stone_bricks",),
                base_layers=(
                    ("minecraft:cobblestone", 0.50),
                    ("minecraft:mossy_stone_bricks", 0.50),
                ),
                match_family_shapes=True,
            ),
            MaterialLayerRule(
                name="log_incompatible_planks",
                target_blocks=("minecraft:oak_log",),
                base_layers=(("minecraft:oak_planks", 1.0),),
                match_family_shapes=False,
            ),
        ),
    )

    apply_material_shader(vol, shader, seed=11, ground_height=0)

    for pos, orig, expected_sid in samples:
        after = vol.get(pos)
        assert after is not None
        assert not is_block_excluded(after.id)
        assert not after.id.startswith("minecraft:infested_")
        assert resolve_block_shape(after.id) == resolve_block_shape(orig.id)
        assert after.properties == orig.properties, (
            f"プロパティが変化しました: {orig.to_string()} -> {after.to_string()}"
        )
        assert vol.source_id_at(pos) == expected_sid

    # axis を持つ oak_log は axis を持たない oak_planks に誤置換されない
    assert vol.get(Vec3(3, 0, 0)) == BlockState.parse("minecraft:oak_log[axis=x]")


def test_shader_and_weather_never_emit_excluded_blocks() -> None:
    bd = build_representative_blockdata_v3()
    idx = representative_block_index()
    shader, weather_cfg = load_building_shader_preset("ancient_castle_weathering")
    vol = _make_stone_wall_volume(20, 12)
    tile = RegionTile(vol.region, vol, vol.region)

    apply_material_shader(tile, shader, seed=5, ground_height=0, block_index=idx, block_data=bd)
    apply_weather(tile, idx, seed=5, config=weather_cfg, ground_height=0, randomness=0.4, block_data=bd)

    for _, state in vol:
        if state.id == "minecraft:air":
            continue
        assert not state.id.startswith("minecraft:infested_")
        assert not is_block_excluded(state.id, block_index=idx, block_data=bd)


# ---------------------------------------------------------------------------
# 3. 銅 4 段階酸化の既定 waxed_* 検証
# ---------------------------------------------------------------------------


def test_copper_oxidation_defaults_to_waxed_and_preserves_shape_and_props() -> None:
    shader, weather_cfg = load_building_shader_preset("copper_roof")
    bounds = AABB(Vec3(0, 0, 0), Vec3(31, 7, 3))
    vol = RegionVolume(bounds)

    for y in range(8):
        for x in range(32):
            if y % 3 == 0:
                st = BlockState.parse("minecraft:copper_block")
            elif y % 3 == 1:
                st = BlockState.parse("minecraft:cut_copper_stairs[facing=south,half=bottom,shape=straight]")
            else:
                st = BlockState.parse("minecraft:cut_copper_slab[type=top]")
            vol.set(Vec3(x, y, 1), st, CellAttributes(role="roof"), source_id=f"roof.{x}.{y}")

    apply_material_shader(vol, shader, seed=101, ground_height=0)

    stages_seen: set[str] = set()
    for y in range(8):
        for x in range(32):
            pos = Vec3(x, y, 1)
            st = vol.get(pos)
            assert st is not None
            info = copper_oxidation_stage(st.id)
            assert info is not None
            stage_name, is_waxed = info
            assert is_waxed is True, f"既定で waxed_* を出力すべき: {st.id}"
            stages_seen.add(stage_name)
            assert vol.source_id_at(pos) == f"roof.{x}.{y}"
            if y % 3 == 1:
                assert resolve_block_shape(st.id) == "stairs"
                assert st.properties == (("facing", "south"), ("half", "bottom"), ("shape", "straight"))
            elif y % 3 == 2:
                assert resolve_block_shape(st.id) == "slab"
                assert st.properties == (("type", "top"),)

    assert len(stages_seen) >= 3, f"複数段階の銅酸化ブレンドが出現すべき: {stages_seen}"

    # weather.py の銅酸化も既定 allow_unwaxed=False で waxed_* を維持
    vol2 = RegionVolume(AABB(Vec3(0, 0, 0), Vec3(15, 3, 2)))
    for x in range(16):
        vol2.set(
            Vec3(x, 1, 1),
            BlockState.parse("minecraft:cut_copper_stairs[facing=west,half=top,shape=straight]"),
            source_id=f"copper.{x}",
        )
    apply_weather(
        RegionTile(vol2.region, vol2, vol2.region),
        seed=9,
        config=weather_cfg,
        ground_height=0,
        randomness=0.2,
    )
    changed = 0
    for x in range(16):
        st = vol2.get(Vec3(x, 1, 1))
        assert st is not None
        assert st.properties == (("facing", "west"), ("half", "top"), ("shape", "straight"))
        assert vol2.source_id_at(Vec3(x, 1, 1)) == f"copper.{x}"
        if st.id != "minecraft:cut_copper_stairs":
            changed += 1
            info = copper_oxidation_stage(st.id)
            assert info is not None and info[1] is True
    assert changed > 0


# ---------------------------------------------------------------------------
# 4. age == 0.0 劣化ゼロ保証（バグ1修正検証）
# ---------------------------------------------------------------------------


def test_weather_age_zero_guarantees_zero_changes_even_with_all_params_maxed() -> None:
    bounds = AABB(Vec3(0, 0, 0), Vec3(11, 7, 5))
    vol = RegionVolume(bounds)
    for y in range(1, 7):
        for x in range(1, 11):
            vol.set(
                Vec3(x, y, 2),
                BlockState.of("minecraft:stone_bricks" if x % 2 == 0 else "minecraft:copper_block"),
                CellAttributes(role="wall", element="north_wall"),
                source_id=f"w.{x}.{y}",
            )
    for x in range(1, 11):
        vol.set(Vec3(x, 0, 2), BlockState.of("minecraft:dirt"), source_id=f"g.{x}")
        vol.set(Vec3(x, 1, 1), BlockState.of("minecraft:water"), source_id=f"water.{x}")

    before = _snapshot_cells(vol, bounds)

    maxed_config = {
        "age": 0.0,
        "moss": {
            "amount": 1.0,
            "water_proximity": {"weight": 1.0, "radius": 5},
            "ground_proximity": {"weight": 1.0, "height": 5},
            "north_facing": 1.0,
        },
        "cracks": {"amount": 1.0, "exposure": 1.0},
        "oxidation": {
            "amount": 1.0,
            "water_weight": 1.0,
            "water_radius": 5,
            "top_exposure": 1.0,
        },
        "missing_blocks": 1.0,
        "vegetation": 1.0,
        "vine_max_length": 5,
    }

    diagnostics = apply_weather(
        RegionTile(bounds, vol, bounds),
        seed=123,
        config=maxed_config,
        ground_height=0,
        randomness=1.0,
    )

    assert diagnostics == ()
    assert _snapshot_cells(vol, bounds) == before


# ---------------------------------------------------------------------------
# 5. randomness 正バイアス解消検証（バグ2修正検証）
# ---------------------------------------------------------------------------


def test_weather_randomness_has_no_positive_bias() -> None:
    def _measure_moss_rate(randomness: float, seed: int) -> float:
        vol = _make_stone_wall_volume(48, 24, block_id="minecraft:cobblestone")
        apply_weather(
            RegionTile(vol.region, vol, vol.region),
            seed=seed,
            config={"age": 0.5, "noise_wavelength": 8.0, "moss": {"amount": 0.8}},
            ground_height=0,
            randomness=randomness,
        )
        mossy = sum(
            1
            for y in range(24)
            for x in range(48)
            if vol.get(Vec3(x, y, 1)).id == "minecraft:mossy_cobblestone"  # type: ignore[union-attr]
        )
        return mossy / float(48 * 24)

    # 複数シード平均で randomness=0.0 と randomness=1.0 の平均変化率を比較
    rates_r0 = [_measure_moss_rate(0.0, s) for s in (10, 20, 30, 40)]
    rates_r1 = [_measure_moss_rate(1.0, s) for s in (10, 20, 30, 40)]
    mean_r0 = sum(rates_r0) / len(rates_r0)
    mean_r1 = sum(rates_r1) / len(rates_r1)

    # 期待強度 I = 0.5 * 0.8 = 0.40 付近であり、r=1.0 でも正側へ偏らないこと
    assert abs(mean_r0 - 0.40) < 0.08, f"ベース変化率が期待強度から逸脱: {mean_r0:.3f}"
    assert abs(mean_r1 - mean_r0) < 0.08, (
        f"randomness により平均変化率が正側へ偏っています: r0={mean_r0:.3f}, r1={mean_r1:.3f}"
    )


# ---------------------------------------------------------------------------
# 6. 連続垂下ツタの支持・非浮遊検証
# ---------------------------------------------------------------------------


def test_weather_hanging_vines_are_continuously_supported_and_never_float() -> None:
    bounds = AABB(Vec3(0, 0, 0), Vec3(23, 12, 4))
    vol = RegionVolume(bounds)
    # 上半分に壁（y=6..11）、下半分（y=1..5）は空中オーバーハングにして垂下ツタを誘発
    for y in range(6, 12):
        for x in range(1, 23):
            vol.set(
                Vec3(x, y, 2),
                BlockState.of("minecraft:stone_bricks"),
                CellAttributes(role="wall"),
                source_id=f"wall.{x}.{y}",
            )

    apply_weather(
        RegionTile(bounds, vol, bounds),
        seed=314,
        config={
            "age": 1.0,
            "vegetation": 0.75,
            "vine_max_length": 5,
            "missing_blocks": 0.15,
            "noise_wavelength": 7.0,
        },
        ground_height=0,
        randomness=0.3,
    )

    face_offsets = {
        "east": Vec3(1, 0, 0),
        "west": Vec3(-1, 0, 0),
        "south": Vec3(0, 0, 1),
        "north": Vec3(0, 0, -1),
    }
    non_solid = {"minecraft:air", "minecraft:cave_air", "minecraft:void_air", "minecraft:water", "minecraft:vine"}

    vines = {pos: st for pos, st in vol if st.id == "minecraft:vine"}
    assert len(vines) >= 10, "十分な数のツタが生成されるべき"

    hanging_below_wall = 0
    for pos, st in vines.items():
        attached_faces = [face for face, val in st.properties if val == "true" and face in face_offsets]
        assert len(attached_faces) == 1, f"ツタの付着面プロパティが不正: {st.to_string()}"
        face = attached_faces[0]

        # 上方向へ辿り、必ず壁面支持アンカーへ途切れず到達すること
        cur = pos
        supported = False
        while cur in vines:
            cur_st = vines[cur]
            assert cur_st.get(face) == "true"
            nbr = vol.get(cur + face_offsets[face])
            if nbr is not None and nbr.id not in non_solid:
                supported = True
                break
            cur = cur + Vec3(0, 1, 0)

        assert supported, f"空中に浮いた断片ツタを検出しました: {pos} {st.to_string()}"
        if pos.y < 6:
            hanging_below_wall += 1

    assert hanging_below_wall > 0, "壁面下端から下方向へ連続垂下するツタが形成されるべき"


# ---------------------------------------------------------------------------
# 7. required_halo タイル分割 vs 一括適用 境界ビット完全一致テスト
# ---------------------------------------------------------------------------


def _build_complex_scene() -> RegionVolume:
    bounds = AABB(Vec3(0, 0, 0), Vec3(19, 11, 13))
    vol = RegionVolume(bounds)
    # 地面（土＋水路）
    for z in range(14):
        for x in range(20):
            if z in (1, 2):
                vol.set(Vec3(x, 0, z), BlockState.of("minecraft:water"), source_id="site.water")
            else:
                vol.set(Vec3(x, 0, z), BlockState.of("minecraft:dirt"), source_id="site.ground")
    # 石壁＋階段＋ハーフ＋銅屋根
    for y in range(1, 9):
        for x in range(2, 18):
            if y == 8:
                st = BlockState.parse("minecraft:cut_copper_stairs[facing=north,half=bottom,shape=straight]")
                sid = f"roof.{x}"
            elif y == 1 and x % 3 == 0:
                st = BlockState.parse("minecraft:stone_brick_slab[type=bottom]")
                sid = f"plinth.{x}"
            else:
                st = BlockState.of("minecraft:stone_bricks")
                sid = f"wall.{x}.{y}"
            vol.set(Vec3(x, y, 5), st, CellAttributes(role="wall", element="north"), source_id=sid)
    return vol


def test_material_shader_tiled_matches_monolithic_bit_exact() -> None:
    shader, _ = load_building_shader_preset("medieval_stone")
    # 銅酸化ルールも併用した複合シェーダでテスト
    copper_shader, _ = load_building_shader_preset("copper_roof")
    combined = MaterialShader(
        name="combined_tile_test",
        wavelength=9.0,
        rules=shader.rules + copper_shader.rules,
    )
    halo = shader_required_halo(combined)
    assert halo >= 4

    # (a) compute_rule_ratio_thresholds 共有時: 一括＝タイル分割ビット完全一致（銅酸化併用含む）
    mono = _build_complex_scene()
    bounds = mono.region
    thresholds = compute_rule_ratio_thresholds(
        RegionTile(bounds, mono, bounds), combined, seed=2026, ground_height=0
    )
    apply_material_shader(
        RegionTile(bounds, mono, bounds),
        combined,
        seed=2026,
        ground_height=0,
        ratio_thresholds=thresholds,
    )
    expected = _snapshot_cells(mono, bounds)

    for step_x, step_y, step_z in ((6, 5, 5), (9, 12, 7)):
        for reverse in (False, True):
            source = _build_complex_scene()
            merged: dict[Vec3, tuple[BlockState | None, CellAttributes, str | None]] = {}
            for core in _iter_tiles_3d(bounds, step_x, step_y, step_z, reverse=reverse):
                padded = AABB(
                    Vec3.max(core.min - Vec3(halo, halo, halo), bounds.min),
                    Vec3.min(core.max + Vec3(halo, halo, halo), bounds.max),
                )
                sub_vol = source.crop(padded)
                apply_material_shader(
                    RegionTile(core, sub_vol, bounds),
                    combined,
                    seed=2026,
                    ground_height=0,
                    ratio_thresholds=thresholds,
                )
                merged.update(_snapshot_cells(sub_vol, core))
            assert merged == expected

    # (b) ratio_thresholds=None 単一パスストリーミング時: 異なるタイル分割間でビット完全一致
    def _run_streaming(
        step_x: int, step_y: int, step_z: int, *, reverse: bool = False
    ) -> dict[Vec3, tuple[BlockState | None, CellAttributes, str | None]]:
        source = _build_complex_scene()
        merged: dict[Vec3, tuple[BlockState | None, CellAttributes, str | None]] = {}
        for core in _iter_tiles_3d(bounds, step_x, step_y, step_z, reverse=reverse):
            padded = AABB(
                Vec3.max(core.min - Vec3(halo, halo, halo), bounds.min),
                Vec3.min(core.max + Vec3(halo, halo, halo), bounds.max),
            )
            sub_vol = source.crop(padded)
            apply_material_shader(
                RegionTile(core, sub_vol, bounds),
                combined,
                seed=2026,
                ground_height=0,
            )
            merged.update(_snapshot_cells(sub_vol, core))
        return merged

    stream_a = _run_streaming(6, 5, 5, reverse=False)
    stream_b = _run_streaming(9, 12, 7, reverse=True)
    assert stream_a == stream_b


def test_weather_tiled_with_required_halo_matches_monolithic_bit_exact() -> None:
    config = {
        "age": 0.75,
        "noise_wavelength": 8.0,
        "moss": {
            "amount": 0.65,
            "water_proximity": {"weight": 0.80, "radius": 5},
            "ground_proximity": {"weight": 0.55, "height": 4},
            "north_facing": 0.35,
        },
        "cracks": {"amount": 0.45, "exposure": 0.40},
        "oxidation": {
            "amount": 0.65,
            "allow_unwaxed": False,
            "water_weight": 0.50,
            "water_radius": 5,
            "top_exposure": 0.30,
        },
        "missing_blocks": 0.12,
        "vegetation": 0.45,
        "vine_max_length": 4,
    }
    halo = required_halo(config)
    assert halo == 5

    mono = _build_complex_scene()
    bounds = mono.region
    apply_weather(
        RegionTile(bounds, mono, bounds),
        seed=555,
        config=config,
        ground_height=0,
        randomness=0.4,
    )
    expected = _snapshot_cells(mono, bounds)

    for step_x, step_y, step_z in ((5, 4, 5), (8, 6, 7), (10, 12, 14)):
        for reverse in (False, True):
            source = _build_complex_scene()
            merged: dict[Vec3, tuple[BlockState | None, CellAttributes, str | None]] = {}
            for core in _iter_tiles_3d(bounds, step_x, step_y, step_z, reverse=reverse):
                padded = AABB(
                    Vec3.max(core.min - Vec3(halo, halo, halo), bounds.min),
                    Vec3.min(core.max + Vec3(halo, halo, halo), bounds.max),
                )
                sub_vol = source.crop(padded)
                apply_weather(
                    RegionTile(core, sub_vol, bounds),
                    seed=555,
                    config=config,
                    ground_height=0,
                    randomness=0.4,
                )
                merged.update(_snapshot_cells(sub_vol, core))
            assert merged == expected


# ---------------------------------------------------------------------------
# 8. 建築プリセット JSON の整合検証
# ---------------------------------------------------------------------------


def test_building_presets_load_and_validate() -> None:
    names = list_building_presets()
    expected = {
        "ancient_castle_weathering",
        "copper_roof",
        "japanese_plaster_cedar",
        "medieval_stone",
        "timber_cottage",
    }
    assert expected.issubset(set(names))

    for name in names:
        shader, weather_cfg = load_building_shader_preset(name)
        assert 6.0 <= shader.wavelength <= 14.0
        assert shader_required_halo(shader) >= 0
        assert required_halo(weather_cfg) >= 0
        for rule in shader.rules:
            for layer_group in (rule.base_layers, rule.damp_layers, rule.top_layers):
                for bid, _ in layer_group:
                    assert not is_block_excluded(bid), f"{name}: 除外ブロックが含まれています: {bid}"
            if rule.copper_oxidation is not None:
                assert rule.copper_oxidation.waxed is True


# ---------------------------------------------------------------------------
# 9. 環境勾配（接地湿気・水際隣接・上面露出）および保護/メモリ予算の検証
# ---------------------------------------------------------------------------


def test_material_shader_environmental_gradients_affect_distribution() -> None:
    shader, _ = load_building_shader_preset("medieval_stone")
    bounds = AABB(Vec3(0, 0, 0), Vec3(39, 13, 3))
    vol = RegionVolume(bounds)
    for y in range(14):
        for x in range(40):
            vol.set(Vec3(x, y, 2), BlockState.of("minecraft:stone_bricks"), source_id=f"w.{x}.{y}")
    # 左半分（x < 20）の下部に水路を配置
    for x in range(20):
        vol.set(Vec3(x, 0, 1), BlockState.of("minecraft:water"), source_id="water")

    apply_material_shader(RegionTile(bounds, vol, bounds), shader, seed=7, ground_height=0)

    mossy_ids = {"minecraft:mossy_cobblestone", "minecraft:mossy_stone_bricks"}
    low_moss = sum(1 for x in range(40) for y in range(0, 2) if vol.get(Vec3(x, y, 2)).id in mossy_ids)  # type: ignore[union-attr]
    high_moss = sum(1 for x in range(40) for y in range(10, 12) if vol.get(Vec3(x, y, 2)).id in mossy_ids)  # type: ignore[union-attr]
    assert low_moss > high_moss, f"接地付近の方が湿気/苔ブロック率が高いべき: low={low_moss}, high={high_moss}"


def test_weather_preserves_reservations_and_enforces_memory_budget() -> None:
    bounds = AABB(Vec3(0, 0, 0), Vec3(4, 2, 2))
    vol = RegionVolume(bounds)
    vol.set(
        Vec3(1, 1, 1),
        BlockState.of("minecraft:stone_bricks"),
        CellAttributes(role="wall", reserved="circulation", owner="door"),
        source_id="circ.1",
    )
    vol.set(
        Vec3(2, 1, 1),
        BlockState.of("minecraft:stone_bricks"),
        CellAttributes(role="wall", reserved="structure", owner="frame"),
        source_id="struct.1",
    )
    vol.set(
        Vec3(3, 1, 1),
        BlockState.of("minecraft:stone_bricks"),
        CellAttributes(role="wall", reserved="structure", owner=None),
        source_id="struct.ownerless",
    )

    with pytest.raises(WorldForgeError, match="max_memory_mb"):
        apply_weather(
            RegionTile(bounds, vol, bounds),
            seed=1,
            config={"age": 1.0, "cracks": {"amount": 1.0}},
            max_memory_mb=0.00001,
        )

    apply_weather(
        RegionTile(bounds, vol, bounds),
        seed=1,
        config={"age": 1.0, "moss": {"amount": 1.0}, "cracks": {"amount": 1.0}, "missing_blocks": 1.0},
        ground_height=0,
    )
    assert vol.get(Vec3(1, 1, 1)) == BlockState.of("minecraft:stone_bricks")
    assert vol.get(Vec3(2, 1, 1)) == BlockState.of("minecraft:cracked_stone_bricks")
    assert vol.source_id_at(Vec3(2, 1, 1)) == "struct.1"
    assert vol.get(Vec3(3, 1, 1)) == BlockState.of("minecraft:stone_bricks")


def test_shader_only_uses_registered_family_states() -> None:
    wall = BlockState.parse("stone_brick_wall[north=low]")
    assert derive_shape_variant_id("stone", "wall") is None
    assert not is_shape_and_property_compatible(wall, "stone_wall")
    assert derive_shape_variant_id("stone_bricks", "wall") == wall.id
    assert not is_shape_and_property_compatible(wall.with_property("north", "invalid"), wall.id)
    vol = BlockVolume()
    pos = Vec3(0, 0, 0)
    vol.set(pos, wall)
    rule = MaterialLayerRule(name="wall", target_blocks=(wall.id,), base_layers=(("minecraft:stone", 1.0),))
    apply_material_shader(vol, MaterialShader(name="wall", rules=(rule,)))
    assert vol.get(pos) == wall


def test_vines_require_sturdy_face_and_matching_hanging_direction() -> None:
    vol = RegionVolume(AABB(Vec3(0, 0, 0), Vec3(15, 5, 2)))
    for x in range(16):
        vol.set(Vec3(x, 4, 1), BlockState.parse("oak_slab[type=bottom]"))
    apply_weather(vol, seed=314, config={"age": 1.0, "vegetation": 1.0})
    assert not any(st.id == "minecraft:vine" for _, st in vol)

    stack = BlockVolume()
    stack.set(Vec3(1, 2, 0), BlockState.of("stone"))
    stack.set(Vec3(0, 2, 0), BlockState.parse("vine[east=true]"))
    lower = Vec3(0, 1, 0)
    stack.set(lower, BlockState.parse("vine[west=true]"))
    assert [v.cells for v in detect_vanilla_survival_violations(stack)] == [(lower,)]
    stack.set(lower, BlockState.parse("vine[east=true]"))
    assert not detect_vanilla_survival_violations(stack)
