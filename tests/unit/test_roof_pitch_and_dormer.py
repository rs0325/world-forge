"""Wave 2 / Track 1 (A1): 屋根勾配・反り屋根・コンパクト棟収まり・ドーマー主従高さ・縁取りの単体テスト。"""

from __future__ import annotations

import pytest

from worldforge.ir.compound_roof import (
    CompoundRoofSpec,
    DormerSpec,
    RoofWing,
    _dormer_geometry,
    compile_compound_roof,
    eval_roof_rise,
    resolve_roof_surface_full,
)
from worldforge.ir.roof import compile_gable_roof
from worldforge.ir.schema import (
    NormalizedBuilding,
    NormalizedRoof,
    NormalizedStory,
)
from worldforge.model.block import BlockState
from worldforge.model.errors import WorldForgeError
from worldforge.model.vec import Vec3
from worldforge.storage.volume import BlockVolume, CellAttributes
from worldforge.verify.engine import VerificationEngine


def _build_box_shell(
    width: int,
    depth: int,
    *,
    wall_height: int = 4,
    interior_pillars: tuple[tuple[int, int], ...] = (),
) -> BlockVolume:
    """単一矩形建物の基礎・床・外壁・任意の内部柱を構築する。"""
    vol = BlockVolume()
    foundation = BlockState.parse("minecraft:stone_bricks")
    floor = BlockState.parse("minecraft:oak_planks")
    wall = BlockState.parse("minecraft:oak_planks")
    pillar = BlockState.parse("minecraft:oak_log[axis=y]")

    for x in range(width):
        for z in range(depth):
            is_edge = x in (0, width - 1) or z in (0, depth - 1)
            if is_edge:
                vol.set(
                    Vec3(x, 0, z),
                    foundation,
                    CellAttributes(role="foundation", element="foundation"),
                    source_id="b.foundation",
                )
                for y in range(1, wall_height + 1):
                    vol.set(
                        Vec3(x, y, z),
                        wall,
                        CellAttributes(role="wall", element="wall"),
                        source_id="b.wall",
                    )
            else:
                vol.set(
                    Vec3(x, 0, z),
                    floor,
                    CellAttributes(role="floor", element="floor"),
                    source_id="b.floor",
                )

    for px, pz in interior_pillars:
        vol.set(
            Vec3(px, 0, pz),
            foundation,
            CellAttributes(role="foundation", element="pillar_base"),
            source_id="b.foundation",
        )
        for y in range(1, wall_height + 2):
            vol.set(
                Vec3(px, y, pz),
                pillar,
                CellAttributes(role="pillar", element="interior_pillar"),
                source_id="b.pillar",
            )
    return vol


def _extend_pillars_to_roof(
    vol: BlockVolume,
    interior_pillars: tuple[tuple[int, int], ...],
    *,
    start_y: int = 5,
) -> None:
    bounds = vol.bounds()
    if bounds is None:
        return
    pillar = BlockState.parse("minecraft:oak_log[axis=y]")
    for px, pz in interior_pillars:
        roof_y: int | None = None
        for y in range(start_y, bounds.max.y + 1):
            st = vol.get(Vec3(px, y, pz))
            if st is not None and st.id != "minecraft:air":
                roof_y = y
                break
        if roof_y is None:
            continue
        for y in range(start_y, roof_y):
            vol.set(
                Vec3(px, y, pz),
                pillar,
                CellAttributes(role="pillar", element="interior_pillar"),
                source_id="b.pillar",
            )


def _verify_zero_violations(vol: BlockVolume, *, build_id: str, clearances=()) -> None:
    engine = VerificationEngine()
    clearance_inputs = [(c.owner_id, c.kind, c.bounds) for c in clearances]
    report = engine.verify(
        vol,
        build_id=build_id,
        revision=1,
        ground_y=0,
        clearances=clearance_inputs,
    )
    assert report.violations == (), (
        f"{build_id} で検証違反を検出: "
        + "; ".join(f"{v.code}@{v.bounds}: {v.message}" for v in report.violations)
    )


def _make_gable_building(
    width: int,
    depth: int,
    *,
    axis: str = "x",
    overhang: int = 1,
    pitch: str = "standard",
    profile: str = "linear",
    ridge_style: str = "auto",
    roles: dict[str, str] | None = None,
) -> NormalizedBuilding:
    base_roles = {
        "gable_wall": "minecraft:oak_planks",
        "roof_stairs": "minecraft:spruce_stairs",
        "roof_backing": "minecraft:spruce_stairs",
        "roof_backing_full": "minecraft:spruce_planks",
        "roof_ridge_beam": "minecraft:oak_log",
        "roof_ridge_cap": "minecraft:spruce_slab",
    }
    if roles:
        base_roles.update(roles)
    return NormalizedBuilding(
        id="house",
        source_id="house",
        origin=(0, 0),
        base_y=0,
        size=(width, depth),
        facing="south",
        entry_anchor=Vec3(width // 2, 1, depth - 1),
        roles=dict(base_roles),
        stories=(
            NormalizedStory(
                id="s1",
                source_id="house.s1",
                base_y=0,
                height=4,
                roles=dict(base_roles),
            ),
        ),
        roof=NormalizedRoof(
            source_id="house.roof",
            roof_type="gable",
            axis=axis,
            overhang=overhang,
            backing=True,
            base_y=5,
            roles=base_roles,
            pitch=pitch,
            profile=profile,
            ridge_style=ridge_style,
        ),
    )


# ---------------------------------------------------------------------------
# 1. eval_roof_rise 単体検証
# ---------------------------------------------------------------------------

def test_eval_roof_rise_profiles_and_validation() -> None:
    """standard / steep / shallow / curved の上昇量・種別が単調で、不正値を拒否する。"""
    assert [eval_roof_rise(k, 5, "standard", "linear") for k in range(5)] == [
        (0, "stair"),
        (1, "stair"),
        (2, "stair"),
        (3, "stair"),
        (4, "stair"),
    ]
    assert [eval_roof_rise(k, 4, "steep", "linear") for k in range(4)] == [
        (0, "double_step"),
        (2, "double_step"),
        (4, "double_step"),
        (6, "double_step"),
    ]
    assert [eval_roof_rise(k, 5, "shallow", "linear") for k in range(5)] == [
        (0, "bottom_slab"),
        (0, "top_slab"),
        (1, "bottom_slab"),
        (1, "top_slab"),
        (2, "bottom_slab"),
    ]

    # 和風反り屋根: 軒先スラブ -> 中腹 1:1 -> 棟際急勾配
    curved = [eval_roof_rise(k, 5, "standard", "curved") for k in range(5)]
    assert curved == [
        (0, "bottom_slab"),
        (0, "top_slab"),
        (1, "stair"),
        (2, "stair"),
        (3, "double_step"),
    ]
    # 単調非減少であること
    ys = [y for y, _ in curved]
    assert ys == sorted(ys)

    # Astra 監査: "upturned" 別名は禁止
    with pytest.raises(WorldForgeError):
        eval_roof_rise(0, 4, "standard", "upturned")  # type: ignore[arg-type]
    with pytest.raises(WorldForgeError):
        eval_roof_rise(0, 4, "extreme", "linear")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 2. 寄棟・単一点ピラミッド頂点・ドーマーのコンパクト棟収まり
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(("width", "depth"), [(9, 7), (7, 7)])
def test_hip_and_pyramid_apex_compact_slab_no_log_protrusion(
    width: int, depth: int
) -> None:
    """寄棟・単一点ピラミッド頂点で y+1 へ丸太箱が突出せず、compact_slab で気密収まりする。"""
    wings = (RoofWing(x0=0, z0=0, width=width, depth=depth),)
    vol = _build_box_shell(width, depth, wall_height=4)
    spec = CompoundRoofSpec(
        roof_type="hip",
        wings=wings,
        base_y=5,
        overhang=1,
        ridge_style="auto",
        source_id="hip_compact.roof",
    )
    res = compile_compound_roof(vol, spec)
    _verify_zero_violations(vol, build_id=f"hip_compact_{width}x{depth}")

    assert len(res.ridge_cells) >= 1
    for rpos in res.ridge_cells:
        # y は下付きスラブ、y-1 はフルブロック裏打ち、y+1 は空（丸太突出なし）
        top_st = vol.get(rpos)
        assert top_st == BlockState.parse("minecraft:spruce_slab[type=bottom]")
        back_st = vol.get(rpos + Vec3(0, -1, 0))
        assert back_st == BlockState.parse("minecraft:spruce_planks")
        assert vol.get(rpos + Vec3(0, 1, 0)) is None


def test_dormer_auto_height_subordinate_and_compact_ridge_and_sill() -> None:
    """ドーマー自動配置で dormer_ridge_y < main_ridge_y・コンパクト棟収まり・逆さ階段窓台を満たす。"""
    # 7x7 切妻（主棟高さ main_ridge_y = 5 + 4 = 9）に自動配置ドーマー
    wings = (RoofWing(x0=0, z0=0, width=9, depth=7, axis="x"),)
    vol = _build_box_shell(9, 7, wall_height=4)
    dormer = DormerSpec(
        face="south",
        center_u=4,
        width=3,
        window_height=2,
        front_coord=6,
        overhang=1,
        dormer_id="south_auto",
    )
    spec = CompoundRoofSpec(
        roof_type="dormer",
        wings=wings,
        base_y=5,
        overhang=1,
        axis="x",
        dormers=(dormer,),
        source_id="d_auto.roof",
    )
    res = compile_compound_roof(vol, spec)
    _verify_zero_violations(vol, build_id="dormer_auto_7deep", clearances=res.clearances)

    main_ridge_y = 5 + max(res.envelope_heights.values())
    _, _, _, _, win_y_lo, _, dormer_ridge_y = _dormer_geometry(
        dormer, set(res.wall_footprint_mask), res.envelope_heights, 5
    )
    assert dormer_ridge_y <= main_ridge_y - 1

    # ドーマー棟はコンパクトスラブ収まり（y+1 に突出なし）
    dormer_ridge_cells = [
        p for p in res.ridge_cells if vol.source_id_at(p) == "d_auto.roof.dormer.south_auto.ridge"
    ]
    assert len(dormer_ridge_cells) >= 2
    for rpos in dormer_ridge_cells:
        assert vol.get(rpos) == BlockState.parse("minecraft:spruce_slab[type=bottom]")
        assert vol.get(rpos + Vec3(0, 1, 0)) is None

    # 正面窓下に dormer_trim 逆さ階段の窓台が配置されていること
    sill_pos = Vec3(4, win_y_lo - 1, 7)
    sill_st = vol.get(sill_pos)
    assert sill_st is not None and sill_st.id.endswith("_stairs")
    assert sill_st.get("half") == "top"
    assert vol.source_id_at(sill_pos) == "d_auto.roof.dormer.south_auto.trim"


# ---------------------------------------------------------------------------
# 3. 切妻屋根（roof.py）の steep / shallow / curved 気密・面接触検証
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    ("width", "depth", "axis", "pitch", "profile"),
    [
        (7, 7, "x", "steep", "linear"),
        (8, 6, "x", "steep", "linear"),
        (7, 7, "z", "steep", "linear"),
        (7, 7, "x", "shallow", "linear"),
        (8, 6, "x", "shallow", "linear"),
        (7, 7, "z", "shallow", "linear"),
        (7, 7, "x", "standard", "curved"),
        (8, 6, "x", "standard", "curved"),
        (7, 7, "z", "standard", "curved"),
    ],
)
def test_gable_roof_pitch_and_curved_zero_violations(
    width: int, depth: int, axis: str, pitch: str, profile: str
) -> None:
    """steep / shallow / curved 切妻屋根（奇数・偶数幅・x/z 軸）がすべて検証エラー 0 件。"""
    vol = _build_box_shell(width, depth, wall_height=4)
    building = _make_gable_building(
        width, depth, axis=axis, overhang=1, pitch=pitch, profile=profile
    )
    compile_gable_roof(vol, building)
    _verify_zero_violations(
        vol, build_id=f"gable_{pitch}_{profile}_{width}x{depth}_{axis}"
    )


def test_gable_roof_compact_slab_option() -> None:
    """切妻屋根に ridge_style='compact_slab' を指定すると丸太棟木を使わずスラブ収まりになる。"""
    vol = _build_box_shell(7, 7, wall_height=4)
    building = _make_gable_building(7, 7, axis="x", ridge_style="compact_slab")
    compile_gable_roof(vol, building)
    _verify_zero_violations(vol, build_id="gable_compact_slab")
    assert vol.get(Vec3(3, 8, 3)) == BlockState.parse("minecraft:spruce_planks")
    assert vol.get(Vec3(3, 9, 3)) == BlockState.parse("minecraft:spruce_slab[type=bottom]")


# ---------------------------------------------------------------------------
# 4. 複合屋根（compound_roof.py）の steep / shallow / curved 気密・面接触検証
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    ("roof_type", "pitch", "profile"),
    [
        ("hip", "steep", "linear"),
        ("hip", "shallow", "linear"),
        ("hip", "standard", "curved"),
        ("gable_multi", "steep", "linear"),
        ("gable_multi", "shallow", "linear"),
        ("gable_multi", "standard", "curved"),
        ("irimoya", "steep", "linear"),
        ("irimoya", "shallow", "linear"),
        ("irimoya", "standard", "curved"),
    ],
)
def test_compound_roof_pitch_and_curved_zero_violations(
    roof_type: str, pitch: str, profile: str
) -> None:
    """hip / gable_multi / irimoya の steep / shallow / curved すべてで検証エラー 0 件。"""
    if roof_type == "gable_multi":
        wings = (
            RoofWing(x0=0, z0=0, width=9, depth=7, axis="x"),
            RoofWing(x0=0, z0=7, width=5, depth=5, axis="z"),
        )
        vol = BlockVolume()
        # L 字シェルを構築
        from tests.unit.test_compound_roof_solver import _build_multi_wing_shell

        pillars = ((3, 3), (5, 3))
        vol, _ = _build_multi_wing_shell(wings, wall_height=4, interior_pillars=pillars)
    else:
        wings = (RoofWing(x0=0, z0=0, width=9, depth=7, axis="x"),)
        pillars = ((4, 3),)
        vol = _build_box_shell(9, 7, wall_height=4, interior_pillars=pillars)

    spec = CompoundRoofSpec(
        roof_type=roof_type,  # type: ignore[arg-type]
        wings=wings,
        base_y=5,
        overhang=1,
        axis="x",
        irimoya_hip_height=2 if roof_type == "irimoya" else None,
        pitch=pitch,  # type: ignore[arg-type]
        profile=profile,  # type: ignore[arg-type]
        source_id=f"cmp_{roof_type}_{pitch}_{profile}.roof",
    )
    compile_compound_roof(vol, spec)
    _extend_pillars_to_roof(vol, pillars, start_y=5)
    _verify_zero_violations(vol, build_id=f"cmp_{roof_type}_{pitch}_{profile}")


# ---------------------------------------------------------------------------
# 5. roof_trim_stairs / bargeboard 対比縁取りの動作検証
# ---------------------------------------------------------------------------

def test_roof_trim_stairs_applies_only_to_eave_and_gable_overhang() -> None:
    """roof_trim_stairs 指定時は妻端オーバーハング列と軒先最外周列のみ対比ロールで縁取る。"""
    # 切妻 (roof.py)
    vol_g = _build_box_shell(7, 7, wall_height=4)
    building = _make_gable_building(
        7,
        7,
        axis="x",
        overhang=1,
        roles={"roof_trim_stairs": "minecraft:dark_oak_stairs"},
    )
    compile_gable_roof(vol_g, building)
    _verify_zero_violations(vol_g, build_id="gable_trim_stairs")

    # 軒先最外周 (z=-1, y=5) と妻端オーバーハング (x=-1, z=1, y=7) は dark_oak_stairs
    assert vol_g.get(Vec3(3, 5, -1)).id == "minecraft:dark_oak_stairs"
    assert vol_g.get(Vec3(-1, 7, 1)).id == "minecraft:dark_oak_stairs"
    # 屋根内部の斜面 (x=3, z=1, y=7) は spruce_stairs のまま
    assert vol_g.get(Vec3(3, 7, 1)).id == "minecraft:spruce_stairs"

    # 複合屋根 (compound_roof.py)
    vol_c = _build_box_shell(7, 7, wall_height=4)
    spec = CompoundRoofSpec(
        roof_type="hip",
        wings=(RoofWing(x0=0, z0=0, width=7, depth=7),),
        base_y=5,
        overhang=1,
        roles={
            "roof_stairs": "minecraft:spruce_stairs",
            "roof_trim_stairs": "minecraft:dark_oak_stairs",
        },
        source_id="hip_trim.roof",
    )
    compile_compound_roof(vol_c, spec)
    _verify_zero_violations(vol_c, build_id="hip_trim_stairs")

    # 軒先最外周 (x=3, z=-1, y=5) は dark_oak_stairs
    assert vol_c.get(Vec3(3, 5, -1)).id == "minecraft:dark_oak_stairs"
    # 内側斜面 (x=3, z=1, y=7) は spruce_stairs のまま
    assert vol_c.get(Vec3(3, 7, 1)).id == "minecraft:spruce_stairs"


def test_double_step_uses_roof_surface_full_instead_of_backing_planks() -> None:
    """急勾配・反り屋根の double_step 下段は roof_backing_full ではなく屋根表面同素材フルブロックを使う。"""
    fallback = BlockState.of("minecraft:dark_oak_planks")
    assert resolve_roof_surface_full({"roof_stairs": "minecraft:deepslate_tile_stairs"}, fallback) == BlockState.of(
        "minecraft:deepslate_tiles"
    )
    assert resolve_roof_surface_full({"roof_stairs": "minecraft:spruce_stairs"}, fallback) == BlockState.of(
        "minecraft:spruce_planks"
    )
    assert resolve_roof_surface_full({"roof_stairs": "minecraft:waxed_cut_copper_stairs"}, fallback) == BlockState.of(
        "minecraft:waxed_cut_copper"
    )
    assert resolve_roof_surface_full(
        {"roof_stairs": "minecraft:deepslate_tile_stairs", "roof_surface_full": "minecraft:polished_deepslate"},
        fallback,
    ) == BlockState.of("minecraft:polished_deepslate")

    # 切妻急勾配（deepslate_tile_stairs × dark_oak_planks 裏打ち）で外面に dark_oak_planks が出ないこと
    vol_g = _build_box_shell(7, 7, wall_height=4)
    building = _make_gable_building(
        7,
        7,
        axis="x",
        overhang=1,
        pitch="steep",
        roles={
            "roof_stairs": "minecraft:deepslate_tile_stairs",
            "roof_backing": "minecraft:dark_oak_stairs",
            "roof_backing_full": "minecraft:dark_oak_planks",
            "roof_ridge_cap": "minecraft:deepslate_tile_slab",
        },
    )
    compile_gable_roof(vol_g, building)
    gable_cells = [
        st.id for pos, st in vol_g if vol_g.source_id_at(pos) == "house.roof.gable"
    ]
    assert "minecraft:deepslate_tiles" in gable_cells
    assert "minecraft:dark_oak_planks" not in gable_cells

    # 複合入母屋反り屋根（deepslate_tile_stairs × dark_oak_planks 裏打ち）で外面に dark_oak_planks が出ないこと
    vol_c = _build_box_shell(11, 9, wall_height=4, interior_pillars=((5, 4),))
    spec = CompoundRoofSpec(
        roof_type="irimoya",
        wings=(RoofWing(x0=0, z0=0, width=11, depth=9, axis="x"),),
        base_y=5,
        overhang=1,
        axis="x",
        irimoya_hip_height=2,
        profile="curved",
        roles={
            "roof_stairs": "minecraft:deepslate_tile_stairs",
            "roof_backing": "minecraft:dark_oak_stairs",
            "roof_backing_full": "minecraft:dark_oak_planks",
            "roof_ridge_beam": "minecraft:deepslate_bricks",
            "roof_ridge_cap": "minecraft:deepslate_tile_slab",
        },
        source_id="jp.roof",
    )
    compile_compound_roof(vol_c, spec)
    slope_cells = [
        st.id
        for pos, st in vol_c
        if vol_c.source_id_at(pos) in ("jp.roof.slope", "jp.roof.hip")
    ]
    assert "minecraft:deepslate_tiles" in slope_cells
    assert "minecraft:dark_oak_planks" not in slope_cells
