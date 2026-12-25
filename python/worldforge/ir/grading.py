"""WF-31: 敷地造成ソルバ（切盛土・石垣擁壁・高床基礎・法面植生）。

傾斜地・河川沿い・大型地形（WF-21）および単体/多翼建築（WF-22）を自然に融合させるため、
既存の地形 ``Volume`` または 2D 標高マップと建物フットプリントから以下の 3 方式で敷地造成を行う:

- ``cut_and_fill``: 造成パッド周囲を最大勾配 1:1 で既存地形へ滑らかにすり付け、
  表層（草・土・砂利・ハーフ段差補間）と法面植生（草・シダ・持続低木葉 ``persistent=true``）を再配置。
- ``retaining_wall``: 高低差が大きい側（``>= 2`` マス）へ石積み擁壁を構築。
  自然地盤への 1〜2 マス根入れ、笠木、控え壁、水抜き風ディテール、裏込め充填、裾野すり付けを実施。
- ``stilts``: 急斜面や水際で自然地形を極力削らず、束石・束柱を水面・空気を貫通して
  自然固体地盤まで伸ばし、水平貫梁・方杖で床下を連結支持（Dijkstra 片持ち上限内）。
"""

from __future__ import annotations

from collections import deque
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from worldforge.blockdata.physical import get_default_physical_shape_registry, physical_shape_for_state
from worldforge.contracts.types import FACE_INDEX, BlockPhysicalShape
from worldforge.ir.compound_roof import RoofWing, wing_footprint
from worldforge.ir.normalizer import building_wings
from worldforge.ir.schema import CompileResult, NormalizedBuilding
from worldforge.model.block import BlockState
from worldforge.model.errors import WorldForgeError
from worldforge.model.vec import AABB, Vec3
from worldforge.storage.volume import BlockVolume, Volume

GradingStrategy = Literal["auto", "cut_and_fill", "retaining_wall", "stilts"]
ResolvedGradingStrategy = Literal["cut_and_fill", "retaining_wall", "stilts"]

VALID_GRADING_STRATEGIES: tuple[GradingStrategy, ...] = (
    "auto",
    "cut_and_fill",
    "retaining_wall",
    "stilts",
)

SOURCE_ID_CUT_FILL = "site.grading.cut_fill"
SOURCE_ID_RETAINING_WALL = "site.grading.retaining_wall"
SOURCE_ID_STILTS = "site.grading.stilts"
SOURCE_ID_VEGETATION = "site.grading.vegetation"

_AIR = BlockState.parse("minecraft:air")
_WATER = BlockState.parse("minecraft:water")
_BEDROCK = BlockState.parse("minecraft:bedrock")
_STONE = BlockState.parse("minecraft:stone")
_DIRT = BlockState.parse("minecraft:dirt")
_COARSE_DIRT = BlockState.parse("minecraft:coarse_dirt")
_GRASS_BLOCK = BlockState.parse("minecraft:grass_block")
_GRAVEL = BlockState.parse("minecraft:gravel")
_COBBLESTONE = BlockState.parse("minecraft:cobblestone")
_MOSSY_COBBLESTONE = BlockState.parse("minecraft:mossy_cobblestone")
_STONE_BRICKS = BlockState.parse("minecraft:stone_bricks")
_MOSSY_STONE_BRICKS = BlockState.parse("minecraft:mossy_stone_bricks")
_CHISELED_STONE_BRICKS = BlockState.parse("minecraft:chiseled_stone_bricks")
_STONE_BRICK_SLAB_BOTTOM = BlockState.parse("minecraft:stone_brick_slab[type=bottom]")
_COBBLESTONE_SLAB_BOTTOM = BlockState.parse("minecraft:cobblestone_slab[type=bottom]")
_OAK_LOG_Y = BlockState.parse("minecraft:oak_log[axis=y]")
_OAK_LOG_X = BlockState.parse("minecraft:oak_log[axis=x]")
_OAK_LOG_Z = BlockState.parse("minecraft:oak_log[axis=z]")
_SPRUCE_PLANKS = BlockState.parse("minecraft:spruce_planks")
_SHORT_GRASS = BlockState.parse("minecraft:short_grass")
_FERN = BlockState.parse("minecraft:fern")
_OAK_LEAVES_PERSISTENT = BlockState.parse("minecraft:oak_leaves[persistent=true]")

_AIR_NAMES = frozenset({"air", "cave_air", "void_air"})
_WATER_NAMES = frozenset({"water", "bubble_column"})
_FLUID_NAMES = frozenset({"water", "lava", "bubble_column"})
_NON_GROUND_OVERLAY_NAMES = frozenset({
    "short_grass",
    "tall_grass",
    "fern",
    "large_fern",
    "dead_bush",
    "dandelion",
    "poppy",
    "blue_orchid",
    "allium",
    "azure_bluet",
    "oxeye_daisy",
    "cornflower",
    "lily_of_the_valley",
    "snow",
    "vine",
})

_CARDINAL_4: tuple[tuple[int, int], ...] = ((0, -1), (0, 1), (-1, 0), (1, 0))
_NEIGHBORS_8: tuple[tuple[int, int], ...] = (
    (0, -1),
    (0, 1),
    (-1, 0),
    (1, 0),
    (-1, -1),
    (1, -1),
    (-1, 1),
    (1, 1),
)


def _block_name(state: BlockState | None) -> str:
    if state is None:
        return "air"
    return state.id.partition(":")[2]


def is_solid_ground_block(
    state: BlockState | None,
    *,
    physical_shapes: Mapping[str, BlockPhysicalShape] | None = None,
) -> bool:
    """自然地盤・支持固体として扱えるブロックか ``PhysicalShape.sturdy_faces`` ベースで判定する。"""
    if state is None:
        return False
    name = _block_name(state)
    if name in _AIR_NAMES or name in _FLUID_NAMES or name in _NON_GROUND_OVERLAY_NAMES:
        return False
    if name.endswith("_leaves") or name.endswith("_log") or name.endswith("_wood"):
        return False
    shapes = (
        physical_shapes
        if physical_shapes is not None
        else get_default_physical_shape_registry()
    )
    phys = physical_shape_for_state(state, runtime_shapes=shapes)
    return bool(phys.sturdy_faces[FACE_INDEX["up"]])


def is_structural_solid_block(
    state: BlockState | None,
    *,
    physical_shapes: Mapping[str, BlockPhysicalShape] | None = None,
) -> bool:
    """上面堅固な構造支持ブロックか ``PhysicalShape.sturdy_faces`` ベースで判定する。

    空気・液体・草花・松明・下付きハーフブロック・カーペット等の非堅固ブロックを除外する。
    """
    if state is None:
        return False
    name = _block_name(state)
    if name in _AIR_NAMES or name in _FLUID_NAMES or name in _NON_GROUND_OVERLAY_NAMES:
        return False
    shapes = (
        physical_shapes
        if physical_shapes is not None
        else get_default_physical_shape_registry()
    )
    phys = physical_shape_for_state(state, runtime_shapes=shapes)
    return bool(phys.sturdy_faces[FACE_INDEX["up"]])


def _compute_actual_water_mask(
    volume: Volume,
    *,
    graded_h: np.ndarray,
    origin_x: int,
    origin_z: int,
) -> np.ndarray:
    """造成後 ``Volume`` の実水セル（``water`` / ``bubble_column`` のみ、溶岩除外）から水面マスクを構築する。"""
    sz, sx = graded_h.shape
    mask = np.zeros((sz, sx), dtype=bool)
    for pos, state in volume:
        lx = pos.x - origin_x
        lz = pos.z - origin_z
        if not (0 <= lx < sx and 0 <= lz < sz):
            continue
        if _block_name(state) in _WATER_NAMES and pos.y > int(graded_h[lz, lx]):
            mask[lz, lx] = True
    return mask


def serialize_grading_context(
    grading_result: GradingResult,
    natural_heightmap: np.ndarray | SurfaceHeightmap,
    *,
    max_natural_step: int = 2,
) -> dict[str, Any]:
    """Stage 0 造成ゲート検証コンテキストを JSON シリアライズ可能な辞書へ変換する。"""
    nat_h = (
        natural_heightmap.heights
        if isinstance(natural_heightmap, SurfaceHeightmap)
        else np.asarray(natural_heightmap, dtype=np.int32)
    )
    vol_cells = [
        [
            pos.x,
            pos.y,
            pos.z,
            state.to_string(),
            grading_result.volume.source_id_at(pos),
        ]
        for pos, state in grading_result.volume
        if _block_name(state) not in _AIR_NAMES
    ]
    return {
        "origin": [grading_result.origin_x, grading_result.min_y, grading_result.origin_z],
        "naturalHeightmap": nat_h.astype(int).tolist(),
        "gradedHeightmap": grading_result.heightmap.astype(int).tolist(),
        "waterMask": grading_result.water_mask.astype(bool).tolist(),
        "strategy": grading_result.strategy,
        "padY": int(grading_result.pad_y),
        "footprintCells": [[x, z] for x, z in sorted(grading_result.footprint_cells)],
        "padCells": [[x, z] for x, z in sorted(grading_result.pad_cells)],
        "foundationContactCells": [
            p.to_list()
            for p in sorted(grading_result.foundation_contact_cells, key=lambda p: (p.y, p.z, p.x))
        ],
        "retainingWallCells": [
            p.to_list()
            for p in sorted(grading_result.retaining_wall_cells, key=lambda p: (p.y, p.z, p.x))
        ],
        "stiltCells": [
            p.to_list()
            for p in sorted(grading_result.stilt_cells, key=lambda p: (p.y, p.z, p.x))
        ],
        "vegetationCells": [
            p.to_list()
            for p in sorted(grading_result.vegetation_cells, key=lambda p: (p.y, p.z, p.x))
        ],
        "modifiedBounds": (
            [
                grading_result.modified_bounds.min.to_list(),
                grading_result.modified_bounds.max.to_list(),
            ]
            if grading_result.modified_bounds is not None
            else None
        ),
        "sourceIds": sorted(grading_result.source_ids),
        "cutVolume": int(grading_result.cut_volume),
        "fillVolume": int(grading_result.fill_volume),
        "buildingOffsetY": int(grading_result.building_offset_y),
        "volumeCells": vol_cells,
        "maxNaturalStep": int(max_natural_step),
    }


def deserialize_grading_context(
    raw: Mapping[str, Any],
) -> tuple[GradingResult, np.ndarray, int]:
    """保存済み ``gradingContext`` 辞書から ``(GradingResult, natural_heightmap, max_natural_step)`` を復元する。"""
    ox, min_y, oz = (int(v) for v in raw["origin"])
    nat_h = np.asarray(raw["naturalHeightmap"], dtype=np.int32)
    graded_h = np.asarray(raw["gradedHeightmap"], dtype=np.int32)
    wmask = np.asarray(raw["waterMask"], dtype=bool)
    vol = BlockVolume()
    for entry in raw.get("volumeCells", ()):
        x, y, z, state_str, sid = entry
        vol.set(Vec3(int(x), int(y), int(z)), BlockState.parse(str(state_str)), source_id=sid)

    mod_raw = raw.get("modifiedBounds")
    mod_bounds = (
        AABB(Vec3.from_seq(mod_raw[0]), Vec3.from_seq(mod_raw[1]))
        if mod_raw is not None
        else None
    )
    result = GradingResult(
        volume=vol,
        heightmap=graded_h,
        origin_x=ox,
        origin_z=oz,
        min_y=min_y,
        water_mask=wmask,
        strategy=raw["strategy"],
        pad_y=int(raw["padY"]),
        footprint_cells=frozenset((int(x), int(z)) for x, z in raw.get("footprintCells", ())),
        pad_cells=frozenset((int(x), int(z)) for x, z in raw.get("padCells", ())),
        foundation_contact_cells=frozenset(
            Vec3.from_seq(p) for p in raw.get("foundationContactCells", ())
        ),
        retaining_wall_cells=frozenset(
            Vec3.from_seq(p) for p in raw.get("retainingWallCells", ())
        ),
        stilt_cells=frozenset(Vec3.from_seq(p) for p in raw.get("stiltCells", ())),
        vegetation_cells=frozenset(Vec3.from_seq(p) for p in raw.get("vegetationCells", ())),
        modified_bounds=mod_bounds,
        source_ids=frozenset(str(s) for s in raw.get("sourceIds", ())),
        cut_volume=int(raw.get("cutVolume", 0)),
        fill_volume=int(raw.get("fillVolume", 0)),
        building_offset_y=int(raw.get("buildingOffsetY", 0)),
    )
    return result, nat_h, int(raw.get("maxNaturalStep", 2))


def _hash3(seed: int, x: int, y: int, z: int) -> int:
    """座標 (x, y, z) と seed から決定論的 64bit ハッシュを生成する。"""
    h = (int(seed) + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    h = ((h ^ (x * 0xBF58476D1CE4E5B9)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    h = ((h ^ (y * 0x9E3779B97F4A7C15)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    h = ((h ^ (z * 0x94D049BB133111EB)) * 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    return (h ^ (h >> 31)) & 0xFFFFFFFFFFFFFFFF


@dataclass(frozen=True, slots=True)
class SurfaceHeightmap:
    """既存 Volume から抽出した 2D 自然地盤標高マップと水域情報。"""

    origin_x: int
    origin_z: int
    min_y: int
    max_y: int
    heights: np.ndarray  # shape=(sz, sx), dtype=int32
    water_mask: np.ndarray  # shape=(sz, sx), dtype=bool
    water_level: np.ndarray  # shape=(sz, sx), dtype=int32

    @property
    def size_z(self) -> int:
        return int(self.heights.shape[0])

    @property
    def size_x(self) -> int:
        return int(self.heights.shape[1])

    def contains_xz(self, x: int, z: int) -> bool:
        return (
            self.origin_x <= x < self.origin_x + self.size_x
            and self.origin_z <= z < self.origin_z + self.size_z
        )

    def height_at(self, x: int, z: int) -> int:
        if not self.contains_xz(x, z):
            raise WorldForgeError(f"座標 ({x}, {z}) は標高マップ範囲外です")
        return int(self.heights[z - self.origin_z, x - self.origin_x])

    def is_water_at(self, x: int, z: int) -> bool:
        if not self.contains_xz(x, z):
            return False
        return bool(self.water_mask[z - self.origin_z, x - self.origin_x])

    def water_level_at(self, x: int, z: int) -> int:
        if not self.contains_xz(x, z):
            return self.min_y - 1
        return int(self.water_level[z - self.origin_z, x - self.origin_x])


@dataclass(frozen=True, slots=True)
class GradingResult:
    """敷地造成ソルバの実行結果。WF-32 / WF-33 および Stage 0 造成検証の共通出力契約。"""

    volume: BlockVolume
    heightmap: np.ndarray  # shape=(sz, sx), dtype=int32
    origin_x: int
    origin_z: int
    min_y: int
    water_mask: np.ndarray  # shape=(sz, sx), dtype=bool
    strategy: ResolvedGradingStrategy
    pad_y: int
    footprint_cells: frozenset[tuple[int, int]]
    pad_cells: frozenset[tuple[int, int]]
    foundation_contact_cells: frozenset[Vec3]
    retaining_wall_cells: frozenset[Vec3]
    stilt_cells: frozenset[Vec3]
    vegetation_cells: frozenset[Vec3]
    modified_bounds: AABB | None
    source_ids: frozenset[str]
    cut_volume: int = 0
    fill_volume: int = 0
    building_offset_y: int = 0

    @property
    def building_base_y(self) -> int:
        """建物基礎（base_y）を配置すべきワールド Y 座標（pad_y + 1）。"""
        return self.pad_y + 1

    def height_at(self, x: int, z: int) -> int:
        return int(self.heightmap[z - self.origin_z, x - self.origin_x])


def extract_surface_heightmap(
    volume: Volume,
    bounds: AABB | None = None,
) -> SurfaceHeightmap:
    """既存 ``Volume`` から各 (x, z) 列の自然地盤固体最高 Y および水域マスクを抽出する。

    水中の列では水底（河床）の固体最高 Y を ``heights`` に格納し、水面最高 Y を
    ``water_level``、``water_mask[z, x] = True`` として分離保持する。
    """
    resolved_bounds = bounds if bounds is not None else volume.bounds()
    if resolved_bounds is None:
        raise WorldForgeError("空の Volume からは標高マップを抽出できません（bounds を明示してください）")

    ox = resolved_bounds.min.x
    oz = resolved_bounds.min.z
    min_y = resolved_bounds.min.y
    max_y = resolved_bounds.max.y
    sx = resolved_bounds.size.x
    sz = resolved_bounds.size.z

    sentinel = min_y - 1
    heights = np.full((sz, sx), sentinel, dtype=np.int32)
    water_top = np.full((sz, sx), sentinel, dtype=np.int32)

    for pos, state in volume:
        if not resolved_bounds.contains(pos):
            continue
        lx = pos.x - ox
        lz = pos.z - oz
        name = _block_name(state)
        if name in _WATER_NAMES:
            if pos.y > water_top[lz, lx]:
                water_top[lz, lx] = pos.y
        elif is_solid_ground_block(state):
            if pos.y > heights[lz, lx]:
                heights[lz, lx] = pos.y

    water_mask = water_top > heights
    return SurfaceHeightmap(
        origin_x=ox,
        origin_z=oz,
        min_y=min_y,
        max_y=max_y,
        heights=heights,
        water_mask=water_mask,
        water_level=np.where(water_mask, water_top, sentinel).astype(np.int32),
    )


def resolve_footprint_mask(
    footprint: (
        AABB
        | NormalizedBuilding
        | tuple[int, int, int, int]
        | Sequence[RoofWing | Mapping[str, Any]]
        | Collection[tuple[int, int]]
    ),
) -> frozenset[tuple[int, int]]:
    """単一矩形・多翼 ``wings``・``NormalizedBuilding``・座標集合を 2D フットプリント集合へ正規化する。"""
    if isinstance(footprint, NormalizedBuilding):
        return wing_footprint(building_wings(footprint))
    if isinstance(footprint, AABB):
        return frozenset(
            (x, z)
            for z in range(footprint.min.z, footprint.max.z + 1)
            for x in range(footprint.min.x, footprint.max.x + 1)
        )
    if (
        isinstance(footprint, tuple)
        and len(footprint) == 4
        and all(isinstance(v, (int, np.integer)) for v in footprint)
    ):
        x0, z0, w, d = (int(v) for v in footprint)
        if w <= 0 or d <= 0:
            raise WorldForgeError(f"フットプリントの幅・奥行は正である必要があります: {(w, d)}")
        return frozenset(
            (x, z) for z in range(z0, z0 + d) for x in range(x0, x0 + w)
        )

    if isinstance(footprint, Mapping):
        x0 = int(footprint["x0"])
        z0 = int(footprint["z0"])
        w = int(footprint["width"])
        d = int(footprint["depth"])
        return resolve_footprint_mask((x0, z0, w, d))

    items = list(footprint)
    if not items:
        raise WorldForgeError("建物フットプリントは空にできません")

    first = items[0]
    if isinstance(first, RoofWing):
        return wing_footprint(items)  # type: ignore[arg-type]
    if isinstance(first, Mapping):
        wings = [
            RoofWing(
                x0=int(w["x0"]),
                z0=int(w["z0"]),
                width=int(w["width"]),
                depth=int(w["depth"]),
                axis=w.get("axis"),
                overhang=w.get("overhang"),
                wing_id=str(w.get("id", "")),
            )
            for w in items  # type: ignore[union-attr]
        ]
        return wing_footprint(wings)

    cells: set[tuple[int, int]] = set()
    for pt in items:
        if not isinstance(pt, (tuple, list)) or len(pt) != 2:
            raise WorldForgeError(f"フットプリント要素の形式が不正です: {pt!r}")
        cells.add((int(pt[0]), int(pt[1])))
    return frozenset(cells)


def _dilate_mask(
    cells: Collection[tuple[int, int]],
    margin: int,
    *,
    min_x: int,
    max_x: int,
    min_z: int,
    max_z: int,
) -> frozenset[tuple[int, int]]:
    """2D セル集合をチェビシェフ距離 ``margin`` で膨張し、領域内へクリップする。"""
    if margin <= 0:
        return frozenset(
            (x, z) for x, z in cells if min_x <= x <= max_x and min_z <= z <= max_z
        )
    out: set[tuple[int, int]] = set()
    for x, z in cells:
        for dz in range(-margin, margin + 1):
            nz = z + dz
            if nz < min_z or nz > max_z:
                continue
            for dx in range(-margin, margin + 1):
                nx = x + dx
                if min_x <= nx <= max_x:
                    out.add((nx, nz))
    return frozenset(out)


def _compute_distance_from_pad(
    pad_cells: Collection[tuple[int, int]],
    sz: int,
    sx: int,
    origin_x: int,
    origin_z: int,
) -> np.ndarray:
    """パッド集合からの 4 近傍マンハッタン距離場を BFS で O(sz*sx) 算出する。"""
    dist = np.full((sz, sx), -1, dtype=np.int32)
    queue: deque[tuple[int, int]] = deque()
    for x, z in sorted(pad_cells):
        lx = x - origin_x
        lz = z - origin_z
        if 0 <= lx < sx and 0 <= lz < sz and dist[lz, lx] == -1:
            dist[lz, lx] = 0
            queue.append((lx, lz))
    while queue:
        cx, cz = queue.popleft()
        nd = dist[cz, cx] + 1
        for dx, dz in _CARDINAL_4:
            nx, nz = cx + dx, cz + dz
            if 0 <= nx < sx and 0 <= nz < sz and dist[nz, nx] == -1:
                dist[nz, nx] = nd
                queue.append((nx, nz))
    return dist


def select_grading_strategy(
    natural_heightmap: np.ndarray | SurfaceHeightmap,
    footprint: (
        AABB
        | NormalizedBuilding
        | tuple[int, int, int, int]
        | Sequence[RoofWing | Mapping[str, Any]]
        | Collection[tuple[int, int]]
    ),
    *,
    target_y: int | None = None,
    water_mask: np.ndarray | None = None,
    water_level: np.ndarray | int | None = None,
    origin_x: int = 0,
    origin_z: int = 0,
) -> tuple[ResolvedGradingStrategy, int]:
    """地形高低差・水域有無・切盛土バランスから最適な造成方式とパッド標高を決定する。"""
    if isinstance(natural_heightmap, SurfaceHeightmap):
        hmap = natural_heightmap.heights
        wmask = natural_heightmap.water_mask if water_mask is None else np.asarray(water_mask, dtype=bool)
        wlevel = natural_heightmap.water_level if water_level is None else water_level
        ox = natural_heightmap.origin_x
        oz = natural_heightmap.origin_z
    else:
        hmap = np.asarray(natural_heightmap, dtype=np.int32)
        wmask = np.zeros(hmap.shape, dtype=bool) if water_mask is None else np.asarray(water_mask, dtype=bool)
        wlevel = water_level
        ox = origin_x
        oz = origin_z

    if hmap.ndim != 2:
        raise WorldForgeError(f"natural_heightmap は 2D 配列である必要があります: shape={hmap.shape}")
    sz, sx = hmap.shape
    fp_cells = resolve_footprint_mask(footprint)

    fp_heights: list[int] = []
    has_water = False
    max_water_y: int | None = None
    for x, z in fp_cells:
        lx, lz = x - ox, z - oz
        if not (0 <= lx < sx and 0 <= lz < sz):
            raise WorldForgeError(f"フットプリント座標 ({x}, {z}) が地形範囲外です")
        fp_heights.append(int(hmap[lz, lx]))
        if wmask[lz, lx]:
            has_water = True
            if isinstance(wlevel, np.ndarray):
                wy = int(wlevel[lz, lx])
            elif isinstance(wlevel, int):
                wy = wlevel
            else:
                wy = int(hmap[lz, lx]) + 1
            max_water_y = wy if max_water_y is None else max(max_water_y, wy)

    h_min = min(fp_heights)
    h_max = max(fp_heights)
    relief = h_max - h_min

    if has_water:
        auto_y = max(h_max, (max_water_y if max_water_y is not None else h_max) + 1)
        pad_y = auto_y if target_y is None else int(target_y)
        return "stilts", pad_y

    if relief >= 7:
        pad_y = h_max if target_y is None else int(target_y)
        return "stilts", pad_y

    balanced_y = int(round(float(np.median(fp_heights))))
    pad_y = balanced_y if target_y is None else int(target_y)

    max_diff = max(abs(pad_y - h_min), abs(h_max - pad_y))
    if relief >= 3 or max_diff >= 2:
        return "retaining_wall", pad_y

    return "cut_and_fill", pad_y


def _build_volume_from_heightmap(
    heightmap: np.ndarray,
    *,
    origin_x: int,
    origin_z: int,
    min_y: int,
    water_mask: np.ndarray | None = None,
    water_level: np.ndarray | int | None = None,
) -> BlockVolume:
    """2D 標高マップからテスト・単体利用可能な基本地形 BlockVolume を構築する。"""
    sz, sx = heightmap.shape
    vol = BlockVolume()
    wmask = np.zeros((sz, sx), dtype=bool) if water_mask is None else np.asarray(water_mask, dtype=bool)

    for lz in range(sz):
        wz = origin_z + lz
        for lx in range(sx):
            wx = origin_x + lx
            h = int(heightmap[lz, lx])
            if h < min_y:
                continue
            vol.set(Vec3(wx, min_y, wz), _BEDROCK, source_id="terrain.bedrock")
            for y in range(min_y + 1, h):
                blk = _DIRT if y >= h - 2 else _STONE
                vol.set(Vec3(wx, y, wz), blk, source_id="terrain.subsoil")
            is_wet = bool(wmask[lz, lx])
            top_blk = _GRAVEL if is_wet else _GRASS_BLOCK
            vol.set(Vec3(wx, h, wz), top_blk, source_id="terrain.surface")
            if is_wet:
                if isinstance(water_level, np.ndarray):
                    wl = int(water_level[lz, lx])
                elif isinstance(water_level, int):
                    wl = water_level
                else:
                    wl = h + 1
                for y in range(h + 1, wl + 1):
                    vol.set(Vec3(wx, y, wz), _WATER, source_id="terrain.water")
    return vol


def _clone_volume(volume: Volume) -> BlockVolume:
    """既存 Volume の全セル・属性・sourceId を新しい無制限 BlockVolume へ複製する。"""
    out = BlockVolume()
    for pos, state in volume:
        out.set(
            pos,
            state,
            volume.attributes(pos),
            source_id=volume.source_id_at(pos),
        )
    return out


def _ensure_not_protected(pos: Vec3, protected_positions: frozenset[Vec3]) -> None:
    if pos in protected_positions:
        raise WorldForgeError(
            f"造成処理が先行配置済みの保護セル {pos} と干渉したため拒否しました"
        )


def _clear_column_above(
    volume: BlockVolume,
    x: int,
    z: int,
    y_from: int,
    y_to: int,
    *,
    water_y: int,
    source_id: str,
    modified_cells: list[Vec3],
    protected_positions: frozenset[Vec3] = frozenset(),
) -> int:
    """列 (x, z) の y_from..y_to を空気（または水面以下なら水）で撤去し、撤去セル数を返す。"""
    cut_count = 0
    for y in range(y_from, y_to + 1):
        pos = Vec3(x, y, z)
        cur = volume.get(pos)
        if cur is None or _block_name(cur) in _AIR_NAMES:
            if y <= water_y:
                _ensure_not_protected(pos, protected_positions)
                volume.set(pos, _WATER, source_id=source_id)
                modified_cells.append(pos)
            continue
        _ensure_not_protected(pos, protected_positions)
        if y <= water_y and _block_name(cur) != "lava":
            if cur != _WATER:
                volume.set(pos, _WATER, source_id=source_id)
                modified_cells.append(pos)
                cut_count += 1
        else:
            volume.set(pos, _AIR, source_id=source_id)
            modified_cells.append(pos)
            cut_count += 1
    return cut_count


def _fill_column(
    volume: BlockVolume,
    x: int,
    z: int,
    y_from: int,
    y_to: int,
    *,
    is_pad: bool,
    is_wet: bool,
    seed: int,
    source_id: str,
    modified_cells: list[Vec3],
    protected_positions: frozenset[Vec3] = frozenset(),
) -> int:
    """列 (x, z) の y_from..y_to を下層・表層ブロックで隙間なく充填する。"""
    fill_count = 0
    for y in range(y_from, y_to + 1):
        pos = Vec3(x, y, z)
        _ensure_not_protected(pos, protected_positions)
        hval = _hash3(seed, x, y, z) % 100
        if y == y_to:
            if is_wet:
                blk = _GRAVEL
            elif is_pad:
                blk = _COARSE_DIRT if hval < 25 else _GRASS_BLOCK
            else:
                if hval < 70:
                    blk = _GRASS_BLOCK
                elif hval < 90:
                    blk = _COARSE_DIRT
                else:
                    blk = _GRAVEL
        elif y >= y_to - 2:
            blk = _DIRT if hval < 80 else _COARSE_DIRT
        else:
            blk = _STONE if hval < 75 else _COBBLESTONE
        volume.set(pos, blk, source_id=source_id)
        modified_cells.append(pos)
        fill_count += 1
    return fill_count


def _place_slope_vegetation(
    volume: BlockVolume,
    *,
    graded_h: np.ndarray,
    natural_h: np.ndarray,
    water_mask: np.ndarray,
    pad_cells: frozenset[tuple[int, int]],
    retaining_wall_xz: frozenset[tuple[int, int]],
    origin_x: int,
    origin_z: int,
    seed: int,
    building_clearances: Sequence[AABB],
    modified_cells: list[Vec3],
    protected_positions: frozenset[Vec3] = frozenset(),
) -> frozenset[Vec3]:
    """造成法面（パッド外・建物クリアランス非侵入・非水没）へ草・シダ・持続低木葉を配置する。"""
    sz, sx = graded_h.shape
    veg_cells: set[Vec3] = set()

    # パッド外周から 1 マス余裕をとった保護帯（軒や開口に侵入しないよう）
    protected = _dilate_mask(
        pad_cells,
        1,
        min_x=origin_x,
        max_x=origin_x + sx - 1,
        min_z=origin_z,
        max_z=origin_z + sz - 1,
    )

    def _in_clearance(p: Vec3) -> bool:
        return any(box.contains(p) for box in building_clearances)

    for lz in range(sz):
        wz = origin_z + lz
        for lx in range(sx):
            wx = origin_x + lx
            if (wx, wz) in protected or (wx, wz) in retaining_wall_xz:
                continue
            if water_mask[lz, lx]:
                continue
            # 造成変更セル、またはパッドから 2..4 マス以内の法面帯を対象
            changed = int(graded_h[lz, lx]) != int(natural_h[lz, lx])
            if not changed:
                continue
            y_surf = int(graded_h[lz, lx])
            surf_state = volume.get(Vec3(wx, y_surf, wz))
            if surf_state not in (_GRASS_BLOCK, _DIRT, _COARSE_DIRT):
                continue
            pos = Vec3(wx, y_surf + 1, wz)
            if pos in protected_positions:
                continue
            existing = volume.get(pos)
            if existing is not None and _block_name(existing) not in _AIR_NAMES:
                continue
            if _in_clearance(pos):
                continue

            hval = _hash3(seed ^ 0x517CC1B7, wx, y_surf, wz) % 100
            if hval < 22:
                volume.set(pos, _SHORT_GRASS, source_id=SOURCE_ID_VEGETATION)
                veg_cells.add(pos)
                modified_cells.append(pos)
            elif hval < 34:
                volume.set(pos, _FERN, source_id=SOURCE_ID_VEGETATION)
                veg_cells.add(pos)
                modified_cells.append(pos)
            elif hval < 42:
                # 持続低木葉（必ず地面に面接触）
                volume.set(pos, _OAK_LEAVES_PERSISTENT, source_id=SOURCE_ID_VEGETATION)
                veg_cells.add(pos)
                modified_cells.append(pos)

    return frozenset(veg_cells)


def _grade_cut_and_fill(
    volume: BlockVolume,
    *,
    natural_h: np.ndarray,
    water_mask: np.ndarray,
    water_level: np.ndarray,
    origin_x: int,
    origin_z: int,
    min_y: int,
    max_y: int,
    footprint_cells: frozenset[tuple[int, int]],
    pad_cells: frozenset[tuple[int, int]],
    pad_y: int,
    max_slope_ratio: int,
    enable_vegetation: bool,
    seed: int,
    building_clearances: Sequence[AABB],
    protected_positions: frozenset[Vec3] = frozenset(),
) -> GradingResult:
    """切盛土＋最大勾配 1:1 法面整形＋法面植生を実行する。"""
    sz, sx = natural_h.shape
    dist = _compute_distance_from_pad(pad_cells, sz, sx, origin_x, origin_z)
    lo_bound = np.maximum(min_y + 1, pad_y - dist * max_slope_ratio)
    hi_bound = pad_y + dist * max_slope_ratio
    graded_h = np.clip(natural_h, lo_bound, hi_bound).astype(np.int32)

    modified_cells: list[Vec3] = []
    cut_vol = 0
    fill_vol = 0

    for lz in range(sz):
        wz = origin_z + lz
        for lx in range(sx):
            wx = origin_x + lx
            old_h = int(natural_h[lz, lx])
            new_h = int(graded_h[lz, lx])
            is_pad = (wx, wz) in pad_cells
            wy = int(water_level[lz, lx]) if water_mask[lz, lx] else (min_y - 1)
            is_wet = wy > new_h

            if new_h < old_h:
                cut_vol += _clear_column_above(
                    volume,
                    wx,
                    wz,
                    new_h + 1,
                    max(old_h + 4, max_y),
                    water_y=wy,
                    source_id=SOURCE_ID_CUT_FILL,
                    modified_cells=modified_cells,
                    protected_positions=protected_positions,
                )
                # 切土後の表層を再配置
                _fill_column(
                    volume,
                    wx,
                    wz,
                    max(min_y + 1, new_h - 1),
                    new_h,
                    is_pad=is_pad,
                    is_wet=is_wet,
                    seed=seed,
                    source_id=SOURCE_ID_CUT_FILL,
                    modified_cells=modified_cells,
                    protected_positions=protected_positions,
                )
            elif new_h > old_h:
                # 下層から新地表まで隙間なく盛土充填（水没領域も含めて確実に固体化）
                start_y = max(min_y + 1, old_h + 1)
                fill_vol += _fill_column(
                    volume,
                    wx,
                    wz,
                    start_y,
                    new_h,
                    is_pad=is_pad,
                    is_wet=is_wet,
                    seed=seed,
                    source_id=SOURCE_ID_CUT_FILL,
                    modified_cells=modified_cells,
                    protected_positions=protected_positions,
                )
                # 盛土上の旧植生・旧オーバーレイをクリア
                _clear_column_above(
                    volume,
                    wx,
                    wz,
                    new_h + 1,
                    max(new_h + 3, max_y),
                    water_y=wy,
                    source_id=SOURCE_ID_CUT_FILL,
                    modified_cells=modified_cells,
                    protected_positions=protected_positions,
                )
            elif is_pad:
                # 標高不変のパッド内でも上部オーバーレイ（草・ハーフ・雪・木）を除去し表層を均す
                cut_vol += _clear_column_above(
                    volume,
                    wx,
                    wz,
                    new_h + 1,
                    max(new_h + 4, max_y),
                    water_y=min_y - 1,
                    source_id=SOURCE_ID_CUT_FILL,
                    modified_cells=modified_cells,
                    protected_positions=protected_positions,
                )
                _fill_column(
                    volume,
                    wx,
                    wz,
                    new_h,
                    new_h,
                    is_pad=True,
                    is_wet=False,
                    seed=seed,
                    source_id=SOURCE_ID_CUT_FILL,
                    modified_cells=modified_cells,
                    protected_positions=protected_positions,
                )

    # 緩やかな法面の一部へハーフ段差補間を適用（直下がフルブロックかつ非パッド・非水没）
    new_water_mask = _compute_actual_water_mask(
        volume, graded_h=graded_h, origin_x=origin_x, origin_z=origin_z
    )
    for lz in range(1, sz - 1):
        wz = origin_z + lz
        for lx in range(1, sx - 1):
            wx = origin_x + lx
            if (wx, wz) in pad_cells or new_water_mask[lz, lx]:
                continue
            if int(graded_h[lz, lx]) == int(natural_h[lz, lx]):
                continue
            h_cur = int(graded_h[lz, lx])
            has_higher_nb = any(
                int(graded_h[lz + dz, lx + dx]) == h_cur + 1
                for dx, dz in _CARDINAL_4
            )
            if not has_higher_nb:
                continue
            if _hash3(seed ^ 0xA24BAED4, wx, h_cur, wz) % 100 < 18:
                pos = Vec3(wx, h_cur + 1, wz)
                if pos in protected_positions:
                    continue
                if not any(box.contains(pos) for box in building_clearances):
                    cur_above = volume.get(pos)
                    if cur_above is None or _block_name(cur_above) in _AIR_NAMES:
                        volume.set(pos, _COBBLESTONE_SLAB_BOTTOM, source_id=SOURCE_ID_CUT_FILL)
                        modified_cells.append(pos)

    veg_cells: frozenset[Vec3] = frozenset()
    if enable_vegetation:
        veg_cells = _place_slope_vegetation(
            volume,
            graded_h=graded_h,
            natural_h=natural_h,
            water_mask=new_water_mask,
            pad_cells=pad_cells,
            retaining_wall_xz=frozenset(),
            origin_x=origin_x,
            origin_z=origin_z,
            seed=seed,
            building_clearances=building_clearances,
            modified_cells=modified_cells,
            protected_positions=protected_positions,
        )

    foundation_contact = frozenset(Vec3(x, pad_y, z) for x, z in footprint_cells)
    used_sources: set[str] = {SOURCE_ID_CUT_FILL}
    if veg_cells:
        used_sources.add(SOURCE_ID_VEGETATION)

    return GradingResult(
        volume=volume,
        heightmap=graded_h,
        origin_x=origin_x,
        origin_z=origin_z,
        min_y=min_y,
        water_mask=new_water_mask,
        strategy="cut_and_fill",
        pad_y=pad_y,
        footprint_cells=footprint_cells,
        pad_cells=pad_cells,
        foundation_contact_cells=foundation_contact,
        retaining_wall_cells=frozenset(),
        stilt_cells=frozenset(),
        vegetation_cells=veg_cells,
        modified_bounds=AABB.from_points(modified_cells) if modified_cells else None,
        source_ids=frozenset(used_sources),
        cut_volume=cut_vol,
        fill_volume=fill_vol,
    )


def _choose_retaining_stone(seed: int, x: int, y: int, z: int, *, is_drain: bool = False) -> BlockState:
    if is_drain:
        return _CHISELED_STONE_BRICKS
    hval = _hash3(seed ^ 0x2F6E2B1, x, y, z) % 100
    if hval < 55:
        return _STONE_BRICKS
    if hval < 75:
        return _COBBLESTONE
    if hval < 90:
        return _MOSSY_STONE_BRICKS
    return _MOSSY_COBBLESTONE


def _grade_retaining_wall(
    volume: BlockVolume,
    *,
    natural_h: np.ndarray,
    water_mask: np.ndarray,
    water_level: np.ndarray,
    origin_x: int,
    origin_z: int,
    min_y: int,
    max_y: int,
    footprint_cells: frozenset[tuple[int, int]],
    pad_cells: frozenset[tuple[int, int]],
    pad_y: int,
    max_slope_ratio: int,
    enable_vegetation: bool,
    seed: int,
    building_clearances: Sequence[AABB],
    protected_positions: frozenset[Vec3] = frozenset(),
) -> GradingResult:
    """石垣擁壁・段丘擁壁（自然地盤へ 1〜2 マス根入れ・笠木・控え壁・裏込め・裾野すり付け）を実行する。"""
    sz, sx = natural_h.shape
    min_x, max_x = origin_x, origin_x + sx - 1
    min_z, max_z = origin_z, origin_z + sz - 1

    # パッド外周 1 マスリングを抽出（8近傍でパッドに接する外部セル）
    outer_ring: set[tuple[int, int]] = set()
    for x, z in pad_cells:
        for dx, dz in _NEIGHBORS_8:
            nx, nz = x + dx, z + dz
            if min_x <= nx <= max_x and min_z <= nz <= max_z and (nx, nz) not in pad_cells:
                outer_ring.add((nx, nz))

    # 高低差 >= 2 マスの箇所を石垣擁壁として選定し、角の連続性を補完
    wall_xz: set[tuple[int, int]] = set()
    for x, z in outer_ring:
        nat = int(natural_h[z - origin_z, x - origin_x])
        if abs(pad_y - nat) >= 2:
            wall_xz.add((x, z))

    # 高低差 >= 2 が 1 箇所もない場合でも、retaining_wall が明示指定されていれば最大段差側を擁壁化
    if not wall_xz and outer_ring:
        max_step = max(abs(pad_y - int(natural_h[z - origin_z, x - origin_x])) for x, z in outer_ring)
        if max_step >= 1:
            for x, z in outer_ring:
                if abs(pad_y - int(natural_h[z - origin_z, x - origin_x])) >= max(1, max_step - 1):
                    wall_xz.add((x, z))

    # コーナーセルの斜め途切れを防止（2つ以上の擁壁セルに4近傍で接するリングセルを追加）
    extra_corners: set[tuple[int, int]] = set()
    for x, z in outer_ring - wall_xz:
        adj_walls = sum(1 for dx, dz in _CARDINAL_4 if (x + dx, z + dz) in wall_xz)
        if adj_walls >= 2:
            extra_corners.add((x, z))
    wall_xz |= extra_corners

    # パッド＋擁壁の外側に対する裾野すり付け（擁壁のない側はパッドから 1:1、擁壁外側は自然地形へ滑らか接続）
    graded_h = natural_h.copy().astype(np.int32)
    for x, z in pad_cells:
        graded_h[z - origin_z, x - origin_x] = pad_y

    # 擁壁がないパッド外周側からのみ 1:1 勾配すり付けを適用
    non_wall_pad_boundary: set[tuple[int, int]] = set()
    for x, z in pad_cells:
        for dx, dz in _CARDINAL_4:
            nx, nz = x + dx, z + dz
            if (nx, nz) not in pad_cells and (nx, nz) not in wall_xz:
                non_wall_pad_boundary.add((x, z))
                break

    if non_wall_pad_boundary:
        dist_soft = _compute_distance_from_pad(non_wall_pad_boundary, sz, sx, origin_x, origin_z)
        for lz in range(sz):
            wz = origin_z + lz
            for lx in range(sx):
                wx = origin_x + lx
                if (wx, wz) in pad_cells or (wx, wz) in wall_xz:
                    continue
                d = int(dist_soft[lz, lx])
                if d <= 0:
                    continue
                lo = max(min_y + 1, pad_y - d * max_slope_ratio)
                hi = pad_y + d * max_slope_ratio
                graded_h[lz, lx] = int(np.clip(int(natural_h[lz, lx]), lo, hi))

    modified_cells: list[Vec3] = []
    cut_vol = 0
    fill_vol = 0

    # 1. パッド内の整地および裏込め充填（空洞ゼロ保証）
    for x, z in sorted(pad_cells):
        lx, lz = x - origin_x, z - origin_z
        old_h = int(natural_h[lz, lx])
        if pad_y < old_h:
            cut_vol += _clear_column_above(
                volume,
                x,
                z,
                pad_y + 1,
                max(old_h + 4, max_y),
                water_y=min_y - 1,
                source_id=SOURCE_ID_CUT_FILL,
                modified_cells=modified_cells,
                protected_positions=protected_positions,
            )
            _fill_column(
                volume,
                x,
                z,
                max(min_y + 1, pad_y - 1),
                pad_y,
                is_pad=True,
                is_wet=False,
                seed=seed,
                source_id=SOURCE_ID_CUT_FILL,
                modified_cells=modified_cells,
                protected_positions=protected_positions,
            )
        elif pad_y > old_h:
            fill_vol += _fill_column(
                volume,
                x,
                z,
                max(min_y + 1, old_h + 1),
                pad_y,
                is_pad=True,
                is_wet=False,
                seed=seed,
                source_id=SOURCE_ID_CUT_FILL,
                modified_cells=modified_cells,
                protected_positions=protected_positions,
            )
            _clear_column_above(
                volume,
                x,
                z,
                pad_y + 1,
                max(pad_y + 3, max_y),
                water_y=min_y - 1,
                source_id=SOURCE_ID_CUT_FILL,
                modified_cells=modified_cells,
                protected_positions=protected_positions,
            )
        else:
            cut_vol += _clear_column_above(
                volume,
                x,
                z,
                pad_y + 1,
                max(pad_y + 4, max_y),
                water_y=min_y - 1,
                source_id=SOURCE_ID_CUT_FILL,
                modified_cells=modified_cells,
                protected_positions=protected_positions,
            )
            _fill_column(
                volume,
                x,
                z,
                pad_y,
                pad_y,
                is_pad=True,
                is_wet=False,
                seed=seed,
                source_id=SOURCE_ID_CUT_FILL,
                modified_cells=modified_cells,
                protected_positions=protected_positions,
            )

    # 2. 擁壁以外の法面すり付け反映
    for lz in range(sz):
        wz = origin_z + lz
        for lx in range(sx):
            wx = origin_x + lx
            if (wx, wz) in pad_cells or (wx, wz) in wall_xz:
                continue
            old_h = int(natural_h[lz, lx])
            new_h = int(graded_h[lz, lx])
            wy = int(water_level[lz, lx]) if water_mask[lz, lx] else (min_y - 1)
            is_wet = wy > new_h
            if new_h < old_h:
                cut_vol += _clear_column_above(
                    volume,
                    wx,
                    wz,
                    new_h + 1,
                    max(old_h + 4, max_y),
                    water_y=wy,
                    source_id=SOURCE_ID_CUT_FILL,
                    modified_cells=modified_cells,
                    protected_positions=protected_positions,
                )
                _fill_column(
                    volume,
                    wx,
                    wz,
                    max(min_y + 1, new_h - 1),
                    new_h,
                    is_pad=False,
                    is_wet=is_wet,
                    seed=seed,
                    source_id=SOURCE_ID_CUT_FILL,
                    modified_cells=modified_cells,
                    protected_positions=protected_positions,
                )
            elif new_h > old_h:
                fill_vol += _fill_column(
                    volume,
                    wx,
                    wz,
                    max(min_y + 1, old_h + 1),
                    new_h,
                    is_pad=False,
                    is_wet=is_wet,
                    seed=seed,
                    source_id=SOURCE_ID_CUT_FILL,
                    modified_cells=modified_cells,
                    protected_positions=protected_positions,
                )

    # 3. 石垣擁壁の構築（自然地盤へ 2 マス根入れ・笠木・控え壁・水抜き風ディテール）
    retaining_wall_cells: set[Vec3] = set()
    buttress_xz: set[tuple[int, int]] = set()
    embed_depth = 2

    for x, z in sorted(wall_xz):
        lx, lz = x - origin_x, z - origin_z
        nat = int(natural_h[lz, lx])
        if pad_y >= nat:
            # 盛土側擁壁: 自然地盤下 embed_depth から pad_y まで石積み＋笠木
            y_bot = max(min_y + 1, nat - embed_depth)
            y_top = pad_y
        else:
            # 切土側擁壁: pad_y - embed_depth から自然標高 nat まで石積み＋笠木
            y_bot = max(min_y + 1, min(pad_y, nat) - embed_depth)
            y_top = nat

        # 擁壁本体の上の旧植生等をクリア
        _clear_column_above(
            volume,
            x,
            z,
            y_top + 2,
            max(y_top + 5, max_y),
            water_y=min_y - 1,
            source_id=SOURCE_ID_RETAINING_WALL,
            modified_cells=modified_cells,
            protected_positions=protected_positions,
        )

        height_span = y_top - nat
        drain_y = nat + 1 if height_span >= 3 else -9999

        for y in range(y_bot, y_top + 1):
            pos = Vec3(x, y, z)
            _ensure_not_protected(pos, protected_positions)
            is_drain = (y == drain_y) and ((x + z) % 3 == 0)
            blk = _choose_retaining_stone(seed, x, y, z, is_drain=is_drain)
            volume.set(pos, blk, source_id=SOURCE_ID_RETAINING_WALL)
            retaining_wall_cells.add(pos)
            modified_cells.append(pos)
            fill_vol += 1

        # 笠木（コープ）
        cope_pos = Vec3(x, y_top + 1, z)
        if not any(box.contains(cope_pos) for box in building_clearances):
            _ensure_not_protected(cope_pos, protected_positions)
            volume.set(cope_pos, _STONE_BRICK_SLAB_BOTTOM, source_id=SOURCE_ID_RETAINING_WALL)
            retaining_wall_cells.add(cope_pos)
            modified_cells.append(cope_pos)

        graded_h[lz, lx] = y_top

        # 高さ 3 マス以上の盛土擁壁に控え壁（buttress）を付加
        if pad_y - nat >= 3 and (x + z) % 4 == 0:
            for dx, dz in _CARDINAL_4:
                ox_b, oz_b = x + dx, z + dz
                if not (min_x <= ox_b <= max_x and min_z <= oz_b <= max_z):
                    continue
                if (ox_b, oz_b) in pad_cells or (ox_b, oz_b) in wall_xz or (ox_b, oz_b) in buttress_xz:
                    continue
                # 反対側がパッドである（外側方向）場合のみ控え壁を配置
                if (x - dx, z - dz) not in pad_cells:
                    continue
                blx, blz = ox_b - origin_x, oz_b - origin_z
                bnat = int(natural_h[blz, blx])
                if pad_y - bnat < 3:
                    continue
                b_bot = max(min_y + 1, bnat - 1)
                b_top = pad_y - 1
                for by in range(b_bot, b_top):
                    bpos = Vec3(ox_b, by, oz_b)
                    _ensure_not_protected(bpos, protected_positions)
                    volume.set(
                        bpos,
                        _choose_retaining_stone(seed, ox_b, by, oz_b),
                        source_id=SOURCE_ID_RETAINING_WALL,
                    )
                    retaining_wall_cells.add(bpos)
                    modified_cells.append(bpos)
                # 控え壁頂部は擁壁へ向かう階段（面接触）
                facing_map = {(0, -1): "south", (0, 1): "north", (-1, 0): "east", (1, 0): "west"}
                stair = BlockState.of(
                    "minecraft:stone_brick_stairs",
                    facing=facing_map[(dx, dz)],
                    half="bottom",
                    shape="straight",
                )
                top_pos = Vec3(ox_b, b_top, oz_b)
                _ensure_not_protected(top_pos, protected_positions)
                volume.set(top_pos, stair, source_id=SOURCE_ID_RETAINING_WALL)
                retaining_wall_cells.add(top_pos)
                modified_cells.append(top_pos)
                buttress_xz.add((ox_b, oz_b))
                break

    new_water_mask = _compute_actual_water_mask(
        volume, graded_h=graded_h, origin_x=origin_x, origin_z=origin_z
    )
    veg_cells: frozenset[Vec3] = frozenset()
    if enable_vegetation:
        veg_cells = _place_slope_vegetation(
            volume,
            graded_h=graded_h,
            natural_h=natural_h,
            water_mask=new_water_mask,
            pad_cells=pad_cells,
            retaining_wall_xz=frozenset(wall_xz | buttress_xz),
            origin_x=origin_x,
            origin_z=origin_z,
            seed=seed,
            building_clearances=building_clearances,
            modified_cells=modified_cells,
            protected_positions=protected_positions,
        )

    foundation_contact = frozenset(Vec3(x, pad_y, z) for x, z in footprint_cells)
    used_sources: set[str] = {SOURCE_ID_RETAINING_WALL}
    if cut_vol > 0 or fill_vol > 0:
        used_sources.add(SOURCE_ID_CUT_FILL)
    if veg_cells:
        used_sources.add(SOURCE_ID_VEGETATION)

    return GradingResult(
        volume=volume,
        heightmap=graded_h,
        origin_x=origin_x,
        origin_z=origin_z,
        min_y=min_y,
        water_mask=new_water_mask,
        strategy="retaining_wall",
        pad_y=pad_y,
        footprint_cells=footprint_cells,
        pad_cells=pad_cells,
        foundation_contact_cells=foundation_contact,
        retaining_wall_cells=frozenset(retaining_wall_cells),
        stilt_cells=frozenset(),
        vegetation_cells=veg_cells,
        modified_bounds=AABB.from_points(modified_cells) if modified_cells else None,
        source_ids=frozenset(used_sources),
        cut_volume=cut_vol,
        fill_volume=fill_vol,
    )


def _select_stilt_columns(
    footprint_cells: frozenset[tuple[int, int]],
    *,
    stilt_spacing: int = 4,
) -> frozenset[tuple[int, int]]:
    """多翼対応の束柱 (x, z) グリッドを選定し、全床セルの片持ち距離を 2 以下へ収める。"""
    step = max(2, min(int(stilt_spacing), 4))
    xs = sorted({x for x, _ in footprint_cells})
    zs = sorted({z for _, z in footprint_cells})
    min_x, max_x = xs[0], xs[-1]
    min_z, max_z = zs[0], zs[-1]

    # 1. フットプリントの外周コーナー・入隅・出隅をすべて束柱にする
    columns: set[tuple[int, int]] = set()
    for x, z in sorted(footprint_cells):
        card_out = sum(1 for dx, dz in _CARDINAL_4 if (x + dx, z + dz) not in footprint_cells)
        diag_out = sum(
            1
            for dx, dz in ((-1, -1), (1, -1), (-1, 1), (1, 1))
            if (x + dx, z + dz) not in footprint_cells
        )
        if card_out >= 2 or (card_out == 0 and diag_out >= 1):
            columns.add((x, z))

    # 2. 外周および内部のグリッド交点を追加
    grid_xs = set(range(min_x, max_x + 1, step)) | {max_x}
    grid_zs = set(range(min_z, max_z + 1, step)) | {max_z}
    for x, z in sorted(footprint_cells):
        is_perimeter = any((x + dx, z + dz) not in footprint_cells for dx, dz in _CARDINAL_4)
        if is_perimeter and (x in grid_xs or z in grid_zs):
            if (x in grid_xs and z in grid_zs) or (
                (x - min_x) % step == 0 and any((x, z + dz) not in footprint_cells for dz in (-1, 1))
            ) or (
                (z - min_z) % step == 0 and any((x + dx, z) not in footprint_cells for dx in (-1, 1))
            ):
                columns.add((x, z))
        elif x in grid_xs and z in grid_zs:
            columns.add((x, z))

    # 3. 外周壁は最寄り束柱から距離 <= 1（上部の屋根スパン込みで Dijkstra 片持ち上限 3.0 以内を保証）、
    #    内部床は距離 <= 2 になるよう貪欲補完する
    ordered_fp = sorted(footprint_cells)
    perimeter_cells = [
        (x, z)
        for x, z in ordered_fp
        if any((x + dx, z + dz) not in footprint_cells for dx, dz in _CARDINAL_4)
    ]
    while True:
        worst_cell: tuple[int, int] | None = None
        worst_dist = -1
        for cx, cz in perimeter_cells:
            d = min(abs(cx - px) + abs(cz - pz) for px, pz in columns) if columns else 999
            if d > worst_dist:
                worst_dist = d
                worst_cell = (cx, cz)
        if worst_cell is None or worst_dist <= 1:
            break
        columns.add(worst_cell)

    while True:
        worst_cell = None
        worst_dist = -1
        for cx, cz in ordered_fp:
            d = min(abs(cx - px) + abs(cz - pz) for px, pz in columns) if columns else 999
            if d > worst_dist:
                worst_dist = d
                worst_cell = (cx, cz)
        if worst_cell is None or worst_dist <= 2:
            break
        columns.add(worst_cell)

    return frozenset(columns)


def _grade_stilts(
    volume: BlockVolume,
    *,
    natural_h: np.ndarray,
    water_mask: np.ndarray,
    water_level: np.ndarray,
    origin_x: int,
    origin_z: int,
    min_y: int,
    max_y: int,
    footprint_cells: frozenset[tuple[int, int]],
    pad_cells: frozenset[tuple[int, int]],
    pad_y: int,
    max_slope_ratio: int,
    stilt_spacing: int,
    seed: int,
    protected_positions: frozenset[Vec3] = frozenset(),
) -> GradingResult:
    """高床基礎・束石・束柱・水平貫梁・方杖を構築する。自然地形は極力温存する。"""
    sz, sx = natural_h.shape
    graded_h = natural_h.copy().astype(np.int32)
    modified_cells: list[Vec3] = []
    cut_vol = 0
    fill_vol = 0

    # フットプリント内で自然地形が pad_y を超える場合のみ局所切土＋1:1すり付け
    high_cells = {
        (x, z)
        for x, z in footprint_cells
        if int(natural_h[z - origin_z, x - origin_x]) > pad_y
    }
    if high_cells:
        dist_high = _compute_distance_from_pad(high_cells, sz, sx, origin_x, origin_z)
        hi_bound = pad_y + dist_high * max_slope_ratio
        graded_h = np.minimum(graded_h, hi_bound).astype(np.int32)
        for lz in range(sz):
            wz = origin_z + lz
            for lx in range(sx):
                wx = origin_x + lx
                old_h = int(natural_h[lz, lx])
                new_h = int(graded_h[lz, lx])
                if new_h < old_h:
                    wy = int(water_level[lz, lx]) if water_mask[lz, lx] else (min_y - 1)
                    cut_vol += _clear_column_above(
                        volume,
                        wx,
                        wz,
                        new_h + 1,
                        max(old_h + 4, max_y),
                        water_y=wy,
                        source_id=SOURCE_ID_CUT_FILL,
                        modified_cells=modified_cells,
                        protected_positions=protected_positions,
                    )
                    _fill_column(
                        volume,
                        wx,
                        wz,
                        max(min_y + 1, new_h - 1),
                        new_h,
                        is_pad=(wx, wz) in footprint_cells,
                        is_wet=wy > new_h,
                        seed=seed,
                        source_id=SOURCE_ID_CUT_FILL,
                        modified_cells=modified_cells,
                        protected_positions=protected_positions,
                    )

    # フットプリント上空（pad_y + 1 以上）にある既存植生・障害物をクリア
    for x, z in sorted(footprint_cells):
        cut_vol += _clear_column_above(
            volume,
            x,
            z,
            pad_y + 1,
            max(pad_y + 6, max_y),
            water_y=min_y - 1,
            source_id=SOURCE_ID_STILTS,
            modified_cells=modified_cells,
            protected_positions=protected_positions,
        )

    stilt_columns = _select_stilt_columns(footprint_cells, stilt_spacing=stilt_spacing)
    stilt_cells: set[Vec3] = set()
    pier_top_cells: set[Vec3] = set()

    # 1. 各束柱を自然固体地盤（水中含む）へ根入れし、y = pad_y まで連続立ち上げ
    for x, z in sorted(stilt_columns):
        lx, lz = x - origin_x, z - origin_z
        nat = int(graded_h[lz, lx])
        wy = int(water_level[lz, lx]) if water_mask[lz, lx] else (min_y - 1)
        footing_bot = max(min_y + 1, nat - 1)
        footing_top = min(pad_y, max(nat + 1, wy))

        for y in range(footing_bot, pad_y + 1):
            pos = Vec3(x, y, z)
            _ensure_not_protected(pos, protected_positions)
            if y <= footing_top:
                blk = _STONE_BRICKS if y > nat else _COBBLESTONE
            else:
                blk = _OAK_LOG_Y
            volume.set(pos, blk, source_id=SOURCE_ID_STILTS)
            stilt_cells.add(pos)
            modified_cells.append(pos)
            fill_vol += 1
        pier_top_cells.add(Vec3(x, pad_y, z))

    # 2. y = pad_y の水平貫梁（外周リングおよび束柱を通る X/Z グリッド線）
    col_xs = {x for x, _ in stilt_columns}
    col_zs = {z for _, z in stilt_columns}
    girder_xz: set[tuple[int, int]] = set()
    for x, z in sorted(footprint_cells):
        if (x, z) in stilt_columns:
            girder_xz.add((x, z))
            continue
        is_perimeter = any((x + dx, z + dz) not in footprint_cells for dx, dz in _CARDINAL_4)
        if is_perimeter or (x in col_xs) or (z in col_zs):
            girder_xz.add((x, z))
            pos = Vec3(x, pad_y, z)
            _ensure_not_protected(pos, protected_positions)
            # 外周や貫梁方向に応じて軸を選択
            if z in col_zs and not (x in col_xs):
                blk = _OAK_LOG_X
            elif x in col_xs and not (z in col_zs):
                blk = _OAK_LOG_Z
            else:
                blk = _SPRUCE_PLANKS
            volume.set(pos, blk, source_id=SOURCE_ID_STILTS)
            stilt_cells.add(pos)
            modified_cells.append(pos)
            fill_vol += 1

    # 3. 方杖（brace）: 高さ 3 マス以上の束柱上部 (y = pad_y - 1) で貫梁直下に設置
    brace_facing = {(0, -1): "south", (0, 1): "north", (-1, 0): "east", (1, 0): "west"}
    for x, z in sorted(stilt_columns):
        lx, lz = x - origin_x, z - origin_z
        nat = int(graded_h[lz, lx])
        if pad_y - nat < 3:
            continue
        by = pad_y - 1
        for dx, dz in _CARDINAL_4:
            nx, nz = x + dx, z + dz
            if (nx, nz) not in girder_xz or (nx, nz) in stilt_columns:
                continue
            nlx, nlz = nx - origin_x, nz - origin_z
            if not (0 <= nlx < sx and 0 <= nlz < sz):
                continue
            nnat = int(graded_h[nlz, nlx])
            nwy = int(water_level[nlz, nlx]) if water_mask[nlz, nlx] else (min_y - 1)
            if by <= max(nnat, nwy):
                continue
            bpos = Vec3(nx, by, nz)
            if bpos in stilt_cells:
                continue
            _ensure_not_protected(bpos, protected_positions)
            stair = BlockState.of(
                "minecraft:oak_stairs",
                facing=brace_facing[(dx, dz)],
                half="top",
                shape="straight",
            )
            volume.set(bpos, stair, source_id=SOURCE_ID_STILTS)
            stilt_cells.add(bpos)
            modified_cells.append(bpos)

    foundation_contact = frozenset(Vec3(x, pad_y, z) for x, z in girder_xz)
    used_sources: set[str] = {SOURCE_ID_STILTS}
    if cut_vol > 0:
        used_sources.add(SOURCE_ID_CUT_FILL)

    new_water_mask = _compute_actual_water_mask(
        volume, graded_h=graded_h, origin_x=origin_x, origin_z=origin_z
    )
    return GradingResult(
        volume=volume,
        heightmap=graded_h,
        origin_x=origin_x,
        origin_z=origin_z,
        min_y=min_y,
        water_mask=new_water_mask,
        strategy="stilts",
        pad_y=pad_y,
        footprint_cells=footprint_cells,
        pad_cells=pad_cells,
        foundation_contact_cells=foundation_contact,
        retaining_wall_cells=frozenset(),
        stilt_cells=frozenset(stilt_cells),
        vegetation_cells=frozenset(),
        modified_bounds=AABB.from_points(modified_cells) if modified_cells else None,
        source_ids=frozenset(used_sources),
        cut_volume=cut_vol,
        fill_volume=fill_vol,
    )


def grade_site(
    footprint: (
        AABB
        | NormalizedBuilding
        | tuple[int, int, int, int]
        | Sequence[RoofWing | Mapping[str, Any]]
        | Collection[tuple[int, int]]
    ),
    *,
    volume: Volume | None = None,
    heightmap: np.ndarray | SurfaceHeightmap | None = None,
    water_mask: np.ndarray | None = None,
    water_level: np.ndarray | int | None = None,
    origin: Vec3 = Vec3(0, 0, 0),
    bounds: AABB | None = None,
    strategy: GradingStrategy = "auto",
    target_y: int | None = None,
    pad_margin: int = 1,
    max_slope_ratio: int = 1,
    stilt_spacing: int = 4,
    enable_vegetation: bool = True,
    seed: int = 0,
    building_clearances: Sequence[AABB] = (),
    protected_positions: Collection[Vec3] | None = None,
) -> GradingResult:
    """既存地形 ``Volume`` または 2D 標高マップへ建築用敷地造成を実行する。

    Args:
        footprint: 単一矩形・多翼 ``wings``・``NormalizedBuilding``・2D 座標集合のいずれか。
        volume: 既存地形の ``Volume``。省略時は ``heightmap`` から基本地形を生成する。
        heightmap: 2D 自然標高マップ ``(sz, sx)`` または ``SurfaceHeightmap``。
            省略時は ``volume`` から ``extract_surface_heightmap`` で自動抽出する。
        water_mask: 任意の水域マスク ``(sz, sx)``。
        water_level: 任意の水面標高（スカラー int または 2D 配列）。
        origin: ``heightmap`` のみ指定時のワールド原点（``(origin_x, min_y, origin_z)``）。
        bounds: ``extract_surface_heightmap`` 用の抽出範囲。
        strategy: ``"auto" | "cut_and_fill" | "retaining_wall" | "stilts"``。
        target_y: 造成パッド天端の明示 Y 座標。``None`` 時は切盛土バランス等から自動決定。
        pad_margin: フットプリント周囲の整地余白（既定 1 マス）。
        max_slope_ratio: 法面すり付けの最大勾配（1水平マスあたり最大段差、既定 1）。
        stilt_spacing: ``stilts`` 時の束柱最大間隔（既定 4、片持ち上限内へ自動クランプ）。
        enable_vegetation: 法面植生（草・シダ・持続低木葉）を配置するか。
        seed: 決定論的パレット・植生ブレンド用シード。
        building_clearances: 法面植生や笠木が侵入してはならない予約箱群。
    """
    if strategy not in VALID_GRADING_STRATEGIES:
        raise WorldForgeError(
            f"未対応の造成方式です: {strategy!r}（許可: {VALID_GRADING_STRATEGIES}）"
        )
    if max_slope_ratio < 1:
        raise WorldForgeError(f"max_slope_ratio は 1 以上である必要があります: {max_slope_ratio}")
    if pad_margin < 0:
        raise WorldForgeError(f"pad_margin は 0 以上である必要があります: {pad_margin}")
    if volume is None and heightmap is None:
        raise WorldForgeError("volume または heightmap のいずれかを指定する必要があります")

    # 標高マップとベース Volume の解決
    if heightmap is None:
        assert volume is not None
        surface = extract_surface_heightmap(volume, bounds=bounds)
        natural_h = surface.heights
        wmask = surface.water_mask if water_mask is None else np.asarray(water_mask, dtype=bool)
        wlevel = surface.water_level
        ox, oz, min_y, max_y = surface.origin_x, surface.origin_z, surface.min_y, surface.max_y
        work_vol = _clone_volume(volume)
    elif isinstance(heightmap, SurfaceHeightmap):
        natural_h = heightmap.heights
        wmask = heightmap.water_mask if water_mask is None else np.asarray(water_mask, dtype=bool)
        wlevel = heightmap.water_level
        ox, oz, min_y, max_y = heightmap.origin_x, heightmap.origin_z, heightmap.min_y, heightmap.max_y
        work_vol = (
            _clone_volume(volume)
            if volume is not None
            else _build_volume_from_heightmap(
                natural_h,
                origin_x=ox,
                origin_z=oz,
                min_y=min_y,
                water_mask=wmask,
                water_level=wlevel,
            )
        )
    else:
        natural_h = np.asarray(heightmap, dtype=np.int32)
        if natural_h.ndim != 2:
            raise WorldForgeError(f"heightmap は 2D 配列である必要があります: shape={natural_h.shape}")
        ox, min_y, oz = origin.x, origin.y, origin.z
        max_y = max(int(natural_h.max()) + 8, min_y + 16)
        wmask = (
            np.zeros(natural_h.shape, dtype=bool)
            if water_mask is None
            else np.asarray(water_mask, dtype=bool)
        )
        if isinstance(water_level, np.ndarray):
            wlevel = water_level.astype(np.int32)
        elif isinstance(water_level, int):
            wlevel = np.where(wmask, int(water_level), min_y - 1).astype(np.int32)
        else:
            wlevel = np.where(wmask, natural_h + 1, min_y - 1).astype(np.int32)
        work_vol = (
            _clone_volume(volume)
            if volume is not None
            else _build_volume_from_heightmap(
                natural_h,
                origin_x=ox,
                origin_z=oz,
                min_y=min_y,
                water_mask=wmask,
                water_level=wlevel,
            )
        )

    sz, sx = natural_h.shape
    fp_cells = resolve_footprint_mask(footprint)
    for x, z in fp_cells:
        if not (ox <= x < ox + sx and oz <= z < oz + sz):
            raise WorldForgeError(f"フットプリント座標 ({x}, {z}) が地形範囲外です")

    # 戦略とパッド標高の決定
    auto_strategy, auto_pad_y = select_grading_strategy(
        natural_h,
        fp_cells,
        target_y=target_y,
        water_mask=wmask,
        water_level=wlevel,
        origin_x=ox,
        origin_z=oz,
    )
    resolved_strategy: ResolvedGradingStrategy = (
        auto_strategy if strategy == "auto" else strategy
    )
    if target_y is not None:
        pad_y = int(target_y)
    elif resolved_strategy == "stilts":
        fp_h = [int(natural_h[z - oz, x - ox]) for x, z in fp_cells]
        fp_w = [int(wlevel[z - oz, x - ox]) for x, z in fp_cells if wmask[z - oz, x - ox]]
        pad_y = max(max(fp_h), (max(fp_w) + 1) if fp_w else max(fp_h))
    else:
        pad_y = auto_pad_y

    if pad_y <= min_y:
        pad_y = min_y + 1

    pad_cells = _dilate_mask(
        fp_cells,
        pad_margin,
        min_x=ox,
        max_x=ox + sx - 1,
        min_z=oz,
        max_z=oz + sz - 1,
    )

    protected_set = frozenset(protected_positions) if protected_positions else frozenset()

    if resolved_strategy == "cut_and_fill":
        return _grade_cut_and_fill(
            work_vol,
            natural_h=natural_h,
            water_mask=wmask,
            water_level=wlevel,
            origin_x=ox,
            origin_z=oz,
            min_y=min_y,
            max_y=max_y,
            footprint_cells=fp_cells,
            pad_cells=pad_cells,
            pad_y=pad_y,
            max_slope_ratio=max_slope_ratio,
            enable_vegetation=enable_vegetation,
            seed=seed,
            building_clearances=building_clearances,
            protected_positions=protected_set,
        )
    if resolved_strategy == "retaining_wall":
        return _grade_retaining_wall(
            work_vol,
            natural_h=natural_h,
            water_mask=wmask,
            water_level=wlevel,
            origin_x=ox,
            origin_z=oz,
            min_y=min_y,
            max_y=max_y,
            footprint_cells=fp_cells,
            pad_cells=pad_cells,
            pad_y=pad_y,
            max_slope_ratio=max_slope_ratio,
            enable_vegetation=enable_vegetation,
            seed=seed,
            building_clearances=building_clearances,
            protected_positions=protected_set,
        )
    return _grade_stilts(
        work_vol,
        natural_h=natural_h,
        water_mask=wmask,
        water_level=wlevel,
        origin_x=ox,
        origin_z=oz,
        min_y=min_y,
        max_y=max_y,
        footprint_cells=fp_cells,
        pad_cells=pad_cells,
        pad_y=pad_y,
        max_slope_ratio=max_slope_ratio,
        stilt_spacing=stilt_spacing,
        seed=seed,
        protected_positions=protected_set,
    )


def fuse_building_on_terrain(
    terrain_volume: Volume,
    building: Volume | CompileResult,
    footprint: (
        AABB
        | NormalizedBuilding
        | tuple[int, int, int, int]
        | Sequence[RoofWing | Mapping[str, Any]]
        | Collection[tuple[int, int]]
        | None
    ) = None,
    *,
    strategy: GradingStrategy = "auto",
    target_y: int | None = None,
    pad_margin: int = 1,
    max_slope_ratio: int = 1,
    stilt_spacing: int = 4,
    enable_vegetation: bool = True,
    seed: int = 0,
    bounds: AABB | None = None,
) -> GradingResult:
    """既存地形へ敷地造成を実行し、建物 ``Volume``（または ``CompileResult``）をパッド上へ自然融合する。

    建物の最下層 ``min_y`` を造成パッド天端の直上（``pad_y + 1``）へ平行移動して配置し、
    建物の不変 ``sourceId`` と属性を保持した融合 ``GradingResult`` を返す。
    """
    if isinstance(building, CompileResult):
        b_vol: Volume = building.volume
        if footprint is None:
            if not building.normalized_ir.buildings:
                raise WorldForgeError("CompileResult に建物定義が含まれていません")
            fp_union: set[tuple[int, int]] = set()
            for b in building.normalized_ir.buildings:
                fp_union |= set(resolve_footprint_mask(b))
            resolved_fp: Any = frozenset(fp_union)
        else:
            resolved_fp = footprint
        clearances_raw = [c.bounds for c in building.clearances]
    else:
        b_vol = building
        if footprint is None:
            b_bounds = b_vol.bounds()
            if b_bounds is None:
                raise WorldForgeError("空の建物 Volume からフットプリントを推定できません")
            resolved_fp = AABB(
                Vec3(b_bounds.min.x, 0, b_bounds.min.z),
                Vec3(b_bounds.max.x, 0, b_bounds.max.z),
            )
        else:
            resolved_fp = footprint
        clearances_raw = []

    b_bounds = b_vol.bounds()
    if b_bounds is None:
        raise WorldForgeError("空の建物 Volume は地形へ融合できません")

    # まず仮パッド標高を算出し、クリアランスをパッド高さへシフトしてから造成する
    surface = extract_surface_heightmap(terrain_volume, bounds=bounds)
    fp_cells = resolve_footprint_mask(resolved_fp)
    auto_strategy, auto_pad_y = select_grading_strategy(
        surface, fp_cells, target_y=target_y
    )
    eff_strategy = auto_strategy if strategy == "auto" else strategy
    if target_y is not None:
        eff_pad_y = int(target_y)
    elif eff_strategy == "stilts":
        fp_h = [surface.height_at(x, z) for x, z in fp_cells]
        fp_w = [surface.water_level_at(x, z) for x, z in fp_cells if surface.is_water_at(x, z)]
        eff_pad_y = max(max(fp_h), (max(fp_w) + 1) if fp_w else max(fp_h))
    else:
        eff_pad_y = auto_pad_y
    if eff_pad_y <= surface.min_y:
        eff_pad_y = surface.min_y + 1

    dy = (eff_pad_y + 1) - b_bounds.min.y
    shifted_clearances = [
        AABB(c.min + Vec3(0, dy, 0), c.max + Vec3(0, dy, 0))
        for c in clearances_raw
    ]

    result = grade_site(
        fp_cells,
        volume=terrain_volume,
        heightmap=surface,
        strategy=strategy,
        target_y=eff_pad_y,
        pad_margin=pad_margin,
        max_slope_ratio=max_slope_ratio,
        stilt_spacing=stilt_spacing,
        enable_vegetation=enable_vegetation,
        seed=seed,
        building_clearances=shifted_clearances,
    )

    # 建物セルを pad_y + 1 基準へシフトして融合配置
    actual_dy = (result.pad_y + 1) - b_bounds.min.y
    for pos, state in b_vol:
        if _block_name(state) in _AIR_NAMES:
            continue
        target_pos = pos + Vec3(0, actual_dy, 0)
        result.volume.set(
            target_pos,
            state,
            b_vol.attributes(pos),
            source_id=b_vol.source_id_at(pos),
        )

    return GradingResult(
        volume=result.volume,
        heightmap=result.heightmap,
        origin_x=result.origin_x,
        origin_z=result.origin_z,
        min_y=result.min_y,
        water_mask=result.water_mask,
        strategy=result.strategy,
        pad_y=result.pad_y,
        footprint_cells=result.footprint_cells,
        pad_cells=result.pad_cells,
        foundation_contact_cells=result.foundation_contact_cells,
        retaining_wall_cells=result.retaining_wall_cells,
        stilt_cells=result.stilt_cells,
        vegetation_cells=result.vegetation_cells,
        modified_bounds=result.modified_bounds,
        source_ids=result.source_ids,
        cut_volume=result.cut_volume,
        fill_volume=result.fill_volume,
        building_offset_y=actual_dy,
    )
