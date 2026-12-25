"""WorldForge 建築コンポジション層（B1〜B4）。

- B1: 立面奥行きレイヤリング（Layer 0 礎石・Layer 1 外フレーム柱/胴差し梁・屋根軒先連動）
- B2: プロポーション・スケール規則（推奨窓寸法自動適用・上下階垂直整列・4種診断通知）
- B3: OKLab 明度・知覚コントラスト診断（低コントラスト検出と同形状対比候補提案）
- B4: 副ボリューム（下屋・ポーチ・出窓ベイ）・基壇水切り・屋根貫通煙突の展開
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any

from worldforge.blockdata.classification import _material, _shape_and_base
from worldforge.blockdata.colors import oklab_distance
from worldforge.blockdata.index import BlockIndex, SearchQuery, representative_block_index
from worldforge.ir.normalizer import (
    CARDINAL_HOSTS,
    building_wings,
    make_wall_frame,
    wall_host_span,
)
from worldforge.ir.palette_resolver import validate_layer_group_mixing
from worldforge.ir.parts import resolve_role_block
from worldforge.ir.schema import (
    ChimneySpec,
    ClearanceReservation,
    CompileNotice,
    CompositionSpec,
    LocalFrame,
    NormalizedBuilding,
    NormalizedPart,
    NormalizedStory,
    PlinthSpec,
    SecondaryMassSpec,
    load_parts_catalog,
)
from worldforge.model.block import BlockState
from worldforge.model.errors import WorldForgeError
from worldforge.model.transform import DIRECTIONS
from worldforge.model.vec import Vec3
from worldforge.storage.volume import BlockVolume

__all__ = [
    "BuildingFacadeEvaluation",
    "ChimneySpec",
    "CompositionSpec",
    "FacadeContrastPairReport",
    "FacadeElevationReport",
    "PlinthSpec",
    "RoleLayerMixingSummary",
    "SecondaryMassSpec",
    "apply_and_check_proportions",
    "build_layered_exterior_frame",
    "check_material_contrast",
    "compile_building_masses_and_chimneys",
    "evaluate_building_facades",
    "recommended_roof_overhang",
    "resolve_composition_spec",
]

# B3 で評価する (基準ロール, 対比ロール) ペア
_CONTRAST_PAIRS: tuple[tuple[str, str], ...] = (
    ("wall", "trim_stairs"),
    ("wall", "door"),
    ("wall", "pillar"),
    ("gable_wall", "roof_stairs"),
)

# 形状サフィックス変換表（オフライン代表インデックス補完用）
_SHAPE_SUFFIX_MAP: dict[str, str] = {
    "stairs": "_stairs",
    "slab": "_slab",
    "door": "_door",
    "trapdoor": "_trapdoor",
    "fence": "_fence",
    "wall": "_wall",
}


def resolve_composition_spec(
    raw: str | Mapping[str, Any] | CompositionSpec | None,
) -> CompositionSpec | None:
    """プリセット文字列・辞書・CompositionSpec から有効な仕様を解決する。"""
    if raw is None:
        return None
    if isinstance(raw, CompositionSpec):
        return raw
    if isinstance(raw, str):
        preset = raw.strip().lower()
        if preset == "none":
            return None
        if preset == "standard":
            return CompositionSpec(
                enabled=True,
                depth_layering=False,
                auto_size_openings=False,
                auto_align_openings=False,
            )
        if preset == "layered":
            return CompositionSpec(
                enabled=True,
                depth_layering=True,
                auto_size_openings=True,
                auto_align_openings=True,
            )
        raise WorldForgeError(f"未対応の composition プリセットです: {raw!r}")
    if isinstance(raw, Mapping):
        return CompositionSpec.from_dict(raw)
    raise WorldForgeError(f"composition の形式が不正です: {type(raw).__name__}")


def recommended_roof_overhang(building: NormalizedBuilding) -> int:
    """B1 外フレーム突出量に合わせて屋根の必要最小 overhang を返す。"""
    base_overhang = building.roof.overhang if building.roof is not None else 1
    comp = building.composition
    if comp is not None and comp.enabled and comp.depth_layering:
        return max(base_overhang, 2)
    return base_overhang


def _effective_part_size(
    part: NormalizedPart,
    face_span: tuple[int, int],
    catalog_parts: Mapping[str, Any],
) -> tuple[int, int]:
    spec = catalog_parts.get(part.part_type, {})
    default_size = spec.get("defaultSize", [1, 1])
    req_w, req_h = part.size if part.size is not None else (int(default_size[0]), int(default_size[1]))
    return (min(req_w, max(1, face_span[0])), min(req_h, max(1, face_span[1])))


def _effective_part_u(part: NormalizedPart, face_width: int, eff_w: int) -> int:
    if part.u is not None:
        return part.u
    return max(0, (face_width - eff_w) // 2)


def _collect_opening_exterior_masks(
    building: NormalizedBuilding,
    catalog_parts: Mapping[str, Any],
) -> tuple[set[tuple[int, int]], set[Vec3]]:
    """全階開口部の w=+1 占有列 (x, z) と占有セル Vec3 を収集する。"""
    blocked_xz: set[tuple[int, int]] = set()
    blocked_cells: set[Vec3] = set()

    if building.facing in CARDINAL_HOSTS:
        entry_front = building.entry_anchor + DIRECTIONS[building.facing]
        blocked_xz.add((entry_front.x, entry_front.z))
        blocked_cells.add(entry_front)
        blocked_cells.add(entry_front + Vec3(0, 1, 0))

    for story in building.stories:
        wall_h = max(1, story.height - 1)
        for part in story.parts:
            if part.host not in CARDINAL_HOSTS or not part.part_type.startswith("opening."):
                continue
            frame = make_wall_frame(part.host, building.origin, building.size, story.base_y + 1)
            span = wall_host_span(part.host, building.size, wall_h)
            eff_w, eff_h = _effective_part_size(part, span, catalog_parts)
            u0 = _effective_part_u(part, span[0], eff_w)
            v0 = part.v if part.v is not None else 0
            for u in range(u0, u0 + eff_w):
                base_p = frame.to_world(u, v0, 1)
                blocked_xz.add((base_p.x, base_p.z))
                for v in range(v0, v0 + eff_h):
                    blocked_cells.add(frame.to_world(u, v, 1))

    top_v = (
        building.stories[-1].base_y + building.stories[-1].height - building.base_y
        if building.stories
        else 5
    )
    for mass in building.secondary_masses:
        frame = make_wall_frame(mass.attach_face, building.origin, building.size, building.base_y)
        face_w, _ = wall_host_span(mass.attach_face, building.size, 1)
        m_width = max(3, min(mass.width, face_w))
        u0 = mass.u_offset if mass.u_offset is not None else (face_w - m_width) // 2
        u0 = max(0, min(u0, face_w - m_width))
        for u in range(u0, u0 + m_width):
            base_p = frame.to_world(u, 0, 1)
            blocked_xz.add((base_p.x, base_p.z))
            for v in range(0, top_v + 1):
                blocked_cells.add(frame.to_world(u, v, 1))

    return blocked_xz, blocked_cells


def build_layered_exterior_frame(
    volume: BlockVolume,
    building: NormalizedBuilding,
    outline: Mapping[tuple[int, int], tuple[str, ...]],
    spec: CompositionSpec,
) -> set[str]:
    """B1: w=0 外皮を維持したまま w=+1 に Layer 0 礎石・Layer 1 外フレーム柱と胴差し梁を展開する。

    Returns:
        ``structural_source_ids`` に登録すべき外フレーム関連 ``sourceId`` 集合。
    """
    if not spec.enabled or not spec.depth_layering or not building.stories:
        return set()

    catalog_parts = load_parts_catalog().get("parts", {})
    blocked_xz, blocked_cells = _collect_opening_exterior_masks(building, catalog_parts)

    foundation_block = resolve_role_block(building.roles, "foundation", "minecraft:stone_bricks")
    pillar_block = resolve_role_block(building.roles, "pillar", "minecraft:oak_log", axis="y")
    beam_x = resolve_role_block(building.roles, "beam", "minecraft:oak_log", axis="x")
    beam_z = resolve_role_block(building.roles, "beam", "minecraft:oak_log", axis="z")

    sid_foundation = f"{building.source_id}.foundation"
    sid_pillars = f"{building.source_id}.frame.pillars"
    sid_beams = f"{building.source_id}.frame.beams"

    ox, oz = building.origin
    bw, bd = building.size
    step = max(3, int(spec.bay_spacing))
    top_y = building.stories[-1].base_y + building.stories[-1].height

    pillar_xz: set[tuple[int, int]] = set()
    for (x, z), faces in sorted(outline.items()):
        if len(faces) > 1:
            diag_dx = 0
            diag_dz = 0
            for face in faces:
                d = DIRECTIONS[face]
                diag_dx += d.x
                diag_dz += d.z
                px, pz = x + d.x, z + d.z
                if (px, pz) not in outline and (px, pz) not in blocked_xz:
                    pillar_xz.add((px, pz))
            if diag_dx != 0 and diag_dz != 0:
                cx, cz = x + diag_dx, z + diag_dz
                if (cx, cz) not in outline and (cx, cz) not in blocked_xz:
                    pillar_xz.add((cx, cz))
        elif len(faces) == 1:
            face = faces[0]
            d = DIRECTIONS[face]
            px, pz = x + d.x, z + d.z
            if (px, pz) in outline or (px, pz) in blocked_xz:
                continue
            if face in ("north", "south"):
                local_u = x - ox
                face_len = bw
            else:
                local_u = z - oz
                face_len = bd
            if local_u >= 2 and local_u <= face_len - 3 and local_u % step == 0:
                pillar_xz.add((px, pz))

    # Layer 0 礎石（y == base_y 連続接地）＋ Layer 1 外フレーム柱
    for px, pz in sorted(pillar_xz):
        volume.set(Vec3(px, building.base_y, pz), foundation_block, source_id=sid_foundation)
        for y in range(building.base_y + 1, top_y + 1):
            volume.set(Vec3(px, y, pz), pillar_block, source_id=sid_pillars)

    # Layer 1 階間胴差し梁（各階上端の w=+1 横梁）
    for story in building.stories:
        beam_y = story.base_y + story.height
        for (x, z), faces in sorted(outline.items()):
            if len(faces) != 1:
                continue
            face = faces[0]
            d = DIRECTIONS[face]
            bx, bz = x + d.x, z + d.z
            if (bx, bz) in outline or (bx, bz) in pillar_xz:
                continue
            pos = Vec3(bx, beam_y, bz)
            if pos in blocked_cells:
                continue
            beam = beam_x if face in ("north", "south") else beam_z
            volume.set(pos, beam, source_id=sid_beams)

    return {sid_foundation, sid_pillars, sid_beams}


def _recommended_window_size(
    part_type: str,
    face_width: int,
    wall_height: int,
    catalog_parts: Mapping[str, Any],
) -> tuple[int, int]:
    spec = catalog_parts.get(part_type, {})
    min_w, min_h = (int(spec.get("minSize", [1, 1])[0]), int(spec.get("minSize", [1, 1])[1]))
    def_w, def_h = (int(spec.get("defaultSize", [min_w, min_h])[0]), int(spec.get("defaultSize", [min_w, min_h])[1]))

    if part_type == "opening.shuttered_window":
        if wall_height >= 4 and face_width >= 9:
            rec_w, rec_h = 5, 4
        elif wall_height >= 4 and face_width >= 7:
            rec_w, rec_h = 4, 4
        elif wall_height >= 3 and face_width >= 5:
            rec_w, rec_h = 3, 3
        else:
            rec_w, rec_h = def_w, def_h
    elif part_type == "opening.recessed_window":
        if wall_height >= 4 and face_width >= 7:
            rec_w, rec_h = 3, 3
        else:
            rec_w, rec_h = def_w, def_h
    elif part_type == "opening.arch_window":
        if wall_height >= 5 and face_width >= 9:
            rec_w, rec_h = 5, 4
        else:
            rec_w, rec_h = def_w, def_h
    else:
        rec_w, rec_h = def_w, def_h

    max_w = max(min_w, face_width - 2)
    max_h = max(min_h, wall_height)
    return (max(min_w, min(rec_w, max_w)), max(min_h, min(rec_h, max_h)))


def apply_and_check_proportions(
    building: NormalizedBuilding,
    spec: CompositionSpec,
    catalog: Mapping[str, Any] | None = None,
) -> tuple[NormalizedBuilding, list[CompileNotice]]:
    """B2: プロポーション・スケール規則の自動適用（サイズ・垂直整列）と 4 種診断通知を返す。"""
    if not spec.enabled:
        return building, []

    resolved_catalog = catalog if catalog is not None else load_parts_catalog()
    catalog_parts = resolved_catalog.get("parts", {})
    notices: list[CompileNotice] = []

    updated_stories: list[NormalizedStory] = []
    # 階ごとの (host -> [(center_u, eff_w)]) を記録して垂直整列・ズレ診断に用いる
    story_openings_by_host: list[dict[str, list[tuple[float, int]]]] = []

    for story_idx, story in enumerate(building.stories):
        wall_h = max(1, story.height - 1)
        prev_by_host = story_openings_by_host[story_idx - 1] if story_idx > 0 else {}
        used_prev_indices: dict[str, set[int]] = {h: set() for h in CARDINAL_HOSTS}

        new_parts: list[NormalizedPart] = []
        current_by_host: dict[str, list[tuple[float, int]]] = {h: [] for h in CARDINAL_HOSTS}

        for part in story.parts:
            cur = part
            if cur.host in CARDINAL_HOSTS and cur.part_type.startswith("opening."):
                face_w, _ = wall_host_span(cur.host, building.size, wall_h)
                is_window = "window" in cur.part_type

                if spec.auto_size_openings and is_window and cur.size is None:
                    rec_size = _recommended_window_size(cur.part_type, face_w, wall_h, catalog_parts)
                    cur = replace(cur, size=rec_size)

                eff_w, eff_h = _effective_part_size(cur, (face_w, wall_h), catalog_parts)

                if spec.auto_align_openings and story_idx > 0 and cur.u is None:
                    lower_list = prev_by_host.get(cur.host, [])
                    for idx, (lower_center, _lw) in enumerate(lower_list):
                        if idx not in used_prev_indices[cur.host]:
                            used_prev_indices[cur.host].add(idx)
                            aligned_u = int(round(lower_center - eff_w / 2.0))
                            aligned_u = max(1, min(aligned_u, max(1, face_w - eff_w - 1)))
                            cur = replace(cur, u=aligned_u)
                            break

                eff_u = _effective_part_u(cur, face_w, eff_w)
                center_u = eff_u + eff_w / 2.0
                current_by_host[cur.host].append((center_u, eff_w))

                # 診断 1: 広壁に対する極小窓（PROPORTION_WINDOW_SCALE）
                if is_window and wall_h >= 4 and face_w >= 7 and eff_w <= 3 and eff_h <= 3:
                    notices.append(
                        CompileNotice(
                            code="PROPORTION_WINDOW_SCALE",
                            source_id=cur.source_id,
                            message=(
                                f"壁面寸法 [{face_w}x{wall_h}] に対して窓 {cur.part_type} の"
                                f"寸法 [{eff_w}x{eff_h}] が過小です（推奨 4x4 以上）。"
                            ),
                        )
                    )

                # 診断 2: 上下階開口の垂直ズレ（PROPORTION_VERTICAL_MISALIGNMENT）
                if story_idx > 0:
                    lower_list = prev_by_host.get(cur.host, [])
                    if lower_list:
                        min_diff = min(abs(center_u - lc) for lc, _ in lower_list)
                        if min_diff >= 1.0:
                            notices.append(
                                CompileNotice(
                                    code="PROPORTION_VERTICAL_MISALIGNMENT",
                                    source_id=cur.source_id,
                                    message=(
                                        f"{cur.host} 面の上下階開口中心が {min_diff:.1f} マスずれています。"
                                    ),
                                )
                            )

            new_parts.append(cur)

        # 診断 4: 壁面開口率超過（PROPORTION_OPENING_RATIO）
        for face in CARDINAL_HOSTS:
            face_w, _ = wall_host_span(face, building.size, wall_h)
            inner_w = max(1, face_w - 2) if face_w > 2 else face_w
            wall_area = max(1, inner_w * wall_h)
            opening_area = 0
            for p in new_parts:
                if p.host == face and p.part_type.startswith("opening."):
                    ew, eh = _effective_part_size(p, (face_w, wall_h), catalog_parts)
                    # shuttered_window の両端列は外壁上の鎧戸であり、壁面開口は内側 ew-2 列
                    carved_w = max(1, ew - 2) if p.part_type == "opening.shuttered_window" else ew
                    opening_area += carved_w * eh
            ratio = opening_area / wall_area
            if ratio > spec.max_opening_ratio + 1e-9:
                notices.append(
                    CompileNotice(
                        code="PROPORTION_OPENING_RATIO",
                        source_id=f"{story.source_id}.walls.{face}",
                        message=(
                            f"{face} 面の開口率 {ratio:.2f} が上限 {spec.max_opening_ratio:.2f} を超過しています。"
                        ),
                    )
                )

        story_openings_by_host.append(current_by_host)
        updated_stories.append(replace(story, parts=tuple(new_parts)))

    # 診断 3: ドーマー幅・高さ過大（PROPORTION_DORMER_DOMINANCE）
    if building.roof is not None and building.roof.dormers:
        roof = building.roof
        roof_span = building.size[1] if roof.axis == "x" else building.size[0]
        roof_rise = max(1, (roof_span // 2) + roof.overhang)
        for idx, d in enumerate(roof.dormers, start=1):
            d_id = str(d.get("dormerId", f"dormer_{idx}"))
            d_face = str(d.get("face", "south"))
            d_width = int(d.get("width", 3))
            d_win_h = int(d.get("windowHeight", 2))
            face_span = building.size[0] if d_face in ("north", "south") else building.size[1]
            if d_width > face_span * 0.5 or (d_win_h + 2) > roof_rise:
                notices.append(
                    CompileNotice(
                        code="PROPORTION_DORMER_DOMINANCE",
                        source_id=f"{roof.source_id}.{d_id}",
                        message=(
                            f"ドーマー {d_id}（幅 {d_width}, 窓高 {d_win_h}）が"
                            f"主棟（面幅 {face_span}, 屋根立上り {roof_rise}）に対して過大です。"
                        ),
                    )
                )

    updated_building = replace(building, stories=tuple(updated_stories))
    return updated_building, notices


def _normalize_id(block_id: str) -> str:
    base = BlockState.parse(block_id).id
    return base if ":" in base else f"minecraft:{base}"


def _resolve_block_oklab_and_shape(
    block_id: str,
    index: BlockIndex,
) -> tuple[tuple[float, float, float], str] | None:
    full_id = _normalize_id(block_id)
    rec = index.get(full_id)
    if rec is not None and rec.face_oklab.get("side") is not None:
        return (rec.face_oklab["side"], rec.shape)

    path = full_id.partition(":")[2]
    shape, base = _shape_and_base(path)
    # _log / _wood は対応する planks を代替参照
    if path.endswith("_log"):
        base_candidates = (f"minecraft:{path[:-4]}_planks", f"minecraft:{path[:-4]}")
    elif path.endswith("_wood"):
        base_candidates = (f"minecraft:{path[:-5]}_planks", f"minecraft:{path[:-5]}")
    else:
        base_candidates = (
            f"minecraft:{base}_planks",
            f"minecraft:{base}",
            f"minecraft:{base}s",
            f"minecraft:{base}_bricks",
        )

    for cand_id in base_candidates:
        cand_rec = index.get(cand_id)
        if cand_rec is not None and cand_rec.face_oklab.get("side") is not None:
            return (cand_rec.face_oklab["side"], shape)
    return None


def _suggest_contrasting_blocks(
    ref_lab: tuple[float, float, float],
    target_id: str,
    target_shape: str,
    spec: CompositionSpec,
    index: BlockIndex,
) -> list[str]:
    candidates = index.search(
        SearchQuery(
            shapes=(target_shape,),
            allow_translucent=False,
            limit=30,
        )
    )
    scored: list[tuple[float, str]] = []
    for cand in candidates:
        if cand.block_id == target_id or cand.median_oklab is None:
            continue
        dl = abs(cand.median_oklab[0] - ref_lab[0])
        de = oklab_distance(cand.median_oklab, ref_lab)
        if dl >= spec.min_delta_l or de >= spec.min_delta_e:
            scored.append((dl + de, cand.block_id))

    if scored:
        scored.sort(key=lambda item: (-item[0], item[1]))
        return [bid for _, bid in scored[:3]]

    # 代表インデックスに同形状候補が不足する場合（例: door / stairs）は full ブロックから同形状派生を提案
    suffix = _SHAPE_SUFFIX_MAP.get(target_shape)
    if suffix is None:
        return []

    target_mat = _material(target_id.partition(":")[2], set())
    full_cands = index.search(
        SearchQuery(
            shapes=("full",),
            materials=(target_mat,) if target_mat in ("wood", "stone", "brick") else None,
            allow_translucent=False,
            limit=30,
        )
    )
    derived: list[tuple[float, str]] = []
    seen: set[str] = {target_id}
    for cand in full_cands:
        if cand.median_oklab is None:
            continue
        dl = abs(cand.median_oklab[0] - ref_lab[0])
        de = oklab_distance(cand.median_oklab, ref_lab)
        if dl < spec.min_delta_l and de < spec.min_delta_e:
            continue
        p = cand.block_id.partition(":")[2]
        if p.endswith("_planks"):
            stem = p[:-7]
        elif p.endswith("_bricks"):
            stem = p[:-1]
        else:
            stem = p
        derived_id = f"minecraft:{stem}{suffix}"
        if derived_id in seen:
            continue
        seen.add(derived_id)
        derived.append((dl + de, derived_id))

    derived.sort(key=lambda item: (-item[0], item[1]))
    return [bid for _, bid in derived[:3]]


def check_material_contrast(
    building: NormalizedBuilding,
    spec: CompositionSpec,
    *,
    block_index: BlockIndex | None = None,
) -> list[CompileNotice]:
    """B3: OKLab 明度差・知覚距離で低コントラストな材質ペアを検出し、同形状対比候補を提案する。"""
    if not spec.enabled:
        return []

    index = block_index if block_index is not None else representative_block_index()

    wall_roles: dict[str, str] = dict(building.roles)
    if building.stories:
        wall_roles.update(building.stories[0].roles)
    roof_roles: dict[str, str] = dict(wall_roles)
    if building.roof is not None:
        roof_roles.update(building.roof.roles)

    notices: list[CompileNotice] = []
    for role_a, role_b in _CONTRAST_PAIRS:
        role_map = roof_roles if role_a == "gable_wall" else wall_roles
        raw_a = role_map.get(role_a)
        raw_b = role_map.get(role_b)
        if not raw_a or not raw_b:
            continue
        # 間接ロール参照を 1 段解決
        raw_a = role_map.get(raw_a, raw_a)
        raw_b = role_map.get(raw_b, raw_b)

        id_a = _normalize_id(raw_a)
        id_b = _normalize_id(raw_b)
        info_a = _resolve_block_oklab_and_shape(id_a, index)
        info_b = _resolve_block_oklab_and_shape(id_b, index)
        if info_a is None or info_b is None:
            continue

        lab_a, _shape_a = info_a
        lab_b, shape_b = info_b
        delta_l = abs(lab_a[0] - lab_b[0])
        delta_e = oklab_distance(lab_a, lab_b)
        if delta_l < spec.min_delta_l and delta_e < spec.min_delta_e:
            suggestions = _suggest_contrasting_blocks(lab_a, id_b, shape_b, spec, index)
            sug_text = f" 推奨対比候補: {', '.join(suggestions)}" if suggestions else ""
            notices.append(
                CompileNotice(
                    code="LOW_MATERIAL_CONTRAST",
                    source_id=f"{building.source_id}.roles.{role_b}",
                    message=(
                        f"ロール {role_a} ({id_a}) と {role_b} ({id_b}) の明度・知覚コントラストが不足しています "
                        f"(|ΔL|={delta_l:.3f} < {spec.min_delta_l:.2f}, ΔE={delta_e:.3f} < {spec.min_delta_e:.2f})。"
                        f"{sug_text}"
                    ),
                )
            )

    return notices


def _place_local(
    volume: BlockVolume,
    frame: LocalFrame,
    u: int,
    v: int,
    w: int,
    state: BlockState,
    source_id: str,
) -> Vec3:
    pos = frame.to_world(u, v, w)
    volume.set(pos, frame.transform_state(state), source_id=source_id)
    return pos


def _derive_stair_for_block(block: BlockState, fallback_roles: Mapping[str, str]) -> BlockState:
    path = block.id.partition(":")[2]
    if path.endswith("_bricks"):
        return BlockState.parse(f"minecraft:{path[:-1]}_stairs")
    if path.endswith("_planks"):
        return BlockState.parse(f"minecraft:{path[:-7]}_stairs")
    if path in ("cobblestone", "stone", "andesite", "diorite", "granite", "bricks"):
        stem = "brick" if path == "bricks" else path
        return BlockState.parse(f"minecraft:{stem}_stairs")
    return resolve_role_block(fallback_roles, "trim_stairs", "minecraft:stone_brick_stairs")


def _compile_plinth(
    volume: BlockVolume,
    building: NormalizedBuilding,
    plinth: PlinthSpec,
    blocked_cells: set[Vec3],
) -> None:
    plinth_full = resolve_role_block(building.roles, plinth.role, "minecraft:stone_bricks")
    wt_base = _derive_stair_for_block(plinth_full, building.roles)
    water_table = wt_base.with_defaults({"facing": "north", "half": "bottom", "shape": "straight"})
    step_slab = resolve_role_block(
        building.roles, "door_step", "minecraft:stone_brick_slab", type="bottom"
    )

    sid_foundation = f"{building.source_id}.foundation"
    sid_plinth = f"{building.source_id}.plinth"

    entry_front = (
        building.entry_anchor + DIRECTIONS[building.facing]
        if building.facing in CARDINAL_HOSTS
        else None
    )
    entry_xz = (entry_front.x, entry_front.z) if entry_front is not None else None

    for face in CARDINAL_HOSTS:
        frame = make_wall_frame(face, building.origin, building.size, building.base_y)
        face_w, _ = wall_host_span(face, building.size, 1)
        for u in range(face_w):
            base_pos = frame.to_world(u, 0, 1)
            if (base_pos.x, base_pos.z) == entry_xz:
                _place_local(volume, frame, u, 0, 1, step_slab, sid_foundation)
                continue

            if plinth.height <= 1:
                block = water_table if plinth.water_table else plinth_full
                _place_local(volume, frame, u, 0, 1, block, sid_foundation)
            else:
                _place_local(volume, frame, u, 0, 1, plinth_full, sid_foundation)
                for v in range(1, plinth.height):
                    pos = frame.to_world(u, v, 1)
                    if pos in blocked_cells:
                        continue
                    is_top = v == plinth.height - 1
                    block = water_table if (is_top and plinth.water_table) else plinth_full
                    _place_local(volume, frame, u, v, 1, block, sid_plinth)


def _compile_lean_to(
    volume: BlockVolume,
    building: NormalizedBuilding,
    mass: SecondaryMassSpec,
    frame: LocalFrame,
    u0: int,
    m_width: int,
    m_depth: int,
    m_height: int,
    stage_filter: str,
) -> None:
    sid_foundation = f"{building.source_id}.foundation"
    sid_mass = f"{building.source_id}.mass.{mass.id}"
    sid_roof = f"{building.source_id}.mass.{mass.id}.roof"

    foundation_block = resolve_role_block(building.roles, "foundation", "minecraft:stone_bricks")
    floor_block = resolve_role_block(building.roles, "floor", "minecraft:oak_planks")
    pillar_block = resolve_role_block(building.roles, "pillar", "minecraft:oak_log", axis="y")
    wall_block = resolve_role_block(building.roles, "wall", "minecraft:oak_planks")
    beam_block = resolve_role_block(building.roles, "beam", "minecraft:oak_log", axis="x")

    if stage_filter == "structural_frame":
        for u in range(u0, u0 + m_width):
            for w in range(1, m_depth + 1):
                is_edge = u in (u0, u0 + m_width - 1) or w == m_depth
                _place_local(
                    volume,
                    frame,
                    u,
                    0,
                    w,
                    foundation_block if is_edge else floor_block,
                    sid_foundation,
                )
        for u in (u0, u0 + m_width - 1):
            for v in range(1, m_height + 1):
                _place_local(volume, frame, u, v, m_depth, pillar_block, sid_mass)
        return

    if stage_filter != "envelope_roof":
        return

    # 側面壁・前面壁・前桁梁
    for v in range(1, m_height):
        for w in range(1, m_depth):
            _place_local(volume, frame, u0, v, w, wall_block, sid_mass)
            _place_local(volume, frame, u0 + m_width - 1, v, w, wall_block, sid_mass)
        for u in range(u0 + 1, u0 + m_width - 1):
            _place_local(volume, frame, u, v, m_depth, wall_block, sid_mass)

    for u in range(u0 + 1, u0 + m_width - 1):
        _place_local(volume, frame, u, m_height, m_depth, beam_block, sid_mass)
    for w in range(1, m_depth):
        _place_local(volume, frame, u0, m_height, w, wall_block, sid_mass)
        _place_local(volume, frame, u0 + m_width - 1, m_height, w, wall_block, sid_mass)

    # 片流れ裏打ち屋根（w=m_depth が軒、w=1 が主棟壁接合側）
    roof_stairs = resolve_role_block(
        building.roles,
        "roof_stairs",
        "minecraft:spruce_stairs",
        facing="north",
        half="bottom",
        shape="straight",
    )
    roof_backing = resolve_role_block(
        building.roles,
        "roof_backing",
        "minecraft:spruce_stairs",
        facing="south",
        half="top",
        shape="straight",
    )
    roof_slab_bot = resolve_role_block(
        building.roles, "roof_ridge_cap", "minecraft:spruce_slab", type="bottom"
    )
    roof_slab_top = resolve_role_block(
        building.roles, "roof_ridge_cap", "minecraft:spruce_slab", type="top"
    )
    from worldforge.ir.compound_roof import resolve_roof_surface_full

    backing_full = resolve_role_block(
        building.roles, "roof_backing_full", "minecraft:spruce_planks"
    )
    surface_full = resolve_roof_surface_full(building.roles, backing_full)

    for w in range(1, m_depth + 1):
        step_from_eave = m_depth - w
        if mass.roof_pitch == "shallow":
            roof_v_lo = m_height + 1 + (step_from_eave // 2)
            roof_v_hi = roof_v_lo
            roof_block = roof_slab_top if (step_from_eave % 2 == 1) else roof_slab_bot
            is_double = False
        elif mass.roof_pitch == "steep":
            roof_v_lo = m_height + 1 + step_from_eave * 2
            roof_v_hi = roof_v_lo + 1
            roof_block = roof_stairs
            is_double = True
        else:
            roof_v_lo = m_height + 1 + step_from_eave
            roof_v_hi = roof_v_lo
            roof_block = roof_stairs
            is_double = False

        for u in range(u0, u0 + m_width):
            # 妻側壁の三角充填・内側裏打ち
            for fill_v in range(m_height + 1, roof_v_lo):
                if u in (u0, u0 + m_width - 1):
                    _place_local(volume, frame, u, fill_v, w, wall_block, sid_roof)
                elif fill_v == roof_v_lo - 1:
                    _place_local(volume, frame, u, fill_v, w, roof_backing, sid_roof)
            if is_double:
                _place_local(volume, frame, u, roof_v_lo, w, surface_full, sid_roof)
                _place_local(volume, frame, u, roof_v_hi, w, roof_block, sid_roof)
            else:
                _place_local(volume, frame, u, roof_v_lo, w, roof_block, sid_roof)


def _compile_porch(
    volume: BlockVolume,
    building: NormalizedBuilding,
    mass: SecondaryMassSpec,
    frame: LocalFrame,
    u0: int,
    m_width: int,
    m_depth: int,
    m_height: int,
    stage_filter: str,
) -> list[ClearanceReservation]:
    if m_height < 3:
        raise WorldForgeError(f"porch の height は 3 以上が必要です: {m_height}")
    sid_foundation = f"{building.source_id}.foundation"
    sid_mass = f"{building.source_id}.mass.{mass.id}"
    sid_roof = f"{building.source_id}.mass.{mass.id}.roof"

    foundation_block = resolve_role_block(building.roles, "foundation", "minecraft:stone_bricks")
    floor_block = resolve_role_block(building.roles, "floor", "minecraft:oak_planks")
    post_block = resolve_role_block(building.roles, "portico_post", "minecraft:oak_fence")
    col_base = resolve_role_block(building.roles, "column_base", "minecraft:stone_bricks")
    beam_u = resolve_role_block(building.roles, "beam", "minecraft:oak_log", axis="x")
    beam_w = resolve_role_block(building.roles, "beam", "minecraft:oak_log", axis="z")

    if stage_filter == "structural_frame":
        # 接地デッキ
        for u in range(u0, u0 + m_width):
            for w in range(1, m_depth + 1):
                is_edge = u in (u0, u0 + m_width - 1) or w == m_depth
                _place_local(
                    volume,
                    frame,
                    u,
                    0,
                    w,
                    foundation_block if is_edge else floor_block,
                    sid_foundation,
                )
        # 前縁細身柱（w = m_depth の左右端）
        for u in (u0, u0 + m_width - 1):
            _place_local(volume, frame, u, 1, m_depth, col_base, sid_mass)
            for v in range(2, m_height):
                _place_local(volume, frame, u, v, m_depth, post_block, sid_mass)
        # 桁梁（前縁＋左右側繋ぎ梁）
        for u in range(u0, u0 + m_width):
            _place_local(volume, frame, u, m_height, m_depth, beam_u, sid_mass)
        for w in range(1, m_depth):
            _place_local(volume, frame, u0, m_height, w, beam_w, sid_mass)
            _place_local(volume, frame, u0 + m_width - 1, m_height, w, beam_w, sid_mass)

        if m_width >= 3:
            return [
                ClearanceReservation(
                    owner_id=sid_mass,
                    kind="porch_entry",
                    bounds=frame.to_world_aabb(
                        (u0 + 1, u0 + m_width - 2),
                        (1, 2),
                        (1, m_depth),
                    ),
                )
            ]
        return []

    if stage_filter != "envelope_roof":
        return []

    # 切妻ペディメント屋根
    roof_left = resolve_role_block(
        building.roles,
        "roof_stairs",
        "minecraft:spruce_stairs",
        facing="east",
        half="bottom",
        shape="straight",
    )
    roof_right = resolve_role_block(
        building.roles,
        "roof_stairs",
        "minecraft:spruce_stairs",
        facing="west",
        half="bottom",
        shape="straight",
    )
    roof_cap = resolve_role_block(
        building.roles, "roof_ridge_cap", "minecraft:spruce_slab", type="bottom"
    )
    gable_fill = resolve_role_block(building.roles, "gable_wall", "minecraft:oak_planks")
    half_w = m_width // 2
    is_odd = (m_width % 2) == 1

    for w in range(1, m_depth + 1):
        for i in range(m_width):
            u = u0 + i
            dist = min(i, m_width - 1 - i)
            rv = m_height + 1 + dist
            # 裏打ち（妻充填・中間桁支持）
            for fv in range(m_height + 1, rv):
                _place_local(volume, frame, u, fv, w, gable_fill, sid_roof)
            if is_odd and i == half_w:
                _place_local(volume, frame, u, rv, w, roof_cap, sid_roof)
            elif i < half_w:
                _place_local(volume, frame, u, rv, w, roof_left, sid_roof)
            else:
                _place_local(volume, frame, u, rv, w, roof_right, sid_roof)

    return []


def _compile_bay_projection(
    volume: BlockVolume,
    building: NormalizedBuilding,
    mass: SecondaryMassSpec,
    frame: LocalFrame,
    u0: int,
    m_width: int,
    m_depth: int,
    m_height: int,
    stage_filter: str,
) -> None:
    if m_depth < 1 or m_depth > 2:
        raise WorldForgeError(f"bay_projection の depth は 1〜2 の範囲が必要です: {m_depth}")
    sid_mass = f"{building.source_id}.mass.{mass.id}"
    sid_roof = f"{building.source_id}.mass.{mass.id}.roof"
    eff_depth = m_depth

    corbel = resolve_role_block(
        building.roles,
        "corbel_stairs",
        "minecraft:oak_stairs",
        facing="north",
        half="top",
        shape="straight",
    )
    wall_block = resolve_role_block(building.roles, "wall", "minecraft:oak_planks")
    glazing_raw = resolve_role_block(building.roles, "glazing", "minecraft:glass_pane")
    is_pane = glazing_raw.id.endswith("_pane") or glazing_raw.id == "minecraft:iron_bars"
    front_glazing = (
        glazing_raw.with_defaults({"east": "true", "west": "true", "north": "false", "south": "false"})
        if is_pane
        else glazing_raw
    )
    side_glazing = (
        glazing_raw.with_defaults({"north": "true", "south": "true", "east": "false", "west": "false"})
        if is_pane
        else glazing_raw
    )
    roof_slab = resolve_role_block(
        building.roles, "roof_ridge_cap", "minecraft:spruce_slab", type="bottom"
    )

    if stage_filter == "structural_frame":
        # 下部持ち送り階段（v=1 に配置し主棟壁 w=0 と全面接触）
        for u in range(u0, u0 + m_width):
            for w in range(1, eff_depth + 1):
                _place_local(volume, frame, u, 1, w, corbel, sid_mass)
        return

    if stage_filter != "envelope_roof":
        return

    top_win_v = max(3, m_height)
    # 3 面窓枠（左右コーナー柱＋前面・側面ガラス）
    for v in range(2, top_win_v):
        _place_local(volume, frame, u0, v, eff_depth, wall_block, sid_mass)
        _place_local(volume, frame, u0 + m_width - 1, v, eff_depth, wall_block, sid_mass)
        for u in range(u0 + 1, u0 + m_width - 1):
            _place_local(volume, frame, u, v, eff_depth, front_glazing, sid_mass)
        for w in range(1, eff_depth):
            _place_local(volume, frame, u0, v, w, side_glazing, sid_mass)
            _place_local(volume, frame, u0 + m_width - 1, v, w, side_glazing, sid_mass)

    # 上部まぐさ＋小庇屋根
    for u in range(u0, u0 + m_width):
        for w in range(1, eff_depth + 1):
            _place_local(volume, frame, u, top_win_v, w, wall_block, sid_mass)
            _place_local(volume, frame, u, top_win_v + 1, w, roof_slab, sid_roof)


def _resolve_roof_peak_y(volume: BlockVolume, building: NormalizedBuilding) -> int:
    """実際に配置された屋根セルの最高 y（未配置時は eval_roof_rise + 推奨軒長から算出）を返す。"""
    roof_prefix = (
        f"{building.roof.source_id}."
        if building.roof is not None
        else f"{building.source_id}.roof."
    )
    roof_exact = (
        building.roof.source_id
        if building.roof is not None
        else f"{building.source_id}.roof"
    )
    actual_peak: int | None = None
    for pos, _state in volume:
        sid = volume.source_id_at(pos)
        if sid is not None and (sid == roof_exact or sid.startswith(roof_prefix)):
            if actual_peak is None or pos.y > actual_peak:
                actual_peak = pos.y
    if actual_peak is not None:
        return actual_peak

    if building.roof is not None:
        from worldforge.ir.compound_roof import eval_roof_rise

        roof = building.roof
        span = building.size[1] if roof.axis == "x" else building.size[0]
        oh = recommended_roof_overhang(building)
        steps = ((span - 1) // 2 + oh) if (span % 2 == 1) else (span // 2 + oh)
        if steps > 0:
            y_off, rk = eval_roof_rise(
                steps - 1,
                steps,
                pitch=roof.pitch,  # type: ignore[arg-type]
                profile=roof.profile,  # type: ignore[arg-type]
            )
            peak = roof.base_y + y_off + (1 if rk == "double_step" else 0)
            return peak + (1 if roof.ridge_style != "compact_slab" else 0)
        return roof.base_y
    if building.stories:
        return building.stories[-1].base_y + building.stories[-1].height
    return building.base_y + 4


def _compile_chimney(
    volume: BlockVolume,
    building: NormalizedBuilding,
    chimney: ChimneySpec,
    stage_filter: str,
) -> None:
    sid_foundation = f"{building.source_id}.foundation"
    sid_chimney = f"{building.source_id}.chimney.{chimney.id}"

    chimney_block = resolve_role_block(building.roles, chimney.role, "minecraft:stone_bricks")
    cap_slab = resolve_role_block(
        building.roles, "hearth_slab", "minecraft:stone_brick_slab", type="bottom"
    )
    c_width = max(1, chimney.width)

    if chimney.face == "interior":
        ox, oz = building.origin
        bw, bd = building.size
        cx = ox + (chimney.u if chimney.u is not None else bw // 2)
        cx = max(ox + 1, min(cx, max(ox + 1, ox + bw - 1 - c_width)))
        cz = oz + bd // 2
        shaft_xz = [(cx + i, cz) for i in range(c_width)]
    else:
        frame = make_wall_frame(chimney.face, building.origin, building.size, building.base_y)
        face_w, _ = wall_host_span(chimney.face, building.size, 1)
        u0 = chimney.u if chimney.u is not None else face_w // 2
        u0 = max(1, min(u0, max(1, face_w - 1 - c_width)))
        shaft_xz = [
            (frame.to_world(u0 + i, 0, 1).x, frame.to_world(u0 + i, 0, 1).z)
            for i in range(c_width)
        ]

    if stage_filter == "structural_frame":
        for x, z in shaft_xz:
            volume.set(Vec3(x, building.base_y, z), chimney_block, source_id=sid_foundation)
        return

    if stage_filter != "envelope_roof":
        return

    peak_y = _resolve_roof_peak_y(volume, building)
    top_y = peak_y + max(1, chimney.top_offset)
    for x, z in shaft_xz:
        for y in range(building.base_y + 1, top_y):
            volume.set(Vec3(x, y, z), chimney_block, source_id=sid_chimney)
        volume.set(Vec3(x, top_y, z), cap_slab, source_id=sid_chimney)


def compile_building_masses_and_chimneys(
    volume: BlockVolume,
    building: NormalizedBuilding,
    *,
    stage_filter: str,
) -> tuple[list[ClearanceReservation], list[CompileNotice]]:
    """B4: 基壇水切り・副ボリューム（下屋/ポーチ/出窓ベイ）・屋根貫通煙突を展開する。"""
    if stage_filter not in ("structural_frame", "envelope_roof"):
        return [], []

    clearances: list[ClearanceReservation] = []
    notices: list[CompileNotice] = []
    catalog_parts = load_parts_catalog().get("parts", {})
    _blocked_xz, blocked_cells = _collect_opening_exterior_masks(building, catalog_parts)

    if stage_filter == "structural_frame" and building.plinth is not None:
        _compile_plinth(volume, building, building.plinth, blocked_cells)

    story0_h = building.stories[0].height if building.stories else 4
    for mass in building.secondary_masses:
        frame = make_wall_frame(mass.attach_face, building.origin, building.size, building.base_y)
        face_w, _ = wall_host_span(mass.attach_face, building.size, 1)
        if mass.width < 3 or mass.width > face_w:
            raise WorldForgeError(
                f"secondaryMass {mass.id!r} の width は 3..{face_w} の範囲が必要です: {mass.width}"
            )
        if mass.depth < 1:
            raise WorldForgeError(f"secondaryMass {mass.id!r} の depth は 1 以上が必要です: {mass.depth}")
        m_width = mass.width
        m_depth = mass.depth
        u0 = mass.u_offset if mass.u_offset is not None else (face_w - m_width) // 2
        u0 = max(0, min(u0, face_w - m_width))
        m_height = mass.height if mass.height is not None else max(3, story0_h - 1)

        if mass.kind == "lean_to":
            _compile_lean_to(
                volume, building, mass, frame, u0, m_width, m_depth, m_height, stage_filter
            )
        elif mass.kind == "porch":
            clearances.extend(
                _compile_porch(
                    volume, building, mass, frame, u0, m_width, m_depth, m_height, stage_filter
                )
            )
        elif mass.kind == "bay_projection":
            _compile_bay_projection(
                volume, building, mass, frame, u0, m_width, m_depth, m_height, stage_filter
            )
        else:
            raise WorldForgeError(f"未対応の副ボリューム種別です: {mass.kind!r}")

    for chimney in building.chimneys:
        _compile_chimney(volume, building, chimney, stage_filter)

    return clearances, notices


# ---------------------------------------------------------------------------
# 段階5: ファサード統合評価 API（開口率・OKLab対比・同一ロール層内混色・ドーマー/破風/小物）
# ---------------------------------------------------------------------------

_FACADE_AIR_IDS: frozenset[str] = frozenset(
    {"minecraft:air", "minecraft:cave_air", "minecraft:void_air"}
)
_FACADE_OPENING_SUFFIXES: tuple[str, ...] = ("_pane", "_door")
_FACADE_OPENING_NAMES: frozenset[str] = frozenset(
    {"glass", "tinted_glass", "iron_bars"}
)
_ROOF_SURFACE_ROLES: frozenset[str] = frozenset(
    {"roof", "roof_stairs", "roof_hip", "roof_valley", "roof_ridge", "roof_surface_full", "roof_slab"}
)
_ROOF_BACKING_ROLES: frozenset[str] = frozenset(
    {"roof_backing", "roof_backing_full", "roof_valley_backing"}
)
_FACADE_CONTRAST_PAIRS: tuple[tuple[str, str], ...] = (
    *_CONTRAST_PAIRS,
    ("wall", "roof_stairs"),
)


@dataclass(frozen=True, slots=True)
class FacadeElevationReport:
    """単一立面（north/south/east/west）の開口率・破風・ワンポイント小物整合レポート。"""

    face: str
    wall_area: int
    opening_area: int
    opening_ratio: float
    opening_ratio_ok: bool
    has_bargeboard: bool
    asymmetric_props_ok: bool
    max_story_opening_ratio: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "face": self.face,
            "wallArea": self.wall_area,
            "openingArea": self.opening_area,
            "openingRatio": round(self.opening_ratio, 4),
            "maxStoryOpeningRatio": round(self.max_story_opening_ratio, 4),
            "openingRatioOk": self.opening_ratio_ok,
            "hasBargeboard": self.has_bargeboard,
            "asymmetricPropsOk": self.asymmetric_props_ok,
        }


@dataclass(frozen=True, slots=True)
class FacadeContrastPairReport:
    """部位間 OKLab 明度差 |ΔL| / 知覚差 ΔE の対比評価結果。"""

    role_a: str
    role_b: str
    block_a: str
    block_b: str
    delta_l: float
    delta_e: float
    ok: bool
    story_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {
            "roleA": self.role_a,
            "roleB": self.role_b,
            "blockA": self.block_a,
            "blockB": self.block_b,
            "deltaL": round(self.delta_l, 4),
            "deltaE": round(self.delta_e, 4),
            "ok": self.ok,
        }
        if self.story_id is not None:
            result["storyId"] = self.story_id
        return result


@dataclass(frozen=True, slots=True)
class RoleLayerMixingSummary:
    """同一ロール・同一混色層内の全ペア混合適性サマリ。"""

    role: str
    block_ids: tuple[str, ...]
    compatible: bool
    min_score: float
    incompatible_pairs: tuple[tuple[str, str, tuple[str, ...]], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "role": self.role,
            "blockIds": list(self.block_ids),
            "compatible": self.compatible,
            "minScore": round(self.min_score, 4),
            "incompatiblePairs": [
                {"blockA": a, "blockB": b, "reasons": list(reasons)}
                for a, b, reasons in self.incompatible_pairs
            ],
        }


@dataclass(frozen=True, slots=True)
class BuildingFacadeEvaluation:
    """建物の全立面・複合屋根・ドーマー・破風・同一層混色・非対称小物の統合評価結果。"""

    building_id: str
    passed: bool
    elevations: tuple[FacadeElevationReport, ...]
    contrast_reports: tuple[FacadeContrastPairReport, ...]
    role_mixing_reports: tuple[RoleLayerMixingSummary, ...]
    roof_type: str | None
    dormers_ok: bool
    bargeboard_detected: bool
    asymmetric_props_ok: bool
    notices: tuple[CompileNotice, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "buildingId": self.building_id,
            "passed": self.passed,
            "elevations": [e.to_dict() for e in self.elevations],
            "contrastReports": [c.to_dict() for c in self.contrast_reports],
            "roleMixingReports": [m.to_dict() for m in self.role_mixing_reports],
            "roofType": self.roof_type,
            "dormersOk": self.dormers_ok,
            "bargeboardDetected": self.bargeboard_detected,
            "asymmetricPropsOk": self.asymmetric_props_ok,
            "notices": [n.to_dict() for n in self.notices],
        }


def _resolve_full_layer_block_id(block_id: str, index: BlockIndex) -> str | None:
    """混色層検査向けにフルブロックまたは階段/スラブの基底フルブロック ID を解決する。"""
    norm_id = _normalize_id(block_id)
    rec = index.get(norm_id)
    if rec is not None:
        if rec.shape == "full":
            return norm_id
        if rec.shape in ("stairs", "slab") and "full" in rec.family_variants:
            full_id = rec.family_variants["full"]
            if index.get(full_id) is not None:
                return full_id
        return None

    path = norm_id.partition(":")[2]
    shape, base = _shape_and_base(path)
    if shape not in ("full", "stairs", "slab"):
        return None
    for cand in (
        f"minecraft:{base}_planks",
        f"minecraft:{base}s",
        f"minecraft:{base}_bricks",
        f"minecraft:{base}_tiles",
        f"minecraft:{base}",
    ):
        cand_rec = index.get(cand)
        if cand_rec is not None and cand_rec.shape == "full":
            return cand
    return None


def _is_facade_solid_support(state: BlockState | None) -> bool:
    if state is None or state.id in _FACADE_AIR_IDS:
        return False
    name = state.id.partition(":")[2]
    return name not in ("water", "lava", "vine", "short_grass", "fern")


def _infer_face_for_pos(building: NormalizedBuilding, pos: Vec3) -> str | None:
    ox, oz = building.origin
    bw, bd = building.size
    x_min, x_max = ox, ox + bw - 1
    z_min, z_max = oz, oz + bd - 1
    if pos.z > z_max:
        return "south"
    if pos.z < z_min:
        return "north"
    if pos.x > x_max:
        return "east"
    if pos.x < x_min:
        return "west"
    return None


def _building_straight_wall_columns(
    building: NormalizedBuilding,
) -> dict[str, list[tuple[int, int]]]:
    """``compiler._building_outline`` と同一の翼フットプリント基準で実直線外壁列を算出する。"""
    from worldforge.ir.compound_roof import wing_footprint

    mask = wing_footprint(building_wings(building))
    by_face: dict[str, list[tuple[int, int]]] = {f: [] for f in CARDINAL_HOSTS}
    for x, z in sorted(mask):
        faces = tuple(
            face
            for face, dx, dz in (("north", 0, -1), ("south", 0, 1), ("west", -1, 0), ("east", 1, 0))
            if (x + dx, z + dz) not in mask
        )
        if len(faces) == 1:
            by_face[faces[0]].append((x, z))
    return by_face


def _is_opening_cell(state: BlockState | None) -> bool:
    if state is None or state.id in _FACADE_AIR_IDS:
        return True
    bname = state.id.partition(":")[2]
    return bname in _FACADE_OPENING_NAMES or bname.endswith(_FACADE_OPENING_SUFFIXES)


def _resolve_dormer_host_wing(
    wings: tuple[Any, ...],
    d_face: str,
    d_center_u: int,
    d_front_coord: int | None,
) -> Any:
    """ドーマー配置位置に対応するホスト wing を特定する。"""
    if d_face in ("north", "south"):
        candidates = [w for w in wings if w.x0 <= d_center_u <= w.x1] or list(wings)
        if d_front_coord is not None:
            edge = (lambda w: w.z1) if d_face == "south" else (lambda w: w.z0)
            return min(candidates, key=lambda w: (abs(edge(w) - d_front_coord), w.width))
        if d_face == "south":
            return max(candidates, key=lambda w: (w.z1, -w.width))
        return min(candidates, key=lambda w: (w.z0, w.width))

    candidates = [w for w in wings if w.z0 <= d_center_u <= w.z1] or list(wings)
    if d_front_coord is not None:
        edge = (lambda w: w.x1) if d_face == "east" else (lambda w: w.x0)
        return min(candidates, key=lambda w: (abs(edge(w) - d_front_coord), w.depth))
    if d_face == "east":
        return max(candidates, key=lambda w: (w.x1, -w.depth))
    return min(candidates, key=lambda w: (w.x0, w.depth))


def _resolve_wing_roof_rise(wing: Any, roof: Any, default_overhang: int) -> int:
    from worldforge.ir.compound_roof import eval_roof_rise

    w_axis = wing.resolved_axis(roof.axis)
    w_span = wing.depth if w_axis == "x" else wing.width
    oh = wing.overhang if wing.overhang is not None else default_overhang
    steps = ((w_span - 1) // 2 + oh) if (w_span % 2 == 1) else (w_span // 2 + oh)
    if steps <= 0:
        return 1
    w_pitch = wing.pitch if wing.pitch is not None else roof.pitch
    y_off, rk = eval_roof_rise(steps - 1, steps, pitch=w_pitch, profile=roof.profile)
    return max(1, y_off + (1 if rk == "double_step" else 0) + 1)


def evaluate_building_facades(
    volume: BlockVolume,
    building: NormalizedBuilding,
    *,
    block_index: BlockIndex | None = None,
) -> BuildingFacadeEvaluation:
    """建物の各立面・複合屋根・ドーマー・破風・同一層混色・非対称小物を分離評価する。

    - (a) 実開口率: 実外周壁セルから立面全体および階別上限を分離評価
    - (b) 部位間 OKLab 明度差 ``|ΔL|`` / 知覚差 ``ΔE``: 全階の壁材とトリム/柱/扉/屋根を評価
    - (c) 同一ロール・同一混色層（階別・部位別）内の ``validate_layer_group_mixing`` 検査
    - (d) 非対称ワンポイント装飾のクリアランス・支持整合、破風実配置、および過大ドーマー検出
    """
    index = block_index if block_index is not None else representative_block_index()
    spec = (
        building.composition
        if (building.composition is not None and building.composition.enabled)
        else CompositionSpec(enabled=True)
    )
    notices: list[CompileNotice] = []
    b_prefix = f"{building.source_id}."
    sorted_stories = tuple(sorted(building.stories, key=lambda s: len(s.source_id), reverse=True))

    roof = building.roof
    gable_faces: tuple[str, ...] = ()
    bargeboard_part_sids: set[str] = set()
    dormer_sids: tuple[str, ...] = ()
    if roof is not None:
        gable_faces = ("west", "east") if roof.axis == "x" else ("north", "south")
        bargeboard_part_sids = {
            rp.source_id for rp in roof.parts if rp.part_type == "eave.backed_bargeboard"
        }
        dormer_sids = tuple(
            f"{roof.source_id}.{d.get('dormerId', f'dormer_{idx}')}"
            for idx, d in enumerate(roof.dormers, start=1)
        )

    # --- ボリューム 1 パス走査: 階別・部位別混色層収集 + 破風実配置/小物セル/母屋屋根最高点 ---
    bargeboard_faces: set[str] = set()
    blocks_by_layer: dict[str, list[str]] = {}
    prop_cells: list[tuple[Vec3, BlockState, str]] = []
    main_roof_peak: int | None = None
    roof_exact = roof.source_id if roof is not None else None
    roof_prefix = f"{roof.source_id}." if roof is not None else None

    for pos, state in volume:
        sid = volume.source_id_at(pos)
        if sid is None or (sid != building.source_id and not sid.startswith(b_prefix)):
            continue
        if state.id in _FACADE_AIR_IDS:
            continue

        # 破風の実配置セルを確認（IR 宣言のみでは検出済みと扱わない）
        if ".bargeboard" in sid or sid in bargeboard_part_sids:
            inferred = _infer_face_for_pos(building, pos)
            if inferred is not None:
                bargeboard_faces.add(inferred)
            elif gable_faces:
                bargeboard_faces.update(gable_faces)

        # ドーマー自身を除外した母屋屋根の実測最高点
        if roof_exact is not None and (sid == roof_exact or (roof_prefix is not None and sid.startswith(roof_prefix))):
            is_dormer_cell = ".dormer" in sid or any(
                sid == d_sid or sid.startswith(f"{d_sid}.") for d_sid in dormer_sids
            )
            if not is_dormer_cell and ".finial" not in sid:
                if main_roof_peak is None or pos.y > main_roof_peak:
                    main_roof_peak = pos.y

        if (
            "wall_lantern" in sid
            or "planter_box" in sid
            or state.id in ("minecraft:lantern", "minecraft:soul_lantern")
        ):
            prop_cells.append((pos, state, sid))

        attr = volume.attributes(pos)
        role = attr.role
        if role is None and ".walls." in sid:
            role = "wall"
        if role is None:
            continue

        # 階別・部位別の混色層キーへ正規化（複合屋根の実ロール群を含む）
        layer_key: str | None = None
        if role in _ROOF_SURFACE_ROLES:
            if (
                ".ridge" in sid
                or ".dormer" in sid
                or ".bargeboard" in sid
                or ".finial" in sid
                or ".decor." in sid
                or state.id.endswith(("_log", "_wood", "_fence", "_wall"))
            ):
                continue
            layer_key = "roof"
        elif role in _ROOF_BACKING_ROLES:
            if ".dormer" in sid or ".decor." in sid:
                continue
            layer_key = "roof_backing"
        elif role in ("wall", "floor"):
            if ".decor." in sid:
                continue
            story_id: str | None = None
            for st in sorted_stories:
                if sid == st.source_id or sid.startswith(f"{st.source_id}."):
                    story_id = st.id
                    break
            layer_key = f"{story_id}.{role}" if story_id is not None else role
        elif role in ("gable_wall", "foundation"):
            if ".decor." in sid:
                continue
            layer_key = role

        if layer_key is None:
            continue
        full_id = _resolve_full_layer_block_id(state.id, index)
        if full_id is not None:
            blocks_by_layer.setdefault(layer_key, []).append(full_id)

    # --- (d-1) 非対称ワンポイント装飾のクリアランス・支持整合 ---
    from worldforge.model.vec import AABB as _AABB

    protected_boxes: list[_AABB] = []
    if building.facing in CARDINAL_HOSTS:
        front = building.entry_anchor + DIRECTIONS[building.facing]
        protected_boxes.append(_AABB.of(building.entry_anchor, building.entry_anchor + Vec3(0, 1, 0)))
        protected_boxes.append(_AABB.of(front, front + Vec3(0, 1, 0)))
    for story in building.stories:
        for part in story.parts:
            for cl in part.clearances:
                protected_boxes.append(cl.bounds)
    if roof is not None:
        for rpart in roof.parts:
            for cl in rpart.clearances:
                protected_boxes.append(cl.bounds)

    prop_positions: set[Vec3] = {pos for pos, _, _ in prop_cells}
    asymmetric_ok_by_face: dict[str, bool] = {f: True for f in CARDINAL_HOSTS}
    asymmetric_props_ok = True

    def _has_non_prop_support(p: Vec3, dirs: tuple[Vec3, ...]) -> bool:
        for delta in dirs:
            nbr_pos = p + delta
            if nbr_pos in prop_positions:
                continue
            if _is_facade_solid_support(volume.get(nbr_pos)):
                return True
        return False

    for pos, state, sid in prop_cells:
        face = _infer_face_for_pos(building, pos)
        # クリアランス侵入チェック
        if any(box.contains(pos) for box in protected_boxes):
            asymmetric_props_ok = False
            if face is not None:
                asymmetric_ok_by_face[face] = False
            notices.append(
                CompileNotice(
                    code="FACADE_ASYMMETRIC_PROP_INVALID",
                    source_id=sid,
                    message=f"小物 {sid} ({pos}) が開口・玄関クリアランスへ侵入しています。",
                )
            )
            continue

        # 支持整合チェック（隣接小物同士の相互支持は不可、壁側/床側/天井側の非小物構造ブロック接触を確認）
        name = state.id.partition(":")[2]
        attach_dirs: list[Vec3] = [Vec3(0, -1, 0)]
        if face in CARDINAL_HOSTS:
            attach_dirs.append(-DIRECTIONS[face])
        else:
            attach_dirs.extend(DIRECTIONS[h] for h in CARDINAL_HOSTS)

        if name in ("lantern", "soul_lantern") and state.get("hanging") == "true":
            above_pos = pos + Vec3(0, 1, 0)
            above_st = volume.get(above_pos)
            if not _is_facade_solid_support(above_st):
                supported = False
            elif above_pos in prop_positions:
                # 直上が小物ブラケットなら、ブラケットが壁側・天井側の非小物構造ブロックに支持されていること
                supported = _has_non_prop_support(above_pos, (*attach_dirs, Vec3(0, 1, 0)))
            else:
                supported = True
        else:
            # 同一小物ユニット内の他セルを経由して非小物構造ブロック（壁側/床側）へ到達可能か確認
            if _has_non_prop_support(pos, tuple(attach_dirs)):
                supported = True
            else:
                unit_cells = [p for p, _, s in prop_cells if s == sid]
                visited = {pos}
                queue = [pos]
                supported = False
                while queue:
                    cur = queue.pop()
                    if _has_non_prop_support(cur, tuple(attach_dirs)):
                        supported = True
                        break
                    for delta in DIRECTIONS.values():
                        nxt = cur + delta
                        if nxt not in visited and nxt in unit_cells:
                            visited.add(nxt)
                            queue.append(nxt)

        if not supported:
            asymmetric_props_ok = False
            if face is not None:
                asymmetric_ok_by_face[face] = False
            notices.append(
                CompileNotice(
                    code="FACADE_ASYMMETRIC_PROP_INVALID",
                    source_id=sid,
                    message=f"小物 {sid} ({pos}) に有効な非小物構造支持がありません。",
                )
            )

    # --- (a) 各立面の実開口率（実外周壁セル基準、立面全体と階別上限を分離） ---
    straight_cols = _building_straight_wall_columns(building)
    elevations: list[FacadeElevationReport] = []
    for face in CARDINAL_HOSTS:
        cols = straight_cols[face]
        total_wall_area = 0
        total_opening_area = 0
        max_story_ratio = 0.0
        exceeded_story: tuple[str, float] | None = None

        for story in building.stories:
            wall_h = max(1, story.height - 1)
            story_wall_area = len(cols) * wall_h
            if story_wall_area <= 0:
                continue
            total_wall_area += story_wall_area

            story_open = 0
            for x, z in cols:
                for y in range(story.base_y + 1, story.base_y + story.height):
                    if _is_opening_cell(volume.get(Vec3(x, y, z))):
                        story_open += 1
            total_opening_area += story_open
            story_ratio = story_open / story_wall_area
            if story_ratio > max_story_ratio:
                max_story_ratio = story_ratio
                if story_ratio > spec.max_opening_ratio + 1e-9:
                    exceeded_story = (story.id, story_ratio)

        overall_ratio = total_opening_area / max(1, total_wall_area)
        ratio_ok = (
            overall_ratio <= spec.max_opening_ratio + 1e-9
            and max_story_ratio <= spec.max_opening_ratio + 1e-9
        )
        if not ratio_ok:
            detail = (
                f"全体={overall_ratio:.2f}"
                if exceeded_story is None
                else f"全体={overall_ratio:.2f}, {exceeded_story[0]}階={exceeded_story[1]:.2f}"
            )
            notices.append(
                CompileNotice(
                    code="FACADE_OPENING_RATIO_EXCEEDED",
                    source_id=f"{building.source_id}.facade.{face}",
                    message=(
                        f"{face} 面の実開口率 ({detail}) が上限 {spec.max_opening_ratio:.2f} を超過しています。"
                    ),
                )
            )
        elevations.append(
            FacadeElevationReport(
                face=face,
                wall_area=total_wall_area,
                opening_area=total_opening_area,
                opening_ratio=overall_ratio,
                opening_ratio_ok=ratio_ok,
                has_bargeboard=face in bargeboard_faces,
                asymmetric_props_ok=asymmetric_ok_by_face[face],
                max_story_opening_ratio=max_story_ratio,
            )
        )

    # --- (b) 部位間 OKLab 明度対比 |ΔL| / ΔE（全階の有効 wall roles を評価） ---
    contrast_reports: list[FacadeContrastPairReport] = []
    seen_contrast_keys: set[tuple[str | None, str, str]] = set()
    stories_for_contrast = building.stories if building.stories else ()
    for s_idx, story in enumerate(stories_for_contrast):
        story_roles: dict[str, str] = dict(building.roles)
        story_roles.update(story.roles)
        story_roof_roles: dict[str, str] = dict(story_roles)
        if roof is not None:
            story_roof_roles.update(roof.roles)
        is_top_story = s_idx == len(stories_for_contrast) - 1

        for role_a, role_b in _FACADE_CONTRAST_PAIRS:
            if role_a == "gable_wall" and not is_top_story:
                continue
            scope_id: str | None = None if role_a == "gable_wall" else story.id
            dedup_key = (scope_id, role_a, role_b)
            if dedup_key in seen_contrast_keys:
                continue
            seen_contrast_keys.add(dedup_key)

            role_map = story_roof_roles if (role_a == "gable_wall" or role_b == "roof_stairs") else story_roles
            raw_a = role_map.get(role_a)
            raw_b = role_map.get(role_b)
            if not raw_a or not raw_b:
                continue
            raw_a = role_map.get(raw_a, raw_a)
            raw_b = role_map.get(raw_b, raw_b)
            id_a = _normalize_id(raw_a)
            id_b = _normalize_id(raw_b)
            info_a = _resolve_block_oklab_and_shape(id_a, index)
            info_b = _resolve_block_oklab_and_shape(id_b, index)
            if info_a is None or info_b is None:
                continue
            lab_a, _ = info_a
            lab_b, _ = info_b
            dl = abs(lab_a[0] - lab_b[0])
            de = oklab_distance(lab_a, lab_b)
            ok = not (dl < spec.min_delta_l and de < spec.min_delta_e)
            contrast_reports.append(
                FacadeContrastPairReport(
                    role_a=role_a,
                    role_b=role_b,
                    block_a=id_a,
                    block_b=id_b,
                    delta_l=dl,
                    delta_e=de,
                    ok=ok,
                    story_id=scope_id,
                )
            )
            if not ok:
                scope_label = f"({scope_id}) " if scope_id is not None else ""
                notices.append(
                    CompileNotice(
                        code="FACADE_LOW_CONTRAST",
                        source_id=(
                            f"{story.source_id}.roles.{role_b}"
                            if scope_id is not None
                            else f"{building.source_id}.roles.{role_b}"
                        ),
                        message=(
                            f"{scope_label}部位 {role_a} ({id_a}) と {role_b} ({id_b}) の明度・知覚対比が不足しています "
                            f"(|ΔL|={dl:.3f} < {spec.min_delta_l:.2f}, ΔE={de:.3f} < {spec.min_delta_e:.2f})。"
                        ),
                    )
                )

    # --- (c) 同一ロール・同一混色層（階別・部位別）内の validate_layer_group_mixing ---
    role_mixing_reports: list[RoleLayerMixingSummary] = []
    for layer_key in sorted(blocks_by_layer):
        raw_ids = blocks_by_layer[layer_key]
        if not raw_ids:
            continue
        report = validate_layer_group_mixing(raw_ids, index)
        incompat = tuple(
            (p.block_a, p.block_b, p.reasons) for p in report.incompatible_pairs
        )
        summary = RoleLayerMixingSummary(
            role=layer_key,
            block_ids=report.block_ids,
            compatible=report.compatible,
            min_score=report.min_score,
            incompatible_pairs=incompat,
        )
        role_mixing_reports.append(summary)
        if not report.compatible:
            pair_desc = ", ".join(
                f"{a}x{b}({'/'.join(reasons)})" for a, b, reasons in incompat
            )
            notices.append(
                CompileNotice(
                    code="FACADE_LAYER_MIXING_INCOMPATIBLE",
                    source_id=f"{building.source_id}.layer.{layer_key}",
                    message=(
                        f"同一混色層 {layer_key!r} 内に異加工度または不適合ブロックが混在しています: {pair_desc}"
                    ),
                )
            )

    # --- (d-2) 過大ドーマー（ドーマー自身除外の母屋高さ・ホスト wing 幅基準） ---
    dormers_ok = True
    if roof is not None and roof.dormers:
        wings = building_wings(building)
        default_oh = recommended_roof_overhang(building)
        actual_main_rise = (
            max(1, main_roof_peak - roof.base_y + 1) if main_roof_peak is not None else None
        )

        for idx, d in enumerate(roof.dormers, start=1):
            d_id = str(d.get("dormerId", f"dormer_{idx}"))
            d_face = str(d.get("face", "south"))
            d_center_u = int(d.get("centerU", 0))
            d_front = int(d["frontCoord"]) if d.get("frontCoord") is not None else None
            d_width = int(d.get("width", 3))
            d_win_h = int(d.get("windowHeight", 2))

            host_wing = _resolve_dormer_host_wing(wings, d_face, d_center_u, d_front)
            face_span = host_wing.width if d_face in ("north", "south") else host_wing.depth
            wing_rise = _resolve_wing_roof_rise(host_wing, roof, default_oh)
            eff_rise = min(actual_main_rise, wing_rise) if actual_main_rise is not None else wing_rise

            if d_width > face_span * 0.5 or (d_win_h + 2) > eff_rise:
                dormers_ok = False
                notices.append(
                    CompileNotice(
                        code="FACADE_DORMER_OVERSIZED",
                        source_id=f"{roof.source_id}.{d_id}",
                        message=(
                            f"ドーマー {d_id}（幅 {d_width}, 窓高 {d_win_h}）が"
                            f"ホスト屋根（翼幅 {face_span}, 母屋立上り {eff_rise}）に対して過大です。"
                        ),
                    )
                )

    passed = (
        all(e.opening_ratio_ok for e in elevations)
        and all(c.ok for c in contrast_reports)
        and all(m.compatible for m in role_mixing_reports)
        and dormers_ok
        and asymmetric_props_ok
    )
    return BuildingFacadeEvaluation(
        building_id=building.id,
        passed=passed,
        elevations=tuple(elevations),
        contrast_reports=tuple(contrast_reports),
        role_mixing_reports=tuple(role_mixing_reports),
        roof_type=roof.roof_type if roof is not None else None,
        dormers_ok=dormers_ok,
        bargeboard_detected=bool(bargeboard_faces),
        asymmetric_props_ok=asymmetric_props_ok,
        notices=tuple(notices),
    )
