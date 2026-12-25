"""Issue #15 (Track S-2): Authoring IR 7 汎用操作配線・対称 4 分離・ロール属性伝播・
StateStore / patch_part / Undo 往復整合・記述量ベースライン実測の単体テスト。
"""

from __future__ import annotations

import copy
import json
import re
from pathlib import Path
from typing import Any

import jsonschema
import pytest

from worldforge.bridge import LiveFusionWorkflow, SimulatedMinecraftBridge, UndoJournal, UndoResult
from worldforge.ir.compiler import compile_authoring_ir, patch_part
from worldforge.ir.normalizer import normalize_authoring_ir
from worldforge.ir.schema import AUTHORING_IR_VERSION, NormalizedIR
from worldforge.ir.shaders import resolve_block_shape
from worldforge.ir.symmetry_ops import is_derived_source_id, parent_source_id
from worldforge.model.block import BlockState
from worldforge.model.errors import WorldForgeError
from worldforge.model.transform import Transform
from worldforge.model.vec import AABB, Vec3
from worldforge.storage.state_store import BuildState, StateStore

_SCHEMA_PATH = (
    Path(__file__).resolve().parents[2] / "data" / "schemas" / "authoring_ir.schema.json"
)
_JSON_TOKEN_RE = re.compile(r'"[^"]*"|-?\d+(?:\.\d+)?|\btrue\b|\bfalse\b|\bnull\b|[{}\[\]:,]')
_AIR_IDS = frozenset({"minecraft:air", "minecraft:cave_air", "minecraft:void_air"})
_ORIENTATION_KEYS = ("facing", "axis", "half", "hinge", "shape", "type")


def _load_schema() -> dict[str, Any]:
    return json.loads(_SCHEMA_PATH.read_text(encoding="utf-8"))


def _measure_ir_size(ir_dict: dict[str, Any]) -> tuple[int, int]:
    """コンパクト JSON の文字数と JSON トークン数を実測する。"""
    raw = json.dumps(ir_dict, separators=(",", ":"), ensure_ascii=False)
    tokens = _JSON_TOKEN_RE.findall(raw)
    return len(raw), len(tokens)


def _symmetric_manor_ops_ir(
    *,
    with_stage4: bool = False,
    with_partial_decor: bool = False,
) -> dict[str, Any]:
    """7 汎用操作（defs / instance / mirror / repeat / variation / override）を使った対称建築 IR。"""
    story1_ops: list[dict[str, Any]] = [
        {
            "op": "mirror",
            "axis": "x",
            "at": "center",
            "target": {
                "op": "instance",
                "ref": "slit_win",
                "id": "side_win",
                "host": "east",
                "u": 3,
                "v": 1,
            },
        },
    ]

    if with_partial_decor:
        # 装飾形状・小物レイヤの部分対称（override による片側省略 + variation による局所色変え）
        story1_ops.append(
            {
                "op": "mirror",
                "axis": "u",
                "at": "center",
                "overrides": [{"side": "right", "omit": True}],
                "target": {
                    "id": "asymm_lantern",
                    "host": "south",
                    "type": "prop.wall_lantern",
                    "u": 0,
                    "v": 2,
                },
            }
        )
        story1_ops.append(
            {
                "op": "mirror",
                "axis": "u",
                "at": "center",
                "variations": [
                    {
                        "side": "right",
                        "roles": {"corbel": "minecraft:spruce_stairs"},
                    }
                ],
                "target": {
                    "id": "col_cap",
                    "host": "south",
                    "type": "joint.column_capital",
                    "u": 0,
                    "v": 3,
                },
            }
        )

    ir: dict[str, Any] = {
        "irVersion": AUTHORING_IR_VERSION,
        "style": "medieval_cottage",
        "roles": {
            "wall": "minecraft:stone_bricks",
            "foundation": "minecraft:stone_bricks",
            "gable_wall": "minecraft:stone_bricks",
        },
        "defs": {
            "shuttered_win": {
                "type": "opening.shuttered_window",
                "size": [3, 3],
            },
            "slit_win": {
                "type": "opening.slit_window",
                "size": [1, 2],
            },
            "eave_corbel": {
                "host": "eaves",
                "type": "joint.beam_corbel",
            },
        },
        "buildings": [
            {
                "id": "manor",
                "size": [17, 9],
                "facing": "south",
                "stories": [
                    {
                        "id": "s1",
                        "height": 5,
                        "parts": [
                            {"id": "entry", "host": "south", "type": "opening.framed_door", "u": 8, "v": 0},
                        ],
                        "ops": story1_ops,
                    },
                    {
                        "id": "s2",
                        "height": 5,
                        "parts": [],
                    },
                ],
                "ops": [
                    {
                        "op": "repeat",
                        "direction": "story",
                        "count": 2,
                        "step": 1,
                        "story": "s1",
                        "target": {
                            "op": "mirror",
                            "axis": "z",
                            "at": "center",
                            "target": {
                                "op": "mirror",
                                "axis": "u",
                                "at": "center",
                                "target": {
                                    "op": "repeat",
                                    "direction": "u",
                                    "count": 2,
                                    "step": 3,
                                    "target": {
                                        "op": "instance",
                                        "ref": "shuttered_win",
                                        "id": "facade_win",
                                        "host": "south",
                                        "u": 1,
                                        "v": 1,
                                    },
                                },
                            },
                        },
                    },
                ],
                "roof": {
                    "type": "gable",
                    "axis": "x",
                    "overhang": 1,
                    "ops": [
                        {
                            "op": "mirror",
                            "axis": "u",
                            "at": "center",
                            "target": {
                                "op": "instance",
                                "ref": "eave_corbel",
                                "id": "corbel",
                                "u": 2,
                            },
                        }
                    ],
                },
            }
        ],
    }

    if with_stage4:
        ir["materialShader"] = {
            "name": "wall_and_foundation_mix",
            "seed": 42,
            "noise": {"wavelength": 6.0, "octaves": 2},
            "rules": [
                {
                    "name": "stone_wall_mix",
                    "target_roles": ["wall", "foundation", "gable_wall"],
                    "target_blocks": ["minecraft:stone_bricks"],
                    "base_layers": [
                        ["minecraft:stone_bricks", 0.40],
                        ["minecraft:cobblestone", 0.35],
                        ["minecraft:andesite", 0.25],
                    ],
                }
            ],
        }
        ir["weathering"] = {
            "seed": 99,
            "age": 0.9,
            "randomness": 0.4,
            "moss": {
                "amount": 0.75,
                "ground_proximity": {"height": 4, "weight": 0.6},
            },
            "cracks": {"amount": 0.65},
            "vegetation": 0.55,
            "missing_blocks": 0.0,
        }

    return ir


def _symmetric_manor_manual_ir() -> dict[str, Any]:
    """`_symmetric_manor_ops_ir()` と幾何学的に完全等価な手書き列挙 IR。"""
    s1_parts: list[dict[str, Any]] = [
        {"id": "entry", "host": "south", "type": "opening.framed_door", "u": 8, "v": 0},
    ]
    for idx, u in enumerate((1, 4, 13, 10)):
        s1_parts.append(
            {
                "id": f"s_win_{idx}",
                "host": "south",
                "type": "opening.shuttered_window",
                "u": u,
                "v": 1,
                "size": [3, 3],
            }
        )
    for idx, u in enumerate((1, 4, 13, 10)):
        s1_parts.append(
            {
                "id": f"n_win_{idx}",
                "host": "north",
                "type": "opening.shuttered_window",
                "u": u,
                "v": 1,
                "size": [3, 3],
            }
        )
    s1_parts.append(
        {"id": "side_win_e", "host": "east", "type": "opening.slit_window", "u": 3, "v": 1, "size": [1, 2]}
    )
    s1_parts.append(
        {"id": "side_win_w", "host": "west", "type": "opening.slit_window", "u": 5, "v": 1, "size": [1, 2]}
    )

    s2_parts: list[dict[str, Any]] = []
    for idx, u in enumerate((1, 4, 13, 10)):
        s2_parts.append(
            {
                "id": f"upper_s_win_{idx}",
                "host": "south",
                "type": "opening.shuttered_window",
                "u": u,
                "v": 1,
                "size": [3, 3],
            }
        )
    for idx, u in enumerate((1, 4, 13, 10)):
        s2_parts.append(
            {
                "id": f"upper_n_win_{idx}",
                "host": "north",
                "type": "opening.shuttered_window",
                "u": u,
                "v": 1,
                "size": [3, 3],
            }
        )

    return {
        "irVersion": AUTHORING_IR_VERSION,
        "style": "medieval_cottage",
        "roles": {
            "wall": "minecraft:stone_bricks",
            "foundation": "minecraft:stone_bricks",
            "gable_wall": "minecraft:stone_bricks",
        },
        "buildings": [
            {
                "id": "manor",
                "size": [17, 9],
                "facing": "south",
                "stories": [
                    {"id": "s1", "height": 5, "parts": s1_parts},
                    {"id": "s2", "height": 5, "parts": s2_parts},
                ],
                "roof": {
                    "type": "gable",
                    "axis": "x",
                    "overhang": 1,
                    "parts": [
                        {"id": "corbel_0", "host": "eaves", "type": "joint.beam_corbel", "u": 2},
                        {"id": "corbel_1", "host": "eaves", "type": "joint.beam_corbel", "u": 14},
                    ],
                },
            }
        ],
    }


def _orientation_signature(state: BlockState) -> tuple[str, tuple[tuple[str, str], ...]]:
    """ブロック ID に依存しない形状クラスと向きプロパティのシグネチャを返す。"""
    shape = resolve_block_shape(state.id)
    props = tuple((k, v) for k, v in state.properties if k in _ORIENTATION_KEYS)
    return shape, props


# ---------------------------------------------------------------------------
# 1. スキーマ非破壊拡張・NormalizedIR 往復・next_part_seq 非汚染
# ---------------------------------------------------------------------------


def test_authoring_schema_and_normalized_roundtrip_with_defs_and_ops() -> None:
    """defs / ops（Building・Story・Roof）が JSON Schema を通過し NormalizedIR で往復一致する。"""
    schema = _load_schema()
    ir_dict = _symmetric_manor_ops_ir(with_stage4=True, with_partial_decor=True)
    jsonschema.validate(ir_dict, schema)

    normalized = normalize_authoring_ir(ir_dict)
    assert "shuttered_win" in normalized.defs
    assert len(normalized.buildings[0].ops) == 1
    assert len(normalized.buildings[0].stories[0].ops) == 3
    assert normalized.buildings[0].roof is not None
    assert len(normalized.buildings[0].roof.ops) == 1

    # NormalizedIR のシリアライズ往復一致
    restored = NormalizedIR.from_dict(normalized.to_dict())
    assert restored == normalized

    # 不正な op 名は JSON Schema と normalizer の双方で拒否される
    bad_ir = copy.deepcopy(ir_dict)
    bad_ir["buildings"][0]["stories"][0]["ops"] = [{"op": "skew", "target": {}}]
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(bad_ir, schema)
    with pytest.raises(WorldForgeError):
        normalize_authoring_ir(bad_ir)


def test_next_part_seq_only_counts_parent_ids_never_polluted_by_derived_ids() -> None:
    """派生 ID（@rep[k] / @mir[k] 等）が next_part_seq の親採番を絶対に汚染しないこと。"""
    ir = {
        "irVersion": AUTHORING_IR_VERSION,
        "style": "medieval_cottage",
        "buildings": [
            {
                "id": "b1",
                "size": [15, 7],
                "stories": [
                    {
                        "id": "s1",
                        "height": 4,
                        "ops": [
                            {
                                "op": "repeat",
                                "direction": "u",
                                "count": 4,
                                "step": 3,
                                "target": {
                                    "host": "south",
                                    "type": "opening.slit_window",
                                    "u": 1,
                                    "v": 1,
                                    "size": [1, 2],
                                },
                            }
                        ],
                    }
                ],
            }
        ],
    }

    state = BuildState(build_id="seq_test", revision=1)
    norm1 = normalize_authoring_ir(ir, state_store=state)
    s1_ids = [p.source_id for p in norm1.buildings[0].stories[0].parts]
    assert len(s1_ids) == 4
    assert all(is_derived_source_id(sid) for sid in s1_ids)
    assert {parent_source_id(sid) for sid in s1_ids} == {"b1.s1.slit_window_1"}
    # 4 展開されても親採番カウンタは 1 のまま
    assert norm1.next_part_seq["b1.s1"] == 1
    assert state.next_part_seq["b1.s1"] == 1

    # 既存 derived ID を含む NormalizedIR を existing_ir として再正規化してもカウンタが汚染されない
    ir_with_new_part = copy.deepcopy(ir)
    ir_with_new_part["buildings"][0]["stories"][0]["parts"] = [
        {"host": "north", "type": "opening.slit_window", "u": 7, "v": 1, "size": [1, 2]},
    ]
    norm2 = normalize_authoring_ir(ir_with_new_part, state_store=state, existing_ir=norm1)
    # 既存親窓 (seq=1) + 新規通常部品 (seq=2) + ops 親 (seq=3) で単調増加し、派生添字で飛ばない
    assert norm2.next_part_seq["b1.s1"] == 3


# ---------------------------------------------------------------------------
# 2. 構造配置セルへの論理ロール属性伝播 & Stage 4 ロール基準シェーダ動作
# ---------------------------------------------------------------------------


def test_structural_cells_propagate_role_attributes_for_stage4_role_shader() -> None:
    """壁・基礎・床・柱・梁・屋根・妻壁・階段へ CellAttributes(role=...) が伝播し、
    Stage 4 シェーダが target_roles 基準のみで正確に動作する。
    """
    ir = {
        "irVersion": AUTHORING_IR_VERSION,
        "style": "medieval_cottage",
        "roles": {
            "wall": "minecraft:stone_bricks",
            "floor": "minecraft:stone_bricks",
            "foundation": "minecraft:stone_bricks",
        },
        "materialShader": {
            "name": "wall_only_role_shader",
            "seed": 7,
            "noise": {"wavelength": 6.0, "octaves": 2},
            "rules": [
                {
                    "name": "only_walls",
                    "target_roles": ["wall"],
                    "base_layers": [
                        ["minecraft:cobblestone", 0.5],
                        ["minecraft:andesite", 0.5],
                    ],
                }
            ],
        },
        "buildings": [
            {
                "id": "role_house",
                "size": [11, 7],
                "stories": [
                    {
                        "id": "s1",
                        "height": 4,
                        "parts": [
                            {
                                "id": "stair_1",
                                "host": "floor",
                                "type": "circulation.stairs",
                                "u": 2,
                                "v": 2,
                                "props": {"direction": "east"},
                            }
                        ],
                    },
                    {"id": "s2", "height": 4, "parts": []},
                ],
                "roof": {"type": "gable", "axis": "x", "overhang": 1},
            }
        ],
    }

    res = compile_authoring_ir(ir)
    vol = res.volume

    roles_seen = {vol.attributes(pos).role for pos, _ in vol if vol.attributes(pos).role is not None}
    assert {"foundation", "floor", "pillar", "beam", "wall", "roof", "gable_wall", "stairs"}.issubset(
        roles_seen
    )

    # target_roles=["wall"] のみ置換され、同一ブロック ID (stone_bricks) の floor / foundation は不変
    wall_ids = {
        state.id
        for pos, state in vol
        if vol.attributes(pos).role == "wall" and state.id not in _AIR_IDS
    }
    floor_ids = {
        state.id
        for pos, state in vol
        if vol.attributes(pos).role == "floor" and state.id not in _AIR_IDS
    }
    foundation_ids = {
        state.id
        for pos, state in vol
        if vol.attributes(pos).role == "foundation" and state.id not in _AIR_IDS
    }
    assert wall_ids <= {"minecraft:cobblestone", "minecraft:andesite"}
    assert len(wall_ids) >= 2
    assert floor_ids == {"minecraft:stone_bricks"}
    assert foundation_ids == {"minecraft:stone_bricks"}


# ---------------------------------------------------------------------------
# 3. 対称クラス 4 分離（構造対称 vs 材質混合・苔・ひび・植生の非対称）
# ---------------------------------------------------------------------------


def test_structural_symmetry_vs_stage4_asymmetric_material_and_weathering() -> None:
    """構造対象レイヤの非空気マスク・形状・向きプロパティが鏡映一致し、
    かつ Stage 4 適用後の材質混合ブロック ID・苔・ひび・植生が鏡映強制されず非対称であることを分離検証する。
    """
    ir_stage3 = _symmetric_manor_ops_ir(with_stage4=False, with_partial_decor=False)
    ir_stage4 = _symmetric_manor_ops_ir(with_stage4=True, with_partial_decor=False)

    res_s3 = compile_authoring_ir(ir_stage3, target_stage="openings_trims")
    res_s4 = compile_authoring_ir(ir_stage4)

    vol_s3 = res_s3.volume
    vol_s4 = res_s4.volume

    # 建物 width=17 (x=0..16) の中心鏡映面 x = 8.0
    mirror_x = Transform.mirror("x", 8.0)

    # 1) Stage 1〜3 構造対象レイヤ: 非空気マスク・形状・向きプロパティが完全鏡映一致
    s3_non_air = {pos: st for pos, st in vol_s3 if st.id not in _AIR_IDS}
    assert len(s3_non_air) > 200
    for pos, st in s3_non_air.items():
        m_pos = mirror_x.apply(pos)
        m_st = s3_non_air.get(m_pos)
        assert m_st is not None, f"鏡映位置 {m_pos} に構造セルが存在しません（元: {pos} {st}）"
        expected_st = mirror_x.apply_state(st)
        # 玄関扉の蝶番 (hinge) は単一中央扉のため左右片側固定を許容し、それ以外の全セルは形状・向き完全一致
        if st.id.endswith("_door") and pos.x == 8:
            assert _orientation_signature(m_st)[0] == _orientation_signature(expected_st)[0]
        else:
            assert _orientation_signature(m_st) == _orientation_signature(expected_st), (
                f"Stage 3 鏡映向き不一致: pos={pos} st={st} -> m_pos={m_pos} m_st={m_st} expected={expected_st}"
            )

    # 2) Stage 4 適用後も構造セルの非空気マスク・形状・向きプロパティは鏡映一致を維持
    for pos, st_s3 in s3_non_air.items():
        st_s4 = vol_s4.get(pos)
        m_pos = mirror_x.apply(pos)
        m_st_s4 = vol_s4.get(m_pos)
        assert st_s4 is not None and st_s4.id not in _AIR_IDS
        assert m_st_s4 is not None and m_st_s4.id not in _AIR_IDS
        if st_s3.id.endswith("_door") and pos.x == 8:
            continue
        assert _orientation_signature(m_st_s4) == _orientation_signature(mirror_x.apply_state(st_s4)), (
            f"Stage 4 で構造形状/向き対称が崩れました: {pos} vs {m_pos}"
        )

    # 3) Stage 4 の材質混合ブロック ID は鏡映強制されず非対称
    asymmetric_material_pairs = 0
    wall_roles = {"wall", "foundation", "gable_wall"}
    for pos, st_s4 in vol_s4:
        if pos.x >= 8 or vol_s4.attributes(pos).role not in wall_roles:
            continue
        m_pos = mirror_x.apply(pos)
        m_st_s4 = vol_s4.get(m_pos)
        if m_st_s4 is not None and st_s4.id != m_st_s4.id:
            asymmetric_material_pairs += 1
    assert asymmetric_material_pairs > 0, "Stage 4 の材質混合が鏡映一致してしまい非対称になっていません"

    # 4) 苔・ひび・植生（ツタ）が実生成され、かつ鏡映強制されず非対称であること
    moss_positions = {pos for pos, st in vol_s4 if "mossy_" in st.id}
    crack_positions = {pos for pos, st in vol_s4 if "cracked_" in st.id}
    vine_positions = {pos for pos, st in vol_s4 if st.id == "minecraft:vine"}

    assert moss_positions, "Stage 4 風化で苔ブロックが生成されていません"
    assert crack_positions, "Stage 4 風化でひび割れブロックが生成されていません"
    assert vine_positions, "Stage 4 風化で植生（ツタ）が生成されていません"

    assert any(mirror_x.apply(p) not in moss_positions for p in moss_positions), "苔が鏡映対称に強制されています"
    assert any(mirror_x.apply(p) not in crack_positions for p in crack_positions), "ひびが鏡映対称に強制されています"
    assert any(mirror_x.apply(p) not in vine_positions for p in vine_positions), "植生が鏡映対称に強制されています"


def test_partial_symmetry_override_and_variation_affect_only_target_slots() -> None:
    """装飾レイヤの override(omit) / variation は対象スロットのみ非対称化し、構造対称を壊さない。"""
    ir = _symmetric_manor_ops_ir(with_stage4=False, with_partial_decor=True)
    res = compile_authoring_ir(ir)
    s1_parts = {p.source_id: p for p in res.normalized_ir.buildings[0].stories[0].parts}

    # override(omit=True) により右側の壁ランタンだけ省略され、左側だけ存在
    assert "manor.s1.asymm_lantern@mir[0]" in s1_parts
    assert "manor.s1.asymm_lantern@mir[1]" not in s1_parts

    # variation により右側の柱頭だけ corbel ロールが差替わる
    assert s1_parts["manor.s1.col_cap@mir[0]"].roles.get("corbel") != "minecraft:spruce_stairs"
    assert s1_parts["manor.s1.col_cap@mir[1]"].roles["corbel"] == "minecraft:spruce_stairs"


def test_stage4_shader_and_weathering_priority_explicit_over_density_preset() -> None:
    """適用優先順位: 明示 IR materialShader / weathering > decorationDensity 連動プリセット。"""
    base_ir: dict[str, Any] = {
        "irVersion": AUTHORING_IR_VERSION,
        "style": "medieval_cottage",
        "decorationDensity": 0.9,
        "roles": {"wall": "minecraft:stone_bricks"},
        "materialShader": {
            "name": "explicit_bricks_only",
            "seed": 1,
            "noise": {"wavelength": 8.0, "octaves": 2},
            "rules": [
                {
                    "name": "wall_to_bricks",
                    "target_roles": ["wall"],
                    "base_layers": [["minecraft:bricks", 1.0]],
                }
            ],
        },
        "weathering": {
            "seed": 1,
            "age": 0.0,
            "vegetation": 0.0,
            "missing_blocks": 0.0,
        },
        "buildings": [
            {
                "id": "prio_house",
                "size": [9, 7],
                "stories": [{"id": "s1", "height": 4, "parts": []}],
                "roof": {"type": "gable", "axis": "x", "overhang": 1},
            }
        ],
    }

    res = compile_authoring_ir(base_ir)
    vol = res.volume
    # 明示 materialShader が優先され、壁は minecraft:bricks に置換（密度プリセットに上書きされない）
    wall_ids = {st.id for pos, st in vol if vol.attributes(pos).role == "wall"}
    assert wall_ids == {"minecraft:bricks"}
    # 明示 weathering (age=0.0) が優先され、密度連動風化のツタが追加されない
    assert not any(st.id == "minecraft:vine" for _, st in vol)


# ---------------------------------------------------------------------------
# 4. StateStore 保存・再読込・展開済み実体 patch_part・Undo 往復整合
# ---------------------------------------------------------------------------


def test_state_store_patch_part_and_undo_roundtrip_integrity(tmp_path: Path) -> None:
    """StateStore 保存・再読込・展開済み単一実体 patch_part・Undo 往復で
    next_part_seq 単調増加・派生 ID・ClearanceReservation 参照整合が破綻しないこと。
    """
    store = StateStore(tmp_path / "state", lock_dir=tmp_path / "locks")
    ir_dict = {
        "irVersion": AUTHORING_IR_VERSION,
        "style": "medieval_cottage",
        "buildings": [
            {
                "id": "cottage",
                "size": [11, 7],
                "stories": [
                    {
                        "id": "s1",
                        "height": 4,
                        "parts": [
                            {"id": "door", "host": "south", "type": "opening.framed_door", "u": 5, "v": 0},
                        ],
                        "ops": [
                            {
                                "op": "mirror",
                                "axis": "u",
                                "at": "center",
                                "keepOriginal": True,
                                "target": {
                                    "host": "south",
                                    "type": "opening.shuttered_window",
                                    "u": 1,
                                    "v": 1,
                                    "size": [3, 3],
                                },
                            }
                        ],
                    }
                ],
                "roof": {"type": "gable", "axis": "x", "overhang": 1},
            }
        ],
    }

    # Rev 1: 初回コンパイル＆保存
    b_state = BuildState(build_id="cottage_sym", revision=1)
    res1 = compile_authoring_ir(ir_dict, state_store=b_state)
    norm1 = res1.normalized_ir
    b_state.ir = norm1.to_dict()
    b_state.next_part_seq = dict(norm1.next_part_seq)
    store.save(b_state, expected_revision=0)

    loaded1 = store.load("cottage_sym", expected_revision=1)
    assert loaded1 is not None
    restored1 = NormalizedIR.from_dict(loaded1.ir)
    part_ids_1 = {p.source_id for p in restored1.buildings[0].stories[0].parts}
    left_win = "cottage.s1.shuttered_window_1@mir[0]"
    right_win = "cottage.s1.shuttered_window_1@mir[1]"
    assert {left_win, right_win}.issubset(part_ids_1)
    assert loaded1.next_part_seq["cottage.s1"] == 1

    # 全 ClearanceReservation の owner_id が展開済み実体 ID と整合
    clearance_owners_1 = {c.owner_id for c in res1.clearances}
    assert clearance_owners_1 <= part_ids_1
    assert {left_win, right_win}.issubset(clearance_owners_1)

    # 親 ID での patch_part は明示エラー（展開済み単一実体のみ許可）
    with pytest.raises(WorldForgeError, match="展開済み単一実体"):
        patch_part(
            restored1,
            "cottage.s1.shuttered_window_1",
            {"roles": {"shutter": "minecraft:oak_trapdoor"}},
        )

    # Rev 2: 展開済み単一実体 (right_win) のみ削除パッチ -> 保存・再読込・再コンパイル
    patched_norm = patch_part(restored1, right_win, {"delete": True})
    res2 = compile_authoring_ir(patched_norm)
    part_ids_2 = {p.source_id for p in res2.normalized_ir.buildings[0].stories[0].parts}
    assert left_win in part_ids_2
    assert right_win not in part_ids_2
    clearance_owners_2 = {c.owner_id for c in res2.clearances}
    assert left_win in clearance_owners_2
    assert right_win not in clearance_owners_2
    assert clearance_owners_2 <= part_ids_2

    state2 = BuildState(
        build_id="cottage_sym",
        revision=2,
        ir=patched_norm.to_dict(),
        next_part_seq=dict(patched_norm.next_part_seq),
    )
    store.save(state2, expected_revision=1)

    # Rev 3: LiveFusionWorkflow.safe_undo の実 Undo 経路で、採番が進んだ状態から復元しても
    # next_part_seq の単調増加制約と派生 ID / ClearanceReservation 参照整合が破綻しないこと
    loaded2 = store.load("cottage_sym", expected_revision=2)
    assert loaded2 is not None
    # Rev 2 時点で採番が進んだ状態を再現（pre_patch_state.next_part_seq=1 < latest.next_part_seq=3）
    advanced_state = BuildState(
        build_id="cottage_sym",
        revision=3,
        ir=loaded2.ir,
        next_part_seq={"cottage.s1": 3},
    )
    store.save(advanced_state, expected_revision=2)

    bridge = SimulatedMinecraftBridge()
    journal = UndoJournal(tmp_path / "journal")
    workflow = LiveFusionWorkflow(bridge, journal, state_root=tmp_path / "state")
    workflow.service.state_store = store
    workflow.session.undo = lambda tx_id, **_: UndoResult(  # type: ignore[method-assign]
        tx_id=tx_id,
        status="undone",
        restored_count=4,
        conflict_cells=(),
        partial_failures=(),
        forced=False,
    )
    workflow._tx_context["tx_patch_1"] = ("patch", "fusion_sym", "cottage_sym", loaded1)

    undo_res = workflow.safe_undo("tx_patch_1")
    assert undo_res.status == "undone"

    loaded3 = store.load("cottage_sym", expected_revision=4)
    assert loaded3 is not None
    assert loaded3.next_part_seq["cottage.s1"] == 3
    res3 = compile_authoring_ir(NormalizedIR.from_dict(loaded3.ir))
    part_ids_3 = {p.source_id for p in res3.normalized_ir.buildings[0].stories[0].parts}
    clearance_owners_3 = {c.owner_id for c in res3.clearances}
    assert {left_win, right_win}.issubset(part_ids_3)
    assert {left_win, right_win}.issubset(clearance_owners_3)
    assert clearance_owners_3 <= part_ids_3


# ---------------------------------------------------------------------------
# 5. 手書き列挙 IR vs ops 利用 IR の幾何一致 & 記述量ベースライン実測
# ---------------------------------------------------------------------------


def test_ops_ir_matches_manual_geometry_and_reduces_json_tokens() -> None:
    """同じ対称建築を手書き列挙 IR と ops 利用 IR で比較し、幾何完全一致と記述量削減を実測する。"""
    manual_ir = _symmetric_manor_manual_ir()
    ops_ir = _symmetric_manor_ops_ir(with_stage4=False, with_partial_decor=False)

    manual_vol = compile_authoring_ir(manual_ir, target_stage="openings_trims").volume
    ops_vol = compile_authoring_ir(ops_ir, target_stage="openings_trims").volume

    manual_cells = {pos: st for pos, st in manual_vol if st.id not in _AIR_IDS}
    ops_cells = {pos: st for pos, st in ops_vol if st.id not in _AIR_IDS}
    assert ops_cells == manual_cells

    manual_chars, manual_tokens = _measure_ir_size(manual_ir)
    ops_chars, ops_tokens = _measure_ir_size(ops_ir)

    char_reduction = (manual_chars - ops_chars) / manual_chars
    token_reduction = (manual_tokens - ops_tokens) / manual_tokens

    # ops 記述が手書き列挙に対して明確に記述量・トークン数を削減すること
    assert char_reduction >= 0.25, (
        f"文字数削減率が不足: manual={manual_chars}, ops={ops_chars}, reduction={char_reduction:.1%}"
    )
    assert token_reduction >= 0.30, (
        f"トークン削減率が不足: manual={manual_tokens}, ops={ops_tokens}, reduction={token_reduction:.1%}"
    )


# ---------------------------------------------------------------------------
# 6. 監査指摘回帰テスト群（異壁面混在・屋根面変換・明示 clearance・匿名 instance・
#    existing_ir.next_part_seq・minDensity・.gable 妻壁ロール・純粋混色単独非対称）
# ---------------------------------------------------------------------------


def test_multi_host_building_mirror_and_rotate_use_per_leaf_frames() -> None:
    """異壁面混在 target を含む建物全体の mirror / rotate が葉ごとの座標系で正確に配置されること。"""
    # 1) 13x9 の建物で south (span=13) と east (span=9) を同時 mirror(axis="x")
    ir_mirror = {
        "irVersion": AUTHORING_IR_VERSION,
        "style": "medieval_cottage",
        "buildings": [
            {
                "id": "b_mir",
                "size": [13, 9],
                "stories": [{"id": "s1", "height": 4}],
                "ops": [
                    {
                        "op": "mirror",
                        "axis": "x",
                        "at": "center",
                        "target": [
                            {"id": "s_win", "host": "south", "type": "opening.slit_window", "u": 2, "v": 1, "size": [1, 2]},
                            {"id": "e_win", "host": "east", "type": "opening.slit_window", "u": 1, "v": 1, "size": [1, 2]},
                        ],
                    }
                ],
            }
        ],
    }
    norm_m = normalize_authoring_ir(ir_mirror)
    parts_m = {p.source_id: (p.host, p.u) for p in norm_m.buildings[0].stories[0].parts}
    assert parts_m["b_mir.s_win@mir[0]"] == ("south", 2)
    assert parts_m["b_mir.s_win@mir[1]"] == ("south", 10)
    assert parts_m["b_mir.e_win@mir[0]"] == ("east", 1)
    # east u=1 (z=7) を X 鏡映した west 面の同じ z=7 は u=7
    assert parts_m["b_mir.e_win@mir[1]"] == ("west", 7)

    # 2) 11x11 正方形建物で south + east 混在を rotate(steps=4)
    ir_rot = {
        "irVersion": AUTHORING_IR_VERSION,
        "style": "medieval_cottage",
        "buildings": [
            {
                "id": "b_rot",
                "size": [11, 11],
                "stories": [{"id": "s1", "height": 4}],
                "ops": [
                    {
                        "op": "rotate",
                        "steps": 4,
                        "center": "auto",
                        "target": [
                            {"id": "sw", "host": "south", "type": "opening.slit_window", "u": 2, "v": 1, "size": [1, 2]},
                            {"id": "ew", "host": "east", "type": "opening.slit_window", "u": 4, "v": 1, "size": [1, 2]},
                        ],
                    }
                ],
            }
        ],
    }
    norm_r = normalize_authoring_ir(ir_rot)
    parts_r = {p.source_id: (p.host, p.u) for p in norm_r.buildings[0].stories[0].parts}
    assert parts_r["b_rot.sw@rot[0]"] == ("south", 2)
    assert parts_r["b_rot.sw@rot[1]"] == ("west", 2)
    assert parts_r["b_rot.sw@rot[2]"] == ("north", 2)
    assert parts_r["b_rot.sw@rot[3]"] == ("east", 2)
    assert parts_r["b_rot.ew@rot[0]"] == ("east", 4)
    assert parts_r["b_rot.ew@rot[1]"] == ("south", 4)
    assert parts_r["b_rot.ew@rot[2]"] == ("west", 4)
    assert parts_r["b_rot.ew@rot[3]"] == ("north", 4)


def test_eaves_and_gable_coord_transform_and_unsupported_op_rejection() -> None:
    """eaves / gable の沿軸鏡映が u 座標へ反映され、未対応の組合せは明示エラーで拒否されること。"""
    ir_ok = {
        "irVersion": AUTHORING_IR_VERSION,
        "style": "medieval_cottage",
        "buildings": [
            {
                "id": "roof_sym",
                "size": [17, 9],
                "stories": [{"id": "s1", "height": 4}],
                "roof": {
                    "type": "gable",
                    "axis": "x",
                    "overhang": 1,
                    "ops": [
                        {
                            "op": "mirror",
                            "axis": "x",
                            "at": "center",
                            "target": {"id": "eave_c", "host": "eaves", "type": "joint.beam_corbel", "u": 2},
                        },
                        {
                            "op": "mirror",
                            "axis": "z",
                            "at": "center",
                            "target": {"id": "gable_c", "host": "gable", "type": "eave.backed_bargeboard", "u": 1},
                        },
                    ],
                },
            }
        ],
    }
    norm_ok = normalize_authoring_ir(ir_ok)
    assert norm_ok.buildings[0].roof is not None
    r_parts = {p.source_id: (p.host, p.u) for p in norm_ok.buildings[0].roof.parts}
    assert r_parts["roof_sym.roof.eave_c@mir[0]"] == ("eaves", 2)
    assert r_parts["roof_sym.roof.eave_c@mir[1]"] == ("eaves", 14)
    assert r_parts["roof_sym.roof.gable_c@mir[0]"] == ("gable", 1)
    assert r_parts["roof_sym.roof.gable_c@mir[1]"] == ("gable", 7)

    # 未対応の交差軸鏡映・90°回転・radial はサイレント無視せず明示エラー
    for bad_op in (
        {"op": "mirror", "axis": "z", "at": "center", "target": {"id": "c1", "host": "eaves", "type": "joint.beam_corbel", "u": 2}},
        {"op": "rotate", "steps": 4, "center": "auto", "target": {"id": "c2", "host": "eaves", "type": "joint.beam_corbel", "u": 2}},
        {"op": "radial", "center": "auto", "radius": 3, "count": 4, "target": {"id": "c3", "host": "gable", "type": "eave.backed_bargeboard", "u": 1}},
    ):
        bad_ir = copy.deepcopy(ir_ok)
        bad_ir["buildings"][0]["roof"]["ops"] = [bad_op]
        with pytest.raises(WorldForgeError):
            normalize_authoring_ir(bad_ir)


def test_symmetry_ops_transformed_clearances_preserved_and_restored() -> None:
    """symmetry_ops が変換した明示 clearances が破棄されず派生 ID 対応で保持・復元されること。"""
    ir = {
        "irVersion": AUTHORING_IR_VERSION,
        "style": "medieval_cottage",
        "buildings": [
            {
                "id": "clr_house",
                "size": [11, 7],
                "stories": [
                    {
                        "id": "s1",
                        "height": 4,
                        "ops": [
                            {
                                "op": "mirror",
                                "axis": "u",
                                "at": "center",
                                "target": {
                                    "id": "win_clr",
                                    "host": "south",
                                    "type": "opening.slit_window",
                                    "u": 1,
                                    "v": 1,
                                    "size": [1, 2],
                                    "clearances": [
                                        {"kind": "custom_sightline", "bounds": [[1, 1, 7], [1, 2, 8]]}
                                    ],
                                },
                            }
                        ],
                    }
                ],
            }
        ],
    }
    res = compile_authoring_ir(ir)
    custom = {c.owner_id: c.bounds for c in res.clearances if c.kind == "custom_sightline"}
    assert custom == {
        "clr_house.s1.win_clr@mir[0]": AABB(Vec3(1, 1, 7), Vec3(1, 2, 8)),
        "clr_house.s1.win_clr@mir[1]": AABB(Vec3(9, 1, 7), Vec3(9, 2, 8)),
    }

    # NormalizedIR 往復復元後も明示予約が維持される
    restored = NormalizedIR.from_dict(res.normalized_ir.to_dict())
    res_restored = compile_authoring_ir(restored)
    custom_restored = {c.owner_id: c.bounds for c in res_restored.clearances if c.kind == "custom_sightline"}
    assert custom_restored == custom


def test_anonymous_template_multiple_instances_and_existing_ir_seq_inheritance() -> None:
    """匿名テンプレート複数 instance で派生 ID が衝突せず、existing_ir.next_part_seq を継承すること。"""
    ir = {
        "irVersion": AUTHORING_IR_VERSION,
        "style": "medieval_cottage",
        "defs": {
            "anon_slit": {"type": "opening.slit_window", "size": [1, 2]},
        },
        "buildings": [
            {
                "id": "b1",
                "size": [11, 7],
                "stories": [
                    {
                        "id": "s1",
                        "height": 4,
                        "ops": [
                            {"op": "instance", "ref": "anon_slit", "host": "south", "u": 2, "v": 1},
                            {"op": "instance", "ref": "anon_slit", "host": "south", "u": 8, "v": 1},
                        ],
                    }
                ],
            }
        ],
    }
    norm1 = normalize_authoring_ir(ir)
    s1_ids = [p.source_id for p in norm1.buildings[0].stories[0].parts]
    assert len(s1_ids) == 2
    assert len(set(s1_ids)) == 2
    assert norm1.next_part_seq["b1.s1"] == 2

    # 最大番号部品 (seq=2) を削除した existing_ir から state_store なしで再正規化しても seq=2 を再利用しない
    deleted_max = patch_part(norm1, s1_ids[1], {"delete": True})
    assert deleted_max.next_part_seq["b1.s1"] == 2
    ir_add = {
        "irVersion": AUTHORING_IR_VERSION,
        "style": "medieval_cottage",
        "buildings": [
            {
                "id": "b1",
                "size": [11, 7],
                "stories": [
                    {
                        "id": "s1",
                        "height": 4,
                        "parts": [
                            {"host": "north", "type": "opening.slit_window", "u": 5, "v": 1, "size": [1, 2]},
                        ],
                    }
                ],
            }
        ],
    }
    norm2 = normalize_authoring_ir(ir_add, existing_ir=deleted_max)
    assert norm2.buildings[0].stories[0].parts[0].source_id == "b1.s1.slit_window_3"
    assert norm2.next_part_seq["b1.s1"] == 3


def test_ops_preserve_min_density_matching_regular_parts() -> None:
    """ops / defs 展開時も minDensity が保持され、通常 parts と同一の密度フィルタ結果になること。"""
    def _make_ir(*, use_ops: bool, density: float) -> dict[str, Any]:
        story: dict[str, Any] = {"id": "s1", "height": 4}
        if use_ops:
            story["ops"] = [
                {
                    "op": "mirror",
                    "axis": "u",
                    "at": "center",
                    "target": {
                        "id": "lan",
                        "host": "south",
                        "type": "prop.wall_lantern",
                        "u": 2,
                        "v": 2,
                        "minDensity": 0.6,
                    },
                }
            ]
        else:
            story["parts"] = [
                {"id": "lan_0", "host": "south", "type": "prop.wall_lantern", "u": 2, "v": 2, "minDensity": 0.6},
                {"id": "lan_1", "host": "south", "type": "prop.wall_lantern", "u": 8, "v": 2, "minDensity": 0.6},
            ]
        return {
            "irVersion": AUTHORING_IR_VERSION,
            "style": "medieval_cottage",
            "decorationDensity": density,
            "buildings": [{"id": "md_house", "size": [11, 7], "stories": [story]}],
        }

    for density in (0.2, 0.8):
        vol_regular = compile_authoring_ir(_make_ir(use_ops=False, density=density), target_stage="props_weathering").volume
        vol_ops = compile_authoring_ir(_make_ir(use_ops=True, density=density), target_stage="props_weathering").volume
        cells_reg = {p: st for p, st in vol_regular if st.id not in _AIR_IDS}
        cells_ops = {p: st for p, st in vol_ops if st.id not in _AIR_IDS}
        assert cells_ops == cells_reg


def test_gable_eave_wall_closure_cells_receive_gable_wall_role() -> None:
    """roof.py が .gable で配置する外壁真上の gable_wall_block セルが gable_wall ロールになり、
    妻壁指定シェーダで正しく置換されること。
    """
    ir = {
        "irVersion": AUTHORING_IR_VERSION,
        "style": "medieval_cottage",
        "roles": {"gable_wall": "minecraft:stone_bricks"},
        "materialShader": {
            "name": "gable_wall_only",
            "seed": 3,
            "noise": {"wavelength": 6.0, "octaves": 2},
            "rules": [
                {
                    "name": "gable_to_bricks",
                    "target_roles": ["gable_wall"],
                    "base_layers": [["minecraft:bricks", 1.0]],
                }
            ],
        },
        "buildings": [
            {
                "id": "gable_role_house",
                "size": [9, 7],
                "stories": [{"id": "s1", "height": 4}],
                "roof": {"type": "gable", "axis": "x", "overhang": 2, "backing": True},
            }
        ],
    }
    res = compile_authoring_ir(ir)
    vol = res.volume
    # overhang=2 のとき、軒側外壁真上 (z=0, z=6, x=1..7, y=5,6) に .gable かつ gable_wall_block が置かれる
    for y in (5, 6):
        eave_closure_pos = Vec3(4, y, 0)
        assert vol.source_id_at(eave_closure_pos) == "gable_role_house.roof.gable"
        assert vol.attributes(eave_closure_pos).role == "gable_wall"
        assert vol.get(eave_closure_pos) == BlockState("minecraft:bricks")
    # 一方で屋根スロープ階段セル (y=7) は role="roof" のまま置換されない
    slope_pos = Vec3(4, 7, 0)
    assert vol.attributes(slope_pos).role == "roof"
    assert vol.get(slope_pos) is not None and vol.get(slope_pos).id != "minecraft:bricks"


def test_pure_material_shader_mixing_asymmetric_without_weathering() -> None:
    """風化を完全に無効化した純粋な MaterialShader 混色単独で、構造対称 vs 混色非対称を分離検証する。"""
    ir_mix_only = _symmetric_manor_ops_ir(with_stage4=True, with_partial_decor=False)
    ir_mix_only.pop("weathering", None)

    res_s3 = compile_authoring_ir(ir_mix_only, target_stage="openings_trims")
    res_s4 = compile_authoring_ir(ir_mix_only)
    vol_s3 = res_s3.volume
    vol_s4 = res_s4.volume
    mirror_x = Transform.mirror("x", 8.0)

    # 風化由来の苔・ひび・ツタが一切存在しないこと
    assert not any("mossy_" in st.id or "cracked_" in st.id or st.id == "minecraft:vine" for _, st in vol_s4)

    # 構造セルの形状・向き対称は 100% 維持
    for pos, st_s3 in vol_s3:
        if st_s3.id in _AIR_IDS or (st_s3.id.endswith("_door") and pos.x == 8):
            continue
        st_s4 = vol_s4.get(pos)
        m_st_s4 = vol_s4.get(mirror_x.apply(pos))
        assert st_s4 is not None and m_st_s4 is not None
        assert _orientation_signature(m_st_s4) == _orientation_signature(mirror_x.apply_state(st_s4))

    # 純粋な MaterialShader 混色単独で鏡映ペア間にブロック ID 差が生じること
    wall_roles = {"wall", "foundation", "gable_wall"}
    diff_pairs = sum(
        1
        for pos, st in vol_s4
        if pos.x < 8
        and vol_s4.attributes(pos).role in wall_roles
        and (m_st := vol_s4.get(mirror_x.apply(pos))) is not None
        and st.id != m_st.id
    )
    assert diff_pairs > 0, "風化なしの純粋 MaterialShader 混色が非対称になっていません"
