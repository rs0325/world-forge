"""公開の装飾工程だけで作る、装飾単体の意図対照課題。"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, replace
from typing import Any

from worldforge.blockdata.index import default_block_index
from worldforge.ir.schema import AUTHORING_IR_VERSION, LocalFrame
from worldforge.model.vec import AABB, Vec3
from worldforge.storage.volume import Volume
from worldforge.verify.decor_metrics import DecorExpectation, OrnamentMetricsReport, evaluate_standalone_ornament

_ROLES = {"wall": "stone_bricks", "trim": "smooth_sandstone", "accent": "quartz_block",
          "secondary": "polished_blackstone", "edit": "bricks"}
_MARGIN = 3
_WALL_ROLES = dict.fromkeys(("wall", "pillar", "beam", "floor"), "stone_bricks") | {"foundation": "smooth_stone"}


@dataclass(frozen=True, slots=True)
class DecorBenchmark:
    """基準壁・目標図・施工案と、単一工程の編集で比較する課題。"""

    id: str
    title_ja: str
    intent_summary_ja: str
    diagram_spec: tuple[str, ...]
    support_ir: dict[str, Any]
    baseline_ir: dict[str, Any]
    composed_ir: dict[str, Any]
    edited_ir: dict[str, Any]
    edit_summary_ja: str
    expectation: DecorExpectation
    edited_expectation: DecorExpectation
    size: tuple[int, int]
    section: bool
    auto_regular_ir: dict[str, Any] | None
    min_edit_cells: int = 1

    @property
    def frame(self) -> LocalFrame:
        """支持壁上にある装飾原点の局所座標系を返す。"""
        from worldforge.ir.normalizer import make_wall_frame

        return make_wall_frame("south", (_MARGIN, 0), (self.size[0], 7), 1 + _MARGIN)


def _scene(size, props=None):
    width, height = size
    parts = [] if props is None else [
        {"id": "panel", "type": "decor.compose", "host": "south", "u": _MARGIN, "v": _MARGIN,
         "size": [width, height], "roles": dict(_ROLES), "props": props}
    ]
    return {"irVersion": AUTHORING_IR_VERSION, "buildings": [{
        "id": "backing", "origin": [0, 3], "size": [width + 2 * _MARGIN, 3],
        "envelope": "box", "facing": "south", "roles": dict(_WALL_ROLES),
        "stories": [{"id": "main", "height": height + 2 * _MARGIN + 1}],
        "roof": {"type": "none"},
    }, {
        "id": "wall_sample", "origin": [0, 4], "size": [width + 2 * _MARGIN, 3],
        "envelope": "box", "facing": "south", "roles": dict(_WALL_ROLES),
        "stories": [{"id": "main", "height": height + 2 * _MARGIN + 1, "parts": parts}],
        "roof": {"type": "none"},
    }]}


def _case(id, title, intent, diagram, steps, edit, edit_box, expectation, *,
          size=(13, 9), auto=None, section=True, baseline=None, edited_conditions=None, min_edit_cells=1):
    step_id, changes, description = edit
    expectation = DecorExpectation(**expectation, edit_region=AABB.of(Vec3(*edit_box[0]), Vec3(*edit_box[1])))
    return DecorBenchmark(
        id, title, intent, tuple(diagram.split()), _scene(size), _scene(size, baseline), _scene(size, {"steps": steps}),
        _scene(size, {"steps": deepcopy(steps), "step_edits": {step_id: {"patch": changes}}}), description,
        expectation, replace(expectation, **(edited_conditions or {})), size, section,
        _scene(size, {"auto_regular": auto}) if auto else None, min_edit_cells,
    )


def _pattern(id, drawing, **props):
    return {"id": id, "op": "surface_pattern", "mask": drawing.split()[::-1], **props}


def _line(id, row, depth, **props):
    return {"id": id, "op": "profile_sweep", "v0": row, "profile": [{"dw": depth, "role": "accent"}], **props}


def _geometry(id, shape, **props):
    return {"id": id, "op": "local_geometry", "geometry": shape, "allow_trapdoors": False, **props}


def _blocks(drawing):
    return {"steps": [_pattern("simple", drawing, mode="bas_relief", symbols={"#": "trim"})]}


def _arch_profile(width, height, rise, center_v, back, front):
    profile = {"type": "arch_profile", "width": width, "height": height, "rise": rise}
    return {"type": "loft", "start": [6.5, center_v, back], "end": [6.5, center_v, front],
            "keyframes": [{"t": t, "profile": profile} for t in (0, 1)]}


def decor_benchmarks() -> tuple[DecorBenchmark, ...]:
    """代表8件とホールドアウト2件の独立した Authoring IR を返す。"""
    frame = """
        3333333333333 3222222222223 3211111111123 321.......123 321.......123
        321.......123 3211111111123 3222222222223 3333333333333
    """
    dentils = """
        2112112112112 1111111111111 ............. ............. .............
        ............. ............. 1111111111111 2112112112112
    """
    dentil_bands = tuple(Vec3(u, v, 1) for v in (0, 1, 7, 8) for u in range(13))
    capital = """
        ..2222222.. ..1122211.. ...11111... ....111.... ....111.... ....111.... ....111.... ....111.... ....111....
    """
    crown = [{"dw": depth, "role": "accent"} for depth in (1, 2)]
    crown_cells = tuple(Vec3(u, 8, w) for w in (1, 2) for u in range(2, 9))
    arch = """
        ...#######... ..#########.. .###########. ###.......### ##.........##
        ##.........## ##.........## ##.........## ##.........##
    """
    sculpture = """
        ............. ..111111111.. ..122222221.. ..12ooooo21.. ..12ooooo21..
        ..12ooooo21.. ..122222221.. ..111111111.. .............
    """
    stair_rim = [(u, v, facing) for v, facing in ((2, "north"), (6, "south")) for u in range(3, 10)]
    stair_rim += [(u, v, facing) for u, facing in ((3, "east"), (9, "west")) for v in range(3, 6)]
    stairs = [{"du": u, "dv": v, "dw": 2, "kind": "stairs", "facing": facing,
               "half": "top" if v == 6 else "bottom"} for u, v, facing in stair_rim]
    flipped_stairs = [
        {**cell, "facing": "south" if cell["facing"] == "north" else "north",
         "half": "bottom" if cell["half"] == "top" else "top"} if cell["dv"] in (2, 6) else cell
        for cell in stairs
    ]
    geometric = """
        #...#...#...# ##.###.###.## .###.###.###. ..#...#...#.. #############
        ..#...#...#.. .###.###.###. ##.###.###.## #...#...#...#
    """
    scroll = """
        .####........ ##..##....... ##...#....... .#####....... ....##.......
        ...##........ ...##....###. ....##..##... .....####....
    """
    mosaic = """
        ......#...... .....#+#..... ....#+++#.... ...#++#++#... ..#++###++#..
        ...#++#++#... ....#+++#.... .....#+#..... ......#......
    """
    stepped = """
        ....#####.... ...##...####. ..##.......## .##.........# .##.........#
        .##.......... .##.......... .##.......... .##..........
    """
    lattice = """
        ...#######... ..#...#...#.. .#..oo#oo..#. .#..oo#oo..#. .###########.
        .#..oo#oo..#. .#..oo#oo..#. ..#...#...#.. ...#######...
    """
    return (
        _case("three_tier_frame", "三段の額縁", "外側をいちばん高くして、中心へ向けて一段ずつ下げる。",
              frame, [
                  {"id": name, "op": "profile_sweep", "path_kind": "rect_frame",
                   "profile": [{"dv": offset, "dw": w, "role": role} for w in range(1, depth + 1)]}
                  for name, offset, depth, role in (
                      ("outer", 0, 3, "accent"), ("middle", 1, 2, "trim"), ("inner", 2, 1, "accent"))
              ], ("inner", {"profile": [{"dv": 2, "dw": 1, "role": "accent"},
                                         {"dv": 2, "dw": 2, "role": "accent"}]},
                  "内枠を一マス前へ出し、中段と同じ高さにした。"),
              ((2, 2, 1), (10, 6, 2)), {"depth_levels": (3, 3), "symmetry": "mirror",
                                          "blank_cells": (Vec3(6, 4, 1),)},
              auto={"shape": "rect_frame", "tiers": 3, "max_protrusion": 3},
              edited_conditions={"depth_levels": (2, 2)},
              baseline={"steps": [{"id": "simple", "op": "profile_sweep", "path_kind": "rect_frame",
                                   "profile": [{"dw": 1, "role": "trim"}]}]}),
        _case("dentil_cornice_band", "歯並びの帯", "上下の帯から三マスおきに歯を出し、影を等間隔に並べる。",
              dentils, [_line(f"band-{row}", row, 1) for row in (0, 1, 7, 8)] +
              [_line(f"{name}-teeth", row, 2, period=3)
               for name, row in (("lower", 0), ("upper", 8))],
              ("upper-teeth", {"period": 2}, "上の歯を三マスおきから二マスおきに詰めた。"),
              ((0, 8, 2), (12, 8, 2)),
              {"depth_levels": (2, 2), "symmetry": "mirror",
               "required_occupied_cells": dentil_bands + tuple(Vec3(u, v, 2) for v in (0, 8) for u in range(0, 13, 3)),
               "blank_cells": tuple(Vec3(u, v, 2) for v in (0, 8) for u in range(13) if u % 3)},
              auto={"shape": "horizontal_band", "period": 3, "tiers": 2, "max_protrusion": 2, "role": "accent"},
              edited_conditions={
                  "required_occupied_cells": dentil_bands + tuple(Vec3(u, 0, 2) for u in range(0, 13, 3))
                  + tuple(Vec3(u, 8, 2) for u in range(0, 13, 2)),
                  "blank_cells": tuple(Vec3(u, 0, 2) for u in range(13) if u % 3)
                  + tuple(Vec3(u, 8, 2) for u in range(1, 13, 2)),
              }, baseline=_blocks("############# " * 2 + "............. " * 5 + "############# " * 2)),
        _case("curved_column_capital", "曲線で広がる柱頭", "白い首飾りの上で、受け皿を幅3・5・7に広げ、冠板で覆う。",
              capital, [
                  _pattern("shaft", "....###.... " * 4, mode="bas_relief", symbols={"#": "trim"}),
                  _line("neck", 4, 1, u0=4, width=3),
                  _geometry("flare", {"type": "union", "children": [
                      {"type": "box", "minimum": [4, 5, 1], "maximum": [7, 6, 2]},
                      {"type": "intersection", "children": [
                          {"type": "loft", "start": [5.5, 6, 1], "end": [5.5, 8, 1],
                           "keyframes": [{"t": t, "profile": {"type": "ellipse", "radii": [width, depth]}}
                                         for t, width, depth in ((0, 2, 1.1), (1, 3.5, 2))]},
                          {"type": "box", "minimum": [2, 6, 1], "maximum": [9, 8, 3]},
                      ]},
                  ]}),
                  {"id": "top", "op": "profile_sweep", "v0": 8, "u0": 2, "width": 7, "profile": crown},
              ],
              ("top", {"profile": [*crown, {"dw": 3, "role": "accent"}]}, "冠板を手前へ一マス張り出した。"),
              ((2, 8, 3), (8, 8, 3)),
              {"depth_levels": (2, 10), "min_depth_change_ratio": 0.2, "symmetry": "mirror",
               "blank_cells": (Vec3(1, 8, 1), Vec3(9, 8, 1)),
               "required_occupied_cells": crown_cells, "min_subvoxel_cells": 7,
               "front_depth_order": (7, 8)},
              edited_conditions={"required_occupied_cells": crown_cells + tuple(Vec3(u, 8, 3) for u in range(2, 9))},
              size=(11, 9),
              baseline=_blocks("...#####... " * 2 + "....###.... " * 7)),
        _case("curved_arch_frame", "曲線のアーチ枠", "入口の中央を空け、丸い頭と両側の足で囲む。",
              arch, [_geometry("curve", {"type": "difference", "children": [
                  _arch_profile(13, 9, 5.5, 4.5, 1, 2),
                  _arch_profile(9.25, 7.15, 3.15, 3.075, 0, 3),
              ]}), _line("keystone", 8, 2, u0=6, width=1)],
              ("keystone", {"profile": [{"dw": 2, "role": "accent"}, {"dw": 3, "role": "accent"}]},
               "アーチの真上にある要石を一マス前へ出した。"),
              ((6, 8, 2), (6, 8, 3)),
              {"depth_levels": (2, 12), "min_depth_change_ratio": 0.16,
               "required_occupied_cells": (Vec3(1, 0, 1), Vec3(11, 0, 1), Vec3(6, 6, 1), Vec3(6, 8, 1)),
               "min_subvoxel_cells": 8,
               "blank_cells": tuple(Vec3(u, v, 1) for u in range(4, 9) for v in range(5))},
              baseline=_blocks(".###########. " * 2 + ".##.......##. " * 7)),
        _case("multi_stair_sculpture", "段とくぼみの彫刻", "上下左右に向きを変えた階段で縁を起こし、真ん中を彫り込む。",
              sculpture, [
                  _pattern("frame", sculpture.replace("1", "#").replace("2", "#").replace("o", "."),
                           mode="bas_relief", symbols={"#": "accent"}),
                  {"id": "cut", "op": "relief_recess", "u0": 4, "v0": 3, "width": 5, "height": 3,
                   "layers": [{"depth": -1}], "merge_mode": "carve"},
                  {"id": "stairs", "op": "stair_sculpt", "cells": stairs},
              ],
              ("stairs", {"cells": flipped_stairs}, "上下の階段列を反転し、くぼみに向く段の面を入れ替えた。"),
              ((3, 2, 2), (9, 6, 2)), {"depth_levels": (4, 8),
                                        "blank_cells": tuple(Vec3(u, v, 0) for u in range(4, 9) for v in range(3, 6)),
                                        "required_stair_cells": tuple(Vec3(u, v, 2) for u, v, _ in stair_rim)},
              min_edit_cells=14, baseline=_blocks(
                  sculpture.replace("1", "#").replace("2", "#").replace("o", "."))),
        _case("continuous_geometric_pattern", "つながる幾何学模様", "中央の一本を軸に、同じ模様を切れ目なく左右へつなぐ。",
              geometric, [
                  _pattern("ground", "############# " * 9, symbols={"#": "trim"}),
                  _pattern("repeat", geometric.replace("#############", "............."), mode="bas_relief"),
                  _line("spine", 4, 1)],
              ("spine", {"profile": [{"dw": 1, "role": "accent"}, {"dw": 2, "role": "accent"}]},
               "模様をつなぐ中央の帯を一マス前へ出した。"),
              ((0, 4, 1), (12, 4, 2)),
              {"symmetry": "mirror", "depth_levels": (2, 2),
               "continuous_lines": (tuple((u, 4) for u in range(13)),)}, section=False,
              edited_conditions={"depth_levels": (3, 3)},
              baseline=_blocks("............. " * 4 + "############# " + "............. " * 4)),
        _case("asymmetric_scroll_relief", "片側へ流れる渦巻き", "左上に重みを寄せ、細い尾を右下へ流す。",
              scroll, [_pattern("scroll", scroll, mode="bas_relief"),
                       _line("crest", 8, 2, u0=1, width=4)],
              ("crest", {"width": 2, "profile": [{"dw": 2, "role": "accent"}, {"dw": 3, "role": "accent"}]},
               "左上の縁を半分の長さに縮め、先端を一マス前へ出した。"),
              ((1, 8, 2), (4, 8, 3)),
              {"symmetry": "asymmetric_left", "min_centroid_offset": 0.09, "depth_levels": (2, 2)},
              baseline=_blocks(scroll)),
        _case("flat_inlay_mosaic", "平らな象嵌模様", "壁を平らなまま、明るい縁と暗い中心でひし形を見せる。",
              mosaic, [
                  _pattern("border", mosaic.replace("+", ".")),
                  _pattern("center", mosaic.replace("#", ".").replace("+", "#"), symbols={"#": "secondary"}),
              ],
              ("center", {"symbols": {"#": "edit"}}, "暗い中心の模様だけを赤くした。"),
              ((3, 1, 0), (9, 7, 0)), {"symmetry": "mirror", "depth_levels": (1, 1), "min_inlay_contrast": 0.08},
              section=False, baseline={"steps": [_pattern("simple", mosaic.replace("+", "#"),
                                                         symbols={"#": "trim"})]}),
        _case("holdout_asymmetric_stepped_arch", "片流れの段付きアーチ", "左足を長く残し、右側を短く下ろして、内側を空ける。",
              stepped, [_pattern("outline", stepped, mode="bas_relief"),
                        _line("cap", 8, 2, u0=4, width=5)],
              ("cap", {"profile": [{"dw": 2, "role": "accent"}, {"dw": 3, "role": "accent"}]},
               "最上段を一マス前へ出し、片流れの縁の影を深くした。"),
              ((4, 8, 2), (8, 8, 3)),
              {"symmetry": "asymmetric_left", "min_centroid_offset": 0.06, "depth_levels": (2, 2),
               "blank_cells": tuple(Vec3(u, v, 1) for u in range(4, 9) for v in range(6))},
              baseline=_blocks("..########... ..##########. ..##......##. ..##......##. " + "..##......... " * 5)),
        _case("holdout_recessed_lattice_medallion", "くぼみを囲む格子飾り", "中心を一段彫り、縦横の桟を外周の輪につなぐ。",
              lattice, [
                  {"id": "center", "op": "relief_recess", "u0": 4, "v0": 2, "width": 5, "height": 5,
                   "layers": [{"depth": -1}], "merge_mode": "carve"},
                  _geometry("rim", {"type": "difference", "children": [
                      {"type": "cylinder", "center": [6.5, 4.5, 1.5], "axis": "z", "radius": 4.5, "height": 1},
                      {"type": "cylinder", "center": [6.5, 4.5, 1.5], "axis": "z", "radius": 3.5, "height": 1},
                  ]}),
                  _pattern("lattice", """
                      ......#...... ......#...... ......#...... ...#######...
                      ......#...... ......#...... ......#......
                  """, v0=1, mode="bas_relief", symbols={"#": "trim"}),
              ],
              ("lattice", {"mask": ["...#######..."], "v0": 4}, "縦桟を外し、横桟だけで左右をつないだ。"),
              ((3, 1, 1), (9, 7, 1)), {"depth_levels": (2, 12), "min_depth_change_ratio": 0.18,
                                       "blank_cells": (Vec3(5, 3, 0), Vec3(7, 5, 0)),
                                       "required_occupied_cells": tuple(Vec3(u, 4, 1) for u in range(2, 11))
                                       + tuple(Vec3(6, v, 1) for v in range(9))},
              edited_conditions={"required_occupied_cells": tuple(Vec3(u, 4, 1) for u in range(2, 11)),
                                 "blank_cells": (Vec3(5, 3, 0), Vec3(7, 5, 0))
                                 + tuple(Vec3(6, v, 1) for v in (1, 2, 3, 5, 6, 7))},
              baseline=_blocks("..#########.. " + "..#.......#.. " * 3 + "..#########.. " +
                               "..#.......#.. " * 3 + "..#########..")),
    )


def evaluate_decor_benchmark(
    case: DecorBenchmark, baseline: Volume, composed: Volume, *, edited: bool = False,
) -> OrnamentMetricsReport:
    """課題範囲を支持壁と比較し、edited では単一工程を編集した後の目標を使う。"""
    width, height = case.size
    return evaluate_standalone_ornament(
        baseline, composed, default_block_index(), frame=case.frame,
        region=AABB(Vec3(0, 0, -3), Vec3(width - 1, height - 1, 5)),
        sealed_support=True, expectation=replace(
            case.edited_expectation if edited else case.expectation, edit_region=None,
        ),
    )


def check_decor_edit(case: DecorBenchmark, composed: Volume, edited: Volume) -> dict[str, Any]:
    """単一工程の編集で変化したセル数と、許可範囲外の局所座標を返す。"""
    frame = case.frame
    change_count = 0
    outside_region = []
    for pos in sorted(set(composed.positions()) | set(edited.positions()), key=tuple):
        if (composed.get(pos), composed.source_id_at(pos), composed.attributes(pos)) == (
            edited.get(pos), edited.source_id_at(pos), edited.attributes(pos),
        ):
            continue
        change_count += 1
        delta = pos - frame.origin
        local = Vec3(*(sum(a * b for a, b in zip(axis, delta)) for axis in (frame.u_axis, frame.v_axis, frame.w_axis)))
        if not case.expectation.edit_region.contains(local):
            outside_region.append(local.to_list())
    return {"passed": change_count >= case.min_edit_cells and not outside_region, "changed_cells": change_count,
            "outside_region": outside_region}


def compare_decor_variants(case: DecorBenchmark) -> dict[str, dict[str, Any]]:
    """自動構成を展開した工程・独立した明示工程・単一編集・自動構成を同じ支持壁で比較する。"""
    from worldforge.ir.decor_compose import build_regular_decor_steps

    if case.auto_regular_ir is None:
        raise ValueError("規則的自動構成の比較案がある課題を指定してください")
    automatic = case.auto_regular_ir["buildings"][-1]["stories"][0]["parts"][0]["props"]["auto_regular"]
    return {
        "detailed": _scene(case.size, {"steps": build_regular_decor_steps(automatic, case.size)}),
        "composed": case.composed_ir,
        "edited": case.edited_ir,
        "auto_regular": case.auto_regular_ir,
    }
