"""Minecraft 26.4.1 の素材で装飾の比較ボードを描く。"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image, ImageDraw, ImageFont

from worldforge.ir import compile_authoring_ir
from worldforge.model.block import BlockState
from worldforge.model.vec import Vec3
from worldforge.render.camera_planner import plan_decor_shots
from worldforge.render.headless import render_shots, shot_from_contract
from worldforge.render.scene import MINECRAFT_VERSION, export_scene
from worldforge.storage.volume import BlockVolume
from worldforge.verify import check_decor_edit, compare_decor_variants, decor_benchmarks, evaluate_decor_benchmark
from worldforge.verify.decor_metrics import summarize_decor_metrics

_RENDER_CONTEXT = {"synthetic": False, "preset": "vanilla", "asset_version": MINECRAFT_VERSION,
                   "renderer_mode": "dedicated_viewer_vanilla_assets", "lighting": "vanilla_light_fill"}
_HEADER = f"Minecraft {MINECRAFT_VERSION} バニラ素材 · WorldForge 専用ビューア · 撮影用補助光"
_WIDTH, _HEIGHT = 560, 336
_GAP = 24
_TOP = 158
_INK = "#1d2530"
_PAPER = "#f3f1ec"
_SHOT_LABELS = {"front": "正面", "oblique": "斜め45度", "section": "断面"}
_NATURAL_LIGHT_CASES = {
    "multi_stair_sculpture", "holdout_recessed_lattice_medallion", "curved_column_capital",
    "dentil_cornice_band", "curved_arch_frame",
}


def _japanese_font(size: int, preferred: Path | None = None) -> ImageFont.FreeTypeFont:
    candidates = [preferred] if preferred else []
    if windows := os.environ.get("WINDIR") or os.environ.get("SystemRoot"):
        fonts = Path(windows) / "Fonts"
        candidates.extend(fonts / name for name in ("meiryo.ttc", "YuGothM.ttc", "msgothic.ttc"))
    for path in candidates:
        try:
            return ImageFont.truetype(str(path), size)
        except OSError:
            continue
    raise ValueError("日本語フォントが見つかりません。--font に日本語フォントを指定してください。")


def draw_diagram(rows: tuple[str, ...], size: tuple[int, int] = (_WIDTH, _HEIGHT)) -> Image.Image:
    """上から並んだ正面図のセルを、段・模様・くぼみの色に変換する。"""
    colors = {".": "#ece8dd", "#": "#e8c591", "+": "#384b63", "o": "#a5afba",
              "1": "#edd3a7", "2": "#cc9c59", "3": "#9b693f"}
    canvas = Image.new("RGB", size, "#e0dbce")
    draw = ImageDraw.Draw(canvas)
    columns = max(map(len, rows))
    cell = min((size[0] - 24) // columns, (size[1] - 24) // len(rows))
    x0, y0 = (size[0] - columns * cell) // 2, (size[1] - len(rows) * cell) // 2
    for v, row in enumerate(rows):
        for u, symbol in enumerate(row):
            x, y = x0 + u * cell, y0 + v * cell
            draw.rectangle((x, y, x + cell - 2, y + cell - 2), fill=colors[symbol])
    return canvas


def _paragraph(draw, content, xy, width, font):
    x, y = xy
    line = ""
    for character in content:
        if line and draw.textlength(line + character, font=font) > width:
            if character in "。、！？）」』】":
                line, character = line[:-1], line[-1] + character
            draw.text((x, y), line, font=font, fill=_INK)
            y += font.size + 9
            line = ""
        line += character
    draw.text((x, y), line, font=font, fill=_INK)


def _capture(case, volume, views, assets, output, *, fill_light=True):
    width, height = case.size
    frame = case.frame
    bounds = frame.to_world_aabb((-1, width), (-1, height), (-1, 3))
    # 格子の縦桟の隣で切り、彫り込んだ壁面と横桟の奥行きを見せる。
    section_end = width - (3 if case.id == "holdout_recessed_lattice_medallion" else 1)
    plans = plan_decor_shots(
        bounds, u_axis=frame.u_axis, w_axis=frame.w_axis, section="section" in views,
        section_bounds=frame.to_world_aabb((0, section_end), (0, height - 1), (-1, 3)),
    )
    shots = [
        replace(shot_from_contract(plan, bounds=plan.clip_box or bounds), camera=(plan.camera.position, plan.camera.target))
        for plan in plans if plan.shot_id.removeprefix("decor_") in views
    ]
    # 比較画像だけにバニラの不可視光源を置き、測定対象の施工結果はそのまま使う。
    lit = volume
    fill = None
    if fill_light:
        lit = BlockVolume()
        for pos, state in volume:
            lit.set(pos, state, source_id=volume.source_id_at(pos))
        fill = BlockState.of("light", level="15", waterlogged="false")
        for u in range(1, width, 3):
            for v in range(1, height, 3):
                for w in (1, 2, 3):
                    pos = frame.to_world(u, v, w)
                    state = lit.get(pos)
                    if state is None or state.id == "minecraft:air":
                        lit.set(pos, fill)
    front_shots = [shot for shot in shots if shot.clip_box is None]
    if front_shots:
        render_shots(export_scene(lit), front_shots, output, assets=assets, synthetic=False,
                     width=_WIDTH, height=_HEIGHT, device_scale_factor=2)
    if section_plan := next((plan for plan in plans if plan.clip_box is not None), None):
        # 断面の外にある壁を取り除き、露出した切り口にも採光を反映させる。
        clip = section_plan.clip_box
        cut = BlockVolume()
        for pos, state in lit:
            if clip.contains(pos) or state == fill:
                cut.set(pos, state)
        pad = Vec3(1, 1, 1)
        cut.set(clip.min - pad, BlockState.of("air"))
        cut.set(clip.max + pad, BlockState.of("air"))
        section_shot = next(shot for shot in shots if shot.shot_id == section_plan.shot_id)
        render_shots(export_scene(cut), [section_shot], output, assets=assets, synthetic=False,
                     width=_WIDTH, height=_HEIGHT, device_scale_factor=2)
    return {view: output / f"decor_{view}.png" for view in views}


def _paste_views(board, views, x, y, font):
    draw = ImageDraw.Draw(board)
    for view, path in views.items():
        draw.text((x, y), _SHOT_LABELS[view], font=font, fill=_INK)
        y += font.size + 10
        with Image.open(path) as image:
            board.paste(image, (x, y))
        y += _HEIGHT + 18


def _natural_light_comparison(cases, assets, output, fonts, board_width):
    title_font, label_font, body_font = fonts
    filename = "natural_light_shadow_check.png"
    views = ("front", "oblique")
    row_height = _HEIGHT + 70
    with Image.new("RGB", (board_width, _TOP + row_height * len(cases) + _GAP), _PAPER) as board:
        draw = ImageDraw.Draw(board)
        draw.text((_GAP, _GAP), f"Minecraft {MINECRAFT_VERSION} バニラ素材 · 自然光", font=body_font, fill=_INK)
        draw.text((_GAP, 59), "自然光で見る装飾の陰影", font=title_font, fill=_INK)
        labels = ("完成 · 正面", "完成 · 斜め45度", "一部を編集 · 正面", "一部を編集 · 斜め45度")
        for col, label in enumerate(labels):
            draw.text((_GAP + col * (_WIDTH + _GAP), 113), label, font=label_font, fill=_INK)
        for row, case in enumerate(cases):
            y = _TOP + row * row_height
            draw.text((_GAP, y), case.title_ja, font=label_font, fill=_INK)
            with TemporaryDirectory(prefix="wf-decor-natural-") as temporary:
                for variant, ir in enumerate((case.composed_ir, case.edited_ir)):
                    volume = compile_authoring_ir(ir).volume
                    photos = _capture(case, volume, views, assets, Path(temporary) / str(variant),
                                      fill_light=False)
                    for col, path in enumerate(photos.values(), start=variant * len(views)):
                        with Image.open(path) as image:
                            board.paste(image, (_GAP + col * (_WIDTH + _GAP), y + 42))
        board.save(output / filename)
    return {"board": filename, "lighting": "vanilla_natural", "views": list(views),
            "cases": [case.id for case in cases]}


def render_boards(assets: Path, output: Path, *, font_path: Path | None = None, case_ids=()) -> dict:
    """指定課題の比較、自然光での陰影、測定結果を出力する。"""
    if not (assets / "assets" / "minecraft").is_dir():
        raise ValueError("assets/minecraft を含む展開先を --assets に指定してください。")
    fonts = tuple(_japanese_font(size, font_path) for size in (44, 28, 24))
    title_font, label_font, body_font = fonts
    cases = decor_benchmarks()
    if unknown := set(case_ids) - {case.id for case in cases}:
        raise ValueError(f"未知の課題です {', '.join(sorted(unknown))}")
    if case_ids:
        cases = tuple(case for case in cases if case.id in case_ids)
    output.mkdir(parents=True, exist_ok=True)
    summary = {**_RENDER_CONTEXT, "cases": {}, "regular_comparisons": {}}
    board_width = 4 * _WIDTH + 5 * _GAP
    for case in cases:
        support = compile_authoring_ir(case.support_ir).volume
        baseline = compile_authoring_ir(case.baseline_ir).volume
        complete = compile_authoring_ir(case.composed_ir).volume
        edited = compile_authoring_ir(case.edited_ir).volume
        metrics = summarize_decor_metrics(evaluate_decor_benchmark(case, support, complete))
        edit_metrics = summarize_decor_metrics(evaluate_decor_benchmark(case, support, edited, edited=True))
        complete_views = ("front", "oblique", "section") if case.section else ("front", "oblique")
        board_height = _TOP + len(complete_views) * (_HEIGHT + body_font.size + 28) + 84
        with TemporaryDirectory(prefix="wf-decor-board-") as temporary:
            tmp = Path(temporary)
            baseline_views = _capture(case, baseline, ("front",), assets, tmp / "baseline")
            final_views = _capture(case, complete, complete_views, assets, tmp / "complete")
            edit_views = _capture(case, edited, complete_views, assets, tmp / "edited")
            with Image.new("RGB", (board_width, board_height), _PAPER) as board:
                draw = ImageDraw.Draw(board)
                draw.text((_GAP, _GAP), _HEADER, font=body_font, fill=_INK)
                draw.text((_GAP, 59), case.title_ja, font=title_font, fill=_INK)
                xs = [_GAP + col * (_WIDTH + _GAP) for col in range(4)]
                for x, label in zip(xs, ("目標の輪郭", "単純な基準形", "完成", "一部を編集"), strict=True):
                    draw.text((x, 113), label, font=label_font, fill=_INK)
                _paragraph(draw, case.intent_summary_ja, (xs[0], _TOP), _WIDTH, body_font)
                with draw_diagram(case.diagram_spec) as diagram:
                    board.paste(diagram, (xs[0], _TOP + 84))
                draw.multiline_text((xs[0], _TOP + 84 + _HEIGHT + 12),
                                    "薄茶は1段・濃茶は2〜3段\n紺は濃色・灰はくぼみ",
                                    font=body_font, fill=_INK)
                for x, views in zip(xs[1:], (baseline_views, final_views, edit_views), strict=True):
                    _paste_views(board, views, x, _TOP, body_font)
                _paragraph(draw, case.edit_summary_ja, (xs[3], board_height - 76), _WIDTH, body_font)
                board.save(output / f"{case.id}.png")
            summary["cases"][case.id] = {"board": f"{case.id}.png", "title_ja": case.title_ja,
                                         "intent_summary_ja": case.intent_summary_ja,
                                         "edit_summary_ja": case.edit_summary_ja,
                                         "completed_views": list(complete_views), "composed": metrics, "edited": edit_metrics,
                                         "edit_scope": check_decor_edit(case, complete, edited)}
            if case.auto_regular_ir is not None:
                regular_name = f"{case.id}_auto_regular.png"
                regular = {}
                labels = {"detailed": "自動構成を展開した工程", "composed": "独立した明示工程",
                          "edited": "一部を編集", "auto_regular": "規則による自動構成"}
                with Image.new("RGB", (board_width, board_height), _PAPER) as board:
                    draw = ImageDraw.Draw(board)
                    draw.text((_GAP, _GAP), _HEADER, font=body_font, fill=_INK)
                    draw.text((_GAP, 59), f"{case.title_ja} · 規則による自動構成の比較", font=title_font, fill=_INK)
                    for col, (key, ir) in enumerate(compare_decor_variants(case).items()):
                        if key == "composed":
                            views = final_views
                            regular[key] = metrics
                        elif key == "edited":
                            views = edit_views
                            regular[key] = edit_metrics
                        else:
                            volume = compile_authoring_ir(ir).volume
                            views = _capture(case, volume, complete_views, assets, tmp / key)
                            regular[key] = summarize_decor_metrics(evaluate_decor_benchmark(case, support, volume))
                        x = _GAP + col * (_WIDTH + _GAP)
                        draw.text((x, 113), labels[key], font=label_font, fill=_INK)
                        _paste_views(board, views, x, _TOP, body_font)
                        if key == "edited":
                            _paragraph(draw, case.edit_summary_ja, (x, board_height - 76), _WIDTH, body_font)
                    board.save(output / regular_name)
                summary["regular_comparisons"][case.id] = {"board": regular_name, "variants": regular}
    natural_cases = tuple(case for case in cases if case.id in _NATURAL_LIGHT_CASES)
    if natural_cases:
        summary["natural_light_comparison"] = _natural_light_comparison(natural_cases, assets, output, fonts, board_width)
    (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", required=True, type=Path, help="Minecraft 26.4.1 の展開済み素材")
    parser.add_argument("--output", required=True, type=Path, help="比較ボードと summary.json の保存先")
    parser.add_argument("--font", type=Path, help="日本語を表示できるフォント")
    parser.add_argument("--case", action="append", default=[], help="描画する課題 ID。複数回指定できます")
    args = parser.parse_args()
    render_boards(args.assets, args.output, font_path=args.font, case_ids=args.case)


if __name__ == "__main__":
    main()
