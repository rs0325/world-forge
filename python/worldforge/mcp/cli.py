"""WorldForge MCP サービスと単一 StateStore / InspectionState を共有する薄い CLI ラッパー。

状態機械・楽観ロック・撮影キャッシュ・検証エンジンを二重実装せず、
``WorldForgeService`` を直接呼び出して JSON 出力と終了コードを返す。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from mcp.types import ImageContent, TextContent

from worldforge.mcp.server import WorldForgeService
from worldforge.model.errors import WorldForgeError
from worldforge.render.camera_planner import MAX_STAGE_SHOTS
from worldforge.storage.state_store import RevisionConflict


def _load_json_arg(raw: str) -> dict[str, Any]:
    """JSON 文字列または JSON ファイルパスを読み込んで辞書を返す。"""
    candidate = Path(raw)
    if candidate.is_file():
        text = candidate.read_text(encoding="utf-8")
    else:
        text = raw
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        raise WorldForgeError(f"JSON の解析に失敗しました: {exc}") from exc
    if not isinstance(parsed, dict):
        raise WorldForgeError("JSON 入力はオブジェクト (dict) である必要があります")
    return parsed


def _emit_json(payload: Any, *, stream: Any = None) -> None:
    target = stream if stream is not None else sys.stdout
    target.write(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="worldforge-cli",
        description="WorldForgeService と単一 InspectionState を共有する薄い CLI ラッパー",
    )
    parser.add_argument(
        "--state-root",
        default=os.environ.get("WORLDFORGE_STATE_ROOT", ".worldforge-state"),
        help="StateStore の保存ルートディレクトリ",
    )
    parser.add_argument(
        "--assets-dir",
        default=os.environ.get("WORLDFORGE_ASSETS_DIR"),
        help="Viewer レンダリング用アセットディレクトリ（任意）",
    )
    parser.add_argument("--project-root", help="配置制約 TOML を検出するディレクトリ（既定は作業ディレクトリ）")

    sub = parser.add_subparsers(dest="command", required=True)

    # compose
    p_compose = sub.add_parser("compose", help="Authoring IR をコンパイル・検証・保存する")
    p_compose.add_argument("--ir", required=True, help="Authoring IR の JSON パスまたは JSON 文字列")
    p_compose.add_argument("--build-id", default=None, help="ビルド ID（省略時は自動生成）")
    p_compose.add_argument("--target-stage", default=None, help="対象ステージ名")
    p_compose.add_argument("--expected-revision", type=int, default=None, help="既存ビルド更新時の期待 revision")
    p_compose.add_argument("--constraints", help="プロジェクト設定を上書きする配置制約 TOML")

    # patch
    p_patch = sub.add_parser("patch", help="単一 sourceId 部品を楽観ロック付きで局所修正する")
    p_patch.add_argument("--build-id", required=True, help="ビルド ID")
    p_patch.add_argument("--expected-revision", type=int, required=True, help="期待 revision")
    p_patch.add_argument("--target-source-id", required=True, help="対象部品の不変 sourceId")
    patch_group = p_patch.add_mutually_exclusive_group(required=True)
    patch_group.add_argument("--patch", default=None, help="パッチ内容の JSON パスまたは JSON 文字列")
    patch_group.add_argument("--delete", action="store_true", help="対象部品を削除する (patch=None)")

    # inspect
    p_inspect = sub.add_parser("inspect", help="ROI または Stage 確定差分で撮影し単一 InspectionState を更新する")
    p_inspect.add_argument("--build-id", required=True, help="ビルド ID")
    p_inspect.add_argument("--shot-id", action="append", default=None, help="明示指定する shot_id（複数指定可）")
    p_inspect.add_argument("--stage-lock", action="store_true", help="Stage 確定用の不足必須ショットを撮影する")
    p_inspect.add_argument("--synthetic", action="store_true", help="合成レンダリングモードを使用する")
    p_inspect.add_argument("--assets", default=None, help="レンダリング用アセットディレクトリ上書き")
    p_inspect.add_argument("--max-shots", type=int, default=MAX_STAGE_SHOTS, help="最大撮影枚数")
    p_inspect.add_argument("--width", type=int, default=640, help="出力画像幅")
    p_inspect.add_argument("--height", type=int, default=480, help="出力画像高さ")

    # advance
    p_advance = sub.add_parser("advance", help="隣接 Stage 遷移または最終 Stage 確定を行う")
    p_advance.add_argument("--build-id", required=True, help="ビルド ID")
    p_advance.add_argument("--expected-revision", type=int, required=True, help="期待 revision")
    p_advance.add_argument("--target-stage", required=True, help="遷移先ステージ名")

    # export
    p_export = sub.add_parser("export", help="確定済みビルドを .schem / .litematic へ静的出力する")
    p_export.add_argument("--build-id", required=True, help="ビルド ID")
    p_export.add_argument("--output", required=True, help="出力ファイルパス")
    p_export.add_argument("--format", choices=("schem", "litematic"), default="schem", help="出力形式")
    p_export.add_argument("--name", default=None, help="litematic 内部名称（任意）")

    # verify
    p_verify = sub.add_parser("verify", help="保存済みビルドを現在の VerificationEngine で再検証する")
    p_verify.add_argument("--build-id", required=True, help="ビルド ID")
    p_verify.add_argument("--stage", default=None, help="検証対象ステージ上書き（省略時は現在ステージ）")

    # status
    p_status = sub.add_parser("status", help="保存済みビルドの現在状態と InspectionState を表示する")
    p_status.add_argument("--build-id", required=True, help="ビルド ID")

    return parser


def _handle_inspect(service: WorldForgeService, args: argparse.Namespace) -> dict[str, Any]:
    result = service.inspect_build(
        args.build_id,
        shot_ids=args.shot_id,
        stage_lock=args.stage_lock,
        synthetic=args.synthetic,
        assets=args.assets,
        max_shots=args.max_shots,
        width=args.width,
        height=args.height,
    )
    summary: dict[str, Any] = {}
    image_count = 0
    for block in result.content:
        if isinstance(block, TextContent) and not summary:
            try:
                parsed = json.loads(block.text)
                if isinstance(parsed, dict):
                    summary = parsed
            except json.JSONDecodeError:
                summary = {"text": block.text}
        elif isinstance(block, ImageContent):
            image_count += 1

    state = service.state_store.load(args.build_id)
    return {
        "summary": summary,
        "imageCount": image_count,
        "inspection": state.inspection.to_dict() if state is not None else None,
    }


def _handle_verify(service: WorldForgeService, args: argparse.Namespace) -> tuple[dict[str, Any], int]:
    current = service.state_store.load(args.build_id)
    if current is None:
        raise WorldForgeError(f"ビルドが見つかりません: {args.build_id!r}")
    target_stage = args.stage if args.stage is not None else current.stage
    compile_result = service._compile_saved(current, target_stage=target_stage)
    report = service._verify_compile_result(
        compile_result,
        build_id=args.build_id,
        revision=current.revision,
    )
    payload = {
        **compile_result.metadata,
        "buildId": args.build_id,
        "revision": current.revision,
        "stage": target_stage,
        "report": report.to_dict(),
    }
    return payload, (0 if report.passed else 1)


def _handle_status(service: WorldForgeService, args: argparse.Namespace) -> dict[str, Any]:
    current = service.state_store.load(args.build_id)
    if current is None:
        raise WorldForgeError(f"ビルドが見つかりません: {args.build_id!r}")
    last_report = current.metadata.get("lastReport")
    report_summary = last_report.get("summary") if isinstance(last_report, dict) else None
    return {
        "buildId": current.build_id,
        "revision": current.revision,
        "stage": current.stage,
        "minecraftVersion": current.minecraft_version,
        "constraints": current.metadata.get("constraints"),
        "dataVersion": current.data_version,
        "stageLocked": bool(current.metadata.get("stageLocked", False)),
        "finalized": bool(current.metadata.get("finalized", False)),
        "inspection": current.inspection.to_dict(),
        "lastReportSummary": report_summary,
    }


def main(argv: Sequence[str] | None = None) -> int:
    """WorldForge CLI エントリポイント。JSON を標準出力へ書き出し終了コードを返す。"""
    parser = _build_parser()
    try:
        args = parser.parse_args(list(argv) if argv is not None else None)
    except SystemExit as exc:
        return int(exc.code) if isinstance(exc.code, int) else 2

    service = WorldForgeService(
        args.state_root,
        assets_dir=args.assets_dir,
        project_root=args.project_root,
    )

    try:
        if args.command == "compose":
            ir_data = _load_json_arg(args.ir)
            payload = service.compose_scene(
                ir_data,
                build_id=args.build_id,
                target_stage=args.target_stage,
                expected_revision=args.expected_revision,
                constraints_path=args.constraints,
            )
            _emit_json(payload)
            return 0

        if args.command == "patch":
            patch_data = None if args.delete else _load_json_arg(args.patch)
            payload = service.patch_scene_part(
                args.build_id,
                args.expected_revision,
                args.target_source_id,
                patch_data,
            )
            _emit_json(payload)
            return 0

        if args.command == "inspect":
            payload = _handle_inspect(service, args)
            _emit_json(payload)
            return 0

        if args.command == "advance":
            payload = service.advance_stage(
                args.build_id,
                args.expected_revision,
                args.target_stage,
            )
            _emit_json(payload)
            return 0

        if args.command == "export":
            payload = service.export_build(
                args.build_id,
                args.output,
                format=args.format,
                name=args.name,
            )
            _emit_json(payload)
            return 0

        if args.command == "verify":
            payload, code = _handle_verify(service, args)
            _emit_json(payload)
            return code

        if args.command == "status":
            payload = _handle_status(service, args)
            _emit_json(payload)
            return 0

        raise WorldForgeError(f"未対応のコマンドです: {args.command!r}")

    except RevisionConflict as exc:
        _emit_json(
            {
                "error": "RevisionConflict",
                "message": str(exc),
                "currentRevision": exc.revision,
            }
        )
        return 1
    except WorldForgeError as exc:
        _emit_json({"error": type(exc).__name__, "message": str(exc)})
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
