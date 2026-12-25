"""mc-blueprint/src/mcblueprint/render.py (MIT) の隔離撮影方式を移植。"""

import json
import re
from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import unquote, urlsplit

from worldforge.contracts.types import (
    ShotSpec as ContractShotSpec,
    ViolationItem,
    ViolationReport,
)
from worldforge.model.vec import AABB
from worldforge.storage.output_lock import lock_paths

from .scene import MINECRAFT_VERSION

_DIST = Path(__file__).resolve().parents[3] / "viewer" / "dist"
_ORIGIN = "https://worldforge.invalid"
Bounds = tuple[tuple[int, int, int], tuple[int, int, int]]


def _normalize_bounds(box: Bounds | AABB | None) -> Bounds | None:
    if box is None:
        return None
    if isinstance(box, AABB):
        return (
            (box.min.x, box.min.y, box.min.z),
            (box.max.x, box.max.y, box.max.z),
        )
    return box


def _normalize_violation(item: dict | ViolationItem) -> dict:
    if isinstance(item, ViolationItem):
        return {
            "violationId": item.violation_id,
            "badge": item.badge,
            "code": item.code,
            "severity": item.severity,
            "sourceId": item.source_id,
            "bounds": [item.bounds.min.to_list(), item.bounds.max.to_list()],
        }
    return item


def _infer_view(spec: ContractShotSpec) -> str:
    if spec.kind == "eave_upward":
        return "eave_upward"
    if spec.kind == "top":
        return "top"
    if spec.camera is not None:
        dx = spec.camera.position[0] - spec.camera.target[0]
        dz = spec.camera.position[2] - spec.camera.target[2]
        if abs(dx) > 1e-6 or abs(dz) > 1e-6:
            if spec.kind in ("orbit", "violation_closeup") and abs(dx) > 0.5 and abs(dz) > 0.5:
                ns = "south" if dz >= 0 else "north"
                ew = "east" if dx >= 0 else "west"
                return f"{ns}_{ew}"
            if abs(dz) >= abs(dx):
                return "south" if dz >= 0 else "north"
            return "east" if dx >= 0 else "west"
    return "south_east" if spec.kind in ("orbit", "violation_closeup") else "south"


@dataclass(frozen=True)
class ShotSpec:
    """撮影単位。bounds は構図、clip_box は表示範囲。どちらもワールド座標の閉区間。"""

    shot_id: str
    revision: int
    view: str = "north"
    bounds: Bounds | AABB | None = None
    clip_box: Bounds | AABB | None = None
    violations: list[dict | ViolationItem] = field(default_factory=list)
    label_source_ids: list[str] | None = None


def shot_from_contract(
    spec: ContractShotSpec,
    report: ViolationReport | None = None,
    *,
    revision: int | None = None,
    view: str | None = None,
    bounds: Bounds | AABB | None = None,
) -> ShotSpec:
    """共有契約の ShotSpec と ViolationReport からヘッドレス撮影用 ShotSpec を生成する。"""
    overlays = spec.overlays
    violations: list[dict | ViolationItem] = []
    if report is not None and (overlays is None or overlays.show_violation_badges):
        if overlays is not None and overlays.violation_ids:
            wanted = set(overlays.violation_ids)
            violations = [v for v in report.violations if v.violation_id in wanted]
        else:
            violations = list(report.violations)
    label_source_ids: list[str] | None = None
    if overlays is not None:
        if not overlays.show_source_labels:
            label_source_ids = []
        elif overlays.source_ids:
            label_source_ids = list(overlays.source_ids)
    clip = spec.clip_box if spec.clip_box is not None else (
        spec.camera.clip_box if spec.camera is not None else None
    )
    resolved_revision = revision if revision is not None else (report.revision if report is not None else 0)
    return ShotSpec(
        shot_id=spec.shot_id,
        revision=resolved_revision,
        view=view or _infer_view(spec),
        bounds=_normalize_bounds(bounds),
        clip_box=_normalize_bounds(clip),
        violations=violations,
        label_source_ids=label_source_ids,
    )


def _synthetic(route, path: str) -> None:
    """外部データを使わず検査用の直方体と市松模様を返す。"""
    if "/blockstates/" in path:
        route.fulfill(json={"variants": {"": {"model": f"minecraft:block/{Path(path).stem}"}}})
    elif "/models/" in path:
        faces = {side: {"texture": "#all", "cullface": side}
                 for side in ("north", "south", "east", "west", "up", "down")}
        height = 8 if path.endswith(("_slab.json", "_stairs.json")) else 16
        elements = [{"from": [0, 0, 0], "to": [16, height, 16], "faces": faces}]
        if path.endswith("_stairs.json"):
            elements.append({"from": [0, 8, 8], "to": [16, 16, 16], "faces": faces})
        route.fulfill(json={"textures": {"all": "minecraft:block/checker"}, "elements": elements})
    elif "/textures/" in path:
        from PIL import Image

        image = Image.new("RGB", (16, 16), "#CCAB77")
        image.paste("#967449", (0, 0, 8, 8))
        image.paste("#967449", (8, 8, 16, 16))
        buffer = BytesIO()
        image.save(buffer, format="PNG")
        route.fulfill(body=buffer.getvalue(), content_type="image/png")
    else:
        route.fulfill(status=404)


def render_shots(
    scene: bytes, shots: list[ShotSpec], output: Path, *,
    assets: Path | None = None, synthetic: bool = False, width: int = 960, height: int = 720,
) -> list[dict]:
    """export_scene の結果を撮影し、各 shot_id の PNG と JSON を保存して凡例を順に返す。

    assets は assets/minecraft を含む展開先。合成モードはテスト専用。
    同一出力先の競合は BlockingIOError、描画不足は RuntimeError とする。
    """
    from playwright.sync_api import sync_playwright

    if not synthetic and assets is None:
        raise ValueError("アセットの展開先を指定してください")
    if not (_DIST / "index.html").is_file():
        raise FileNotFoundError("先に viewer で npm run build を実行してください")
    ids = [shot.shot_id for shot in shots]
    if len(set(ids)) != len(ids) or any(not re.fullmatch(r"[\w.-]+", key) for key in ids):
        raise ValueError("shot_id は重複のないファイル名で指定してください")

    def serve(route):
        url = urlsplit(route.request.url)
        if url.scheme != "https" or url.netloc != "worldforge.invalid":
            route.abort()
            return
        path = unquote(url.path)
        if path == "/api/scene":
            route.fulfill(body=scene, content_type="application/octet-stream")
            return
        prefix = f"/api/assets/{MINECRAFT_VERSION}/"
        if path.startswith(prefix):
            path = path.removeprefix(prefix)
            if synthetic:
                _synthetic(route, path)
                return
            root = assets.resolve()
        else:
            root = _DIST
            path = path[1:] or "index.html"
        file = (root / path).resolve()
        if not file.is_relative_to(root) or not file.is_file():
            route.fulfill(status=404)
        elif file.suffix == ".js":
            route.fulfill(path=file, content_type="text/javascript")
        else:
            route.fulfill(path=file)

    legends = []
    with lock_paths(output), TemporaryDirectory(prefix="wf-shot-") as profile, sync_playwright() as pw:
        output.mkdir(parents=True, exist_ok=True)
        context = pw.chromium.launch_persistent_context(
            profile, headless=True, viewport={"width": width, "height": height},
            args=["--enable-unsafe-swiftshader"], service_workers="block",
        )
        try:
            context.route("**/*", serve)
            page = context.new_page()
            errors = []
            page.on("pageerror", lambda error: errors.append(str(error)))
            page.on("console", lambda msg: errors.append(msg.text) if msg.type == "error" else None)
            page.goto(f"{_ORIGIN}/?still=front&preset=inspection_edge")
            page.wait_for_function("window.viewer?.ready || document.querySelector('#status').role === 'alert'")
            if not page.evaluate("window.viewer?.ready"):
                raise RuntimeError(page.locator("#status").inner_text())
            for shot in shots:
                legend = page.evaluate("""async s => {
                    const v = window.viewer
                    await v.setClipBox(s.clipBox)
                    await v.frameBounds(s.bounds, {view: s.view})
                    await v.setOverlays(s.overlay)
                    return v.getOverlayLegend()
                }""", {
                    "clipBox": _normalize_bounds(shot.clip_box),
                    "bounds": _normalize_bounds(shot.bounds),
                    "view": shot.view,
                    "overlay": {
                        "shotId": shot.shot_id,
                        "revision": shot.revision,
                        "violations": [_normalize_violation(v) for v in shot.violations],
                        "labelSourceIds": shot.label_source_ids,
                    },
                })
                if legend["pendingChunkCount"] or errors:
                    raise RuntimeError(f"描画未完了: {shot.shot_id}, 残り {legend['pendingChunkCount']} 件 {errors}")
                page.screenshot(path=output / f"{shot.shot_id}.png")
                (output / f"{shot.shot_id}.json").write_text(
                    json.dumps(legend, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
                )
                legends.append(legend)
        finally:
            context.close()
    return legends
