"""Ported/Adapted from mc-blueprint-blockdata/src/mcblockdata/colors.py (MIT License).

半透明テクスチャ対応・6 面（down/up/north/south/west/east）OKLab 色抽出と
知覚色変換ユーティリティ。外部色ライブラリに依存せず NumPy で Björn Ottosson の
標準 OKLab 変換を厳密実装する。
"""

from __future__ import annotations

import json
import math
import zipfile
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from worldforge.contracts.types import FACE_ORDER
from worldforge.model.errors import WorldForgeError

QUANTILES: tuple[float, ...] = (0.05, 0.25, 0.5, 0.75, 0.95)
SUMMARY_FACES: tuple[str, ...] = ("top", "side", "bottom")

_NORMALS: dict[str, tuple[int, int, int]] = {
    "west": (-1, 0, 0),
    "east": (1, 0, 0),
    "down": (0, -1, 0),
    "up": (0, 1, 0),
    "north": (0, 0, -1),
    "south": (0, 0, 1),
}
_NORMAL_TO_FACE: dict[tuple[int, int, int], str] = {v: k for k, v in _NORMALS.items()}


def srgb_to_linear(srgb: np.ndarray) -> np.ndarray:
    """0..1 正規化 sRGB 配列を線形 sRGB へ変換する。"""
    arr = np.asarray(srgb, dtype=np.float64)
    return np.where(arr <= 0.04045, arr / 12.92, np.power((arr + 0.055) / 1.055, 2.4))


def linear_to_srgb(linear: np.ndarray) -> np.ndarray:
    """線形 sRGB 配列を 0..1 正規化 sRGB へ変換する。"""
    arr = np.clip(np.asarray(linear, dtype=np.float64), 0.0, 1.0)
    return np.where(arr <= 0.0031308, arr * 12.92, 1.055 * np.power(arr, 1.0 / 2.4) - 0.055)


def linear_to_oklab(linear_rgb: np.ndarray) -> np.ndarray:
    """線形 sRGB (..., 3) を OKLab (..., 3) へ変換する（Björn Ottosson 標準式）。"""
    rgb = np.asarray(linear_rgb, dtype=np.float64)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]

    l_cone = 0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b
    m_cone = 0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b
    s_cone = 0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b

    l_ = np.cbrt(np.maximum(l_cone, 0.0))
    m_ = np.cbrt(np.maximum(m_cone, 0.0))
    s_ = np.cbrt(np.maximum(s_cone, 0.0))

    L = 0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_
    a = 1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_
    b_ch = 0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_
    return np.stack((L, a, b_ch), axis=-1)


def srgb_to_oklab(srgb: np.ndarray) -> np.ndarray:
    """0..1 正規化 sRGB (..., 3) を OKLab (..., 3) へ変換する。"""
    return linear_to_oklab(srgb_to_linear(srgb))


def oklab_to_srgb(oklab: np.ndarray) -> np.ndarray:
    """OKLab (..., 3) を 0..1 正規化 sRGB (..., 3) へ逆変換する。"""
    lab = np.asarray(oklab, dtype=np.float64)
    L, a, b_ch = lab[..., 0], lab[..., 1], lab[..., 2]

    l_ = L + 0.3963377774 * a + 0.2158037573 * b_ch
    m_ = L - 0.1055613458 * a - 0.0638541728 * b_ch
    s_ = L - 0.0894841775 * a - 1.2914855480 * b_ch

    l_cone = l_ * l_ * l_
    m_cone = m_ * m_ * m_
    s_cone = s_ * s_ * s_

    r = +4.0767416621 * l_cone - 3.3077115913 * m_cone + 0.2309699292 * s_cone
    g = -1.2684380046 * l_cone + 2.6097574011 * m_cone - 0.3413193965 * s_cone
    b = -0.0041960863 * l_cone - 0.7034186147 * m_cone + 1.7076147010 * s_cone
    return linear_to_srgb(np.stack((r, g, b), axis=-1))


def rgb255_to_oklab(rgb: tuple[int, int, int]) -> tuple[float, float, float]:
    """0..255 の整数 RGB タプルを OKLab タプルへ変換する。"""
    arr = np.asarray(rgb, dtype=np.float64) / 255.0
    out = srgb_to_oklab(arr)
    return (float(out[0]), float(out[1]), float(out[2]))


def hex_to_oklab(hex_color: str) -> tuple[float, float, float]:
    """``#RRGGBB`` 形式の sRGB 16 進色コードを OKLab へ変換する。"""
    text = hex_color.strip().lstrip("#")
    if len(text) != 6:
        raise WorldForgeError(f"不正な 16 進色コードです: {hex_color!r}")
    try:
        rgb = (int(text[0:2], 16), int(text[2:4], 16), int(text[4:6], 16))
    except ValueError as exc:
        raise WorldForgeError(f"不正な 16 進色コードです: {hex_color!r}") from exc
    return rgb255_to_oklab(rgb)


def oklab_distance(a: Sequence[float], b: Sequence[float]) -> float:
    """2 つの OKLab 色間のユークリッド知覚距離を返す。"""
    d0 = float(a[0]) - float(b[0])
    d1 = float(a[1]) - float(b[1])
    d2 = float(a[2]) - float(b[2])
    return math.sqrt(d0 * d0 + d1 * d1 + d2 * d2)


def extract_rgba_oklab_stats(rgba: np.ndarray) -> dict[str, Any] | None:
    """RGBA 画像配列 ``(H, W, 4)`` (uint8 または 0..1 float) から半透明対応の OKLab 統計を返す。

    不透明ピクセルがなくても ``alpha > 0`` の半透明ピクセル（ステンドグラス・氷等）から
    OKLab 分布と平均アルファ ``alpha``・``translucent`` フラグを算出する。
    """
    arr = np.asarray(rgba, dtype=np.float64)
    if arr.ndim != 3 or arr.shape[2] != 4:
        raise WorldForgeError(f"RGBA 配列の形状は (H, W, 4) である必要があります: {arr.shape}")
    if arr.max(initial=0.0) > 1.0:
        arr = arr / 255.0

    alpha = arr[:, :, 3]
    visible_mask = alpha > (1.0 / 255.0)
    if not np.any(visible_mask):
        return None

    rgb_vis = arr[visible_mask, :3]
    alpha_vis = alpha[visible_mask]
    oklab_pixels = srgb_to_oklab(rgb_vis)

    mean_alpha = float(np.mean(alpha_vis))
    translucent = bool(0.0 < mean_alpha < 0.99 or np.any((alpha_vis > 0.01) & (alpha_vis < 0.99)))

    return {
        "oklab": {
            ch: [round(float(v), 6) for v in np.quantile(oklab_pixels[:, idx], QUANTILES)]
            for idx, ch in enumerate(("L", "a", "b"))
        },
        "median": [
            round(float(np.median(oklab_pixels[:, 0])), 6),
            round(float(np.median(oklab_pixels[:, 1])), 6),
            round(float(np.median(oklab_pixels[:, 2])), 6),
        ],
        "alpha": round(mean_alpha, 4),
        "translucent": translucent,
    }


def _resource(value: str, directory: str) -> str:
    namespace, separator, path = value.partition(":")
    if not separator:
        namespace, path = "minecraft", namespace
    return f"assets/{namespace}/{directory}/{path}"


def _load_model_inherited(
    archive: zipfile.ZipFile, model_id: str, cache: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    if model_id in cache:
        return cache[model_id]
    path = _resource(model_id, "models") + ".json"
    if path not in archive.namelist():
        cache[model_id] = {}
        return {}
    model = json.loads(archive.read(path))
    parent = model.pop("parent", None)
    if parent:
        inherited = _load_model_inherited(archive, parent, cache)
        model = {
            **inherited,
            **model,
            "textures": inherited.get("textures", {}) | model.get("textures", {}),
            "elements": model.get("elements", inherited.get("elements", [])),
        }
    cache[model_id] = model
    return model


def _matches(when: Mapping[str, Any], defaults: Mapping[str, str]) -> bool:
    if "OR" in when:
        return any(_matches(part, defaults) for part in when["OR"])
    if "AND" in when:
        return all(_matches(part, defaults) for part in when["AND"])
    return all(defaults.get(key) in str(value).split("|") for key, value in when.items())


def _state_models(state: Mapping[str, Any], defaults: Mapping[str, str]) -> list[dict[str, Any]]:
    selected: list[dict[str, Any]] = []
    for key, value in state.get("variants", {}).items():
        requirements = dict(part.split("=", 1) for part in key.split(",") if part)
        if _matches(requirements, defaults):
            choices = value if isinstance(value, list) else [value]
            selected.extend(choices)
    if selected:
        return selected
    for part in state.get("multipart", []):
        if _matches(part.get("when", {}), defaults):
            choices = part["apply"] if isinstance(part["apply"], list) else [part["apply"]]
            selected.extend(choices)
    return selected


def _rotate_normal(normal: tuple[int, int, int], part: Mapping[str, Any]) -> tuple[int, int, int]:
    x, y, z = normal
    for _ in range((int(part.get("x", 0)) // 90) % 4):
        y, z = z, -y
    for _ in range((int(part.get("y", 0)) // 90) % 4):
        x, z = -z, x
    return x, y, z


def _cube_faces(element: Mapping[str, Any], part: Mapping[str, Any]) -> set[tuple[int, int, int]]:
    if element.get("rotation", {}).get("angle", 0):
        return set()
    start, end = element["from"], element["to"]
    covered: set[tuple[int, int, int]] = set()
    for face in element.get("faces", {}):
        normal = _NORMALS[face]
        axis = next(i for i, value in enumerate(normal) if value)
        if (start[axis] if normal[axis] < 0 else end[axis]) != (0 if normal[axis] < 0 else 16):
            continue
        if any(start[i] != 0 or end[i] != 16 for i in range(3) if i != axis):
            continue
        covered.add(_rotate_normal(normal, part))
    return covered


def extract_models_from_client_jar(
    client_jar: Path, blocks: Mapping[str, Mapping[str, Any]]
) -> dict[str, dict[str, bool]]:
    """既定状態の継承済みモデルから立方体・交差面・着色面の有無を返す。"""
    result: dict[str, dict[str, bool]] = {}
    with zipfile.ZipFile(client_jar) as archive:
        cache: dict[str, dict[str, Any]] = {}
        names = set(archive.namelist())
        for block_id, block in blocks.items():
            path = _resource(block_id, "blockstates") + ".json"
            if path not in names:
                continue
            state = json.loads(archive.read(path))
            elements: list[dict[str, Any]] = []
            covered: set[tuple[int, int, int]] = set()
            for part in _state_models(state, block.get("default", {})):
                for element in _load_model_inherited(archive, part["model"], cache).get(
                    "elements", []
                ):
                    elements.append(element)
                    covered.update(_cube_faces(element, part))
            full_cube = len(covered) == 6
            result[block_id] = {
                "fullCube": full_cube,
                "cross": bool(elements)
                and not full_cube
                and all(
                    any(a == b for a, b in zip(element["from"], element["to"], strict=True))
                    for element in elements
                ),
                "tinted": any(
                    face.get("tintindex", -1) >= 0
                    for element in elements
                    for face in element.get("faces", {}).values()
                ),
            }
    return result


def extract_faces_from_client_jar(
    client_jar: Path, blocks: Mapping[str, Mapping[str, Any]]
) -> dict[str, dict[str, Any]]:
    """client JAR から半透明対応の 6 面（down/up/north/south/west/east）OKLab 色情報を抽出する。"""
    from PIL import Image

    faces_by_block: dict[str, dict[str, Any]] = {}
    with zipfile.ZipFile(client_jar) as archive:
        names = set(archive.namelist())
        model_cache: dict[str, dict[str, Any]] = {}
        texture_cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}

        def _load_texture(tex_path: str) -> tuple[np.ndarray, np.ndarray]:
            if tex_path not in texture_cache:
                with archive.open(tex_path) as stream, Image.open(stream) as img:
                    rgba = np.asarray(img.convert("RGBA"), dtype=np.float64) / 255.0
                alpha = rgba[:, :, 3]
                vis = alpha > (1.0 / 255.0)
                if np.any(vis):
                    texture_cache[tex_path] = (srgb_to_oklab(rgba[vis, :3]), alpha[vis])
                else:
                    texture_cache[tex_path] = (
                        np.empty((0, 3), dtype=np.float64),
                        np.empty((0,), dtype=np.float64),
                    )
            return texture_cache[tex_path]

        state_names = sorted(
            name
            for name in names
            if name.startswith("assets/minecraft/blockstates/") and name.endswith(".json")
        )
        for state_name in state_names:
            block_id = "minecraft:" + Path(state_name).stem
            info = blocks.get(block_id)
            if info is None:
                continue
            state = json.loads(archive.read(state_name))
            by_face_pixels: dict[str, list[np.ndarray]] = defaultdict(list)
            by_face_alphas: dict[str, list[np.ndarray]] = defaultdict(list)
            by_face_tinted: dict[str, bool] = defaultdict(bool)

            for part in _state_models(state, info.get("default", {})):
                model = _load_model_inherited(archive, part["model"], model_cache)
                textures = {
                    key: value["sprite"] if isinstance(value, dict) else value
                    for key, value in model.get("textures", {}).items()
                }
                for element in model.get("elements", []):
                    for direction, face_data in element.get("faces", {}).items():
                        if direction not in _NORMALS:
                            continue
                        texture = face_data.get("texture", "")
                        seen: set[str] = set()
                        while isinstance(texture, str) and texture.startswith("#"):
                            key = texture[1:]
                            if key in seen or key not in textures:
                                break
                            seen.add(key)
                            texture = textures[key]
                        if not isinstance(texture, str) or texture.startswith("#"):
                            continue
                        texture_name = _resource(texture, "textures") + ".png"
                        if texture_name not in names:
                            continue
                        oklab_px, alpha_px = _load_texture(texture_name)
                        if len(oklab_px) == 0:
                            continue
                        world_normal = _rotate_normal(
                            _NORMALS[face_data.get("cullface", direction)], part
                        )
                        face_name = _NORMAL_TO_FACE[world_normal]
                        by_face_pixels[face_name].append(oklab_px)
                        by_face_alphas[face_name].append(alpha_px)
                        if face_data.get("tintindex", -1) >= 0:
                            by_face_tinted[face_name] = True

            if by_face_pixels:
                faces_out: dict[str, Any] = {}
                for face_name in FACE_ORDER:
                    if face_name not in by_face_pixels:
                        continue
                    px = np.concatenate(by_face_pixels[face_name], axis=0)
                    al = np.concatenate(by_face_alphas[face_name], axis=0)
                    mean_alpha = float(np.mean(al))
                    translucent = bool(
                        0.0 < mean_alpha < 0.99 or np.any((al > 0.01) & (al < 0.99))
                    )
                    faces_out[face_name] = {
                        "oklab": {
                            ch: [round(float(v), 6) for v in np.quantile(px[:, i], QUANTILES)]
                            for i, ch in enumerate(("L", "a", "b"))
                        },
                        "median": [
                            round(float(np.median(px[:, 0])), 6),
                            round(float(np.median(px[:, 1])), 6),
                            round(float(np.median(px[:, 2])), 6),
                        ],
                        "alpha": round(mean_alpha, 4),
                        "translucent": translucent,
                        "tinted": bool(by_face_tinted[face_name]),
                    }
                faces_by_block[block_id] = faces_out
    return faces_by_block
