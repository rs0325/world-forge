"""単一 HTML の派生データ、採点結果とアセット非混入の検証。"""

import getpass
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

from worldforge.blockdata.html_report import (
    build_block_inspector_dataset,
    generate_block_attribute_report,
    render_block_attribute_html,
)
from worldforge.blockdata.index import load_full_block_index, representative_block_index
from worldforge.ir.palette_resolver import (
    USAGE_LOCATIONS,
    compute_directional_accent_adjustment,
    compute_information_scalar,
    compute_mixing_compatibility,
    resolve_visual_profile,
)


def _check_html(html: str) -> dict:
    raw = html.encode()
    for signature in (b"\x89PNG", b"PK\x03\x04", b"PK\x05\x06", b"PK\x01\x02"):
        assert signature not in raw
    assert not re.search(
        r'data:image/|base64|iVBORw0KGgo|UEsDB|file:/{2}|[a-z]:[\\/]|'
        r'(?<![A-Za-z0-9_])users[\\/]|/(?:home|tmp|private|mnt|var|opt)/|\\\\[^\\]+\\|'
        r'"(?:elements|parent|textures|variants|multipart|uv|from|to)"\s*:|'
        r'https?://|fetch\(|XMLHttpRequest|WebSocket',
        html, re.I,
    )
    for user in {getpass.getuser(), Path.home().name}:
        if user:
            assert not re.search(re.escape(user), html, re.I)
    assert "default-src 'none'" in html
    assert 'type="file" accept=".jar,.zip"' in html
    assert 'DecompressionStream("deflate-raw")' in html
    assert "Object.entries(values)" in html
    assert '"pattern_conflict": "模様競合"' in html
    return json.loads(html.split('id="dataset" type="application/json">', 1)[1].split("</script>", 1)[0])


def test_full_report_profiles_and_swatches(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    index = load_full_block_index("26.4.1")
    path = generate_block_attribute_report(index=index, top_mix_k=0)
    assert path == Path(".wf-cache/reports/block_attributes_26_4_1.html")
    data = _check_html(path.read_text(encoding="utf-8"))
    blocks = {b["id"]: b for b in data["blocks"]}
    assert len(blocks) == 1311
    assert sum(b["multiFace"] for b in blocks.values()) == 192
    assert sum(len(b["profiles"]) > 1 for b in blocks.values()) == 74
    assert blocks["minecraft:infested_stone"]["excluded"]
    assert not any(b["mix"] for b in blocks.values())
    assert len(blocks["minecraft:stone"]["themeAffinity"]) == 8
    assert blocks["minecraft:stone"]["faces"]["up"]["hex"] == "#7F7F7F"
    assert any(0 < b["faces"]["up"]["alpha"] < 1 for b in blocks.values())
    for bid in ("minecraft:oak_log", "minecraft:white_carpet", "minecraft:grass_block"):
        block = blocks[bid]
        assert set(block["faces"]) == {"up", "down", "west", "east", "north", "south", "side"}
        for face, swatch in block["faces"].items():
            lab = index.get(bid).face_oklab[face]
            assert swatch["oklab"] == (list(lab) if lab else None)
            assert swatch["profile"]["face"] == face
        for axis, profiles in block["profiles"].items():
            assert tuple(profiles) == USAGE_LOCATIONS
            state = bid if axis == "auto" else f"{bid}[axis={axis}]"
            for usage, actual in profiles.items():
                profile = resolve_visual_profile(state, index, usage=usage)
                assert actual["face"] == profile.target_face
                assert actual["axis"] == dict(profile.effective_state.properties).get("axis")
                assert actual["directionality"] == profile.directionality_kind
                assert actual["information"] == compute_information_scalar(profile)
                lab = profile.target_oklab
                assert actual["oklab"] == (list(lab) if lab else None)
                assert len(actual["attributes"]) == 8
                for key, value in actual["attributes"].items():
                    assert value == getattr(profile, key)


def test_representative_mix_ranking_and_adjustments():
    index = representative_block_index()
    data = build_block_inspector_dataset(index, top_mix_k=3, include_excluded=False)
    blocks = _check_html(render_block_attribute_html(data))["blocks"]
    assert all(not b["excluded"] for b in blocks)
    base = max(blocks, key=lambda b: len(b["mix"]))
    assert len(base["mix"]) == 3
    bid = base["id"]
    pairs = [compute_mixing_compatibility(bid, b["id"], index) for b in blocks if b != base]
    ranked = sorted((p for p in pairs if p.compatible), key=lambda p: (-p.score, p.block_b))
    for item, pair in zip(base["mix"], ranked[:3], strict=True):
        assert item["id"] == pair.block_b
        assert item["score"] == pair.score
        assert item["penalties"] == dict(pair.penalties)
        adj = compute_directional_accent_adjustment(bid, item["id"], index)
        assert item["adjustment"] == {
            key: getattr(adj, key)
            for key in ("rest_bonus", "salience_penalty", "same_sub_bonus", "weight_multiplier")
        }


def test_cli_representative(tmp_path):
    tool = Path(__file__).resolve().parents[2] / "tools/generate_block_attribute_report.py"
    output = tmp_path / "reports" / "sample.html"
    subprocess.run([
        sys.executable, str(tool), "--representative", "--output", str(output), "--top-mix-k", "1"
    ], cwd=tmp_path, check=True)
    data = _check_html(output.read_text(encoding="utf-8"))
    assert data["representative"]
    assert max(len(b["mix"]) for b in data["blocks"]) == 1


def test_invalid_limit_and_script_escape():
    with pytest.raises(ValueError, match="top_mix_k"):
        build_block_inspector_dataset(top_mix_k=-1)
    value = "</script><script>alert(1)</script>"
    html = render_block_attribute_html({"version": value, "blocks": []})
    assert value not in html
    assert _check_html(html)["version"] == value
