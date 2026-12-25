# WorldForge 検査 Viewer

mc-blueprint-viewer（develop、f91f46a、MIT）を移植。ライセンスは
`../third_party/LICENSES/mc-blueprint-viewer.MIT` に収録。Minecraft のアセットは同梱しない。

## 検証

Node.js 24 と npm 11 を使用する。リポジトリ直下で Python 3.12 の専用環境に
本体と dev 依存を導入してから、PowerShell で以下を実行する。

```powershell
Push-Location viewer
npm.cmd ci
npm.cmd run build
npm.cmd test
Pop-Location
.venv/Scripts/python.exe -m pip install playwright Pillow
.venv/Scripts/python.exe -m playwright install chromium --only-shell
$env:WF_RENDER_SMOKE = '1'
.venv/Scripts/python.exe -m pytest tests/unit/test_render_scene.py tests/test_render_headless.py
```

## 検査撮影

```python
from pathlib import Path
from worldforge.render.scene import export_scene
from worldforge.render.headless import ShotSpec, render_shots

scene = export_scene(volume)
Path("scene.json.gz").write_bytes(scene)
shots = [ShotSpec("north", revision=1, view="north")]
legends = render_shots(scene, shots, Path("shots"), synthetic=True)
```

`volume` は配置済みの BlockVolume。撮影にはビルド済みの viewer/dist が必要。
Playwright のリクエストをプロファイル内で処理するため、HTTP サーバーは不要。
合成モードは市松模様と簡略形状による検証専用で、向きや全プロパティは再現しない。
実データ使用時は `synthetic=True` を外し、26.4.1 の `assets/minecraft/` を含む
ディレクトリを `assets=Path(...)` で渡す。通常モデルの光特性は M0 の簡略値。

## ブラウザ API

`window.viewer.ready` を待ってから各変更を await する。範囲はすべて
WorldForge ワールド座標で最小・最大ブロックを両方含む。Viewer 内で scene.origin を引く。

- `setClipBox([[x0,y0,z0],[x1,y1,z1]])` で表示領域を限定し、null で解除する。
- `frameBounds(bounds, {view})` は断面と ROI の共通部分から空気を除いて構図を決める。
  bounds が null なら断面全域を対象とする。ROI 外の遮蔽物も除く場合は setClipBox を併用する。
  視点は north、south、east、west、north_east、north_west、south_east、south_west、
  top、eave_upward。北は −Z。
- `setPreset('inspection_edge')` で影を切り、均等な半球照明と 1 px の輪郭強調を使う。
- `setOverlays({shotId, revision, violations, labelSourceIds})` で検査情報を置き換える。
  labelSourceIds 省略時は範囲内の違反に関係する生成元を優先し、最大8件を表示する。
  空配列で生成元表示を解除する。
- `getOverlayLegend()` は shotId、revision、pendingChunkCount、badges、sourceLabels を返す。
  数値の sources[].id は scene 内の参照で、部位識別には sources[].sourceId を使う。
  撮影前に ready が true、pendingChunkCount が 0 であることを確認し、重畳用 canvas を含む
  viewport 全体を撮影する。
