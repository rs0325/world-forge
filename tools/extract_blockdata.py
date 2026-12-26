"""Minecraft バージョン別完全版 BlockData v3・二重形状プールバンドルの事前抽出スクリプト。

使用例:
    python tools/extract_blockdata.py --version 26.4.1 --into-package
    python tools/extract_blockdata.py --version 26.4.1 --into-cache
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
PYTHON_SRC = REPO_ROOT / "python"
if str(PYTHON_SRC) not in sys.path:
    sys.path.insert(0, str(PYTHON_SRC))

from worldforge.blockdata.extract_cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
