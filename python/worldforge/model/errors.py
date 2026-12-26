"""Ported/Adapted from mc-blueprint/src/mcblueprint/errors.py (MIT License).

WorldForge 共通の例外および検証エラー型。
"""

from __future__ import annotations

from dataclasses import dataclass


class WorldForgeError(Exception):
    """I/O・構文・内部整合性エラーの基底例外。"""


class FullBlockDataMissingError(WorldForgeError):
    """指定バージョンの事前抽出済み完全版 BlockData バンドルが存在しない場合の例外。"""


class FullBlockDataMissingWarning(UserWarning):
    """完全版 BlockData バンドル不在のため代表データへフォールバックする際の警告。"""


@dataclass(frozen=True)
class ValidationError:
    """構造・入力の検証で検出された1件の問題。"""

    path: str
    message: str
    op_type: str | None = None
    value: object | None = None
    kind: str = "semantic"

    def format(self) -> str:
        header = f"ERROR {self.path}" if self.path else "ERROR (top level)"
        if self.op_type:
            header += f" ({self.op_type})"
        lines = [header, f"  {self.message}"]
        if self.value is not None:
            lines.append(f"  Current value: {self.value}")
        return "\n".join(lines)


class WorldForgeValidationError(WorldForgeError):
    """検証エラー一覧を保持する例外。"""

    def __init__(self, errors: list[ValidationError]) -> None:
        self.errors = list(errors)
        count = len(self.errors)
        noun = "error" if count == 1 else "errors"
        super().__init__(f"{count} {noun} found.")
