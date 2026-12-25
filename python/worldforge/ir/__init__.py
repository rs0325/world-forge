"""WorldForge セマンティック建築 IR 正規化器・部品/屋根コンパイラ公開 API。"""

from worldforge.ir.compiler import compile_authoring_ir, patch_part
from worldforge.ir.normalizer import (
    make_horizontal_frame,
    make_wall_frame,
    normalize_authoring_ir,
)
from worldforge.ir.parts import compile_part, resolve_part_template
from worldforge.ir.roof import compile_gable_roof
from worldforge.ir.schema import (
    AUTHORING_IR_VERSION,
    NORMALIZED_IR_VERSION,
    STAGES,
    ClearanceReservation,
    CompileNotice,
    CompileResult,
    LocalFrame,
    NormalizedBuilding,
    NormalizedIR,
    NormalizedPart,
    NormalizedRoof,
    NormalizedStory,
    load_parts_catalog,
)

__all__ = [
    "AUTHORING_IR_VERSION",
    "NORMALIZED_IR_VERSION",
    "STAGES",
    "ClearanceReservation",
    "CompileNotice",
    "CompileResult",
    "LocalFrame",
    "NormalizedBuilding",
    "NormalizedIR",
    "NormalizedPart",
    "NormalizedRoof",
    "NormalizedStory",
    "compile_authoring_ir",
    "compile_gable_roof",
    "compile_part",
    "load_parts_catalog",
    "make_horizontal_frame",
    "make_wall_frame",
    "normalize_authoring_ir",
    "patch_part",
    "resolve_part_template",
]
