"""WorldForge ライブワールド連携・3相混在差分・安全 Undo パッケージ。"""

from worldforge.bridge.diff import (
    AIR,
    BlockCategory,
    BlockOp,
    ThreePhaseDiff,
    classify_block,
    coupled_positions,
    is_air,
    is_block_entity,
    plan_three_phase_diff,
    support_positions,
)
from worldforge.bridge.gdmc_adapter import (
    GDMC_LATEST_VERIFIED_MC_VERSION,
    GDMC_LATEST_VERIFIED_RELEASE,
    TARGET_BASELINE_MC_VERSION,
    GdmcHttpBridge,
)
from worldforge.bridge.protocol import (
    ApplyPhaseResult,
    BridgeConnectionError,
    LiveWorldBridge,
    SimulatedMinecraftBridge,
    TargetCapabilities,
    WorldSnapshot,
)
from worldforge.bridge.undo_journal import (
    ApplyResult,
    CellRecord,
    LiveSessionManager,
    TransactionRecord,
    UndoJournal,
    UndoResult,
    UnsafeBlockEntityOverwriteError,
)

__all__ = [
    "AIR",
    "ApplyPhaseResult",
    "ApplyResult",
    "BlockCategory",
    "BlockOp",
    "BridgeConnectionError",
    "CellRecord",
    "GDMC_LATEST_VERIFIED_MC_VERSION",
    "GDMC_LATEST_VERIFIED_RELEASE",
    "GdmcHttpBridge",
    "LiveSessionManager",
    "LiveWorldBridge",
    "SimulatedMinecraftBridge",
    "TARGET_BASELINE_MC_VERSION",
    "TargetCapabilities",
    "ThreePhaseDiff",
    "TransactionRecord",
    "UndoJournal",
    "UndoResult",
    "UnsafeBlockEntityOverwriteError",
    "WorldSnapshot",
    "classify_block",
    "coupled_positions",
    "is_air",
    "is_block_entity",
    "plan_three_phase_diff",
    "support_positions",
]
