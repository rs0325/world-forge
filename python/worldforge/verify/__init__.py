"""WorldForge 検証エンジン (WF-14a + WF-14b: 接触・連結・ピンホール・片持ち・通行・意味/生存・累積 Stage ゲート)。"""

from worldforge.verify.cantilever import (
    DEFAULT_CANTILEVER_LIMIT,
    DEFAULT_EAVE_CANTILEVER_LIMIT,
    HANGING_SUPPORT_WEIGHT,
    HORIZONTAL_STEP_WEIGHT,
    STRUCTURAL_CORBEL_WEIGHT,
    VERTICAL_SUPPORT_WEIGHT,
    CantileverAnalysis,
    analyze_cantilever,
    detect_cantilever_and_column_violations,
)
from worldforge.verify.clearance import (
    ClearanceInput,
    ClearanceReservation,
    detect_clearance_intrusions,
)
from worldforge.verify.connectivity import (
    ConnectivityAnalysis,
    analyze_connectivity,
    detect_ungrounded_components,
)
from worldforge.verify.contact import (
    DEFAULT_CONTACT_PIXEL_THRESHOLD,
    FENCE_RAIL_CONTACT_MIN_PIXELS,
    ContactAnalysis,
    ShapeResolver,
    VisualShapeCache,
    analyze_contacts,
    detect_edge_or_point_only_contacts,
    extract_non_air_cells,
    face_contact_pixels,
    has_canonical_support,
    is_air_state,
    is_valid_structural_contact,
)
from worldforge.verify.decor_benchmarks import (
    DecorBenchmark,
    check_decor_edit,
    compare_decor_variants,
    decor_benchmarks,
    evaluate_decor_benchmark,
)
from worldforge.verify.decor_metrics import (
    DecorExpectation,
    OrnamentDiversityReport,
    OrnamentMaterialSignature,
    OrnamentMetricsReport,
    OrnamentShapeSignature,
    compute_ornament_diversity,
    evaluate_standalone_ornament,
    strict_face_contact_support,
)
from worldforge.verify.district_verify import (
    detect_building_overlap_and_setback,
    detect_district_entry_unreachable,
    detect_street_clearance_intrusions,
    verify_district,
)
from worldforge.verify.engine import VerificationEngine, suggest_camera_for_violation
from worldforge.verify.grading_verify import verify_grading
from worldforge.verify.pinhole import PinholeCandidate, detect_envelope_pinholes
from worldforge.verify.semantic import (
    detect_forbidden_blocks,
    detect_vanilla_survival_violations,
)
from worldforge.verify.shape_metrics import ShapeMetricsReport, evaluate_shape_fidelity
from worldforge.verify.texturing import (
    TexturingQualityReport,
    evaluate_texturing_quality,
)
from worldforge.verify.traversal import (
    MAX_STEP_DOWN_16,
    MAX_STEP_UP_16,
    TraversalAnalysis,
    WalkNode,
    analyze_traversal,
    detect_traversal_unreachable,
    story_targets,
    verify_traversal,
)

__all__ = [
    "CantileverAnalysis",
    "ClearanceInput",
    "ClearanceReservation",
    "ConnectivityAnalysis",
    "ContactAnalysis",
    "DecorExpectation",
    "DecorBenchmark",
    "DEFAULT_CANTILEVER_LIMIT",
    "DEFAULT_CONTACT_PIXEL_THRESHOLD",
    "DEFAULT_EAVE_CANTILEVER_LIMIT",
    "FENCE_RAIL_CONTACT_MIN_PIXELS",
    "HANGING_SUPPORT_WEIGHT",
    "HORIZONTAL_STEP_WEIGHT",
    "MAX_STEP_DOWN_16",
    "MAX_STEP_UP_16",
    "OrnamentDiversityReport",
    "OrnamentMaterialSignature",
    "OrnamentMetricsReport",
    "OrnamentShapeSignature",
    "PinholeCandidate",
    "STRUCTURAL_CORBEL_WEIGHT",
    "ShapeMetricsReport",
    "ShapeResolver",
    "TexturingQualityReport",
    "TraversalAnalysis",
    "VERTICAL_SUPPORT_WEIGHT",
    "VerificationEngine",
    "VisualShapeCache",
    "WalkNode",
    "analyze_cantilever",
    "analyze_connectivity",
    "analyze_contacts",
    "analyze_traversal",
    "compute_ornament_diversity",
    "check_decor_edit",
    "compare_decor_variants",
    "decor_benchmarks",
    "detect_building_overlap_and_setback",
    "detect_cantilever_and_column_violations",
    "detect_clearance_intrusions",
    "detect_district_entry_unreachable",
    "detect_edge_or_point_only_contacts",
    "detect_envelope_pinholes",
    "detect_forbidden_blocks",
    "detect_street_clearance_intrusions",
    "detect_traversal_unreachable",
    "detect_ungrounded_components",
    "detect_vanilla_survival_violations",
    "evaluate_shape_fidelity",
    "evaluate_decor_benchmark",
    "evaluate_standalone_ornament",
    "evaluate_texturing_quality",
    "extract_non_air_cells",
    "face_contact_pixels",
    "has_canonical_support",
    "is_air_state",
    "is_valid_structural_contact",
    "story_targets",
    "strict_face_contact_support",
    "suggest_camera_for_violation",
    "verify_district",
    "verify_grading",
    "verify_traversal",
]
