"""WorldForge 検証エンジン (WF-14a: 面接触・擬似浮遊・接地連結・二段ピンホール・クリアランス)。"""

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
from worldforge.verify.engine import VerificationEngine, suggest_camera_for_violation
from worldforge.verify.pinhole import PinholeCandidate, detect_envelope_pinholes

__all__ = [
    "ClearanceInput",
    "ClearanceReservation",
    "ConnectivityAnalysis",
    "ContactAnalysis",
    "DEFAULT_CONTACT_PIXEL_THRESHOLD",
    "FENCE_RAIL_CONTACT_MIN_PIXELS",
    "PinholeCandidate",
    "ShapeResolver",
    "VerificationEngine",
    "VisualShapeCache",
    "analyze_connectivity",
    "analyze_contacts",
    "detect_clearance_intrusions",
    "detect_edge_or_point_only_contacts",
    "detect_envelope_pinholes",
    "detect_ungrounded_components",
    "extract_non_air_cells",
    "face_contact_pixels",
    "has_canonical_support",
    "is_air_state",
    "is_valid_structural_contact",
    "suggest_camera_for_violation",
]
