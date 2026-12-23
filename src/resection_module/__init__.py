"""Virtual hepatectomy: plane cut of the liver surface (vtkPlane + vtkClipClosedSurface)."""
from src.resection_module.plane_cut import (
    CAP_LABEL_ARRAY,
    PRESETS,
    CutPlane,
    ResectionResult,
    VoxelVolumeCalculator,
    clip_closed_surface,
    controls_from_plane,
    finalize_brush,
    finalize_plane_cut,
    closed_or_empty,
    plane_from_controls,
    plane_tool,
    resect,
    result_from_split,
)
from src.resection_module.split import (
    Report,
    rasterize_closed_surface,
    save_mask_like_reference,
    split_and_validate,
    verify_saved_masks,
)
from src.resection_module.brush import CUT, RESTORE, BrushSession, Stroke, densify_samples
from src.resection_module.vessels import (EXPERT_KEYS, VESSEL_KEYS, analyze_vessels,
                                          select_vessels)
from src.resection_module.cut_assessment import (CRITICAL, EXPECTED, LEVEL_RANK, UNKNOWN, WARNING,
                                                 AffectedBranch, CutAssessment, CutContext,
                                                 assess_cut, unknown_report)
from src.resection_module.safety import (DEFAULT_THRESHOLDS, DISCLAIMER, LEVEL_COLORS,
                                         LIVER_CONDITIONS, CutThresholds, SafetyAssessment,
                                         assess_remnant)
from src.resection_module.export import export_resection

__all__ = [
    "AffectedBranch", "BrushSession", "CAP_LABEL_ARRAY", "CRITICAL", "CUT", "CutAssessment",
    "CutContext", "CutPlane", "CutThresholds", "DEFAULT_THRESHOLDS", "DISCLAIMER", "EXPECTED",
    "EXPERT_KEYS", "LEVEL_COLORS", "LEVEL_RANK", "LIVER_CONDITIONS", "PRESETS", "RESTORE",
    "Report", "ResectionResult", "SafetyAssessment", "Stroke", "UNKNOWN", "VESSEL_KEYS",
    "VoxelVolumeCalculator", "WARNING", "analyze_vessels", "assess_cut", "assess_remnant",
    "clip_closed_surface", "closed_or_empty", "controls_from_plane", "densify_samples",
    "export_resection", "finalize_brush", "finalize_plane_cut", "plane_from_controls",
    "plane_tool", "rasterize_closed_surface", "resect", "result_from_split",
    "save_mask_like_reference", "select_vessels", "split_and_validate", "unknown_report",
    "verify_saved_masks",
]
