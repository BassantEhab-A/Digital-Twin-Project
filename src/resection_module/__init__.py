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
    plane_from_controls,
    resect,
    result_from_split,
)
from src.resection_module.split import (
    Report,
    plane_tool,
    rasterize_closed_surface,
    save_mask_like_reference,
    split_and_validate,
    verify_saved_masks,
)
from src.resection_module.brush import CUT, RESTORE, BrushSession, Stroke, densify_samples
from src.resection_module.vessels import VESSEL_KEYS, analyze_vessels
from src.resection_module.safety import LIVER_CONDITIONS, SafetyAssessment, assess_remnant
from src.resection_module.export import export_resection

__all__ = [
    "CAP_LABEL_ARRAY", "CUT", "RESTORE", "BrushSession", "Stroke", "densify_samples",
    "VESSEL_KEYS", "analyze_vessels", "finalize_brush", "PRESETS", "CutPlane", "ResectionResult", "VoxelVolumeCalculator",
    "clip_closed_surface", "controls_from_plane", "finalize_plane_cut", "plane_from_controls",
    "resect", "result_from_split", "Report", "plane_tool", "rasterize_closed_surface",
    "save_mask_like_reference", "split_and_validate", "verify_saved_masks",
    "LIVER_CONDITIONS", "SafetyAssessment", "assess_remnant", "export_resection",
]
