"""Mask -> surface mesh generation (vtkFlyingEdges3D) and mesh validation."""
from src.mesh_module.surface import (
    SurfaceOptions,
    build_surface,
    build_surface_from_volume,
    largest_component,
    prepare_mask_volume,
    save_surface,
    transform_polydata,
)
from src.mesh_module.validation import MeshReport, Tolerances, validate_surface

__all__ = [
    "SurfaceOptions", "build_surface", "build_surface_from_volume",
    "largest_component", "prepare_mask_volume", "save_surface", "transform_polydata",
    "MeshReport", "Tolerances", "validate_surface",
]
