"""Mask -> surface mesh generation (vtkFlyingEdges3D) and mesh validation."""
from src.mesh_module.surface import (
    SurfaceOptions,
    build_surface,
    build_surface_from_volume,
    index_to_world_matrix,
    largest_component,
    mask_world_bounds,
    prepare_mask_volume,
    save_surface,
)
from src.mesh_module.validation import MeshReport, Tolerances, validate_surface

__all__ = [
    "SurfaceOptions", "build_surface", "build_surface_from_volume",
    "index_to_world_matrix", "largest_component", "prepare_mask_volume", "mask_world_bounds", "save_surface",
    "MeshReport", "Tolerances", "validate_surface",
]
