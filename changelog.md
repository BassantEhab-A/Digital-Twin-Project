# Changelog

# Latest changes  29 Nov. 2026 (3D brush, vascular analysis)

# Added
- Resection method "3D brush" (`src/resection_module/brush.py`).
  - Picking with `vtkCellPicker` (cell locator per displayed mesh); a sphere cursor and a depth line follow the mouse on the surface.
  - Left-drag = one continuous stroke. Each sample removes a capsule (overlapping spheres from the picked point down to the chosen depth along that pixel's viewing ray), so cutting works from any viewing angle.
  - Wheel = radius, Ctrl+wheel = depth, Ctrl+Z / Ctrl+Y (Ctrl+Shift+Z) = undo / redo, Reset = original liver. Restore mode paints removed tissue back.
  - The state is a voxel mask on the CT grid limited to the ORIGINAL liver segmentation, which is never modified (checked with a fingerprint). Both meshes are rebuilt from the masks after every stroke, so mesh and voxels stay consistent; the removed region is shown in the 2D views while brushing.
  - Validation replays every stroke geometrically from scratch and must reproduce the voxel state exactly.
- Vascular and tumour analysis (`src/resection_module/vessels.py`) for every validated cut: vessel volume removed, transected vessels with calibre (cross-section perpendicular to the vessel axis), vessel cut off from the main tree, tumour removed / remaining and closest margin. Shown in the Resection tab and saved in the report.
- `tests/test_brush.py`.


# Latest changes  29 Nov. 2026 (split, validate, masks)

# Added
- `src/resection_module/split.py`: one validated pipeline for both cut methods.
  - The removal region is a closed surface (plane: clipped box; freehand: extrusion prism), rasterised in the CT grid with `vtkPolyDataToImageStencil` in voxel-index space (oblique / flipped scans exact).
  - removed = ORIGINAL liver mask AND region; remnant = ORIGINAL liver mask AND NOT removed. No resampling; the smoothed mesh never replaces the segmentation. A liver mask that is not on the CT grid is refused.
  - Checks: part meshes closed and outward; mesh and voxel connected components (significant pieces, aliasing fragments, detached remnant warning); volume conservation (masks exact, meshes within 0.2 % for plane clips / 2 % for re-meshed parts); rasterisation vs the exact region test; Dice of each part mesh vs its mask.
- Resection tab: "Validate & create masks" with a checklist; plane volumes are labelled preview until validated. Saving always validates first.
- Removed region shown as an overlay in the 2D slice views (follows the "Removed" checkbox).
- Saved `removed_mask.nii.gz` / `remnant_mask.nii.gz` use the grid and orientation of the original `liver.nii.gz` and are re-read to check they partition it voxel for voxel.
- `tests/test_split.py`.

# Changed
- Preview volumes use the original liver segmentation (previously its largest component).
- Freehand cuts no longer reassign small voxel islands; such fragments are reported instead.

# Fixed
- Freehand cutting surface is trimmed at the 0.5 level of the liver mask instead of the mesh's signed distance, whose inside/outside sign was wrong in concavities of a real liver (cut edge was up to 25 mm off the surface; now < 1 mm).


# Latest changes  29 Nov. 2026 (freehand resection)

# Added
- All left-hand tabs scroll vertically.
- Freehand resection method in the Resection tab ("Method: Freehand contour").
  - Left-drag in the 3D view draws; every mouse position is cast as a camera ray onto the liver surface (`vtkOBBTree`). Right/middle button and wheel still move the camera.
  - The stroke becomes a closed contour (closed, resampled, smoothed, re-projected onto the surface) and is validated: on the surface, closed, not self-crossing, large enough, did not leave the liver.
  - Cutting surface = the contour extruded along the drawing view direction, through the whole liver or to a set depth. The liver voxels are split exactly; both parts are re-meshed with FlyingEdges and validated.
  - Cut validation: tool watertight, cutting surface manifold with its edge on the liver surface, contour lies on the cutting surface, both parts closed and aligned, exact voxel partition. Remnant pieces cut off from the main remnant are warned about.
  - The contour and the cutting surface are saved with the resection.
- `tests/test_freehand.py`.


# Latest changes  29 Nov. 2026 (resection)

# Added
- Resection tab: plane by orientation preset (sagittal / coronal / axial), offset and two tilt angles, swap side, or drag the plane directly in the 3D view.
- `src/resection_module/`: plane cut with `vtkPlane` + `vtkClipClosedSurface`; both the retained (remnant) and removed parts are capped, closed surfaces. Convention: the plane normal points toward the removed part.
- Retained and removed parts are separate 3D actors with their own visibility and opacity; the cut face is drawn darker.
- Functional volumes from voxels (tumour voxels excluded when a tumour mask is loaded), cross-checked against mesh volumes.
- Remnant safety check with editable threshold (normal 25 %, post-chemo/steatosis 30 %, cirrhosis 40 %).
- "Save resection" writes `results/<case>/resection/` (remnant/resected `.vtp` + `.stl`, `resection_report.json`).
- `tests/test_resection.py`.

# Fixed
- `QuadViewer.clear_masks()` called a method the 3D viewer did not have.


# Latest changes  29 Nov. 2026

# Added
- `src/mesh_module/`: mask -> surface mesh with `vtkFlyingEdges3D` (voxel-space largest component, windowed-sinc smoothing, optional topology-preserving decimation, outward normals).
- Mesh validation: closed (no boundary / non-manifold edges, outward orientation) and aligned with the CT (mask header vs CT, vertices on the mask boundary, bounds, centroid, volume).
- `scripts/build_mesh.py` CLI: writes `.vtp`, `.stl` and a JSON report; exit code 1 if any check fails.
- `tests/test_mesh.py` (phantoms with identity, flipped and oblique geometry, plus negative tests).

# Fixed
- 3D meshes ignored the image direction matrix, so any non-identity orientation placed the surface in the wrong position. Bounds were also half a voxel off.


# Latest changes  10 Oct. 2026

# Added
- Segmentation of vessels, tumors and the 8 Couinaud segments.
- A Segmentation tab to choose what to run and what to display.
- Colored overlays in 2D and one 3D surface per structure.
- Structure registry in `core/structures.py`.

# Fixed
- Corrected voxel spacing order to prevent distortion in the 3D liver view.
- Corrected 2D aspect ratios for coronal and sagittal views.
- Repaired a corrupt TotalSegmentator config file that made every run fail.
- Reduced memory use while saving segmentation results.

# Changed
- Saved segmentation masks now load when the user clicks.
- Removed the duplicate slice slider from the Data tab; slice navigation remains in the pane header.
