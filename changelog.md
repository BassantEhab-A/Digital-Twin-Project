# Changelog

# Latest changes  22 Dec. 2026 (vessel flags in the interface)

# Added
- Affected branches highlighted in the 3D view: branches of the remnant cut off from their root, major vessels close to the cut, and the places where a vessel is cut, in the colour of their level. Can be switched off in the Resection tab.
- `branches_cut_off_in_remnant` for each tree and the research-only disclaimer in `cut_assessment` of `resection_report.json`.
- `src/gui/background.py`, `tests/test_vessel_flags.py`.

# Changed
- Vessel checks and the vessel / tumour analysis run in a background thread; the window no longer freezes (about 10 s before, for the first check of a real case).
- "Save resection" waits for the vessel check. If the cut changes first, nothing is saved and the tab says so.
- The Resection tab shows the level as a coloured banner, all flags, and the first 6 vessels cut.

# Latest changes  22 Dec. 2026 (cut assessment)

# Added
- `src/resection_module/cut_assessment.py`: one function for plane, freehand and brush cuts. Reports every crossed vessel (tree, branch, diameter, position, segments, remnant volume affected), the remnant that loses its path to the portal or hepatic root, and a level: EXPECTED, WARNING, UNKNOWN or CRITICAL.
- Fast check of a plane on the graph, before validation.
- Remnant volume that keeps both inflow and outflow, shown next to the FLR.
- `src/resection_module/cut_thresholds.py`: all thresholds, labelled as unvalidated engineering defaults and written in every report.
- "Cut assessment" box in the Resection tab; `cut_assessment` in `resection_report.json`.
- `docs/CUT_ASSESSMENT.md`, `tests/test_cut_assessment.py`.

# Changed
- The FLR label no longer says SAFE from volume alone. Without a complete vascular assessment that found nothing it says VOLUME ONLY, with the level of the vessels.
- A vascular graph older than its vessel mask is treated as missing.

# Latest changes  22 Dec. 2026 (Couinaud mapping)

# Added
- `src/vascular_module/couinaud.py`: length fraction of every portal edge inside each Couinaud segment; edges that span several segments or follow a border are marked ambiguous, with their candidates. Hepatic vein edges list the adjacent segments instead.
- `src/vascular_module/territories.py`: portal supply and hepatic drainage territories by nearest branch, for each edge and for everything beyond it. Labelled as a geometric approximation, not measured perfusion.
- `scripts/map_couinaud.py`: writes `<kind>_couinaud.json` and `<kind>_territories_approx.nii.gz` for each system separately.
- `docs/COUINAUD_MAPPING.md`: principle of every step and limits.
- `tests/test_couinaud.py`.

# Changed
- Graph files list every edge after its parent, and this is checked on loading.

# Latest changes  22 Dec. 2026 (vascular graphs)

# Added
- `src/vascular_module` (no Qt): one rooted graph per vascular system, portal and hepatic never joined. Nodes: root, bifurcation, endpoint. Edges: centreline in LPS mm, length, mean and minimum diameter, parent, children.
- Portal root on the main trunk at the hilum (needs the liver mask); splenic / mesenteric veins are left out and reported. One or more hepatic roots at the IVC. Manual roots in LPS mm.
- Loops opened, links cut between two roots, disconnected pieces (volume, gap) and excluded vessels are all listed in the JSON; gaps are never bridged.
- `scripts/build_vascular_graphs.py`: writes `results/<case>/vascular/portal_graph.json` and `hepatic_graph.json`.
- `docs/VASCULAR_GRAPH.md`: principle of every step, measured accuracy, limits.
- `tests/test_vascular_graph.py`: synthetic trees with known answers, isotropic, anisotropic and oblique.

# Changed
- `scikit-image` is now a direct requirement (already installed with TotalSegmentator).


# Latest changes  22 Dec. 2026 (expert vessel masks)

# Added
- Imported structures `portal_vein` and `hepatic_vein`; they never trigger a TotalSegmentator run.
- `scripts/import_ircadb_masks.py`: imports the 3D-IRCADb `MASKS_DICOM` vessels. Shape, spacing, origin and direction are checked against `PATIENT_DICOM`; on any mismatch it stops and writes nothing.
- `src/segmentation_module/venous_split.py`: separates hepatic veins, IVC and other veins (e.g. renal) in `venoussystem` (or `venacava`, in the 8 cases without it), and locates the hepatic roots.
- Vessel analysis uses the expert masks instead of `liver_vessels` and `portal_vein_and_splenic_vein`, so no vessel is counted twice; the TotalSegmentator masks remain the fallback.
- Hepatic veins: volume that no longer drains to the IVC, judged from the hepatic roots, and number of IVC junctions kept.
- Portal inflow and hepatic outflow are reported as AVAILABLE or UNKNOWN in the Resection tab and `resection_report.json`. A missing mask is never read as "no vessel".
- Segmentation tab: "Load Saved Masks Only" shows saved and imported masks without running a model.
- `tests/test_expert_masks.py`.

# Fixed
- Selecting a 3D-IRCADb case folder loaded `LABELLED_DICOM` instead of the CT. `PATIENT_DICOM` is now used, label and mask folders are never taken for a CT, and a folder with several patients is refused.


# Latest changes  22 Dec. 2026 (case identity)

# Added
- `src/core/case_identity.py`: readable case name plus a SHA-256 fingerprint of the CT voxels and geometry, recorded in `results/<case>/case.json`.
- `tests/test_case_identity.py`.

# Changed
- A results folder is reused only if its `case.json` matches the loaded CT. Folders of another scan, or without a valid `case.json`, are left untouched and `results/<case>__<fingerprint>/` is used instead.
- The Data tab shows the case name instead of the selected DICOM folder's name.

# Fixed
- All 3D-IRCADb cases were named `PATIENT_DICOM` and shared one results folder, so a converted CT or masks could come from another patient. The name now comes from the case folder, e.g. `3Dircadb1.7`.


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
