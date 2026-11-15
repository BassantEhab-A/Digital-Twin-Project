# Changelog

# Latest changes  15 Nov. 2026

# Changed
- The resection module now offers two methods: **Flat Plane** and **Island**. The two-plane
  wedge and the curved (Bezier) surface are gone from the method list, from their sliders and
  from every branch that built them; the freehand line tool (press-drag-release, least-squares
  plane fit) is removed entirely - button, capture tool, `plane_from_stroke`/`cut_from_stroke`
  maths and their tests. `MultiPlaneCut` and `BezierCut` stay in `resection_geometry.py`
  without a UI path: the independent validation suite measures against them, and the plan
  report still rebuilds cuts recorded in older exported plans.
- Each method now arms exactly its own tool in the 3D view: *Flat Plane* arms Drag plane,
  *Island* arms Scissors, and with *None yet* chosen neither button takes the mouse. A tool
  whose geometry goes away (the method changes under it) hands the mouse back by itself.
- The "Spline island" method and label are now called **Island** everywhere (combo, accepted-
  operation labels, plan reports of new cuts).
- Fixed the Scissors tool never actually taking the mouse: pyvista routes release-event
  observers to its interactor style and returns no tag from that path, so the tool stored
  `None`, reported itself inactive, and every start leaked an observer that could never be
  removed. The release observer is now registered on the style itself, where the tag survives
  and `stop()` can take it off again.

# Removed
- `FreehandStrokeTool`, the freehand button and the `stroke_finished` signal chain
  (viewer_3d → quad_viewer → main_window), `place_stroke` on the tab, and the
  `plane_from_stroke`/`cut_from_stroke`/`toward_smaller_side` helpers in
  `src/resection_module/freehand.py`, which is now the island trace module only.
- The wedge and curved sliders, their `current_cut` branches, and the UI tests built on them.

# Latest changes  14 Nov. 2026

# Added
- Real mesh clipping of a flat cut (`src/gui/viewer/mesh_clip.py`): the liver surface is divided
  by the plane into two closed, capped portions - specimen and remnant - drawn separately in 3D,
  so where they meet the organ is cut along one shared face instead of two voxel staircases that
  never quite touch. A wedge, an island or a curved patch, and any surface that is not one closed
  shell, keep the mask-meshed halves they always had.
- The clipped halves report their own volumes: the 3D status line gives each portion in cm3, the
  remnant percentage, and the area of the new cut face - measured from the geometry of closed
  polyhedra, not from the number of triangles drawn on screen.
- The plane and its editing handles now appear only while the Resection tab is the page being read
  *and* a cutting surface has actually been chosen. The method list starts on "None yet", the
  preview button waits for that answer, and leaving the tab hides the plane and gives the mouse
  back to the camera.

# Changed
- A preview and a confirmed plan hand the 3D pane the cut itself, so the flat plane the user
  previewed is the flat plane they see clipped, and confirming a one-cut plan does not replace it
  with a staircase version of the same decision.
- The safety-margin overlay on a flat cut is clipped as the slab between the two margin offsets -
  the same band the shared distance maps carve out of the masks.

# Fixed
- The liver surface and the drawn cut surface sat half a voxel away from the voxels they were
  meshed from. Marching cubes reports fractional indices, and every other measurement in the app
  places a voxel at its centre, index + 0.5, so both builders now add that half. The volumes were
  already right; where the cut landed relative to the overlay was not.
- "Drag plane" could never take the mouse in the running app: the VTK plane widget was handed
  pyvista's interactor *wrapper* (`plotter.iren`) where a raw `vtkRenderWindowInteractor` is
  required, so `SetInteractor` raised and the slot died before the widget existed. It now gets
  `plotter.iren.interactor` - the same object the freehand tool already used.
- The first click of a scissors trace raised inside `add_mesh` (one point is not a line, and the
  empty mesh it built is not drawable), so the first dot never appeared and the Cut button did not
  refresh on that click. The click still counts; the drawing waits for the second point.
- Dragging the plane left the panel's sliders where they were, so what the readouts described was
  a plane that no longer existed: any slider touched afterwards silently rebuilt the rig's plane
  from stale angles, undoing the drag. The dragged plane now decomposes back into axis, tilts and
  position (`tilt_angles` in `src/resection_module/cutting_plane.py`) and the sliders follow it as
  closely as their whole-degree and whole-millimetre resolution allows, while the exact dragged
  plane stays the cut until a control is actually moved. A normal no tilt setting can reach leaves
  the sliders untouched rather than showing a plane the user is not cutting along.

# Latest changes  10 Nov. 2026

# Added
- Virtual resection planning (`src/resection_module`): a cutting surface is placed against the
  segmented liver, the liver is split into specimen and remnant, and both are measured.
- Signed Maurer distance maps for liver, tumour, hepatic and portal veins, shared by every
  measurement so the margin, the 3D rim and the 2D picture cannot disagree.
- Volumetry: total / resected / remnant volume and FLR percentage, from voxel counts and spacing.
- Four cutting surfaces: flat plane, two-plane wedge, spline island and a plane deformed by a
  curved patch, all placeable from the same rig and all rebuildable from their stored parameters.
- A configurable safety margin: the at-risk band is drawn inside the halves and every mapped
  structure is reported with its distance to the cut surface and the grid's own resolution.
- The resectogram: the cut face unrolled flat, one square per patch of tissue, labelled with the
  structure it runs through, the Couinaud segment it belongs to, and hatched where it sits inside
  the margin.
- An exportable plan report (`plan.json`, `plan.md`, and the specimen / remnant / at-risk masks)
  written to `results/<case>/resection/`, with the disclaimer printed inside the document.
- Two ways to place the cut with the mouse in the 3D view: a draggable plane (a VTK widget you
  grab, slide and tilt; the halves recompute when you let go) and scissors-style freehand
  drawing, where clicks on the liver capsule become a closed loop cut straight through the organ
  along the viewing direction. A toolbar above the 3D pane drives both.
- Freehand trace validation (`src/resection_module/freehand.py`): view direction from the camera,
  click deduplication, enclosed-area check, and a sweep sized to go right through the liver. A
  trace that is a line rather than a loop is refused with the reason in the tab.
- A third gesture in the 3D pane: press-drag-release a *line* across the liver, and it becomes a
  plane swept along the viewing direction. The fit is by least squares, so the same drawing always
  gives the same plane and a shaky hand is smoothed rather than followed, and the tissue - not the
  linear algebra - decides which side comes away: the smaller half, with a "Take the other side"
  button for when that guess is wrong. A stroke too short on screen, or one that wanders, is
  refused with the reason.
- Operation history (`src/resection_module/resection_history.py`): confirmed cuts are kept as a
  list, never written into the masks, and the liver the next cut divides is derived from the
  original minus everything accepted so far. Undo, redo and cancel are states of the data, so a
  second cut is a second cut, and the plan can be re-measured from its stored numbers.

# Changed
- The Resection tab shows the cut face next to the numbers and can export the previewed plan.
- Structure colours come from `src/core/stuctures.py`, so the map and the 3D view always agree.
- A cut placed in 3D takes precedence over the sliders and hides the parameters it did not use;
  moving any control hands the description back to the panel.
- The Resection tab gained an "Accepted operations" group - the list of cuts the plan is made of,
  with Undo last, Redo and Reset plan beside it - and every preview now states both its own step
  and the plan it sits on, because FLR is defined on the organ the patient came with, not on what
  the last cut saw.
- Cancel and Reset plan are now two actions, as plan §8.2 has them: Cancel discards the preview
  being looked at, and Reset plan empties the accepted plan. Confirmed work no longer disappears
  when a preview is thrown away.
- Every tab's panel now sits in a scroll area, so a panel longer than the window scrolls instead
  of pushing the window taller or losing its own bottom. The tab column keeps the width it always
  asked for, so the 2x2 quad view is exactly the size it was; the price is that the widest panel
  (Resection) sits a scrollbar gutter wider than its viewport and can be nudged sideways 14 px.

# Note
Every exported number is a research-planning measurement over a segmentation, not a clinical
recommendation (plan §8.2). Nothing in the planning path modifies the original masks.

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
