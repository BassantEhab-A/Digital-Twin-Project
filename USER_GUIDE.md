# User Guide — LIVER DIGITAL TWIN

Desktop application for loading an abdominal CT, segmenting the liver and its
structures with TotalSegmentator, viewing them in 2D and 3D, and planning virtual
hepatic resections with volumetry, safety-margin measurement and an exportable plan.

> **This is an educational and scientific research prototype (undergraduate
> graduation thesis). It is not approved for clinical diagnostic or therapeutic
> use.** Every number it produces is a research-planning measurement computed over
> a segmentation — not an automated clinical recommendation and not a safety
> assessment. The same disclaimer is printed inside every exported report.

---

## 1. Install and run

### Requirements
- Python with the packages pinned in [requirements.txt](requirements.txt):
  PySide6 6.11.1, SimpleITK 2.5.5, numpy 2.2.6, nibabel 5.4.2, pydicom 3.0.2,
  TotalSegmentator 2.15.0, matplotlib 3.10.9, pyvista 0.48.4, vtk 9.6.2,
  trame 3.13.2, pyvistaqt 0.11.3.
- Windows, Linux or macOS. A CUDA GPU is used automatically when present;
  otherwise everything runs on CPU (segmentation is then slow — see §3).
- Free disk space for the TotalSegmentator models, downloaded on first use.

### Set up
```bash
git clone https://github.com/BassantEhab-A/Digital-Twin-Project.git
cd Digital-Twin-Project
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate
pip install -r requirements.txt
```

### Start
```bash
python main.py
```
[main.py](main.py) is deliberately thin: it fixes `QT_API=PySide6` (so matplotlib
picks PySide6 when PyQt5 is also installed), caps nnU-Net / OpenMP / MKL worker
threads to keep memory use manageable, then opens the window.

**The app must be started from the project root** — output paths are relative
(`results/<case>/`), and the modules import as `src.*`.

### Run the tests
```bash
pytest
```
[conftest.py](conftest.py) puts the project root on `sys.path`. The GUI tests run
headless (`QT_QPA_PLATFORM=offscreen`).

---

## 2. The window

```
┌───────────────────────────┬─────────────────────────┐
│  Data │ Segmentation │    │  Axial   │  Sagittal    │
│       │    Resection │    ├──────────┼──────────────┤
│  (scrollable panels)      │  Coronal │     3D       │
└───────────────────────────┴─────────────────────────┘
```

- **Left column** — three tabs, each inside its own scroll area so a long panel
  scrolls instead of stretching the window: **Data**, **Segmentation**, **Resection**.
- **Right column** — the 2×2 viewer ([quad_viewer.py](src/gui/viewer/quad_viewer.py)):
  Axial top-left, Sagittal top-right, Coronal bottom-left, 3D bottom-right.
- Each 2D pane has a coloured header bar with its orientation letters, a slice
  slider and a position readout in mm:
  red = Axial, green = Coronal, yellow = Sagittal, blue = 3D.
- The status bar at the bottom reports what the application is doing.

**Navigating the slices**
- Drag a pane's header slider, or use the mouse wheel over that pane.
- Click inside a 2D pane to move the crosshair; the crosshair is synchronised
  across Axial / Sagittal / Coronal, so one click repositions all three.
- The 3D pane is a normal PyVista/VTK view — rotate, zoom and pan with the mouse —
  except while a cut tool is armed (§6.3). In *Freehand line* mode the left button
  draws and the other buttons still move the view; in *Scissors* mode a click that
  moves the camera is not counted as a trace point.

---

## 3. Workflow 1 — load a CT

**Data tab → "Load NIfTI"** (`.nii`, `.nii.gz`) or **"Load DICOM Folder"**.

- **NIfTI** volumes are reoriented to LPS on load, so the array axes mean the same
  thing as they do for DICOM and the orientation letters are correct
  ([nifti_io.py](src/io/nifti_io.py)).
- **DICOM**: pick any folder; the loader searches it recursively for the directory
  that actually contains a series and reads the first series it finds
  ([dicom_io.py](src/io/dicom_io.py)). If nothing is found you get an error telling
  you to select the folder holding the slice files. Progress (series path, slice
  count, array shape, memory) is printed to the console.
  `StudyDescription` + `SeriesDescription` are shown as an overlay in the corner of
  each 2D pane.
- The Data tab label shows what is loaded (`NIfTI\n<name>` or `DICOM\n<name>`), and
  the WW/WL controls become enabled.

**CT windowing** — *Window Width (WW)* 1–4000 (default 300) and *Window Level (WL)*
−2000…2000 (default 50) are applied live to all three 2D panes.

Loading a new volume clears the previous case's masks, its display checkboxes and
any resection plan.

---

## 4. Workflow 2 — segment the liver

**Segmentation tab**, then press the button. It is labelled with what the click will
actually do:

| Button label | Meaning |
| --- | --- |
| **Run Segmentation** | some selected structures have no mask on disk yet — only the missing model runs are executed |
| **Load Saved Segmentation** | everything selected already exists for this volume — nothing is recomputed, the files are just loaded |
| **Re-run Segmentation** | *"Recompute even if results already exist"* is ticked — the models run again |

**What can be segmented** (*Segment* group; the liver is always included and its
checkbox is disabled on purpose):

| Group | Structures produced |
| --- | --- |
| Liver | Liver |
| Vessels | Hepatic vessels, Portal & splenic vein, Inferior vena cava |
| Tumors | Liver tumors |
| Couinaud segments | Segment I … Segment VIII |

The registry in [stuctures.py](src/core/stuctures.py) is the single source of truth
for keys, labels, colours, draw order and which TotalSegmentator task yields what —
adding one line there adds a structure everywhere (tab, 2D overlay, 3D, report).

**How it runs** ([segmentation.py](src/segmentation_module/segmentation.py),
[segmentation_runner.py](src/segmentation_module/segmentation_runner.py)):
- The ticked groups are turned into the minimal list of task runs — `total`
  (restricted with `roi_subset` so it stays fast), `liver_vessels` (vessels **and**
  tumors in one run) and `liver_segments` — executed in that order in a background
  `QThread`, so the window stays responsive.
- Device is GPU when CUDA is available, otherwise CPU.
- **The first run downloads the models. On CPU each model can take several minutes.**
- If a model finds nothing (e.g. no tumors), an explicitly empty mask is written, and
  the display checkbox reads *"(none found)"* instead of looking like it never ran.
- Out-of-memory is reported in plain terms (close other programs / raise the page
  file); saving uses a single worker process to keep RAM use down.
- A corrupted `~/.totalsegmentator/config.json` (typical after a killed run) is moved
  aside to `config.json.corrupt` automatically, because otherwise every later run fails.
- If a run fails, the masks already produced stay on disk — clicking the button again
  continues with only the missing ones.

**Display group** — one colour swatch and checkbox per structure, enabled once a mask
exists. Toggling redraws the 2D overlays and the 3D surfaces. The liver hides
automatically while a resection plan is on screen, and its own mask is shown at 30 %
opacity so the other structures stay visible inside it.

**A mask is only used if it sits on the CT's own grid** (shape, spacing, origin,
direction). A mask from a different volume is skipped with a console message rather
than drawn over the wrong anatomy.

### Where results are saved
```
results/<case_name>/
├── input_<case_name>.nii.gz     # DICOM → NIfTI conversion, made once on demand
├── liver.nii.gz
├── liver_vessels.nii.gz
├── liver_tumor.nii.gz
├── portal_vein_and_splenic_vein.nii.gz
├── inferior_vena_cava.nii.gz
├── liver_segment_1.nii.gz … liver_segment_8.nii.gz
└── resection/                   # exported plans (§6.5)
```
`<case_name>` is the NIfTI file name without `.nii(.gz)`, or the DICOM folder name.
`results/` is git-ignored — it holds patient data and is regenerable.

---

## 5. Prerequisite for planning

The **Resection** tab stays disabled and says *"Load a CT and segment the liver to
plan a resection."* until a case has a **liver mask**. Segment at least the liver —
and ideally vessels, tumors and the Couinaud segments, since the margin table and the
resectogram only have something to say about structures that were segmented.

A new segmentation drops the current preview: a cut drawn through anatomy that is no
longer on screen is not a plan.

---

## 6. Workflow 3 — plan a virtual resection

The loop is always the same:

**place a surface → Preview resection → read the numbers → Confirm plan**
(or **Cancel** to throw the preview away).

Splitting the liver is expensive, so moving a slider only redraws the cut surface
(the cyan sheet in 3D). The two halves and their measurements are computed **only**
when you press *Preview resection*, in a background thread.

### 6.1 Place the surface with the controls
**Cutting surface** group:

- **Method**
  - *Flat plane* — a single plane.
  - *Two planes (wedge)* — the plane plus a second one hinged about it
    (*Second plane hinged by*, 5–80°, default 30°).
  - *Spline island* — a closed spline loop swept through the organ
    (*Island radius* 2–60 mm, default 15; *Island depth* 2–80 mm, default 20).
  - *Curved surface* — the plane deformed by a patch (*Surface bulge* −30…30 mm, default 10).
- **Orientation** — Axial / Coronal / Sagittal, i.e. the plane's starting normal;
  **Centre on crosshair** moves the pivot point to wherever the 2D crosshair sits.
- **Position along normal** (mm) — range is limited to what can still touch the liver
  (half the liver bounding-box diagonal, measured from its centre).
- **Tilt about X / Y / Z** (−90…90°) — each method reads the same tilted plane as its
  starting surface.
- **Safety margin** (0–20 mm, step 0.5). `0` means don't measure a margin at all.
- Buttons: **Preview resection**, **Confirm plan**, **Cancel**, and
  **Take the other side** (only for a flat plane — an island or a wedge has no
  "other side").

Only the sliders that describe the current method stay visible.

### 6.2 Read the preview
Under *Display*, tick which regions are drawn:
**Specimen (resected)** red, **Remnant (future liver)** green, **At-risk margin band**
orange, **Original liver (context)** — off by default.

The summary states, per cut:
- Total liver volume (cm³)
- Resected volume and share (%)
- Remnant volume and **FLR %** (future liver remnant)
- At-risk volume: liver left inside the requested margin
- When a margin is set, each mapped structure's distance to the cut surface,
  quoted with the grid's own resolution — a 0.3 mm figure is not a 0.3 mm accurate
  measurement. Structures the surface runs through report 0 mm.
- Anything inside the margin is repeated as a warning line in red.

Degenerate cuts are called out: *"This cut removes no liver — the surface misses the
organ"*, *"No liver remains after this cut."* Internal consistency checks (halves must
not overlap, must together equal the liver, volumes must conserve) report themselves as
warnings rather than being silently fixed.

### 6.3 Place the surface with the mouse in 3D
When a liver exists, a toolbar appears above the 3D pane. The tools replace the
sliders for one cut; the panel then shows the parameters it actually used.

| Tool | Gesture | What happens |
| --- | --- | --- |
| **Drag plane** | grab the widget, slide and tilt it, release | the plane is live while dragging; halves and numbers recompute on release |
| **Scissors** | click points around the region on the liver capsule, then press **Cut** (**Clear** redraws the loop) | the clicks become a closed spline swept through the organ along your viewing direction |
| **Freehand line** | press-drag-release a *line* across the liver, then release | the stroke is fitted by least squares into a plane and swept along the viewing direction; on release the halves follow |

The freehand tools refuse bad input rather than guessing, and print the reason in the
tab: a trace needs ≥3 distinct clicks (within 2 mm counts as one) and must enclose a
real area; a stroke must be ≥10 mm on screen and must not wander so much that it is
really an outline.

A drawn line says *where* to cut, not *which half comes away* — the app takes the
smaller side, because a hand drawn across an organ asks for a specimen, not the organ.
**Take the other side** is the last word when that guess is wrong.

A surface placed in 3D cannot be written back into three tilts and a radius, so the
sliders hide it. Moving any control hands the description back to the panel.

### 6.4 The resectogram
Below the controls, the **Resectogram** pane shows the cut face unrolled flat — one
square per patch of tissue, hatched where it sits inside the margin. The mode selector
switches between **"Tissue the surface runs through"** and **"Couinaud segments"**, with
a legend for what is actually in the picture and a caption with the numbers behind it.
It comes from the same computation as the 3D rim and the report, so the three cannot
disagree.

### 6.5 Multi-step plans, undo and export
**Accepted operations** lists the cuts the plan is made of, in the order they were
accepted, with **Undo last**, **Redo** and **Reset plan**.

- Accepted operations are stored as a list; **nothing is ever written into the masks**.
- The liver the next cut divides is the original minus everything accepted so far —
  which is what makes a second cut a *second* cut rather than a second attempt.
- **FLR is always defined against the organ the patient came with**, so a preview
  states both its own step and the plan it sits on.
- **Cancel** discards the preview you are looking at. **Reset plan** empties the
  accepted plan. Two different actions; confirmed work does not vanish when a preview
  is thrown away.

**Export plan and measurements** writes the previewed plan to
`results/<case>/resection/` (the directory is overwritten on each export):

| File | Contents |
| --- | --- |
| `plan.json` | case geometry, the cut's parameters, the margin, all measurements, structure distances, resectogram statistics, warnings, disclaimer |
| `plan.md` | the same as a readable page: case geometry, cutting surface, measurements table, structures-vs-surface table, resectogram section, warnings, disclaimer |
| `resected.nii.gz`, `remaining.nii.gz`, `margin_band.nii.gz` | the plan's voxels on the case's grid, re-importable |

Because the cut's parameters are stored, `plan_from_report()` rebuilds exactly that
surface — "re-run that plan" is a real instruction, not a request to remember a slider
position.

---

## 7. Troubleshooting

| Symptom | Cause / fix |
| --- | --- |
| Resection tab greyed out | No liver mask. Load a CT and run segmentation with the Liver group. |
| *"Not enough memory (RAM) to run the '…' model"* | Close other programs and retry; raise the Windows page file; or use a machine with more RAM. |
| Every segmentation run fails with `JSONDecodeError` | A corrupted TotalSegmentator `config.json` — the app moves it aside on the next run automatically. |
| Segmentation takes very long | CPU inference, and/or the models are being downloaded for the first time. |
| Structure shows *"(none found)"* | The model ran and genuinely found nothing (e.g. no tumors). Not an error. |
| *"… is not aligned to the reference geometry — skipped"* | A saved mask came from a different volume/resampling. Re-run segmentation for this CT. |
| *"No DICOM series found in: …"* | The chosen folder and its subfolders hold no readable series. |
| Nothing in the 3D pane | No structure is ticked in Segmentation → Display, or segmentation has not run. |
| A cut removes no liver | The surface misses the organ — re-centre it (*Centre on crosshair* or drag it in 3D). |
| Panel bottom cut off / window too tall | Panels scroll inside their tab; the 3D × 2×2 grid keeps its size. The Resection panel is a scrollbar-gutter wider than its viewport and can be nudged sideways ~14 px. |

Console output (`python main.py` in a terminal) carries the details: DICOM discovery,
mask geometry rejections, which segmentation task is running.

---

## 8. Limitations — read before relying on any number

- **Not for clinical use.** Research/educational prototype; outputs are
  research-planning measurements over a segmentation, never a safety verdict.
- A margin measured against a mask that missed a lesion measures nothing.
- Distances are limited by the voxel grid; volumes by voxel counting on that grid.
- Structures are only reported against the cut if they were segmented — segment the
  vessels and tumors you care about before planning.
- HU / radiomic tissue-quality analysis, vascular graphs and uncertainty
  quantification are on the roadmap and **not** part of this build.
- Nothing in the planning path modifies the original masks.

---

## 9. Code map (for contributors)

| Path | Responsibility |
| --- | --- |
| [main.py](main.py) | entry point: Qt bindings + thread env vars, then the window |
| [src/gui/main_window.py](src/gui/main_window.py) | controller: wiring, loading, worker threads, plan actions |
| [src/gui/tabs/](src/gui/tabs) | Data, Segmentation and Resection panels — UI only |
| [src/gui/viewer/](src/gui/viewer) | 2D slice panes, 2×2 layout, PyVista 3D view, cut tools, resectogram pane |
| [src/core/](src/core) | `MedicalVolume`, `CaseManager`, structure registry, `ResectionResult` |
| [src/io/](src/io) | DICOM series and NIfTI load/save |
| [src/segmentation_module/](src/segmentation_module) | TotalSegmentator wrapper + worker thread |
| [src/resection_module/](src/resection_module) | cuts, partitioning, distance maps, volumetry, margin, resectogram, history, report |
| [tests/](tests) | pytest suite for geometry, resection maths, report, history and GUI layout |

Conventions worth knowing: all patient↔voxel conversion goes through
`MedicalVolume.voxel_to_patient` / `patient_to_voxel` so the direction matrix is never
forgotten; voxel arrays are `(Z, Y, X)` while spacing/origin are `(X, Y, Z)`; structure
colour, label and layer come only from the registry, so the 2D map and the 3D view
always agree.
