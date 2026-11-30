# LIVER DIGITAL TWIN: Functional Liver Planning

> **A Computational Medical Imaging & Virtual Hepatectomy Framework for Quantitative Functional Assessment of the Liver**
>
> *Undergraduate Graduation Project — Medical Biophysics*

> **Disclaimer:** *This software is an educational and scientific research prototype developed as an undergraduate graduation thesis. It is not approved for clinical diagnostic or therapeutic use.*

---

## Summary & Overview

Surgical planning for liver resection (hepatectomy) relies heavily on anatomical volume calculations. While measuring the prospective remnant liver volume provides basic safety thresholds, anatomical volume does not always correlate linearly with functional hepatic reserve, especially in patients with underlying parenchymal diseases (e.g., steatosis, cirrhosis, or post-chemotherapy tissue changes).

**LIVER DIGITAL TWIN** is an open-source computational biophysics pipeline designed to bridge the gap between anatomical structure and tissue quality. It integrates 3D Computed Tomography (CT) reconstruction, automated deep-learning segmentation and simulated surgical resection into a patient-specific "Digital Twin" that estimates and visualizes the **quantity** of liver tissue left after resection. Quantifying its **quality** through Hounsfield Unit (HU) radiomics is the next planned step (see [Roadmap](#roadmap)).

### What the app does today

1. Load an abdominal CT (DICOM series or NIfTI) and browse it in axial, sagittal and coronal views with window/level control.
2. Segment the liver, hepatic vessels, portal/splenic vein, inferior vena cava, liver tumours and the 8 Couinaud segments with TotalSegmentator.
3. Reconstruct closed, validated 3D surfaces of every structure.
4. Plan a virtual resection with a **plane**, a **freehand contour** or a **3D brush**.
5. Get the remnant and resected volumes, the future liver remnant (FLR) percentage with a safety check, and an analysis of transected vessels and tumour margin.
6. Save meshes (VTP/STL), voxel masks (NIfTI, in the CT's original geometry) and a JSON report.

---

## Our strategy

- We first build a complete working pipeline and treat it as our MVP. Then we iterate on it with the help of surgeons — our end users — so that improvements are driven by experts.
- The user uploads an abdominal CT and runs liver segmentation (including the 8 liver segments and vessels), followed by tumour segmentation, and sees all these parts segmented. In another window they interactively cut the liver and, after each action, see the remnant volume and whether it is safe for the patient.
- Once the pipeline is complete, we will first focus on publishing this work in a paper, then keep improving it.

---

## Medical & Scientific Motivation

When a surgeon evaluates a patient for major liver resection, two critical questions must be answered:

1. **How much liver volume will remain after surgery?**
2. **Is the remaining tissue healthy enough to sustain metabolic function?**

Standard surgical workflows rely on manual or semi-automated contouring to estimate remnant volume. However, tissue heterogeneity, fatty infiltration and regional vascular perfusion differences remain unquantified.

This project applies a **Digital Twin methodology** in a medical imaging context:

| Pillar | Description | Status |
|---|---|---|
| **Anatomical modelling** | Reconstructing 3D patient geometry directly in the CT's coordinate space | ✅ Implemented |
| **Virtual intervention** | Simulating resections to evaluate post-surgical outcomes in a risk-free environment | ✅ Implemented |
| **Tissue characterisation** | Quantifying parenchymal health through HU mapping and radiomic texture features | ⏳ Planned — no code yet |

Commonly cited minimum FLR (as % of functional liver volume): about **20–25 %** for normal parenchyma, **≈30 %** after chemotherapy or with steatosis, and **≥40 %** in selected cirrhotic patients. The app uses 25 / 30 / 40 % as editable defaults.

---

## Current Progress

| Feature | Status | How it was checked |
|---|---|---|
| Loading CT volumes from NIfTI (reoriented to LPS) | ✅ Working | Automated tests |
| Loading DICOM CT series | ✅ Working | Used on our cases; no automated test |
| Slice navigation, window width / level | ✅ Working | Manual use |
| Segmentation with TotalSegmentator (liver, vessels, tumours, Couinaud segments) | ✅ Working | Manual runs (needs model weights; GPU recommended) |
| Colored 2D overlays and 3D surfaces per structure | ✅ Working | Tests + manual use |
| Mask → closed, validated 3D mesh (`vtkFlyingEdges3D`) | ✅ Working | 14 tests + real case |
| Plane resection (`vtkPlane` + `vtkClipClosedSurface`) | ✅ Working | Tests + real case |
| Freehand-contour resection | ⚠️ Working, one known defect | Tests + real case — see [Known limitations](#known-limitations) |
| 3D brush resection with undo / redo / reset | ✅ Working | Tests + simulated mouse input + real case |
| Removed / remnant voxel masks on the original segmentation | ✅ Working | Tests + real case (voxel-exact) |
| Remnant volume, FLR % and safety check | ✅ Working | Tests |
| Vessel transection and tumour-margin analysis | ✅ Working on phantoms | Tests on synthetic tubes; no clinical ground truth |
| HU radiomics / tissue quality | ⏳ Not started | — |

### Results

https://github.com/user-attachments/assets/44afeebf-0320-49b2-a0c8-dbb6f0b47c96

---

## Installation

**Requirements:** Python 3.11, Windows / Linux / macOS. A CUDA GPU is strongly recommended for segmentation (CPU works but each model can take several minutes).

```bash
# 1. Get the code
git clone https://github.com/BassantEhab-A/Digital-Twin-Project.git
cd Digital-Twin-Project

# 2. Create and activate a virtual environment
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # Linux / macOS

# 3. (GPU only) install a CUDA build of PyTorch first — see https://pytorch.org

# 4. Install the dependencies
pip install -r requirements.txt

# 5. Start the application
python main.py
```

The first segmentation run downloads the TotalSegmentator model weights.

---

## Using the App

### 1 · Data tab
- **Load NIfTI** or **Load DICOM Folder** (subfolders are searched; the first DICOM series found is used).
- Adjust **Window Width / Window Level** (defaults 300 / 50 HU).
- Use the slider in each view's header or click in a view to move the crosshair.

### 2 · Segmentation tab
- Tick the groups to segment: Liver (always), Vessels, Tumors, Couinaud segments.
- **Run Segmentation**. Results already on disk are loaded instead of recomputed unless *Recompute* is ticked.
- Toggle each structure's visibility in the **Display** list.

### 3 · Resection tab
Click **Start resection**, then choose a **Method**:

| Method | How to use it |
|---|---|
| **Plane** | Choose an orientation (sagittal / coronal / axial), then move **Offset**, **Tilt 1**, **Tilt 2** — or tick *Drag the plane in the 3D view*. The plane normal points to the part that is removed; *Swap* flips it. |
| **Freehand contour** | Turn on **Draw**, rotate the liver so the region faces you (right / middle button, wheel), then hold the **left** button and trace one closed loop. Choose *through the whole liver* or a depth, then **Cut along contour**. The cut goes straight away from you along the view direction. |
| **3D brush** | Turn on **Brush**. Left-drag = cut, mouse = move the brush, wheel = radius, Ctrl+wheel = depth, **Ctrl+Z / Ctrl+Y** = undo / redo, **Reset** = back to the original liver. **Restore** mode paints removed tissue back. |

Then:
- **Validate & create masks** builds the removed / remnant voxel masks and runs all checks (closure, components, volume conservation, mesh-vs-mask agreement). Plane volumes are a *preview* until validated.
- **Volumes** shows the functional liver volume (tumour excluded), remnant (FLR) and resected volumes, and a SAFE / BORDERLINE / UNSAFE verdict for the chosen parenchyma condition and threshold.
- **Vessels & tumour** shows vessel volume removed, transected vessels with their calibre, vessel cut off from the main tree, tumour removed and the closest margin.
- **Save resection** writes everything to `results/<case>/resection/`.

### Command line: build a validated mesh

```bash
python -m scripts.build_mesh --ct <ct.nii.gz or DICOM folder> --mask results/<case>/liver.nii.gz
```

Writes `.vtp`, `.stl` and a JSON report to `results/<case>/meshes/` and exits with code 1 if any check fails.

### Running the tests

```bash
python -m pytest tests
```

60 tests on synthetic phantoms (mesh, plane, freehand, split, brush, vessels). They run headless — no GPU, display or patient data needed.

---

## Architecture

```
main.py ─► MainWindow (controller, PySide6)
             ├── Tabs: Data · Segmentation · Resection      (emit Qt signals)
             ├── QuadViewer: 3 × SliceView (matplotlib) + VolumeViewer3D (PyVista / VTK)
             └── CaseManager: current CT, masks, results/<case>/ paths
                     │
   Qt-free computation packages (unit-tested)
     io/ ──── segmentation_module/ ──── mesh_module/ ──── resection_module/
     SimpleITK  TotalSegmentator (QThread)   VTK            VTK · NumPy · SimpleITK
```

- **Communication:** Qt signals for UI events; direct calls for computation; a `QThread` worker for segmentation only; files under `results/<case>/` persist results between sessions.
- **Data model:** `MedicalVolume` holds a NumPy array indexed `(Z, Y, X)` plus `spacing`, `origin` and `direction` in SimpleITK `(x, y, z)` order. Voxel index → patient millimetres: `p = origin + D · diag(spacing) · (i, j, k)`, in LPS (+x left, +y posterior, +z superior).
- **Structure registry:** `src/core/stuctures.py` is the single list of the 13 segmentable structures, their colors and the TotalSegmentator task that produces each one. Adding a structure is one line there.

### Processing pipeline

| Stage | What happens | Main tools |
|---|---|---|
| Load | DICOM series sorted by GDCM, or NIfTI reoriented to LPS | SimpleITK, pydicom |
| Segment | 3 TotalSegmentator tasks (`total`, `liver_vessels`, `liver_segments`) | TotalSegmentator (nnU-Net, PyTorch) |
| Mesh | largest component → crop + pad → Flying Edges iso 0.5 → affine to LPS mm → windowed-sinc smoothing → outward normals | SimpleITK, VTK |
| Validate mesh | no holes / non-manifold edges, vertices on the mask boundary, volume vs voxel count | VTK, NumPy |
| Cut | plane clip with caps · freehand extrusion prism · brush capsules (overlapping spheres) | VTK, NumPy, matplotlib.path |
| Split | removal region rasterised on the CT grid and intersected with the **original** liver mask — never resampled, never replaced by a mesh | `vtkPolyDataToImageStencil` |
| Measure | voxel volumes (tumour excluded), FLR %, vessel transections (PCA calibre), tumour margin (Maurer distance map) | NumPy, SimpleITK |
| Export | VTP / STL meshes, NIfTI masks in the original file orientation (re-read and verified), JSON report | VTK, SimpleITK |

---

## Project Directory Tree

```
Digital-Twin-Project/
│
├── main.py                            # Application entry point
├── README.md
├── changelog.md
├── requirements.txt                   # Python dependencies
├── .gitignore                         # results/ and medical images are never committed
│
├── src/
│   ├── core/                          # Case state and domain model
│   │   ├── case_manager.py            # Current case, masks, result paths
│   │   ├── medical_volume.py          # MedicalVolume: array + spacing/origin/direction
│   │   └── stuctures.py               # Registry of segmentable structures
│   │
│   ├── io/                            # Medical image readers / writers
│   │   ├── dicom_io.py                # DICOM series loading (+ metadata)
│   │   └── nifti_io.py                # NIfTI load (LPS) / save
│   │
│   ├── segmentation_module/           # Segmentation
│   │   ├── segmentation.py            # TotalSegmentator wrapper
│   │   └── segmentation_runner.py     # QThread worker
│   │
│   ├── mesh_module/                   # Mask → mesh
│   │   ├── surface.py                 # vtkFlyingEdges3D surface in LPS mm
│   │   ├── validation.py              # Closed / aligned-with-CT checks
│   │   └── export.py                  # .vtp / .stl + JSON report
│   │
│   ├── resection_module/              # Virtual hepatectomy
│   │   ├── plane_cut.py               # Plane cut, preview volumes, results
│   │   ├── freehand.py                # Ray-cast contour, extrusion cut
│   │   ├── brush.py                   # 3D brush: strokes, undo / redo, replay
│   │   ├── split.py                   # Split + validate + rasterise onto the original mask
│   │   ├── vessels.py                 # Vessel transections, calibre, tumour margin
│   │   ├── safety.py                  # FLR thresholds by liver condition
│   │   └── export.py                  # Meshes, masks and JSON report
│   │
│   └── gui/                           # Qt user interface
│       ├── main_window.py             # Main window + controller logic
│       ├── tabs/
│       │   ├── data_tab.py            # Load data, window / level
│       │   ├── segmentation_tab.py    # What to segment and display
│       │   └── resection_tab.py       # Plane / freehand / brush, volumes, vessels
│       └── viewer/
│           ├── quad_viewer.py         # 2 × 2 layout orchestrator
│           ├── slice_viewer.py        # One 2D slice pane (matplotlib)
│           ├── pane_header.py         # Colored orientation bar + slider
│           └── viewer_3d.py           # 3D view (PyVista): meshes, cuts, freehand, brush
│
├── scripts/
│   └── build_mesh.py                  # CLI: mask → validated mesh
│
├── tests/                             # 60 headless tests on synthetic phantoms
│   ├── test_mesh.py
│   ├── test_resection.py
│   ├── test_freehand.py
│   ├── test_split.py
│   └── test_brush.py
│
└── results/                           # Per-case outputs (gitignored)
    └── <case_name>/
        ├── input_<case>.nii.gz        # DICOM → NIfTI conversion (input for the model)
        ├── <structure>.nii.gz         # One mask per structure (liver, liver_tumor, ...)
        ├── meshes/                    # <structure>.vtp / .stl + <structure>_mesh_report.json
        └── resection/                 # remnant.* / resected.* meshes, removed_mask.nii.gz,
                                       # remnant_mask.nii.gz, contour.vtp, cutting_surface.vtp,
                                       # resection_report.json
```

---

## Known Limitations

- **Tissue quality is not implemented yet.** "Safe" currently means *above a volume threshold*; there is no HU or texture-based measure of parenchymal health.
- **Remnant % uses the measured total liver volume**, not a standardised liver volume from body surface area (the app has no height / weight input).
- **Orientation:** NIfTI volumes are reoriented to LPS on load; DICOM volumes are kept as read, while masks are always reloaded as NIfTI (LPS). This agrees for usual axial CT. For unusual orientations, the mask check in `CaseManager` compares array shapes only; the resection step does a full header check and refuses mismatches.
- **DICOM folders with several series:** the first series found is used.
- **Segmentation masks from different tasks do not fully agree** — e.g., Couinaud segments can extend beyond the liver mask. The portal vein and IVC masks usually lie outside the liver mask, so the vessel analysis cannot report them as cut.
- **Freehand cut with a limited depth:** when the flat bottom of the cut crosses the liver wall, the displayed cutting surface can be up to a few mm off and its validation check fails. Volumes and masks are not affected. Fix planned: subdivide the bottom face.
- **Long steps run on the GUI thread** (validation, freehand cut, vessel analysis: about 2–6 s on a real liver), so the window does not repaint during them.
- **Mesh smoothing is mild by default:** volume is preserved, but slice "terraces" stay visible on thick-slice scans.
- `main.py` limits OpenMP / MKL to 1 thread for the whole process (to keep TotalSegmentator's memory use low), so all other numerical work is single-threaded too.

---

## Roadmap

### Step 1 — Upload & CT Viewer

- [x] Set up a basic project repository on GitHub.
- [x] Build a simple frontend upload button for CT scans (DICOM or NIfTI format).
- [x] Display the 2D slices (Axial, Coronal, Sagittal views) so the user can scroll through the scan.

#### 🧠 Learning Points for Step 1
- **Git & Version Control:** Learn how to initialize a repository (`git init`), make clean commits (`git add`, `git commit`), and push your code to GitHub (`git push`). Always write clear commit messages like `feat: add CT file upload component`.
- **Software Engineering Planning:** Learn how to break down a big idea into a tiny, working piece (MVP). Don't try to build everything at once; start by just getting a file to upload and display.
- **Understanding DICOMs & Metadata:** Learn how medical images are stored. Unlike standard JPEGs, DICOM files contain metadata headers (voxel spacing, patient orientation, slice thickness) that tell software how pixels map to real-world millimeters.

---

### Step 2 — One-Click Segmentation Backend

- [x] Connect a backend that takes the uploaded CT scan.
- [x] Run TotalSegmentator in the background to automatically extract masks for:
  - [x] Liver
  - [x] Tumors (if present)
  - [x] Vascular structures & Couinaud segments
- [x] Return the resulting binary masks to the viewer.

#### 🧠 Learning Points for Step 2
- **What is Image Segmentation?** Learn the core computer vision concept of classification vs. segmentation — teaching a computer to label every single pixel or voxel as "liver", "tumor", or "background".
- **How TotalSegmentator Works:** Learn about the **nnU-Net** framework. Understand how the model was trained on diverse clinical data using 3D U-Net encoder-decoder architectures with skip connections, and how it handles inference using patch-based processing to fit within GPU memory limits.
- **Project Structure & API Design:** Learn how to design a clean architecture where the user interface handles interaction and the backend handles heavy AI processing.

---

### Step 3 — 3D Rendering & Marching Cubes

- [x] Convert the voxel masks generated by the AI into smooth 3D surfaces (`vtkFlyingEdges3D`, validated closed and aligned with the CT — see `src/mesh_module/` and `python -m scripts.build_mesh --help`).
- [x] Render the liver, tumor, and vessels together in an interactive 3D viewer (rotate, zoom, change transparency).

#### 🧠 Learning Points for Step 3
- **Voxel Masks vs. Meshes:** Understand the difference between 3D voxel grids (like digital Lego blocks) and smooth vector **meshes** (made of vertices, edges, and triangles).
- **Mask-to-Mesh Conversion (Marching Cubes):** Learn how the **Marching Cubes** algorithm scans a 3D binary mask and generates a continuous triangle surface so it looks smooth and realistic.
- **Basic Mesh Operations:** Learn about mesh cleanup, such as smoothing (removing jagged staircase artifacts from pixels) and decimation (reducing triangle count so the 3D app runs fast).

---

### Step 4 — Interactive Virtual Resection & Safety Check

- [x] Place a cutting plane through the 3D liver model (orientation, offset, two tilts, or drag the plane in 3D).
- [x] Cut the liver mesh along that plane (`vtkPlane` + `vtkClipClosedSurface`; both parts capped and closed).
- [x] Freehand resection: draw a closed contour on the liver in 3D (mouse positions ray-cast onto the surface) and cut along it.
- [x] 3D brush resection with cut and restore modes, adjustable radius / depth, undo / redo and reset.
- [x] Split and validate: separate removed / remnant meshes, checked for closure, connected components and volume conservation.
- [x] Voxel masks of the removed and remnant parts on the original segmentation, saved in the original file orientation and verified voxel for voxel.
- [x] Calculate the **Remnant Liver Volume** (the percentage of liver left behind) and warn if it falls below safe clinical thresholds.
- [x] Vessel and tumour analysis of every validated cut.

#### 🧠 Learning Points for Step 4
- **Git Branching & Merging:** Learn how to use feature branches (`git checkout -b feature/cutting-plane`), resolve merge conflicts, and merge your work safely back into the main branch.
- **Geometric Slicing & Boolean Operations:** Learn how software performs mathematical cuts on 3D meshes and voxel volumes.
- **Clinical Safety Logic:** Understand how engineers translate real-world medical rules (like avoiding post-operative liver failure) into simple, automated code checks.

---

### Step 5 — Tissue Quality (next)

- [ ] HU statistics of the whole liver, the remnant and each Couinaud segment (mean, spread, liver–spleen attenuation difference as a steatosis marker).
- [ ] Radiomic texture features of the remnant parenchyma.
- [ ] Combine volume and quality into a functional remnant estimate.
- [ ] Optional standardised liver volume from height and weight.

#### 🧠 Learning Points for Step 5
- **Hounsfield Units:** Learn how CT attenuation is calibrated (water = 0 HU, air = −1000 HU) and why fatty liver appears darker than spleen.
- **Radiomics:** Learn how texture features (first-order statistics, GLCM) describe tissue heterogeneity, and why acquisition settings (contrast phase, slice thickness, kernel) must be controlled.

---

### 🚀 After the MVP
- Validate volumes against manual contours on several cases, together with surgeons.
- Advanced vascular graphs and territory-based (perfusion) resection planning.
- Uncertainty quantification of the segmentation and its effect on the remnant volume.
- Keep the user interface responsive by moving long computations to background threads.

---

## References

1. Wasserthal J et al. *TotalSegmentator: robust segmentation of 104 anatomic structures in CT images.* Radiol Artif Intell 2023;5(5):e230024.
2. Isensee F et al. *nnU-Net: a self-configuring method for deep learning-based biomedical image segmentation.* Nat Methods 2021;18:203–211.
3. Lorensen WE, Cline HE. *Marching cubes: a high resolution 3D surface construction algorithm.* Comput Graph 1987;21(4):163–169.
4. Schroeder W, Maynard R, Geveci B. *Flying edges: a high-performance scalable isocontouring algorithm.* IEEE LDAV 2015.
5. Taubin G, Zhang T, Golub G. *Optimal surface smoothing as filter design.* ECCV 1996.
6. Vauthey JN et al. *Standardized measurement of the future liver remnant prior to extended liver resection.* Surgery 2000;127(5):512–519.
7. Kishi Y et al. *Three hundred and one consecutive extended right hepatectomies: evaluation of outcome based on systematic liver volumetry.* Ann Surg 2009;250(4):540–547.
8. Shindoh J et al. *Optimal future liver remnant in patients treated with extensive preoperative chemotherapy for colorectal liver metastases.* Ann Surg Oncol 2013;20:2493–2500.
9. Maurer CR, Qi R, Raghavan V. *A linear time algorithm for computing exact Euclidean distance transforms of binary images in arbitrary dimensions.* IEEE TPAMI 2003;25(2):265–270.
10. Couinaud C. *Le foie: études anatomiques et chirurgicales.* Paris: Masson; 1957.
