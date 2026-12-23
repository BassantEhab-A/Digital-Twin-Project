<h1>LIVER DIGITAL TWIN: Functional Liver Planning</h1>
<blockquote>
    <p><strong>A Computational Medical Imaging & Virtual Hepatectomy Framework for Quantitative Functional Assessment of the Liver</strong></p>
    <p><em>Undergraduate Graduation  Project — Medical Biophysics</em></p>
</blockquote>
<hr />


**Contents:** [Demo](#demo) · [Overview](#overview) · [What works](#what-worksy) · [Installation](#installation) · [Usage](#usage) · [Architecture](#architecture) · [TODOs](#todos)

## Demo

![Load a CT, show its structures, move a cutting plane, check the vessels, validate](docs/demo/demo.gif)

A recording of the application itself on a real CT (3D-IRCADb-01, case 1). Every number is computed by the app during the recording.

| | |
|---|---|
| ![Liver, tumours, portal and hepatic veins](docs/demo/1_structures.png) Structures in 2D and 3D | ![Couinaud segments](docs/demo/2_couinaud.png) Couinaud segments |
| ![Cut assessment: CRITICAL](docs/demo/3_vessel_check.png) Vessel check of the moving plane | ![Validated cut](docs/demo/4_validated.png) The same cut, validated |

**Why the vessels matter.** Once validated, this cut leaves 733 mL, 52.9 % of the functional liver, far above the 25 % minimum: by volume alone it looks fine. The vessel check rates it **CRITICAL**: it cuts 19 vessels, and only 521 mL (37.6 %) of the liver is left with both blood inflow and outflow.

What the recording does not show: the segmentation running. Its masks were made before and are loaded from disk. Liver, tumours, vena cava and Couinaud segments come from TotalSegmentator; the portal and hepatic veins are the expert masks of the dataset. The plane was chosen to show the software, not by a surgeon.

<details>
<summary>Record it again</summary>

Download case 1 of [3D-IRCADb-01](https://www.ircad.fr/research/data-sets/liver-segmentation-3d-ircadb-01/) and unzip its `PATIENT_DICOM` and `MASKS_DICOM`.

1. In the app, load the case folder and segment the vessels, tumours and Couinaud segments.
2. Import the expert veins, build their graphs, and record:

```
python -m scripts.import_ircadb_masks C:/data/3Dircadb1/3Dircadb1.1
python -m scripts.build_vascular_graphs results/3Dircadb1.1
python -m scripts.record_demo C:/data/3Dircadb1/3Dircadb1.1
```

</details>

CT and expert masks: 3D-IRCADb-01, IRCAD France.

<h2> Summary & Overview</h2>
<p>Surgical planning for liver resection (hepatectomy)  relies heavily on anatomical volume calculations. While measuring the prospective remnant liver volume  provides basic safety thresholds, anatomical volume does not always correlate linearly with functional hepatic reserve, especially in patients with underlying parenchymal diseases (e.g., steatosis, cirrhosis, or post-chemotherapy tissue changes).</p>

<p><strong>LIVER DIGITAL TWIN</strong> is an open-source computational biophysics pipeline designed to bridge the gap between anatomical structure and tissue quality. By integrating 3D Computed Tomography (CT) volume reconstruction, automated deep-learning segmentation, quantitative Hounsfield Unit (HU) radiomics, and simulated surgical resection, this framework constructs a patient-specific "Digital Twin" to estimate and visualize both the <strong>quantity</strong> and <strong>quality</strong> of functional liver tissue post-resection.</p>

## Our srategy :
- Make a complete working pipeline and consider this as our MVP the we will go through iterating through it to improve with the help  of surgoans - our end users - and make our imporovemtns driven by experts.

- An app where the user can upload a ct volume for abdomen and can run liver segmentation (including liver 8 segments and vessels) followed with tumor segmentation so he can see all these parts segmented. Then in another window he can interactively run a plane cutting where after each action he can see the volume of remananet part and weither this is safe to patient or not .

- **Anatomical modelling:** 3D geometry in patient coordinates, straight from DICOM or NIfTI.
- **Virtual intervention:** simulated resections, with the remnant volume and the vessels it loses.
- **Tissue characterisation** *(planned)*: parenchymal quality from Hounsfield Units and texture.
<blockquote>
    <p><strong>Disclaimer:</strong> <em>This software is an educational and scientific research prototype developed as an undergraduate graduation thesis. It is not approved for clinical diagnostic or therapeutic use.</em></p>
</blockquote>

## What works today

| Process | capability |
|---|---|
| CT loading | NIfTI files and DICOM series, window width / level, synchronised axial, sagittal and coronal views |
| Segmentation | TotalSegmentator in the background: liver, vessels, tumours, Couinaud segments; saved results are reused |
| 3D view | Closed surfaces checked against the CT grid |
| Virtual resection | Plane, freehand contour, or 3D brush with undo / redo; validated on the original voxels; meshes, masks and JSON report |
| Remnant volume (FLR) | Tumour excluded; adjustable threshold for normal liver, after chemotherapy / steatosis, cirrhosis |
| Vessels | Portal and hepatic graphs, Couinaud mapping, cut vessels and lost inflow / outflow for every cut |

**Main limit:** the vessel check needs separate portal and hepatic vein masks. So far that means the expert masks: there is no automatic hepatic vein mask, and the automatic portal graph failed on both cases evaluated so far (3D-IRCADb 1 and 12). Without the masks, the app reports the vessels as UNKNOWN, never as safe.

## Installation

Developed on Windows with Python 3.11.

```
git clone https://github.com/BassantEhab-A/Digital-Twin-Project.git
cd Digital-Twin-Project
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python main.py
```

- For segmentation on a GPU, install a CUDA build of [PyTorch](https://pytorch.org) first. On a CPU each model can take several minutes, and the first run downloads the models.
- Optional: copy `.env.example` to `.env` to change logging, profiling and thread limits.

## Usage

1. **Data** tab: load a NIfTI file or a DICOM folder.
2. **Segmentation** tab: tick what to segment and run it, or load saved masks.
3. **Resection** tab: start a resection, choose a method, cut, validate, save.

| Command (`python -m ...`) | Purpose |
|---|---|
| `scripts.build_mesh` | Mask → validated mesh |
| `scripts.import_ircadb_masks` | Expert portal / hepatic vein masks of a 3D-IRCADb case |
| `scripts.build_vascular_graphs` | Vessel masks → portal and hepatic graphs |
| `scripts.map_couinaud` | Graphs + segments → Couinaud map and territories |
| `scripts.segment_ircadb`, `scripts.evaluate_vessels` | Automatic against expert vessels |
| `scripts.record_demo` | The demo above |
| `pytest tests` | Tests, on synthetic phantoms |

## Architecture
```
Digital-Twin-Project/
├── main.py                            # Entry point: .env, logging, window
├── src/
│   ├── core/                          # Case state and domain model
│   │   ├── case_identity.py           # Case name and CT fingerprint
│   │   ├── case_manager.py            # Current case, masks, result paths
│   │   ├── geometry.py                # Voxel grid <-> LPS mm, "same grid" check
│   │   ├── medical_volume.py          # MedicalVolume: array + spacing / origin / direction
│   │   ├── structures.py              # Registry of segmentable structures
│   │   └── stuctures.py               # Old name, still imported by segmentation_module
│   ├── io/                            # Medical image readers / writers
│   │   ├── dicom_io.py                # DICOM series (+ metadata)
│   │   ├── ircadb_masks.py            # 3D-IRCADb expert masks + geometry check
│   │   └── nifti_io.py                # NIfTI load (LPS) / save
│   ├── segmentation_module/
│   │   ├── segmentation.py            # TotalSegmentator wrapper
│   │   ├── segmentation_runner.py     # QThread worker
│   │   └── venous_split.py            # Hepatic veins / IVC separation, hepatic roots
│   ├── mesh_module/                   # Mask → mesh
│   │   ├── surface.py                 # vtkFlyingEdges3D surface in LPS mm
│   │   ├── validation.py              # Closed / aligned-with-CT checks, mesh volume
│   │   └── export.py                  # .vtp / .stl + JSON report
│   ├── resection_module/              # Virtual hepatectomy
│   │   ├── plane_cut.py               # Plane cut, preview volumes, results
│   │   ├── freehand.py                # Ray-cast contour, extrusion cut
│   │   ├── brush.py                   # 3D brush: strokes, undo / redo, replay
│   │   ├── split.py                   # Split, validate, rasterise onto the original mask
│   │   ├── vessels.py                 # Transections, calibre, drainage, tumour margin
│   │   ├── cut_assessment.py          # Crossed vessels, lost inflow / outflow
│   │   ├── safety.py                  # Every threshold: FLR and vessels
│   │   └── export.py                  # Meshes, masks and JSON report
│   ├── vascular_module/               # Vessel mask → rooted graph
│   │   ├── builder.py                 # The whole pipeline, lengths and diameters
│   │   ├── skeleton.py                # Isotropic resampling, skeleton, loops
│   │   ├── roots.py                   # Portal trunk at the hilum, hepatic veins at the IVC
│   │   ├── tree.py                    # Segments, spur pruning
│   │   ├── graph.py                   # Nodes, edges, consistency check, JSON
│   │   ├── couinaud.py                # Couinaud segments of the edges
│   │   ├── territories.py             # Nearest-branch territories (geometric approximation)
│   │   └── compare.py                 # Automatic against expert graph
│   └── gui/
│       ├── main_window.py             # Window, loading, segmentation
│       ├── resection_controller.py    # Resection workflow: cut, check, validate, save
│       ├── background.py              # Vessel checks outside the GUI thread
│       ├── tabs/
│       │   ├── data_tab.py            # Load data, window / level
│       │   ├── segmentation_tab.py    # What to segment and display
│       │   ├── resection_tab.py       # Controls of the three methods, results
│       │   └── report_text.py         # Reports → text of the Resection tab
│       └── viewer/
│           ├── quad_viewer.py         # 2 × 2 layout, shared crosshair
│           ├── slice_viewer.py        # One 2D pane (matplotlib)
│           ├── viewer_3d.py           # 3D view (PyVista)
│           ├── surface_tools.py       # Freehand and brush mouse tools
│           └── pane_header.py         # Orientation bar + slider
├── scripts/                           # Command line tools, see "Usage"
├── tests/                             # One file per topic; the workflow test drives the real window
├── docs/                              # Methods and limits, demo
└── results/                           # Per-case outputs (never committed)
    └── <case>/
        ├── case.json                  # Case name + fingerprint of the CT that owns this folder
        ├── <structure>.nii.gz         # One mask per structure
        ├── expert_import/             # Import report, hepatic roots, IVC, other veins
        ├── vascular/                  # Graphs, Couinaud maps, territories
        ├── meshes/                    # Surfaces + validation reports
        └── resection/                 # Remnant / resected meshes and masks, resection_report.json
```

**Methods and limits:** [segmentation operations](docs/SEGMENTATION_OPERATIONS.md) · [vascular graphs](docs/VASCULAR_GRAPH.md) · [Couinaud mapping](docs/COUINAUD_MAPPING.md) · [cut assessment](docs/CUT_ASSESSMENT.md) · [changelog](changelog.md)

## TODOs

### Step 1 — Upload & CT viewer

- [x] Set up a basic project repository on GitHub.
- [x] Build a simple upload button for CT scans (DICOM or NIfTI format).
- [x] Display the 2D slices (axial, coronal, sagittal views) so the user can scroll through the scan.

<details>
<summary>🧠 Learning points for step 1</summary>

- **Git & Version Control:** Learn how to initialize a repository (`git init`), make clean commits (`git add`, `git commit`), and push your code to GitHub (`git push`). Always write clear commit messages like `feat: add CT file upload component`.
- **Software Engineering Planning:** Learn how to break down a big idea into a tiny, working piece (MVP). Don't try to build everything at once; start by just getting a file to upload and display.
- **Understanding DICOMs & Metadata:** Learn how medical images are stored. Unlike standard JPEGs, DICOM files contain metadata headers (voxel spacing, patient orientation, slice thickness) that tell software how pixels map to real-world millimeters.

</details>

### Step 2 — One-click segmentation

- [x] Pass the loaded CT to the segmentation backend.
- [x] Run TotalSegmentator in the background to extract masks for:
  - [x] Liver
  - [x] Tumours (if present)
  - [x] Vascular structures & Couinaud segments
- [x] Show the resulting masks in the 2D and 3D views.

<details>
<summary>🧠 Learning points for step 2</summary>

- **What is Image Segmentation?:** Learn the core computer vision concept of classification vs. segmentation—teaching a computer to label every single pixel or voxel as "liver", "tumor", or "background".
- **How TotalSegmentator Works:** Learn about the **nnU-Net** framework. Understand how the model was trained on diverse clinical data using 3D U-Net encoder-decoder architectures with skip connections, and how it handles inference using patch-based processing to fit within GPU memory limits.
- **Project Structure & API Design:** Learn how to design a clean client-server architecture where the frontend handles user interaction and the backend handles heavy AI processing.

</details>

### Step 3 — 3D rendering & marching cubes

- [x] Convert the voxel masks into smooth, closed 3D surfaces.
- [x] Render the liver, tumours and vessels together in an interactive 3D viewer (rotate, zoom, show / hide).
- [ ] Let the user change the transparency of each structure (today only of the retained and removed parts).

<details>
<summary>🧠 Learning points for step 3</summary>

- **Voxel Masks vs. Meshes:** Understand the difference between 3D voxel grids (like digital Lego blocks) and smooth vector **meshes** (made of vertices, edges, and triangles).
- **Mask-to-Mesh Conversion (Marching Cubes):** Learn how the **Marching Cubes** algorithm scans a 3D binary mask and generates a continuous triangle surface so it looks smooth and realistic.
- **Basic Mesh Operations:** Learn about mesh cleanup, such as smoothing (removing jagged staircase artifacts from pixels) and decimation (reducing triangle count so the 3D app runs fast).

</details>

### Step 4 — Interactive cut & safety check

- [x] Place a cutting plane with sliders or a handle in the 3D view.
- [x] Cut the liver mesh and volume along that plane.
- [x] Calculate the **remnant liver volume** and warn when it falls below the threshold.
- [x] Beyond the plane: freehand contour and 3D brush.

<details>
<summary>🧠 Learning points for step 4</summary>

- **Git Branching & Merging:** Learn how to use feature branches (`git checkout -b feature/cutting-plane`), resolve merge conflicts, and merge your work safely back into the main branch.
- **Geometric Slicing & Boolean Operations:** Learn how software performs mathematical cuts on 3D meshes and voxel volumes.
- **Clinical Safety Logic:** Understand how engineers translate real-world medical rules (like avoiding post-operative liver failure) into simple, automated code checks.

</details>

### Phase 2 — Advanced surgical planning

-[ ] Vessel-aware planning: Build a patient-specific vascular graph from the portal and hepatic vessel masks, map vessels to Couinaud segments, and flag candidate cutting planes that intersect critical inflow or outflow structures. (Zeinab)

**what zeinab did and what left**
- [x] Patient-specific portal and hepatic graphs from vessel masks.
- [x] Map the vessels to Couinaud segments.
- [x] Flag cuts that cross critical inflow or outflow vessels, for all three methods.
- [ ] Automatic portal and hepatic vein masks good enough for the graphs, so that expert masks are not needed.
- [ ] Build the graphs from the app instead of the command line.


-[ ]Functional liver remnant (FLR): Calculate FLR volume and percentage after each simulated resection, distinguish total FLR from tumor-free/healthy FLR, and make safety thresholds configurable by liver disease or treatment status.(Bassant)

**what zeinab did and what left**
- [x] FLR volume and percentage after each simulated resection.
- [x] Exclude the tumour from the functional volume.
- [x] Thresholds adjustable by liver disease or treatment.
- [ ] Tissue quality from Hounsfield Units and texture, to tell healthy from diseased remnant.


-[ ] Uncertainty quantification: Propagate segmentation, registration, HU/tissue-quality, and cutting-plane uncertainty into FLR and safety estimates; display confidence intervals or risk bands alongside each result.(Bassant)

-[ ] Validate vessel-aware FLR and uncertainty outputs against annotated cases and review the safety rules with clinical experts before presenting them as planning guidance.(Zeinab)

**what zeinab did**
- [x] Tool that compares automatic with expert vessels for identical cuts.

### What's next?
**Suggestion**
The most useful next step is automatic vessel masks: they are what stops the vessel check from working on a new patient. Then tissue quality, uncertainty and expert review, before the paper.