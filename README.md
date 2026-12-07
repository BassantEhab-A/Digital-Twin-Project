<h1>LIVER DIGITAL TWIN: Functional Liver Planning</h1>
<blockquote>
    <p><strong>A Computational Medical Imaging & Virtual Hepatectomy Framework for Quantitative Functional Assessment of the Liver</strong></p>
    <p><em>Undergraduate Graduation  Project — Medical Biophysics</em></p>
</blockquote>
<hr />

<h2> Summary & Overview</h2>
<p>Surgical planning for liver resection (hepatectomy)  relies heavily on anatomical volume calculations. While measuring the prospective remnant liver volume  provides basic safety thresholds, anatomical volume does not always correlate linearly with functional hepatic reserve, especially in patients with underlying parenchymal diseases (e.g., steatosis, cirrhosis, or post-chemotherapy tissue changes).</p>

<p><strong>LIVER DIGITAL TWIN</strong> is an open-source computational biophysics pipeline designed to bridge the gap between anatomical structure and tissue quality. By integrating 3D Computed Tomography (CT) volume reconstruction, automated deep-learning segmentation, quantitative Hounsfield Unit (HU) radiomics, and simulated surgical resection, this framework constructs a patient-specific "Digital Twin" to estimate and visualize both the <strong>quantity</strong> and <strong>quality</strong> of functional liver tissue post-resection.</p>

## Our srategy :
- we will first make a complete working pipeline and consider this as our MVP the we will go through iterating through it to improve with the help  of surgoans - our end users - and make our imporovemtns driven by experts.

- we want an app where the user can upload a ct volume for abdomen and can run liver segmentation (including liver 8 segments and vessels) followed with tumor segmentation so he can see all these parts segmented. Then in another window he can interactively run a plane cutting where after each action he can see the volume of remananet part and weither this is safe to patient or not .

- once we have a complete pipeline we will first focus on puplishing this work in a paper then we can go through improving it 

<blockquote>
    <p><strong>Disclaimer:</strong> <em>This software is an educational and scientific research prototype developed as an undergraduate graduation thesis. It is not approved for clinical diagnostic or therapeutic use.</em></p>
</blockquote>
<hr />

<h2>Medical & Scientific Motivation</h2>
<p>When a surgeon evaluates a patient for major liver resection, two critical questions must be answered:</p>
<ol>
    <li><strong>How much liver volume will remain after surgery?</strong></li>
    <li><strong>Is the remaining tissue healthy enough to sustain metabolic function?</strong></li>
</ol>
<p>Standard surgical workflows rely on manual or semi-automated contouring to estimate remnant volume. However, tissue heterogeneity, fatty infiltration, and regional vascular perfusion differences remain unquantified.</p>
<p>This project implements a <strong>Digital Twin methodology</strong> in a medical imaging context:</p>
<ul>
    <li><strong>Anatomical Modeling:</strong> Reconstructing physical 3D patient geometry directly from DICOM coordinate spaces.</li>
    <li><strong>Tissue Characterization:</strong> Quantifying parenchymal health through Hounsfield Unit (HU) mapping and radiomic texture features.</li>
    <li><strong>Virtual Intervention:</strong> Simulating virtual resections to evaluate post-surgical outcomes in a risk-free computational environment.</li>
</ul>
<hr />

<h2>Current Progress</h2>

<ul>
  <li>Loading CT volumes from NIfTI files</li>
  <li>Loading DICOM CT series</li>
  <li>CT slice navigation</li>
  <li>Window Width / Window Level adjustment</li>
  <li>Liver segmentation using TotalSegmentator</li>
  <li>Liver mask overlay on the CT volume</li>
  <li>Display the 2D slices (Axial, Coronal, Sagittal views)</li>
</ul>

<h3>Results</h3>

https://github.com/user-attachments/assets/44afeebf-0320-49b2-a0c8-dbb6f0b47c96

<p><strong>Developer documentation:</strong> See <a href="docs/SEGMENTATION_OPERATIONS.md">Segmentation Operations Guide</a> for logging, profiling, runtime configuration, and troubleshooting.</p>

<h2>Project Directory Tree</h2>
<p>As managed inside the repository environment, processing operations are fully decoupled from local visualization tools to prevent system dependency pollution:</p>

<pre>
Liver-Digital-Twin/
<pre>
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
</pre>
</pre>

<h2>Project Download & Environment Setup</h2>

<table>
  <tr>
    <td align="center"><strong>Get the Code</strong></td>
    <td>
      Clone the repository using Git or download it as a ZIP from GitHub:
      <br>
      <code>git clone https://github.com/BassantEhab-A/Digital-Twin-Project.git</code>
      <br>
      Then open a terminal inside the project folder.
    </td>
  </tr>

### TODOS

----------------------
## Step 1 — Upload & CT Viewer

- [x] Set up a basic project repository on GitHub.
- [x] Build a simple frontend upload button for CT scans (DICOM or NIfTI format).
- [x] Display the 2D slices (Axial, Coronal, Sagittal views) so the user can scroll through the scan.

### 🧠 Learning Points for Step 1:
- **Git & Version Control:** Learn how to initialize a repository (`git init`), make clean commits (`git add`, `git commit`), and push your code to GitHub (`git push`). Always write clear commit messages like `feat: add CT file upload component`.
- **Software Engineering Planning:** Learn how to break down a big idea into a tiny, working piece (MVP). Don't try to build everything at once; start by just getting a file to upload and display.
- **Understanding DICOMs & Metadata:** Learn how medical images are stored. Unlike standard JPEGs, DICOM files contain metadata headers (voxel spacing, patient orientation, slice thickness) that tell software how pixels map to real-world millimeters.

---

## Step 2 — One-Click Segmentation Backend

- [X] Connect a backend endpoint that takes the uploaded CT scan.
- [X] Run TotalSegmentator in the background to automatically extract masks for:
  * [X] Liver
  * [ ] Tumors (if present)
  * [ ] Vascular structures & Couinaud segments
- [ ] Return the resulting binary masks back to the frontend.

### 🧠 Learning Points for Step 2:
- **What is Image Segmentation?:** Learn the core computer vision concept of classification vs. segmentation—teaching a computer to label every single pixel or voxel as "liver", "tumor", or "background".
- **How TotalSegmentator Works:** Learn about the **nnU-Net** framework. Understand how the model was trained on diverse clinical data using 3D U-Net encoder-decoder architectures with skip connections, and how it handles inference using patch-based processing to fit within GPU memory limits.
- **Project Structure & API Design:** Learn how to design a clean client-server architecture where the frontend handles user interaction and the backend handles heavy AI processing.

---

## Step 3 — 3D Rendering & Marching Cubes

- [ ] Convert the voxel masks generated by the AI into smooth 3D surfaces.
- [ ] Render the liver, tumor, and vessels together in an interactive 3D browser viewer (rotate, zoom, change transparency).

### 🧠 Learning Points for Step 3:
- **Voxel Masks vs. Meshes:** Understand the difference between 3D voxel grids (like digital Lego blocks) and smooth vector **meshes** (made of vertices, edges, and triangles).
- **Mask-to-Mesh Conversion (Marching Cubes):** Learn how the **Marching Cubes** algorithm scans a 3D binary mask and generates a continuous triangle surface so it looks smooth and realistic.
- **Basic Mesh Operations:** Learn about mesh cleanup, such as smoothing (removing jagged staircase artifacts from pixels) and decimation (reducing triangle count so the 3D app runs fast).

---

## Step 4 — Interactive Plane Cut & Safety Check

- [ ] Add a simple UI slider or handle to place a cutting plane through the 3D liver model.
- [ ] Implement a cutting script that slices the liver mesh and volume along that plane.
- [ ] Calculate the **Remnant Liver Volume** (the percentage of liver left behind) and display a safety warning if it falls below safe clinical thresholds (e.g., 25–30%).

### 🧠 Learning Points for Step 4:
- **Git Branching & Merging:** Learn how to use feature branches (`git checkout -b feature/cutting-plane`), resolve merge conflicts, and merge your work safely back into the main branch.
- **Geometric Slicing & Boolean Operations:** Learn how software performs mathematical cuts on 3D meshes and voxel volumes.
- **Clinical Safety Logic:** Understand how engineers translate real-world medical rules (like avoiding post-operative liver failure) into simple, automated code checks.

---

## Phase 2 - Advanced Surgical Planning TODOs

- [ ] **Vessel-aware planning:** Build a patient-specific vascular graph from the portal and hepatic vessel masks, map vessels to Couinaud segments, and flag candidate cutting planes that intersect critical inflow or outflow structures. (Zeinab)
- [ ] **Functional liver remnant (FLR):** Calculate FLR volume and percentage after each simulated resection, distinguish total FLR from tumor-free/healthy FLR, and make safety thresholds configurable by liver disease or treatment status.(Bassant)
- [ ] **Uncertainty quantification:** Propagate segmentation, registration, HU/tissue-quality, and cutting-plane uncertainty into FLR and safety estimates; display confidence intervals or risk bands alongside each result.(Bassant)
- [ ] Validate vessel-aware FLR and uncertainty outputs against annotated cases and review the safety rules with clinical experts before presenting them as planning guidance.(Zeinab)

---

## 🚀 What's Next?
Once this MVP is fully working and tested, phase two should prioritize the advanced planning TODOs above: vessel-aware resection, functional liver remnant estimation, and uncertainty-aware safety reporting.
