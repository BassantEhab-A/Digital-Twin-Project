"""The case loaded in the application: its CT, its masks and its results folder.

Keeps case data management separate from the GUI (no Qt here).
"""
import copy
import json
import logging
from pathlib import Path

from src.core.case_identity import case_name, ct_fingerprint, resolve_case_directory
from src.core.structures import GRAPH_SOURCES, STRUCTURE_BY_KEY, STRUCTURES, mask_filename
from src.io.nifti_io import load_nifti, save_nifti

logger = logging.getLogger(__name__)


class CaseManager:
    """One case at a time, from a NIfTI file or a DICOM folder."""

    def __init__(self):
        self.clear()

    def clear(self):
        """Forget the current case."""
        self.source_type = None
        self.source_path = None
        self.ct_volume = None
        # structure key -> MedicalVolume (binary mask). Keys come from
        # src.core.structures, e.g. "liver", "liver_tumor", "liver_segment_3".
        self.masks = {}
        self.segmentation_input_path = None
        self._fingerprint = None

    def snapshot(self):
        """Frozen view of this case for a background thread.

        Loading another CT, or masks, does not change it, and masks it reads
        from disk do not reach this manager. Voxel arrays are shared, not copied.
        """
        frozen = copy.copy(self)
        frozen.masks = dict(self.masks)
        return frozen

    # ------------------------------------------------------------ loaded data
    def set_nifti_case(self, file_path, volume):
        """Store a loaded NIfTI volume as the current case."""
        self.clear()
        self.source_type = "nifti"
        self.source_path = Path(file_path)
        self.ct_volume = volume
        # TotalSegmentator can use the original NIfTI directly.
        self.segmentation_input_path = self.source_path

    def set_dicom_case(self, folder_path, volume):
        """Store a loaded DICOM series as the current case."""
        self.clear()
        self.source_type = "dicom"
        self.source_path = Path(folder_path)
        self.ct_volume = volume
        # DICOM will be converted to NIfTI only if segmentation requires it.
        self.segmentation_input_path = None

    # ------------------------------------------------------------ output paths
    @property
    def case_name(self):
        """Readable name of the current case, e.g. '3Dircadb1.1'."""
        if self.source_path is None:
            raise RuntimeError("No medical case is currently loaded.")
        return case_name(self.source_path, self.source_type)

    def get_results_directory(self):
        """Results folder verified to belong to the loaded CT (see case_identity)."""
        if self.source_path is None or self.ct_volume is None:
            raise RuntimeError("No case loaded.")
        if self._fingerprint is None:       # hashed once per loaded case
            self._fingerprint = ct_fingerprint(self.ct_volume)
        return resolve_case_directory("results", self.case_name, self._fingerprint)

    def get_mask_path(self, key):
        """Path of the mask file for one structure, e.g. results/<case>/liver_tumor.nii.gz."""
        if key not in STRUCTURE_BY_KEY:
            raise KeyError(f"Unknown structure: {key}")
        return self.get_results_directory() / mask_filename(key)

    def get_mesh_directory(self):
        """results/<case>/meshes/ - surface meshes and their validation reports."""
        mesh_dir = self.get_results_directory() / "meshes"
        mesh_dir.mkdir(parents=True, exist_ok=True)
        return mesh_dir

    # ------------------------------------------------------------ saved results
    def existing_mask_keys(self):
        """Keys of structures that already have a mask file on disk (nothing is loaded)."""
        if self.source_path is None:
            return []
        return [s.key for s in STRUCTURES if self.get_mask_path(s.key).exists()]

    def get_existing_masks(self, keys=None):
        """Load previously generated masks from disk and add them to self.masks.

        keys : structure keys to load (default: every structure that has a file).

        A mask is used only if its array shape equals the CT's; a mask from a
        geometrically different volume must never be shown over this CT.
        One unreadable file does not stop the others from loading.
        Returns the masks loaded by THIS call.
        """
        if self.ct_volume is None:
            return {}

        wanted = None if keys is None else set(keys)
        found = {}
        for structure in STRUCTURES:
            if wanted is not None and structure.key not in wanted:
                continue
            path = self.get_mask_path(structure.key)
            if not path.exists():
                continue
            try:
                mask = load_nifti(str(path))
            except Exception as error:
                logger.warning("Could not read %s: %s", path.name, error)
                continue
            if not self.ct_volume.geometry_matches(mask):
                logger.warning("%s does not match this CT geometry - skipped.", path.name)
                continue
            found[structure.key] = mask

        self.masks.update(found)          # merge: keep what is already loaded
        return found

    # Expert masks (scripts/import_ircadb_masks.py)
    def get_expert_import(self):
        """(report, hepatic root volume) of an expert import; None for what is absent."""
        folder = self.get_results_directory() / "expert_import"
        report = roots = None
        try:
            report = json.loads((folder / "import_report.json").read_text(encoding="utf-8"))
        except FileNotFoundError:
            return None, None
        except (OSError, ValueError) as error:
            logger.warning("Could not read the expert import report: %s", error)
        path = folder / "hepatic_roots.nii.gz"
        if path.exists():
            roots = load_nifti(str(path))
            if not self.ct_volume.geometry_matches(roots):
                logger.warning("hepatic_roots.nii.gz does not match this CT - skipped.")
                roots = None
        return report, roots

    # Vascular graphs (scripts/build_vascular_graphs.py)
    def get_vascular_graphs(self):
        """({"portal": graph, "hepatic": graph}, {kind: why it is missing}).

        A graph older than its vessel mask describes another segmentation and
        is treated as missing.
        """
        from src.vascular_module import load_graph

        folder = self.get_results_directory()
        graphs, missing = {}, {}
        for kind, keys in GRAPH_SOURCES.items():
            path = folder / "vascular" / f"{kind}_graph.json"
            mask = next((p for k in keys if (p := self.get_mask_path(k)).exists()), None)
            if not path.exists():
                missing[kind] = (f"No {kind} graph (run scripts.build_vascular_graphs)."
                                 if mask else f"No {kind} vein mask, so no graph.")
            elif mask is not None and mask.stat().st_mtime > path.stat().st_mtime:
                missing[kind] = (f"The {kind} graph is older than its vessel mask "
                                 "(run scripts.build_vascular_graphs again).")
            else:
                try:
                    graphs[kind] = load_graph(path)
                except (OSError, ValueError, KeyError, TypeError) as error:
                    missing[kind] = f"The {kind} graph could not be read ({error})."
        return graphs, missing

    def get_segment_map(self):
        """Couinaud masks as one SegmentMap (memory first, then disk); None without any."""
        from src.vascular_module import SEGMENTS, SegmentMap

        masks = {}
        for number in SEGMENTS:
            key = f"liver_segment_{number}"
            mask = self.masks.get(key)
            if mask is None and self.get_mask_path(key).exists():
                mask = load_nifti(str(self.get_mask_path(key)))
            if mask is not None and self.ct_volume.geometry_matches(mask):
                masks[number] = mask
        return SegmentMap.from_masks(masks) if masks else None

    # ------------------------------------------------------------ segmentation input
    def prepare_segmentation_input(self):
        """NIfTI file for TotalSegmentator: the original one, or a converted DICOM series."""
        if self.ct_volume is None:
            raise RuntimeError("No medical volume is currently loaded.")

        if self.source_type == "nifti":
            return self.segmentation_input_path

        if self.source_type == "dicom":
            # The folder is verified to belong to this CT, so an existing
            # conversion in it can only come from this same scan.
            nifti_path = self.get_results_directory() / f"input_{self.case_name}.nii.gz"

            # Avoid converting the same DICOM volume every time the user
            # requests segmentation.
            if not nifti_path.exists():
                save_nifti(self.ct_volume, str(nifti_path))

            self.segmentation_input_path = nifti_path
            return nifti_path

        raise RuntimeError("The current medical-image source type is unsupported.")
