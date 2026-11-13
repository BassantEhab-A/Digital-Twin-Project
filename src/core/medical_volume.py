import numpy as np


class MedicalVolume:         # telling python a new datatype called Medical volume
    """A 3D medical image.

      * voxel_data : numpy array indexed (Z, Y, X)   [SimpleITK array order]
      * spacing    : tuple in (X, Y, Z) order        [SimpleITK GetSpacing order]
      * origin     : (X, Y, Z)
      * direction  : flattened 3x3 matrix

    Use `spacing_xyz` / `spacing_zyx` instead of indexing `spacing` by hand.
    `voxel_to_patient` / `patient_to_voxel` are the only places that turn an
    index into millimetres, so the direction matrix is never forgotten.
    """
    def __init__(self, voxel_data, spacing, origin, direction, metadata=None):         #metadata = None, so that we can store any additional information about the volume, such as patient information, scan parameters, etc.

        self.voxel_data = voxel_data
        self.spacing = spacing
        self.origin = origin
        self.direction = direction
        self.metadata = metadata
        self.segmentations={}   # Empty dictionaries mean: # we reserve places for fututre results
        self.features={}  #Empty dictionaries mean:"We don't have results yet, but modules can add them later."

    @property
    def spacing_xyz(self):
        return self.spacing

    @property
    def spacing_zyx(self):
        """Spacing in the same order as voxel_data axes."""
        return self.spacing[::-1]

    @property
    def direction_matrix(self):
        """The flattened 3x3 direction as an (3, 3) array, rows = patient axes."""
        return np.asarray(self.direction, dtype=float).reshape(3, 3)

    def voxel_to_patient(self, index):
        """Voxel index (i, j, k) in (X, Y, Z) order -> patient (x, y, z) mm.

        Same convention as SimpleITK's TransformIndexToPhysicalPoint, so an
        integer index is the corner of that voxel and (i + 0.5, j + 0.5,
        k + 0.5) is its centre. Accepts one index or a stack, shape (..., 3).
        """
        index = np.asarray(index, dtype=float)
        scaled = index * np.asarray(self.spacing, dtype=float)
        return np.asarray(self.origin, dtype=float) + scaled @ self.direction_matrix.T

    def patient_to_voxel(self, point):
        """Patient (x, y, z) mm -> fractional voxel index (i, j, k).

        Exact inverse of `voxel_to_patient`: with an orthonormal direction
        matrix D, index = (D . (p - origin)) / spacing.
        """
        point = np.asarray(point, dtype=float)
        offset = (point - np.asarray(self.origin, dtype=float)) @ self.direction_matrix
        return offset / np.asarray(self.spacing, dtype=float)


# A mask only describes the same anatomy as the CT when it lives on the CT's
# grid. Shape alone is not enough: an identical array with a different
# spacing, origin or direction maps to a completely different body region.
_GEOMETRY_TOLERANCE_MM = 1e-3


def geometry_mismatch(reference, other, name="mask"):
    """Why `other` is not on `reference`'s grid; '' when the grids agree."""
    if reference.voxel_data.shape != other.voxel_data.shape:
        return (f"{name} array shape {other.voxel_data.shape} does not match "
                f"the reference {reference.voxel_data.shape}")

    problems = []
    for attribute in ("spacing", "origin"):
        expected = np.asarray(getattr(reference, attribute), dtype=float)
        found = np.asarray(getattr(other, attribute), dtype=float)
        if not np.allclose(found, expected, atol=_GEOMETRY_TOLERANCE_MM):
            problems.append(f"{attribute} {tuple(found)} != {tuple(expected)}")

    if not np.allclose(np.asarray(other.direction, dtype=float),
                       np.asarray(reference.direction, dtype=float), atol=1e-4):
        problems.append("direction matrix differs")

    if not problems:
        return ""
    return f"{name} is not aligned to the reference geometry: " + ", ".join(problems)


def same_geometry(first, second):
    """True when two volumes describe the identical physical grid."""
    return not geometry_mismatch(first, second)
