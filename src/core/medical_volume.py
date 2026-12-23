"""The one image type used everywhere: CT volumes and masks."""
import numpy as np


class MedicalVolume:
    """A 3D medical image.
      * voxel_data : numpy array indexed (Z, Y, X)   [SimpleITK array order]
      * spacing    : tuple in (X, Y, Z) order        [SimpleITK GetSpacing order]
      * origin     : (X, Y, Z)
      * direction  : flattened 3x3 matrix

    Use `spacing_xyz` / `spacing_zyx` instead of indexing `spacing` by hand.
    """
    def __init__(self, voxel_data, spacing, origin, direction, metadata=None):
        self.voxel_data = voxel_data
        self.spacing = spacing
        self.origin = origin
        self.direction = direction
        self.metadata = metadata          # DICOM tags (dict), None for NIfTI

    @property
    def spacing_xyz(self):
        return self.spacing

    @property
    def spacing_zyx(self):
        """Spacing in the same order as voxel_data axes."""
        return self.spacing[::-1]

    def geometry_matches(self, other, tolerance=1e-5):
        """Return whether another volume occupies the same voxel geometry."""
        # Note: np.allclose adds a relative tolerance (1e-5 x value), so this test is not
        # the same as geometry_differences() in src.core.geometry (absolute limits).
        if other is None or self.voxel_data.shape != other.voxel_data.shape:
            return False
        return (
            np.allclose(self.spacing, other.spacing, atol=tolerance)
            and np.allclose(self.origin, other.origin, atol=tolerance)
            and np.allclose(self.direction, other.direction, atol=tolerance)
        )
