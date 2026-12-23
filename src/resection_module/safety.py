"""Safety rules: every threshold and level the app judges a resection by.

Future liver remnant (FLR): assess_remnant().

Commonly cited minimum FLR, as % of functional (tumour-free) liver volume:
    normal parenchyma                         >= 20-25 %
    after chemotherapy / steatosis            >= 30 %
    cirrhosis                                 >= 40 %

Research prototype - not for clinical decisions.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

DISCLAIMER = "Research prototype - not for clinical decisions."

# Levels of the cut assessment: same colours in the tab and in the 3D view.
LEVEL_COLORS = {"EXPECTED": "#2e7d32", "WARNING": "#b26a00", "UNKNOWN": "#546e7a",
                "CRITICAL": "#c62828"}

LIVER_CONDITIONS = {
    "normal": ("Normal liver", 25.0),
    "chemo_steatosis": ("Post-chemotherapy / steatosis", 30.0),
    "cirrhosis": ("Cirrhosis", 40.0),
}

BORDERLINE_MARGIN = 5.0     # percentage points above the threshold


@dataclass(frozen=True)
class SafetyAssessment:
    level: str               # "safe" | "volume_only" | "borderline" | "unsafe"
    remnant_percent: float
    threshold_percent: float
    message: str
    vascular_level: str | None = None      # None = vessels not assessed

    @property
    def color(self) -> str:
        if self.vascular_level == "CRITICAL":
            return "#c62828"
        return {"safe": "#2e7d32", "volume_only": "#546e7a", "borderline": "#b26a00",
                "unsafe": "#c62828"}[self.level]


def assess_remnant(remnant_fraction: float, threshold_percent: float,
                   vascular_level: str | None = None) -> SafetyAssessment:
    """vascular_level: level of the cut assessment, None if there is none."""
    pct = 100.0 * remnant_fraction
    if pct < threshold_percent:
        level, text = "unsafe", f"UNSAFE - remnant {pct:.1f}% is below the {threshold_percent:g}% minimum"
    elif pct < threshold_percent + BORDERLINE_MARGIN:
        level, text = "borderline", f"BORDERLINE - remnant {pct:.1f}% is within {BORDERLINE_MARGIN:g}% of the {threshold_percent:g}% minimum"
    elif vascular_level == "EXPECTED":
        level, text = "safe", f"SAFE - remnant {pct:.1f}% is above the {threshold_percent:g}% minimum"
    else:
        level, text = "volume_only", (f"VOLUME ONLY - remnant {pct:.1f}% is above the "
                                      f"{threshold_percent:g}% minimum")
    if vascular_level != "EXPECTED":
        text += f". Vessels: {vascular_level or 'not assessed'}"
    return SafetyAssessment(level, pct, threshold_percent, text, vascular_level)


# ---------------------------------------------------------------- vessels
NOTICE = "not clinical limits"


@dataclass(frozen=True)
class CutThresholds:
    # Remnant tissue losing inflow (or outflow), % of the functional remnant.
    # Below `warning` it is within the error of nearest-branch territories.
    warning_affected_percent: float = 1.0
    critical_affected_percent: float = 10.0

    # A vessel is the trunk if at least this share of the liver depends on it.
    trunk_share_percent: float = 80.0
    # A vessel at least this wide is a major branch.
    major_diameter_mm: float = 5.0
    # False: a major branch cut is judged by the remnant tissue it affects.
    # True: it is CRITICAL even if only removed tissue depends on it (so every
    # hemihepatectomy is). A cut trunk or a removed root is CRITICAL either way.
    major_cut_always_critical: bool = False

    # Cut surface nearer than this to the wall of a major vessel that is kept.
    close_to_major_mm: float = 5.0

    # The graph is not trusted within this distance of a gap or an opened loop.
    incomplete_near_mm: float = 10.0
    # Smaller disconnected pieces are treated as segmentation noise.
    ignored_piece_ml: float = 0.05
    # Tissue farther than this from every vessel has no known supply / drainage.
    max_vessel_distance_mm: float = 30.0
    # More than this of the remnant along the cut without a known vessel = UNKNOWN.
    unknown_far_percent: float = 10.0

    not_reviewed: tuple = ("trunk_share_percent", "ignored_piece_ml")

    def to_dict(self) -> dict:
        return dict(notice=NOTICE, **{**asdict(self), "not_reviewed": list(self.not_reviewed)})


DEFAULT_THRESHOLDS = CutThresholds()
