"""Future-liver-remnant (FLR) safety check.

Commonly cited minimum FLR, as % of functional (tumour-free) liver volume:
    normal parenchyma                         >= 20-25 %
    after chemotherapy / steatosis            >= 30 %
    cirrhosis                                 >= 40 %
The defaults below take the conservative end. They are editable in the UI.
Research prototype - not for clinical decisions.
"""
from __future__ import annotations

from dataclasses import dataclass

LIVER_CONDITIONS = {
    "normal": ("Normal liver", 25.0),
    "chemo_steatosis": ("Post-chemotherapy / steatosis", 30.0),
    "cirrhosis": ("Cirrhosis", 40.0),
}

BORDERLINE_MARGIN = 5.0     # percentage points above the threshold


@dataclass(frozen=True)
class SafetyAssessment:
    level: str               # "safe" | "borderline" | "unsafe"
    remnant_percent: float
    threshold_percent: float
    message: str

    @property
    def color(self) -> str:
        return {"safe": "#2e7d32", "borderline": "#b26a00", "unsafe": "#c62828"}[self.level]


def assess_remnant(remnant_fraction: float, threshold_percent: float) -> SafetyAssessment:
    pct = 100.0 * remnant_fraction
    if pct < threshold_percent:
        level, text = "unsafe", f"UNSAFE - remnant {pct:.1f}% is below the {threshold_percent:g}% minimum"
    elif pct < threshold_percent + BORDERLINE_MARGIN:
        level, text = "borderline", f"BORDERLINE - remnant {pct:.1f}% is within {BORDERLINE_MARGIN:g}% of the {threshold_percent:g}% minimum"
    else:
        level, text = "safe", f"SAFE - remnant {pct:.1f}% is above the {threshold_percent:g}% minimum"
    return SafetyAssessment(level, pct, threshold_percent, text)
