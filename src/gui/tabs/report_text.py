"""What the Resection tab says about a contour, a cut, its vessels and its validation.

Reports in, rich text (HTML) out: no widgets here.
"""
from __future__ import annotations

from html import escape

from src.resection_module import DISCLAIMER, LEVEL_COLORS, LEVEL_RANK

MAX_CROSSED_SHOWN = 6         # crossed vessels listed in the tab; the report has all


def crossed_vessel_priority(row: dict):
    """Sort key of one crossed vessel: the smallest keys are listed first.

    A cut can cross 20 vessels and only MAX_CROSSED_SHOWN are listed. `row` is one
    entry of CutAssessment.crossed. The flags above the list do not depend on it.
    """
    # Most severe level first; then the most remnant tissue affected, then the widest.
    return (-LEVEL_RANK[row["level"]], -row["remnant_affected_ml"], -row["mean_diameter_mm"])


def contour(report) -> str:
    """Report of validate_contour()."""
    v = report.values
    lines = [f"<b>Contour {'valid' if report.passed else 'NOT valid'}</b>: "
             f"{v.get('points', 0)} points, {v.get('perimeter_mm', 0):.0f} mm, "
             f"{v.get('enclosed_area_mm2', 0):.0f} mm&sup2;"]
    lines += [f"<span style='color:#c62828'>&#10007; {m}</span>" for m in report.messages]
    return "<br>".join(lines)


def assessment(assessment) -> str:
    """CutAssessment: every flag, the first vessels cut, and what the remnant keeps."""
    rows = [f"&#9873; {escape(text)}" for text in assessment.reasons] or ["No flag."]
    rows += _crossed_rows(assessment.crossed)
    v = assessment.volumes
    both = v["remnant_keeping_both_ml"]
    rows.append("Remnant keeping inflow and outflow: " + (
        "<b>UNKNOWN</b>" if both is None else
        f"<b>{both:.0f} mL ({v['remnant_keeping_both_percent']:.1f} %)</b>")
        + f"; whole remnant (FLR) {v['remnant_ml']:.0f} mL ({v['remnant_percent']:.1f} %)")
    rows += [f"<i>{escape(note)}</i>" for note in assessment.notes]
    rows.append("<span style='color:#777'>Nearest-branch approximation, not measured "
                f"perfusion. {assessment.thresholds['notice']}. {DISCLAIMER}</span>")
    return "<br>".join(rows)


def _crossed_rows(crossed) -> list:
    """The first vessels by crossed_vessel_priority, and how many are not listed."""
    first_cuts = [c for c in crossed if not c["already_cut_off"]]
    if not first_cuts:
        return []
    shown = sorted(first_cuts, key=crossed_vessel_priority)[:MAX_CROSSED_SHOWN]
    rows = [f"<b>Vessels cut: {len(first_cuts)}</b>"]
    for c in shown:
        x, y, z = c["position_lps"]
        line = (f"<b style='color:{LEVEL_COLORS[c['level']]}'>{c['tree']} {c['edge']}</b> "
                f"({c['role']}, {c['mean_diameter_mm']:.1f} mm"
                f"{'' if c['diameter_reliable'] else ' ?'}) at LPS {x:.0f}, {y:.0f}, "
                f"{z:.0f}: {c['remnant_affected_ml']:.1f} mL of remnant")
        segments = c["remnant_affected_by_segment_ml"]
        if segments:
            line += " (" + ", ".join(f"{s} {ml:.1f}" for s, ml in segments.items()) + ")"
        rows.append(line)
    if len(first_cuts) > len(shown):
        rows.append(f"... and {len(first_cuts) - len(shown)} more, all in the saved report.")
    return rows


VESSEL_NAMES = {"liver_vessels": "Hepatic vessels",
                 "portal_vein_and_splenic_vein": "Portal / splenic vein",
                 "inferior_vena_cava": "Inferior vena cava",
                 "portal_vein": "Portal vein (expert)",
                 "hepatic_vein": "Hepatic veins (expert)"}


def vessel_analysis(analysis) -> str:
    """Result of analyze_vessels() with the flow status of select_vessels()."""
    rows = []
    vessels = analysis.get("vessels", {})
    if not vessels:
        rows.append("<i>No vessel segmentation loaded - run the 'Vessels' segmentation "
                    "to analyse transected vessels.</i>")
    for key, v in vessels.items():
        line = (f"<b>{VESSEL_NAMES.get(key, key)}</b>: {v['removed_ml']:.2f} of "
                f"{v['in_liver_ml']:.1f} mL (in liver) removed")
        if v["n_transections"]:
            line += (f"; <b>{v['n_transections']}</b> transected, largest &asymp; "
                     f"{v['largest_transection_mm']:.1f} mm")
        rooted = "roots_total" in v
        if rooted:
            line += f"; {v['roots_remaining']} of {v['roots_total']} IVC junctions kept"
        if v["newly_disconnected_ml"] >= 0.05:
            where = "no longer drains to the IVC" if rooted else "cut off from the main vessel tree"
            line += (f"; <span style='color:#c62828'>{v['newly_disconnected_ml']:.2f} mL "
                     f"{where}</span>")
        rows.append(line)
    for key, name in (("portal_inflow", "Portal inflow"), ("hepatic_outflow", "Hepatic outflow")):
        flow = analysis.get(key, {})
        if vessels and flow.get("status") == "UNKNOWN":
            rows.append(f"<b>{name}: <span style='color:#ef6c00'>UNKNOWN</span></b> - "
                        f"{flow['reason']}")
    t = analysis.get("tumor")
    if t:
        colour = "#2e7d32" if t["fully_removed"] else "#c62828"
        text = ("fully removed" if t["fully_removed"]
                else f"{t['remaining_ml']:.1f} mL remains in the remnant")
        margin = "" if t["min_margin_mm"] is None else \
            f"; closest margin &asymp; {t['min_margin_mm']:.1f} mm"
        rows.append(f"<b>Tumour</b>: {t['removed_percent']:.0f}% removed, "
                    f"<span style='color:{colour}'>{text}</span>{margin}")
    rows.append("<span style='color:#888'>Voxel-based estimates: calibre = equivalent "
                "diameter perpendicular to the vessel axis; margin = smallest gap between "
                "removed tumour and remnant.</span>")
    return "<br>".join(rows)


CHECK_NAMES = {
    "masks_partition_original_exactly": "removed + remnant masks = original liver mask",
    "removes_tissue": "removes tissue", "keeps_tissue": "keeps tissue",
    "tool_closed": "removal region closed",
    "rasterization_matches_cut": "rasterised region matches the cut",
    "removed_mesh_closed": "resected mesh closed", "remnant_mesh_closed": "remnant mesh closed",
    "removed_mesh_outward": "resected mesh outward", "remnant_mesh_outward": "remnant mesh outward",
    "removed_mesh_matches_mask": "resected mesh matches its mask",
    "remnant_mesh_matches_mask": "remnant mesh matches its mask",
    "removed_components_consistent": "resected components consistent",
    "remnant_components_consistent": "remnant components consistent",
    "mesh_volume_conserved": "mesh volume conserved",
    "contour_on_cut_surface": "cut passes through the contour",
    "cut_surface_exists": "cut enters the liver",
    "cut_surface_manifold": "cutting surface manifold",
    "cut_boundary_on_liver": "cut edge on the liver surface",
}


def validation(report) -> str:
    """Validation report of a cut: every check, components and volumes."""
    v = report.values
    rows = [f"<b>{'Validated' if report.passed else 'Validation FAILED'}</b> "
            f"<span style='color:#666'>(meshes: {v.get('mesh_source', '-')})</span>"]
    for key, ok in report.checks.items():
        mark = "<span style='color:#2e7d32'>&#10003;</span>" if ok else \
               "<span style='color:#c62828'>&#10007;</span>"
        rows.append(f"{mark} {CHECK_NAMES.get(key, key)}")

    def comps(part):
        sig = v.get(f"{part}_voxel_components_significant", 0)
        frag = v.get(f"{part}_aliasing_fragments_ml", 0.0)
        return f"{sig} piece(s)" + (f" + {frag:.2f} mL fragments" if frag else "")
    rows.append(
        f"<span style='color:#444'>Components: resected {comps('removed')}, remnant "
        f"{comps('remnant')}.<br>Mesh volume: parts {v.get('parts_mesh_ml', 0) / 1:.1f} vs liver "
        f"{v.get('liver_mesh_ml', 0):.1f} mL ({100 * v.get('mesh_conservation_rel', 0):+.2f} %). "
        f"Dice mesh/mask: {v.get('removed_mesh_vs_mask_dice', 0):.3f} / "
        f"{v.get('remnant_mesh_vs_mask_dice', 0):.3f}.</span>")
    rows += [f"<span style='color:#b26a00'>&#9888; {w}</span>" for w in report.warnings]
    return "<br>".join(rows)
