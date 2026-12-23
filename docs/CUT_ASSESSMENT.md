# Cut assessment: method and scientific principles

`assess_cut(context, cut)` in `src/resection_module/cut_assessment.py` tells which vessels a cut crosses and what the remnant loses. Research use only.

It needs the vascular graphs (VASCULAR_GRAPH.md). Couinaud masks are optional (COUINAUD_MAPPING.md). In the app it runs when a plane stops moving (preview) and when any cut is validated; the result is saved in `resection_report.json` under `cut_assessment`, with the research-only disclaimer.

## In the interface

- **Resection tab**, box "Cut assessment (vessels)": level, every flag, then the first vessels cut. All of them are in the report.
- **3D view**, in the colour of the level: tubes are branches left in the remnant but cut off from their root (`branches_cut_off_in_remnant` in the report), or major vessels close to the cut (`close_major_vessels`); balls are the places where a vessel is cut. They are drawn in front of the liver, so depth is not visible. The colour is the level of that cut alone; the overall level can be higher.
- The check runs in a background thread. When the cut changes, its flags disappear at once and only the newest cut is checked. "Save" waits for the check; if the cut changes first, nothing is saved and the tab says so.

| # | Step | Principle |
|---|------|-----------|
| 1 | **One function for all methods** | Any resection is a set of removed points. A plane answers "is this point removed?" by its side, a validated cut by its voxel mask. All the rest is shared, so methods cannot disagree. |
| 2 | **Fast plane check** | The nearest vessel of each liver voxel does not depend on the cut. It is computed once; each plane is then a look-up. |
| 3 | **Crossed edges** | A vessel is cut where its centreline passes from kept to removed tissue. The first such point from the root is reported, with tree, branch, diameter, position and segments. |
| 4 | **Path to the root** | Blood needs an unbroken path: from the portal root to the tissue, and from the tissue to a hepatic root at the IVC. Everything beyond the first cut is lost, even where the vessel re-enters the remnant. Collaterals are not assumed. |
| 5 | **Affected remnant tissue** | Tissue follows its nearest vessel point. If that point is removed or cut off, the tissue loses inflow (portal) or outflow (hepatic). GEOMETRIC APPROXIMATION, not measured perfusion. |
| 6 | **No double counting** | Volume is charged to the first cut upstream. Later cuts of the same path are marked `already_cut_off`, so the rows add up to the total. |
| 7 | **Inflow and outflow separately, then both** | Working liver tissue needs both. Without inflow it becomes ischaemic; without outflow it becomes congested. `remnant_keeping_both_ml` is the overlap, on the same tumour-free volume as the FLR. |
| 8 | **Close to a major vessel** | The distance is measured from the vessel *wall* to the nearest removed tissue: the cut can injure the wall without crossing the centreline. |
| 9 | **UNKNOWN near the cut** | Near a gap, an opened loop or tissue far from every vessel, the path to the root is an assumption. Far from the cut these do not change the answer. |

## Levels

| Level | Meaning |
|---|---|
| EXPECTED | Only the removed part is affected (below the warning limit) |
| WARNING | Small remnant territory affected, or cut close to a major vessel that stays |
| UNKNOWN | Graph missing, or incomplete near the cut |
| CRITICAL | Trunk cut, root removed, or large remnant territory affected (also through a major branch) |

Overall level: CRITICAL > UNKNOWN > WARNING > EXPECTED. A known danger is not hidden by missing data, and missing data is never shown as a mild result. All reasons are listed whatever the level.

**"SAFE" is never based on volume alone.** The FLR label says SAFE only if the level is EXPECTED; otherwise it says VOLUME ONLY and gives the level of the vessels.

## Thresholds: UNVALIDATED ENGINEERING DEFAULTS

All in `CutThresholds` in `src/resection_module/safety.py`. The values used are written in every report, and `not_reviewed` names those the project owner has not looked at. The others were agreed on 22 Dec. 2026 for this prototype; that does not validate them.

| Name | Default | Reason for the default |
|---|---|---|
| `warning_affected_percent` | 1 % of the remnant | Error of nearest-branch borders |
| `critical_affected_percent` | 10 % of the remnant | Engineering choice |
| `trunk_share_percent` | 80 % of the liver depends on it | Above the usual share of the right lobe, so one lobar branch is not a trunk |
| `major_diameter_mm` | 5 mm | Engineering choice |
| `major_cut_always_critical` | false | A major branch cut is judged by the remnant tissue it affects; otherwise every hemihepatectomy would be CRITICAL |
| `close_to_major_mm` | 5 mm | Engineering choice |
| `incomplete_near_mm` | 10 mm | Engineering choice |
| `ignored_piece_ml` | 0.05 mL | Segmentation noise |
| `max_vessel_distance_mm` | 30 mm | Beyond it the territory is extrapolation |
| `unknown_far_percent` | 10 % along the cut | Engineering choice |

## Example (3D-IRCADb 1, expert vessels)

| Cut | FLR | Keeps both | Level |
|---|---|---|---|
| Small tip, right or inferior | 97-98 % | 97-98 % | EXPECTED |
| Tip, left | 98 % | 98 % | UNKNOWN (few veins along the cut) |
| Segments II + III | 84 % | 75 % | CRITICAL |
| Segment VI | 89 % | 62 % | CRITICAL |
| Segments V-VIII | 30 % | 15 % | CRITICAL |

These cuts follow model-made segment borders and were not planned by a surgeon. One case, no ground truth: this shows behaviour, not accuracy.

## Limits

- The tissue next to a cut is often nearest to a vessel just beyond it, so some loss is reported for almost any cut.
- The hepatic artery, collaterals, vessel repair and regeneration are ignored.
- Segment I drains partly straight into the IVC: its outflow result is unreliable.
- A graph older than its vessel mask is treated as missing: rebuild it.
