# Couinaud mapping and territories: method and scientific principles

Relates the vascular graphs (see VASCULAR_GRAPH.md) to the eight Couinaud segments. Research use only.

```
python -m scripts.map_couinaud results/<case>
```

Needs `liver_segment_1..8.nii.gz` (Segmentation tab, "Couinaud segments") and the graphs. Portal and hepatic results are written to separate files.

| # | Step | Principle |
|---|------|-----------|
| 1 | **One label volume** from the eight masks | The segments partition the liver: a point belongs to one segment at most. A voxel claimed by two masks is left unassigned and reported, not decided by file order. |
| 2 | **Portal edges: length fraction per segment** | Couinaud's segments are defined by the portal branches: each has its own pedicle, which runs *through* it. The edge is cut into pieces of half a voxel and the *lengths* are added. Counting points would favour densely sampled parts. |
| 3 | **Outside** (more than half of the length in no segment) | The trunk and the hilum lie before the division into segments. Giving them a segment would be meaningless. |
| 4 | **Ambiguous: spans several segments** (no segment holds 80 % of the in-segment length) | A branch that feeds two segments before it divides belongs to both. A majority vote would hide that. |
| 5 | **Ambiguous: follows a border** (more than half of its length within one coarsest voxel of another segment) | A border is known to one voxel at best. If moving it by one voxel could change the answer, the answer is not a measurement. All candidate segments are listed. |
| 6 | **Hepatic edges: adjacent segments, never one segment** | Hepatic veins run *between* segments: the right vein between V/VIII and VI/VII, the middle one between IV and V/VIII, the left one between II and III/IV. They drain both sides. |
| 7 | **Distance from the vein wall** (radius + 3 mm, or one coarsest voxel if larger) | A wide vein's centreline is far from the tissue it touches, and some masks leave the lumen out. Measuring from the wall works in both cases. A segment is listed if it is adjacent along 20 % of the edge, so a touch at one end does not count. |
| 8 | **Territories by nearest branch** (a Voronoi partition) | The last branches feeding the tissue are too small for CT. With no other information, the shortest path is the best guess: vascular trees grow to keep transport paths short (Murray's minimum work). Nearest-branch territories are an established method in liver planning (Selle et al. 2002). |
| 9 | **Only vessels inside the liver take part** | The trunk outside the liver gives no branch to the tissue. |
| 10 | **`territory_ml` and `subtree_ml`** | Flow is conserved: everything beyond a branch passes through it. The volume that depends on a branch is its own territory plus those of all its descendants. |
| 11 | **Portal and hepatic partitions stay separate** | The same tissue has one supply and one drainage, and they do not coincide: supply is centred on portal branches, drainage on the veins between them. |

## Territories are GEOMETRIC APPROXIMATIONS

They are not measured perfusion. The label is stored in the JSON and the file is named `*_territories_approx.nii.gz`. They ignore:

- vessel calibre, pressure and flow, and collateral vessels;
- branches missing from the vessel mask: their tissue is given to a neighbour (`max_distance_mm` shows how far the tissue is from its vessel);
- disconnected vessel pieces, which are not in the graph (a warning says so);
- the hepatic artery;
- for segment I: its short veins drain straight into the IVC, so its drainage territory is unreliable.

## Other limits

- A segment is where a branch *runs*, not everything it feeds: a branch in V can continue into VIII. Follow its `children`.
- The Couinaud masks come from a model and carry its errors. Portal branches and masks that disagree need review.
- 80 %, 50 %, 20 % and 3 mm are engineering choices, not clinical values.
- `graph_sha256` identifies the graph the edge ids refer to. Run the command again after rebuilding a graph.

## Check on one real case (3D-IRCADb 1, expert vessels, TotalSegmentator segments)

- Portal, by length: 86 % assigned, 3 % ambiguous, 11 % outside (trunk and hilum).
- The large hepatic vein edges lie between VII and VIII, then between V, VI, VII and VIII, as expected for the right hepatic vein.
- Territories against the segment masks: 91 % of the liver is nearest to an assigned portal branch, and 81 % of that tissue lies in the same segment as its branch. Best: VIII 96 %, III 94 %. Worst: IV 58 % (one assigned branch) and I 0 % (no assigned branch, so its tissue goes to neighbours).
- Tissue up to 48 mm from the nearest portal branch and 62 mm from the nearest hepatic vein: there the territories are extrapolation.

This is agreement between two approximations on one patient, not a validation.
