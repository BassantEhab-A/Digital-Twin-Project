# Vascular graphs: method and scientific principles

`src/vascular_module` turns a vessel mask into a rooted tree. Research use only; review every graph visually.

```
python -m scripts.build_vascular_graphs results/<case>
```

| # | Step | Principle |
|---|------|-----------|
| 1 | **Separate portal and hepatic graphs** (two objects, two files, `P_` / `H_` ids) | The portal vein brings blood in, the hepatic veins take it out. They meet only in the sinusoids (about 10 µm), far below CT resolution, so any contact between the two masks is a partial-volume artefact. |
| 2 | **Connected pieces, 26-neighbourhood** | Voxels sharing a face, edge or corner are one vessel. Each piece is processed alone, so interpolation can never fuse two pieces. |
| 3 | **Isotropic resampling** of the signed distance to the wall (finest CT spacing) | Thinning works voxel by voxel: on 0.7 × 0.7 × 1.6 mm voxels "one layer" is a different distance in each direction and the centreline is pulled off axis. Interpolating the distance (shape-based interpolation, Raya & Udupa 1990) moves the wall smoothly between slices; interpolating 0/1 gives staircases. |
| 4 | **Skeleton** (3D thinning, Lee et al. 1994) | The medial axis is the set of centres of the largest inscribed spheres. Thinning removes only *simple* points, whose removal does not change the topology: branches and connections survive. Internal cavities are filled first, since a vessel is solid. |
| 5 | **Tips extended** | Thinning also shortens free ends, by up to a radius. Each end continues straight to the centre of the last inscribed sphere. |
| 6 | **Loops opened** (maximum spanning tree) | Veins of one system branch as a tree; a loop on CT nearly always means that two neighbouring vessels touch. A spanning tree has no loop, and the *maximum* one drops the thinnest link of each loop, the likeliest false contact. Each cut is listed in `loops_broken`. |
| 7 | **Portal root** | All portal blood passes through one trunk (conservation of flow). Each link of a tree splits it in two; the trunk is the link with the most (inside − outside liver) skeleton on the side it feeds. The root is then moved up to 20 mm upstream, or to the confluence. Splenic and mesenteric veins flow *towards* the root, so they are not branches: listed in `excluded_upstream`. |
| 8 | **Hepatic roots** (several) | The right, middle and left hepatic veins open separately into the IVC. A root is a patch of vein within 3 mm of the IVC whose area equals a circle of at least 3 mm. Area, not thickness: the veins are flattened there. If one piece has two roots, the thinnest link between them is cut (`root_separations`): blood takes one exit. |
| 9 | **Spurs pruned** | A skeleton branch starts on the parent's *axis*. A bump on the wall of a 14 mm trunk therefore gives a 7 mm branch. The test is how far the branch sticks out of the parent's *wall*: length + own radius − parent radius. Less than two of the coarsest voxels cannot be told from noise (sampling limit). Shortest first, one at a time. |
| 10 | **Nodes and edges** | Degree in the tree: 1 = endpoint, 3 or more = bifurcation. Bifurcations closer than one coarsest voxel are one junction. |
| 11 | **Length** | A chain of voxels zigzags and overestimates an oblique length by up to about 10 %. The path is smoothed (Gaussian, 2 voxels, ends fixed) before it is measured. |
| 12 | **Diameter** d = 2√(A/π) | A is the cross-section perpendicular to the centreline. Flow depends on the lumen area; the inscribed sphere gives the smallest width only and is biased low when the skeleton is off centre. |
| 13 | **Where the diameter is measured** | Inside a junction the section is the parent's; at a tip it shrinks because the mask ends. Both are left out. A segment with nothing left has `diameter_reliable: false`. |
| 14 | **LPS mm** | x_LPS = origin + direction · (spacing × index): the same patient coordinates as the CT and the meshes, for oblique scans too. |
| 15 | **Disconnected pieces** | A gap may be a stenosis, a thrombus, partial volume or a segmentation error, and the mask cannot tell which. Pieces that reach no root are listed with volume and gap, never joined. |

## Accuracy on synthetic Y trees (diameters 10, 7 and 6 mm; straight and oblique grids)

| Voxels (mm) | Length error | Mean diameter error | Minimum diameter error |
|---|---|---|---|
| 0.8 × 0.8 × 0.8 | ≤ 1.5 mm | ≤ 0.15 mm | ≤ 0.2 mm |
| 0.7 × 0.7 × 1.6 | ≤ 1.5 mm | ≤ 0.15 mm | ≤ 0.45 mm |
| 0.6 × 0.6 × 3.0 | ≤ 1.2 mm | ≤ 0.5 mm | ≤ 0.85 mm |

## Limits

- The 3 mm, 20 mm and two-voxel thresholds are engineering choices, not clinical values.
- Opening a loop at its thinnest link is a plausible choice, not proof of the true anatomy. Many loops = touching vessels: review.
- A missing liver mask (portal) or IVC / root labels (hepatic) stops the automatic root; it is never guessed. Give a manual root instead.
- A manual portal root given without a liver mask keeps the upstream vessels as branches (a warning says so).
