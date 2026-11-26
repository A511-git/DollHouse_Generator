# Research: How Professionals Solve Multi-Scan Indoor Registration & Double-Wall Elimination

## Executive Summary
When merging 10+ indoor panoramas + depth maps (e.g., ARKit poses + equirectangular depth), a **~20 cm shift** produces **double-layered walls** ("ghost walls"). Professionals **do not** fix 20 cm shifts with non-rigid point-by-point snapping—instead, they fix the **camera poses** first (so the two walls land on top of each other rigidly), and only then **fuse** or **regularize** the surfaces.

---

## 1. The 5 Pro Approaches (From Most Practical to Cutting-Edge)

### Approach A: Multiway Registration + Pose Graph Optimization (Open3D Standard)
* **Primary Sources:** [Open3D Multiway Registration](https://www.open3d.org/docs/latest/tutorial/pipelines/multiway_registration.html), [Open3D Global Registration](https://www.open3d.org/docs/latest/tutorial/pipelines/global_registration.html), Choi et al. (2015) *Robust Reconstruction of Indoor Scenes*.
* **How it works:**
  1. **Coarse Alignment (when drift > 15 cm):**
     - **Option 1 (Geometric):** Extract **FPFH** (Fast Point Feature Histograms — 33D local shape descriptors) and run **RANSAC** (`registration_ransac_based_on_feature_matching`) or **Fast Global Registration** (`registration_fgr_based_on_feature_matching`).
     - **Option 2 (Visual 2D-to-3D — best for flat indoor walls):** Extract **SuperPoint** keypoints + **LightGlue** matches on the RGB panoramas (or cubemap faces), lift matched pixels to 3D using the depth maps, and solve rigid pose via RANSAC / Umeyama / OpenGV.
  2. **Fine Local Alignment:** Run **Point-to-Plane ICP** or **Colored ICP** (`TransformationEstimationForColoredICP`, Park et al. 2017) which jointly minimizes geometric plane distance + photometric color gradient along the surface.
  3. **Global Pose Graph Optimization (Eliminates Loop Drift):**
     - Build a `PoseGraph` where **nodes** = all 10 stations, **odometry edges** = sequential neighbors ($i \to i+1$), and **loop-closure edges** = non-sequential overlapping stations ($i \to j$, e.g., rooms sharing a hallway).
     - Compute an **information matrix** (`get_information_matrix_from_point_clouds`) encoding how confident each pairwise alignment is.
     - Run `global_optimization` (Levenberg-Marquardt + robust line-process edge pruning) so all 10 poses adjust **simultaneously** rather than drifting along a greedy chain.

---

### Approach B: GICP / VGICP (`small_gicp` / `fast_gicp` / `KISS-ICP`)
* **Primary Sources:** [koide3/small_gicp](https://github.com/koide3/small_gicp), [SMRT-AIST/fast_gicp](https://github.com/SMRT-AIST/fast_gicp), [PRBonn/kiss-icp](https://github.com/PRBonn/kiss-icp).
* **How it works:**
  - **GICP (Generalized ICP):** Instead of treating points as dots or planes, GICP models each point's local neighborhood as a **3D Gaussian ellipsoid** (mean + $3 \times 3$ covariance matrix) and minimizes distribution-to-distribution distance. This handles noisy depth maps and varying point densities much better than standard ICP.
  - **VGICP (Voxelized GICP):** Aggregates Gaussians into voxels so nearest-neighbor lookups are $O(1)$ hash lookups.
  - **`small_gicp`** (`pip install small-gicp`): Modern header-only C++ with Python bindings, OpenMP/TBB multi-threading, and ~2x faster than `fast_gicp`.
  - **`KISS-ICP`** (`pip install kiss-icp`): Uses adaptive voxelization + robust kernel thresholding for scan-to-model registration with minimal tuning.

---

### Approach C: Certifiable Global Registration (`TEASER++`)
* **Primary Sources:** [MIT-SPARK/TEASER-plusplus](https://github.com/MIT-SPARK/TEASER-plusplus), Yang et al. (2020).
* **How it works:**
  - When initial poses have large errors or >90% bad feature matches (common in repetitive indoor hallways), RANSAC can fail or take too long.
  - **TEASER++** decouples scale, rotation, and translation using **Truncated Least Squares (TLS)** and **Maximum Clique** graph pruning to find the mathematically certifiable best rigid transform even with >95% outlier correspondences.

---

### Approach D: Volumetric Fusion / TSDF Voxel Hashing (How Double Walls Are Physically Merged)
* **Primary Sources:** [Open3D ScalableTSDFVolume](https://www.open3d.org/docs/latest/tutorial/pipelines/rgbd_integration.html), [Open3D VoxelBlockGrid](https://www.open3d.org/docs/latest/tutorial/t_reconstruction_system/index.html), Curless & Levoy (1996), Nießner et al. (2013) *VoxelHashing*.
* **How it works:**
  - Instead of dumping raw points from 10 scans into one list and trying to "snap" them later, **Volumetric TSDF (Truncated Signed Distance Function)** stores a 3D voxel grid of signed distances to the nearest surface:
    - Each scan casts rays from its camera center: voxels in front of the wall get positive distance (free space), voxels behind get negative distance, and the surface sits at `distance = 0`.
    - Multiple scans **average** their signed distances in the same voxels (`sdf_trunc = 2 * voxel_length`).
    - **Space carving** clears floating/ghost points seen through open space from other angles.
  - **Result:** Once poses are aligned within a few centimeters, extracting the zero-crossing surface produces **one crisp single-layer surface** instead of overlapping point clouds.

---

### Approach E: Manhattan World & Planar Regularization (Matterport / BIM-Style)
* **Primary Sources:** Furukawa et al. *Manhattan-World Stereo*, Silberman et al., indoor BIM reconstruction literature.
* **How it works:**
  1. **Dominant Axes:** Cluster surface normals on the Gaussian sphere to lock the scene to 3 orthogonal axes (vertical walls + horizontal floor/ceiling).
  2. **Plane Extraction:** Segment walls/floors/ceilings via RANSAC plane fitting or region growing.
  3. **Double-Wall Merging:** Parallel planes within a thickness threshold (or facing opposite directions) are coupled/collapsed in a global optimization (e.g., Markov Random Field / linear program) so every wall is flat, vertical, and single-thickness.

---

## 2. Comparison Matrix for `DollHouse_Generator`

| Technique | Fixes 20 cm Drift? | Fixes Double Walls? | Python Package | Complexity |
| :--- | :--- | :--- | :--- | :--- |
| **Current `snap_overlapping_points`** | No (only <12 cm local pull) | Partially (smears if >5 cm) | `scipy` | Very Low |
| **2D Visual Matching (`SuperPoint`+`LightGlue`) + PnP/Umeyama** | **Yes** (even meters of drift, works on flat walls) | Indirectly (fixes poses) | `kornia` / `lightglue` + `torch` | Medium |
| **Open3D Multiway Pose Graph + Colored/Point-to-Plane ICP** | **Yes** (up to ~0.3–0.5 m with multi-scale ICP, or any drift with FPFH/LightGlue init) | Indirectly (fixes poses globally) | `open3d` (already optional dep!) | Medium |
| **`small_gicp` (GICP / VGICP)** | **Yes** (fast, noise-robust rigid alignment) | Indirectly (fixes poses) | `small-gicp` | Low–Medium |
| **TSDF / `VoxelBlockGrid` Fusion** | No (needs aligned poses first) | **Yes** (fuses overlapping layers into 1 surface) | `open3d` | Medium |
| **Manhattan Plane Regularization** | Rotation only | **Yes** (snaps walls to clean planes) | `open3d` + `scipy` | High |

---

## 3. Recommended "Pro" Architecture for `DollHouse_Generator`
For 360° indoor panoramas + depth maps with ARKit poses that have ~20 cm drift:
1. **Coarse-to-Fine Pairwise Alignment:**
   - Use **2D-to-3D Visual Feature Matching** (e.g., `SuperPoint` + `LightGlue` on perspective/cubemap crops or `SIFT`/`ORB` fallback, lifted to 3D via depth) OR **Multi-Scale ICP** (`[0.10m, 0.05m, 0.02m]` voxel pyramid with `max_correspondence_distance = [0.40m, 0.15m, 0.05m]`) so a 20 cm shift is captured right away without getting stuck.
   - Refine with **Colored ICP** or **Point-to-Plane ICP** (`open3d`) / **GICP** (`small_gicp`).
2. **Global Pose Graph Optimization (Open3D `PoseGraph`):**
   - Optimize all 10 stations simultaneously (sequential + loop-closure edges) instead of greedy chaining, so errors don't accumulate.
3. **Clean Surface Fusion (Eliminating Double Walls):**
   - Follow pose optimization with **TSDF / `VoxelBlockGrid` fusion** (or high-precision voxel centroid averaging + normal-aware outlier removal) instead of large-radius non-rigid point snapping.
