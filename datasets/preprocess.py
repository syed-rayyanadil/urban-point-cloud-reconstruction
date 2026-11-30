import os
import gc
import numpy as np

# ==========================================
# CONFIGURATION
# ==========================================
BASE_INPUT_FOLDER  = "../SensatUrban"       # Relative path for portable hard drive
BASE_OUTPUT_FOLDER = "SensatUrban_Out"      # Output directory for processed .npy blocks
GRID_SIZE          = 0.20                   # 20cm voxel downsampling (SensatUrban standard)
BLOCK_SIZE         = 30.0                   # 30m x 30m spatial XY partitioning
MIN_POINTS_BLOCK   = 512                    # Drop blocks with fewer than this many points
N_POINTS           = 1024                   # Fixed point count per block (resampling target)

# ==========================================
# PLY I/O HELPER FUNCTIONS (Pure Numpy)
# ==========================================
def read_ply_minimal(filepath):
    """Reads a binary .ply file. Dynamically handles missing 'class' columns for test files."""
    with open(filepath, 'rb') as f:
        header = []
        while True:
            line = f.readline().decode('ascii').strip()
            header.append(line)
            if line == 'end_header':
                break

        dtype_list = []
        num_points = 0
        has_class  = False

        for line in header:
            if line.startswith('element vertex'):
                num_points = int(line.split()[-1])
            elif line.startswith('property'):
                parts     = line.split()
                ply_type  = parts[1]
                prop_name = parts[2]

                if prop_name == 'class':
                    has_class = True

                np_type = 'f4' if ply_type in ['float', 'float32'] else \
                          'u1' if ply_type in ['uchar', 'uint8']   else 'i4'
                dtype_list.append((prop_name, np_type))

        data = np.fromfile(f, dtype=np.dtype(dtype_list), count=num_points)

        xyz = np.vstack((data['x'], data['y'], data['z'])).T.astype(np.float32)

        if has_class:
            labels = data['class'].astype(np.uint8)
        else:
            # Test set has no ground-truth labels — fill with zeros
            labels = np.zeros(num_points, dtype=np.uint8)

        return xyz, labels, has_class


# ==========================================
# SUBSAMPLING LOGIC
# ==========================================
def grid_subsample(points, labels, grid_size=0.2):
    """Memory-efficient grid subsampling for massive point clouds.
    Works for ALL semantic classes (no class filtering applied here).
    """

    # 1. Discretize points into voxel coordinates (use int32 to save memory)
    voxel_coords = np.floor(points / grid_size).astype(np.int32)

    # 2. Shift coordinates to be strictly non-negative to allow 1D packing
    coord_min = np.min(voxel_coords, axis=0)
    shifted   = voxel_coords - coord_min

    # 3. Pack 3D coordinates into a single 1D uint64 array
    # This completely avoids the memory explosion of np.unique(axis=0)
    coord_max = np.max(shifted, axis=0).astype(np.uint64)
    stride_y  = coord_max[0] + 1
    stride_z  = stride_y * (coord_max[1] + 1)

    packed_coords = (shifted[:, 0].astype(np.uint64) +
                     shifted[:, 1].astype(np.uint64) * stride_y +
                     shifted[:, 2].astype(np.uint64) * stride_z)

    # Free memory immediately before the heavy unique operation
    del voxel_coords, shifted

    # 4. Use 1D unique (vastly more memory-efficient and much faster)
    unique_voxels, inverse_indices = np.unique(packed_coords, return_inverse=True)
    num_voxels = len(unique_voxels)
    del packed_coords   # Free packed array

    # 5. Compute mean XYZ per voxel using np.bincount (faster than np.add.at)
    sub_xyz = np.zeros((num_voxels, 3), dtype=np.float32)
    sub_xyz[:, 0] = np.bincount(inverse_indices, weights=points[:, 0])
    sub_xyz[:, 1] = np.bincount(inverse_indices, weights=points[:, 1])
    sub_xyz[:, 2] = np.bincount(inverse_indices, weights=points[:, 2])

    counts   = np.bincount(inverse_indices, minlength=num_voxels)[:, None]
    sub_xyz /= counts

    # 6. Majority-vote label across ALL 13 classes (generic, no hardcoding)
    num_classes = int(labels.max()) + 1
    label_votes = np.zeros((num_voxels, num_classes), dtype=np.int32)
    for cls in range(num_classes):
        is_cls = (labels == cls).astype(np.int32)
        label_votes[:, cls] = np.bincount(inverse_indices, weights=is_cls, minlength=num_voxels)
    sub_labels = np.argmax(label_votes, axis=1).astype(np.uint8)

    return sub_xyz, sub_labels


# ==========================================
# SPATIAL BLOCK PARTITIONING
# ==========================================
def spatial_block_partition(xyz, labels, block_size=30.0, min_points=512,
                             return_discarded=False):
    """Slide a regular block_size x block_size grid over the XY plane.
    Returns a list of (block_xyz, block_labels) tuples that meet the
    minimum point threshold.

    Args:
        xyz              (np.ndarray): Subsampled XYZ point cloud, shape [M, 3].
        labels           (np.ndarray): Per-point semantic labels, shape [M].
        block_size       (float)     : Tile side length in metres (XY plane).
        min_points       (int)       : Minimum points required to keep a tile.
        return_discarded (bool)      : If True, also return the (x0, y0) origins
                                       of discarded tiles (used by visualize.py).

    Returns:
        valid_blocks (list)         : List of (block_xyz, block_labels) tuples.
        discarded_origins (list)    : Only returned when return_discarded=True.
                                      List of (x0, y0) origins of sparse/empty tiles.
    """
    x_min, y_min = xyz[:, 0].min(), xyz[:, 1].min()
    x_max, y_max = xyz[:, 0].max(), xyz[:, 1].max()

    # Tile boundaries along X and Y
    # Extend stop by one extra block_size so the last partial tile always
    # covers every point up to the true x_max / y_max boundary.
    x_starts = np.arange(x_min, x_max + block_size, block_size)
    y_starts = np.arange(y_min, y_max + block_size, block_size)

    valid_blocks      = []
    discarded_origins = []   # (x0, y0) of tiles that failed the threshold
    valid_origins     = []   # (x0, y0) of tiles that passed the threshold

    for x0 in x_starts:
        x1 = x0 + block_size
        for y0 in y_starts:
            y1 = y0 + block_size

            # Boolean mask: points that fall inside this XY tile
            mask = (
                (xyz[:, 0] >= x0) & (xyz[:, 0] < x1) &
                (xyz[:, 1] >= y0) & (xyz[:, 1] < y1)
            )

            block_xyz    = xyz[mask]
            block_labels = labels[mask]

            # Enforce minimum point threshold — discard under-populated tiles
            if len(block_xyz) < min_points:
                discarded_origins.append((x0, y0))
                continue

            valid_blocks.append((block_xyz, block_labels))
            valid_origins.append((x0, y0))

    if return_discarded:
        return valid_blocks, valid_origins, discarded_origins

    return valid_blocks


# ==========================================
# FIXED-SIZE RESAMPLING (N = 1024)
# ==========================================
def resample_block(block_xyz, block_labels, n_points=1024):
    """Enforce an exact fixed size of n_points on a single block.
    - More than n_points  -> random downsampling (no replacement)
    - Fewer than n_points -> random upsampling with replacement
    """
    current_size = len(block_xyz)

    if current_size > n_points:
        # Random downsampling — pick n_points indices without replacement
        indices = np.random.choice(current_size, n_points, replace=False)
    else:
        # Random upsampling with replacement to reach exactly n_points
        indices = np.random.choice(current_size, n_points, replace=True)

    return block_xyz[indices], block_labels[indices]


# ==========================================
# NORMALIZATION (Centroid + Unit Sphere)
# ==========================================
def normalize_block(block_xyz):
    """Center block at origin and normalize to unit sphere.
    Step 1: P_centered  = P - P_centroid
    Step 2: P_normalized = P_centered / max(||P_centered||_2)
    Returns normalized XYZ array of shape [N, 3].
    """
    # Step 1: Centroid centering
    centroid   = block_xyz.mean(axis=0)            # shape [3]
    p_centered = block_xyz - centroid              # shape [N, 3]

    # Step 2: Unit sphere scaling
    distances  = np.linalg.norm(p_centered, axis=1)  # shape [N]
    max_dist   = distances.max()

    if max_dist > 0:
        p_normalized = p_centered / max_dist
    else:
        p_normalized = p_centered                  # edge-case: all identical points

    return p_normalized.astype(np.float32)         # shape [N, 3]


# ==========================================
# MAIN EXECUTION PIPELINE
# ==========================================
def preprocess_sensaturban():
    splits = ['train', 'test']

    for split in splits:
        split_in_dir  = os.path.join(BASE_INPUT_FOLDER, split)
        split_out_dir = os.path.join(BASE_OUTPUT_FOLDER, split)

        if not os.path.exists(split_in_dir):
            print(f"Directory not found, skipping: {split_in_dir}")
            continue

        os.makedirs(split_out_dir, exist_ok=True)
        ply_files   = [f for f in os.listdir(split_in_dir)
                       if f.endswith('.ply') and not f.startswith('._')]
        total_files = len(ply_files)

        print(f"\n--- Processing '{split}' split ({total_files} files) ---")

        for i, filename in enumerate(ply_files):
            print(f"\n[{i+1}/{total_files}] Processing {filename}...")
            input_path  = os.path.join(split_in_dir, filename)
            stem        = os.path.splitext(filename)[0]  # filename without extension

            # ------------------------------------------------------------------
            # Phase 1: Load ALL 13 classes — no filtering
            # ------------------------------------------------------------------
            xyz, labels, has_class = read_ply_minimal(input_path)
            initial_count = len(xyz)
            print(f"  Phase 1 | Loaded {initial_count:,} points (all classes kept)")

            # ------------------------------------------------------------------
            # Phase 3: Voxel grid subsampling (GRID_SIZE = 0.2 m)
            # ------------------------------------------------------------------
            sub_xyz, sub_labels = grid_subsample(xyz, labels, grid_size=GRID_SIZE)
            sub_count = len(sub_xyz)
            print(f"  Phase 3 | After grid subsampling (grid={GRID_SIZE}m): {sub_count:,} points")

            del xyz, labels
            gc.collect()

            # ------------------------------------------------------------------
            # Step 4a: Spatial block partitioning (30 m x 30 m XY tiles)
            # ------------------------------------------------------------------
            valid_blocks = spatial_block_partition(
                sub_xyz, sub_labels,
                block_size=BLOCK_SIZE,
                min_points=MIN_POINTS_BLOCK
            )
            print(f"  Step 4a | Spatial blocks (>= {MIN_POINTS_BLOCK} pts): {len(valid_blocks)}")

            del sub_xyz, sub_labels
            gc.collect()

            # ------------------------------------------------------------------
            # Step 4b + Step 5: Resample to N=1024, normalize, save as .npy
            # ------------------------------------------------------------------
            saved_count = 0
            for b_idx, (block_xyz, block_labels) in enumerate(valid_blocks):

                # Step 4b: Fixed-size resampling to exactly N_POINTS
                resampled_xyz, _ = resample_block(block_xyz, block_labels, n_points=N_POINTS)

                # Step 5: Centroid centering + unit sphere normalization
                normalized_xyz = normalize_block(resampled_xyz)   # shape [1024, 3]

                # Save as .npy — shape [1024, 3], dtype float32
                out_filename = f"{stem}_block_{b_idx:04d}.npy"
                out_path     = os.path.join(split_out_dir, out_filename)
                np.save(out_path, normalized_xyz)

                saved_count += 1

                del block_xyz, block_labels, resampled_xyz, normalized_xyz
                gc.collect()

            print(f"  Step 5  | Saved {saved_count} blocks -> {split_out_dir}/")

        print(f"\n=== '{split}' split complete ===")

    print("\n\nAll splits processed successfully.")


# ==============================================================================
# LABELED PREPROCESSING PIPELINE & VERIFICATION (ADDITIVE EXTENSION)
# Self-contained (numpy + scipy only); reuses existing functions above verbatim.
# Invoked ONLY via:
#   python preprocess.py labeled --ply_dir ... --out_dir ... --scenes ...
#   python preprocess.py verify-labeled --ply_dir ... --out_dir ...
# Calling `python preprocess.py` with no arguments runs preprocess_sensaturban().
# ==============================================================================

LABELED_K_NEIGHBORS = 4
LABELED_NUM_CLASSES = 13

SENSATURBAN_CLASS_NAMES = {
    0: "Ground",
    1: "High Vegetation",
    2: "Buildings",
    3: "Walls",
    4: "Bridge",
    5: "Parking",
    6: "Rail",
    7: "Traffic Roads",
    8: "Street Furniture",
    9: "Cars",
    10: "Footpath",
    11: "Bikes",
    12: "Water",
}

# Verified against repos/SensatUrban/main_SensatUrban.py (lines 18-33)
OFFICIAL_SENSATURBAN_SPLIT = {
    "train": [
        "birmingham_block_0",
        "birmingham_block_3",
        "birmingham_block_4",
        "birmingham_block_6",
        "birmingham_block_7",
        "birmingham_block_9",
        "birmingham_block_10",
        "birmingham_block_11",
        "birmingham_block_12",
        "birmingham_block_13",
        "cambridge_block_0",
        "cambridge_block_1",
        "cambridge_block_2",
        "cambridge_block_3",
        "cambridge_block_4",
        "cambridge_block_6",
        "cambridge_block_8",
        "cambridge_block_9",
        "cambridge_block_12",
        "cambridge_block_13",
        "cambridge_block_14",
        "cambridge_block_17",
        "cambridge_block_18",
        "cambridge_block_19",
        "cambridge_block_20",
        "cambridge_block_21",
        "cambridge_block_23",
        "cambridge_block_25",
        "cambridge_block_26",
        "cambridge_block_28",
        "cambridge_block_32",
        "cambridge_block_33",
        "cambridge_block_34",
    ],
    "val": [
        "birmingham_block_1",
        "birmingham_block_5",
        "cambridge_block_7",
        "cambridge_block_10",
    ],
    "test": [
        "birmingham_block_2",
        "birmingham_block_8",
        "cambridge_block_15",
        "cambridge_block_16",
        "cambridge_block_22",
        "cambridge_block_27",
    ],
}


def _labeled_get_peak_rss_mb():
    """Return process peak resident set size in MB (macOS, Linux, Windows)."""
    import sys
    import tracemalloc

    if sys.platform == "win32":
        try:
            import ctypes
            from ctypes import wintypes

            class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            counters = PROCESS_MEMORY_COUNTERS()
            counters.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
            handle = ctypes.windll.kernel32.GetCurrentProcess()
            if ctypes.windll.psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
                return float(counters.PeakWorkingSetSize) / (1024.0 * 1024.0)
        except Exception:
            pass
        _, peak = tracemalloc.get_traced_memory()
        return float(peak) / (1024.0 * 1024.0)
    else:
        import resource

        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if sys.platform == "darwin":
            return float(rss) / (1024.0 * 1024.0)
        return float(rss) / 1024.0


def _labeled_resolve_ply_path(ply_dir, scene_name):
    """Find <scene_name>.ply in ply_dir or ply_dir/train."""
    from pathlib import Path

    base = Path(ply_dir)
    for candidate in (base / f"{scene_name}.ply", base / "train" / f"{scene_name}.ply"):
        if candidate.is_file():
            return candidate
    return None


def _labeled_tile_seed(base_seed, scene_name, block_idx):
    """Stable uint32 seed per (base_seed, scene_name, block_idx) independent of run order."""
    import hashlib

    digest = hashlib.sha256(f"{base_seed}:{scene_name}:{block_idx}".encode("utf-8")).digest()
    return int.from_bytes(digest[:4], byteorder="little", signed=False)


def _labeled_scene_from_tile(tile_name):
    import re

    return re.sub(r"_block_\d+\.npy$", "", tile_name)


def build_labeled_scene_neighbors(tile_names, tile_centroids, k=LABELED_K_NEIGHBORS):
    """
    Build K=4 nearest spatial neighbors using the same 2D cKDTree rule as
    datasets/build_neighbor_index.py (lines 102-115: 2D cKDTree on (X, Y) centroids,
    query k+1, exclude self at index 0), strictly within the same scene and split.
    """
    from scipy.spatial import cKDTree

    warnings = []
    n = len(tile_names)
    if n == 0:
        return {}, warnings
    if n == 1:
        warnings.append(f"Scene has only 1 tile ({tile_names[0]}); cannot assign non-self neighbors.")
        return {tile_names[0]: []}, warnings

    xy = np.array([[tile_centroids[t][0], tile_centroids[t][1]] for t in tile_names], dtype=np.float64)
    tree = cKDTree(xy)
    k_query = min(k + 1, n)
    _, indices = tree.query(xy, k=k_query)
    if k_query == 1:
        indices = indices[:, None]

    neighbor_map = {}
    if n <= k:
        warnings.append(
            f"Scene has only {n} tiles (<= K={k}); padding same-scene neighbors by repeating closest neighbor."
        )

    for i, t_name in enumerate(tile_names):
        nbs = [tile_names[int(idx)] for idx in indices[i][1:k_query]]
        while len(nbs) < k:
            nbs.append(nbs[0])
        neighbor_map[t_name] = nbs[:k]

    return neighbor_map, warnings


def process_labeled_scene(scene_name, ply_path, tiles_dir, scene_meta_dir, base_seed):
    """Process one labeled .ply scene using existing verbatim preprocessing functions."""
    import json
    import time
    from pathlib import Path

    tiles_dir = Path(tiles_dir)
    scene_meta_dir = Path(scene_meta_dir)
    t0 = time.perf_counter()
    print(f"\n[SCENE] Processing {scene_name} ({ply_path}) ...")

    xyz, labels, has_class = read_ply_minimal(str(ply_path))
    if not has_class:
        del xyz, labels
        gc.collect()
        raise ValueError(
            f"REFUSED: '{scene_name}' ({ply_path}) has no 'class' column. "
            f"Unlabeled test scenes must never be processed."
        )

    raw_point_count = int(len(xyz))
    print(f"  Phase 1 | Loaded {raw_point_count:,} raw points (has_class={has_class})")

    sub_xyz, sub_labels = grid_subsample(xyz, labels, grid_size=GRID_SIZE)
    sub_point_count = int(len(sub_xyz))
    print(f"  Phase 2 | Grid subsampled ({GRID_SIZE}m): {sub_point_count:,} points")
    del xyz, labels
    gc.collect()

    valid_blocks = spatial_block_partition(
        sub_xyz, sub_labels,
        block_size=BLOCK_SIZE,
        min_points=MIN_POINTS_BLOCK,
    )
    print(f"  Phase 3 | Valid {BLOCK_SIZE}m x {BLOCK_SIZE}m blocks (>= {MIN_POINTS_BLOCK} pts): {len(valid_blocks)}")
    del sub_xyz, sub_labels
    gc.collect()

    tile_names = []
    scene_centroids = {}
    scene_norm_params = {}
    class_counts = np.zeros(LABELED_NUM_CLASSES, dtype=np.int64)

    for b_idx, (block_xyz, block_labels) in enumerate(valid_blocks):
        tile_name = f"{scene_name}_block_{b_idx:04d}.npy"
        label_name = f"{scene_name}_block_{b_idx:04d}_labels.npy"

        # Pre-resampling metric centroid (matches datasets/extract_tile_centroids.py line 212)
        tile_centroid = block_xyz.mean(axis=0)
        scene_centroids[tile_name] = [
            float(tile_centroid[0]),
            float(tile_centroid[1]),
            float(tile_centroid[2]),
        ]

        # Seeded deterministic resampling (set only inside labeled path)
        np.random.seed(_labeled_tile_seed(base_seed, scene_name, b_idx))
        resampled_xyz, resampled_labels = resample_block(block_xyz, block_labels, n_points=N_POINTS)

        norm_centroid = resampled_xyz.mean(axis=0)
        p_centered = resampled_xyz - norm_centroid
        norm_scale = float(np.linalg.norm(p_centered, axis=1).max())
        normalized_xyz = normalize_block(resampled_xyz)

        np.save(tiles_dir / tile_name, normalized_xyz.astype(np.float32))
        np.save(tiles_dir / label_name, resampled_labels.astype(np.uint8))

        scene_norm_params[tile_name] = {
            "norm_centroid": [float(norm_centroid[0]), float(norm_centroid[1]), float(norm_centroid[2])],
            "norm_scale": norm_scale,
            "raw_block_points": int(len(block_xyz)),
        }
        tile_names.append(tile_name)
        class_counts += np.bincount(resampled_labels, minlength=LABELED_NUM_CLASSES)[:LABELED_NUM_CLASSES]

    del valid_blocks
    gc.collect()

    scene_neighbors, nb_warnings = build_labeled_scene_neighbors(
        tile_names, scene_centroids, k=LABELED_K_NEIGHBORS
    )
    for w in nb_warnings:
        print(f"  [WARN] {w}")

    elapsed = time.perf_counter() - t0
    peak_rss_mb = _labeled_get_peak_rss_mb()
    present_classes = [int(c) for c in range(LABELED_NUM_CLASSES) if class_counts[c] > 0]

    meta = {
        "scene": scene_name,
        "done": True,
        "seed": base_seed,
        "raw_points": raw_point_count,
        "subsampled_points": sub_point_count,
        "num_tiles": len(tile_names),
        "tiles": tile_names,
        "class_counts": {str(c): int(class_counts[c]) for c in range(LABELED_NUM_CLASSES)},
        "num_present_classes": len(present_classes),
        "present_classes": present_classes,
        "tile_centroids": scene_centroids,
        "norm_params": scene_norm_params,
        "neighbor_map": scene_neighbors,
        "neighbor_warnings": nb_warnings,
        "elapsed_sec": round(elapsed, 3),
        "peak_rss_mb": round(peak_rss_mb, 2),
    }

    with (scene_meta_dir / f"{scene_name}.json").open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(
        f"  Done    | {len(tile_names)} tiles | classes={len(present_classes)}/{LABELED_NUM_CLASSES} | "
        f"time={elapsed:.2f}s | peak_rss={peak_rss_mb:.1f} MB"
    )
    return meta


def create_labeled_split_manifest(scene_metas, seed, out_dir, official_split=None):
    """
    Create split_manifest.json:
      - TEST  = 4 official validation scenes
      - VAL   = 3 scenes sampled from official train scenes with `seed` where each has >= 10 of 13 classes
      - TRAIN = remaining official train scenes
    Stops with a clear error and prints per-scene class counts if fewer than 3 scenes qualify.
    """
    import json
    from pathlib import Path

    if official_split is None:
        official_split = OFFICIAL_SENSATURBAN_SPLIT

    official_train = sorted(official_split["train"])
    official_val = sorted(official_split["val"])

    missing_for_split = [s for s in (official_train + official_val) if s not in scene_metas]
    if missing_for_split:
        raise RuntimeError(
            f"--make_split requires all {len(official_train) + len(official_val)} labeled scenes. "
            f"Missing {len(missing_for_split)} scene(s): {missing_for_split}"
        )

    eligible_val_candidates = [
        s for s in official_train if scene_metas[s]["num_present_classes"] >= 10
    ]
    if len(eligible_val_candidates) < 3:
        counts_report = "\n".join(
            f"  - {s}: {scene_metas[s]['num_present_classes']}/{LABELED_NUM_CLASSES} classes"
            for s in official_train
        )
        raise RuntimeError(
            f"Class rule failed: fewer than 3 train scenes have >= 10 of {LABELED_NUM_CLASSES} classes "
            f"(found {len(eligible_val_candidates)}: {eligible_val_candidates}).\n"
            f"Per-scene class counts across official train scenes:\n{counts_report}"
        )

    rng = np.random.default_rng(seed)
    chosen_idx = rng.choice(len(eligible_val_candidates), size=3, replace=False)
    val_scenes = sorted([eligible_val_candidates[int(i)] for i in chosen_idx])
    train_scenes = sorted([s for s in official_train if s not in set(val_scenes)])
    test_scenes = sorted(official_val)

    split_manifest = {
        "seed": seed,
        "rule": {
            "test": "4 official SensatUrban validation scenes",
            "val": "3 scenes sampled without replacement from official train scenes with >= 10 of 13 classes",
            "train": "remaining 30 official train scenes",
        },
        "eligible_val_candidates": eligible_val_candidates,
        "train": train_scenes,
        "val": val_scenes,
        "test": test_scenes,
        "tile_counts": {
            "train": sum(scene_metas[s]["num_tiles"] for s in train_scenes),
            "val": sum(scene_metas[s]["num_tiles"] for s in val_scenes),
            "test": sum(scene_metas[s]["num_tiles"] for s in test_scenes),
        },
        "scene_to_split": {
            **{s: "train" for s in train_scenes},
            **{s: "val" for s in val_scenes},
            **{s: "test" for s in test_scenes},
        },
    }

    manifest_path = Path(out_dir) / "split_manifest.json"
    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(split_manifest, f, indent=2)

    print(f"\n[SPLIT] Wrote {manifest_path}")
    print(f"  TRAIN ({len(train_scenes)} scenes, {split_manifest['tile_counts']['train']} tiles)")
    print(f"  VAL   ({len(val_scenes)} scenes, {split_manifest['tile_counts']['val']} tiles): {val_scenes}")
    print(f"  TEST  ({len(test_scenes)} scenes, {split_manifest['tile_counts']['test']} tiles): {test_scenes}")
    return split_manifest


def run_labeled_preprocessing(ply_dir, out_dir, scenes, make_split=False, seed=42, resume=False):
    """Run the labeled preprocessing pipeline for requested scenes."""
    import json
    import sys
    import time
    import tracemalloc
    from pathlib import Path

    tracemalloc.start()
    forbidden_test = set(OFFICIAL_SENSATURBAN_SPLIT["test"])
    all_labeled = sorted(OFFICIAL_SENSATURBAN_SPLIT["train"] + OFFICIAL_SENSATURBAN_SPLIT["val"])
    all_labeled_set = set(all_labeled)

    if len(scenes) == 1 and scenes[0].lower() == "all":
        requested_scenes = list(all_labeled)
    else:
        requested_scenes = [s[:-4] if s.endswith(".ply") else s for s in scenes]

    refused = [s for s in requested_scenes if s in forbidden_test]
    if refused:
        print(
            f"[ERROR] Refusing to process official unlabeled SensatUrban test scene(s): {refused}\n"
            f"        The 6 official test scenes ({sorted(forbidden_test)}) have no ground-truth semantic labels\n"
            f"        and must NEVER be processed.",
            file=sys.stderr,
        )
        sys.exit(1)

    unknown = [s for s in requested_scenes if s not in all_labeled_set]
    if unknown:
        print(f"[ERROR] Unknown scene name(s): {unknown}", file=sys.stderr)
        sys.exit(1)

    ply_dir = Path(ply_dir).resolve()
    out_dir = Path(out_dir).resolve()
    tiles_dir = out_dir / "tiles"
    scene_meta_dir = out_dir / "scene_meta"
    tiles_dir.mkdir(parents=True, exist_ok=True)
    scene_meta_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("  SensatUrban Labeled Preprocessing (preprocess.py labeled)")
    print("=" * 72)
    print(f"  GRID_SIZE        : {GRID_SIZE}")
    print(f"  BLOCK_SIZE       : {BLOCK_SIZE}")
    print(f"  MIN_POINTS_BLOCK : {MIN_POINTS_BLOCK}")
    print(f"  N_POINTS         : {N_POINTS}")
    print(f"  K_NEIGHBORS      : {LABELED_K_NEIGHBORS} (2D cKDTree on XY centroids, same scene & split only)")
    print(f"  NUM_CLASSES      : {LABELED_NUM_CLASSES}")
    print(f"  SEED             : {seed}")
    print(f"  RESUME           : {resume}")
    print(f"  MAKE_SPLIT       : {make_split}")
    print(f"  PLY_DIR          : {ply_dir}")
    print(f"  OUT_DIR          : {out_dir}")
    print(f"  SCENES ({len(requested_scenes):2d})      : {requested_scenes if len(requested_scenes) <= 6 else f'{requested_scenes[:3]} ... {requested_scenes[-2:]}'}")
    print("=" * 72)

    missing_files = []
    resolved_paths = {}
    for scene in requested_scenes:
        meta_path = scene_meta_dir / f"{scene}.json"
        if resume and meta_path.is_file():
            continue
        p = _labeled_resolve_ply_path(ply_dir, scene)
        if p is None:
            missing_files.append(scene)
        else:
            resolved_paths[scene] = p

    if missing_files:
        print(
            f"[ERROR] Missing {len(missing_files)} labeled scene .ply file(s) in '{ply_dir}' (or '{ply_dir / 'train'}'):",
            file=sys.stderr,
        )
        for m in missing_files:
            print(f"  - {m}.ply", file=sys.stderr)
        sys.exit(1)

    t_start = time.perf_counter()
    scene_metas = {}
    for mp in sorted(scene_meta_dir.glob("*.json")):
        with mp.open("r", encoding="utf-8") as f:
            m = json.load(f)
        if m.get("done"):
            scene_metas[m["scene"]] = m

    for scene in requested_scenes:
        meta_path = scene_meta_dir / f"{scene}.json"
        if resume and scene in scene_metas and meta_path.is_file():
            print(f"\n[RESUME] Skipping already-completed scene: {scene} ({scene_metas[scene]['num_tiles']} tiles)")
            continue
        scene_metas[scene] = process_labeled_scene(
            scene_name=scene,
            ply_path=resolved_paths[scene],
            tiles_dir=tiles_dir,
            scene_meta_dir=scene_meta_dir,
            base_seed=seed,
        )
        gc.collect()

    combined_centroids = {}
    combined_norm_params = {}
    combined_neighbors = {}
    for scene in sorted(scene_metas.keys()):
        m = scene_metas[scene]
        combined_centroids.update(m["tile_centroids"])
        combined_norm_params.update(m["norm_params"])
        combined_neighbors.update(m["neighbor_map"])

    with (out_dir / "tile_centroids.json").open("w", encoding="utf-8") as f:
        json.dump(combined_centroids, f, indent=2)
    with (out_dir / "norm_params.json").open("w", encoding="utf-8") as f:
        json.dump(combined_norm_params, f, indent=2)
    with (out_dir / "neighbor_map.json").open("w", encoding="utf-8") as f:
        json.dump(combined_neighbors, f, indent=2)

    if make_split:
        create_labeled_split_manifest(scene_metas, seed, out_dir)

    total_elapsed = time.perf_counter() - t_start
    run_summary = {
        "constants": {
            "GRID_SIZE": GRID_SIZE,
            "BLOCK_SIZE": BLOCK_SIZE,
            "MIN_POINTS_BLOCK": MIN_POINTS_BLOCK,
            "N_POINTS": N_POINTS,
            "K_NEIGHBORS": LABELED_K_NEIGHBORS,
            "NUM_CLASSES": LABELED_NUM_CLASSES,
        },
        "seed": seed,
        "processed_scenes": sorted(scene_metas.keys()),
        "total_tiles": len(combined_centroids),
        "total_elapsed_sec": round(total_elapsed, 3),
        "peak_rss_mb": round(_labeled_get_peak_rss_mb(), 2),
        "per_scene": {
            s: {
                "num_tiles": scene_metas[s]["num_tiles"],
                "raw_points": scene_metas[s]["raw_points"],
                "subsampled_points": scene_metas[s]["subsampled_points"],
                "num_present_classes": scene_metas[s]["num_present_classes"],
                "elapsed_sec": scene_metas[s]["elapsed_sec"],
                "peak_rss_mb": scene_metas[s]["peak_rss_mb"],
            }
            for s in sorted(scene_metas.keys())
        },
    }
    with (out_dir / "run_summary.json").open("w", encoding="utf-8") as f:
        json.dump(run_summary, f, indent=2)

    print("\n" + "=" * 72)
    print(f"  Labeled preprocessing finished in {total_elapsed:.2f}s | {len(scene_metas)} scene(s) | {len(combined_centroids)} tiles")
    print(f"  Peak RSS: {run_summary['peak_rss_mb']:.1f} MB")
    print("=" * 72)


def verify_labeled_dataset(ply_dir, out_dir, samples_per_split=20, seed=42):
    """
    Verify labeled preprocessing output (new label & split checks only; does not repeat
    legacy XYZ-only checks already covered by test_sensat_dataset.py / build_neighbor_index.py):
      (a) KD-tree label alignment against raw .ply and 0.20m voxel-subsampled cloud
          after undoing normalization (>= 20 random tiles per split, or all if fewer).
      (b) Split & neighbor isolation (no scene in two splits, no tile or neighbor crossing a split).
      (c) Class histogram per split and per test scene, rare/missing classes, tile counts per split/scene.
      (d) Runtime, peak memory, and output folder size.
    Works on partial outputs and writes verification_report.md.
    """
    import json
    import time
    from collections import defaultdict
    from pathlib import Path
    from scipy.spatial import cKDTree

    t0 = time.perf_counter()
    ply_dir = Path(ply_dir).resolve()
    out_dir = Path(out_dir).resolve()
    tiles_dir = out_dir / "tiles"
    scene_meta_dir = out_dir / "scene_meta"

    with (out_dir / "tile_centroids.json").open("r", encoding="utf-8") as f:
        tile_centroids = json.load(f)
    with (out_dir / "norm_params.json").open("r", encoding="utf-8") as f:
        norm_params = json.load(f)
    with (out_dir / "neighbor_map.json").open("r", encoding="utf-8") as f:
        neighbor_map = json.load(f)

    run_summary = {}
    if (out_dir / "run_summary.json").is_file():
        with (out_dir / "run_summary.json").open("r", encoding="utf-8") as f:
            run_summary = json.load(f)

    scene_metas = {}
    for mp in sorted(scene_meta_dir.glob("*.json")):
        with mp.open("r", encoding="utf-8") as f:
            m = json.load(f)
        scene_metas[m["scene"]] = m

    split_manifest_path = out_dir / "split_manifest.json"
    has_split = split_manifest_path.is_file()
    if has_split:
        with split_manifest_path.open("r", encoding="utf-8") as f:
            split_manifest = json.load(f)
        scene_to_split = split_manifest["scene_to_split"]
    else:
        split_manifest = None
        scene_to_split = {s: "unsplit" for s in scene_metas}

    is_partial = (len(scene_metas) < 37) or (not has_split)
    all_tiles = sorted(tile_centroids.keys())

    tiles_by_split = defaultdict(list)
    tiles_by_scene = defaultdict(list)
    for t in all_tiles:
        sc = _labeled_scene_from_tile(t)
        sp = scene_to_split.get(sc, "unsplit")
        tiles_by_split[sp].append(t)
        tiles_by_scene[sc].append(t)

    # Accumulate label histograms & verify label array existence/dtype/range
    label_errors = []
    split_class_counts = {sp: np.zeros(LABELED_NUM_CLASSES, dtype=np.int64) for sp in tiles_by_split}
    scene_class_counts = {sc: np.zeros(LABELED_NUM_CLASSES, dtype=np.int64) for sc in tiles_by_scene}

    for t in all_tiles:
        lbl_path = tiles_dir / t.replace(".npy", "_labels.npy")
        if not lbl_path.is_file():
            label_errors.append(f"Missing label file: {lbl_path.name}")
            continue
        lbl = np.load(lbl_path)
        if lbl.shape != (N_POINTS,) or lbl.dtype != np.uint8:
            label_errors.append(f"{lbl_path.name}: bad shape/dtype {lbl.shape}/{lbl.dtype}")
        if int(lbl.max()) >= LABELED_NUM_CLASSES:
            label_errors.append(f"{lbl_path.name}: class {int(lbl.max())} >= {LABELED_NUM_CLASSES}")

        sc = _labeled_scene_from_tile(t)
        sp = scene_to_split.get(sc, "unsplit")
        bc = np.bincount(lbl, minlength=LABELED_NUM_CLASSES)[:LABELED_NUM_CLASSES]
        split_class_counts[sp] += bc
        scene_class_counts[sc] += bc

    # (b) Split & neighbor isolation
    integrity_errors = []
    if has_split:
        s_tr = set(split_manifest["train"])
        s_va = set(split_manifest["val"])
        s_te = set(split_manifest["test"])
        if (s_tr & s_va) or (s_tr & s_te) or (s_va & s_te):
            integrity_errors.append("Scene appears in more than one split!")
        forbidden_overlap = (s_tr | s_va | s_te) & set(OFFICIAL_SENSATURBAN_SPLIT["test"])
        if forbidden_overlap:
            integrity_errors.append(f"Unlabeled official test scenes present: {forbidden_overlap}")

    cross_split_nb = 0
    cross_scene_nb = 0
    for t in all_tiles:
        sc = _labeled_scene_from_tile(t)
        sp = scene_to_split.get(sc, "unsplit")
        for nb in neighbor_map.get(t, []):
            nb_sc = _labeled_scene_from_tile(nb)
            nb_sp = scene_to_split.get(nb_sc, "unsplit")
            if nb_sc != sc:
                cross_scene_nb += 1
            if nb_sp != sp:
                cross_split_nb += 1
    if cross_split_nb or cross_scene_nb:
        integrity_errors.append(f"cross_split={cross_split_nb}, cross_scene={cross_scene_nb}")

    # (a) KD-tree label alignment against raw .ply and 0.20m voxel cloud
    rng = np.random.default_rng(seed)
    selected_tiles = []
    for sp in sorted(tiles_by_split.keys()):
        sp_tiles = sorted(tiles_by_split[sp])
        k_take = min(samples_per_split, len(sp_tiles))
        idx = rng.choice(len(sp_tiles), size=k_take, replace=False)
        for i in sorted(idx):
            selected_tiles.append((sp, sp_tiles[int(i)]))

    selected_by_scene = defaultdict(list)
    for sp, t in selected_tiles:
        selected_by_scene[_labeled_scene_from_tile(t)].append((sp, t))

    raw_dists_all, vox_dists_all = [], []
    raw_mismatches = raw_total_pts = 0
    vox_mismatches = vox_total_pts = 0
    kd_skipped = []

    for sc, items in sorted(selected_by_scene.items()):
        ply_path = _labeled_resolve_ply_path(ply_dir, sc)
        if ply_path is None:
            kd_skipped.append(sc)
            continue

        raw_xyz, raw_lbl, has_class = read_ply_minimal(str(ply_path))
        if not has_class:
            kd_skipped.append(f"{sc} (no class column)")
            del raw_xyz, raw_lbl
            gc.collect()
            continue

        raw_tree = cKDTree(raw_xyz)
        for _, t in items:
            pts_norm = np.load(tiles_dir / t)
            lbl_tile = np.load(tiles_dir / t.replace(".npy", "_labels.npy"))
            np_info = norm_params[t]
            pts_world = pts_norm * float(np_info["norm_scale"]) + np.array(np_info["norm_centroid"], dtype=np.float32)
            dists, nn_idx = raw_tree.query(pts_world, k=1)
            raw_dists_all.append(dists)
            raw_mismatches += int(np.sum(raw_lbl[nn_idx] != lbl_tile))
            raw_total_pts += len(lbl_tile)
        del raw_tree
        gc.collect()

        sub_xyz, sub_lbl = grid_subsample(raw_xyz, raw_lbl, grid_size=GRID_SIZE)
        del raw_xyz, raw_lbl
        gc.collect()

        vox_tree = cKDTree(sub_xyz)
        for _, t in items:
            pts_norm = np.load(tiles_dir / t)
            lbl_tile = np.load(tiles_dir / t.replace(".npy", "_labels.npy"))
            np_info = norm_params[t]
            pts_world = pts_norm * float(np_info["norm_scale"]) + np.array(np_info["norm_centroid"], dtype=np.float32)
            dists, nn_idx = vox_tree.query(pts_world, k=1)
            vox_dists_all.append(dists)
            vox_mismatches += int(np.sum(sub_lbl[nn_idx] != lbl_tile))
            vox_total_pts += len(lbl_tile)
        del vox_tree, sub_xyz, sub_lbl
        gc.collect()

    verify_elapsed = time.perf_counter() - t0
    out_size_mb = sum(p.stat().st_size for p in out_dir.rglob("*") if p.is_file()) / (1024.0 * 1024.0)

    lines = [
        "# Labeled Preprocessing Verification Report",
        "",
        f"- **Output Directory:** `{out_dir}`",
        f"- **PLY Directory:** `{ply_dir}`",
        f"- **Mode:** {'PARTIAL OUTPUT' if is_partial else 'FULL 37-SCENE OUTPUT'} ({len(scene_metas)} scene(s), {len(all_tiles)} tiles)",
        f"- **Split Manifest Present:** `{has_split}`",
        f"- **Label File Errors:** `{len(label_errors)}` {'(PASS)' if not label_errors else str(label_errors[:5])}",
        "",
    ]
    if is_partial:
        lines.extend([
            "> **Partial output notice:** Fewer than 37 scenes or no `split_manifest.json` present. "
            "Checks requiring all 37 scenes / full train-val-test splits are skipped where not applicable.",
            "",
        ])

    lines.append("## (a) KD-Tree Label Alignment Check (Undo Normalization)")
    lines.append("")
    if raw_total_pts > 0:
        rd = np.concatenate(raw_dists_all)
        vd = np.concatenate(vox_dists_all)
        lines.extend([
            f"- **Tiles checked:** {len(selected_tiles)} ({raw_total_pts:,} points, seed={seed})",
            f"- **Against 0.20m voxel-subsampled cloud (exact pipeline match):**",
            f"  - Mean dist: `{vd.mean():.8f} m` | Max dist: `{vd.max():.8f} m` | Mismatches: `{vox_mismatches} / {vox_total_pts:,}` (`{100.0 * vox_mismatches / vox_total_pts:.4f}%`)",
            f"- **Against single nearest raw `.ply` point:**",
            f"  - Mean dist: `{rd.mean():.6f} m` | Median: `{np.median(rd):.6f} m` | Max: `{rd.max():.6f} m` | Mismatches: `{raw_mismatches:,} / {raw_total_pts:,}` (`{100.0 * raw_mismatches / raw_total_pts:.4f}%`)",
        ])
    else:
        lines.append("- **Skipped:** No matching raw `.ply` files found.")
    if kd_skipped:
        lines.append(f"- **Skipped scenes:** {kd_skipped}")
    lines.append("")

    lines.append("## (b) Split and Neighbor Isolation")
    lines.append("")
    lines.append(f"- **Cross-split neighbors:** `{cross_split_nb}`")
    lines.append(f"- **Cross-scene neighbors:** `{cross_scene_nb}`")
    lines.append(f"- **Status:** `{'PASS' if not integrity_errors else 'FAIL: ' + '; '.join(integrity_errors)}`")
    lines.append("")

    lines.append("## (c) Tile Counts and Class Histograms")
    lines.append("")
    lines.append("| Split | Scenes | Tiles |")
    lines.append("|---|---:|---:|")
    for sp in sorted(tiles_by_split.keys()):
        n_sc = len({_labeled_scene_from_tile(t) for t in tiles_by_split[sp]})
        lines.append(f"| {sp} | {n_sc} | {len(tiles_by_split[sp]):,} |")
    lines.append("")
    lines.append("| Scene | Split | Tiles | Classes Present |")
    lines.append("|---|---|---:|---:|")
    for sc in sorted(tiles_by_scene.keys()):
        sp = scene_to_split.get(sc, "unsplit")
        n_cls = int((scene_class_counts[sc] > 0).sum())
        lines.append(f"| `{sc}` | {sp} | {len(tiles_by_scene[sc]):,} | {n_cls}/{LABELED_NUM_CLASSES} |")
    lines.append("")

    for sp in sorted(split_class_counts.keys()):
        tot = int(split_class_counts[sp].sum())
        lines.append(f"### Split `{sp}` Class Histogram ({tot:,} points)")
        lines.append("")
        lines.append("| Class ID | Name | Points | Share (%) | Status |")
        lines.append("|---:|---|---:|---:|---|")
        for c in range(LABELED_NUM_CLASSES):
            cnt = int(split_class_counts[sp][c])
            pct = 100.0 * cnt / max(1, tot)
            status = "MISSING" if cnt == 0 else ("RARE (<0.5%)" if pct < 0.5 else "ok")
            lines.append(f"| {c} | {SENSATURBAN_CLASS_NAMES[c]} | {cnt:,} | {pct:.3f}% | {status} |")
        lines.append("")

    if has_split and "test" in split_manifest:
        lines.append("### Per-Test-Scene Rare / Missing Classes")
        lines.append("")
        for sc in sorted(split_manifest["test"]):
            if sc not in scene_class_counts:
                continue
            tot = int(scene_class_counts[sc].sum())
            miss_c = [f"{c}:{SENSATURBAN_CLASS_NAMES[c]}" for c in range(LABELED_NUM_CLASSES) if scene_class_counts[sc][c] == 0]
            rare_c = [
                f"{c}:{SENSATURBAN_CLASS_NAMES[c]} ({100.0 * scene_class_counts[sc][c] / max(1, tot):.2f}%)"
                for c in range(LABELED_NUM_CLASSES)
                if 0 < scene_class_counts[sc][c] and (100.0 * scene_class_counts[sc][c] / max(1, tot)) < 0.5
            ]
            lines.append(f"- **`{sc}`** ({tot:,} pts): missing={miss_c or 'none'}; rare(<0.5%)={rare_c or 'none'}")
        lines.append("")
    else:
        lines.append("- **Per-test-scene / val class rarity check:** Skipped (no `split_manifest.json` in partial output).")
        lines.append("")

    lines.append("## (d) Runtime, Memory, and Folder Size")
    lines.append("")
    lines.append(f"- **Preprocessing time:** `{run_summary.get('total_elapsed_sec', 'n/a')} s`")
    lines.append(f"- **Preprocessing peak RSS:** `{run_summary.get('peak_rss_mb', 'n/a')} MB`")
    lines.append(f"- **Verification time:** `{verify_elapsed:.2f} s`")
    lines.append(f"- **Verification peak RSS:** `{_labeled_get_peak_rss_mb():.1f} MB`")
    lines.append(f"- **Output folder size:** `{out_size_mb:.2f} MB`")
    lines.append("")

    report_path = out_dir / "verification_report.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"[VERIFY] Wrote {report_path}")
    print(f"  Label errors     : {len(label_errors)}")
    print(f"  Integrity errors : {len(integrity_errors)}")
    if raw_total_pts > 0:
        print(f"  Vox KD-tree mean dist: {vd.mean():.8f} m | vox mismatches: {vox_mismatches}/{vox_total_pts}")
        print(f"  Raw KD-tree mean dist: {rd.mean():.6f} m | raw mismatches: {raw_mismatches}/{raw_total_pts}")


def _labeled_cli_main():
    """CLI entry point for `preprocess.py labeled` and `preprocess.py verify-labeled`."""
    import argparse

    parser = argparse.ArgumentParser(description="SensatUrban labeled preprocessing and verification.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_lab = sub.add_parser("labeled", help="Run labeled preprocessing on specified scenes or 'all'.")
    p_lab.add_argument("--ply_dir", type=str, required=True)
    p_lab.add_argument("--out_dir", type=str, required=True)
    p_lab.add_argument("--scenes", nargs="+", required=True)
    p_lab.add_argument("--make_split", action="store_true")
    p_lab.add_argument("--seed", type=int, default=42)
    p_lab.add_argument("--resume", action="store_true")

    p_ver = sub.add_parser("verify-labeled", help="Verify labeled preprocessing output.")
    p_ver.add_argument("--ply_dir", type=str, required=True)
    p_ver.add_argument("--out_dir", type=str, required=True)
    p_ver.add_argument("--samples_per_split", type=int, default=20)
    p_ver.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()
    if args.command == "labeled":
        run_labeled_preprocessing(
            ply_dir=args.ply_dir,
            out_dir=args.out_dir,
            scenes=args.scenes,
            make_split=args.make_split,
            seed=args.seed,
            resume=args.resume,
        )
    elif args.command == "verify-labeled":
        verify_labeled_dataset(
            ply_dir=args.ply_dir,
            out_dir=args.out_dir,
            samples_per_split=args.samples_per_split,
            seed=args.seed,
        )


if __name__ == "__main__":
    import sys as _sys

    if len(_sys.argv) > 1 and _sys.argv[1] in ("labeled", "verify-labeled"):
        _labeled_cli_main()
        _sys.exit(0)


if __name__ == "__main__":
    preprocess_sensaturban()