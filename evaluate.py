"""
evaluate.py — Quantitative Evaluation for HyperPocket VAE Point Cloud Completion.

Loads a trained model checkpoint from the specified experiment directory,
generates k=10 diverse completion variants per test shape using random latent noise
(σ = 0.05, matching Wu et al., 2020 Appendix C), and computes the 5 evaluation metrics:
CD, EMD, MMD, TMD, and JSD.

Usage:
    # CLI mode (matches train.py):
    python evaluate.py --config base_hyperpocket.exp1_baseline_default
    python evaluate.py --config context_hyperpocket.exp1_context_default --seed 42 --context_mode real --output_dir eval_real
    python evaluate.py --config context_hyperpocket.exp1_context_default --seed 42 --context_mode shuffled --output_dir eval_shuffled
    python evaluate.py --config context_hyperpocket.exp1_context_default --seed 42 --context_mode zero --output_dir eval_zero
"""

import os
import sys
import csv
import json
import time
import random
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

# Add repo path (for Kaggle: adjust if needed)
REPO_PATH = '/kaggle/working/urban-point-cloud-reconstruction'
if os.path.exists(REPO_PATH) and REPO_PATH not in sys.path:
    sys.path.insert(0, REPO_PATH)

from datasets.sensat_dataset import get_dataloader, SensatUrbanDataset
from datasets.context_sensat_dataset import (
    get_context_dataloader,
    ContextSensatUrbanDataset,
    _resolve_data_root,
    _resolve_file_path,
)
from utils.sensat_metrics import PointCloudEvaluator, _ChamferLoss, _sinkhorn_emd
from models.base_hyperpocket import HyperPocketModel
from models.context_hyperpocket import ContextHyperPocketModel
from configs import get_config, list_available_configs

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# SensatUrban official benchmark test scenes
TEST_SCENES = {
    'birmingham_block_2',
    'birmingham_block_8',
    'cambridge_block_15',
    'cambridge_block_22',
    'cambridge_block_16',
    'cambridge_block_27',
}

# ==========================================
# DEFAULT EVALUATION CONFIGURATION
# ==========================================
DEFAULT_CONFIG = get_config('base_hyperpocket.default')


def set_all_seeds(seed):
    """Seed python random, numpy, and torch for bitwise reproducibility."""
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def _save_ply(filepath, points):
    """Save Nx3 numpy float array to binary little-endian PLY."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    num_pts = len(points)
    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {num_pts}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "end_header\n"
    )
    with open(filepath, 'wb') as f:
        f.write(header.encode('ascii'))
        data = np.zeros(num_pts, dtype=[('x', 'f4'), ('y', 'f4'), ('z', 'f4')])
        data['x'], data['y'], data['z'] = points[:, 0], points[:, 1], points[:, 2]
        data.tofile(f)


def _plot_variants_figure(pe_np, pm_np, variants_np, save_png_path, sample_idx):
    """Plot multi-panel figure: Pe | Ground-Truth Pm | 4 Generated Variants."""
    k = min(4, variants_np.shape[0])
    fig = plt.figure(figsize=(4 * (k + 2), 4))
    fig.patch.set_facecolor('#1a1a2e')

    # Panel 1: Pe
    ax = fig.add_subplot(1, k + 2, 1, projection='3d')
    ax.set_facecolor('#0d0d1a')
    ax.scatter(pe_np[:, 0], pe_np[:, 1], pe_np[:, 2], c=pe_np[:, 2], cmap='winter', s=1.5)
    ax.set_title("Input Visible (Pe)", color='white', fontsize=9)
    ax.set_xlim([-1, 1]); ax.set_ylim([-1, 1]); ax.set_zlim([-1, 1]); ax.axis('off')

    # Panel 2: GT Pm
    ax = fig.add_subplot(1, k + 2, 2, projection='3d')
    ax.set_facecolor('#0d0d1a')
    ax.scatter(pm_np[:, 0], pm_np[:, 1], pm_np[:, 2], c=pm_np[:, 2], cmap='plasma', s=1.5)
    ax.set_title("Ground-Truth (Pm)", color='white', fontsize=9)
    ax.set_xlim([-1, 1]); ax.set_ylim([-1, 1]); ax.set_zlim([-1, 1]); ax.axis('off')

    # Panels 3..k+2: Generated Variants
    for vi in range(k):
        v = variants_np[vi]
        ax = fig.add_subplot(1, k + 2, vi + 3, projection='3d')
        ax.set_facecolor('#0d0d1a')
        ax.scatter(v[:, 0], v[:, 1], v[:, 2], c=v[:, 2], cmap='autumn', s=1.5)
        ax.set_title(f"Gen Variant {vi+1}", color='white', fontsize=9)
        ax.set_xlim([-1, 1]); ax.set_ylim([-1, 1]); ax.set_zlim([-1, 1]); ax.axis('off')

    fig.suptitle(f'Sample {sample_idx} — Multimodal Completion Variants (k={variants_np.shape[0]})',
                 color='white', fontsize=12, fontweight='bold')
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_png_path), exist_ok=True)
    plt.savefig(save_png_path, dpi=120, bbox_inches='tight', facecolor='#1a1a2e')
    plt.close(fig)


def print_train_neighbor_audit(data_root, neighbor_map_path):
    """Audit training tiles whose K nearest neighbors contain test tiles."""
    resolved_root = _resolve_data_root(data_root)
    train_dir = os.path.join(resolved_root, 'train')
    test_dir = os.path.join(resolved_root, 'test')

    resolved_nb_path = _resolve_file_path([
        neighbor_map_path,
        'datasets/neighbor_map.json',
        'project/GenerativeVaeReconstruction3DPointcloud/datasets/neighbor_map.json',
        os.path.join(os.path.dirname(__file__), 'datasets', 'neighbor_map.json'),
    ], 'neighbor_map.json')

    train_files = set()
    test_files = set()
    neighbor_map = {}

    if os.path.exists(train_dir) and os.path.exists(test_dir) and resolved_nb_path:
        train_files = set(f for f in os.listdir(train_dir) if f.endswith('.npy') and not f.startswith('._'))
        test_files = set(f for f in os.listdir(test_dir) if f.endswith('.npy') and not f.startswith('._'))
        with open(resolved_nb_path, 'r') as f:
            neighbor_map = json.load(f)

        train_with_test_nb = 0
        for tr in train_files:
            nbs = neighbor_map.get(tr, [])
            if any(nb in test_files for nb in nbs):
                train_with_test_nb += 1

        test_with_train_nb = 0
        for ts in test_files:
            nbs = neighbor_map.get(ts, [])
            if any(nb in train_files for nb in nbs):
                test_with_train_nb += 1

        print('=' * 70)
        print('  SPATIAL NEIGHBORHOOD AUDIT:')
        print('=' * 70)
        print(f'  Total Training Tiles : {len(train_files):,}')
        print(f'  Total Test Tiles     : {len(test_files):,}')
        print(f'  Training tiles with >=1 test neighbor : {train_with_test_nb} / {len(train_files)} ({train_with_test_nb / max(1, len(train_files)) * 100:.2f}%)')
        print(f'  Test tiles with >=1 train/val neighbor: {test_with_train_nb} / {len(test_files)} ({test_with_train_nb / max(1, len(test_files)) * 100:.2f}%)')
        print('=' * 70)

    return train_files, test_files, neighbor_map


def check_neighbor_train_val(tile_id, neighbor_map, train_files, test_scenes):
    """Check whether any of tile_id's spatial neighbors belongs to a train/val region."""
    neighbors = neighbor_map.get(tile_id, [])
    if not neighbors:
        return False
    for nb in neighbors:
        if train_files and nb in train_files:
            return True
        is_test = any(nb.startswith(ts + '_block_') for ts in test_scenes)
        if not is_test:
            return True
    return False


def run_evaluation(config_input=None):
    """Run quantitative evaluation on the test dataset.

    Args:
        config_input (str | dict | None): Config key string (e.g. 'base_hyperpocket.default'),
                                          a loaded config dict, or None (uses default).
    """
    if isinstance(config_input, str):
        cfg = get_config(config_input)
    elif isinstance(config_input, dict):
        cfg = config_input.copy()
    else:
        cfg = DEFAULT_CONFIG.copy()

    # Context mode normalization
    raw_mode = str(cfg.get('context_mode', 'real')).lower()
    if raw_mode in ['real', 'true']:
        context_mode = 'real'
    elif raw_mode in ['shuffled', 'shuffle']:
        context_mode = 'shuffled'
    elif raw_mode in ['zero', 'zeros']:
        context_mode = 'zero'
    elif raw_mode in ['random']:
        context_mode = 'random'
    else:
        raise ValueError(
            f"Unknown context_mode '{raw_mode}'. Expected 'real', 'shuffled', or 'zero'."
        )

    seed = cfg.get('seed')
    if seed is not None:
        seed = int(seed)

    max_tiles = cfg.get('max_tiles')
    if max_tiles is not None:
        max_tiles = int(max_tiles)

    # Set seed prior to dataset initialization and loader creation
    if seed is not None:
        set_all_seeds(seed)

    # Automatically resolve checkpoint path from experiment directory if not explicitly given
    if not cfg.get('model_path'):
        cfg['model_path'] = os.path.join(cfg['save_dir'], 'best_model.pth')

    # Resolve output directory
    output_dir = cfg.get('output_dir')
    if not output_dir:
        exp_dir = cfg.get('exp_dir', cfg.get('save_dir', '.'))
        seed_tag = f"_seed{seed}" if seed is not None else ""
        output_dir = os.path.join(exp_dir, f"eval_{context_mode}{seed_tag}")

    output_dir = os.path.abspath(output_dir)
    os.makedirs(output_dir, exist_ok=True)
    cfg['output_dir'] = output_dir
    cfg['save_path']  = os.path.join(output_dir, 'evaluation_results.json')
    csv_path          = os.path.join(output_dir, 'per_tile_results.csv')

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('=' * 70)
    print('  HyperPocket VAE — Quantitative Evaluation Pipeline')
    print('=' * 70)
    print(f'  Device        : {device}')
    print(f'  Model Path    : {cfg["model_path"]}')
    print(f'  Data Root     : {cfg["data_root"]}')
    print(f'  Context Mode  : {context_mode}')
    print(f'  Seed          : {seed}')
    print(f'  Max Tiles     : {max_tiles if max_tiles is not None else "All"}')
    print(f'  k Variants    : {cfg.get("k_variants", 10)}')
    print(f'  Noise Sigma   : {cfg.get("noise_sigma", 0.05)} (per Appendix C)')
    print(f'  Output Dir    : {output_dir}')
    print(f'  Save JSON     : {cfg["save_path"]}')
    print(f'  Save CSV      : {csv_path}')
    print('=' * 70)

    # Audit training tiles with test neighbors
    train_files, test_files, neighbor_map = print_train_neighbor_audit(
        cfg['data_root'], cfg.get('neighbor_map_path', 'datasets/neighbor_map.json')
    )

    # ---- 1. Load Model ----
    if not os.path.exists(cfg['model_path']):
        raise FileNotFoundError(
            f"Trained model checkpoint not found at: {cfg['model_path']}\n"
            f"Please ensure training has completed for this experiment or pass --checkpoint /path/to/model.pth"
        )

    print("Loading model checkpoint...")
    checkpoint = torch.load(cfg['model_path'], map_location=device)

    train_cfg = checkpoint.get('config', cfg)
    is_context_model = (
        train_cfg.get('model_name') == 'context_hyperpocket'
        or train_cfg.get('use_context', False)
    )
    use_semantic_labels = bool(train_cfg.get('use_semantic_labels', False))

    label_mode = str(cfg.get('label_mode', 'real' if use_semantic_labels else 'none')).lower()
    if label_mode not in ['real', 'shuffled', 'none']:
        raise ValueError(f"Unknown label_mode '{label_mode}'. Expected 'real', 'shuffled', or 'none'.")
    if use_semantic_labels and label_mode == 'none':
        raise ValueError(
            "--label_mode none is only allowed for models trained without semantic labels "
            "(this checkpoint has use_semantic_labels=True; use 'real' or 'shuffled')."
        )

    if is_context_model:
        model = ContextHyperPocketModel(train_cfg).to(device)
    else:
        model = HyperPocketModel(train_cfg).to(device)

    model.load_state_dict(checkpoint['model_state'])
    model.eval()
    print(
        f"Model ({'ContextHyperPocket' if is_context_model else 'HyperPocket'}, "
        f"semantic_labels={use_semantic_labels}, label_mode={label_mode}) loaded successfully!"
    )

    # ---- 2. Load Dataset ----
    eval_split = cfg.get('split', 'test')
    print(f"\nLoading '{eval_split}' dataset...")
    # When seeded, force num_workers=0 to ensure bitwise reproducible sequential cuts and P_c resampling
    loader_workers = 0 if seed is not None else cfg.get('num_workers', 0)

    if is_context_model:
        test_loader = get_context_dataloader(
            split              = eval_split,
            data_root          = cfg['data_root'],
            batch_size         = cfg.get('batch_size', 8),
            num_workers        = loader_workers,
            as_tuple           = True,
            neighbor_map_path  = cfg.get('neighbor_map_path', 'datasets/neighbor_map.json'),
            tile_centroids_path= cfg.get('tile_centroids_path', 'datasets/tile_centroids.json'),
            use_semantic_labels= use_semantic_labels,
        )
    else:
        test_loader = get_dataloader(
            split       = eval_split,
            data_root   = cfg['data_root'],
            batch_size  = cfg.get('batch_size', 8),
            num_workers = loader_workers,
            as_tuple    = True,
        )
    print(f"Dataset ('{eval_split}') loaded with {len(test_loader.dataset)} blocks.")

    # ---- 3. Generative Inference Loop ----
    k_variants = cfg.get('k_variants', 10)
    noise_sigma = cfg.get('noise_sigma', 0.05)
    save_samples_count = cfg.get('save_samples', 5)

    evaluator = PointCloudEvaluator(device=device, k=k_variants, verbose=False)
    cd_loss_fn = _ChamferLoss().to(device)

    # Re-seed immediately before the dataloader loop as required
    if seed is not None:
        set_all_seeds(seed)

    print(f"\nCollecting test batches (Context Mode: '{context_mode}')...")
    batches = []
    total_loaded = 0

    for batch in test_loader:
        pc_labels = None
        if is_context_model:
            if len(batch) == 5:
                existing, missing, gt, pc, pc_labels = batch
            else:
                existing, missing, gt, pc = batch
        else:
            existing, missing, gt, _ = batch
            pc = None

        B = existing.size(0)
        if max_tiles is not None and (total_loaded + B) > max_tiles:
            keep = max_tiles - total_loaded
            if keep > 0:
                batches.append((
                    existing[:keep],
                    missing[:keep],
                    gt[:keep],
                    pc[:keep] if pc is not None else None,
                    pc_labels[:keep] if pc_labels is not None else None,
                ))
                total_loaded += keep
            break
        else:
            batches.append((existing, missing, gt, pc, pc_labels))
            total_loaded += B
            if max_tiles is not None and total_loaded >= max_tiles:
                break

    print(f"Evaluating on {total_loaded} tiles across {len(batches)} batch(es)...")

    # If shuffled context_mode: replace each tile's P_c (and paired labels) with another random tile (seeded)
    shuffled_pcs_all = None
    shuffled_lbl_all = None
    if is_context_model and context_mode == 'shuffled':
        all_pc_tensors = torch.cat([b[3] for b in batches], dim=0) # [total_loaded, N, 3] or [total_loaded, 3, N]
        rng_perm = np.random.RandomState(seed if seed is not None else 42)
        perm = rng_perm.permutation(total_loaded)
        if total_loaded > 1:
            for i in range(total_loaded):
                if perm[i] == i:
                    swap = (i + 1) % total_loaded
                    perm[i], perm[swap] = perm[swap], perm[i]
        shuffled_pcs_all = all_pc_tensors[perm]
        if use_semantic_labels:
            all_lbl_tensors = torch.cat([b[4] for b in batches], dim=0)
            shuffled_lbl_all = all_lbl_tensors[perm]

    # Seeded RNG for within-tile label shuffling (preserves class histogram, breaks geometry-label link)
    label_shuf_rng = np.random.default_rng(seed if seed is not None else 42)

    all_generations   = []
    all_references    = []
    saved_visuals     = []
    recon_cd_list     = []
    recon_emd_list    = []
    tmd_list          = []
    per_tile_records  = []

    start_time = time.time()
    sample_global_idx = 0
    tile_offset = 0

    print(f"Generating {k_variants} completions per test block...")
    with torch.no_grad():
        for batch_idx, (existing, missing, gt, pc, pc_labels) in enumerate(tqdm(batches, desc="Evaluating")):
            B = existing.size(0)
            existing = existing.to(device)
            missing  = missing.to(device)

            all_references.append(missing.cpu())

            # Prepare P_c conditioning according to context_mode
            if is_context_model:
                if context_mode == 'real':
                    pc_cond = pc.to(device) if pc is not None else None
                elif context_mode == 'zero':
                    pc_cond = torch.zeros_like(pc).to(device) if pc is not None else None
                elif context_mode == 'shuffled':
                    pc_cond = shuffled_pcs_all[tile_offset:tile_offset + B].to(device)
                else: # 'random'
                    pc_cond = torch.randn_like(pc).to(device) if pc is not None else None
            else:
                pc_cond = None

            # Prepare neighbor context labels according to label_mode
            if is_context_model and use_semantic_labels:
                if context_mode == 'shuffled' and shuffled_lbl_all is not None:
                    lbl_cond = shuffled_lbl_all[tile_offset:tile_offset + B].clone()
                else:
                    lbl_cond = pc_labels.clone()
                if label_mode == 'shuffled':
                    # Permute labels within each tile's context set (keeps class histogram)
                    for bi in range(B):
                        p_idx = label_shuf_rng.permutation(lbl_cond.size(1))
                        lbl_cond[bi] = lbl_cond[bi, p_idx]
                lbl_cond = lbl_cond.to(device)
            else:
                lbl_cond = None

            tile_offset += B

            # Generate k diverse completions
            batch_gens = []
            for j in range(k_variants):
                noise = torch.randn(B, train_cfg['random_encoder_output_size'], device=device) * noise_sigma
                if is_context_model:
                    if use_semantic_labels:
                        recon = model(existing, pm=None, pc=pc_cond, epoch=0, device=device, noise=noise, context_mode='true', pc_labels=lbl_cond)
                    else:
                        recon = model(existing, pm=None, pc=pc_cond, epoch=0, device=device, noise=noise, context_mode='true')
                else:
                    recon = model(existing, pm=None, epoch=0, device=device, noise=noise)
                recon_xyz = recon.permute(0, 2, 1)
                batch_gens.append(recon_xyz.cpu())

            batch_gens = torch.stack(batch_gens).transpose(0, 1) # [B, k, N, 3]
            all_generations.append(batch_gens)

            for idx in range(B):
                g_variants = batch_gens[idx].to(device) # [k, N, 3]
                ref_shape  = missing[idx].unsqueeze(0)  # [1, N, 3]

                # 1. CD
                cd_val = 0.0
                for g in g_variants:
                    cd_val += cd_loss_fn(g.unsqueeze(0), ref_shape).item()
                cd_mean = cd_val / k_variants
                recon_cd_list.append(cd_mean)

                # 2. EMD
                emd_val = 0.0
                for g in g_variants:
                    emd_batch = _sinkhorn_emd(g.unsqueeze(0), ref_shape)
                    emd_val += emd_batch.item()
                emd_mean = emd_val / k_variants
                recon_emd_list.append(emd_mean)

                # 3. TMD
                tmd_val = evaluator.compute_tmd(g_variants)
                tmd_list.append(tmd_val)

                # Identify tile and audit train/val neighbor status
                tile_path = test_loader.dataset.file_paths[sample_global_idx]
                tile_id = os.path.basename(tile_path)
                has_train_val = check_neighbor_train_val(tile_id, neighbor_map, train_files, TEST_SCENES)

                per_tile_records.append({
                    'tile_id': tile_id,
                    'CD': float(cd_mean),
                    'EMD': float(emd_mean),
                    'has_train_val_neighbor': bool(has_train_val),
                    'seed': seed,
                    'context_mode': context_mode,
                    'label_mode': label_mode,
                })

                # Export Top N Diverse 3D PLY & PNG Visuals
                if sample_global_idx < save_samples_count:
                    pe_np = existing[idx].cpu().numpy()
                    pm_np = missing[idx].cpu().numpy()
                    var_np = g_variants.cpu().numpy()

                    # Save PNG Visual
                    png_path = os.path.join(output_dir, 'eval_samples', f'sample_{sample_global_idx:02d}_variants.png')
                    _plot_variants_figure(pe_np, pm_np, var_np, png_path, sample_global_idx)

                    # Save PLY Files for 3D inspection
                    ply_dir = os.path.join(output_dir, 'eval_samples', f'sample_{sample_global_idx:02d}_ply')
                    _save_ply(os.path.join(ply_dir, 'pe_visible.ply'), pe_np)
                    _save_ply(os.path.join(ply_dir, 'pm_ground_truth.ply'), pm_np)
                    for vi in range(min(4, k_variants)):
                        _save_ply(os.path.join(ply_dir, f'variant_{vi+1}.ply'), var_np[vi])

                    saved_visuals.append(png_path)

                sample_global_idx += 1

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    generation_time = time.time() - start_time
    print(f"\nGenerative inference complete in {generation_time:.1f}s.")

    # Concat all samples
    all_generations = torch.cat(all_generations, dim=0) # [N_samples, k, 1024, 3]
    all_references  = torch.cat(all_references, dim=0)   # [N_samples, 1024, 3]

    print("\nComputing dataset-level MMD and JSD metrics...")
    flat_generations = all_generations.view(-1, cfg.get('n_points', 1024), 3)

    # 4. MMD
    print("  -> Calculating MMD-CD...")
    mmd_cd = evaluator.compute_mmd(flat_generations, all_references)

    # 5. JSD
    print("  -> Calculating JSD...")
    jsd_val = evaluator.compute_jsd(flat_generations, all_references)

    # Save per-tile results CSV
    with open(csv_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=[
            'tile_id', 'CD', 'EMD', 'has_train_val_neighbor', 'seed', 'context_mode', 'label_mode'
        ])
        writer.writeheader()
        for rec in per_tile_records:
            writer.writerow(rec)
    print(f"Per-tile results CSV ({len(per_tile_records)} tiles) saved to: {csv_path}")

    # Results Dictionary
    results = {
        'Reconstruction_CD' : float(np.mean(recon_cd_list)),
        'Reconstruction_EMD': float(np.mean(recon_emd_list)),
        'MMD_CD'            : float(mmd_cd),
        'TMD_Diversity'     : float(np.mean(tmd_list)),
        'JSD'               : float(jsd_val),
        'num_samples'       : len(recon_cd_list),
        'k_variants'        : k_variants,
        'noise_sigma'       : noise_sigma,
        'context_mode'      : context_mode,
        'label_mode'        : label_mode,
        'seed'              : seed,
        'best_val_epoch'    : checkpoint.get('epoch'),
        'best_val_loss'     : checkpoint.get('val_loss'),
    }

    print('\n' + '=' * 70)
    print('  EVALUATION SUMMARY RESULTS:')
    print('=' * 70)
    print(f'  Context Mode       : {context_mode}')
    print(f'  Seed               : {seed}')
    print(f'  Num Samples        : {results["num_samples"]}')
    print(f'  Reconstruction CD  : {results["Reconstruction_CD"]:.6f}')
    print(f'  Reconstruction EMD : {results["Reconstruction_EMD"]:.6f}')
    print(f'  MMD (Fidelity)     : {results["MMD_CD"]:.6f}')
    print(f'  TMD (Diversity)    : {results["TMD_Diversity"]:.6f}')
    print(f'  JSD (Distribution) : {results["JSD"]:.6f}')
    print('=' * 70)

    # Save to JSON
    with open(cfg['save_path'], 'w') as f:
        json.dump(results, f, indent=4)
    print(f"Summary JSON results saved to: {cfg['save_path']}")

    # Optional WandB Summary logging
    try:
        import wandb
        if wandb.run is not None:
            prefix = f'test_{context_mode}' if context_mode != 'real' else 'test'
            for k, v in results.items():
                if isinstance(v, (int, float)):
                    wandb.summary[f'{prefix}/{k}'] = v
            print("Logged test metrics to WandB summary.")
    except ImportError:
        pass

    return results


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Evaluate Point Cloud Completion Models on SensatUrban')
    parser.add_argument(
        '--config',
        type=str,
        default='context_hyperpocket.exp1_context_default',
        help=f'Configuration key to evaluate. Available: {list_available_configs()}'
    )
    parser.add_argument(
        '--checkpoint',
        type=str,
        default=None,
        help='Optional explicit path to checkpoint .pth file'
    )
    parser.add_argument(
        '--context_mode',
        type=str,
        default='real',
        choices=['real', 'shuffled', 'zero', 'true', 'zeros', 'random'],
        help="Context conditioning mode: 'real' (standard P_c), 'shuffled' (P_c from random tile), or 'zero' (zeros of same shape)"
    )
    parser.add_argument(
        '--label_mode',
        type=str,
        default=None,
        choices=['real', 'shuffled', 'none'],
        help="Semantic label mode for neighbor context points: 'real', 'shuffled' (within-tile permutation), or 'none' (only for non-label models)"
    )
    parser.add_argument(
        '--data_root',
        type=str,
        default=None,
        help='Optional override for dataset root directory'
    )
    parser.add_argument(
        '--split',
        type=str,
        default='test',
        help="Dataset split to evaluate (default: 'test')"
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=None,
        help='Random seed for reproducibility across cuts, resampling, and noise generation'
    )
    parser.add_argument(
        '--output_dir',
        type=str,
        default=None,
        help='Directory to save evaluation results and CSV (runs will not overwrite each other)'
    )
    parser.add_argument(
        '--max_tiles',
        type=int,
        default=None,
        help='Optional maximum number of test tiles to evaluate (e.g. 20 for fast tests)'
    )
    parser.add_argument(
        '--k_variants',
        type=int,
        default=10,
        help='Number of diverse completions per test block (default: 10)'
    )
    parser.add_argument(
        '--noise_sigma',
        type=float,
        default=0.05,
        help='Latent noise scale sigma (default: 0.05, matching Appendix C)'
    )
    parser.add_argument(
        '--batch_size',
        type=int,
        default=8,
        help='Batch size for evaluation inference (default: 8)'
    )
    args, unknown = parser.parse_known_args()

    selected_cfg = get_config(args.config)
    if args.checkpoint:
        selected_cfg['model_path'] = args.checkpoint
    selected_cfg['context_mode'] = args.context_mode
    if args.label_mode is not None:
        selected_cfg['label_mode'] = args.label_mode
    if args.data_root:
        selected_cfg['data_root'] = args.data_root
        nb_cand = os.path.join(args.data_root, 'neighbor_map.json')
        c_cand  = os.path.join(args.data_root, 'tile_centroids.json')
        if os.path.isfile(nb_cand):
            selected_cfg['neighbor_map_path'] = nb_cand
        if os.path.isfile(c_cand):
            selected_cfg['tile_centroids_path'] = c_cand
    selected_cfg['split'] = args.split
    if args.seed is not None:
        selected_cfg['seed'] = args.seed
    if args.output_dir:
        selected_cfg['output_dir'] = args.output_dir
    if args.max_tiles:
        selected_cfg['max_tiles'] = args.max_tiles
    selected_cfg['k_variants'] = args.k_variants
    selected_cfg['noise_sigma'] = args.noise_sigma
    selected_cfg['batch_size'] = args.batch_size

    print(f"\n[EVAL CONFIG] Loaded: '{args.config}'")
    print(f"  Context Mode      : {args.context_mode}")
    print(f"  Seed              : {args.seed}")
    print(f"  Max Tiles         : {args.max_tiles}")
    print(f"  Target Checkpoint : {selected_cfg.get('model_path')}")
    print(f"  Output Dir        : {selected_cfg.get('output_dir')}\n")

    run_evaluation(selected_cfg)
