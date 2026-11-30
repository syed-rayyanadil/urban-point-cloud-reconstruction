"""
train.py — HyperPocket VAE Training for SensatUrban Urban Point Cloud Completion.

Re-implements the HyperPocket architecture (Wu et al., 2020) in clean PyTorch
for training on the preprocessed SensatUrban urban point cloud dataset.

Architecture (faithful to original HyperPocket — Appendix C):
    - Real Encoder (Ee)     : Encodes visible Pe into a deterministic real_mu vector.
    - Random Encoder (Em)   : Encodes missing Pm into (z, mu, logvar) — VAE branch.
    - HyperNetwork          : Takes concat(z_random, real_mu) → generates weights
                              for the TargetNetwork.
    - TargetNetwork         : Layer sizes: 3, 32, 64, 128, 64, 3 (per Appendix C).

Loss Functions:
    - Reconstruction Loss   : Chamfer Distance (CD) between reconstructed & ground-truth Pm.
    - KL Divergence Loss    : Regularizes random encoder's latent distribution.

Paper Reference:
    Wu et al. (2020) "HyperPocket: Generative Point Cloud Completion"
    Appendix C — Implementation Details:
        - Target network: 3, 32, 64, 128, 64, 3
        - Adam optimizer: lr=0.0001, β1=0.9, β2=0.999
        - Progressive sphere normalization over 100 epochs
        - StepLR scheduler: step=41, γ=0.01
        - Latent vectors |ze| = |zm| = 128

Usage (Kaggle Notebook Cell):
    exec(open('train.py').read())
    # OR: %run train.py
"""

import os
import sys
import time
import json
import logging
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from datetime import datetime
from itertools import chain

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.cuda.amp import GradScaler, autocast

# Add repo path (for Kaggle: adjust if needed)
REPO_PATH = '/kaggle/working/urban-point-cloud-reconstruction'
if os.path.exists(REPO_PATH) and REPO_PATH not in sys.path:
    sys.path.insert(0, REPO_PATH)

from datasets.sensat_dataset import get_dataloader, SensatUrbanDataset
from datasets.context_sensat_dataset import get_context_dataloader, ContextSensatUrbanDataset
from utils.sensat_metrics import _ChamferLoss
from models.base_hyperpocket import HyperPocketModel
from models.context_hyperpocket import ContextHyperPocketModel
from configs import get_config, list_available_configs


# ==========================================
# Weights & Biases (WandB) Setup
# ==========================================
try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False
    print("[WARNING] wandb not installed. Run: pip install wandb")
    print("[WARNING] Training will continue without WandB logging.\n")

# Default configuration (loads 'base_hyperpocket.default')
CONFIG = get_config('base_hyperpocket.default')


# ==========================================
# LOGGING SETUP
# ==========================================
def setup_logging(log_dir):
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(log_dir, f'training_{datetime.now().strftime("%Y-%m-%d_%H-%M")}.log')
    logging.basicConfig(
        level    = logging.INFO,
        format   = '%(asctime)s | %(levelname)s | %(message)s',
        handlers = [
            logging.FileHandler(log_path),
            logging.StreamHandler(sys.stdout),
        ],
        force    = True,
    )
    return logging.getLogger(), log_path


# ==========================================
# EARLY STOPPING
# ==========================================
class EarlyStopping:
    """Early stopping that respects a minimum epoch threshold.

    Appendix C states training runs for at least 100 epochs
    (progressive normalization completes at epoch 100).
    Early stopping will NOT trigger before min_epoch.
    """
    def __init__(self, patience=30, min_epoch=100):
        self.patience    = patience
        self.min_epoch   = min_epoch
        self.best_loss   = float('inf')
        self.counter     = 0
        self.best_epoch  = 0

    def step(self, val_loss, epoch):
        """Returns True if training should stop."""
        if val_loss < self.best_loss:
            self.best_loss  = val_loss
            self.best_epoch = epoch
            self.counter    = 0
            return False

        self.counter += 1

        # Never stop before min_epoch
        if epoch < self.min_epoch:
            return False

        return self.counter >= self.patience

    def status_str(self):
        return f'patience {self.counter}/{self.patience} | best @ epoch {self.best_epoch}'


# ==========================================
# VISUALIZATION UTILITIES
# ==========================================
def plot_loss_curves(train_losses, val_losses, save_dir, epoch):
    """Plot and save training & validation loss curves."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.patch.set_facecolor('#1a1a2e')

    epochs    = list(range(1, len(train_losses) + 1))
    labels    = ['Total Loss', 'Chamfer CD Loss', 'KL Divergence']
    colors    = ['#7c4dff', '#00e5ff', '#ff6d00']
    val_color = '#ff4081'

    for i, (label, color) in enumerate(zip(labels, colors)):
        ax = axes[i]
        ax.set_facecolor('#0d0d1a')
        ax.plot(epochs, [l[i] for l in train_losses],
                color=color, linewidth=2, label=f'Train {label}')
        if val_losses and i == 0:
            val_ep = list(range(1, len(val_losses) + 1))
            ax.plot(val_ep, val_losses,
                    color=val_color, linewidth=2, linestyle='--', label='Val CD Loss')
        ax.set_title(label, color='white', fontsize=12)
        ax.set_xlabel('Epoch', color='#aaaaaa')
        ax.set_ylabel('Loss', color='#aaaaaa')
        ax.tick_params(colors='#aaaaaa')
        ax.legend(facecolor='#1a1a2e', labelcolor='white', fontsize=9)
        ax.grid(color='#333355', linestyle='--', alpha=0.4)
        for spine in ax.spines.values():
            spine.set_edgecolor('#333355')

    fig.suptitle(f'HyperPocket VAE — Training Progress (Epoch {epoch})',
                 color='white', fontsize=14, fontweight='bold')
    plt.tight_layout()
    path = os.path.join(save_dir, 'loss_curves.png')
    plt.savefig(path, dpi=120, bbox_inches='tight', facecolor='#1a1a2e')
    plt.close(fig)
    return path


def plot_reconstruction_sample(existing_np, gt_np, recon_np, save_dir, epoch, sample_idx=0):
    """Plot 3-panel 3D scatter: Existing Pe | Ground-Truth Pm | Reconstructed Pm."""
    fig = plt.figure(figsize=(21, 6))
    fig.patch.set_facecolor('#1a1a2e')

    panels = [
        (existing_np, 'Existing (Pe)\n[Visible Context]',   'winter'),
        (gt_np,       'Ground Truth (Pm)\n[Missing Target]', 'plasma'),
        (recon_np,    'Reconstructed Pm\n[Model Output]',   'autumn'),
    ]

    for col, (pts, title, cmap) in enumerate(panels):
        ax = fig.add_subplot(1, 3, col + 1, projection='3d')
        ax.set_facecolor('#0d0d1a')

        # Handle shape [3, N] → [N, 3]
        if pts.ndim == 2 and pts.shape[0] == 3:
            pts = pts.T

        ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2],
                   c=pts[:, 2], cmap=cmap, s=1.5, alpha=0.85, depthshade=True)
        ax.set_title(title, color='white', fontsize=10, pad=8)
        ax.set_xlim([-1, 1]); ax.set_ylim([-1, 1]); ax.set_zlim([-1, 1])
        ax.tick_params(colors='#aaaaaa', labelsize=6)
        ax.set_xlabel('X', color='#aaaaaa', fontsize=7)
        ax.set_ylabel('Y', color='#aaaaaa', fontsize=7)
        ax.set_zlabel('Z', color='#aaaaaa', fontsize=7)
        for pane in [ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane]:
            pane.fill = False
            pane.set_edgecolor('#333355')

    fig.suptitle(f'Reconstruction Sample — Epoch {epoch} | Sample {sample_idx}',
                 color='white', fontsize=13, fontweight='bold', y=1.01)
    plt.tight_layout()
    path = os.path.join(save_dir, 'reconstruction_sample.png')
    plt.savefig(path, dpi=120, bbox_inches='tight', facecolor='#1a1a2e')
    plt.close(fig)
    return path


# ==========================================
# TRAINING EPOCH LOOP
# ==========================================
def train_epoch(epoch, model, optimizer, loader, device, cd_loss_fn, cfg, log, scaler=None, is_context_model=False):
    model.train()
    total_loss = total_cd = total_kl = 0.0
    n_batches  = len(loader)
    use_amp    = scaler is not None

    latest_existing = latest_gt = latest_recon = None

    for batch_idx, batch in enumerate(loader, 1):
        pc_labels = None
        if is_context_model:
            if len(batch) == 5:
                existing, missing, gt, pc, pc_labels = batch
                pc_labels = pc_labels.to(device)
            else:
                existing, missing, gt, pc = batch
            existing = existing.to(device)   # [B, N, 3]
            missing  = missing.to(device)    # [B, N, 3]
            gt       = gt.to(device)         # [B, N, 3]
            if pc is not None:
                pc = pc.to(device)
        else:
            existing, missing, gt, _ = batch
            existing = existing.to(device)   # [B, N, 3]
            missing  = missing.to(device)    # [B, N, 3]
            gt       = gt.to(device)         # [B, N, 3]
            pc       = None

        optimizer.zero_grad()

        # ---- Forward pass (AMP autocast if enabled) ----
        with autocast(enabled=use_amp):
            if is_context_model:
                if pc_labels is not None:
                    reconstruction, mu, logvar = model(existing, missing, pc=pc, epoch=epoch, device=device, pc_labels=pc_labels)
                else:
                    reconstruction, mu, logvar = model(existing, missing, pc=pc, epoch=epoch, device=device)
            else:
                reconstruction, mu, logvar = model(existing, missing, epoch, device)

            # reconstruction: [B, 3, N] — permute to [B, N, 3] for Chamfer Loss
            recon_for_loss = reconstruction.permute(0, 2, 1)  # [B, N, 3]

            # 1. Chamfer Reconstruction Loss (loss_coef * CD)
            loss_cd  = cfg['loss_coef'] * torch.mean(cd_loss_fn(gt, recon_for_loss))

            # Compute effective KL weight (support optional beta-annealing schedule)
            if cfg.get('kl_anneal', False):
                warmup_epoch = cfg.get('kl_anneal_warmup', 15)
                end_epoch    = cfg.get('kl_anneal_end', 40)
                target_beta  = cfg.get('kl_weight', 0.001)
                if epoch <= warmup_epoch:
                    current_beta = 0.0
                elif epoch <= end_epoch:
                    current_beta = target_beta * (epoch - warmup_epoch) / max(1, end_epoch - warmup_epoch)
                else:
                    current_beta = target_beta
            else:
                current_beta = cfg.get('kl_weight', 1.0)

            # 2. KL Divergence: 0.5 * sum(exp(logvar) + mu^2 - 1 - logvar) / B
            loss_kl  = current_beta * 0.5 * (
                torch.exp(logvar) + torch.square(mu) - 1 - logvar
            ).sum() / existing.size(0)

            loss = loss_cd + loss_kl

        # ---- Backward pass (AMP scaled if enabled) ----
        if use_amp:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        total_loss += loss.item()
        total_cd   += loss_cd.item()
        total_kl   += loss_kl.item()

        if batch_idx % max(1, n_batches // 5) == 0:
            log.info(f'  Epoch [{epoch}] Batch [{batch_idx}/{n_batches}] '
                     f'Loss={loss.item():.4f} CD={loss_cd.item():.4f} KL={loss_kl.item():.4f}')

        # Save last batch for visualization
        latest_existing = existing.detach().cpu().numpy()
        latest_gt       = gt.detach().cpu().numpy()
        latest_recon    = reconstruction.detach().cpu().numpy()

    avg_loss = total_loss / n_batches
    avg_cd   = total_cd   / n_batches
    avg_kl   = total_kl   / n_batches

    return avg_loss, avg_cd, avg_kl, latest_existing, latest_gt, latest_recon


# ==========================================
# VALIDATION EPOCH LOOP
# ==========================================
def val_epoch(model, loader, device, cd_loss_fn, cfg, is_context_model=False, use_amp=False):
    model.eval()
    total_cd = 0.0

    with torch.no_grad():
        for batch_idx, batch in enumerate(loader, 1):
            pc_labels = None
            if is_context_model:
                if len(batch) == 5:
                    existing, missing, gt, pc, pc_labels = batch
                    pc_labels = pc_labels.to(device)
                else:
                    existing, missing, gt, pc = batch
                existing = existing.to(device)
                missing  = missing.to(device)
                gt       = gt.to(device)
                if pc is not None:
                    pc = pc.to(device)
            else:
                existing, missing, gt, _ = batch
                existing = existing.to(device)
                missing  = missing.to(device)
                gt       = gt.to(device)
                pc       = None

            with autocast(enabled=use_amp):
                if is_context_model:
                    if pc_labels is not None:
                        reconstruction = model(existing, missing, pc=pc, epoch=0, device=device, pc_labels=pc_labels)
                    else:
                        reconstruction = model(existing, missing, pc=pc, epoch=0, device=device)
                else:
                    reconstruction = model(existing, missing, 0, device)

                recon_for_loss = reconstruction.permute(0, 2, 1)
                loss_cd = cfg['loss_coef'] * torch.mean(cd_loss_fn(gt, recon_for_loss))

            total_cd += loss_cd.item()

    return total_cd / batch_idx


# ==========================================
# MAIN TRAINING PIPELINE
# ==========================================
def train(cfg=CONFIG):
    os.makedirs(cfg['save_dir'], exist_ok=True)
    os.makedirs(cfg['plot_dir'], exist_ok=True)

    log, log_path = setup_logging(cfg['log_dir'])

    if cfg.get('seed') is not None:
        import random as _random
        _seed = int(cfg['seed'])
        _random.seed(_seed)
        np.random.seed(_seed)
        torch.manual_seed(_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(_seed)
        log.info(f'  Fixed Seed     : {_seed}')

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True

    is_context_model = (
        cfg.get('model_name') == 'context_hyperpocket'
        or cfg.get('use_context', False)
    )

    # ---- WandB Init ----
    use_wandb = cfg.get('use_wandb', True) and WANDB_AVAILABLE
    if use_wandb:
        run_name = cfg.get('wandb_run_name') or f'HP-SensatUrban-{datetime.now().strftime("%m%d-%H%M")}'
        wandb.init(
            project = cfg['wandb_project'],
            name    = run_name,
            config  = cfg,
        )
        log.info(f'  WandB         : ✓ Enabled — project={cfg["wandb_project"]}, run={run_name}')
    else:
        log.info(f'  WandB         : ✗ Disabled')

    log.info('=' * 70)
    log.info(f'  Model Architecture: {"ContextHyperPocket (Context-Aware)" if is_context_model else "HyperPocket (Baseline)"}')
    log.info('  Configuration aligned with Wu et al. (2020) Appendix C')
    log.info('=' * 70)
    log.info(f'  Device         : {device} ({gpu_name})')
    if torch.cuda.is_available():
        log.info(f'  cuDNN Benchmark: ✓ Enabled (Optimal convolution algorithms)')
    use_amp_enabled = torch.cuda.is_available() and cfg.get('use_amp', True)
    log.info(f'  AMP (FP16)     : {"✓ Enabled (Tensor Core acceleration active)" if use_amp_enabled else "✗ Disabled (FP32)"}')
    log.info(f'  Data Root      : {cfg["data_root"]}')
    log.info(f'  Epochs         : {cfg["epochs"]}')
    log.info(f'  Batch Size     : {cfg["batch_size"]}')
    log.info(f'  Learning Rate  : {cfg["learning_rate"]} (β1={cfg["adam_beta1"]}, β2={cfg["adam_beta2"]})')
    log.info(f'  Loss Coef (CD) : {cfg["loss_coef"]}')
    log.info(f'  KL Weight      : {cfg["kl_weight"]}')
    if is_context_model:
        log.info(f'  Latent Dim     : |zm|={cfg.get("random_encoder_output_size", 128)} + '
                 f'|ze|={cfg.get("real_encoder_output_size", 128)} + '
                 f'|zc|={cfg.get("context_encoder_output_size", 128)} = {cfg["latent_dim"]}')
        log.info(f'  Context Map    : {cfg.get("neighbor_map_path", "datasets/neighbor_map.json")}')
    else:
        log.info(f'  Latent Dim     : |zm|={cfg["random_encoder_output_size"]} + '
                 f'|ze|={cfg["real_encoder_output_size"]} = {cfg["latent_dim"]}')
    log.info(f'  TargetNet Arch : 3 → {cfg["target_network_layers"]} → 3  (per Appendix C)')
    log.info(f'  Scheduler      : StepLR(step={cfg["scheduler_step_size"]}, γ={cfg["scheduler_gamma"]})')
    log.info(f'  Prog. Norm     : {cfg["progressive_norm_epochs"]} epochs')
    log.info(f'  Early Stopping : patience={cfg["early_stopping_patience"]}, '
             f'min_epoch={cfg["early_stopping_min_epoch"]}')
    log.info(f'  Experiment Dir : {cfg.get("exp_dir", "N/A")}')
    log.info(f'  Checkpoints    : {cfg["save_dir"]}')
    log.info(f'  Plots Dir      : {cfg["plot_dir"]}')
    log.info(f'  Log File       : {log_path}')
    log.info('=' * 70)

    # Save config to JSON for reproducibility
    with open(os.path.join(cfg['save_dir'], 'run_config.json'), 'w') as f:
        json.dump(cfg, f, indent=2)

    # ---- Dataset & DataLoaders ----
    if is_context_model:
        neighbor_map_path = cfg.get('neighbor_map_path', 'datasets/neighbor_map.json')
        tile_centroids_path = cfg.get('tile_centroids_path', 'datasets/tile_centroids.json')
        use_semantic_labels = bool(cfg.get('use_semantic_labels', False))
        val_split = cfg.get('val_split', 'test')

        train_loader = get_context_dataloader(
            split              = 'train',
            data_root          = cfg['data_root'],
            batch_size         = cfg['batch_size'],
            num_workers        = cfg['num_workers'],
            as_tuple           = True,
            neighbor_map_path  = neighbor_map_path,
            tile_centroids_path= tile_centroids_path,
            use_semantic_labels= use_semantic_labels,
        )

        val_loader = get_context_dataloader(
            split              = val_split,
            data_root          = cfg['data_root'],
            batch_size         = cfg['batch_size'],
            n_points           = cfg['n_points'],
            num_workers        = cfg['num_workers'],
            as_tuple           = True,
            neighbor_map_path  = neighbor_map_path,
            tile_centroids_path= tile_centroids_path,
            use_semantic_labels= use_semantic_labels,
        )
        log.info(f'  Val Split      : {val_split} | Semantic Labels: {use_semantic_labels}')
    else:
        train_loader = get_dataloader(
            split       = 'train',
            data_root   = cfg['data_root'],
            batch_size  = cfg['batch_size'],
            num_workers = cfg['num_workers'],
            as_tuple    = True,
        )

        test_dataset = SensatUrbanDataset(
            split     = 'test',
            data_root = cfg['data_root'],
            n_points  = cfg['n_points'],
        )
        val_loader = DataLoader(
            test_dataset,
            batch_size  = cfg['batch_size'],
            shuffle     = False,
            num_workers = cfg['num_workers'],
            pin_memory  = True,
            drop_last   = False,
            collate_fn  = lambda batch: (
                torch.stack([b['Pe']     for b in batch]),
                torch.stack([b['Pm']     for b in batch]),
                torch.stack([b['Target'] for b in batch]),
                None
            )
        )

    log.info(f'  Train batches  : {len(train_loader)}')
    log.info(f'  Val batches    : {len(val_loader)}')

    # ---- Model ----
    model_cfg = {**cfg, 'n_points': cfg['n_points']}
    if is_context_model:
        model = ContextHyperPocketModel(model_cfg).to(device)
    else:
        model = HyperPocketModel(model_cfg).to(device)
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log.info(f'  Model Params   : {total_params:,}')

    if use_wandb:
        wandb.config.update({'total_params': total_params})

    # ---- Optimizer (Appendix C: Adam, lr=0.0001, β1=0.9, β2=0.999) ----
    optimizer = optim.Adam(
        model.parameters(),
        lr    = cfg['learning_rate'],
        betas = (cfg['adam_beta1'], cfg['adam_beta2']),
    )

    # ---- Scheduler (Appendix C: StepLR, step=41, γ=0.01) ----
    scheduler = optim.lr_scheduler.StepLR(
        optimizer,
        step_size = cfg['scheduler_step_size'],
        gamma     = cfg['scheduler_gamma'],
    )

    # ---- Loss Function ----
    cd_loss_fn = _ChamferLoss().to(device)

    # ---- AMP (Automatic Mixed Precision) ----
    # Enabled on CUDA only. Speeds up T4/V100 training ~30-40% with no quality change.
    use_amp = torch.cuda.is_available() and cfg.get('use_amp', True)
    scaler  = GradScaler() if use_amp else None
    log.info(f'  AMP (Mixed Precision): {"✓ Enabled (FP16)" if use_amp else "✗ Disabled (FP32)"}')

    # ---- Early Stopping ----
    early_stopper = EarlyStopping(
        patience  = cfg['early_stopping_patience'],
        min_epoch = cfg['early_stopping_min_epoch'],
    )

    # ---- Training History ----
    train_losses = []   # List of [total, cd, kl] per epoch
    val_losses   = []   # List of val_cd per epoch
    best_val_loss = float('inf')

    log.info('\n  Starting Training...\n')

    for epoch in range(1, cfg['epochs'] + 1):
        epoch_start = time.time()

        # --- Train ---
        avg_loss, avg_cd, avg_kl, ex_np, gt_np, rec_np = train_epoch(
            epoch, model, optimizer, train_loader, device, cd_loss_fn, cfg, log,
            scaler           = scaler,
            is_context_model = is_context_model
        )
        train_losses.append([avg_loss, avg_cd, avg_kl])
        scheduler.step()

        epoch_time = time.time() - epoch_start
        current_lr = scheduler.get_last_lr()[0]

        log.info(
            f'Epoch [{epoch:03d}/{cfg["epochs"]}] '
            f'Train → Total: {avg_loss:.5f} | CD: {avg_cd:.5f} | KL: {avg_kl:.5f} | '
            f'LR: {current_lr:.2e} | '
            f'Time: {epoch_time:.1f}s'
        )

        # --- Validation ---
        val_cd = val_epoch(
            model, val_loader, device, cd_loss_fn, cfg,
            is_context_model = is_context_model,
            use_amp          = use_amp
        )
        val_losses.append(val_cd)
        is_best = val_cd < best_val_loss

        if is_best:
            best_val_loss = val_cd
            torch.save({
                'epoch'      : epoch,
                'model_state': model.state_dict(),
                'optim_state': optimizer.state_dict(),
                'sched_state': scheduler.state_dict(),
                'val_loss'   : val_cd,
                'config'     : cfg,
            }, os.path.join(cfg['save_dir'], 'best_model.pth'))


        log.info(
            f'Epoch [{epoch:03d}/{cfg["epochs"]}] '
            f'Val  → CD: {val_cd:.5f} | Best Val CD: {best_val_loss:.5f}'
            + (' ← NEW BEST ✓' if is_best else '')
            + f' | EarlyStop: {early_stopper.status_str()}'
        )

        # --- WandB Logging ---
        if use_wandb:
            wandb_log = {
                'epoch'          : epoch,
                'train/total_loss': avg_loss,
                'train/cd_loss'  : avg_cd,
                'train/kl_loss'  : avg_kl,
                'val/cd_loss'    : val_cd,
                'val/best_cd'    : best_val_loss,
                'learning_rate'  : current_lr,
                'early_stop/patience_counter': early_stopper.counter,
            }
            wandb.log(wandb_log, step=epoch)

        # --- Save Latest Checkpoint (Overwritten each epoch for crash recovery, saving disk space) ---
        latest_ckpt_path = os.path.join(cfg['save_dir'], 'latest_model.pth')
        torch.save({
            'epoch'      : epoch,
            'model_state': model.state_dict(),
            'optim_state': optimizer.state_dict(),
            'sched_state': scheduler.state_dict(),
            'val_loss'   : val_cd,
            'config'     : cfg,
        }, latest_ckpt_path)

        # --- Save Visualizations ---
        if epoch % cfg['save_freq'] == 0 or epoch == 1:
            # Loss curves
            loss_plot = plot_loss_curves(train_losses, val_losses, cfg['plot_dir'], epoch)
            log.info(f'  Loss curve saved: {loss_plot}')

            # Reconstruction sample (first item in last batch)
            if ex_np is not None:
                recon_plot = plot_reconstruction_sample(
                    ex_np[0], gt_np[0], rec_np[0], cfg['plot_dir'], epoch, sample_idx=0
                )
                log.info(f'  Reconstruction plot saved: {recon_plot}')

            # Log images to WandB
            if use_wandb:
                wandb.log({
                    'plots/loss_curves': wandb.Image(loss_plot),
                    'plots/reconstruction': wandb.Image(recon_plot) if ex_np is not None else None,
                }, step=epoch)

        log.info('')  # Blank line between epochs for readability

        # --- Early Stopping Check ---
        should_stop = early_stopper.step(val_cd, epoch)
        if should_stop:
            log.info('=' * 70)
            log.info(f'  EARLY STOPPING triggered at epoch {epoch}!')
            log.info(f'  Val CD has not improved for {early_stopper.patience} epochs '
                     f'(best was at epoch {early_stopper.best_epoch}).')
            log.info('=' * 70)
            if use_wandb:
                wandb.log({'early_stopped_at_epoch': epoch}, step=epoch)
            break

    log.info('=' * 70)
    log.info(f'  Training Complete!')
    log.info(f'  Total Epochs Trained    : {epoch}')
    log.info(f'  Best Validation CD Loss : {best_val_loss:.5f} (epoch {early_stopper.best_epoch})')
    log.info(f'  Best model saved at     : {os.path.join(cfg["save_dir"], "best_model.pth")}')
    log.info(f'  Plots saved at          : {cfg["plot_dir"]}')
    log.info('=' * 70)

    # --- WandB Finish ---
    if use_wandb:
        wandb.finish()

    return model, train_losses, val_losses


# ==========================================
# ENTRY POINT
# ==========================================
if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Train Point Cloud Completion Models on SensatUrban')
    parser.add_argument(
        '--config',
        type=str,
        default='base_hyperpocket.default',
        help=f'Configuration key to run. Available: {list_available_configs()}'
    )
    parser.add_argument('--data_root', type=str, default=None, help='Optional override for dataset root directory')
    parser.add_argument('--epochs', type=int, default=None, help='Optional override for number of epochs')
    parser.add_argument('--save_dir', type=str, default=None, help='Optional override for output experiment directory')
    parser.add_argument('--num_workers', type=int, default=None, help='Optional override for DataLoader num_workers')
    parser.add_argument('--seed', type=int, default=None, help='Optional override for random seed')
    parser.add_argument('--val_split', type=str, default=None, help='Optional override for validation split name')
    parser.add_argument('--no_wandb', action='store_true', help='Disable WandB logging')
    args, unknown = parser.parse_known_args()

    selected_cfg = get_config(args.config)
    if args.data_root:
        selected_cfg['data_root'] = args.data_root
        nb_cand = os.path.join(args.data_root, 'neighbor_map.json')
        c_cand  = os.path.join(args.data_root, 'tile_centroids.json')
        if os.path.isfile(nb_cand):
            selected_cfg['neighbor_map_path'] = nb_cand
        if os.path.isfile(c_cand):
            selected_cfg['tile_centroids_path'] = c_cand
    if args.epochs is not None:
        selected_cfg['epochs'] = args.epochs
    if args.save_dir:
        selected_cfg['exp_dir']  = args.save_dir
        selected_cfg['save_dir'] = os.path.join(args.save_dir, 'checkpoints')
        selected_cfg['log_dir']  = os.path.join(args.save_dir, 'logs')
        selected_cfg['plot_dir'] = os.path.join(args.save_dir, 'plots')
    if args.num_workers is not None:
        selected_cfg['num_workers'] = args.num_workers
    if args.seed is not None:
        selected_cfg['seed'] = args.seed
    if args.val_split:
        selected_cfg['val_split'] = args.val_split
    if args.no_wandb:
        selected_cfg['use_wandb'] = False

    print(f"\n[CONFIG] Loaded: '{args.config}' (WandB run: {selected_cfg.get('wandb_run_name')})\n")
    train(selected_cfg)
