# Grid search over (learning_rate, weight_decay) for PathMNIST Segmentation
# Save this next to segmentation_main.py and run:
#   python grid_search_segmentation.py
import sys, os
print("PYTHON EXECUTABLE:", sys.executable)

EXPECTED_PY = "/opt/miniconda3/envs/cph100_project2/bin/python"  # e.g., "/Users/aaronyan/.venv/bin/python"

def _same(a, b):
    try:
        return os.path.samefile(a, b)
    except Exception:
        return os.path.realpath(a) == os.path.realpath(b)

if os.path.exists(EXPECTED_PY) and not _same(sys.executable, EXPECTED_PY):
    print(f"[info] Re-launching with: {EXPECTED_PY}")
    os.execv(EXPECTED_PY, [EXPECTED_PY] + sys.argv)

import random
import numpy as np
import matplotlib.pyplot as plt

# Prevent local files from shadowing real packages (common cause of import errors).
for name in ("torch.py", "torch", "torchvision.py", "torchvision",
             "numpy.py", "pandas.py", "medmnist.py", "sklearn.py"):
    if os.path.exists(os.path.join(os.path.dirname(__file__), name)):
        raise RuntimeError(f"Local '{name}' shadows a real package. Rename it and clear __pycache__/.")

import torch
from torchvision import transforms  # remove if unused

# Reproducibility
def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

set_seed(42)

from synthetic_data import create_box_dataloaders
from segmentation_models import get_segmentation_model, count_parameters
from segmentation_train import train_segmentation_model

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

import time, random

# Make sure we can import your project helpers
HERE = os.path.dirname(__file__)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

# ---- search space (tweak as you like) ----
LR_GRID = [1e-2, 3e-3, 1e-3, 3e-4, 1e-4]
WD_GRID = [0.0, 1e-4, 1e-3, 1e-2]

# short proxy training so grid runs quickly
EPOCHS_PROXY = 6            # small, just to rank configs
MAX_STEPS_PROXY = 100       # cap steps per epoch to speed up
# If you want full epochs during search, set MAX_STEPS_PROXY = None

# If your dataloader factory accepts batch_size, expose it here.
# Otherwise, set to None and the call below will ignore it.
BATCH_SIZE = 128

# Model to test (options: 'mlp', 'cnn', 'unet')
MODEL_NAME = 'cnn'  # Change this to test different models
IN_CHANNELS = 3
OUT_CHANNELS = 1

def run_trial(lr: float, weight_decay: float) -> dict:
    """Train a fresh segmentation model briefly and return its full history."""
    set_seed(42)  # same seed for fair comparison

    # Build loaders (handle both signatures: with or without batch_size)
    try:
        train_loader, val_loader, *_ = create_box_dataloaders(
            batch_size=BATCH_SIZE, num_workers=0, data_root="./proj_data"
        )
    except TypeError:
        train_loader, val_loader = create_box_dataloaders()

    model = get_segmentation_model(
        model_name=MODEL_NAME, in_channels=IN_CHANNELS, out_channels=OUT_CHANNELS
    )

    print(f"  Model: {MODEL_NAME}, Parameters: {count_parameters(model):,}")

    history = train_segmentation_model(
        model,
        train_loader,
        val_loader,
        epochs=EPOCHS_PROXY,
        learning_rate=lr,
        weight_decay=weight_decay,
        max_steps_per_epoch=MAX_STEPS_PROXY,
    )

    # Get complete validation history (mirror classification template naming)
    val_iou_hist  = history.get("val_iou", [])
    val_loss_hist = history.get("val_loss", [])
    train_iou_hist  = history.get("train_iou", [])   # might be empty if not recorded
    train_loss_hist = history.get("train_loss", [])  # might be empty if not recorded

    best_val_iou   = max(val_iou_hist) if val_iou_hist else 0.0
    final_val_iou  = val_iou_hist[-1] if val_iou_hist else 0.0
    best_val_loss  = min(val_loss_hist) if val_loss_hist else float('inf')
    final_val_loss = val_loss_hist[-1] if val_loss_hist else float('inf')

    return {
        "lr": lr,
        "weight_decay": weight_decay,
        "best_val_iou": float(best_val_iou),
        "final_val_iou": float(final_val_iou),
        "best_val_loss": float(best_val_loss),
        "final_val_loss": float(final_val_loss),
        # Store full histories
        "val_iou_history": val_iou_hist,
        "val_loss_history": val_loss_hist,
        "train_iou_history": train_iou_hist,
        "train_loss_history": train_loss_hist,
    }

def plot_results(results, model_name):
    """
    Create plots showing validation loss vs learning rate for each weight decay.
    Also create plots for validation IoU (accuracy analogue for segmentation).
    """
    # Organize results by weight decay
    wd_groups = {}
    for r in results:
        wd = r['weight_decay']
        wd_groups.setdefault(wd, []).append(r)

    # Sort each group by learning rate
    for wd in wd_groups:
        wd_groups[wd].sort(key=lambda x: x['lr'])

    # Create figure with 2 subplots (match classification style)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))

    # Plot 1: Validation Loss vs Learning Rate (final)
    for wd in sorted(wd_groups.keys()):
        group = wd_groups[wd]
        lrs = [r['lr'] for r in group]
        final_losses = [r['final_val_loss'] for r in group]
        label = f"WD={wd:g}" if wd != 0 else "WD=0.0"
        ax1.plot(lrs, final_losses, marker='o', label=label, linewidth=2, markersize=8)

    ax1.set_xlabel('Learning Rate', fontsize=12)
    ax1.set_ylabel('Final Validation Loss', fontsize=12)
    ax1.set_title(f'{model_name.upper()} Segmentation: Val Loss vs LR', fontsize=14, fontweight='bold')
    ax1.set_xscale('log')
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=10)

    # Plot 2: Validation IoU vs Learning Rate (final)
    for wd in sorted(wd_groups.keys()):
        group = wd_groups[wd]
        lrs = [r['lr'] for r in group]
        final_ious = [r['final_val_iou'] for r in group]
        label = f"WD={wd:g}" if wd != 0 else "WD=0.0"
        ax2.plot(lrs, final_ious, marker='o', label=label, linewidth=2, markersize=8)

    ax2.set_xlabel('Learning Rate', fontsize=12)
    ax2.set_ylabel('Final Validation IoU', fontsize=12)
    ax2.set_title(f'{model_name.upper()} Segmentation: Val IoU vs LR', fontsize=14, fontweight='bold')
    ax2.set_xscale('log')
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=10)

    plt.tight_layout()

    # Save figure
    filename = f'grid_search_results_{model_name}_segmentation.png'
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    print(f"\nPlot saved to {filename}")
    plt.show()

    # Create additional plot showing training curves for best config
    best_result = max(results, key=lambda r: r['best_val_iou'])
    plot_training_curves(best_result, model_name)

def plot_training_curves(result, model_name):
    """Plot training curves for a specific configuration (mirrors classification style)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))

    epochs = list(range(1, max(len(result.get('train_loss_history', [])),
                               len(result.get('val_loss_history', []))) + 1))

    # Plot 1: Loss curves
    if result.get('train_loss_history'):
        ax1.plot(epochs, result['train_loss_history'], label='Train Loss', marker='o', linewidth=2)
    if result.get('val_loss_history'):
        ax1.plot(epochs, result['val_loss_history'], label='Val Loss', marker='s', linewidth=2)
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Loss', fontsize=12)
    ax1.set_title(f'Best Config: LR={result["lr"]:g}, WD={result["weight_decay"]:g}',
                  fontsize=14, fontweight='bold')
    ax1.legend(fontsize=11)
    ax1.grid(True, alpha=0.3)

    # Plot 2: IoU curves (if train IoU available)
    if result.get('train_iou_history'):
        ax2.plot(epochs, result['train_iou_history'], label='Train IoU', marker='o', linewidth=2)
    if result.get('val_iou_history'):
        ax2.plot(epochs, result['val_iou_history'], label='Val IoU', marker='s', linewidth=2)
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('IoU', fontsize=12)
    ax2.set_title(f'Best Config: LR={result["lr"]:g}, WD={result["weight_decay"]:g}',
                  fontsize=14, fontweight='bold')
    ax2.legend(fontsize=11)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()

    filename = f'best_config_curves_{model_name}_segmentation.png'
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    print(f"Training curves saved to {filename}")
    plt.show()

def main():
    results = []
    total = len(LR_GRID) * len(WD_GRID)
    i = 0
    start = time.time()

    print(f"Running grid search for {MODEL_NAME.upper()} segmentation model over {total} configs...")
    print(f"LRs: {LR_GRID}")
    print(f"WDs: {WD_GRID}")
    print(f"Epochs per trial: {EPOCHS_PROXY}, Max steps per epoch: {MAX_STEPS_PROXY}\n")

    for wd in WD_GRID:
        for lr in LR_GRID:
            i += 1
            print(f"[{i}/{total}] lr={lr:g}, weight_decay={wd:g}")
            trial = run_trial(lr, wd)
            print(f"  -> best_val_iou={trial['best_val_iou']:.4f}, "
                  f"final_val_iou={trial['final_val_iou']:.4f}, "
                  f"best_val_loss={trial['best_val_loss']:.4f}\n")
            results.append(trial)

    # sort by best validation IoU (desc)
    results.sort(key=lambda r: r["best_val_iou"], reverse=True)

    print("==== Top configs (by best val IoU) ====")
    topk = min(5, len(results))
    for j in range(topk):
        r = results[j]
        print(f"{j+1:>2}. lr={r['lr']:g}, wd={r['weight_decay']:g} | "
              f"best_val_iou={r['best_val_iou']:.4f}, "
              f"final_val_iou={r['final_val_iou']:.4f}, "
              f"best_val_loss={r['best_val_loss']:.4f}")

    best = results[0]
    elapsed = time.time() - start
    print(f"\nBest config for {MODEL_NAME.upper()}: "
          f"lr={best['lr']:g}, weight_decay={best['weight_decay']:g} "
          f"(best_val_iou={best['best_val_iou']:.4f})")
    print(f"Grid search took {elapsed/60:.1f} min")

    # Save results to file (JSON)
    try:
        import json
        results_file = f"grid_search_results_{MODEL_NAME}_segmentation.json"
        # Convert results to JSON-serializable format
        results_to_save = []
        for r in results:
            r_copy = r.copy()
            for key in ['val_iou_history', 'val_loss_history', 'train_iou_history', 'train_loss_history']:
                if key in r_copy and hasattr(r_copy[key], 'tolist'):
                    r_copy[key] = r_copy[key].tolist()
            results_to_save.append(r_copy)

        with open(results_file, 'w') as f:
            json.dump(results_to_save, f, indent=2)
        print(f"\nResults saved to {results_file}")
    except Exception as e:
        print(f"Could not save results: {e}")

    # Generate plots
    print("\nGenerating plots...")
    plot_results(results, MODEL_NAME)

    print("\n(Optional) show how to kick off a final long run with the winner:")
    print(f"  python segmentation_main.py --model_name {MODEL_NAME} "
          f"--learning_rate {best['lr']} --weight_decay {best['weight_decay']} "
          f"--num_epochs 25 --full-epochs")

if __name__ == "__main__":
    main()
