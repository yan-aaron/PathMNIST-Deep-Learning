"""
Main script for PathMNIST classification (Part 1).
Students should implement the TODO sections to achieve >99% accuracy.
"""
import sys, os
print("PYTHON EXECUTABLE:", sys.executable)

EXPECTED_PY = "/opt/miniconda3/envs/cph100_project2/bin/python" # e.g., "/Users/aaronyan/.venv/bin/python"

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

from classification_dataset import create_pathmnist_dataloaders
from classification_models import get_model, count_parameters
from classification_train import train_model


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def main(args):
    print("=== CPH 100A Project 2 - Part 1: PathMNIST Classification ===")
    
    # Load data
    print("Loading PathMNIST dataset...")
    train_loader, val_loader, num_classes = create_pathmnist_dataloaders(
        batch_size=32,
        num_workers=0,
        data_root='./proj_data'
    )
    
    print(f"\nCreating {args.model_name} model...")
    model = get_model(args.model_name, num_classes=num_classes)
    
    print(f"Model parameters: {count_parameters(model):,}")
    
    print(f"\nTraining {args.model_name} model...")
    try:
        history = train_model(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            epochs=args.num_epochs,
            learning_rate=args.learning_rate,
            weight_decay=args.weight_decay,
            max_steps_per_epoch=None  # Fast exploration mode. #TODO: Change for your full runs
        )
        
        print("Training completed successfully!")
        
        # Show final results
        if history['val_acc']:
            best_val_acc = max(history['val_acc'])
            print(f"Best validation accuracy: {best_val_acc:.4f}")
        
    except NotImplementedError as e:
        print(f"❌ Training failed: {e}")
        return


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='CPH 100A Project 2 - PathMNIST Classification')
    parser.add_argument('--model_name', type=str, default='cnn',
                       choices=['mlp', 'cnn'], #TODO: add your models names here
                       help='Model to train')
    parser.add_argument('--learning_rate', type=float, default=0.001,
                       help='Learning rate for training')
    parser.add_argument('--num_epochs', type=int, default=40,
                       help='Number of epochs to train')
    parser.add_argument('--weight_decay', type=float, default=0.0001,
                       help='Weight decay for regularization')
    args = parser.parse_args()
    
    main(args) 