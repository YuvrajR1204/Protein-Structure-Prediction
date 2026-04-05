"""
train.py
--------
End-to-end training pipeline.

Usage:
    python src/train.py --pdb_dir data/pdb --epochs 60 --lr 0.001

Outputs:
    models/best_model.pt          ← best checkpoint
    outputs/training_curves.png   ← loss/acc plots
    outputs/confusion_matrix.png  ← confusion matrix
    outputs/results.txt           ← printed metrics
"""

import os
import sys
import argparse
import json
import time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from src.preprocessing import run_preprocessing
from src.dataset        import build_dataset, get_loaders, LABEL_MAP, IDX_TO_LBL
from src.model          import build_model


# ──────────────────────────────────────────────
# TRAINING LOOP
# ──────────────────────────────────────────────
def train_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss, correct, n = 0.0, 0, 0
    for x, y, _ in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        logits = model(x)
        loss   = criterion(logits, y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(y)
        correct    += (logits.argmax(1) == y).sum().item()
        n          += len(y)
    return total_loss / n, correct / n


@torch.no_grad()
def eval_epoch(model, loader, criterion, device):
    model.eval()
    total_loss, correct, n = 0.0, 0, 0
    all_preds, all_labels  = [], []
    for x, y, _ in loader:
        x, y   = x.to(device), y.to(device)
        logits = model(x)
        loss   = criterion(logits, y)
        total_loss += loss.item() * len(y)
        preds   = logits.argmax(1)
        correct += (preds == y).sum().item()
        n       += len(y)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(y.cpu().numpy())
    return total_loss / n, correct / n, np.array(all_preds), np.array(all_labels)


# ──────────────────────────────────────────────
# CONFUSION MATRIX (text)
# ──────────────────────────────────────────────
def print_confusion_matrix(preds, labels, class_names):
    nc = len(class_names)
    cm = np.zeros((nc, nc), dtype=int)
    for p, l in zip(preds, labels):
        cm[l, p] += 1
    print("\nConfusion Matrix (rows=True, cols=Pred):")
    header = f"{'':12s}" + "".join(f"{c:12s}" for c in class_names)
    print(header)
    for i, row in enumerate(cm):
        print(f"{class_names[i]:12s}" + "".join(f"{v:12d}" for v in row))
    return cm


def save_confusion_matrix_png(cm, class_names, path):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6, 5))
        im = ax.imshow(cm, cmap='Blues')
        ax.set_xticks(range(len(class_names))); ax.set_xticklabels(class_names, rotation=30)
        ax.set_yticks(range(len(class_names))); ax.set_yticklabels(class_names)
        ax.set_xlabel('Predicted'); ax.set_ylabel('True')
        ax.set_title('Confusion Matrix')
        for i in range(len(class_names)):
            for j in range(len(class_names)):
                ax.text(j, i, str(cm[i,j]), ha='center', va='center',
                        color='white' if cm[i,j] > cm.max()/2 else 'black', fontsize=14)
        plt.colorbar(im, ax=ax)
        plt.tight_layout()
        plt.savefig(path, dpi=120)
        plt.close()
        print(f"  Saved: {path}")
    except Exception as e:
        print(f"  [plot skipped] {e}")


def save_training_curves(history, path):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
        epochs = range(1, len(history['train_loss']) + 1)
        ax1.plot(epochs, history['train_loss'], 'b-o', label='Train', markersize=3)
        ax1.plot(epochs, history['val_loss'],   'r-o', label='Val',   markersize=3)
        ax1.set_title('Loss'); ax1.set_xlabel('Epoch'); ax1.legend(); ax1.grid(alpha=.3)
        ax2.plot(epochs, history['train_acc'],  'b-o', label='Train', markersize=3)
        ax2.plot(epochs, history['val_acc'],    'r-o', label='Val',   markersize=3)
        ax2.set_title('Accuracy'); ax2.set_xlabel('Epoch'); ax2.legend(); ax2.grid(alpha=.3)
        plt.suptitle('Training Curves', fontsize=13)
        plt.tight_layout()
        plt.savefig(path, dpi=120)
        plt.close()
        print(f"  Saved: {path}")
    except Exception as e:
        print(f"  [plot skipped] {e}")


# ──────────────────────────────────────────────
# MAIN TRAINING FUNCTION
# ──────────────────────────────────────────────
def train(
    pdb_dir:    str   = 'data/pdb',
    data_dir:   str   = 'data/',
    model_dir:  str   = 'models/',
    output_dir: str   = 'outputs/',
    epochs:     int   = 60,
    lr:         float = 0.001,
    batch_size: int   = 4,
    weight_decay:float= 1e-4,
    map_size:   int   = 128,
    test_ids:   list  = None,
    device_str: str   = 'cpu',
):
    os.makedirs(model_dir,  exist_ok=True)
    os.makedirs(output_dir, exist_ok=True)

    device = torch.device(device_str if torch.cuda.is_available() or device_str=='cpu' else 'cpu')
    print(f"\n{'='*55}")
    print(f"  Protein Contact Map Classifier — Training")
    print(f"{'='*55}")
    print(f"  Device  : {device}")
    print(f"  Epochs  : {epochs}")
    print(f"  LR      : {lr}")
    print(f"  Map size: {map_size}x{map_size}\n")

    # ── 1. Data ──
    print("[1/4] Preprocessing...")
    metadata = run_preprocessing(pdb_dir, data_dir)

    print("\n[2/4] Building dataset...")
    if test_ids is None:
        test_ids = ['1AY7', '1A3S', '1DIN']
    train_ds, test_ds = build_dataset(metadata, test_ids=test_ids, map_size=map_size)

    # With only 11 proteins, we use all train_ds items even if batch doesn't fill
    train_loader, test_loader = get_loaders(train_ds, test_ds, batch_size=min(batch_size, len(train_ds)))

    # ── 2. Model ──
    print("\n[3/4] Building model...")
    model     = build_model(num_classes=3, small=True).to(device)
    criterion = nn.CrossEntropyLoss(
        weight=torch.tensor([1.0, 3.0, 5.0]).to(device)  # upweight rare classes
    )
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    # ── 3. Training ──
    print(f"\n[4/4] Training for {epochs} epochs...\n")
    history = {'train_loss':[], 'train_acc':[], 'val_loss':[], 'val_acc':[]}
    best_val_acc = -1.0
    best_ckpt    = os.path.join(model_dir, 'best_model.pt')

    header = f"{'Epoch':>6} {'T-Loss':>8} {'T-Acc':>7} {'V-Loss':>8} {'V-Acc':>7}  {'LR':>10}"
    print(header)
    print('-' * len(header))

    for epoch in range(1, epochs + 1):
        t_loss, t_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        v_loss, v_acc, preds, labels = eval_epoch(model, test_loader, criterion, device)
        scheduler.step()
        lr_now = scheduler.get_last_lr()[0]

        history['train_loss'].append(t_loss)
        history['train_acc'].append(t_acc)
        history['val_loss'].append(v_loss)
        history['val_acc'].append(v_acc)

        if v_acc >= best_val_acc:
            best_val_acc = v_acc
            torch.save({
                'epoch': epoch,
                'model_state': model.state_dict(),
                'val_acc': v_acc,
                'map_size': map_size,
            }, best_ckpt)
            star = ' ★'
        else:
            star = ''

        if epoch % 5 == 0 or epoch == 1 or star:
            print(f"{epoch:6d} {t_loss:8.4f} {t_acc*100:6.1f}% {v_loss:8.4f} {v_acc*100:6.1f}%  {lr_now:.2e}{star}")

    # ── 4. Final evaluation ──
    print(f"\n{'─'*55}")
    print(f"Training complete. Best val accuracy: {best_val_acc*100:.1f}%")

    # Load best
    ckpt = torch.load(best_ckpt, map_location=device)
    model.load_state_dict(ckpt['model_state'])

    _, final_acc, final_preds, final_labels = eval_epoch(model, test_loader, criterion, device)
    class_names = [IDX_TO_LBL[i] for i in range(3)]

    print(f"\nTest accuracy (best model): {final_acc*100:.1f}%")
    print(f"Test samples: {len(final_preds)}")
    print(f"\nPer-sample predictions:")
    test_items = [m for m in metadata if m['id'] in test_ids]
    for i, item in enumerate(test_items):
        if i < len(final_preds):
            pred_name = class_names[final_preds[i]]
            true_name = item['label']
            match = '✓' if pred_name == true_name else '✗'
            print(f"  {match} {item['id']:6s}: true={true_name:12s} pred={pred_name}")

    cm = print_confusion_matrix(final_preds, final_labels, class_names)

    # ── 5. Plots ──
    print("\nSaving plots...")
    save_training_curves(history, os.path.join(output_dir, 'training_curves.png'))
    save_confusion_matrix_png(cm, class_names, os.path.join(output_dir, 'confusion_matrix.png'))

    # Save results summary
    results_path = os.path.join(output_dir, 'results.txt')
    with open(results_path, 'w') as f:
        f.write(f"Protein CNN Classifier Results\n{'='*40}\n")
        f.write(f"Best val accuracy : {best_val_acc*100:.1f}%\n")
        f.write(f"Final test accuracy: {final_acc*100:.1f}%\n")
        f.write(f"Epochs: {epochs} | LR: {lr} | Map size: {map_size}\n")
        f.write(f"Train proteins: {[m['id'] for m in metadata if m['id'] not in test_ids]}\n")
        f.write(f"Test  proteins: {test_ids}\n")
    print(f"  Saved: {results_path}")
    print(f"  Saved: {best_ckpt}")
    print(f"\n{'='*55}\n")

    return model, history, metadata


# ──────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--pdb_dir',    default='data/pdb',  help='PDB files directory')
    parser.add_argument('--data_dir',   default='data/',     help='Output data directory')
    parser.add_argument('--model_dir',  default='models/',   help='Model checkpoint directory')
    parser.add_argument('--output_dir', default='outputs/',  help='Plots/results directory')
    parser.add_argument('--epochs',     type=int,   default=60)
    parser.add_argument('--lr',         type=float, default=0.001)
    parser.add_argument('--batch_size', type=int,   default=4)
    parser.add_argument('--map_size',   type=int,   default=128)
    args = parser.parse_args()

    train(
        pdb_dir    = args.pdb_dir,
        data_dir   = args.data_dir,
        model_dir  = args.model_dir,
        output_dir = args.output_dir,
        epochs     = args.epochs,
        lr         = args.lr,
        batch_size = args.batch_size,
        map_size   = args.map_size,
    )
