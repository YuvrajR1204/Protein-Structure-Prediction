"""
dataset.py
----------
Build PyTorch Dataset from preprocessed contact maps.

Handles variable-length proteins via:
    - Resize to fixed NxN (default 128x128) using area interpolation
    - OR center-crop + pad (set METHOD = 'pad')

Usage:
    from src.dataset import build_dataset, ProteinDataset
    train_ds, test_ds = build_dataset(metadata)
"""

import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

# ──────────────────────────────────────────────
# CONSTANTS
# ──────────────────────────────────────────────
LABEL_MAP  = {'enzyme': 0, 'regulatory': 1, 'binding': 2}
IDX_TO_LBL = {v: k for k, v in LABEL_MAP.items()}
MAP_SIZE   = 128       # All contact maps resized to 128×128
METHOD     = 'resize'  # 'resize' | 'pad'


# ──────────────────────────────────────────────
# HELPERS
# ──────────────────────────────────────────────
def resize_map(cmap: np.ndarray, size: int = MAP_SIZE) -> np.ndarray:
    """
    Resize (L, L) contact map → (size, size) using bilinear interpolation.
    Works for any L.
    """
    import torch.nn.functional as F
    t = torch.from_numpy(cmap).float().unsqueeze(0).unsqueeze(0)  # (1,1,L,L)
    t = F.interpolate(t, size=(size, size), mode='bilinear', align_corners=False)
    return t.squeeze().numpy()


def pad_or_crop_map(cmap: np.ndarray, size: int = MAP_SIZE) -> np.ndarray:
    """
    Center-crop if L > size, zero-pad if L < size.
    """
    L = cmap.shape[0]
    out = np.zeros((size, size), dtype=np.float32)
    if L >= size:
        start = (L - size) // 2
        out = cmap[start:start+size, start:start+size]
    else:
        start = (size - L) // 2
        out[start:start+L, start:start+L] = cmap
    return out


def process_map(cmap: np.ndarray, size: int = MAP_SIZE, method: str = METHOD) -> np.ndarray:
    if method == 'resize':
        return resize_map(cmap, size)
    else:
        return pad_or_crop_map(cmap, size)


# ──────────────────────────────────────────────
# DATASET CLASS
# ──────────────────────────────────────────────
class ProteinDataset(Dataset):
    """
    PyTorch Dataset for protein contact maps.

    Each item:
        x : FloatTensor (1, MAP_SIZE, MAP_SIZE) — contact map
        y : LongTensor  ()                      — class label
        meta : dict                             — id, seq_length, etc.
    """

    def __init__(self, items: list[dict], size: int = MAP_SIZE, augment: bool = False):
        """
        Args:
            items    : list of dicts with keys 'npy', 'label', 'id', 'seq_length'
            size     : target map size
            augment  : if True, apply random flips (doubles effective dataset)
        """
        self.items   = items
        self.size    = size
        self.augment = augment

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        item  = self.items[idx]
        cmap  = np.load(item['npy'])
        cmap  = process_map(cmap, self.size)

        if self.augment and np.random.rand() > 0.5:
            cmap = np.flip(cmap, axis=0).copy()  # vertical flip (symmetric)
        if self.augment and np.random.rand() > 0.5:
            cmap = cmap.T.copy()                  # transpose (symmetric map)

        x = torch.from_numpy(cmap).float().unsqueeze(0)   # (1, size, size)
        y = torch.tensor(LABEL_MAP[item['label']], dtype=torch.long)
        return x, y, item['id']


# ──────────────────────────────────────────────
# BUILD DATASET FROM METADATA
# ──────────────────────────────────────────────
def build_dataset(
    metadata: list[dict],
    test_ids: list[str] = None,
    map_size: int = MAP_SIZE,
    augment_train: bool = True,
) -> tuple[ProteinDataset, ProteinDataset]:
    """
    Split metadata into train/test ProteinDatasets.

    Args:
        metadata    : list of preprocessed metadata dicts
        test_ids    : list of PDB IDs to hold out for testing.
                      Default: 1AY7 (binding) + 1A3S (regulatory) + 1DIN (enzyme)
        map_size    : size to resize contact maps to
        augment_train: apply flips to training data

    Returns:
        train_ds, test_ds
    """
    if test_ids is None:
        # Stratified: 1 per class
        test_ids = ['1AY7', '1A3S', '1DIN']

    train_items = [m for m in metadata if m['id'] not in test_ids]
    test_items  = [m for m in metadata if m['id']     in test_ids]

    train_ds = ProteinDataset(train_items, size=map_size, augment=augment_train)
    test_ds  = ProteinDataset(test_items,  size=map_size, augment=False)

    print(f"Dataset split:")
    print(f"  Train: {len(train_ds)} proteins → {[m['id'] for m in train_items]}")
    print(f"  Test:  {len(test_ds)}  proteins → {[m['id'] for m in test_items]}")

    return train_ds, test_ds


def get_loaders(
    train_ds: ProteinDataset,
    test_ds:  ProteinDataset,
    batch_size: int = 4,
) -> tuple[DataLoader, DataLoader]:
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,  num_workers=0)
    test_loader  = DataLoader(test_ds,  batch_size=batch_size, shuffle=False, num_workers=0)
    return train_loader, test_loader


# ──────────────────────────────────────────────
# BUILD DIRECTLY FROM PDB DIR (CONVENIENCE)
# ──────────────────────────────────────────────
def build_from_pdb_dir(pdb_dir: str, out_dir: str = 'data/', map_size: int = MAP_SIZE):
    """One-shot: preprocess + build dataset in memory."""
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
    from src.preprocessing import run_preprocessing

    print("Step 1: Preprocessing PDB files...")
    metadata = run_preprocessing(pdb_dir, out_dir)
    print("\nStep 2: Building dataset...")
    train_ds, test_ds = build_dataset(metadata, map_size=map_size)
    return train_ds, test_ds, metadata


# ──────────────────────────────────────────────
# QUICK CHECK
# ──────────────────────────────────────────────
if __name__ == '__main__':
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

    train_ds, test_ds, meta = build_from_pdb_dir(
        pdb_dir='data/pdb',
        out_dir='data/',
    )
    x, y, pid = train_ds[0]
    print(f"\nSample: id={pid}, x.shape={x.shape}, y={y.item()} ({IDX_TO_LBL[y.item()]})")
