"""
preprocessing.py
----------------
Parse PDB files → sequences (.fasta) + contact maps (.npy)

Usage:
    python src/preprocessing.py --pdb_dir data/pdb --out_dir data/
"""

import os
import argparse
import numpy as np

# ──────────────────────────────────────────────
# CONSTANTS
# ──────────────────────────────────────────────
AA3TO1 = {
    'ALA':'A','ARG':'R','ASN':'N','ASP':'D','CYS':'C',
    'GLN':'Q','GLU':'E','GLY':'G','HIS':'H','ILE':'I',
    'LEU':'L','LYS':'K','MET':'M','PHE':'F','PRO':'P',
    'SER':'S','THR':'T','TRP':'W','TYR':'Y','VAL':'V'
}

CONTACT_THRESHOLD = 8.0   # Ångströms (Cα–Cα distance)

# Training set: PDB ID → label (no duplicates, no synthetics)
TRAIN_LABELS = {
    '1BIF': 'enzyme',    '1DIN': 'enzyme',    '1DZN': 'enzyme',
    '1E5M': 'enzyme',    '1GSU': 'enzyme',    '4SLI': 'enzyme',
    '1CKM': 'enzyme',    '1WKD': 'enzyme',
    '1A3S': 'regulatory','1U9A': 'regulatory',
    '1AY7': 'binding',
}


# ──────────────────────────────────────────────
# CORE PARSING
# ──────────────────────────────────────────────
def parse_pdb(pdb_path: str) -> tuple[str, np.ndarray]:
    """
    Parse a PDB file and return (sequence, ca_coords).
    Only uses chain A, Cα atoms.

    Returns:
        sequence  : str  — single-letter amino acid sequence
        ca_coords : ndarray shape (L, 3) — Cα XYZ in Ångströms
    """
    residues = {}
    with open(pdb_path) as f:
        for line in f:
            if not line.startswith('ATOM'):
                continue
            chain    = line[21]
            if chain != 'A':
                continue
            resname  = line[17:20].strip()
            resseq   = int(line[22:26].strip())
            atomname = line[12:16].strip()
            if atomname == 'CA' and resname in AA3TO1:
                x = float(line[30:38])
                y = float(line[38:46])
                z = float(line[46:54])
                residues[resseq] = {'aa': AA3TO1[resname], 'coords': (x, y, z)}

    if not residues:
        raise ValueError(f"No Cα atoms found in chain A: {pdb_path}")

    keys     = sorted(residues.keys())
    sequence = ''.join(residues[k]['aa'] for k in keys)
    coords   = np.array([residues[k]['coords'] for k in keys], dtype=np.float32)
    return sequence, coords


def compute_contact_map(ca_coords: np.ndarray, threshold: float = CONTACT_THRESHOLD) -> np.ndarray:
    """
    Compute binary contact map from Cα coordinates.

    contact[i,j] = 1  if  ||Cα_i − Cα_j|| < threshold (8Å)
                 = 0  otherwise

    Returns:
        cmap : ndarray shape (L, L) dtype float32
    """
    diff = ca_coords[:, None, :] - ca_coords[None, :, :]  # (L, L, 3)
    dist = np.sqrt((diff ** 2).sum(-1))                    # (L, L)
    cmap = (dist < threshold).astype(np.float32)
    return cmap


def compute_distance_map(ca_coords: np.ndarray) -> np.ndarray:
    """Compute pairwise Cα distance matrix (L, L) in Ångströms."""
    diff = ca_coords[:, None, :] - ca_coords[None, :, :]
    return np.sqrt((diff ** 2).sum(-1))


# ──────────────────────────────────────────────
# PIPELINE
# ──────────────────────────────────────────────
def run_preprocessing(pdb_dir: str, out_dir: str) -> list[dict]:
    """
    Process all training PDB files.

    Saves:
        data/sequences/  <pdb_id>.fasta
        data/contact_maps/ <pdb_id>.npy

    Returns list of metadata dicts.
    """
    seq_dir  = os.path.join(out_dir, 'sequences')
    cmap_dir = os.path.join(out_dir, 'contact_maps')
    os.makedirs(seq_dir,  exist_ok=True)
    os.makedirs(cmap_dir, exist_ok=True)

    metadata = []
    for fname in sorted(os.listdir(pdb_dir)):
        if not fname.endswith('.pdb'):
            continue
        pid = fname.replace('.pdb', '').upper()
        if pid not in TRAIN_LABELS:
            continue

        pdb_path = os.path.join(pdb_dir, fname)
        try:
            sequence, ca_coords = parse_pdb(pdb_path)
        except ValueError as e:
            print(f"  [SKIP] {e}")
            continue

        cmap = compute_contact_map(ca_coords)
        L    = len(sequence)
        n_contacts = int((cmap.sum() - L) // 2)

        # Save FASTA
        fasta_path = os.path.join(seq_dir, f"{pid}.fasta")
        with open(fasta_path, 'w') as f:
            f.write(f">{pid} | {TRAIN_LABELS[pid]} | L={L}\n{sequence}\n")

        # Save contact map
        npy_path = os.path.join(cmap_dir, f"{pid}.npy")
        np.save(npy_path, cmap)

        meta = {
            'id':         pid,
            'label':      TRAIN_LABELS[pid],
            'seq_length': L,
            'n_contacts': n_contacts,
            'density':    round(n_contacts / (L * (L-1) // 2), 4),
            'fasta':      fasta_path,
            'npy':        npy_path,
        }
        metadata.append(meta)
        print(f"  {pid:6s} | {meta['label']:12s} | L={L:4d} | contacts={n_contacts:5d} | density={meta['density']:.4f}")

    print(f"\n✓ Preprocessed {len(metadata)} proteins → {out_dir}")
    return metadata


# ──────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--pdb_dir', default='data/pdb',  help='Directory with .pdb files')
    parser.add_argument('--out_dir', default='data/',     help='Output directory')
    args = parser.parse_args()
    run_preprocessing(args.pdb_dir, args.out_dir)
