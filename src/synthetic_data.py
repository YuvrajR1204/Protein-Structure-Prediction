"""
src/synthetic_data.py
---------------------
Generate synthetic protein test data for validation and demo.

Rules:
  - Biologically valid amino acid compositions
  - Realistic sequence lengths (80–500 residues)
  - Contact maps with structurally plausible density
  - NEVER mixed with training data (test-only)

Usage:
    from src.synthetic_data import generate_test_dataset, mutate_sequence
    dataset = generate_test_dataset(n=20)
"""

import numpy as np
import os
import json
from typing import Optional

# ─────────────────────────────────────────────────────────────
# AMINO ACID TABLES
# ─────────────────────────────────────────────────────────────
AA_ALPHABET = list("ACDEFGHIKLMNPQRSTVWY")

# Frequency distributions from UniProt (approximate)
AA_FREQ_GENERAL = {
    'A': 0.082, 'R': 0.055, 'N': 0.040, 'D': 0.053, 'C': 0.017,
    'Q': 0.040, 'E': 0.067, 'G': 0.071, 'H': 0.023, 'I': 0.056,
    'L': 0.099, 'K': 0.058, 'M': 0.024, 'F': 0.038, 'P': 0.047,
    'S': 0.069, 'T': 0.058, 'W': 0.014, 'Y': 0.032, 'V': 0.064,
}

# Class-specific biases (relative enrichment)
AA_BIAS_ENZYME = {
    # Enzymes: Cys (active site), His (metal binding), hydrophobic core
    'C': 2.2, 'H': 1.8, 'D': 1.4, 'E': 1.3,
    'L': 1.3, 'V': 1.2, 'I': 1.2,
}
AA_BIAS_REGULATORY = {
    # Regulatory: charged residues for DNA/protein interactions
    'R': 2.0, 'K': 1.8, 'E': 1.5, 'Q': 1.4,
    'S': 1.3, 'T': 1.2, 'N': 1.2,
}
AA_BIAS_BINDING = {
    # Binding: polar + aromatic for interface contacts
    'Y': 2.0, 'W': 1.8, 'F': 1.5, 'S': 1.4,
    'T': 1.3, 'N': 1.3, 'Q': 1.2, 'D': 1.2,
}

BIAS_BY_CLASS = {
    'enzyme':     AA_BIAS_ENZYME,
    'regulatory': AA_BIAS_REGULATORY,
    'binding':    AA_BIAS_BINDING,
}

# Typical sequence lengths per class
LENGTH_RANGES = {
    'enzyme':     (180, 500),
    'regulatory': (130, 200),
    'binding':    (80,  160),
}


# ─────────────────────────────────────────────────────────────
# SEQUENCE GENERATION
# ─────────────────────────────────────────────────────────────
def _class_frequencies(label: str) -> tuple[list, list]:
    """Compute AA sampling probabilities with class bias applied."""
    bias = BIAS_BY_CLASS.get(label, {})
    freqs = {}
    for aa in AA_ALPHABET:
        freqs[aa] = AA_FREQ_GENERAL[aa] * bias.get(aa, 1.0)
    total = sum(freqs.values())
    aas  = list(freqs.keys())
    probs = [freqs[a] / total for a in aas]
    return aas, probs


def generate_sequence(label: str, length: Optional[int] = None, seed: Optional[int] = None) -> str:
    """
    Generate a biologically-plausible amino acid sequence.

    Args:
        label  : 'enzyme' | 'regulatory' | 'binding'
        length : sequence length (random from class range if None)
        seed   : random seed for reproducibility

    Returns:
        amino acid string
    """
    rng = np.random.RandomState(seed)
    lo, hi = LENGTH_RANGES.get(label, (100, 300))
    L = length or int(rng.randint(lo, hi + 1))
    aas, probs = _class_frequencies(label)
    return ''.join(rng.choice(aas, size=L, p=probs))


def mutate_sequence(
    sequence: str,
    mutation_rate: float = 0.05,
    seed: Optional[int] = None,
) -> str:
    """
    Simulate natural sequence variation by point mutations.

    Args:
        sequence      : original amino acid string
        mutation_rate : fraction of residues to mutate (default 5%)
        seed          : random seed

    Returns:
        mutated sequence string
    """
    rng   = np.random.RandomState(seed)
    seq   = list(sequence)
    n_mut = max(1, int(len(seq) * mutation_rate))
    positions = rng.choice(len(seq), size=n_mut, replace=False)
    for pos in positions:
        original = seq[pos]
        # Sample a different amino acid
        choices = [a for a in AA_ALPHABET if a != original]
        seq[pos] = rng.choice(choices)
    return ''.join(seq)


# ─────────────────────────────────────────────────────────────
# CONTACT MAP GENERATION
# ─────────────────────────────────────────────────────────────
def _hydrophobic_mask(sequence: str) -> np.ndarray:
    """Boolean mask: True at hydrophobic residue positions."""
    HYDROPHOBIC = set("AILMFWV")
    return np.array([aa in HYDROPHOBIC for aa in sequence])


def generate_contact_map(
    sequence: str,
    label: str,
    noise_level: float = 0.0,
    seed: Optional[int] = None,
) -> np.ndarray:
    """
    Generate a structurally plausible binary contact map.

    Method:
        1. Sequential contacts (backbone bonds): always 1 for |i-j| <= 4
        2. Helix contacts: |i-j| = 3,4 enriched (alpha helix H-bonds)
        3. Beta contacts: long-range anti-parallel pairs
        4. Hydrophobic core: random long-range contacts between hydrophobic residues
        5. Optional noise: random flips for robustness testing

    Args:
        sequence    : amino acid string
        label       : class label (affects contact density)
        noise_level : fraction of contacts to randomly flip (0 = no noise)
        seed        : random seed

    Returns:
        (L, L) binary float32 contact map
    """
    rng = np.random.RandomState(seed)
    L   = len(sequence)
    cmap = np.zeros((L, L), dtype=np.float32)

    # 1. Backbone sequential contacts (always present)
    for d in range(1, 5):
        for i in range(L - d):
            cmap[i, i+d] = 1.0
            cmap[i+d, i] = 1.0

    # 2. Alpha-helix H-bonds: i → i+4 (characteristic helix pattern)
    ALPHA_PRONE = set("AELM")
    helix_prob = 0.7 if label == 'enzyme' else 0.4
    for i in range(L - 4):
        if sequence[i] in ALPHA_PRONE and rng.rand() < helix_prob:
            cmap[i, i+4] = 1.0
            cmap[i+4, i] = 1.0

    # 3. Beta-sheet contacts: anti-parallel strands (long-range)
    BETA_PRONE = set("VIFC")
    beta_prob = 0.04 if label == 'binding' else 0.02
    for i in range(L):
        for j in range(i + 10, min(i + 60, L)):
            if sequence[i] in BETA_PRONE and sequence[j] in BETA_PRONE:
                if rng.rand() < beta_prob:
                    cmap[i, j] = 1.0
                    cmap[j, i] = 1.0

    # 4. Hydrophobic core contacts (class-dependent density)
    hyd = _hydrophobic_mask(sequence)
    long_range_prob = {
        'enzyme':     0.025,
        'regulatory': 0.015,
        'binding':    0.040,
    }.get(label, 0.02)
    for i in range(L):
        for j in range(i + 6, L):
            if hyd[i] and hyd[j]:
                dist_decay = np.exp(-(j - i) / 40.0)
                if rng.rand() < long_range_prob * dist_decay * 3:
                    cmap[i, j] = 1.0
                    cmap[j, i] = 1.0

    # 5. Diagonal (self-contacts)
    np.fill_diagonal(cmap, 1.0)

    # 6. Add noise (for robustness testing only)
    if noise_level > 0:
        n_flip = int(L * L * noise_level)
        idx_i = rng.randint(0, L, n_flip)
        idx_j = rng.randint(0, L, n_flip)
        for i, j in zip(idx_i, idx_j):
            if i != j:
                cmap[i, j] = 1.0 - cmap[i, j]
                cmap[j, i] = cmap[i, j]

    return cmap


def add_noise_to_contact_map(
    cmap: np.ndarray,
    noise_level: float = 0.03,
    seed: Optional[int] = None,
) -> np.ndarray:
    """
    Add random noise to an existing contact map.
    Flips ~noise_level fraction of off-diagonal entries.
    For robustness testing.
    """
    rng = np.random.RandomState(seed)
    noisy = cmap.copy()
    L = cmap.shape[0]
    n_flip = int(L * L * noise_level)
    idx_i = rng.randint(0, L, n_flip)
    idx_j = rng.randint(0, L, n_flip)
    for i, j in zip(idx_i, idx_j):
        if i != j:
            noisy[i, j] = 1.0 - noisy[i, j]
            noisy[j, i] = noisy[i, j]
    return noisy


# ─────────────────────────────────────────────────────────────
# FULL SYNTHETIC TEST DATASET
# ─────────────────────────────────────────────────────────────
def generate_test_dataset(
    n: int = 20,
    seed: int = 2024,
    include_mutants: bool = True,
    include_noisy: bool = True,
    real_proteins: Optional[dict] = None,
) -> list[dict]:
    """
    Generate n synthetic protein samples for testing/validation.

    Dataset composition (n=20):
        - 8  fully synthetic enzyme sequences
        - 4  fully synthetic regulatory sequences
        - 4  fully synthetic binding sequences
        - 2  mutants of real proteins (if real_proteins provided)
        - 2  noisy versions of real contact maps (if real_proteins provided)

    Args:
        n              : total samples (approximate)
        seed           : base random seed
        include_mutants: add point-mutated variants of real sequences
        include_noisy  : add noise-augmented versions of real contact maps
        real_proteins  : dict of {pid: {seq, cmap, label}} for mutation base

    Returns:
        list of dicts, each with:
            id, label, sequence, seq_length, contact_map,
            n_contacts, contact_density, source, description
    """
    rng  = np.random.RandomState(seed)
    data = []

    # ── Class counts ──
    class_plan = [
        ('enzyme',      8),
        ('regulatory',  4),
        ('binding',     4),
    ]
    idx = 0
    for label, count in class_plan:
        for k in range(count):
            s = seed + idx * 100
            seq  = generate_sequence(label, seed=s)
            cmap = generate_contact_map(seq, label, seed=s)
            L    = len(seq)
            n_c  = int((cmap.sum() - L) // 2)
            density = round(n_c / (L * (L-1) // 2), 4)
            data.append({
                'id':              f'SYN_{label[:3].upper()}_{idx:03d}',
                'label':           label,
                'sequence':        seq,
                'seq_length':      L,
                'contact_map':     cmap,
                'n_contacts':      n_c,
                'contact_density': density,
                'source':          'synthetic',
                'description':     f'Synthetic {label} (seed={s})',
            })
            idx += 1

    # ── Mutants of real proteins ──
    if include_mutants and real_proteins:
        real_pids = list(real_proteins.keys())
        for i in range(2):
            pid = real_pids[i % len(real_pids)]
            p   = real_proteins[pid]
            mut_seq  = mutate_sequence(p['seq'], mutation_rate=0.08, seed=seed + 9000 + i)
            mut_cmap = generate_contact_map(mut_seq, p['label'], seed=seed + 9000 + i)
            L = len(mut_seq)
            n_c = int((mut_cmap.sum() - L) // 2)
            data.append({
                'id':              f'MUT_{pid}_{i:02d}',
                'label':           p['label'],
                'sequence':        mut_seq,
                'seq_length':      L,
                'contact_map':     mut_cmap,
                'n_contacts':      n_c,
                'contact_density': round(n_c / (L*(L-1)//2), 4),
                'source':          'mutant',
                'description':     f'8% point-mutant of {pid}',
            })
            idx += 1

    # ── Noisy real contact maps ──
    if include_noisy and real_proteins:
        real_pids = list(real_proteins.keys())
        for i in range(2):
            pid = real_pids[-(i+1)]
            p   = real_proteins[pid]
            noisy_cmap = add_noise_to_contact_map(p['cmap'], noise_level=0.03, seed=seed + 8000 + i)
            L  = p['L'] if 'L' in p else len(p['seq'])
            n_c = int((noisy_cmap.sum() - L) // 2)
            data.append({
                'id':              f'NOISY_{pid}_{i:02d}',
                'label':           p['label'],
                'sequence':        p['seq'],
                'seq_length':      L,
                'contact_map':     noisy_cmap,
                'n_contacts':      n_c,
                'contact_density': round(n_c / (L*(L-1)//2), 4),
                'source':          'noisy',
                'description':     f'3% noise-augmented {pid}',
            })
            idx += 1

    print(f"Generated {len(data)} synthetic test samples:")
    for lbl in ['enzyme', 'regulatory', 'binding']:
        cnt = sum(1 for d in data if d['label'] == lbl)
        print(f"  {lbl:12s}: {cnt}")
    src_counts = {}
    for d in data:
        src_counts[d['source']] = src_counts.get(d['source'], 0) + 1
    for src, cnt in src_counts.items():
        print(f"  [{src}]: {cnt}")
    return data


def save_test_dataset(data: list[dict], out_dir: str = 'data/synthetic_test/') -> None:
    """Save synthetic test data to disk."""
    cmap_dir = os.path.join(out_dir, 'contact_maps')
    seq_dir  = os.path.join(out_dir, 'sequences')
    os.makedirs(cmap_dir, exist_ok=True)
    os.makedirs(seq_dir, exist_ok=True)

    meta = []
    for item in data:
        npy_path   = os.path.join(cmap_dir, f"{item['id']}.npy")
        fasta_path = os.path.join(seq_dir,  f"{item['id']}.fasta")
        np.save(npy_path, item['contact_map'])
        with open(fasta_path, 'w') as f:
            f.write(f">{item['id']} | {item['label']} | L={item['seq_length']}\n")
            f.write(item['sequence'] + '\n')
        meta.append({k: v for k, v in item.items() if k != 'contact_map'})
        meta[-1]['npy']   = npy_path
        meta[-1]['fasta'] = fasta_path

    meta_path = os.path.join(out_dir, 'metadata.json')
    with open(meta_path, 'w') as f:
        json.dump(meta, f, indent=2)
    print(f"\n✓ Saved {len(data)} test samples to {out_dir}")
    print(f"  Metadata: {meta_path}")


def load_test_dataset(out_dir: str = 'data/synthetic_test/') -> list[dict]:
    """Load synthetic test dataset from disk."""
    meta_path = os.path.join(out_dir, 'metadata.json')
    with open(meta_path) as f:
        meta = json.load(f)
    for item in meta:
        item['contact_map'] = np.load(item['npy'])
    return meta


# ─────────────────────────────────────────────────────────────
# DEMO PROTEIN DEFINITIONS
# ─────────────────────────────────────────────────────────────
DEMO_PROTEINS = {
    'DEMO_ENZ': {
        'label':       'enzyme',
        'sequence':    'MKVAVLGAAGGIGQALALLLKQELPEGATVAVDILDTPGVSQDLQEKNKADAVLVGAARQAVESAGKTLEVVDIASEVDVKFIDIVDNRVPEEFQKMADHCVEAPQHGPQNRMLGDPQSAEMHRIVGEVIREQLKRSLGIRGYRFPTKHSSEVLNLVKEVSISQVRDQLRKKSESGSSKVEKD',
        'description': 'Synthetic Lactate Dehydrogenase-like enzyme',
        'length':      180,
    },
    'DEMO_REG': {
        'label':       'regulatory',
        'sequence':    'MSGIALSRLAQERKAWRKDHPFGFVAVPTKNPDGTMNLMNWECAIPGKKGTPWEGGLFKLRMLFKDDYPSSPPKCKFEPPLFHPNVYPSGTVCLSILEED',
        'description': 'UBC9 SUMO-conjugating enzyme (regulatory)',
        'length':      96,
    },
    'DEMO_BIND': {
        'label':       'binding',
        'sequence':    'DVSGTVCLSALPPEATDTLNLIASDGPFPYSQDGVVFQNRESVLPTQSYGYYHEYTVITPGARTRGTRRIITGEATQEDYYTGDHYATFSLIDQTC',
        'description': 'Ribonuclease SA binding protein complex',
        'length':      96,
    },
}


# ─────────────────────────────────────────────────────────────
# QUICK TEST
# ─────────────────────────────────────────────────────────────
if __name__ == '__main__':
    print("=== Synthetic Data Generator ===\n")

    # Basic sequence generation
    for label in ['enzyme', 'regulatory', 'binding']:
        seq = generate_sequence(label, seed=42)
        print(f"{label:12s}: L={len(seq)}  first20={seq[:20]}")

    # Mutation test
    original = "MSGIALSRLAQERKAWRKDHPFGFVAVPTKNPDGTMNLMNWECAIPGK"
    mutated  = mutate_sequence(original, mutation_rate=0.1, seed=99)
    diffs = sum(a != b for a, b in zip(original, mutated))
    print(f"\nOriginal: {original}")
    print(f"Mutated : {mutated}")
    print(f"Mutations: {diffs}/{len(original)}")

    # Full dataset
    print("\n=== Generating full test dataset ===")
    data = generate_test_dataset(n=20, seed=2024)
    save_test_dataset(data, 'data/synthetic_test/')
