"""
inference.py
------------
Run predictions on new proteins.

Usage:
    from src.inference import Predictor
    p = Predictor('models/best_model.pt')

    # From PDB file
    result = p.predict_pdb('path/to/protein.pdb')

    # From sequence
    result = p.predict_sequence('MSGIALSRLAQERK...')

    print(result)
    # {'class': 'enzyme', 'confidence': 0.87, 'probabilities': {...}}
"""

import os
import sys
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from src.preprocessing import parse_pdb, compute_contact_map
from src.dataset       import process_map, IDX_TO_LBL, MAP_SIZE
from src.model         import build_model

AA_ALPHABET = set("ACDEFGHIKLMNPQRSTVWY")
HYDROPHOBIC = set("AILMFWV")
CHARGED     = set("RKHDE")


class Predictor:
    """
    Load trained model and predict protein functional class.
    """

    def __init__(self, checkpoint_path: str = 'models/best_model.pt', device: str = 'cpu'):
        self.device   = torch.device(device)
        self.map_size = MAP_SIZE

        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(f"No checkpoint found at {checkpoint_path}. Run train.py first.")

        ckpt = torch.load(checkpoint_path, map_location=self.device)
        self.map_size = ckpt.get('map_size', MAP_SIZE)
        self.model    = build_model(num_classes=3, small=True)
        self.model.load_state_dict(ckpt['model_state'])
        self.model.to(self.device)
        self.model.eval()
        print(f"Loaded model from {checkpoint_path} (map_size={self.map_size})")

    def _contact_map_to_tensor(self, cmap: np.ndarray) -> torch.Tensor:
        cmap_resized = process_map(cmap, size=self.map_size)
        x = torch.from_numpy(cmap_resized).float().unsqueeze(0).unsqueeze(0)  # (1,1,H,W)
        return x.to(self.device)

    @torch.no_grad()
    def _run(self, x: torch.Tensor) -> dict:
        logits = self.model(x)
        probs  = F.softmax(logits, dim=-1).squeeze()
        pred   = probs.argmax().item()
        return {
            'class':         IDX_TO_LBL[pred],
            'confidence':    round(probs[pred].item(), 4),
            'probabilities': {IDX_TO_LBL[i]: round(probs[i].item(), 4) for i in range(3)},
        }

    def predict_pdb(self, pdb_path: str) -> dict:
        """Predict class from a PDB file."""
        sequence, ca_coords = parse_pdb(pdb_path)
        cmap = compute_contact_map(ca_coords)
        result = self._run(self._contact_map_to_tensor(cmap))
        result['sequence']      = sequence
        result['seq_length']    = len(sequence)
        result['num_contacts']  = int((cmap.sum() - len(sequence)) // 2)
        result['contact_map']   = cmap
        return result

    def predict_contact_map(self, cmap: np.ndarray) -> dict:
        """Predict class from a precomputed contact map array."""
        return self._run(self._contact_map_to_tensor(cmap))

    def predict_sequence(self, sequence: str) -> dict:
        """
        Predict from raw sequence only (no PDB).
        Generates a synthetic contact map using co-occurrence heuristics.
        NOTE: much less accurate than PDB-based prediction.
        """
        sequence = sequence.upper().replace(' ', '').replace('\n', '')
        sequence = ''.join(c for c in sequence if c in AA_ALPHABET)
        L = len(sequence)

        # Heuristic contact map from sequence
        cmap = np.zeros((L, L), dtype=np.float32)
        is_h = np.array([1.0 if aa in HYDROPHOBIC else 0.0 for aa in sequence])
        for i in range(L):
            for j in range(L):
                if i == j:
                    cmap[i, j] = 1.0
                elif abs(i - j) <= 4:
                    cmap[i, j] = 1.0
                elif is_h[i] and is_h[j] and abs(i - j) > 5:
                    cmap[i, j] = 0.7

        result = self._run(self._contact_map_to_tensor(cmap))
        result['sequence']     = sequence
        result['seq_length']   = L
        result['contact_map']  = cmap
        result['note']         = 'Sequence-only prediction (heuristic contact map)'
        return result


# ──────────────────────────────────────────────
# QUICK TEST
# ──────────────────────────────────────────────
if __name__ == '__main__':
    predictor = Predictor('models/best_model.pt')
    seq = "MSGIALSRLAQERKAWRKDHPFGFVAVPTKNPDGTMNLMNWECAIPGK"
    result = predictor.predict_sequence(seq)
    print(f"\nPrediction:")
    print(f"  Class      : {result['class']}")
    print(f"  Confidence : {result['confidence']*100:.1f}%")
    print(f"  Probabilities: {result['probabilities']}")
