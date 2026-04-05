# Protein Contact Map Classifier
### Hackathon Demo — CNN-Based Protein Function Prediction

---

## Quick Start (3 commands)

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Train the model (point to your PDB files)
python run.py --pdb_dir /path/to/pdb/files --epochs 60

# 3. Launch UI
streamlit run app.py
```

---

## Project Structure

```
protein_classifier/
│
├── run.py                   ← ONE-SHOT: preprocess + train + evaluate
├── app.py                   ← Streamlit UI
├── requirements.txt
│
├── src/
│   ├── preprocessing.py     ← Parse PDB → sequence + contact map
│   ├── dataset.py           ← PyTorch Dataset + train/test split
│   ├── model.py             ← CNN architecture
│   ├── train.py             ← Training loop + metrics
│   └── inference.py         ← Load model + predict
│
├── data/
│   ├── pdb/                 ← PUT YOUR .PDB FILES HERE
│   ├── sequences/           ← Generated: .fasta files
│   ├── contact_maps/        ← Generated: .npy contact maps
│   └── processed/
│
├── models/
│   └── best_model.pt        ← Saved after training
│
└── outputs/
    ├── training_curves.png  ← Loss / accuracy plots
    ├── confusion_matrix.png ← Per-class performance
    └── results.txt          ← Summary metrics
```

---

## Pipeline

```
PDB File
   ↓
Parse Cα coordinates (BioPython / custom parser)
   ↓
Compute contact map: contact[i,j] = 1 if dist(Cα_i, Cα_j) < 8Å
   ↓
Resize to 128×128 (bilinear interpolation)
   ↓
CNN: 4 ConvBlocks → GlobalAvgPool → FC → 3-class output
   ↓
Classes: enzyme | regulatory | binding
```

---

## Training Dataset

| PDB ID | Label      | Residues |
|--------|------------|----------|
| 1BIF   | enzyme     | 432      |
| 1DIN   | enzyme     | 233      |
| 1DZN   | enzyme     | 550      |
| 1E5M   | enzyme     | 411      |
| 1GSU   | enzyme     | 217      |
| 4SLI   | enzyme     | 679      |
| 1CKM   | enzyme     | 317      |
| 1WKD   | enzyme     | 372      |
| 1A3S   | regulatory | 158      |
| 1U9A   | regulatory | 160      |
| 1AY7   | binding    | 96       |

**Excluded (no data leakage):**
- Duplicates: 1CKN, 1CKO, 1WKE, 1WKF
- Synthetic: 6FHE, 6FHF
- Unused: 1URM, 1HD2

---

## Model Architecture

```
Input: (B, 1, 128, 128)
  → ConvBlock(1→16)   + MaxPool  → (B, 16,  64, 64)
  → ConvBlock(16→32)  + MaxPool  → (B, 32,  32, 32)
  → ConvBlock(32→64)  + MaxPool  → (B, 64,  16, 16)
  → ConvBlock(64→128) + MaxPool  → (B, 128,  8,  8)
  → GlobalAvgPool                → (B, 128)
  → FC(128→64) + ReLU + Dropout
  → FC(64→3)
Output: (B, 3) logits
```

- Total params: ~220K
- Loss: CrossEntropyLoss (class-weighted for imbalanced dataset)
- Optimizer: Adam + CosineAnnealingLR

---

## UI Features

- Upload `.pdb` file → full pipeline
- Paste amino acid sequence → heuristic contact map
- Contact map heatmap visualization
- Predicted class + confidence score bar chart
- Sequence composition breakdown
# Protein-Structure-Prediction
