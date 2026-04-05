"""
run.py
------
One-shot pipeline: preprocess → train → evaluate.

Usage:
    python run.py --pdb_dir /path/to/pdb/files

Expects .pdb files in the given directory.
Saves model to models/best_model.pt
"""

import os
import sys
import argparse

sys.path.insert(0, os.path.dirname(__file__))


def main():
    parser = argparse.ArgumentParser(description='Protein CNN — full pipeline')
    parser.add_argument('--pdb_dir',    default='data/pdb',  help='Directory with .pdb files')
    parser.add_argument('--data_dir',   default='data/',     help='Preprocessed data output')
    parser.add_argument('--model_dir',  default='models/',   help='Model checkpoint dir')
    parser.add_argument('--output_dir', default='outputs/',  help='Plots and results')
    parser.add_argument('--epochs',     type=int,   default=60,    help='Training epochs')
    parser.add_argument('--lr',         type=float, default=0.001, help='Learning rate')
    parser.add_argument('--map_size',   type=int,   default=128,   help='Contact map resize dim')
    args = parser.parse_args()

    # Check PDB dir
    if not os.path.isdir(args.pdb_dir):
        print(f"ERROR: PDB directory not found: {args.pdb_dir}")
        print("Create it and place your .pdb files there, then re-run.")
        sys.exit(1)

    pdbs = [f for f in os.listdir(args.pdb_dir) if f.endswith('.pdb')]
    print(f"Found {len(pdbs)} PDB files in {args.pdb_dir}")
    if len(pdbs) == 0:
        print("No .pdb files found. Exiting.")
        sys.exit(1)

    from src.train import train
    model, history, metadata = train(
        pdb_dir    = args.pdb_dir,
        data_dir   = args.data_dir,
        model_dir  = args.model_dir,
        output_dir = args.output_dir,
        epochs     = args.epochs,
        lr         = args.lr,
        map_size   = args.map_size,
    )

    print("Pipeline complete.")
    print(f"  Model   : {args.model_dir}/best_model.pt")
    print(f"  Plots   : {args.output_dir}/training_curves.png")
    print(f"  Plots   : {args.output_dir}/confusion_matrix.png")
    print(f"\nTo run the UI:")
    print(f"  streamlit run app.py")


if __name__ == '__main__':
    main()
