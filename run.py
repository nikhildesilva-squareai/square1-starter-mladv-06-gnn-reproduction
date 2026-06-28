#!/usr/bin/env python
"""Run the full GCN pipeline: load data -> train -> evaluate."""

import os
import sys

from gnn.data import load_graph, normalize_adjacency
from gnn.train import init_weights, train_gcn, evaluate


def main():
    # ------------------------------------------------------------------ #
    # 1. Load graph
    # ------------------------------------------------------------------ #
    data_dir = os.path.join(os.path.dirname(__file__), "..", "dataset")
    if not os.path.isdir(data_dir):
        print("ERROR: dataset/ directory not found. Run generate_dataset.py first.")
        sys.exit(1)

    print("Loading graph ...")
    graph = load_graph(data_dir)

    n_nodes = graph["features"].shape[0]
    n_feats = graph["features"].shape[1]
    n_classes = int(graph["labels"].max()) + 1
    print(f"  Nodes: {n_nodes}  |  Features: {n_feats}  |  Classes: {n_classes}")
    print(f"  Train: {len(graph['splits']['train'])}  |  "
          f"Val: {len(graph['splits']['val'])}  |  "
          f"Test: {len(graph['splits']['test'])}")

    # ------------------------------------------------------------------ #
    # 2. Normalise adjacency
    # ------------------------------------------------------------------ #
    print("\nNormalising adjacency matrix ...")
    graph["adj"] = normalize_adjacency(graph["adj"])

    # ------------------------------------------------------------------ #
    # 3. Train
    # ------------------------------------------------------------------ #
    print("\nTraining 2-layer GCN (hidden=16, lr=0.01, epochs=200) ...")
    result = train_gcn(graph, hidden_dim=16, lr=0.01, epochs=200, weight_decay=5e-4)

    best_val = max(result["val_accuracies"])
    print(f"  Best validation accuracy: {best_val:.2%}")
    print(f"  Final training loss:      {result['train_losses'][-1]:.4f}")

    # ------------------------------------------------------------------ #
    # 4. Evaluate
    # ------------------------------------------------------------------ #
    print("\nEvaluating on test set ...")
    metrics = evaluate(graph, result["W1"], result["W2"])

    print(f"\n{'='*50}")
    print(f"  TEST ACCURACY:  {metrics['accuracy']:.2%}")
    print(f"{'='*50}")

    # ------------------------------------------------------------------ #
    # 5. Compare to paper
    # ------------------------------------------------------------------ #
    paper_accuracy = 0.815  # Kipf & Welling report ~81.5% on Cora
    diff = metrics["accuracy"] - paper_accuracy
    print(f"\n  Paper (Cora): ~{paper_accuracy:.1%}")
    print(f"  Your result:   {metrics['accuracy']:.1%}  ({'+' if diff >= 0 else ''}{diff:.1%})")

    if metrics["accuracy"] >= 0.70:
        print("\n  PASS -- your GCN exceeds the 70% target on this synthetic dataset.")
    else:
        print("\n  BELOW TARGET -- aim for >70%.  Check normalisation and training loop.")

    # ------------------------------------------------------------------ #
    # 6. Ablation suggestion
    # ------------------------------------------------------------------ #
    print("\n--- Suggested ablation ---")
    print("Try one of the following extensions and compare accuracy:")
    print("  1. Add self-loops to the adjacency matrix before normalisation")
    print("  2. Apply dropout (p=0.5) to the hidden layer during training")
    print("  3. Increase hidden dimension from 16 to 64")
    print("  4. Add a third GCN layer and observe whether depth helps or hurts")
    print()


if __name__ == "__main__":
    main()
