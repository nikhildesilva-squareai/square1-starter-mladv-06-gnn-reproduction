# Data Dictionary -- Synthetic Citation Network

## Overview

This dataset is a **synthetic** citation network generated to mirror the
structural properties of the Cora benchmark commonly used in Graph Neural
Network research. It is intended for educational use and is fully
reproducible via `generate_dataset.py` with seed 42.

## Files

| File | Description |
|------|-------------|
| `nodes.csv` | 2708 nodes (papers). Columns: `node_id`, `class`, `feat_0` ... `feat_1432` |
| `edges.csv` | 10556 undirected citation edges. Columns: `source`, `target` (source < target) |
| `splits.json` | Train / val / test node-id lists |

## Graph Properties

| Property | Value |
|----------|-------|
| Nodes | 2708 |
| Edges (undirected) | 10556 |
| Features per node | 1433 (sparse binary, bag-of-words style) |
| Classes | 7 |
| Class distribution | {0: 387, 1: 387, 2: 387, 3: 387, 4: 387, 5: 387, 6: 386} |

## Planted Structure

1. **Community structure (homophily):** Nodes sharing the same class are
   5x more likely to share an edge than nodes of different
   classes. This is implemented as a stochastic block model.

2. **Feature--label correlation:** Each class has 50--100 "signature" features
   whose activation probability is elevated (0.08) relative to
   the background rate (0.012). A well-trained GCN should be
   able to exploit both the feature signal and the neighbourhood signal.

## Splits

| Split | Size | Selection |
|-------|------|-----------|
| Train | 140 | 20 per class (stratified) |
| Val   | 500 | Random from remainder |
| Test  | 2068 | Everything else |

## Reproducibility

Run `python generate_dataset.py` to regenerate. All randomness uses
`numpy.random.default_rng(42)`.
