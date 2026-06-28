# Paper Reproduction & Extension: Graph Neural Network Benchmark — Square 1 AI starter

**Part of [Square 1 AI](https://square1-tutor.vercel.app) · Advanced Machine Learning · Project 6.**

✅ **Data included.** The dataset is committed in [`dataset/`](dataset/) — the same standardized, 100% synthetic, Square 1-owned dataset every learner uses (no third-party or personal data). You can also download it as a single zip from the project page on Square 1.

🚀 **Start here.** Implement the function stubs (they `raise NotImplementedError`) until the contract tests pass, then build out the full solution described in the project brief. Nova reviews your code + git history.

MIT licensed — fork it, build on it, put it in your portfolio.

---

# Paper Reproduction & Extension: Graph Neural Network Benchmark

## Scenario

You are a junior ML researcher tasked with **reproducing the core experiment**
from *Semi-Supervised Classification with Graph Convolutional Networks*
(Kipf & Welling, 2017) from scratch -- no deep-learning framework graph
libraries allowed.

You will implement a two-layer GCN, train it on a synthetic citation network
that mirrors the Cora benchmark, and evaluate whether neighbourhood
aggregation genuinely helps semi-supervised node classification.

## What You Will Build

| Component | Description |
|-----------|-------------|
| **Data loader** | Parse the citation graph, build an adjacency matrix, and apply symmetric normalisation |
| **GCN layers** | Implement `A_norm @ X @ W` forward pass with ReLU activation |
| **Training loop** | Cross-entropy loss, gradient updates with weight decay, early stopping on validation accuracy |
| **Evaluation** | Test-set accuracy, confusion matrix, and comparison to the paper's reported ~81% on Cora |

## Deliverables

1. Working implementations in `gnn/data.py`, `gnn/layers.py`, `gnn/train.py`
2. All three contract tests in `tests/test_gnn.py` passing
3. A trained model achieving **>70% test accuracy** on the synthetic dataset
4. A short write-up (1--2 paragraphs) comparing your results to the original
   paper and proposing one extension (e.g., adding dropout, self-loops,
   deeper architecture)

## Quick Start

```bash
pip install -r requirements.txt
python run.py
```

## Dataset

The `dataset/` directory contains a synthetic citation network generated to
match Cora's structural properties. See `dataset/data_dictionary.md` for
details.
