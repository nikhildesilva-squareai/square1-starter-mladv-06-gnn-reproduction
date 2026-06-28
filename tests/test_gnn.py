"""Contract tests for the GCN implementation.

Uses a tiny hand-built graph (5 nodes, 6 edges, 3 features, 2 classes)
so tests run instantly and do not depend on the full dataset.
"""

import numpy as np
import scipy.sparse as sp

from gnn.data import normalize_adjacency
from gnn.layers import gcn_layer
from gnn.train import init_weights

# ---------------------------------------------------------------------------
# Tiny fixture graph
# ---------------------------------------------------------------------------
# 5 nodes, edges: 0-1, 0-2, 1-2, 2-3, 3-4, 1-4  (undirected)
_ROWS = [0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 4, 4]
_COLS = [1, 2, 0, 2, 4, 0, 1, 3, 2, 4, 1, 3]
_DATA = [1] * 12
ADJ = sp.csr_matrix((_DATA, (_ROWS, _COLS)), shape=(5, 5))

# 5 nodes x 3 features
X = np.array(
    [
        [1, 0, 1],
        [0, 1, 1],
        [1, 1, 0],
        [0, 0, 1],
        [1, 0, 0],
    ],
    dtype=np.float64,
)

N_NODES = 5
N_FEATURES = 3
HIDDEN_DIM = 4
OUTPUT_DIM = 2


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_normalize_adjacency_row_sums():
    """After symmetric normalisation D^{-1/2} A D^{-1/2}, each row sum
    should equal sum_j(1 / sqrt(d_i * d_j)) for neighbours j of i.
    Row sums are bounded and not all ones (unlike row-stochastic)."""
    A_norm = normalize_adjacency(ADJ)

    assert A_norm.shape == (N_NODES, N_NODES), "Shape must stay (N, N)"

    row_sums = np.array(A_norm.sum(axis=1)).flatten()

    # Row sums should be strictly positive (every node has >= 1 edge)
    assert np.all(row_sums > 0), "All row sums must be positive"

    # Row sums should NOT all be 1.0 (that would be row-stochastic, not
    # symmetric normalisation)
    assert not np.allclose(row_sums, 1.0), (
        "Symmetric normalisation should not produce uniform row sums"
    )

    # Each row sum should be <= degree of that node (bounded above)
    degrees = np.array(ADJ.sum(axis=1)).flatten()
    assert np.all(row_sums <= degrees + 1e-9), "Row sums must be bounded by degree"


def test_gcn_layer_output_shape():
    """gcn_layer(X, A_norm, W) must return (N, hidden_dim)."""
    A_norm = normalize_adjacency(ADJ)
    W = np.ones((N_FEATURES, HIDDEN_DIM), dtype=np.float64) * 0.1

    out = gcn_layer(X, A_norm, W)

    assert isinstance(out, np.ndarray), "Output must be a numpy array"
    assert out.shape == (N_NODES, HIDDEN_DIM), (
        f"Expected ({N_NODES}, {HIDDEN_DIM}), got {out.shape}"
    )


def test_init_weights_shapes():
    """init_weights must return (W1, W2) with correct shapes."""
    W1, W2 = init_weights(N_FEATURES, HIDDEN_DIM, OUTPUT_DIM, seed=0)

    assert isinstance(W1, np.ndarray), "W1 must be a numpy array"
    assert isinstance(W2, np.ndarray), "W2 must be a numpy array"
    assert W1.shape == (N_FEATURES, HIDDEN_DIM), (
        f"W1: expected ({N_FEATURES}, {HIDDEN_DIM}), got {W1.shape}"
    )
    assert W2.shape == (HIDDEN_DIM, OUTPUT_DIM), (
        f"W2: expected ({HIDDEN_DIM}, {OUTPUT_DIM}), got {W2.shape}"
    )
