"""Graph Convolutional Network layer implementations."""


def gcn_layer(X, A_norm, W):
    """Single GCN layer: A_norm @ X @ W.

    Parameters
    ----------
    X      : ndarray (N, F_in)   -- input node features
    A_norm : sparse (N, N)       -- symmetrically normalised adjacency
    W      : ndarray (F_in, F_out) -- learnable weight matrix

    Returns
    -------
    ndarray (N, F_out) -- output node features
    """
    raise NotImplementedError("Implement gcn_layer")


def two_layer_gcn(X, A_norm, W1, W2):
    """Two-layer GCN: ReLU(A_norm @ X @ W1) then A_norm @ H @ W2.

    Returns logits of shape (N, num_classes).
    """
    raise NotImplementedError("Implement two_layer_gcn")
