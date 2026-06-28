"""Training and evaluation routines for the two-layer GCN."""


def init_weights(input_dim, hidden_dim, output_dim, seed=42):
    """Initialise W1 (input_dim x hidden_dim) and W2 (hidden_dim x output_dim)
    with Xavier uniform initialisation.

    Returns
    -------
    (W1, W2) : tuple of ndarray
    """
    raise NotImplementedError("Implement init_weights")


def train_gcn(graph, hidden_dim=16, lr=0.01, epochs=200, weight_decay=5e-4):
    """Train a two-layer GCN on the loaded graph.

    Parameters
    ----------
    graph        : dict returned by load_graph
    hidden_dim   : int, hidden-layer width
    lr           : float, learning rate
    epochs       : int, number of training epochs
    weight_decay : float, L2 regularisation coefficient

    Returns
    -------
    dict with 'W1', 'W2', 'train_losses', 'val_accuracies'
    """
    raise NotImplementedError("Implement train_gcn")


def evaluate(graph, W1, W2):
    """Evaluate on the test split.

    Returns
    -------
    dict with 'accuracy' (float), 'predictions' (ndarray),
              'confusion_matrix' (ndarray)
    """
    raise NotImplementedError("Implement evaluate")
