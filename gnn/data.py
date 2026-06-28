"""Load and preprocess the citation-network graph."""


def load_graph(data_dir):
    """Load the citation graph from CSVs.

    Return dict with:
        'features'  -- NxF tensor (float32)
        'labels'    -- N tensor (int)
        'adj'       -- NxN sparse adjacency matrix (scipy CSR)
        'splits'    -- dict with 'train', 'val', 'test' index arrays
    """
    raise NotImplementedError("Implement load_graph")


def normalize_adjacency(adj):
    """Symmetric normalization: D^{-1/2} A D^{-1/2}.

    Return normalized sparse matrix (scipy CSR, float64).
    """
    raise NotImplementedError("Implement normalize_adjacency")
