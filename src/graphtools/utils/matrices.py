#Torch data and computations
import torch
from torch_geometric.data import Data
import networkx as nx
from ..validity import _graph_device

def inverse_shortest_path_matrix(graph: Data, device: torch.device | str | None = None,
                          sparse: bool = True) -> torch.Tensor:
    """
    Computes structural similarity between nodes according to shortest path distances.

    C_ij = 1 / (1 + d_ij) for connected pairs of nodes.
    C_ij = 0 for disconnected pairs of nodes.
    C_ii = 1 

    Parameters:
    ----------
    graph : torch_geometric.data.Data
        Graph data. Edge directions and weights are ignored.
    device : torch.device | str | None
        Output device. If None, follow edge_index (CPU if absent).
        Computation uses local CPU data; the input graph is not modified.
    sparse : bool
        Whether to return a sparse tensor. If False, returns a dense tensor.

    Returns:
    -------
    torch.Tensor
        Float32 dense or sparse COO matrix of shape (num_nodes, num_nodes).
        The sparse output is coalesced and stores only connected pairs,
        including the diagonal.
    """
    output_device = _graph_device(graph, device)
    device = torch.device("cpu")
    num_nodes = graph.num_nodes
    graph_nx = nx.Graph()
    graph_nx.add_nodes_from(range(num_nodes))
    if graph.edge_index is not None:
        graph_nx.add_edges_from(graph.edge_index.detach().cpu().t().tolist())

    if sparse:
        rows, columns, values = [], [], []
    else:
        matrix = torch.zeros((num_nodes, num_nodes), dtype = torch.float32, device = device)

    for source, distances in nx.all_pairs_shortest_path_length(graph_nx):
        targets = list(distances)
        inverse_distances = [1.0 / (1 + distances[target]) for target in targets]
        if sparse:
            rows.extend([source] * len(targets))
            columns.extend(targets)
            values.extend(inverse_distances)
        else:
            matrix[source, targets] = torch.tensor(inverse_distances, dtype = torch.float32, device = device)

    if sparse:
        indices = torch.tensor([rows, columns], dtype = torch.long, device = device)
        values = torch.tensor(values, dtype = torch.float32, device = device)
        with torch.sparse.check_sparse_tensor_invariants(enable = True):
            matrix = torch.sparse_coo_tensor(
                indices,
                values,
                size = (num_nodes, num_nodes),
                device = device,
            ).coalesce()

    return matrix.to(output_device)

def jaccard_similarity_matrix(graph: Data, device: torch.device | str | None = None,
                              sparse: bool = True) -> torch.Tensor:
    """
    Computes the Jaccard similarity between node neighborhoods.

    C_ij = |N(i) intersection N(j)| / |N(i) union N(j)|

    Parameters:
    ----------
    graph : torch_geometric.data.Data
        Graph data. Edge directions, weights, duplicates and self-loops
        do not affect the neighborhoods.
    device : torch.device | str | None
        Computation and output device. If None, follow edge_index (CPU if absent).
        The same Torch implementation runs on CPU and CUDA without modifying
        the input graph.
    sparse : bool
        Whether to return a sparse tensor. If False, returns a dense tensor.
        Computation uses dense intermediate matrices even for sparse output,
        requiring quadratic memory in the number of nodes.

    Returns:
    -------
    torch.Tensor
        Float32 dense or coalesced sparse COO matrix of shape
        (num_nodes, num_nodes). Sparse output stores only nonzero entries.
        Empty unions have similarity zero, including isolated-node diagonals.
    """
    device = _graph_device(graph, device)

    # Empty and singleton graphs have no neighbors once self-loops are excluded.
    # Handle them here because adjacency_matrix requires at least two nodes.
    num_nodes = graph.num_nodes
    if num_nodes < 2:
        similarity = torch.zeros((num_nodes, num_nodes), dtype = torch.float32, device = device)
        return similarity.to_sparse_coo().coalesce() if sparse else similarity

    # 1. Reuse the binary adjacency builder, then ignore edge direction and loops.
    # maximum keeps mutual edges equal to one rather than counting them twice.
    adjacency = adjacency_matrix(graph, normalized = False, device = device, sparse = False)
    adjacency = torch.maximum(adjacency, adjacency.T)
    adjacency.fill_diagonal_(0.0)

    # 2. Each row describes a neighborhood. Its dot product with another row
    # counts common neighbors: intersection[i, j] = sum_k A[i, k] * A[j, k].
    degrees = adjacency.sum(dim = 1)
    intersection = adjacency @ adjacency.T

    # 3. Inclusion-exclusion gives |N(i) union N(j)| = degree[i] + degree[j]
    # - intersection[i, j]. An empty union also has zero intersection; using
    # denominator one there yields zero without division by zero.
    union = degrees[:, None] + degrees[None, :] - intersection
    similarity = intersection / union.clamp_min(1.0)

    # 4. Sparse output drops zero similarities; computation above remains dense.
    return similarity.to_sparse_coo().coalesce() if sparse else similarity

def adjacency_matrix(graph: Data, normalized: bool = False, device: torch.device | str | None = None,
                     sparse: bool = True) -> torch.Tensor:
    """
    Computes the adjacency matrix of a graph:

    A_ij = w_{ij}

    w_{ij} = Edge weight between nodes i and j (1 if unweighted)

    If normalized, it is defined as:

    A_norm = D^(-1/2) A D^(-1/2)

    A = Adjacency matrix
    D = Diagonal degree matrix

    Parameters:
    ----------
    graph : torch_geometric.data.Data
        Graph data.
    normalized : bool
        Whether to symmetrically normalize the adjacency matrix.
    device : torch.device | str
        Device to perform computations on.
    sparse : bool
        Whether to return a sparse tensor. If False, returns a dense tensor.

    Returns:
    -------
    torch.Tensor
        Dense or sparse COO adjacency matrix of shape (num_nodes, num_nodes).
    """
    device = _graph_device(graph, device)
    num_nodes = graph.num_nodes
    if num_nodes < 2:  # Nan values for graphs with less than 2 nodes
        raise ValueError("Graph must have at least 2 nodes")

    # No edges case
    if graph.edge_index is None:
        edge_index = torch.empty((2, 0), dtype = torch.long, device = device)
    else:
        edge_index = graph.edge_index.to(device)

    if not sparse:
        # Initialize dense adjacency matrix
        A = torch.zeros((num_nodes, num_nodes), dtype = torch.float32, device = device)
        A[edge_index[0], edge_index[1]] = 1.0

        # Degree normalization
        if normalized:
            degrees = A.sum(dim = 1)
            inv_sqrt_degrees = torch.zeros_like(degrees)
            non_isolated = degrees > 0
            inv_sqrt_degrees[non_isolated] = degrees[non_isolated].rsqrt()
            A = inv_sqrt_degrees[:, None] * A * inv_sqrt_degrees[None, :]

        adjacency = A

    else:
        # Initialize sparse adjacency matrix and merge repeated edges
        values = torch.ones(edge_index.size(1), dtype = torch.float32, device = device)
        with torch.sparse.check_sparse_tensor_invariants(enable = True):
            adjacency = torch.sparse_coo_tensor(
                edge_index,
                values,
                size = (num_nodes, num_nodes),
                device = device,
            ).coalesce()
        indices = adjacency.indices()
        values = torch.ones(indices.size(1), dtype = torch.float32, device = device)

        # Degree normalization
        if normalized:
            degrees = torch.zeros(num_nodes, dtype = values.dtype, device = device)
            degrees.index_add_(0, indices[0], values)
            inv_sqrt_degrees = torch.zeros_like(degrees)
            non_isolated = degrees > 0
            inv_sqrt_degrees[non_isolated] = degrees[non_isolated].rsqrt()
            values = values * inv_sqrt_degrees[indices[0]] * inv_sqrt_degrees[indices[1]]

        with torch.sparse.check_sparse_tensor_invariants(enable = True):
            adjacency = torch.sparse_coo_tensor(
                indices,
                values,
                size = (num_nodes, num_nodes),
                device = device,
                is_coalesced = True,
            )

    return adjacency

def laplacian_matrix(graph: Data, normalized: bool = True, device: torch.device | str | None = None,
                     sparse: bool = True) -> torch.Tensor:
    """
    Computes the Laplacian matrix of a graph. Defined as:

    L = D - A -> Non normalized
    L_norm = D^(-1/2) L D^(-1/2) -> Normalized

    A = Adjacency matrix
    D = Diagonal degree matrix

    Parameters:
    ----------
    graph : torch_geometric.data.Data
        Graph data.
    normalized : bool
        Whether to symmetrically normalize the Laplacian matrix.
    device : torch.device | str
        Device to perform computations on.
    sparse : bool
        Whether to return a sparse tensor. If False, returns a dense tensor.

    Returns:
    -------
    torch.Tensor
        Dense or sparse COO Laplacian matrix of shape (num_nodes, num_nodes).
    """
    device = _graph_device(graph, device)
    adjacency = adjacency_matrix(graph, normalized = False, device = device, sparse = sparse)
    num_nodes = graph.num_nodes

    if not sparse:
        degrees = adjacency.sum(dim = 1)

        if normalized:
            inv_sqrt_degrees = torch.zeros_like(degrees)
            non_isolated = degrees > 0
            inv_sqrt_degrees[non_isolated] = degrees[non_isolated].rsqrt()
            laplacian = -inv_sqrt_degrees[:, None] * adjacency * inv_sqrt_degrees[None, :]
            diagonal = torch.arange(num_nodes, device = device)
            laplacian[diagonal, diagonal] += non_isolated.to(laplacian.dtype)
        else:
            laplacian = torch.diag(degrees) - adjacency

    else:
        indices = adjacency.indices()
        adjacency_values = adjacency.values()
        degrees = torch.zeros(num_nodes, dtype = adjacency_values.dtype, device = device)
        degrees.index_add_(0, indices[0], adjacency_values)
        non_isolated_nodes = torch.nonzero(degrees > 0, as_tuple = False).flatten()
        diagonal_indices = torch.stack((non_isolated_nodes, non_isolated_nodes))

        if normalized:
            inv_sqrt_degrees = torch.zeros_like(degrees)
            inv_sqrt_degrees[non_isolated_nodes] = degrees[non_isolated_nodes].rsqrt()
            edge_values = (
                -adjacency_values
                * inv_sqrt_degrees[indices[0]]
                * inv_sqrt_degrees[indices[1]]
            )
            diagonal_values = torch.ones(non_isolated_nodes.numel(), dtype = adjacency_values.dtype, device = device)
        else:
            edge_values = -adjacency_values
            diagonal_values = degrees[non_isolated_nodes]

        laplacian_indices = torch.cat((indices, diagonal_indices), dim = 1)
        laplacian_values = torch.cat((edge_values, diagonal_values))

        with torch.sparse.check_sparse_tensor_invariants(enable = True):
            laplacian = torch.sparse_coo_tensor(
                laplacian_indices,
                laplacian_values,
                size = (num_nodes, num_nodes),
                device = device,
            ).coalesce()

    return laplacian

def random_walk_matrix(graph: Data, device: torch.device | str | None = None,
                       sparse: bool = True, lazy: bool = True) -> torch.Tensor:
    """
    Computes the random walk transition matrix of a graph. Defined as:

    P = D^(-1) A
    P_lazy = 1/2 (I_n + P)

    A = Adjacency matrix
    D = Diagonal degree matrix
    I_n = Identity matrix

    Parameters:
    ----------
    graph : torch_geometric.data.Data
        Graph data.
    device : torch.device | str
        Device to perform computations on.
    sparse : bool
        Whether to return a sparse tensor. If False, returns a dense tensor.
    lazy : bool
        Whether to return the lazy random walk matrix.

    Returns:
    -------
    torch.Tensor
        Dense or sparse COO random walk matrix of shape (num_nodes, num_nodes).
        In the non-lazy case, rows associated with isolated nodes contain only
        zeros.
    """
    device = _graph_device(graph, device)
    adjacency = adjacency_matrix(graph, normalized = False, device = device, sparse = sparse)
    num_nodes = graph.num_nodes

    if not sparse:
        degrees = adjacency.sum(dim = 1)
        inv_degrees = torch.zeros_like(degrees)
        non_isolated = degrees > 0
        inv_degrees[non_isolated] = degrees[non_isolated].reciprocal()
        random_walk = inv_degrees[:, None] * adjacency

        if lazy:
            identity = torch.eye(num_nodes, dtype = random_walk.dtype, device = device)
            random_walk = 0.5 * (identity + random_walk)

    else:
        indices = adjacency.indices()
        adjacency_values = adjacency.values()
        degrees = torch.zeros(num_nodes, dtype = adjacency_values.dtype, device = device)
        degrees.index_add_(0, indices[0], adjacency_values)
        values = adjacency_values / degrees[indices[0]]

        if lazy:
            diagonal = torch.arange(num_nodes, device = device)
            identity_indices = torch.stack((diagonal, diagonal))
            indices = torch.cat((indices, identity_indices), dim = 1)
            identity_values = torch.ones(num_nodes, dtype = values.dtype, device = device)
            values = 0.5 * torch.cat((values, identity_values))

            with torch.sparse.check_sparse_tensor_invariants(enable = True):
                random_walk = torch.sparse_coo_tensor(
                    indices,
                    values,
                    size = (num_nodes, num_nodes),
                    device = device,
                ).coalesce()
        else:
            with torch.sparse.check_sparse_tensor_invariants(enable = True):
                random_walk = torch.sparse_coo_tensor(
                    indices,
                    values,
                    size = (num_nodes, num_nodes),
                    device = device,
                    is_coalesced = True,
                )

    return random_walk

def edge_feature_tensor(graph: Data, device: torch.device | str | None = None) -> torch.Tensor:
    """Build symmetric dense edge feature tensor from graph edge attribute list.

    Parameters
    ----------
    graph : torch_geometric.data.Data
        edge_attr must have shape [num_edges, d_features], aligned with
        edge_index. Every unordered node pair, including self-loops, must have at
        least one entry across edge_index/edge_attr and the optional
        missing_edge_index/missing_edge_attr pair. Missing pairs are stored
        once in canonical direction and mirrored in the result. Diagonal
        features are read from self-loop entries in the same way.
    device : torch.device | str | None, default = None
        Computation and output device.

    Returns
    -------
    torch.Tensor
        Symmetric [num_nodes, num_nodes, d_features] tensor preserving the
        dtype of edge_attr. Missing pairs produce errors.
    """
    attributes = getattr(graph, "edge_attr", None)
    edges = getattr(graph, "edge_index", None)

    # Sanity checks
    if not isinstance(attributes, torch.Tensor):
        raise ValueError("graph.edge_attr must exist and be a tensor")
    if attributes.ndim != 2 or attributes.shape[1] < 1:
        raise ValueError("graph.edge_attr must have shape [num_edges, d_features] with d_features > 0")
    if not isinstance(edges, torch.Tensor) or edges.ndim != 2 or edges.shape[0] != 2:
        raise ValueError("graph.edge_index must have shape [2, num_edges]")

    missing_edges = getattr(graph, "missing_edge_index", None)
    missing_attributes = getattr(graph, "missing_edge_attr", None)
    if (missing_edges is None) != (missing_attributes is None):
        raise ValueError("missing_edge_index and missing_edge_attr must be supplied together")
    if missing_edges is not None:
        if not isinstance(missing_edges, torch.Tensor) or missing_edges.ndim != 2 or missing_edges.shape[0] != 2:
            raise ValueError("missing_edge_index must have shape [2, num_missing_pairs]")
        if not isinstance(missing_attributes, torch.Tensor) or missing_attributes.shape != (missing_edges.shape[1], attributes.shape[1]):
            raise ValueError("missing_edge_attr must match missing_edge_index and edge_attr feature width")
        if missing_attributes.dtype != attributes.dtype:
            raise ValueError("missing_edge_attr and edge_attr must have the same dtype")

    n = graph.num_nodes
    device = _graph_device(graph, device, attributes=(
        "edge_index", "edge_attr", "missing_edge_index", "missing_edge_attr"
    ))
    edges = edges.to(device)
    attributes = attributes.to(device)
    if missing_edges is not None:
        edges = torch.cat((edges, missing_edges.to(device)), dim=1)
        attributes = torch.cat((attributes, missing_attributes.to(device)), dim=0)

    # Canonicalize directions and group all entries for each unordered pair.
    pairs, inverse = torch.unique(edges.sort(dim=0).values.T, dim=0, return_inverse=True)
    required = n * (n + 1) // 2
    if pairs.shape[0] != required:
        raise ValueError(
            f"Features are required for every node pair, including self-loops: "
            f"found {pairs.shape[0]} of {required} unordered pairs"
        )
    result = attributes.new_zeros((n, n, attributes.shape[1]))
    if required == 0:
        return result
    order = torch.argsort(inverse, stable=True)
    sorted_groups = inverse[order]
    first = torch.ones_like(sorted_groups, dtype=torch.bool)
    first[1:] = sorted_groups[1:] != sorted_groups[:-1]
    values = attributes[order[first]]
    if not torch.equal(attributes, values[inverse]):
        raise ValueError("Features for reverse or duplicate edges must be identical")
    result[pairs[:, 0], pairs[:, 1]] = values
    result[pairs[:, 1], pairs[:, 0]] = values
    return result
