import sys

import torch
from tqdm import tqdm
from torch_geometric.data import Batch, Data

from ..utils.matrices import adjacency_matrix, edge_feature_tensor
from ..utils.preprocessing import interpolate_missing_edge_states
from ..validity import _floating_dtype, _graph_device


def extract_features(graph: Data, device: torch.device | str | None = None,
                  dtype: torch.dtype | None = None,
                  interpolation_method: str | torch.Tensor | None = None) -> Data:
    """
    Return a new continuous Data with A, num_nodes and optional x and F.

    Parameters
    ----------
    graph : torch_geometric.data.Data
        Graph with num_nodes and either A or edge_index. Node features x and
        edge features F/edge_attr are optional. Existing A and F take precedence
        over sparse attributes; only missing components are constructed.
    device : torch.device | str | None, default = None
        Device to place the output graph on. If None, the device of the input graph is used.
    dtype : torch.dtype | None, default = None
        Floating-point dtype to use for the output graph.
    interpolation_method : str | torch.Tensor | None, default = None
        Missing-edge policy forwarded to interpolate_missing_edge_states.

    Returns
    -------
    torch_geometric.data.Data
        New graph with A and num_nodes; x and F are included when available.
    """

    if not isinstance(graph, Data) or isinstance(graph, Batch):
        raise TypeError("graph must be a single torch_geometric.data.Data")
    n = graph.num_nodes
    if not isinstance(n, int) or isinstance(n, bool) or n < 1:
        raise ValueError("graph.num_nodes must be a positive integer")
    A, x, F = (getattr(graph, name, None) for name in ("A", "x", "F"))
    consumed = []
    if A is not None:
        if not isinstance(A, torch.Tensor) or A.shape != (n, n):
            raise ValueError("graph.A must have shape [num_nodes, num_nodes]")
        consumed.append("A")
    else:
        edges = getattr(graph, "edge_index", None)
        if not isinstance(edges, torch.Tensor) or edges.ndim != 2 or edges.shape[0] != 2 or edges.dtype != torch.long:
            raise ValueError("graph.edge_index must be a long tensor with shape [2, num_edges]")
        consumed.append("edge_index")
    if x is not None:
        if not isinstance(x, torch.Tensor) or x.ndim != 2 or x.shape[0] != n or x.shape[1] < 1:
            raise ValueError("graph.x must have shape [num_nodes, node_dim]")
        consumed.append("x")
    build_F = F is None and getattr(graph, "edge_attr", None) is not None
    if F is not None:
        if not isinstance(F, torch.Tensor) or F.ndim != 3 or F.shape[:2] != (n, n) or F.shape[2] < 1:
            raise ValueError("graph.F must have shape [num_nodes, num_nodes, edge_dim]")
        consumed.append("F")
    elif build_F:
        edges, features = graph.edge_index, graph.edge_attr
        if not isinstance(edges, torch.Tensor) or edges.ndim != 2 or edges.shape[0] != 2 or edges.dtype != torch.long:
            raise ValueError("graph.edge_index must be a long tensor with shape [2, num_edges]")
        if not isinstance(features, torch.Tensor) or features.ndim != 2 or features.shape[0] != edges.shape[1]:
            raise ValueError("graph.edge_attr must have one feature row per edge_index column")
        consumed.extend(("edge_index", "edge_attr"))
        if (getattr(graph, "missing_edge_index", None) is not None
                and getattr(graph, "missing_edge_attr", None) is not None):
            consumed.extend(("missing_edge_index", "missing_edge_attr"))
    device = _graph_device(graph, device, attributes=tuple(consumed))
    if dtype is None:
        tensors = [getattr(graph, name) for name in consumed]
        if build_F and isinstance(interpolation_method, torch.Tensor):
            tensors.append(interpolation_method)
        dtype = torch.promote_types(torch.float32, _floating_dtype(*tensors))
    if not isinstance(dtype, torch.dtype) or not dtype.is_floating_point:
        raise TypeError("dtype must be a floating-point torch.dtype or None")

    # Existing continuous components take precedence over sparse attributes.
    # This preserves soft connections when preparing an already aligned graph.
    if A is None:
        A = (adjacency_matrix(graph, device=device, sparse=False) if n > 1
             else torch.tensor([[graph.edge_index.shape[1] > 0]], device=device, dtype=dtype))
    if build_F:
        edge_graph = interpolate_missing_edge_states(graph, interpolation_method, device=device)
        F = edge_feature_tensor(edge_graph, device=device)
    output = Data(num_nodes=n, A=A.to(device=device, dtype=dtype).clone())
    if x is not None:
        output.x = x.to(device=device, dtype=dtype).clone()
    if F is not None:
        output.F = F.to(device=device, dtype=dtype).clone()
    return output