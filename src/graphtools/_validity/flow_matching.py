"""Validation helpers for flow matching."""

import torch
from .execution import _validate_size


def _validate_endpoints(source, target):
    if not isinstance(source, torch.Tensor) or not isinstance(target, torch.Tensor):
        raise TypeError("source and target must be tensors")
    if source.shape != target.shape:
        raise ValueError("Endpoint shapes must match")
    if source.device != target.device:
        raise ValueError("Endpoints must share a device")
    if not source.is_floating_point() or not target.is_floating_point():
        raise TypeError("Endpoints must be floating-point tensors")


def _validate_training_graph(graph, location, interpolation_method=None, graph_components=None,
                             node_dim=None, edge_dim=None):
    """Check training attributes selected by graph_components.

    None and {} require topology and the structural cost C only. Declaring x
    or edge_attr enables their checks, irrespective of property list contents.
    Missing-pair metadata is checked only when edge features are selected and
    no dense F takes precedence. Optional node_dim and edge_dim check the
    effective feature widths expected by the model, including imputation.
    Property configuration is validated by GraphFlow.
    """
    graph_components = {} if graph_components is None else graph_components
    n = getattr(graph, "num_nodes", None)
    if n is None:
        raise ValueError(f"{location} must have num_nodes available")
    _validate_size(n, f"{location}.num_nodes")
    required = ["C", "edge_index"]
    required.extend(name for name in ("x", "edge_attr") if name in graph_components)
    for attribute in required:
        if not isinstance(getattr(graph, attribute, None), torch.Tensor):
            raise ValueError(f"{location} must have tensor attribute {attribute}")

    edges = graph.edge_index
    if edges.ndim != 2 or edges.shape[0] != 2 or edges.dtype != torch.long:
        raise ValueError(f"{location}: edge_index must be a long tensor of shape [2, E]")
    if ((edges < 0) | (edges >= n)).any():
        raise ValueError(f"{location}: edge indices must be between 0 and num_nodes - 1")
    if "x" in graph_components:
        if graph.x.ndim != 2 or graph.x.shape[0] != n or graph.x.shape[1] < 1:
            raise ValueError(f"{location}: x must have shape [num_nodes, node_dim] with node_dim > 0")
        if node_dim is not None and graph.x.shape[1] != node_dim:
            raise ValueError(f"{location}: node feature width must match node_dim={node_dim}")
    if "edge_attr" not in graph_components:
        return  # Ignore all edge-feature metadata, including a supplied dense F.
    features = graph.edge_attr
    if features.ndim != 2 or features.shape[0] != edges.shape[1] or features.shape[1] < 1:
        raise ValueError(f"{location}: edge_attr must have shape [E, d] aligned with edge_index, with d > 0")

    # Dense F takes precedence; otherwise account for a new missing-edge category.
    F = getattr(graph, "F", None)
    width = features.shape[1]
    complete = (getattr(graph, "missing_edge_index", None) is not None
                and getattr(graph, "missing_edge_attr", None) is not None)
    if F is not None:
        if not isinstance(F, torch.Tensor) or F.ndim != 3 or F.shape[:2] != (n, n) or F.shape[2] < 1:
            raise ValueError(f"{location}: F must have shape [num_nodes, num_nodes, edge_dim]")
        width = F.shape[2]
    elif not complete and isinstance(interpolation_method, str) and interpolation_method == "discrete":
        width += 1
    if edge_dim is not None and width != edge_dim:
        raise ValueError(f"{location}: edge feature width after interpolation must match edge_dim={edge_dim}")

    # A supplied dense F already contains the pair features.
    if interpolation_method is None and getattr(graph, "F", None) is None:
        missing = [name for name in ("missing_edge_index", "missing_edge_attr")
                   if getattr(graph, name, None) is None]
        if missing:
            raise ValueError(
                f"{location} is missing {', '.join(missing)}: "
                "provide both missing-edge attributes or specify interpolation_method "
                "in feature_extraction_kwargs"
            )
    # Supplied missing-edge data are preserved even when a policy is
    # selected. Validate them before FGW, unless dense F takes precedence.
    if (getattr(graph, "F", None) is None
            and getattr(graph, "missing_edge_index", None) is not None
            and getattr(graph, "missing_edge_attr", None) is not None):
        for indices, features in ((graph.edge_index, graph.edge_attr),
                                  (graph.missing_edge_index, graph.missing_edge_attr)):
            if (not isinstance(indices, torch.Tensor) or indices.ndim != 2
                    or indices.shape[0] != 2 or indices.dtype != torch.long):
                raise ValueError(f"{location}: edge indices must be long tensors of shape [2, E]")
            if (not isinstance(features, torch.Tensor) or features.ndim != 2
                    or features.shape[0] != indices.shape[1] or features.shape[1] < 1):
                raise ValueError(f"{location}: edge features must have shape [E, d] aligned with indices")
            if ((indices < 0) | (indices >= n)).any():
                raise ValueError(f"{location}: edge indices must be between 0 and num_nodes - 1")
        if (graph.edge_attr.shape[1] != graph.missing_edge_attr.shape[1]
                or graph.edge_attr.dtype != graph.missing_edge_attr.dtype):
            raise ValueError(f"{location}: existing and missing edge features must share width and dtype")

        # Ordered-pair keys detect missing directions, duplicates and
        # overlap without allocating the dense [n, n, d] tensor.
        pair_indices = torch.cat((graph.edge_index,
                                  graph.missing_edge_index.to(graph.edge_index.device)), dim=1)
        pair_keys = pair_indices[0] * n + pair_indices[1]
        if pair_keys.numel() != n * n or torch.unique(pair_keys).numel() != n * n:
            raise ValueError(
                f"{location}: existing and missing edges must cover every ordered node pair "
                "exactly once, including both directions and self-loops"
            )
        del pair_indices, pair_keys
