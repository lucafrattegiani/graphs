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


def _validate_training_graph(graph, location, interpolation_method=None):
    """Check required graph attributes and complete ordered-pair edge metadata."""
    if getattr(graph, "num_nodes", None) is None:
        raise ValueError(f"{location} must have num_nodes available")
    for attribute in ("C", "x", "edge_index", "edge_attr"):
        if not isinstance(getattr(graph, attribute, None), torch.Tensor):
            raise ValueError(f"{location} must have tensor attribute {attribute}")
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
        n = graph.num_nodes
        _validate_size(n, f"{location}.num_nodes")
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
