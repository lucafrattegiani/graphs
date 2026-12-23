"""Velocity matching and composition of training objectives."""

from collections.abc import Mapping

import torch

from ..utils.preprocessing import broadcast_time

#--------------------------------------------------
#TRAINING OBJECTIVES
#--------------------------------------------------

def flow_matching_loss(prediction: Mapping[str, torch.Tensor], target: Mapping[str, torch.Tensor], lambda_A: float = 1.0,
    lambda_X: float = 1.0, lambda_F: float = 1.0, reduction: str = "mean") -> torch.Tensor:
    """
    Implements flow matching loss on graph instances:

    L_{CFM}(prediction, target) = lambda_A * MSE(delta_A_pred, delta_A_target) + lambda_X * MSE(delta_X_pred, delta_X_target) + lambda_F * MSE(delta_F_pred, delta_F_target)

    Parameters
    ----------
    prediction, target : mapping
        Dictionaries containing the same nonempty set of active components: A
        [B,N,N], optional X [B,N,d_x] and optional F [B,N,N,d_f].
    lambda_A, lambda_X, lambda_F : float, default = 1
        Relative weights of adjacency, node and edge velocity errors.
        Weights of absent components are ignored.
    reduction : {"mean", "sum", "none"}, default = "mean"
        Reduction over graphs after averaging entries within each component.

    Returns
    -------
    torch.Tensor
        Weighted sum of the active component MSEs, reduced over graphs.
        No additional normalization by the number of components is applied.
        Full pair matrices are used, including diagonal entries and states
        for missing edges. For symmetric tensors, both directions count.
    """
    # Sanity checks
    if reduction not in ("mean", "sum", "none"):
        raise ValueError("reduction must be 'mean', 'sum', or 'none'")
    if not prediction or prediction.keys() != target.keys():
        raise ValueError("Prediction and target must contain the same nonempty set of components")
    components = {"A": (lambda_A, 3), "X": (lambda_X, 3), "F": (lambda_F, 4)}
    if prediction.keys() - components.keys(): # Keys found in "prediction" but not in "components"
        raise ValueError("Loss components must be chosen from A, X and F")
    batch_size = None
    per_graph = None

    # Compute weighted MSE for each component
    for key in prediction: # Iterate over active components
        weight, ndim = components[key]

        # Dimensionality and shape checks
        predicted, expected = prediction[key], target[key]
        if predicted.ndim != ndim or predicted.shape != expected.shape:
            raise ValueError(f"{key} must have matching batched prediction and target shapes")
        if predicted.numel() == 0:
            raise ValueError("Loss inputs must be nonempty")
        if batch_size is None:
            batch_size = predicted.shape[0]
        if predicted.shape[0] != batch_size:
            raise ValueError("All loss components must have the same batch size")

        # Compute weighted MSE averaged over entries for each graph
        error = (predicted - expected).square().flatten(start_dim=1).mean(dim=1)
        weighted = weight * error
        per_graph = weighted if per_graph is None else per_graph + weighted
    if reduction == "none":
        return per_graph
    return per_graph.mean() if reduction == "mean" else per_graph.sum()

def endpoint_loss(prediction: Mapping[str, torch.Tensor], interpolation: Mapping[str, torch.Tensor], target: Mapping[str, torch.Tensor],
    t: float | torch.Tensor, lambda_A: float = 1.0, lambda_X: float = 1.0, lambda_F: float = 1.0, reduction: str = "mean") -> torch.Tensor:
    """
    Endpoint consistency MSE, defined as:

    L_{endpoint}(prediction, target) = MSE(final_prediction, target) = (1-t)^2 * L_{CFM}(prediction, target)

    Where:
        - final_prediction: estimate of the true graph obtained by evolving time t interpolation through the predicted velocity (final_prediciton = interpolation + (1-t) * delta_pred).
        - delta_pred: predicted velocity at time t.
        - target: true graph at time 1.
        - L_{CFM}: flow matching loss.
        
    Parameters
    ----------
    prediction : mapping
        Predicted velocities with A [B,N,N], optional X [B,N,d_x] and
        optional F [B,N,N,d_f].
    interpolation : mapping
        Graph state at time t, with the same keys and shapes as prediction.
    target : mapping
        Target graph components at time 1, not target velocities. Prediction,
        interpolation and target must contain the same nonempty component set.
    t : float or torch.Tensor
        Shared scalar time or one time per graph, with shape [B].
    lambda_A, lambda_X, lambda_F : float, default = 1
        Relative weights of endpoint reconstruction errors. Weights of absent
        components are ignored.
    reduction : {"mean", "sum", "none"}, default = "mean"
        Reduction over graphs after averaging entries within each component.

    Returns
    -------
    torch.Tensor
        Weighted endpoint MSE, scalar or shape [B] when reduction="none".
        Gradients propagate through the reconstructed endpoints.
    """
    if (not prediction or prediction.keys() != interpolation.keys()
            or prediction.keys() != target.keys()):
        raise ValueError("Prediction, interpolation and target must contain the same nonempty set of components")

    # Compute endpoint predictions only for the components provided.
    endpoints = {}
    for key in prediction:
        state, velocity = interpolation[key], prediction[key]
        if state.shape != velocity.shape:
            raise ValueError(f"{key} interpolation and predicted velocity shapes must match")
        # One remaining-time factor per graph, shared by all its entries.
        remaining_time = 1 - broadcast_time(t, velocity)
        endpoints[key] = state + remaining_time * velocity
    
    # MSE weighted-loss over predicted endpoints and target graphs
    return flow_matching_loss(
        endpoints, target, lambda_A=lambda_A, lambda_X=lambda_X,
        lambda_F=lambda_F, reduction=reduction,
    )


#--------------------------------------------------
#LOSS BUILDER
#--------------------------------------------------

def combine_losses(terms: Mapping[str, torch.Tensor], weights: Mapping[str, float] | None = None) -> torch.Tensor:
    """
    Combine multiple objectives selected for the model. Each objective is passed as a torch.Tensor ov actual values computed
    comparing prediciton and ground truth velocities.

    Parameters
    ----------
    terms : mapping
        Nonempty mapping of names to scalar loss tensors, such as: {"flow_matching": fm_loss, "endpoint": endpoint_loss}.
    weights : mapping or None
        Optional coefficient for each loss term; omitted coefficients are
        one.

    Returns
    -------
    torch.Tensor
        Scalar weighted total preserving all autograd connections.
    """
    # Sanity checks
    if not terms:
        raise ValueError("At least one loss term is required")

    # Assign correct weights
    weights = {} if weights is None else weights
    unknown = weights.keys() - terms.keys()
    if unknown:
        raise ValueError(f"Weights supplied for unknown loss terms: {sorted(unknown)}")

    # Compute weighted losses
    total = None
    device = None
    for name, value in terms.items():
        if not isinstance(value, torch.Tensor) or value.ndim != 0:
            raise ValueError(f"Loss term {name!r} must be a scalar tensor")
        if device is None:
            device = value.device
        if value.device != device:
            raise ValueError("All loss terms must share a device")
        weighted = weights.get(name, 1.0) * value
        total = weighted if total is None else total + weighted
    return total


def flow_matching_loss_storage(B: int, batch_elements: int, item_bytes: int) -> int:
    """
    Return allocation volume in bytes for computing the flow matching loss.

    Parameters
    ----------
    B : int
        Batch size.
    batch_elements : int
        Total entries across the batch for all tensors A, X and F.
    item_bytes : int
        Bytes per floating element, shared by predictions and targets.

    Returns
    -------
    int
        Total bytes required for flow matching loss computation due to the following components:
        
        residuals -> squares -> per-graph means -> weighted errors -> component sums -> final scalar mean 
    """
    # Residuals and squared residuals across A, X and F
    differences_elements = batch_elements
    squared_differences_elements = batch_elements

    # MSE reductions
    averaged_elements = 3 * B  # One per-graph mean for each component
    weighted_elements = 3 * B  # Apply lambda_A, lambda_X and lambda_F
    summed_elements = 2 * B  # Two sums combine the three component vectors
    final_mean_elements = 1  # Mean of the resulting per-graph loss vector
    reduction_elements = (
        averaged_elements + weighted_elements + summed_elements + final_mean_elements
    )
    flow_loss_elements = (
        differences_elements + squared_differences_elements + reduction_elements
    )
    return item_bytes * flow_loss_elements



def endpoint_loss_storage(B: int, batch_elements: int, item_bytes: int) -> int:
    """
    Return allocation volume in bytes for endpoint consistency.

    Parameters
    ----------
    B : int
        Batch size.
    batch_elements : int
        Total entries across batched A, X and F, including the factor B.
    item_bytes : int
        Bytes per floating element.

    Returns
    -------
    int
        Storage for endpoint consistency loss, due to the following components:
        
        remaining-time vectors -> predicted velocities -> reconstructed endpoints -> flow matching loss
    """
    remaining_time_elements = 3 * B  # Coordinate of (1-t) per component
    scaled_velocity_elements = batch_elements  # Predicted velocity at (1-t) per component
    reconstructed_endpoint_elements = batch_elements  # Reconstructed endpoint at time 1 per component
    reconstruction_elements = (
        remaining_time_elements + scaled_velocity_elements + reconstructed_endpoint_elements
    )
    # endpoint_loss calls the same MSE on reconstructed and target graphs.
    endpoint_bytes = (
        item_bytes * reconstruction_elements
        + flow_matching_loss_storage(B, batch_elements, item_bytes)
    )
    return endpoint_bytes

