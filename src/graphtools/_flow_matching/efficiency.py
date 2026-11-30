"""Analytical memory estimates for graph flow-matching training."""

import math
from numbers import Real

import torch

from ..utils.efficiency import graph_size, cpu_storage, gpu_storage, gradients_storage, optimizer_storage
from .training import graph_preparation_storage
from .losses import flow_matching_loss_storage, endpoint_loss_storage

#--------------------------------------------------
# DEVICE-SPECIFIC DEFAULTS: VALUES HAVE BEEN CALIBRATED 
# THROUGH EMPIRICAL MEASUREMENTS
#--------------------------------------------------
RAM_SAFETY_FACTORS = {
    "embeddings": 1.5,
    "optimizer_workspace": 1.0,
    "loss_workspace": 1.0,
    "pot_workspace": 11.0,
}

GPU_SAFETY_FACTORS = {
    "embeddings": 3.0,
    "optimizer_workspace": 2.0,
    "loss_workspace": 1.0,
    "pot_workspace": 4.0,
}

#--------------------------------------------------
#RAM STORAGES
#--------------------------------------------------

def estimate_ram_storage(source, target, model, optimizer, batch_size: int,
                         device: torch.device | str = "cpu",
                         feature_extraction_kwargs: dict | None = None,
                         safety_factors: dict[str, float] | None = None,
                         loss_kwargs: dict | None = None,
                         alignment_kwargs: dict | None = None,
                         coupling_storage_kwargs: dict | None = None,
                         source_size_percentile: float = 100.0) -> dict:
    """
    Estimate tensor RAM demand of train_model() function given input data and model configuration under some assumptions and
    approximations of memory usage.

    Parameters
    ----------
    source, target : sequence of Data
        Original datasets, including C. Only attributes allocated on CPU are counted; GPU tensors are excluded.
    model : GraphVelocityField
        Selected model. Only parameters allocated on CPU are counted; GPU tensors are excluded.
    optimizer : torch.optim.Optimizer
        Optimizer attached to model. 
            - device : "cpu" -> Evaluates memory requirements considering all CPU-resident tensors.
            - device : "cuda" -> Evaluates memory requirements only for typical instances always allocated on CPU.
    batch_size : int
        Maximum number of paired graphs per training minibatch.
    device : str or torch.device, default = "cpu"
        Selected training device to estimate memory requirements:
            - device : "cpu" -> Network embeddings, parameters and gradients, FGW couplings, loss values and 
            graph representations considered on CPU.
            - device : "cuda" -> Network embeddings,parameters and gradients, FGW couplings, loss values and 
            graph representations considered on GPU.
    feature_extraction_kwargs : dict or None
        Missing-edge interpolation options.
    safety_factors : dict or None
        Uses RAM_SAFETY_FACTORS when None; supplied keys override these defaults.
        Optional component multipliers for taking into account differences from assumptions on memory management: 
            - embeddings: latent tensors uncertainty.
            - optimizer_workspace: CPU parameter additonal storage possibly used during optimizer steps.
            - loss_workspace: multiplier for the explicit forward loss allocation.
            - pot_workspace: additional internal POT workspace multiplier.
        Process overhead and allocator caches remain excluded; these multipliers
        are not a measurement or a bound for either of those contributions.
    loss_kwargs : dict or None
        Training loss options: 
        "beta_endpoint" : float > 0 -> Includes memory for endpoint reconstruction.
    coupling_storage_kwargs : dict or None
        pair_batch_size for the coupling estimate. Configure the POT workspace
        allowance through safety_factors["pot_workspace"].
    alignment_kwargs : dict or None
        Alignment options; exclude_missing_edges controls mask/normalization storage.
    source_size_percentile : float, default = 100
        Nearest-rank percentile of source node counts, in (0, 100]. The selected
        size is repeated B times. Values below 100 exclude larger source graphs
        and do not bound the peak of all possible training batches.

    Returns
    -------
    dict
        All memory values are in bytes. The report contains three sections:

        persistent_memory : dict
            Base storage retained across training operations:

            - dataset_bytes: existing CPU storage of dataset tensor attributes.
            - parameter_bytes: existing CPU storage of model parameters.
            - buffer_bytes: existing CPU storage of model buffers.
            - gradient_bytes: expected parameter-gradient storage for CPU training.
            - optimizer_bytes: expected steady-state CPU optimizer accumulators.


        temporary_memory : dict
            Storage created while processing a minibatch, relative to the
            persistent memory.

            - phase_bytes: accounts for memory storage required during training phases.
              Preparation includes the coupling peak and retained plans during
              alignment. Coupling outputs are released before stacking/training:

                - preparation: includes CPU linear-assignment storage even for
                  CUDA training: the host copy of C when needed, SciPy's float64
                  cost conversion and two int64 index arrays. Internal solver
                  workspace is excluded. For CPU training this allowance is
                  added conservatively to the preparation peak.
                  Maximum representation storage during alignment
                  (source_prepared, target_prepared, target_aligned) or stacking
                  (source_prepared, target_aligned, source_groups, target_groups).
                - forward_backward: memory occupied in the forward-backward pass composed by:
                    - prepared: memory for source-target graphs of the current batchin the G = (A, X, F) representation. 
                    - representations_bytes: memory for time "t" interpolations, velocities and predicted velocities. 
                    - embeddings_bytes: memory for network embeddings.
                    - loss_workspace_bytes: memory for loss tensors. 
                - optimizer_step: memory occupied during the optimizer step (ASSUMPTION: memory occupied by 
                representation_bytes + activation_bytes + loss_workspace_bytes is freed in this step):
                    - prepared: memory for source-target graphs of the current batchin the G = (A, X, F) representation.
                    - parameter_updates: memory for parameter updates (ASSUMPTION: memory is multiplied by an estimated safety factor).

            - network_components_bytes: breakdown of the network contribution only: 
                - representations_bytes: see above.
                - embeddings_bytes: see above.
                - loss_workspace_bytes: see above.
            - peak_bytes: largest phase_bytes value after component multipliers.

        peak_memory : float
            Total estimated peak memory usage in bytes, computed as:
                peak_memory = persistent_memory["total_bytes"] + temporary_memory["peak_bytes"]
        """

    factors = RAM_SAFETY_FACTORS.copy()
    supplied = dict(safety_factors or {})
    if supplied.keys() - factors.keys():
        raise ValueError(f"Unknown safety factors; choose from {tuple(factors)}")
    factors.update(supplied)
    for name, value in factors.items():
        minimum = 0 if name == "pot_workspace" else 1
        if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) or value < minimum:
            raise ValueError(f"Safety factor {name} must be finite and >= {minimum}")
    if "pot_workspace_factor" in (coupling_storage_kwargs or {}):
        raise ValueError("Set POT workspace via safety_factors['pot_workspace']")

    # Validate device selection
    device = torch.device(device)
    if device.type not in ("cpu", "cuda"):
        raise ValueError("RAM estimation currently supports CPU and CUDA training")
    on_cpu = device.type == "cpu" # Include execution allocations only for CPU training.

    #==================================================
    # Extract informations
    #==================================================

    #--------------------------------------------------
    # Information on model parameters
    #--------------------------------------------------
    parameters = list(model.parameters()) # Extract all model parameters
    item_bytes = parameters[0].element_size() # Bytes occupied by any element of the model parameters

    #--------------------------------------------------
    # Data size information
    #--------------------------------------------------
    B = min(batch_size, len(target)) # Batch size
    if not 0 < source_size_percentile <= 100:
        raise ValueError("source_size_percentile must be in (0, 100]")
    source_sizes = sorted(g.num_nodes for g in source)
    n = source_sizes[math.ceil(len(source_sizes) * source_size_percentile / 100) - 1]
    n_targets = sorted((g.num_nodes for g in target), reverse=True)[:B] # Select B largest target graphs (conservative estimate)
    n_sources = [n] * B # Preserve the conservative uniform maximum-size scenario.
    K, d = model.node_dim, model.edge_dim # Attributes dimensions

    # Type of missing-edges interpolation policy
    method = (feature_extraction_kwargs or {}).get("interpolation_method")
    if isinstance(method, str) and method == "discrete": # Discrete interpolation policy adds 1 additional dimension
        # Extraction adds a channel unless features were already supplied
        d = max(d, max(g.edge_attr.shape[1] + 1 for g in (*source, *target)))

    batch_elements = sum(graph_size(size, K, d) for size in n_sources) # Total number of elements in a batch in the G = (A, X, F) representation

    #==================================================
    # Compute storage
    #==================================================

    seen = set() # Track unique tensors to avoid double-counting

    #--------------------------------------------------
    # Compute resident dataset storage on the reported device
    #--------------------------------------------------
    dataset_bytes = cpu_storage((value for graph in (*source, *target) for value in graph.values()), seen)

    #--------------------------------------------------
    # Compute resident parameter storage on the reported device
    #--------------------------------------------------
    parameter_bytes = cpu_storage(parameters, seen)

    #--------------------------------------------------
    # Compute resident buffer storage on the reported device
    #--------------------------------------------------
    """
    Buffers: persistent tensors additional to model parametes which may contain useful information for training operations.
    """
    buffer_bytes = cpu_storage(model.buffers(), seen)

    #--------------------------------------------------
    # Compute gradients when training on the reported device
    #--------------------------------------------------
    gradients = gradients_storage(parameters) if on_cpu else 0

    #--------------------------------------------------
    # Compute optimizer storage
    #--------------------------------------------------
    group_bytes = optimizer_storage(optimizer, device="cpu")

    # Temporary optimizer storage
    optimizer_workspace_bytes = (int(factors["optimizer_workspace"] * parameter_bytes) if on_cpu else 0)

    #--------------------------------------------------
    # Linear assignment algorithm storage (always on CPU)
    #--------------------------------------------------
    fgw_bytes = max(4, *(v.element_size() for g in (*source, *target) for name in ("C", "x", "h") if isinstance((v := getattr(g, name, None)), torch.Tensor) and v.is_floating_point()))
    host_cost_bytes = fgw_bytes * B * B if not on_cpu else 0 # CPU conversion of inter-graph cost matrix 
    scipy_cost_bytes = 8 * B * B if fgw_bytes != 8 else 0 # Eventual conversion of the inter-graph cost matrix to 8-bytes numerical type
    assignment_output_bytes = 2 * 8 * B # Storage for the output of the function (two arrays with B indices in 8-bytes integer type)
    assignment_bytes = host_cost_bytes + scipy_cost_bytes + assignment_output_bytes

    if on_cpu:
        #--------------------------------------------------
        # Compute worst-case batch storage for G = (A, X, F) representations during graph preparation phase
        #--------------------------------------------------
        preparation = graph_preparation_storage(
            n_sources, K, d, n_targets, item_bytes,
            exclude_missing_edges=(alignment_kwargs or {}).get("exclude_missing_edges", True),
            coupling_item_bytes=fgw_bytes, pot_workspace_factor=factors["pot_workspace"],
            **(coupling_storage_kwargs or {}),
        )
        prepared = preparation["prepared_bytes"]

        #--------------------------------------------------
        # Estimate worst-case batch required storage for network embeddings
        #--------------------------------------------------
        embeddings_bytes = model.embeddings_storage(n_sources, safety_factor=factors["embeddings"])

        #--------------------------------------------------
        # Compute time t components storage
        #--------------------------------------------------
        interpolations_size = batch_elements # Probability path storage (X_t, A_t, F_t) for each graph in the batch
        velocities_size = batch_elements # True velocity storage for each graph in the batch
        predictions_size = batch_elements # Predicted velocity storage for each graph in the batch
        probability_path_bytes = item_bytes * (interpolations_size + velocities_size + predictions_size)

        #--------------------------------------------------
        # Loss storage components
        #--------------------------------------------------
        flow_loss_bytes = flow_matching_loss_storage(B, batch_elements, item_bytes) # Storage required for flow matching loss

        use_endpoint = (loss_kwargs or {}).get("beta_endpoint", 0.0) != 0
        endpoint_bytes = 0
        if use_endpoint:
            endpoint_bytes = endpoint_loss_storage(B, batch_elements, item_bytes) # Storage required for endpoint loss

        loss_workspace_bytes = int(factors["loss_workspace"] * (flow_loss_bytes + endpoint_bytes)) # Combine storages

        # Sum all estimated components
        network = probability_path_bytes + embeddings_bytes + loss_workspace_bytes

    else:
        prepared = embeddings_bytes = probability_path_bytes = loss_workspace_bytes = network = 0
        preparation = {"peak_bytes": 0}

    #==================================================
    # Produce report
    #==================================================

    #--------------------------------------------------
    # Temporary memory for training steps
    #--------------------------------------------------
    phases = {
        "preparation": preparation["peak_bytes"] + assignment_bytes,
        "forward_backward": (prepared + network),
        "optimizer_step": prepared + optimizer_workspace_bytes,
    }

    # Select dominant term in the training steps
    dominant = max(phases, key=phases.get)
    additional = phases[dominant]

    #--------------------------------------------------
    # Persistent memory across batches
    #--------------------------------------------------
    persistent = {"dataset_bytes": dataset_bytes, "parameter_bytes": parameter_bytes,
                  "buffer_bytes": buffer_bytes, "gradient_bytes": gradients,
                  "optimizer_bytes": group_bytes}
    persistent["total_bytes"] = sum(persistent.values())

    # Compute memory peak estimate
    peak_bytes = persistent["total_bytes"] + additional

    return {
        "persistent_memory": persistent,
        "temporary_memory": {"phase_bytes": phases,
                                   "network_components_bytes": {
                                       "probability_path": probability_path_bytes,
                                       "embeddings_estimate": embeddings_bytes,
                                       "loss_workspace_estimate": loss_workspace_bytes,
                                   }},
        "peak_memory": peak_bytes}

#--------------------------------------------------
#GPU STORAGES
#--------------------------------------------------

def estimate_gpu_storage(source, target, model, optimizer, batch_size: int,
                         device: torch.device | str = "cuda",
                         feature_extraction_kwargs: dict | None = None,
                         safety_factors: dict[str, float] | None = None,
                         loss_kwargs: dict | None = None,
                         alignment_kwargs: dict | None = None,
                         coupling_storage_kwargs: dict | None = None,
                         source_size_percentile: float = 100.0) -> dict:
    """   
    Estimate tensor GPU demand of train_model() function given input data and model configuration under some assumptions and
    approximations of memory usage.

    Parameters
    ----------
    source, target : sequence of Data
        Original datasets, including C. Only attributes allocated on CPU are counted; GPU tensors are excluded.
    model : GraphVelocityField
        Selected model. Only parameters allocated on CPU are counted; GPU tensors are excluded.
    optimizer : torch.optim.Optimizer
        Optimizer attached to model. 
            - device : "cpu" -> Evaluates memory requirements only for typical instances always allocated on GPU.
            - device : "cuda" -> Evaluates memory requirements considering all GPU-resident tensors.
    batch_size : int
        Maximum number of paired graphs per training minibatch.
    device : str or torch.device, default = "cuda"
        Selected training device to estimate memory requirements:
            - device : "cpu" -> Network embeddings, parameters and gradients, FGW couplings, loss values and 
            graph representations considered on CPU.
            - device : "cuda" -> Network embeddings,parameters and gradients, FGW couplings, loss values and 
            graph representations considered on GPU.
    feature_extraction_kwargs : dict or None
        Missing-edge interpolation options.
    safety_factors : dict or None
        Uses GPU_SAFETY_FACTORS when None; supplied keys override these defaults.
        Optional component multipliers for taking into account differences from assumptions on memory management: 
            - embeddings: latent tensors uncertainty.
            - optimizer_workspace: CPU parameter additonal storage possibly used during optimizer steps.
            - loss_workspace: multiplier for the explicit forward loss allocation.
            - pot_workspace: additional internal POT workspace multiplier.
        Process overhead and allocator caches remain excluded; these multipliers
        are not a measurement or a bound for either of those contributions.
    loss_kwargs : dict or None
        Training loss options: 
        "beta_endpoint" : float > 0 -> Includes memory for endpoint reconstruction.
    coupling_storage_kwargs : dict or None
        pair_batch_size for the coupling estimate. Configure the POT workspace
        allowance through safety_factors["pot_workspace"].
    alignment_kwargs : dict or None
        Alignment options; exclude_missing_edges controls mask/normalization storage.
    source_size_percentile : float, default = 100
        Nearest-rank percentile of source node counts, in (0, 100]. The selected
        size is repeated B times. Values below 100 exclude larger source graphs
        and do not bound the peak of all possible training batches.

    Returns
    -------
    dict
        All memory values are in bytes. The report contains three sections:

        persistent_memory : dict
            Base storage retained across training operations:

            - dataset_bytes: existing GPU storage of dataset tensor attributes.
            - parameter_bytes: existing GPU storage of model parameters.
            - buffer_bytes: existing GPU storage of model buffers.
            - gradient_bytes: expected parameter-gradient storage for GPU training.
            - optimizer_bytes: expected steady-state GPU optimizer accumulators.


        temporary_memory : dict
            Storage created while processing a minibatch, relative to the
            persistent memory.

            - phase_bytes: accounts for memory storage required during different training phases.

                - preparation: Memory occupied during the data preparation phase composed by:
                    - feature extraction: memory required for obtaining the G = (A, X, F) representation.
                    - coupling: memory required for computing OT coupling.
                    - alignment: memory required for aligning source and target graphs.
                    - stacking: memory required for stacking source and target graphs in equally-sized sub-batches.
                - forward_backward: memory occupied in the forward-backward pass composed by:
                    - prepared: memory for source-target graphs of the current batchin the G = (A, X, F) representation. 
                    - representations_bytes: memory for time "t" interpolations, velocities and predicted velocities. 
                    - embeddings_bytes: memory for network embeddings.
                    - loss_workspace_bytes: memory for loss tensors. 
                - optimizer_step: memory occupied during the optimizer step (ASSUMPTION: memory occupied by 
                representation_bytes + activation_bytes + loss_workspace_bytes is freed in this step):
                    - prepared: memory for source-target graphs of the current batchin the G = (A, X, F) representation.
                    - parameter_updates: memory for parameter updates (ASSUMPTION: memory is multiplied by an estimated safety factor).

            - network_components_bytes: breakdown of the network contribution only: 
                - representations_bytes: see above.
                - embeddings_bytes: see above.
                - loss_workspace_bytes: see above.
            - peak_bytes: largest phase_bytes value after component multipliers.

        peak_memory : float
            Total estimated peak memory usage in bytes, computed as:
                peak_memory = persistent_memory["total_bytes"] + temporary_memory["peak_bytes"]
        """

    factors = GPU_SAFETY_FACTORS.copy()
    supplied = dict(safety_factors or {})
    if supplied.keys() - factors.keys():
        raise ValueError(f"Unknown safety factors; choose from {tuple(factors)}")
    factors.update(supplied)
    for name, value in factors.items():
        minimum = 0 if name == "pot_workspace" else 1
        if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) or value < minimum:
            raise ValueError(f"Safety factor {name} must be finite and >= {minimum}")
    if "pot_workspace_factor" in (coupling_storage_kwargs or {}):
        raise ValueError("Set POT workspace via safety_factors['pot_workspace']")

    device = torch.device(device)
    on_cuda = device.type == "cuda"
    if on_cuda and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device() if torch.cuda.is_available() else 0)

    #==================================================
    # Extract informations
    #==================================================

    #--------------------------------------------------
    # Information on model parameters
    #--------------------------------------------------
    parameters = list(model.parameters()) # Extract all model parameters
    item_bytes = parameters[0].element_size() # Bytes occupied by any element of the model parameters

    #--------------------------------------------------
    # Data size information
    #--------------------------------------------------
    B = min(batch_size, len(target)) # Batch size
    if not 0 < source_size_percentile <= 100:
        raise ValueError("source_size_percentile must be in (0, 100]")
    source_sizes = sorted(g.num_nodes for g in source)
    n = source_sizes[math.ceil(len(source_sizes) * source_size_percentile / 100) - 1]
    n_targets = sorted((g.num_nodes for g in target), reverse=True)[:B] # Select B largest target graphs (conservative estimate)
    n_sources = [n] * B # Preserve the conservative uniform maximum-size scenario.
    K, d = model.node_dim, model.edge_dim # Attributes dimensions

    # Type of missing-edges interpolation policy
    method = (feature_extraction_kwargs or {}).get("interpolation_method")
    if isinstance(method, str) and method == "discrete": # Discrete interpolation policy adds 1 additional dimension
        # Extraction adds a channel unless features were already supplied
        d = max(d, max(g.edge_attr.shape[1] + 1 for g in (*source, *target)))

    batch_elements = sum(graph_size(size, K, d) for size in n_sources) # Total number of elements in a batch in the G = (A, X, F) representation

    #==================================================
    # Compute storage
    #==================================================

    seen = set() # Track unique tensors to avoid double-counting

    #--------------------------------------------------
    # Compute resident dataset storage on the reported device
    #--------------------------------------------------
    dataset_bytes = gpu_storage((value for graph in (*source, *target) for value in graph.values()), seen, device=device)

    #--------------------------------------------------
    # Compute resident parameter storage on the reported device
    #--------------------------------------------------
    parameter_bytes = gpu_storage(parameters, seen, device=device)

    #--------------------------------------------------
    # Compute resident buffer storage on the reported device
    #--------------------------------------------------
    """
    Buffers: persistent tensors additional to model parametes which may contain useful information for training operations.
    """
    buffer_bytes = gpu_storage(model.buffers(), seen, device=device)

    #--------------------------------------------------
    # Compute gradients when training on the reported device
    #--------------------------------------------------
    gradients = gradients_storage(p for p in parameters if p.device == device) if on_cuda else 0

    #--------------------------------------------------
    # Compute optimizer storage
    #--------------------------------------------------
    group_bytes = optimizer_storage(optimizer, device=device) if on_cuda else 0
    # Temporary update workspace, distinct from persistent optimizer state.
    optimizer_workspace_bytes = (
        int(factors["optimizer_workspace"] * parameter_bytes) if on_cuda else 0
    )

    #--------------------------------------------------
    # Compute worst-case batch storage for G = (A, X, F) representations during graph preparation phase
    #--------------------------------------------------
    if on_cuda:
        fgw_bytes = max(4, *(v.element_size() for g in (*source, *target) for name in ("C", "x", "h") if isinstance((v := getattr(g, name, None)), torch.Tensor) and v.is_floating_point()))
        preparation = graph_preparation_storage(
            n_sources, K, d, n_targets, item_bytes,
            exclude_missing_edges=(alignment_kwargs or {}).get("exclude_missing_edges", True),
            coupling_item_bytes=fgw_bytes, pot_workspace_factor=factors["pot_workspace"],
            **(coupling_storage_kwargs or {}),
        )
        prepared = preparation["prepared_bytes"]

        #--------------------------------------------------
        # Estimate worst-case batch required storage for network embeddings
        #--------------------------------------------------
        embeddings_bytes = model.embeddings_storage(n_sources, safety_factor=factors["embeddings"])

        #--------------------------------------------------
        # Compute time t components storage
        #--------------------------------------------------
        interpolations_size = batch_elements # Probability path storage (X_t, A_t, F_t) for each graph in the batch
        velocities_size = batch_elements # True velocity storage for each graph in the batch
        predictions_size = batch_elements # Predicted velocity storage for each graph in the batch
        probability_path_bytes = item_bytes * (interpolations_size + velocities_size + predictions_size)

        #--------------------------------------------------
        # Loss storage components
        #--------------------------------------------------
        flow_loss_bytes = flow_matching_loss_storage(B, batch_elements, item_bytes) # Storage required for flow matching loss

        use_endpoint = (loss_kwargs or {}).get("beta_endpoint", 0.0) != 0
        endpoint_bytes = 0
        if use_endpoint:
            endpoint_bytes = endpoint_loss_storage(B, batch_elements, item_bytes) # Storage required for endpoint loss

        loss_workspace_bytes = int(factors["loss_workspace"] * (flow_loss_bytes + endpoint_bytes)) # Combine storages

        # Sum all estimated components
        network = probability_path_bytes + embeddings_bytes + loss_workspace_bytes


    else:
        prepared = embeddings_bytes = probability_path_bytes = loss_workspace_bytes = network = 0
        preparation = {"peak_bytes": 0}

    #==================================================
    # Produce report
    #==================================================

    #--------------------------------------------------
    # Temporary memory for training steps
    #--------------------------------------------------
    phases = {
        "preparation": preparation["peak_bytes"],
        "forward_backward": (prepared + network),
        "optimizer_step": prepared + optimizer_workspace_bytes,
    }

    # Select dominant term in the training steps
    dominant = max(phases, key=phases.get)
    additional = phases[dominant]

    #--------------------------------------------------
    # Persistent memory across batches
    #--------------------------------------------------
    persistent = {"dataset_bytes": dataset_bytes, "parameter_bytes": parameter_bytes,
                  "buffer_bytes": buffer_bytes, "gradient_bytes": gradients,
                  "optimizer_bytes": group_bytes}
    persistent["total_bytes"] = sum(persistent.values())

    # Compute memory peak estimate
    peak_bytes = persistent["total_bytes"] + additional

    return {
        "persistent_memory": persistent,
        "temporary_memory": {"phase_bytes": phases,
                                   "network_components_bytes": {
                                       "probability_path": probability_path_bytes,
                                       "embeddings_estimate": embeddings_bytes,
                                       "loss_workspace_estimate": loss_workspace_bytes,
                                   }},
        "peak_memory": peak_bytes}

