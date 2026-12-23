import sys

import torch
from tqdm import tqdm
from torch_geometric.data import Data

from ..validity import _validate_size, _validate_training_graph
from ..utils.training import sample_batches
from ..utils.preprocessing import extract_active_components
from ..utils.efficiency import graph_size
from ..sampling import graphon, spatial_graph
from ..utils.matrices import (
    adjacency_matrix, laplacian_matrix, jaccard_similarity_matrix,
    inverse_shortest_path_matrix,
)
from .._opt.coupling import hungarian_coupling, align_graphs, align_graphs_storage, hungarian_coupling_storage
from .._opt.representation import extract_features
from .paths import sample_time, probability_path, vector_field
from .losses import flow_matching_loss, endpoint_loss, combine_losses

#==================================================
#UTILITIES
#==================================================

#--------------------------------------------------
#Graph size management
#--------------------------------------------------

def resolve_sizes_no_padding(source: list[Data], target: list[Data]
                             ) -> tuple[list[dict[str, torch.Tensor]], list[dict[str, torch.Tensor]]]:
    """
    Stack paired graphs, grouping by their adjacency matrix size.

    Parameters
    ----------
    source, target : list[Data]
        Nonempty, equally sized lists of validated and aligned graphs with
        dense A [n,n] and optional x [n,k] and F [n,n,d]. All graphs must
        contain the same components and feature widths. Each pair must
        already have matching shapes.

    Returns
    -------
    tuple
        Pair of lists of dictionaries with A and any present X/F holding stacked
        source and target tensors, ordered by increasing node count.
        Corresponding lists use the same groups and preserve pair order within
        each group.
    """
    if not source or len(source) != len(target):
        raise ValueError("source and target must be nonempty lists of equal length")

    # Identify components to keep only on the first source graph
    components = {"A": "A"}
    if getattr(source[0], "x", None) is not None:
        components["X"] = "x"
    if getattr(source[0], "F", None) is not None:
        components["F"] = "F"

    groups = {}
    for index, start in enumerate(source):
        # For every distinct graph size, create a list of corresponding indices belonging to such graph size
        groups.setdefault(start.A.shape[0], []).append(index)

    # Use the same indices for both endpoints to preserve every coupled pair.
    source_groups, target_groups = [], []
    for size in sorted(groups): # Loop over the size-grouped graphs
        indices = groups[size] # Graphs sharing same size
        for graphs, output in ((source, source_groups), (target, target_groups)):
            # Append to the output lists of dictionaries the graph matrices with common sizes
            output.append({
                key: torch.stack([getattr(graphs[i], attribute) for i in indices])
                for key, attribute in components.items() # Append only declared components 
            })
    return source_groups, target_groups

def resolve_sizes(source: list[Data], target: list[Data], padding: bool = False) -> tuple[list[dict[str, torch.Tensor]], list[dict[str, torch.Tensor]]]:
    """
    Stack paired graphs, grouping by their adjacency matrix size.

    Parameters
    ----------
    source, target : list[Data]
        Validated, filtered and aligned graph pairs, as required by
        resolve_sizes_no_padding. A is required; x and F are optional.
    padding : bool, optional
        Deciding the padding policy.
        If False, graphs are grouped by their size and stacked without padding. 
        If True, still to implement.

    Returns
    -------
    tuple
        Pair of lists of dictionaries with A and any present X/F holding stacked
        source and target tensors, ordered according to the selected method.
    """
    if padding:
        raise NotImplementedError("Graph size resolution with padding is not implemented yet")
    return resolve_sizes_no_padding(source, target)


#==================================================
#TRAINING
#==================================================

#--------------------------------------------------
# Routines
#--------------------------------------------------

def train_model(source: list[Data] | dict, target: list[Data], model: torch.nn.Module, optimizer: torch.optim.Optimizer,
    *, epochs: int, batch_size: int, device: torch.device | str, hungarian_kwargs: dict | None = None, alignment_kwargs: dict | None = None,
    resolve_sizes_kwargs: dict | None = None, feature_extraction_kwargs: dict | None = None, batch_kwargs: dict | None = None,
    time_kwargs: dict | None = None, path_kwargs: dict | None = None, loss_kwargs: dict | None = None,
    grad_clip: float | None = None, graph_components: dict | None = None) -> list[dict[str, float | int]]:
    """
    Velocity model training on source and target graph datasets.

    Parameters
    ----------
    source : list[Data] or dict
        Fixed source dataset, or online configuration dictionary having the following keys:

            source = {

                "n" : {
                    "start" : int,
                    "end" : int,
                    "step" : int,
                },

                "sampling" : {
                    "structure" : str,
                    "node_states" : str | None,    
                    "edge_states" : str | None,
                    "positions" : str | None,
                    "structure_kwargs" : {} | None,
                    "node_state_kwargs" : {} | None,
                    "edge_states_kwargs" : {} | None,
                    "position_kwargs" : {} | None,
                    "interpolation_method" : str | torch.Tensor | None,
                },
            
                "C" : {
                    "method" : str,
                    "kwargs" : {},
                },
            }

        Dictionary "n" on graph sizes requires to specify a minimum value, a maximum value and a progression step. For 
        selecting a unique size, specify start = end. More details on kwargs definition can be found at:
            - "sampling" : graphtools.sampling.graphon
            - "C" : graphtools.utils.matrices.py
    target : list[Data]
        Nonempty target dataset of undirected unweighted PyG Data graphs.
        Both target graphs and any fixed source graphs must satisfy the following contract.
        The following attributes are expected for each graph:
            - num_nodes -> number of nodes
            - edge_index -> edge list of shape [2, num_edges]
            - x -> node features of shape [num_nodes, node_dim]
            - edge_attr -> edge features of shape [num_edges, edge_dim]
            - C -> structural cost matrix of shape [num_nodes, num_nodes]
    model, optimizer
        Model for velocity field and its optimizer.
    epochs, batch_size : int
        Specified number of epochs and batch size.
        Each epoch visits all targets once. Fixed sources are sampled with
        replacement; online sources are generated afresh for each batch.
    device : torch.device or str
        Device for coupling, preparation and neural computation.
    hungarian_kwargs : dict or None
        Options for hungarian_coupling. Accepted arguments are:
            - "alpha": float -> Weight for node features Wasserstein distance 
            - "feature_type": str -> Type of node features {"continuous", "soft", "hard"} (REQUIRED)
            - {"pair_batch_size" : int, "reg": float, "max_iter": int, "tol": float, "max_iter_inner": int, "tol_inner": float} -> Options for the Sinkhorn algorithm. See graphtools._opt.coupling.hungarian_coupling for details.
            - "verbose": bool -> Whether to print progress.
    alignment_kwargs : dict or None
        Options for graph alignment. Accepted arguments are:
            - "exclude_missing_edges": bool = True -> Whether to exclude edges that are missing in the target graph.
    resolve_sizes_kwargs : dict or None
        Options for align sizes of different noise graphs. Accepted arguments are: 
            - "padding": bool -> Whether to pad the graphs to the same size.
    feature_extraction_kwargs : dict or None
        Options for extracting model required features from the graphs. Accepted arguments are:
            - "interpolation_method": str -> Method for interpolation of missing edge states {None, "zero", "discrete", torch.Tensor}. See graphtools._opt.representation.extract_features for details.
    batch_kwargs : dict or None
        Options for sampling batches. Accepted arguments are:
            - "shuffle": bool -> Whether to shuffle the indices before sampling.
            - "generator": torch.Generator or None -> Optional random number generator.
    time_kwargs : dict or None
        Options for time sampling. Accepted arguments are:
            - "method": str -> Method for sampling time coordinates {"beta"}.
            - "method_kwargs": dict or None -> Additional keyword arguments for the sampling method. See graphtools._flow_matching.paths.sample_time for details.
    path_kwargs : dict or None
        Options for time "t" interpolation and vector fild computation. Accepted arguments are:
        "method": str -> Selected probability path {"linear"}.
    loss_kwargs : dict or None
        Options for loss function. Accepted arguments are:
            - "lambda_A": float -> Weight for adjacency matrix loss.
            - "lambda_X": float -> Weight for node features loss.
            - "lambda_F": float -> Weight for flow matching loss.
            - "beta_endpoint": float -> Weight for endpoint loss.
    grad_clip : float or None, optional
        Positive finite maximum global gradient norm. Applied once per batch
        after all subgroup backward passes; None disables clipping.
    Returns
    -------
    list[dict]
        One record per epoch, containing the average losses for the corresponding epoch. 
        Model parameters are updated in-place.
    """
    #==================================================
    # PRELIMINARY SANITY CHECKS
    #==================================================

    # Check source dataset nature
    online = isinstance(source, dict)
    if not online and not isinstance(source, list):
        raise TypeError("source must be a dataset list or an online sampling dictionary")
    if not isinstance(target, list):
        raise TypeError("target must be a dataset list")

    # Sanity checks on the input parameters
    _validate_size(epochs, "epochs")
    _validate_size(batch_size, "batch_size")
    if grad_clip is not None and not 0 < grad_clip < float("inf"):
        raise ValueError("grad_clip must be finite and positive, or None")
    if not target or (not online and not source):
        raise ValueError("source and target datasets must be nonempty")

    # GraphFlow supplies the already resolved attribute selection.
    graph_components = {} if graph_components is None else graph_components
    validation = {
        "graph_components": graph_components,
        "node_dim": getattr(model, "node_dim", None),
        "edge_dim": getattr(model, "edge_dim", None),
    }

    if online:
        if source.keys() - {"n", "sampling", "C"}:
            raise ValueError("Online source accepts n, sampling and C")
        if not isinstance(source.get("sampling"), dict):
            raise TypeError("Online source requires a sampling dictionary")
        sampling = dict(source["sampling"])
        # Ignore unused feature generators and their options without changing source.
        if "x" not in graph_components:
            sampling.update(node_states=None, node_state_kwargs={})
        if "edge_attr" not in graph_components:
            sampling.update(edge_states=None, edge_states_kwargs={}, interpolation_method=None)
        # Build the allowed sizes once; each fresh graph draws independently
        size_config = source["n"]
        sizes = torch.arange(size_config["start"], size_config["end"] + 1, size_config["step"])
        # Select once: the source structure stays fixed throughout training.
        structure = sampling.get("structure", "random")
        if structure in ("voronoi", "epsilon_voronoi"):
            source_sampler = spatial_graph
        elif structure in ("ring", "sbm", "random", "bipartite"):
            source_sampler = graphon
        else:
            raise ValueError(f"Unknown sampling structure: {structure!r}")
        cost_options = source.get("C", "adjacency")
        if isinstance(cost_options, str):
            cost_options = {"method": cost_options}
        if not isinstance(cost_options, dict):
            raise TypeError("source.C must be a method string or a dictionary")
        if cost_options.keys() - {"method", "kwargs"}:
            raise ValueError("source.C accepts method and kwargs")
        cost_methods = {
            "adjacency": adjacency_matrix,
            "laplacian": laplacian_matrix,
            "jaccard": jaccard_similarity_matrix,
            "inverse_shortest_path": inverse_shortest_path_matrix,
        }
        cost_method = cost_options.get("method", "adjacency")
        if cost_method not in cost_methods:
            raise ValueError(f"Unknown source.C method {cost_method!r}; choose from {tuple(cost_methods)}")
        if not isinstance(cost_options.get("kwargs", {}), dict):
            raise TypeError("source.C kwargs must be a dictionary")
        cost_kwargs = dict(cost_options.get("kwargs", {}))
        cost_builder = cost_methods[cost_method]

    # Check declared property options only, not the numerical values of the data.
    matrix_properties = getattr(model, "matrix_properties", None)
    allowed_properties = {
        "X": {"soft"},
        "A": {"symmetric", "antisymmetric", "no_self_loops"},
        "F": {"symmetric", "antisymmetric", "no_self_loops"},
    }
    if matrix_properties is not None:
        if not isinstance(matrix_properties, dict):
            raise TypeError("matrix_properties must be a dictionary or None")
        for component, properties in matrix_properties.items():
            if component not in allowed_properties:
                raise ValueError(f"Unknown matrix_properties component {component!r}; choose from X, A and F")
            properties = [] if properties is None else [properties] if isinstance(properties, str) else properties
            if not isinstance(properties, list) or not all(
                isinstance(name, str) and name in allowed_properties[component] for name in properties
            ):
                raise ValueError(
                    f"Properties for {component} must be chosen from {sorted(allowed_properties[component])}"
                )
    
    # Check attributes presence
    interpolation_method = (feature_extraction_kwargs or {}).get("interpolation_method")
    datasets = (("target", target),) if online else (("source", source), ("target", target))
    with tqdm(total=sum(len(dataset) for _, dataset in datasets), desc="Checking input data validity",
              ncols=120, dynamic_ncols=sys.stderr.isatty(), leave=True) as progress:
        for dataset_name, dataset in datasets:
            for index, graph in enumerate(dataset):
                _validate_training_graph(graph, f"{dataset_name}[{index}]", interpolation_method, **validation)
                progress.update(1)

    # Sanity checks on the model and optimizer
    parameters = list(model.parameters())
    requested_device = torch.device(device)
    if requested_device.type == "cuda" and requested_device.index is None:
        requested_device = torch.device("cuda", torch.cuda.current_device())
    if not parameters or any(p.device != requested_device for p in parameters):
        raise ValueError("Model parameters must already be on the requested device")
    dtype = parameters[0].dtype
    if any(p.dtype != dtype for p in parameters):
        raise ValueError("Model parameters must share a floating dtype")
    model_parameters = {id(p) for p in parameters}
    optimizer_parameters = {id(p) for group in optimizer.param_groups for p in group["params"]}
    if not optimizer_parameters <= model_parameters or any(
        p.requires_grad and id(p) not in optimizer_parameters for p in parameters
    ):
        raise ValueError("Optimizer must reference the supplied model's trainable parameters")

    if online:
        sampling["device"] = requested_device
        cost_kwargs.update(device=requested_device, sparse=False)

    #==================================================
    # HYPERPARAMETERS AND OPTIONS
    #==================================================

    # Hungarian coupling
    matching = dict(hungarian_kwargs or {}) # Copy user-specified options
    # Without node features, matching uses the purely structural GW objective
    if "x" not in graph_components:
        matching["alpha"] = 1.0
    matching.update(device=requested_device, return_node_couplings=True) # Add unmutable options
    matching.setdefault("verbose", False) # Default to not verbose

    # Graph alignment
    alignment = dict(alignment_kwargs or {}) # Copy user-specified options
    alignment["device"] = requested_device # Add unmutable options

    # Feature extraction
    feature_extraction = dict(feature_extraction_kwargs or {}) # Copy user-specified options
    feature_extraction.update(device=requested_device, dtype=dtype) # Add unmutable options

    # Time sampling
    timing = dict(time_kwargs or {}) # Copy user-specified options
    timing.update(device=requested_device, dtype=dtype) # Add unmutable options

    # Loss function
    loss_options = dict(loss_kwargs or {}) # Copy user-specified options
    beta_endpoint = loss_options.pop("beta_endpoint", 0.0) # Copy user-specified options
    if loss_options.keys() - {"lambda_A", "lambda_X", "lambda_F"}:
        raise ValueError("loss_kwargs accepts lambda_A, lambda_X, lambda_F and beta_endpoint")

    #==================================================
    # TRAINING ROUTINE
    #==================================================

    history = [] # List collecting loss values for each epoch
    model.train() # Set the model in training mode

    # Loop over the specified number of epochs
    with tqdm(range(epochs), desc="Training epochs", unit="epoch", ncols=120, dynamic_ncols=sys.stderr.isatty(), leave=True) as progress:
        for epoch in progress:
            totals = {"total": 0.0, "flow_matching": 0.0, "endpoint": 0.0} # Total loss values are computed after each epoch
            processed_graphs = 0 # Store progressive count of processed graphs
            batches = sample_batches(None if online else len(source), len(target), batch_size, **(batch_kwargs or {})) # Generate batches for the current epoch
        
            # Loop over each batch of source and target indices
            for source_indices, target_indices in batches:
            
                #--------------------------------------------------
                # Extract batches
                #--------------------------------------------------

                target_batch = [target[i] for i in target_indices.tolist()] # Extract target graphs
                count = len(target_batch) # Current batch size (possibly smaller than batch_size for the last batch)
                if online:
                    # No source pool: generate and validate a fresh batch for these targets.
                    source_batch = []
                    with torch.no_grad():
                        for index in range(count):

                            chosen = torch.randint(len(sizes), ()).item() # Sample a random size among the admitted ones
                            n = sizes[chosen].item()

                            graph = source_sampler(n = n, **sampling)
                            graph.C = cost_builder(graph, **cost_kwargs)
                            for name in ("x", "edge_attr", "missing_edge_attr", "C"):
                                value = getattr(graph, name, None)
                                if isinstance(value, torch.Tensor) and value.is_floating_point():
                                    graph[name] = value.to(dtype=dtype)
                            _validate_training_graph(graph, f"online source[{index}]", interpolation_method, **validation)
                            source_batch.append(graph)
                    del graph, value
                else:
                    source_batch = [source[i] for i in source_indices.tolist()] # Extract source graphs

                #--------------------------------------------------
                # OT coupling and graph alignment
                #--------------------------------------------------

                with torch.no_grad(): # Disable autograd in the following block for memory saving
                    source_batch = [extract_active_components(graph, graph_components) for graph in source_batch]
                    target_batch = [extract_active_components(graph, graph_components) for graph in target_batch]
                    W, info = hungarian_coupling(source_batch, target_batch, **matching) # OT coupling
                    # Keep only the assignment and selected node transport plans.
                    del W
                    info.pop("C", None)
                    info.pop("cost", None)
                    # Relevant feature extraction graph = (adjacency, node_features_matrix, edge_features_tensor)
                    source_prepared = [extract_features(graph, **feature_extraction) for graph in source_batch]
                    target_prepared = [extract_features(graph, **feature_extraction) for graph in target_batch]

                    # Align each target to the coupled source graph
                    target_aligned = []
                    for index, (start, j, plan) in enumerate(zip(
                        source_prepared, info["assignment"].tolist(), info["node_couplings"]
                    )):
                        aligned, removed_nodes = align_graphs(start, target_prepared[j], plan, **alignment)

                        # Check for removed source nodes
                        if removed_nodes.numel():

                            # Identify excluded source nodes
                            keep = torch.ones(start.num_nodes, dtype=torch.bool, device=start.A.device)
                            keep[removed_nodes.to(start.A.device)] = False

                            # Remove excluded nodes
                            reduced = Data(
                                num_nodes=start.num_nodes - removed_nodes.numel(),
                                A=start.A[keep][:, keep],
                            )
                            if getattr(start, "x", None) is not None:
                                reduced.x = start.x[keep]
                            if getattr(start, "F", None) is not None:
                                reduced.F = start.F[keep][:, keep]
                            source_prepared[index] = reduced # Re-insert the graph with removed nodes
                            del reduced

                            # Notify zer-mass node removal
                            tqdm.write(
                                f"Warning: alignment removed {removed_nodes.numel()}/{start.num_nodes} "
                                f"source nodes ({100 * removed_nodes.numel() / start.num_nodes:.1f}%) "
                                "due to zero coupling mass."
                            )
                        target_aligned.append(aligned)
                    del info # Assignment and node plans are no longer needed after alignment
                    del target_prepared # Original target representations are no longer needed

                    # Device and dtype correction
                    for graph in target_aligned:
                        for name in ("A", "x", "F"):
                            value = getattr(graph, name, None)
                            if value is not None:
                                graph[name] = value.to(dtype=dtype)
                
                    del graph, value # Release the last dtype-conversion references.

                    # List of (source, target) graphs grouped by equal number of nodes
                    source_groups, target_groups = resolve_sizes(
                        source_prepared, target_aligned, **(resolve_sizes_kwargs or {})
                    )
                    del source_prepared, target_aligned # Stacked groups own separate storage from these intermediates

                #--------------------------------------------------
                # Loss and backpropagation (after each batch)
                #--------------------------------------------------

                optimizer.zero_grad(set_to_none=True) # Reset gradients to zero before backpropagation due to torch gradient accumulation
                for start, end in zip(source_groups, target_groups): # Loop over the batch
                    group_size = start["A"].shape[0] # Number of graph in the current group

                    # Computing vector field and probability path (ground truth)
                    with torch.no_grad():
                        t = sample_time(group_size, **timing) # Time coordinate
                        state = {key: probability_path(start[key], end[key], t, **(path_kwargs or {}))
                                 for key in start} # Time t interpolation of all graphs in the batch
                        truth = {key: vector_field(start[key], end[key], t, **(path_kwargs or {}))
                                 for key in start} # Real time t vector field of all graphs in the batch

                    # Compute vector field approximation
                    prediction = model(**state, t=t)

                    # Compute loss terms
                    velocity_loss = flow_matching_loss(prediction, truth, **loss_options) # Standard flow-matching term
                    terminal_loss = (endpoint_loss(prediction, state, end, t, **loss_options) # Optional endpoint term
                                     if beta_endpoint != 0 else velocity_loss.new_zeros(()))
                    loss = combine_losses(
                        {"flow_matching": velocity_loss, "endpoint": terminal_loss},
                        weights={"endpoint": beta_endpoint},
                    ) # Combine multiple objectives

                    # Gradient accumulation step
                    if not torch.isfinite(loss).item(): # Check loss fineteness to avoid NaN gradients
                        optimizer.zero_grad(set_to_none=True)
                        raise RuntimeError("Non-finite training loss; optimizer step was not performed")
                    (loss * (group_size / count)).backward() # Accumulate sub-group gradients on the averaged loss (Montecarlo batch estimate)

                    # Update total loss values for the current epoch
                    for name, value in (("total", loss), ("flow_matching", velocity_loss),
                                        ("endpoint", terminal_loss)):
                        totals[name] += group_size * value.detach().item()
                    del prediction, velocity_loss, terminal_loss, loss, value
                    del state, truth, t # Avoid retaining the previous subgroup.

                # Parameter update step
                if any(p.grad is not None and not torch.isfinite(p.grad).all().item() for p in parameters): # Check gradient fineteness to avoid NaN parameters
                    optimizer.zero_grad(set_to_none=True)
                    raise RuntimeError("Non-finite gradients; optimizer step was not performed")
                
                # Clip the global norm after accumulating every subgroup in the batch
                if grad_clip is not None:
                    torch.nn.utils.clip_grad_norm_(parameters, grad_clip, error_if_nonfinite=True)
                    
                optimizer.step() # Update model parameters

                # Graph-weighted running mean over completed batches in this epoch
                processed_graphs += count
                progress.set_postfix(loss=f"{totals['total'] / processed_graphs:.4f}")
                del start, end, source_groups, target_groups
                del source_batch, target_batch # Release minibatch references.
        
            # Update the full-epochs history
            history.append({"epoch": epoch + 1, **{name: value / len(target) for name, value in totals.items()}})
    return history

#--------------------------------------------------
#Efficiency 
#--------------------------------------------------

def graph_preparation_storage(n_sources: list[int], K: int, d: int,
                              n_targets: list[int], item_bytes: int,
                              exclude_missing_edges: bool = True,
                              coupling_item_bytes: int | None = None,
                              pair_batch_size: int = 32,
                              pot_workspace_factor: float = 4.0) -> dict[str, int]:
    """
    Computes space occupied by all graphs in the G = (A, X, F) representaiton during the preparation routine for a given
    batch with potentially different source graph sizes. The routine simultaneously store the following components:

    I° Step (source_prepared, target_prepared):
        source and target graphs are extracted in the G = (A, X, F) representation.
    II° Step (source_prepared, target_prepared, target_aligned):
        target graphs are aligned to source graphs.
    III° Step (source_groups, target_groups, target_aligned, source_prepared):
        source and target graphs are grouped in equally-sized sub-batches.
    IV° Step (source_groups, target_groups):
        variables persistent for the remaining batch training pass.
    
    Parameters
    ----------
    n_sources : list[int]
        Node count of each source graph in the batch.
    K, d : int
        Node and edge feature widths after extraction.
    n_targets : list of int
        Node counts of the largest target graphs in the assumed batch.
    item_bytes : int
        Bytes per element of the prepared representations.
    exclude_missing_edges : bool, default = True
        Masking/renormalization policy passed to align_graphs_storage.
    coupling_item_bytes : int or None
        Bytes per FGW element; defaults to item_bytes.
    pair_batch_size, pot_workspace_factor
        Chunk size and internal POT allowance passed to hungarian_coupling_storage.

    Returns
    -------
    dict[str, int]
        -prepared_bytes: stacked graph representations retained for training.
        -coupling_bytes: assignment and selected plans retained only through alignment;
         released before stacking and training. 
        -peak_bytes: maximum of coupling, alignment and stacking, including retained coupling outputs in the latter two phases.
    """
    # Storage occupied after alignment (persistent over the batch loop)
    source_elements = sum(graph_size(size, K, d) for size in n_sources) # Storage of worst-case source graphs in the G = (A, X, F) representation
    target_elements = sum(graph_size(size, K, d) for size in n_targets) # Storage of worst-case target graphs in the G = (A, X, F) representation before alignment
    prepared = item_bytes * 2 * source_elements

    # Graph alignment temporary storage peak
    target_aligned_bytes = item_bytes * source_elements # Temporary storage for keeping aligned target graphs variable

    # Temporary maximum storage required for graph alignment function
    workspace_alignment = max(
        align_graphs_storage(n, max(n_targets), K, d, item_bytes, exclude_missing_edges)
        - item_bytes * graph_size(n, K, d) # Subtract the persistent storage already accunted in target_aligned_bytes
        for n in n_sources
    )

    alignment_peak = item_bytes * (source_elements + target_elements) + target_aligned_bytes + workspace_alignment

    # Step III temporary storage peak
    resolve_sizes_peak = item_bytes * 4 * source_elements # Temporary storage of (source_groups, target_groups, target_aligned, source_prepared)

    # Hungarian coupling storage cost 
    coupling_item_bytes = item_bytes if coupling_item_bytes is None else coupling_item_bytes
    output_bytes, coupling_peak = hungarian_coupling_storage(
        n_sources, n_targets, K, coupling_item_bytes,
        pair_batch_size=pair_batch_size, return_node_couplings=True,
        pot_workspace_factor=pot_workspace_factor,
    )
    B = len(n_sources)
    discarded_bytes = coupling_item_bytes * (2 * B * B + 1) # W, C and scalar cost.
    coupling_retained = output_bytes - discarded_bytes

    preparation_peak = max(
        coupling_peak,
        coupling_retained + alignment_peak,
        resolve_sizes_peak,
    )
    return {"prepared_bytes": prepared, "coupling_bytes": coupling_retained,
            "peak_bytes": preparation_peak}
