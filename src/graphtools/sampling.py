#Mathematics and ML
import torch
from torch_geometric.data import Data
from ._metrics.spectral import spectral_clustering
from .builder import build_graph
from .utils.preprocessing import interpolate_missing_edge_states

#--------------------------------------------------
#GRAPH SAMPLING
#--------------------------------------------------
from ._sampling.edges import ring_graphon, sbm_graphon, bipartite_graphon, random_graphon, sample_edges
from ._sampling.positions import polygonal, ellipse, square, circle, bubbles, ring, two_columns, sample_positions
from ._sampling.states import hard_state, soft_state, continuous_state, sample_states

def graphon(n: int, device: torch.device | str = "cpu",
                 structure: str = "random",
                 node_states: str | None = None,
                 edge_states: str | None = None,
                 positions: str | None = None,
                 structure_kwargs: dict | None = None,
                 node_state_kwargs: dict | None = None,
                 edge_states_kwargs: dict | None = None,
                 position_kwargs: dict | None = None,
                 interpolation_method: str | torch.Tensor | None = None) -> Data:
    """
    Sample a PyTorch Geometric graph from a graphon distribution with optional node states, edge states and positions.

    Parameters
    ----------
    n : int
        Number of nodes in the graph.
    device : torch.device | str, default = "cpu"
        Device on which to store edges, states, and positions.
    structure : str, default = "random"
        Graphon used to sample the edges. It can be ``"ring"``, ``"random"``,
        ``"sbm"``, or ``"bipartite"``.
    node_states : str | None, default = None
        Optional node-state generator. It can be ``"hard"``, ``"soft"``,
        ``"continuous"``, or None to omit node states.
    edge_states : str | None, default = None
        Optional edge-state generator: "hard", "soft", or "continuous".
    positions : str | None, default = None
        Optional node-position generator. It can be ``"ring"``, ``"bubbles"``,
        ``"square"``, ``"circle"``, ``"two_columns"``, or None to omit
        positions.
    structure_kwargs : dict | None, default = None
        Additional arguments passed to the structure-specific sampling function.
    node_state_kwargs : dict | None, default = None
        Additional arguments passed to ``sample_states``.
    edge_states_kwargs : dict | None, default = None
        Additional arguments passed to ``sample_states``.
    position_kwargs : dict | None, default = None
        Additional arguments passed to ``sample_positions``.
    interpolation_method : str | torch.Tensor | None, default = None
        None samples only existing edges. "fill" also samples every missing
        unordered pair, including absent self-loops, with the same state generator and parameters, storing
        both directions with identical features in missing_edge_index and
        missing_edge_attr. Each absent self-loop is stored only once.
        "zero", "discrete", or a tensor of shape [edge_dim] use
        interpolate_missing_edge_states to complete missing features.

    Returns
    -------
    torch_geometric.data.Data
        Sampled graph containing ``edge_index`` and ``num_nodes``. The ``x``
        and ``pos`` attributes are included when ``node_states`` and ``positions``
        are specified, respectively. When ``edge_states`` is specified,
        ``edge_attr`` contains [num_edges, d] features aligned with
        ``edge_index``. Each undirected edge is sampled once and its two
        directions share the same features. No dense feature tensor is stored.
        For hard states d=K (one-hot) or d=1 (class indices); for soft
        states d=K. Edgeless graphs have edge_attr of shape [0, d].
    """
    if not isinstance(interpolation_method, torch.Tensor):
        if interpolation_method not in (None, "fill", "zero", "discrete"):
            raise ValueError("interpolation_method must be None, 'fill', 'zero', 'discrete', or a tensor")

    structure_kwargs = {} if structure_kwargs is None else structure_kwargs
    node_state_kwargs = {} if node_state_kwargs is None else node_state_kwargs
    edge_states_kwargs = {} if edge_states_kwargs is None else edge_states_kwargs
    position_kwargs = {} if position_kwargs is None else position_kwargs

    if not isinstance(structure_kwargs, dict):
        raise TypeError("structure_kwargs must be a dictionary or None")
    if not isinstance(node_state_kwargs, dict):
        raise TypeError("node_state_kwargs must be a dictionary or None")
    if not isinstance(edge_states_kwargs, dict):
        raise TypeError("edge_states_kwargs must be a dictionary or None")
    if not isinstance(position_kwargs, dict):
        raise TypeError("position_kwargs must be a dictionary or None")

    edge_index = sample_edges(
        n = n,
        structure = structure,
        device = device,
        **structure_kwargs,
    )

    graph = Data(
        edge_index = edge_index,
        num_nodes = n,
    )

    _assign_states(graph, node_states, edge_states, node_state_kwargs,
                   edge_states_kwargs, interpolation_method, device)

    if positions is not None:
        position_parameters = position_kwargs.copy()
        if positions == "bubbles" and position_parameters.get("communities") is None:
            # Keep graph-based layouts here; bubbles itself only uses labels.
            position_parameters["communities"] = spectral_clustering(
                graph, device=device, K=position_parameters.get("K")
            )

        graph.pos = sample_positions(
            n = n,
            position_type = positions,
            device = device,
            **position_parameters,
        )

    return graph


def spatial_graph(n: int, device: torch.device | str = "cpu",
                  structure: str = "voronoi",
                  node_states: str | None = None,
                  edge_states: str | None = None,
                  positions: str | None = None,
                  structure_kwargs: dict | None = None,
                  node_state_kwargs: dict | None = None,
                  edge_states_kwargs: dict | None = None,
                  position_kwargs: dict | None = None,
                  interpolation_method: str | torch.Tensor | None = None) -> Data:
    """Sample positions, construct spatial edges, and assign graph states.

    Parameters
    ----------
    n : int
        Number of nodes.
    device : torch.device | str, default = "cpu"
        Device for positions, connectivity and states. Voronoi geometry is
        computed on CPU by build_graph, including when device is CUDA.
    structure : str, default = "voronoi"
        Spatial construction method: "voronoi" or "epsilon_voronoi".
    node_states, edge_states : str | None, default = None
        State generators, with the same behavior as graphon.
    positions : str
        Required position generator accepted by sample_positions. For
        "bubbles", supply K or explicit communities in position_kwargs.
    structure_kwargs : dict | None, default = None
        Construction parameters passed as build_graph's method_kwargs,
        for example {"epsilon": 0.1} for epsilon_voronoi.
    node_state_kwargs, edge_states_kwargs : dict | None, default = None
        Parameters for the respective state generators.
    position_kwargs : dict | None, default = None
        Parameters passed to sample_positions.
    interpolation_method : str | torch.Tensor | None, default = None
        Missing-edge completion, as in graphon: None, "fill", "zero",
        "discrete", or a feature vector.

    Returns
    -------
    torch_geometric.data.Data
        Graph with pos, edge_index, num_nodes and Voronoi cells, together
        with the requested node, edge and missing-edge states.
    """
    if positions is None:
        raise ValueError("positions must be specified for spatial_graph")
    if not isinstance(interpolation_method, torch.Tensor):
        if interpolation_method not in (None, "fill", "zero", "discrete"):
            raise ValueError("interpolation_method must be None, 'fill', 'zero', 'discrete', or a tensor")
    for name, kwargs in (("structure_kwargs", structure_kwargs),
                         ("position_kwargs", position_kwargs),
                         ("node_state_kwargs", node_state_kwargs),
                         ("edge_states_kwargs", edge_states_kwargs)):
        if kwargs is not None and not isinstance(kwargs, dict):
            raise TypeError(f"{name} must be a dictionary or None")

    coordinates = sample_positions(n=n, position_type=positions, device=device,
                                   **(position_kwargs or {}))
    graph = build_graph(coordinates, method=structure, method_kwargs=structure_kwargs)
    _assign_states(graph, node_states, edge_states, node_state_kwargs or {},
                   edge_states_kwargs or {}, interpolation_method, device)
    return graph


def _assign_states(graph: Data, node_states: str | None, edge_states: str | None,
                   node_state_kwargs: dict, edge_states_kwargs: dict,
                   interpolation_method: str | torch.Tensor | None,
                   device: torch.device | str) -> None:
    """Assign states in place, sharing features between reverse edge pairs."""
    n = graph.num_nodes
    edge_index = graph.edge_index
    if node_states is not None:
        graph.x = sample_states(
            n = n,
            state_type = node_states,
            device = device,
            **node_state_kwargs,
        )

    if edge_states is not None:
        # Identify unordered pairs independently of edge_index ordering.
        pairs = edge_index.sort(dim=0).values.T
        unique_pairs, inverse = torch.unique(pairs, dim=0, return_inverse=True)
        num_edges = unique_pairs.shape[0]
        # State generators require positive n. For an edgeless graph, one
        # sample validates parameters and determines feature width and dtype.
        features = sample_states(
            n = max(num_edges, 1), # Need at least one connection
            state_type = edge_states,
            device = device,
            **edge_states_kwargs,
        )[:num_edges] # Manages the 0-link case
        graph.edge_attr = features[inverse]

        if isinstance(interpolation_method, str) and interpolation_method == "fill":
            candidates = torch.triu_indices(n, n, offset=0, device=device)
            existing_keys = unique_pairs[:, 0] * n + unique_pairs[:, 1]
            candidate_keys = candidates[0] * n + candidates[1]
            missing = candidates[:, ~torch.isin(candidate_keys, existing_keys)]
            if missing.shape[1]:
                missing_features = sample_states(
                    n=missing.shape[1], state_type=edge_states,
                    device=device, **edge_states_kwargs,
                )
            else:
                missing_features = features.new_empty((0, features.shape[1]))
            # Sample once per unordered pair, then copy to its reverse direction.
            # Self-loops already have their only direction and must not be repeated.
            off_diagonal = missing[0] != missing[1]
            graph.missing_edge_index = torch.cat((missing, missing.flip(0)[:, off_diagonal]), dim=1)
            graph.missing_edge_attr = torch.cat((missing_features, missing_features[off_diagonal]), dim=0)
        elif interpolation_method is not None:
            completed = interpolate_missing_edge_states(graph, method=interpolation_method, device=device)
            graph.edge_attr = completed.edge_attr
            graph.missing_edge_index = completed.missing_edge_index
            graph.missing_edge_attr = completed.missing_edge_attr



#--------------------------------------------------
#PLOTTING
#--------------------------------------------------
from .plotting import plot_nodes, plot_graph
