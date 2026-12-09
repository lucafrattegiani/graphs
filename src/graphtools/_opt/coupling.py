from collections.abc import Sequence
import sys
from scipy.optimize import linear_sum_assignment
from torch_geometric.data import Data
import torch
import ot
from collections import Counter
import math

# Text output works in terminals and persists in saved notebook cell outputs.
from tqdm import tqdm

from ..validity import _graph_device, _floating_dtype
from ..utils.preprocessing import prepare_graphs_fgw
from ..utils.measures import state_distance
from ..utils.efficiency import graph_size


@torch.no_grad()
def hungarian_coupling(
    batch_1: Sequence[Data],
    batch_2: Sequence[Data],
    alpha: float = 0.5,
    *,
    feature_type: str = "continuous",
    device: torch.device | str | None = None,
    pair_batch_size: int = 32,
    reg: float = 0.01,
    max_iter: int = 50,
    tol: float = 1e-5,
    max_iter_inner: int = 100,
    tol_inner: float = 1e-6,
    verbose: bool = True,
    return_node_couplings: bool = False,
) -> tuple[torch.Tensor, dict]:
    """
    Computes an optimal uniform coupling between two batches of graphs:

    C_ij = FGW_alpha(batch_1[i], batch_2[j])
    W = argmin_W sum_ij W_ij C_ij
        subject to W >= 0 and row/column sums equal to 1/K.

    C -> Cross-batch graph cost matrix, computed with POT's batched FGW solver.
    W -> Graph-level coupling obtained by a one-to-one Linear assignment.
    K -> Number of graphs in each batch.

    Parameters:
    ----------
    batch_1, batch_2 : Sequence[torch_geometric.data.Data]
        Nonempty lists or tuples containing the same number K of graphs.
        Node counts must be positive but may vary within and between batches.
        Zero-mass nodes are filtered locally, then graphs are grouped by
        support size for computation without padding. For alpha > 0, provide a finite,
        symmetric structural matrix ``C`` of shape (n, n), dense or sparse.
        For alpha < 1, ``x`` of shape (n, d) is required, with the same feature
        dimension d for all graphs. Optional ``h`` of shape (n,) contains
        finite, nonnegative node masses summing to one; absent h uses uniform
        node masses. At alpha = 0, only x is used: C and h are ignored,
        and node masses are uniform. Graph-level masses are always 1/K.
        Input graphs and their tensors are not modified.
    alpha : float, default = 0.5
        Structural weight in [0, 1]. At 0, only the selected feature costs
        between node features with uniform node masses contribute;
        at 1, only structure contributes
        and node features are not required.
    feature_type : str, default = "continuous"
        Node feature cost: "continuous" uses squared Euclidean distance,
        "soft" uses Jensen-Shannon divergence in base 2, and "hard" uses
        one-hot agreement (1 for equal categories, 0 otherwise). Soft and
        hard features must share the same category ordering across graphs.
        Ignored when alpha = 1.
    device : torch.device | str | None, default = None
        Device for FGW computation and all returned tensors. If None, follow
        batch_1[0].edge_index (CPU if absent). Linear assignment runs on
        CPU, then its result is transferred to this device. An explicitly
        requested unavailable device raises an error.
    pair_batch_size : int, default = 32
        Maximum number of graph pairs solved simultaneously. Smaller values
        reduce intermediate memory usage. All K*K cross-batch pairs are
        evaluated; no within-batch distances are computed.
    reg : float, default = 0.01
        Finite positive coefficient of the KL proximal term in the FGW
        solver. Controls each optimization step; it is not an entropy penalty
        added to the returned FGW cost.
    max_iter : int, default = 50
        Maximum number of outer proximal iterations for each block of pairs.
    tol : float, default = 1e-5
        Nonnegative outer stopping tolerance on the maximum, across pairs,
        of the mean absolute change in the node transport plan.
    max_iter_inner : int, default = 100
        Maximum number of inner Bregman projection iterations per outer step.
        These projections enforce the node-mass constraints.
    tol_inner : float, default = 1e-6
        Nonnegative inner stopping tolerance on the maximum, across pairs,
        of the L2 row-marginal residual, checked periodically by POT.
    verbose : bool, default = True
        Print the FGW device and display a progress bar over all K*K graph
        pairs. The bar updates after each chunk, showing elapsed time and
        estimated remaining time. The final linear assignment runs on CPU.
        False disables both messages and the progress bar.
    return_node_couplings : bool, default = False
        Return node transport plans for the Hungarian-selected graph pairs.

    Returns:
    -------
    tuple[torch.Tensor, dict]
        Graph-level coupling ``W`` of shape (K, K), with exactly one entry
        1/K per row and column, and a dictionary containing:
        ``C`` : tensor of shape (K, K), with the FGW cost for each cross pair.
        ``assignment`` : long tensor of shape (K,), giving the target index
            in batch_2 assigned to each graph in batch_1.
        ``cost`` : scalar tensor equal to sum(W * C), the average matched cost.
        ``node_couplings`` : included only when return_node_couplings=True.
            List of K tensors. Entry i transports nodes of batch_1[i] to nodes
            of batch_2[assignment[i]], with shape [n_source, n_target] in
            original node order. 
        All tensors use the selected device. Floating input dtypes are
        promoted to a common dtype, with a minimum precision of float32.
    """
    # Sanity checks
    if not isinstance(return_node_couplings, bool):
        raise TypeError("return_node_couplings must be a boolean")

    # 1. Check the batch contract and select one device/dtype for all pairs.
    if len(batch_1) == 0 or len(batch_1) != len(batch_2):
        raise ValueError("Batches must be nonempty and have the same length.")
    if not 0 <= alpha <= 1 or not 0 < reg < float("inf"):
        raise ValueError("Require alpha in [0, 1] and finite reg > 0.")
    for name, value in (("pair_batch_size", pair_batch_size),
                        ("max_iter", max_iter), ("max_iter_inner", max_iter_inner)):
        if not isinstance(value, int) or isinstance(value, bool) or value < 1:
            raise ValueError(f"{name} must be a positive integer.")
    if not 0 <= tol < float("inf") or not 0 <= tol_inner < float("inf"):
        raise ValueError("Tolerances must be finite and nonnegative.")

    device = _graph_device(batch_1[0], device)
    # Select only attributes used by the chosen objective.
    attributes = ("x",) if alpha == 0 else (("C", "h", "x") if alpha < 1 else ("C", "h"))
    dtype = _floating_dtype(*(getattr(g, name, None)
                              for batch in (batch_1, batch_2)
                              for g in batch for name in attributes))
    dtype = torch.promote_types(dtype, torch.float32)
    K = len(batch_1) # batch size

    groups_1 = prepare_graphs_fgw(batch_1, alpha, device=device, dtype=dtype)
    groups_2 = prepare_graphs_fgw(batch_2, alpha, device=device, dtype=dtype)
    if alpha < 1:
        x1 = next(iter(groups_1.values()))["x"]
        x2 = next(iter(groups_2.values()))["x"]
        if x1.shape[2] != x2.shape[2]:
            raise ValueError("The two batches must have the same feature width.")

    # Compute every cross-batch cost, grouping only the numerical FGW solves.
    # Each pair of groups has fixed node counts, even for heterogeneous inputs.
    C = torch.empty((K, K), device=device, dtype=dtype)
    # Keep reduced-support plans indexed by original graph positions.
    # Hungarian needs the full cost matrix before we know which plans to keep.
    node_plans = {} if return_node_couplings else None
    with tqdm(total=K * K, desc=f"FGW costs ({C.device})", unit="pair",
              # Notebook streams cannot report their width: use 120 columns.
              # In a terminal, keep adapting to the actual window width.
              disable=not verbose, ncols=120, dynamic_ncols=sys.stderr.isatty(),
              leave=True) as progress:
        for group_1 in groups_1.values():
            for group_2 in groups_2.values():
                C1, h1, x1 = group_1["C"], group_1["h"], group_1["x"]
                C2, h2, x2 = group_2["C"], group_2["h"], group_2["x"]
                count_1, count_2 = C1.shape[0], C2.shape[0]
                if return_node_couplings:
                    source_indices = group_1["indices"].tolist()
                    target_indices = group_2["indices"].tolist()
                # Flatten the rectangular group-pair block, then solve in chunks
                # to limit memory. There is no local matching within these blocks.
                for start in range(0, count_1 * count_2, pair_batch_size):
                    stop = min(start + pair_batch_size, count_1 * count_2)
                    pairs = torch.arange(start, stop, device=device)
                    i, j = pairs // count_2, pairs % count_2
                    # Compute node costs independently for each pair in the chunk.
                    M = (state_distance(x1[i], x2[j], feature_type=feature_type) if alpha < 1
                         else C1.new_zeros((stop - start, C1.shape[1], C2.shape[1])))
                    result = ot.batch.solve_gromov_batch(
                        Ca=C1[i], Cb=C2[j], a=h1[i], b=h2[j], M=M,
                        alpha=alpha, loss="sqeuclidean", symmetric=True, reg=reg,
                        max_iter=max_iter, tol=tol,
                        max_iter_inner=max_iter_inner, tol_inner=tol_inner, grad="detach",
                    )
                    # Restore original batch positions, rather than group order.
                    C[group_1["indices"][i], group_2["indices"][j]] = result.value

                    if return_node_couplings:
                        # The solver returns plans in the same flattened order
                        # as the costs.
                        for offset, pair in enumerate(range(start, stop)):
                            source, target = divmod(pair, count_2)
                            key = (source_indices[source], target_indices[target])
                            node_plans[key] = (
                                result.plan[offset],
                                group_1["active_nodes"][source],
                                group_2["active_nodes"][target],
                            )

                    # Stored plan views keep their tensors alive independently of result.
                    # Release the solver wrapper and costs before the next chunk.
                    del result, M
                    # Count pairs, not chunks: groups and final chunks vary in size.
                    progress.update(stop - start)

    # Find one global optimal coupling after filling all K*K costs.
    if not torch.isfinite(C).all():
        raise RuntimeError("FGW produced nonfinite results; check inputs and solver settings.")
    rows, columns = linear_sum_assignment(C.cpu().numpy()) # Solve the optimization problem using the 1:1 assignment solution
    rows = torch.as_tensor(rows, device=device) # Indexes of the graphs from the first batch
    columns = torch.as_tensor(columns, device=device) # Corresponding 1:1 indexes of the graphs from the second batch
    assignment = torch.empty(K, dtype=torch.long, device=device)
    assignment[rows] = columns # For every graph in the first batch (rows), assign a single graph in the second batch (columns)
    W = torch.zeros_like(C)
    W[rows, columns] = 1 / K # Every entry [rows[i], columns[i]] corresponding to an existing assignment is set to 1/K to satisfy the marginal constraint
    info = {"C": C, "assignment": assignment, "cost": (W * C).sum()}
    if return_node_couplings:
        selected_plans = []
        for source, target in enumerate(assignment.tolist()):
            plan, source_nodes, target_nodes = node_plans[(source, target)]
            # Restore original node numbering, leaving zero-mass nodes at zero.
            # Allocate only selected full-size plans; discarded plans stay reduced.
            full_plan = plan.new_zeros((batch_1[source].num_nodes, batch_2[target].num_nodes))
            full_plan[source_nodes[:, None], target_nodes[None, :]] = plan
            selected_plans.append(full_plan)
        info["node_couplings"] = selected_plans
    return W, info


def align_graphs(source: Data, target: Data, coupling: torch.Tensor,
                 device: torch.device | str | None = None,
                 exclude_missing_edges: bool = True) -> tuple[Data, torch.Tensor]:
    """
    Align an extracted target representation into source-node coordinates.

    Parameters
    ----------
    source, target : torch_geometric.data.Data
        Graphs prepared externally with extract_features. Target must carry
        A and may carry x and F. Source supplies num_nodes/order only.
        Missing edge features must already have been imputed.
    coupling : torch.Tensor
        Nonnegative finite plan [n_source, n_target]. Zero-mass rows are
        removed; remaining rows are normalized internally to form R.
    device : torch.device | str | None, default = None
        Computation/output device. None requires consumed target tensors and
        coupling to share a device. Explicit transfers do not modify inputs.
    exclude_missing_edges : bool, default = True
        Average edge features only over existing target connections and
        renormalize their weights.
        False includes imputed/missing-pair features.

    Returns
    -------
    tuple[torch_geometric.data.Data, torch.Tensor]
        - Continuous target graph aligned with source graph.
        - List of source nodes removed from the alignment due to zero row mass.
    """
    # Sanity checks 
    if not isinstance(source, Data) or not isinstance(target, Data):
        raise TypeError("source and target must be PyG Data graphs")
    if not isinstance(exclude_missing_edges, bool):
        raise TypeError("exclude_missing_edges must be a boolean")
    n_source, n_target = source.num_nodes, target.num_nodes
    if not isinstance(coupling, torch.Tensor) or coupling.shape != (n_source, n_target):
        raise ValueError("coupling must have shape [n_source, n_target]")
    A, x, F = (getattr(target, name, None) for name in ("A", "x", "F"))
    if not isinstance(A, torch.Tensor) or A.shape != (n_target, n_target):
        raise ValueError("target.A must have shape [num_nodes, num_nodes]; call extract_features first")
    if x is not None and (x.ndim != 2 or x.shape[0] != n_target):
        raise ValueError("target.x must have shape [num_nodes, node_dim]")
    if F is not None and (F.ndim != 3 or F.shape[:2] != (n_target, n_target)):
        raise ValueError("target.F must have shape [num_nodes, num_nodes, edge_dim]")
    if exclude_missing_edges and F is not None and not ((A == 0) | (A == 1)).all():
        raise ValueError("exclude_missing_edges requires binary target.A describing original connectivity")

    # Device selection
    tensors = tuple(t for t in (coupling, A, x, F) if t is not None)
    if device is None:
        if len({t.device for t in tensors}) != 1:
            raise ValueError("coupling and target tensors must share the same device")
        device = coupling.device
    dtype = torch.promote_types(torch.float32, _floating_dtype(*tensors))
    coupling = coupling.to(device=device, dtype=dtype)

    # Row-sum positive mass check
    A = A.to(device=device, dtype=dtype)
    x = x.to(device=device, dtype=dtype) if x is not None else None
    F = F.to(device=device, dtype=dtype) if F is not None else None
    if not torch.isfinite(coupling).all() or (coupling < 0).any():
        raise ValueError("coupling must contain finite nonnegative values")
    row_mass = coupling.sum(dim=1, keepdim=True)
    if not torch.isfinite(row_mass).all():
        raise ValueError("Coupling row masses must be finite")

    # Remove zero-mass source nodes from the alignment
    active = row_mass.squeeze(1) > 0
    removed_nodes = torch.nonzero(~active, as_tuple=True)[0]
    if removed_nodes.numel() == n_source:
        raise ValueError("Coupling must have at least one source row with positive mass")
    if removed_nodes.numel():
        # Preserve source order while discarding rows that cannot be normalized
        coupling = coupling[active]
        row_mass = row_mass[active]

    R = coupling / row_mass
    adjacency_intermediate = R @ A
    aligned_A = adjacency_intermediate @ R.T
    del adjacency_intermediate # Release the first product before processing features.
    aligned_x = R @ x if x is not None else None
    aligned_F = None
    if F is not None:
        # Mask using original connectivity, not values of imputed features.
        # Feature channels are batched matrices, avoiding a loop over edges.
        values = F.masked_fill(~A.bool().unsqueeze(-1), 0) if exclude_missing_edges else F
        edge_intermediate = R @ values.permute(2, 0, 1)
        aligned_F = (edge_intermediate @ R.T).permute(1, 2, 0)
        del edge_intermediate, values # Neither is needed for renormalization.
        if exclude_missing_edges:
            # aligned_A is exactly the transported mass of existing edges.
            # A safe denominator avoids division by zero, including in backward.
            supported = aligned_A > 0
            denominator = torch.where(supported, aligned_A, torch.ones_like(aligned_A))
            divided_F = aligned_F / denominator.unsqueeze(-1)
            del aligned_F # Avoid retaining the old tensor while masking its replacement.
            aligned_F = divided_F.masked_fill(~supported.unsqueeze(-1), 0)
            del divided_F, denominator, supported
        aligned_F = aligned_F.contiguous()
    aligned = Data(num_nodes=n_source - removed_nodes.numel(), A=aligned_A, x=aligned_x, F=aligned_F)
    return aligned, removed_nodes


def hungarian_coupling_storage(
    n_sources: list[int], n_targets: list[int], K: int, item_bytes: int,
    pair_batch_size: int = 32, return_node_couplings: bool = True,
    pot_workspace_factor: float = 4.0,
) -> tuple[int, int]:
    """
    Estimate output bytes and peak additional storage of hungarian_coupling call.

    Parameters
    ----------
    n_sources, n_targets : list[int]
        Node counts in equally sized, nonempty source and target minibatches.
    K : int
        Width of node features used for FGW.
    item_bytes : int
        Bytes per floating element at the effective FGW precision.
    pair_batch_size : int, default = 32
        Maximum number of graph pairs passed to one POT solve.
    return_node_couplings : bool, default = True
        Whether candidate plans are retained and selected full plans returned.
    pot_workspace_factor : float, default = 4
        Additional internal POT solver workspace memory requirement.

    Returns
    -------
    tuple[int, int]
        output_bytes, peak_bytes. Outputs include W, info['C'], assignment,
        scalar cost and, when requested, selected node plans. The peak includes
        these outputs and the main intermediate storage created by the routine.
    """

    B = len(n_sources)
    index_bytes = torch.empty((), dtype=torch.int64).element_size()

    #--------------------------------------------------
    # Prepared graphs storage
    #--------------------------------------------------

    # For every graph the function returns a tuple of (C, h, X)
    grouped_elements = sum(n * n + n + n * K for n in (*n_sources, *n_targets))
    groups_bytes = item_bytes * grouped_elements

    # Additional attributes returned by prepared_batches
    mappings_bytes = index_bytes * (sum(n_sources) + sum(n_targets) + 2 * B)

    # Sum the two components
    preparation_peak = 2 * groups_bytes + mappings_bytes

    #--------------------------------------------------
    # Output coupling storage
    #--------------------------------------------------

    cost_matrix_bytes = item_bytes * B * B # Graph-level of both the cost matrix of shape (B, B) and the graph-level coupling of shape (B, B)
    assignment_bytes = index_bytes * B # Graph-level of the assignment tensor of shape (B,)

    # Memory required for storing only the selected node transport plans
    selected_bytes = (item_bytes * sum(n * m for n, m in zip(sorted(n_sources), sorted(n_targets)))
                      if return_node_couplings else 0)

    # Output bytes for hungarian coupling
    output_bytes = 2 * cost_matrix_bytes + assignment_bytes + item_bytes + selected_bytes

    #--------------------------------------------------
    # Temporary POT solver storage
    #--------------------------------------------------

    # Memory required for storing all possible node transport plans across all possible source-target graph pairs
    candidate_bytes = (item_bytes * sum(n_sources) * sum(n_targets)
                       if return_node_couplings else 0) # Need to temporary store all of them due to current algorithm implementation

    # Storage required for computing node cost matrices and executing POT solver (considering the maximum over all possible source-target graph pairs)
    chunk_workspace = 0
    for n, count_source in Counter(n_sources).items(): # Loop over source: n -> current source graph size, count_source -> number of source graphs with size n
        for m, count_target in Counter(n_targets).items(): # Loop over target: m -> current target graph size, count_target -> number of target graphs with size m
            
            # Input-output tensors for POT solver
            chunk = min(pair_batch_size, count_source * count_target) # chunk -> number of source-target graph pairs to be solved simultaneously by POT solver (can't exceed pair_batch_size)
            solver_inputs = item_bytes * chunk * (n * n + m * m + n + m) # Storage required for (C, h) matrices for both graphs
            feature_inputs = item_bytes * chunk * (n + m) * K # Node feature matrices for both graphs
            node_costs = item_bytes * chunk * n * m # Inter-graphs cost node matrix M
            current_plan = item_bytes * chunk * n * m # Node-node transport plans in the current chunk of source-target graph pairs

            # Estimate additional internal POT solver workspace memory requirement as a multiplier of the input tensors
            POT_solver_workspace = math.ceil(pot_workspace_factor * solver_inputs)

            # Update POT solver maximum storage requirement
            workspace = (solver_inputs + feature_inputs + node_costs + current_plan
                         + POT_solver_workspace)
            chunk_workspace = max(chunk_workspace, workspace)

    # Memory peak during POT solver execution
    solving_peak = groups_bytes + mappings_bytes + cost_matrix_bytes + candidate_bytes + chunk_workspace


    selection_peak = (groups_bytes + mappings_bytes + candidate_bytes + output_bytes + chunk_workspace)
    return output_bytes, max(preparation_peak, solving_peak, selection_peak)


def align_graphs_storage(n_source: int, n_target: int, K: int, d: int,
                         item_bytes: int, exclude_missing_edges: bool = True) -> int:
    """
    Estimate memory storage required by one align_graphs call. Dividing the required storage in a persistent memory requested
    for the whole alignment process and a temporary memory required by some operations only that allows to estimate the
    peak requirement.

    Parameters
    ----------
    n_source, n_target : int
        Node counts of the source and target graphs.
    K, d : int
        Node and edge feature widths. Use zero for an absent component.
    item_bytes : int
        Bytes per floating element at the effective alignment dtype (including
        any promotion from the coupling dtype).
    exclude_missing_edges : bool, default = True
        Include masking and renormalization storage when enabled.

    Returns
    -------
    int
        Estimated total memory in bytes required for the alignment.
    """
    # Persistent storage for outputs and long-lived intermediates
    output_bytes = item_bytes * graph_size(n_source, K, d) # Output elements
    row_mass_bytes = item_bytes * n_source
    R_matrix_bytes = item_bytes * n_source * n_target
    persistent_bytes = output_bytes + row_mass_bytes + R_matrix_bytes

    # First adjacency product R @ A; the second product is included in the output_bytes
    adjacency_workspace = item_bytes * n_source * n_target
    if d == 0:
        return persistent_bytes + adjacency_workspace

    # First edge product R @ F; the second product is included in the output_bytes
    transport_workspace = item_bytes * d * n_source * n_target

    if exclude_missing_edges:
        values_bytes = item_bytes * n_target * n_target * d # Copy edge features tensor
        supported_bytes = n_source * n_source  # One boolean per source pair
        denominator_bytes = item_bytes * n_source * n_source # Storage for normalization of aligned_F with existing edges
        persistent_bytes += values_bytes + supported_bytes + denominator_bytes

        # Phase-specific temporary storage: compute denominator
        masking_workspace = 2 * n_target * n_target  # A.bool() mask and its negation
        denominator_workspace = item_bytes * n_source * n_source  # ones_like(A) variable

        # Phase-specific temporary storage: renormalization of aligned_F with existing edges
        pre_masking_aligned_F_bytes = item_bytes * d * n_source * n_source # One extra F: old/divided, or divided/masked output.
        negated_supported_bytes = n_source * n_source # Negation through ~supported
        renormalization_workspace = pre_masking_aligned_F_bytes + negated_supported_bytes
    else:
        masking_workspace = denominator_workspace = renormalization_workspace = 0

    temporary_bytes = (
        adjacency_workspace, masking_workspace, transport_workspace,
        denominator_workspace, renormalization_workspace,
    )
    return persistent_bytes + max(temporary_bytes)
