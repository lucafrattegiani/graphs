"""Time-conditioned graph velocity predictor."""

import math
from copy import deepcopy

import torch
from torch import nn

from ..validity import _validate_size
from .outprocessing import process_velocity

#--------------------------------------------------
#SUB-MODULES ARCHITECTURES
#--------------------------------------------------

def mlp(input_dim: int, output_dim: int, hidden_dims: list[int],
        activation: list[str] | str | None = None) -> nn.Sequential:
    """
    Build an MLP with configurable activation functions for each layer.

    Parameters
    ----------
    input_dim, output_dim : int
        Input and output widths.
    hidden_dims : list[int]
        Width of each hidden layer; [] creates a single linear projection.
    activation : list[str], str or None, default = None
        One entry per linear layer, including the output: len(hidden_dims) + 1.
        Choices are "linear", "silu", "relu", "gelu", "tanh" and "sigmoid".
        None generates SiLU for hidden layers and a linear output.

    Returns
    -------
    nn.Sequential
        Linear layers followed by the corresponding non-linearities.
    """
    # Selectable activation functions
    activations = {"silu": nn.SiLU, "relu": nn.ReLU, "gelu": nn.GELU,
                   "tanh": nn.Tanh, "sigmoid": nn.Sigmoid}
    for width in hidden_dims:
        _validate_size(width, "hidden dimension")

    # Default activation : SiLU for hidden layers, linear for output layer
    if activation is None: # No activation specified
        activation = ["silu"] * len(hidden_dims) + ["linear"]
    elif isinstance(activation, str): # Single activation specified for all layers
        activation = [activation] * len(hidden_dims) + ["linear"]
    if len(activation) != len(hidden_dims) + 1:
        raise ValueError("activation must contain one entry per linear layer, including the output")

    dimensions = [input_dim, *hidden_dims, output_dim] # Input-output dimensions for each layer
    layers = []
    for start, end, name in zip(dimensions[:-1], dimensions[1:], activation):
        if name != "linear" and name not in activations:
            raise ValueError(f"Unsupported activation {name!r}; choose linear or {tuple(activations)}")
        layers.append(nn.Linear(start, end)) # Insert a linear layer
        if name != "linear":
            layers.append(activations[name]()) # Inster the corresponding non-linearity

    return nn.Sequential(*layers)

#--------------------------------------------------
#HIDDEN STATE EVOLUTION ARCHITECTURES
#--------------------------------------------------

class EdgeAwareAttentionLayer(nn.Module):
    """
    Graph attention layer processing node states, structural constraints and edge features.
    Correspond to the single-step transformation between state (l-1) and state (l).

    Parameters
    ----------
    hidden_dim : int
        Node, edge and message width H.
    mlp_kwargs : dict
        Configurations for edge_transform, message, node_update and
        edge_update sub-modules, each containing hidden_dims and optionally activation.
        Each layer constructs independent trainable parameters.
    """

    def __init__(self, hidden_dim: int, mlp_kwargs: dict):
        super().__init__()
        self.scale = math.sqrt(hidden_dim) # Square root of the hidden dimension for scaling the attention scores.
        self.query = nn.Linear(hidden_dim, hidden_dim, bias=False) # Queries matrix W_Q^{(l)} with dimension [hidden_dim, hidden_dim].
        self.key = nn.Linear(hidden_dim, hidden_dim, bias=False) # Keys matrix W_Q^{(l)} with dimension [hidden_dim, hidden_dim].
        self.edge_transform = mlp(hidden_dim, hidden_dim, **mlp_kwargs["edge_transform"]) # MLP for processing [edge_features, adjacency].
        self.message = mlp(3 * hidden_dim, hidden_dim, **mlp_kwargs["message"]) # MLP for processing (state_i, state_j, structure_{ij}) information into the "messages".
        self.node_update = mlp(hidden_dim, hidden_dim, **mlp_kwargs["node_update"]) # MLP for extracting node updates from aggregated messages m_i.
        self.edge_update = mlp(hidden_dim, hidden_dim, **mlp_kwargs["edge_update"]) # MLP for extracting edge updates from messages m_{ij}.

    def forward(self, h: torch.Tensor, b: torch.Tensor,
                A: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Implement the forward pass updating hidden states:

        hidden_state^{(l)} = EdgeAwareAttentionLayer(hidden_state^{(l-1)})

        Parameters
        ----------
        h : torch.Tensor
            Node hidden states of shape [B, N, H].
        b : torch.Tensor
            Edge hidden states of shape [B, N, N, H].
        A : torch.Tensor
            Adjacency matrix of shape [B, N, N] used as a soft attention bias.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor]
            Updated node and edge hidden states of shapes [B, N, H] and [B, N, N, H], respectively.
        """
        scores = self.query(h) @ self.key(h).transpose(-1, -2) / self.scale # Compute attention scores using queries and keys, scaled by the square root of the hidden dimension.
        attention = (scores + A).softmax(dim=-1) # Compute attention weights with soft-adjacency structural bias.

        # Split the first message projection instead of materializing [h_i,h_j,psi(b)].
        # This is exactly the same linear map on the concatenated 3H features.
        first = self.message[0]
        width = h.shape[-1]
        weight_i, weight_j, weight_edge = first.weight.split(width, dim=1)
        messages = (
            nn.functional.linear(h, weight_i).unsqueeze(2)
            + nn.functional.linear(h, weight_j).unsqueeze(1)
            + nn.functional.linear(self.edge_transform(b), weight_edge, first.bias)
        )
        for layer in list(self.message.children())[1:]:
            messages = layer(messages)

        aggregated = torch.einsum("bij,bijh->bih", attention, messages)
        return h + self.node_update(aggregated), b + self.edge_update(messages)

    def embeddings_storage(self, n_sources: list[int]) -> int:
        """
        Estimate embedding allocation bytes for one edge-aware attention layer.

        Count the following representations using the common hidden width H:

        - Per node: query, key, aggregated message and the residual-updated node
          embedding, each with H elements.
        - Per ordered node pair, including self-loops: attention logit and score,
          each with one element, and the residual-updated edge embedding of width H.
        - MLP outputs: all linear-layer outputs, including the final layer, in
          edge_transform, message, node_update and edge_update. node_update is
          applied per node; the other three MLPs are applied per node pair.
          Their intermediate widths are read from the actual layer modules.

        Parameters
        ----------
        n_sources : list[int]
            Node count of each graph; counts are summed without padding.

        Returns
        -------
        int
            Estimated bytes using the parameter dtype. No safety factor is applied
            here; GraphVelocityField applies it once to its combined estimate.
        """
        H = self.query.out_features
        item_bytes = next(self.parameters()).element_size()
        n_node_embeddings = sum(n_sources)
        n_edge_embeddings = sum(n * n for n in n_sources)

        # Node-related components
        query_embeddings = n_node_embeddings * H # Query embeddings for all nodes
        key_embeddings = n_node_embeddings * H # Key embeddings for all nodes
        aggregated_message_embeddings = n_node_embeddings * H # Aggregated message embeddings for all nodes

        updated_node_embeddings = n_node_embeddings * H # Updated node embeddings for all nodes
        updated_node_embeddings += n_node_embeddings * sum(module.out_features for module in self.node_update if isinstance(module, nn.Linear)) # Updated node embeddings for all nodes (intermediate layers)

        node_embeddings_attention = query_embeddings + key_embeddings + aggregated_message_embeddings + updated_node_embeddings # Total node embeddings for each layer of the attention module

        # Edge-related components
        attention_logit_embeddings = n_edge_embeddings # Attention logit embeddings for all edges
        attention_score_embeddings = n_edge_embeddings # Attention score embeddings for all edges
        processed_edge_embeddings = n_edge_embeddings * sum(module.out_features for module in self.edge_transform 
                                                            if isinstance(module, nn.Linear)) # Processed edge embeddings for all edges
        message_embeddings = n_edge_embeddings * sum(module.out_features for module in self.message 
                                                     if isinstance(module, nn.Linear)) # Message embeddings for all edges

        updated_edge_embeddings = n_edge_embeddings * H # Updated edge embeddings for all edges (after summation)
        updated_edge_embeddings += n_edge_embeddings * sum(module.out_features for module in self.edge_update if isinstance(module, nn.Linear)) # Updated edge embeddings for all edges (intermediate layers)

        edge_embeddings_attention = (attention_logit_embeddings + attention_score_embeddings +
                                     processed_edge_embeddings + message_embeddings + updated_edge_embeddings) # Total edge embeddings for each layer of the attention module
        return item_bytes * (node_embeddings_attention + edge_embeddings_attention)

#--------------------------------------------------
#GRAPH VELOCITY FIELD ARCHITECTURE
#--------------------------------------------------


class GraphVelocityField(nn.Module):
    """
    Graph vector field predictor (neural network approximation), computing an estimate of:

    v(A, t) = dA/dt -> Adjacency velocity
    v(X, t) = dX/dt -> Node feature velocity
    v(F, t) = dF/dt -> Edge feature velocity

    Parameters
    ----------
    node_dim, edge_dim : int | None, default = None
        Input/output feature widths, required only when node attributes or edge attributes are declared
        in matrix_properties. Dimensions for absent components are ignored.
    hidden_dim : int, default = 64
        Shared latent width H, including the time embedding.
    num_layers : int, default = 3
        Number L of consecutive hidden layers for computing the vector field.
    mlp_kwargs : dict or None
        Optional configurations for the time encoder, node encoder, edge encoder,
        edge_transform, message, node_update and edge_update sub-modules.
        Each sub-module can have its own activation function which can be specified as in the following example:

        mlp_kwargs = {
            "time": {"hidden_dims": [hidden_dim], "activation": ["silu", "linear"]},
            "node_encoder": {"hidden_dims": [hidden_dim], "activation": ["silu", "linear"]},
            "edge_encoder": {"hidden_dims": [hidden_dim], "activation": ["silu", "linear"]},
            "edge_transform": {"hidden_dims": [hidden_dim], "activation": ["silu", "linear"]},
            "message": {"hidden_dims": [2 * hidden_dim], "activation": ["silu", "linear"]},
            "node_update": {"hidden_dims": [hidden_dim], "activation": ["silu", "linear"]},
            "edge_update": {"hidden_dims": [hidden_dim], "activation": ["silu", "linear"]},
            "node_head": {"activation": ["linear"]},
            "edge_head": {"activation": ["tanh"]},
            "adjacency_head": {"activation": ["linear"]},
        }
        Output heads have fixed widths H -> node_dim, H -> edge_dim and H -> 1,
        with no hidden layers. Only their activation can be configured; it is
        applied after the projection and before structural output processing.
        Omitting activation uses SiLU for hidden layers and a linear output.
        Explicit lists must contain one entry per linear layer, including output.
        Settings for absent modules (node_encoder/node_head without X, and
        edge_head without F) are ignored.
    matrix_properties : dict or None
        Active dense components and their properties. Allowed keys are:
            - A: graph adjacency matrix. Always included. Supports {"symmetric", "antisymmetric", "no_self_loops"}.
            - X: node state matrix. Optional. Supports {"soft"}.
            - F: edge state matrix. Optional.
    """

    def __init__(self, node_dim: int | None = None, edge_dim: int | None = None, hidden_dim: int = 64,
                 num_layers: int = 3, mlp_kwargs: dict | None = None,
                 matrix_properties: dict | None = None):
        super().__init__()

        # Matrix properties management
        self.matrix_properties = deepcopy({} if matrix_properties is None else matrix_properties) # Assign the attribute if provided
        if self.matrix_properties.keys() - {"A", "X", "F"}: # Check key's validity
            raise ValueError("matrix_properties keys must be chosen from A, X and F")
        self.matrix_properties.setdefault("A", []) # Default: adjacency matrix is required

        # Encoder dimensions validation
        for name, value in (("hidden_dim", hidden_dim), ("num_layers", num_layers)):
            _validate_size(value, name)
        if "X" in self.matrix_properties:
            _validate_size(node_dim, "node_dim")
        if "F" in self.matrix_properties:
            _validate_size(edge_dim, "edge_dim")

        self.hidden_dim = hidden_dim # Hidden dimensions
        self.node_dim = node_dim if "X" in self.matrix_properties else None # Input dimensions of node state encoder
        self.edge_dim = edge_dim if "F" in self.matrix_properties else None # Input dimensions of edge state encoder

        # Configuration for MLP sub-modules
        config = { # Set default status -> 1 hidden layer with hidden_dim width (can be overwritten by user-specified mlp_kwargs)
            "time": {"hidden_dims": [hidden_dim]},
            "node_encoder": {"hidden_dims": []}, # No hidden layers as default
            "edge_encoder": {"hidden_dims": []}, # No hidden layers as default
            "edge_transform": {"hidden_dims": [hidden_dim]},
            "message": {"hidden_dims": [2 * hidden_dim]},
            "node_update": {"hidden_dims": [hidden_dim]},
            "edge_update": {"hidden_dims": [hidden_dim]},
            "node_head": {"activation": ["linear"]},
            "edge_head": {"activation": ["linear"]},
            "adjacency_head": {"activation": ["linear"]},
        }

        # Add/replace user-specified configurations for MLP sub-modules, if provided
        for name, options in (mlp_kwargs or {}).items():
            if name not in config: # Signal non-existing MLP component
                raise ValueError(f"Unknown MLP component {name!r}")
            if ((name in ("node_encoder", "node_head") and self.node_dim is None)
                    or (name == "edge_head" and self.edge_dim is None)):
                continue  # Keep shared configurations usable with fewer components
            if name in ("node_head", "edge_head", "adjacency_head") and options.keys() - {"activation"}:
                raise ValueError(f"{name} only accepts activation; projection dimensions are fixed")
            # Accept previous single-string head settings as a one-entry list.
            if name in ("node_head", "edge_head", "adjacency_head") and isinstance(options.get("activation"), str):
                options = {**options, "activation": [options["activation"]]}
            config[name].update(options) # Add/replace user-specified options to the default configuration

        # Encoder modules
        self.time_encoder = mlp(1, hidden_dim, **config["time"]) # Time encoder module output_dim -> H

        # Set edge-node encoders according to specified graph components
        self.node_encoder = (mlp(self.node_dim, hidden_dim, **config["node_encoder"])
                             if self.node_dim is not None else None) # None if X is not included
        self.edge_encoder = mlp((self.edge_dim or 0) + 1, hidden_dim, **config["edge_encoder"]) # None if F is not included

        # Velocity field layers (config specifies variations in the MLP sub-modules for each layer)
        self.layers = nn.ModuleList([
            EdgeAwareAttentionLayer(hidden_dim, config) for _ in range(num_layers)
        ])

        # Decoder modules
        self.node_head = (mlp(hidden_dim, self.node_dim, hidden_dims=[], **config["node_head"])
                          if self.node_dim is not None else None) # None if X is not included
        self.edge_head = (mlp(hidden_dim, self.edge_dim, hidden_dims=[], **config["edge_head"])
                          if self.edge_dim is not None else None) # None if F is not included
        self.adjacency_head = mlp(hidden_dim, 1, hidden_dims=[], **config["adjacency_head"])

    def forward(self, A: torch.Tensor, X: torch.Tensor | None = None, F: torch.Tensor | None = None,
                t: float | torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        """
        Approximate the velocity field for the declared graph components.

        Parameters
        ----------
        A : torch.Tensor
            Adjacency matrix of shape [B, N, N] or [N, N] for a single graph.
        X : torch.Tensor | None
            Node features [B, N, node_dim] or [N, node_dim]. Required only
            when X is active; otherwise omit it.
        F : torch.Tensor | None
            Edge features [B, N, N, edge_dim] or [N, N, edge_dim]. Required
            only when F is active; otherwise omit it.
        t : float or torch.Tensor
            Required time coordinates, either a scalar or a tensor of shape
            [B]. Remember to always specify the name of this parameter when calling the forward method!

        Returns
        -------
        dict[str, torch.Tensor]
            Dictionary containing A and only the active optional velocities:
            - "A": Adjacency velocity of shape [B, N, N] or [N, N]
            - "X": Node feature velocity of shape [B, N, node_dim] or [N, node_dim]
            - "F": Edge feature velocity of shape [B, N, N, edge_dim] or [N, N, edge_dim]
        """
        # Sanity checks on input parameters
        if t is None:
            raise ValueError("t must be specified")
        if not isinstance(A, torch.Tensor) or A.ndim not in (2, 3):
            raise ValueError("A must have shape [B,N,N] or [N,N]")
        for key, value in (("X", X), ("F", F)):
            if key in self.matrix_properties:
                if not isinstance(value, torch.Tensor):
                    raise ValueError(f"{key} must be provided as a tensor")
            elif value is not None:
                raise ValueError(f"{key} is not enabled in matrix_properties")

        # Unique graph case: no batches provided but a single graph is passed to forward method
        single = A.ndim == 2 # The batch dimension is missing (single graph case)
        if single: # Add the batch dimension
            A = A.unsqueeze(0)
            X = X.unsqueeze(0) if X is not None else None
            F = F.unsqueeze(0) if F is not None else None

        # Mismatching dimensions or invalid shapes
        if A.ndim != 3 or A.shape[1] != A.shape[2]:
            raise ValueError("A must have shape [B,N,N] or [N,N]")
        batch, nodes, _ = A.shape
        if X is not None and X.shape != (batch, nodes, self.node_dim):
            raise ValueError("X must match the graph dimensions and node_dim")
        if F is not None and F.shape != (batch, nodes, nodes, self.edge_dim):
            raise ValueError("F must match the graph dimensions and edge_dim")
        t = torch.as_tensor(t, device=A.device, dtype=A.dtype)
        if t.ndim == 0:
            t = t.expand(batch)
        if t.shape != (batch,):
            raise ValueError("t must be scalar or have shape [B]")

        # Encoding time and features
        time_embedding = self.time_encoder(t.unsqueeze(-1))
        h = (self.node_encoder(X) + time_embedding[:, None, :] if X is not None
             else time_embedding[:, None, :].expand(-1, nodes, -1)) # Node encoder creates equal latent vectors for each node equal to the latent vector for the corresponding time 
        pair_features = torch.cat((F, A.unsqueeze(-1)), dim=-1) if F is not None else A.unsqueeze(-1) # Stack together adjacency and edge features (when included)
        b = self.edge_encoder(pair_features)
        b = b + time_embedding[:, None, None, :]

        # Hidden layers acting on graph embeddings
        for layer in self.layers:
            h, b = layer(h, b, A)

        # Project back embeddings to original feature dimensions
        velocity_A = self.adjacency_head(b).squeeze(-1)

        # Construct the output according to the included graph components
        output = {"A": velocity_A}
        if self.node_head is not None:
            output["X"] = self.node_head(h)
        if self.edge_head is not None:
            output["F"] = self.edge_head(b)

        # Apply structural constraints while all outputs still have a batch axis
        output = process_velocity(output, self.matrix_properties)
        
        return {key: value.squeeze(0) for key, value in output.items()} if single else output

    def embeddings_storage(self, n_sources: list[int], safety_factor: float = 3.0) -> int:
        """
        Estimate encoder and attention embedding allocation bytes.

        Encoder contributions are computed once per forward pass:

        - node_encoder and edge_encoder: all linear-layer outputs plus the node
          and edge embeddings produced by adding the time embedding, of width H.
        - time_encoder: all linear-layer outputs, including its final H-dimensional
          time embedding, with one time per graph.

        Each attention layer contributes its own estimate through
        EdgeAwareAttentionLayer.embeddings_storage(n_sources). The encoder and attention
        byte counts are summed before applying a single safety factor.

        Parameters
        ----------
        n_sources : list[int]
            Node count of each graph; counts are summed without padding.
            For mixed sizes this is cumulative allocation volume, not the
            peak of sequential size groups.
        safety_factor : float, default = 3
            Multiplier for intermediate activations and backward uncertainty,
            applied once to the combined encoder and attention count.

        Returns
        -------
        int
            Estimated embedding and activation storage in bytes, using the model
            parameter dtype.
        """
        # Assume activations use the model parameter dtype, as in current training.
        item_bytes = next(self.parameters()).element_size()
        H = self.hidden_dim
        n_edge_embeddings = sum(n * n for n in n_sources)
        n_node_embeddings = sum(n_sources)
        n_time_embeddings = len(n_sources)

        #--------------------------------------------------
        # Encoder module embeddings sizes
        #--------------------------------------------------
        # Node embeddings
        # Without X, expanding the time embedding is a view, not a new allocation.
        node_embeddings_encoder = 0
        if self.node_encoder is not None:
            node_embeddings_encoder = n_node_embeddings * H # Final (after time summation)
            node_embeddings_encoder += n_node_embeddings * sum(layer.out_features for layer in self.node_encoder if isinstance(layer, nn.Linear)) # Intermediate layers

        # Edge embeddings
        edge_embeddings_encoder = n_edge_embeddings * H # Final (after time summation)
        edge_embeddings_encoder += n_edge_embeddings * sum(layer.out_features for layer in self.edge_encoder if isinstance(layer, nn.Linear)) # Intermediate layers

        # Time embeddings
        time_embeddings_encoder = n_time_embeddings * sum(layer.out_features for layer in self.time_encoder if isinstance(layer, nn.Linear)) # Intermediate layers

        encoder_embeddings = node_embeddings_encoder + edge_embeddings_encoder + time_embeddings_encoder # Total encoder embeddings
    
        #--------------------------------------------------
        # Attention module embeddings sizes
        #--------------------------------------------------
        attention_bytes = 0
        for layer in self.layers:
            attention_bytes += layer.embeddings_storage(n_sources)

        # Each layer returns bytes; apply the safety factor once to the total.
        activations_bytes = int(safety_factor * (item_bytes * encoder_embeddings + attention_bytes))
        return activations_bytes

