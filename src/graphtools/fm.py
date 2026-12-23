#--------------------------------------------------
#PROBABILITY PATHS
#--------------------------------------------------
from ._flow_matching.paths import probability_path, vector_field, sample_time

#--------------------------------------------------
#GRAPH VELOCITY FIELD ARCHITECTURE
#--------------------------------------------------
from ._flow_matching.model import GraphVelocityField

#--------------------------------------------------
#TRAINING OBJECTIVES
#--------------------------------------------------
from ._flow_matching.losses import flow_matching_loss, endpoint_loss, combine_losses

#--------------------------------------------------
#TRAINING ROUTINES
#--------------------------------------------------
from ._flow_matching.training import train_model
from ._flow_matching.efficiency import estimate_ram_storage, estimate_gpu_storage

from copy import deepcopy
from pathlib import Path
from graphtools.utils.training import _cpu_copy, _rebuild_optimizer

import torch

# Allowed list of optimizers
_OPTIMIZERS = {
    "adam": torch.optim.Adam, "adamw": torch.optim.AdamW,
    "sgd": torch.optim.SGD, "rmsprop": torch.optim.RMSprop,
    "adagrad": torch.optim.Adagrad,
}

#--------------------------------------------------
#FLOW-MATCHING MODEL
#--------------------------------------------------

class GraphFlow:
    """
    Implementation of graph flow matching model (`Flowette <https://arxiv.org/abs/2210.02747>`_).

    Parameters
    ----------
    node_dim, edge_dim : int | None, default = None
        Feature widths required only when x or edge_attr is declared in
        graph_components. Dimensions for excluded components are ignored
        and stored as None in model_config.
    hidden_dim : int, default = 64
        Common latent width of node, edge and time embeddings.
    num_layers : int, default = 3
        Number of edge-aware attention layers.
    mlp_kwargs : dict or None
        Per-component MLP settings accepted by GraphVelocityField, including
        activation-only settings for node_head, edge_head and adjacency_head.
    device : torch.device or str, default = "cpu"
        Device used for the model parameters.
    dtype : torch.dtype, default = torch.float32
        Floating-point parameter dtype.
    optimizer : str, default = "adam"
        Selected optimizer {adam, adamw, sgd, rmsprop or adagrad}. Optimizer kwargs can be specified in fit() or transform().
    graph_components : dict or None
        Attribute names mapped to lists of structural properties. None selects
        topology alone. edge_index is always included; x and edge_attr are
        included only when declared, even with an empty property list.

        Examples: GraphFlow() creates a topology-only model;
        GraphFlow(node_dim=5, graph_components={"x": ["soft"]}) also models
        node features; GraphFlow(edge_dim=3, graph_components={"edge_attr": []})
        also models edge features.

    Attributes
    ----------
    model : GraphVelocityField
        Trainable neural velocity predictor for graph-structured data.
    model_config : dict
        Architecture configuration used to reconstruct the predictor.
    graph_components : dict
        Graph components configuration {edge_index, and optional x, edge_attr}.
    matrix_properties : dict
        Derived internal component's properties.
    optimizer : torch.optim.Optimizer
        Optimizer attached to this model and retained across training calls.
    history : list
        Epoch metrics from fit/transform calls; initially empty.
    training_config : dict
        Most recent fit/transform settings; initially empty.
    epochs_trained : int
        Number of completed training epochs; initially zero.
    """

    def __init__(self, node_dim: int | None = None, edge_dim: int | None = None, hidden_dim: int = 64,
                 num_layers: int = 3, mlp_kwargs: dict | None = None,
                 device: torch.device | str = "cpu",
                 dtype: torch.dtype = torch.float32,
                 optimizer: str = "adam",
                 graph_components: dict | None = None):

        # Sanity checks on specified type
        if not isinstance(dtype, torch.dtype) or not dtype.is_floating_point:
            raise TypeError("dtype must be a floating-point torch.dtype")

        # ---------------------------------------- Graph components management ----------------------------------------

        # Default value requires adjacency matrix at least
        if graph_components is None:
            graph_components = {} 
        if not isinstance(graph_components, dict):
            raise TypeError("graph_components must be a dictionary or None")
        self.graph_components = {"edge_index": []}

        # Mapping between Data PyG object attribute names and matrices's names
        names = {"edge_index": "A", "x": "X", "edge_attr": "F"}

        # Allowed matrix properties
        allowed = {
            "edge_index": {"symmetric", "antisymmetric", "no_self_loops"},
            "x": {"soft"},
            "edge_attr": {"symmetric", "antisymmetric", "no_self_loops"},
        }

        # Sanity checks
        if graph_components.keys() - names.keys():
            raise ValueError(f"graph_components keys must be chosen from {tuple(names)}")

        # Store graph components and sanity checks
        self.graph_components.update(deepcopy(graph_components))
        for attribute, properties in self.graph_components.items():
            if not isinstance(properties, list):
                raise TypeError(f"graph_components[{attribute!r}] must be a list of property names")
            if any(not isinstance(name, str) or name not in allowed[attribute] for name in properties):
                raise ValueError(f"Properties for {attribute} must be chosen from {sorted(allowed[attribute])}")
            if "symmetric" in properties and "antisymmetric" in properties:
                raise ValueError(f"{attribute} cannot declare both symmetric and antisymmetric")

        # Extract properties with respect to matrice's names (A, X, F)
        matrix_properties = {
            names[attribute]: self.graph_components[attribute].copy()
            for attribute in names if attribute in self.graph_components
        }
        
        # Store current model configuration specified in input
        self.model_config = deepcopy({
            "node_dim": node_dim,
            "edge_dim": edge_dim,
            "hidden_dim": hidden_dim,
            "num_layers": num_layers,
            "mlp_kwargs": mlp_kwargs,
            "graph_components": self.graph_components,
        })

        # Initialize the model for the field approximation
        velocity_config = deepcopy(self.model_config)
        velocity_config.pop("graph_components")
        self.model = GraphVelocityField(**velocity_config, matrix_properties=matrix_properties).to(device=device, dtype=dtype)
        
        # Record the effective widths resolved by the velocity model (GraphVelocityField already handles cases when X or F are not included, returning None)
        self.model_config.update(node_dim=self.model.node_dim, edge_dim=self.model.edge_dim)

        # Optimizer selection
        if optimizer not in _OPTIMIZERS:
            raise ValueError(f"Unknown optimizer {optimizer!r}; choose from {tuple(_OPTIMIZERS)}")
        self.optimizer = _OPTIMIZERS[optimizer](self.model.parameters())

        self.history = [] # Store training metrics for each epoch
        self.training_config = {} # Store training settings for each epoch 
        self.epochs_trained = 0

    @property
    def matrix_properties(self) -> dict:
        """Internal (A, X, F) configuration derived from graph_components."""
        return self.model.matrix_properties

    @property
    def device(self) -> torch.device:
        """
        Current parameter device, inferred from the underlying model.
        """
        return next(self.model.parameters()).device

    @property
    def dtype(self) -> torch.dtype:
        """
        Current floating parameter dtype.
        """
        return next(self.model.parameters()).dtype

    def count_parameters(self, trainable_only: bool = False) -> int:
        """Count parameters in the velocity model and all its submodules.

        Parameters
        ----------
        trainable_only : bool, default = False
            Count only parameters with requires_grad=True when enabled.

        Returns
        -------
        int
            Number of scalar parameter values, including weights and biases.
            Shared parameters are counted once. Buffers and optimizer states
            are excluded.
        """
        return sum(
            parameter.numel()
            for parameter in self.model.parameters()
            if not trainable_only or parameter.requires_grad
        )

    def to(self, device: torch.device | str | None = None,
           dtype: torch.dtype | None = None) -> "GraphFlow":
        """
        Move model and optimizer state in place and return self.
        """
        device = self.device if device is None else torch.device(device)
        dtype = self.dtype if dtype is None else dtype
        if not isinstance(dtype, torch.dtype) or not dtype.is_floating_point:
            raise TypeError("dtype must be a floating-point torch.dtype")
        if device != self.device or dtype != self.dtype:
            # Rebind parameters and let PyTorch restore state on their new device/dtype.
            state = self.optimizer.state_dict()
            optimizer_class = type(self.optimizer)
            self.model.to(device=device, dtype=dtype)
            self.optimizer = _rebuild_optimizer(optimizer_class, self.model, state["param_groups"])
            self.optimizer.load_state_dict(state)
        return self

    def fit(self, source: dict, target, *, epochs: int, batch_size: int, **kwargs) -> list[dict[str, float | int]]:
        """Train with fresh noise sampled for every target batch.

        source contains a node-count range under "n" (start, end, step),
        sampling kwargs for graphon or spatial_graph under "sampling",
        and an optional "C" method string (adjacency by
        default) or dictionary with method and kwargs. Missing-edge sampling is
        configured in sampling; subsequent
        feature_extraction_kwargs apply to both source and target.
        Other training options are the same as transform(). Existing model and
        optimizer states are retained, and epoch metrics are appended to history.

        Example source configuration::

            {"n": {"start": 100, "end": 100, "step": 1},
             "sampling": {"structure": "random",
                          "node_states": "soft", "node_state_kwargs": {"K": 3},
                          "edge_states": "continuous", "edge_states_kwargs": {"d": 2},
                          "interpolation_method": "fill"},
             "C": "adjacency"}
        """
        if not isinstance(source, dict):
            raise TypeError("fit expects a source sampling dictionary; use transform for a source dataset")
        return self._train(source, target, epochs=epochs, batch_size=batch_size, **kwargs)

    def transform(self, source: list, target, *, epochs: int, batch_size: int, **kwargs) -> list[dict[str, float | int]]:
        """Train a transport between fixed source and target datasets.

        Source graphs are sampled with replacement; every target is visited once
        per epoch. This method trains the model, rather than generating samples.
        Options include optimizer_kwargs, hungarian_kwargs, alignment_kwargs,
        resolve_sizes_kwargs, feature_extraction_kwargs, batch_kwargs, time_kwargs,
        path_kwargs, loss_kwargs and grad_clip. Epoch metrics are returned and
        appended to history; model and optimizer states persist across calls.
        """
        if not isinstance(source, list):
            raise TypeError("transform expects a source dataset list; use fit for online sampling")
        return self._train(source, target, epochs=epochs, batch_size=batch_size, **kwargs)

    def _train(
        self, source, target, *, epochs: int, batch_size: int,
        optimizer_kwargs: dict | None = None,
        hungarian_kwargs: dict | None = None,
        alignment_kwargs: dict | None = None,
        resolve_sizes_kwargs: dict | None = None,
        feature_extraction_kwargs: dict | None = None,
        batch_kwargs: dict | None = None,
        time_kwargs: dict | None = None,
        path_kwargs: dict | None = None,
        loss_kwargs: dict | None = None,
        grad_clip: float | None = None,
    ) -> list[dict[str, float | int]]:
        """
        Shared training implementation for fit() and transform(). Model and
        optimizer states persist across calls; epoch metrics append to history.

        Parameters
        ----------
        source : list[Data] or dict
            Fixed dataset for transform(), or sampling configuration for fit().
        target : list[Data]
            Nonempty dataset of undirected unweighted PyG graphs.
            The following attributes are expected for each graph:
                - num_nodes -> number of nodes
                - edge_index -> edge list of shape [2, num_edges]
                - x -> node features [num_nodes, node_dim], only when declared
                - edge_attr -> edge features [num_edges, edge_dim], only when declared
                - C -> structural cost matrix of shape [num_nodes, num_nodes]
        epochs, batch_size : int
            Specified number of epochs and batch size.
            Each epoch visits all targets once and samples sources with replacement.
        optimizer_kwargs : dict or None, optional
            Options for the optimizer. See torch.optim.Optimizer for details.
        grad_clip : float or None, optional
            Maximum global gradient norm, applied once per batch after all
            subgroup backward passes. None disables clipping.
        hungarian_kwargs, alignment_kwargs, resolve_sizes_kwargs, feature_extraction_kwargs, batch_kwargs, time_kwargs, path_kwargs, loss_kwargs : dict or None
            Options for various components of the flow matching process. See graphtools._flow_matching.training.train_model() for details.

        Returns
        -------
        list[dict]
            Loss values for the current call only, with cumulative epoch numbering.
        """
        # Extract optimizer kwargs
        options = dict(optimizer_kwargs or {})
        reset = options.pop("reset", False) # Reset optimizer state
        if not isinstance(reset, bool):
            raise TypeError("optimizer_kwargs['reset'] must be a boolean")

        # Select allowed optimizer kwargs
        allowed = {"lr", "weight_decay"}
        if isinstance(self.optimizer, (torch.optim.Adam, torch.optim.AdamW,
                                       torch.optim.RMSprop, torch.optim.Adagrad)):
            allowed.add("eps")
        if isinstance(self.optimizer, torch.optim.Adagrad):
            allowed.add("lr_decay")
        if options.keys() - allowed:
            raise ValueError(f"Supported optimizer options are {sorted(allowed)} and reset")

        # Update learning rate options
        """
        optimizer.param_groups -> List of dictionaries that specify the optimize configuration on each group of parameters,
                                  thus we need to propagate changes with update() to each group.
        optimizer.defaults -> Dictionary that specifies the default optimization configuration for all parameter groups,
                              we need to propagate changes with update() to the defaults so that new parameter groups share
                              the same configuration.
        
        This means that in principle it is possible to specify different settings for different parameter groups.
        """
        for group in self.optimizer.param_groups:
            group.update(options)
        self.optimizer.defaults.update(options)
        if reset: # Build a new optimizer on the same model parameters and with same settings
            self.optimizer = _rebuild_optimizer(
                type(self.optimizer), self.model, self.optimizer.param_groups,
            )

        # Reorder all kwargs
        kwargs = dict(
            hungarian_kwargs=hungarian_kwargs, alignment_kwargs=alignment_kwargs,
            resolve_sizes_kwargs=resolve_sizes_kwargs,
            feature_extraction_kwargs=feature_extraction_kwargs,
            batch_kwargs=batch_kwargs, time_kwargs=time_kwargs,
            path_kwargs=path_kwargs, loss_kwargs=loss_kwargs,
            grad_clip=grad_clip,
        )
        recorded_kwargs = dict(kwargs) # Kwargs applicable to every batch

        recorded_kwargs["batch_kwargs"] = {
            key: value for key, value in (batch_kwargs or {}).items() if key != "generator"
        } # Kwargs related to batch sampling

        # Training configuration to be stored in the checkpoint (is not the parameter passed to train_model())
        config = deepcopy({
            "epochs": epochs, "batch_size": batch_size,
            "online": isinstance(source, dict),
            "source_config": source if isinstance(source, dict) else None,
            "device": str(self.device), "dtype": self.dtype,
            "optimizer": type(self.optimizer).__name__,
            "optimizer_reset": reset,
            "optimizer_groups": [
                {key: value for key, value in group.items() if key != "params"}
                for group in self.optimizer.param_groups
            ],
            **recorded_kwargs,
        })

        # Model training with specified kwargs
        records = train_model(
            source, target, self.model, self.optimizer,
            epochs=epochs, batch_size=batch_size, device=self.device,
            graph_components=self.graph_components, **kwargs,
        ) # Records contains metrics for each epoch, starting from the last one trained (0 in the first call, self.epochs_trained in subsequent calls)

        records = [{**record, "epoch": self.epochs_trained + record["epoch"]} for record in records] # Rename the epochs count in the correct way

        # Update configuration parameters and training history
        self.history.extend(deepcopy(records))
        self.epochs_trained += len(records)
        self.training_config = config
        return records

    def estimate_storage(
        self, source, target, *, batch_size: int,
        feature_extraction_kwargs: dict | None = None,
        safety_factors: dict[str, float] | None = None,
        loss_kwargs: dict | None = None,
        alignment_kwargs: dict | None = None,
        coupling_storage_kwargs: dict | None = None,
        source_size_percentile: float = 100.0,
    ) -> dict:
        """
        Estimate RAM and GPU storage for training the current model.
        See graphtools._flow_matching.efficiency.estimate_ram_storage and estimate_gpu_storage for details.

        Parameters
        ----------
        source, target : sequence of Data
            Training datasets, including structural cost matrices C.
        batch_size : int
            Maximum number of graph pairs per training minibatch.
        feature_extraction_kwargs, safety_factors, loss_kwargs : dict or None
            Feature extraction settings, component safety multipliers and loss
            settings accepted by the storage estimators.
        alignment_kwargs, coupling_storage_kwargs : dict or None
            Alignment settings and coupling estimation options.
        source_size_percentile : float, default = 100
            Source-size percentile used to construct the estimated batch.

        Returns
        -------
        dict
            Reports under "ram" and "gpu", each containing persistent_memory,
            temporary_memory and peak_memory in bytes.
        """
        kwargs = dict(
            device=self.device,
            feature_extraction_kwargs=feature_extraction_kwargs,
            safety_factors=safety_factors,
            loss_kwargs=loss_kwargs,
            alignment_kwargs=alignment_kwargs,
            coupling_storage_kwargs=coupling_storage_kwargs,
            source_size_percentile=source_size_percentile,
        )
        # Keep the two device-specific reports separate.
        return {
            "ram": estimate_ram_storage(
                source, target, self.model, self.optimizer, batch_size, **kwargs,
            ),
            "gpu": estimate_gpu_storage(
                source, target, self.model, self.optimizer, batch_size, **kwargs,
            ),
        }

    def save(self, path: str | Path) -> None:
        """
        Save architecture, weights, optimizer state and training metadata.

        All checkpoint tensors are copied to CPU; the live model is unchanged.

        Parameters
        ----------
        path : str or Path
            File path to save the checkpoint. The file extension is recommended to be ".pt" or ".pth".
        """
        checkpoint = {
            "model_config": deepcopy(self.model_config),
            "model_state_dict": {
                name: value.detach().cpu() for name, value in self.model.state_dict().items()
            }, # Save model weights on CPU
            "dtype": self.dtype,
            "optimizer_config": {"name": next(
                name for name, cls in _OPTIMIZERS.items() if type(self.optimizer) is cls
            )},
            "optimizer_state_dict": self.optimizer.state_dict(),
            "history": deepcopy(self.history),
            "training_config": deepcopy(self.training_config),
            "epochs_trained": self.epochs_trained,
        }
        torch.save(_cpu_copy(checkpoint), path)

    @classmethod
    def load(cls, path: str | Path, device: torch.device | str = "cpu",
             dtype: torch.dtype | None = None) -> "GraphFlow":
        """
        Reconstruct GraphFlow from a checkpoint on the requested device.

        Parameters
        ----------
        path : str or Path
            File path to the checkpoint.
        device : torch.device or str, optional
            The device to load the model on. Default is "cpu".
        dtype : torch.dtype or None, optional
            The dtype to convert the restored weights to. Default is None.
            If None, the dtype stored in the checkpoint is used.
        """
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        optimizer_config = checkpoint["optimizer_config"]
        model_config = deepcopy(checkpoint["model_config"])
        flow = cls(**model_config, device=device,
                   optimizer=optimizer_config["name"],
                   dtype=checkpoint["dtype"] if dtype is None else dtype)
        flow.model.load_state_dict(checkpoint["model_state_dict"])
        state = checkpoint["optimizer_state_dict"]
        flow.optimizer = _rebuild_optimizer(type(flow.optimizer), flow.model, state["param_groups"])
        flow.optimizer.load_state_dict(state)

        flow.history = checkpoint["history"]
        flow.training_config = checkpoint["training_config"]
        flow.epochs_trained = checkpoint["epochs_trained"]
        return flow
