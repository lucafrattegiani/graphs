"""Utility functions for training and checkpointing in graph flow matching models."""

# Copy functions for nested structures
from copy import deepcopy
import torch

from ..validity import _validate_size

def _cpu_copy(value):
    """
    Copy nested checkpoint tensors to CPU.

    Parameters
    ----------
    value : Any
        The value to be copied. Can be a torch.Tensor, dict, list, tuple, or any other type.

    Returns
    -------
    Any
        A copy of the input value, with all torch.Tensor instances detached and moved to CPU.
    """
    if isinstance(value, torch.Tensor): # When found a torch tensor, detach -> moe to CPU -> copy
        return value.detach().cpu().clone()
    
    # Recursive call for nested structures (dict, list, tuple)
    if isinstance(value, dict):
        return {key: _cpu_copy(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_cpu_copy(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_cpu_copy(item) for item in value)

    # Residual case (unsupported types) still returns a deepcopy of the value
    return deepcopy(value)


def _rebuild_optimizer(optimizer_class, model, groups):
    """
    Recreate an optimizer object of a specific class given a certain model parameters and configuration.

    Parameters
    ----------
    optimizer_class : type
        The class of the optimizer to be rebuilt (e.g., torch.optim.Adam).
    model : torch.nn.Module
        The model whose parameters will be optimized.
    groups : list of dict
        A list of parameter groups, where each group is a dictionary containing the parameters and their associated hyperparameters.

    Returns
    -------
    torch.optim.Optimizer
        A new optimizer instance of the specified class, initialized with the model's parameters and the provided configuration.
    """
    parameters = list(model.parameters()) # Acess model parameters
    rebuilt_groups = [] # Rebuld the parameter groups with the specific configurations
    offset = 0
    for group in groups: # Loop over the specified parameter groups
        count = len(group["params"]) # Number of parameters in the current group
        options = {key: deepcopy(value) for key, value in group.items() if key != "params"} # Extract hyperparameters for the current group
        rebuilt_groups.append({**options, "params": parameters[offset:offset + count]}) # Create a new group associated to the correct parameters
        offset += count
    if offset != len(parameters):
        raise ValueError("Optimizer groups do not match the model parameter count")
    optimizer = optimizer_class(rebuilt_groups)

    # Align optimizer defaults with the group settings
    for key in optimizer.defaults:
        if key in rebuilt_groups[0]:
            optimizer.defaults[key] = deepcopy(rebuilt_groups[0][key])
    return optimizer


def sample_batches(source_size: int | None, target_size: int, batch_size: int,
                   shuffle: bool = True, generator: torch.Generator | None = None):
    """
    Sample batches of indices for training from a source and a target dataset. The output extracts all batches needed to 
    cover the entire target dataset, thus all batches required for one epoch. 
    Source indices are sampled with replacement, while target indices not.

    Parameters
    ----------
    source_size : int or None
        Source dataset size. None yields no source indices, for online sampling.
    target_size : int
        Target dataset size.
    batch_size : int
        Number of target indices to include in each minibatch.
    shuffle : bool, optional
        Whether to shuffle the target indices before batching. Default is True.
    generator : torch.Generator or None, optional
        Optional CPU generator for reproducible sampling. Default is None.
    
    Returns
    -------
    generator
        Yields (source_indices, target_indices); source_indices is None in online mode.
    """
    # Sanity checks on the input sizes
    if source_size is not None:
        _validate_size(source_size, "source_size")
    for name, value in (("target_size", target_size), ("batch_size", batch_size)):
        _validate_size(value, name)
    
    # Sample target indices as a random permutation (or sequential sequence) of the total set of indices withoud replacement
    indices = (torch.randperm(target_size, generator=generator) if shuffle
               else torch.arange(target_size))
    
    # Split the set of all indices in batches of a specified size with indices.split(batch_size)
    for target_indices in indices.split(batch_size):

        # Sample source indices with replacement for each target batch
        source_indices = (None if source_size is None else
                          torch.randint(source_size, (target_indices.numel(),), generator=generator))

        # yield instruction transforms the function into a generator, so we can avoid storring all batches from the beginning but at every epoch iteration the function returns the corresponding batch of indices using next()
        yield source_indices, target_indices

