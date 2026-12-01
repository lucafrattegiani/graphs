"""Differentiable structural projections for predicted graph velocities."""

import torch


def symmetrize(value: torch.Tensor, dim1: int = -2, dim2: int = -1) -> torch.Tensor:
    """
    Project a matrix or tensor onto symmetry along two selected axes.

    Parameters
    ----------
    value : torch.Tensor
        Input with equal sizes along dim1 and dim2. Other axes are preserved.
    dim1, dim2 : int
        Axes to exchange; default to the last two axes of a matrix/batched matrix.

    Returns
    -------
    torch.Tensor
        (value + transpose(value)) / 2, preserving dtype, device and autograd.
    """
    if value.shape[dim1] != value.shape[dim2]:
        raise ValueError("Symmetrization requires equal sizes along the selected axes")
    return (value + value.transpose(dim1, dim2)) * 0.5


def antisymmetrize(value: torch.Tensor, dim1: int = -2, dim2: int = -1) -> torch.Tensor:
    """
    Project a matrix or tensor onto antisymmetry along two selected axes.

    Parameters
    ----------
    value : torch.Tensor
        Input with equal sizes along dim1 and dim2. Other axes are preserved.
    dim1, dim2 : int
        Axes to exchange; default to the last two axes of a matrix/batched matrix.

    Returns
    -------
    torch.Tensor
        (value - transpose(value)) / 2. Diagonal entries along the selected axes
        are zero. The operation preserves dtype, device and autograd.
    """
    if value.shape[dim1] != value.shape[dim2]:
        raise ValueError("Antisymmetrization requires equal sizes along the selected axes")
    return (value - value.transpose(dim1, dim2)) * 0.5


def zero_sum(value: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """
    Project each vector onto the zero-sum subspace by subtracting its mean.

    Parameters
    ----------
    value : torch.Tensor
        Floating-point vector, matrix or tensor, with or without a batch axis.
    dim : int, default = -1
        Axis whose entries must sum to zero. The default processes each node
        or edge feature vector independently, without mixing graphs or pairs.

    Returns
    -------
    torch.Tensor
        value - mean(value), with the original shape, dtype, device and autograd
        connections. Sums are zero up to floating-point rounding.
    """
    return value - value.mean(dim=dim, keepdim=True)


def process_output(output: dict[str, torch.Tensor], outputprocessing: dict | None = None) -> dict:
    """
    Apply configured projections to graph velocity components.

    Parameters
    ----------
    output : dict
        Torch tensors to be processed, with or without a batch axis.
    outputprocessing : dict or None
        Component names mapped to an outprocessing method:
            - "symmetric": symmetrize along the last two axes.
            - "antisymmetric": antisymmetrize along the last two axes.
            - "zero_sum": subtract the mean along the last axis of each vector.
            - None: no processing.

    Returns
    -------
    dict
        Processed Torch tensors according to the specified processing methods.
    """
    # Available processing methods
    methods = {"symmetric": symmetrize, "antisymmetric": antisymmetrize, "zero_sum": zero_sum}
    # Default simmetrization of adjacency matrix
    if outputprocessing is None:
        outputprocessing = {"A": ["symmetric"]}

    # Apply processing
    processed = dict(output)
    for component, operations in outputprocessing.items():

        # Check coerency between output and processing components
        if component not in output:
            raise ValueError(f"Unknown output component {component!r}")
        if operations is None: # Avoid processing for this component if no operation is specified
            continue

        # Identify selected processing methods for the current component and apply them sequentially
        operations = [operations] if isinstance(operations, str) else operations

        # Adjacency: node coordinates are in the last two axes
        # Feature tensor: edge coordinates are in the third and second last axes
        dim1, dim2 = (-3, -2) if component == "F" else (-2, -1)

        for method in operations:
            if method not in methods:
                raise ValueError(f"Unknown output processing method {method!r}; choose from {tuple(methods)}")
            if method == "zero_sum":
                processed[component] = methods[method](processed[component])
            else:
                processed[component] = methods[method](processed[component], dim1=dim1, dim2=dim2) # Apply the selected processing method to the current component
    return processed
