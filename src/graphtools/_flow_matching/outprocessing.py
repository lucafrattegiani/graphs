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


def zero_diagonal(value: torch.Tensor, dim1: int = -2, dim2: int = -1) -> torch.Tensor:
    """
    Set diagonal entries along two axes to zero.

    Parameters
    ----------
    value : torch.Tensor
        Matrix or tensor, with or without a batch axis.
    dim1, dim2 : int
        Axes defining the diagonal.

    Returns
    -------
    torch.Tensor
        Same shape, dtype and device as value, with zero diagonal, off-diagonal entries are unchanged.
    """
    result = value.clone()
    # Modify only the copy; diagonal() is a view across the selected axes.
    result.diagonal(dim1=dim1, dim2=dim2).zero_()
    return result


def process_velocity(velocity: dict[str, torch.Tensor], matrix_properties: dict) -> dict:
    """
    Constrain predicted velocities according to declared matrix properties.

    Parameters
    ----------
    velocity : dict
        Velocities A [..., N, N], X [..., N, K], F [..., N, N, d].
        Single graphs and batches use the same node/feature axes.
    matrix_properties : dict
        Input graph's components properties as strings, lists or None:
            - "symmetric" -> Implies symmetric velocity matrices.
            - "antisymmetric" -> Implies antisymmetric velocity matrices.
            - "soft" -> Implies zero-sum on row vectors of velocity matrices.
    Returns
    -------
    dict
        New mapping of processed velocities, to satisfy original matrix properties.
    """
    methods = {"symmetric": symmetrize, "antisymmetric": antisymmetrize}
    processed = dict(velocity)
    for component, properties in matrix_properties.items():
        if properties is None:
            continue
        properties = [properties] if isinstance(properties, str) else properties
        for property_name in properties:
            if property_name == "no_self_loops":
                continue  # Retained for future generation; not a velocity constraint.
            if property_name == "soft":
                processed[component] = zero_sum(processed[component])
            else:
                # F has a final feature axis; transpose only the node coordinates.
                dim1, dim2 = (-3, -2) if component == "F" else (-2, -1)
                processed[component] = methods[property_name](processed[component], dim1, dim2)
    return processed
