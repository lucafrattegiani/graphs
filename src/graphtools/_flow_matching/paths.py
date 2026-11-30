"""Conditional probability paths between tensor endpoints."""

import torch

from ..validity import _validate_endpoints, _validate_size
from ..utils.preprocessing import broadcast_time

#--------------------------------------------------
#TIME SAMPLER
#--------------------------------------------------

def sample_time(n: int, device: torch.device | str = "cpu",
                dtype: torch.dtype = torch.float32, method: str = "beta",
                method_kwargs: dict | None = None) -> torch.Tensor:
    """Sample n time coordinates as a tensor of shape [n].

    Parameters
    ----------
    n : int
        The number of time coordinates to sample.
    device : torch.device or str, optional
        The device on which to create the tensor. Default is "cpu".
    dtype : torch.dtype, optional
        The data type of the tensor. Default is torch.float32.
    method : str, optional
        The method to sample time coordinates. Currently, only "beta" is supported.
    method_kwargs : dict or None, optional
        Additional keyword arguments for the sampling method.
    
    Returns
    -------
    torch.Tensor
        A tensor of shape [n] containing the sampled time coordinates.
    """
    _validate_size(n, "n")
    if not isinstance(dtype, torch.dtype) or not dtype.is_floating_point:
        raise TypeError("dtype must be a floating-point torch.dtype")
    if method_kwargs is None:
        method_kwargs = {}
    if not isinstance(method_kwargs, dict):
        raise TypeError("method_kwargs must be a dictionary or None")
    if method == "beta":
        if method_kwargs.keys() - {"alpha", "beta"}:
            raise ValueError("beta method_kwargs accepts only alpha and beta")
        alpha = torch.as_tensor(method_kwargs.get("alpha", 1.), device=device, dtype=dtype)
        beta = torch.as_tensor(method_kwargs.get("beta", 1.), device=device, dtype=dtype)
        for parameter in (alpha, beta):
            if parameter.ndim != 0 or not torch.isfinite(parameter) or parameter <= 0:
                raise ValueError("alpha and beta must be finite positive scalars")
        return torch.distributions.Beta(alpha, beta).sample((n,))
    raise ValueError(f"Unsupported time sampling method {method!r}. Choose beta")


#--------------------------------------------------
#TRAJECTORIES
#--------------------------------------------------

def linear_path(source: torch.Tensor, target: torch.Tensor,
                t: float | torch.Tensor) -> torch.Tensor:
    """
    Computes linear interpolation between source and target point:

    X(t) = (1-t) * source + t * target
    
    Parameters
    ----------
    source : torch.Tensor
        The starting point of the path.
    target : torch.Tensor
        The ending point of the path.
    t : float or torch.Tensor
        The interpolation parameter, where 0 <= t <= 1. Can be a scalar or
        a tensor of shape [B] for batch processing.
    
    Returns
    -------
    torch.Tensor
        The interpolated point at time t, with the same shape as source and target.
    """
    _validate_endpoints(source, target)
    velocity = target - source
    return source + broadcast_time(t, velocity) * velocity


def probability_path(source: torch.Tensor, target: torch.Tensor,
                     t: float | torch.Tensor, method: str = "linear") -> torch.Tensor:
    """
    Computes the selected conditional probability path between source and target points.

    Parameters
    ----------
    source : torch.Tensor
        The starting point of the path.
    target : torch.Tensor
        The ending point of the path.
    t : float or torch.Tensor
        The interpolation parameter, where 0 <= t <= 1. Can be a scalar or
        a tensor of shape [B] for batch processing.
    method : str, optional
        The method to compute the probability path. Currently, only "linear" is supported.

    Returns
    -------
    torch.Tensor
        The interpolated point at time t, with the same shape as source and target.
    """
    paths = {"linear": linear_path}
    if method not in paths:
        raise ValueError(f"Unsupported probability path {method!r}. Choose one of: {', '.join(paths)}")
    return paths[method](source=source, target=target, t=t)

#--------------------------------------------------
#VECTOR FIELDS
#--------------------------------------------------

def linear_field(source: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """
    Computes the linear vector field between source and target points:

    X(t) = (1-t) * source + t * target -> Linear path
    v(t) = dX/dt = target - source -> Linear velocity field

    Parameters
    ----------
    source : torch.Tensor
        The starting point of the path.
    target : torch.Tensor
        The ending point of the path.

    Returns
    -------
    torch.Tensor
        The velocity field at any time t, with the same shape as source and target.
    """
    _validate_endpoints(source, target)
    velocity = target - source
    return velocity


def vector_field(source: torch.Tensor, target: torch.Tensor,
                 t: float | torch.Tensor, method: str = "linear") -> torch.Tensor:
    """
    Computes the selected vector field between source and target points.

    Parameters
    ----------
    source : torch.Tensor
        The starting point of the path.
    target : torch.Tensor
        The ending point of the path.
    t : float or torch.Tensor
        The interpolation parameter, where 0 <= t <= 1. Can be a scalar or
        a tensor of shape [B] for batch processing.
    method : str, optional
        The method to compute the vector field. Currently, only "linear" is supported.

    Returns
    -------
    torch.Tensor
        The velocity field at time t, with the same shape as source and target.
    """
    fields = {"linear": linear_field}
    if method not in fields:
        raise ValueError(f"Unsupported vector field {method!r}. Choose one of: {', '.join(fields)}")
    return fields[method](source=source, target=target)
