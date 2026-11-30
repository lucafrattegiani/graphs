#Mathematics and ML
import torch
import torch.nn.functional as F

#Utilities
from ..validity import _validate_size, _class_probabilities


def hard_state(n: int, K: int, device: torch.device | str = "cpu", one_hot: bool = True,
               p: list[float] | torch.Tensor = []) -> torch.Tensor:
    """
    Sample n independent discrete hard features among K possible classes with specified probabilities.

    Parameters
    ----------
    n : int
        Number of independent samples to generate.
    K : int
        Number of possible classes.
    device : torch.device | str, default = "cpu"
        Device on which to generate the states.
    one_hot : bool, default = True
        If True, return a one-hot representation of the sampled classes.
    p : list[float] | torch.Tensor, default = []
        Probabilities of the ``K`` classes. If empty, all classes are sampled
        with equal probability.

    Returns
    -------
    torch.Tensor
        One-hot states with shape ``[n, K]`` and floating-point dtype when
        ``one_hot`` is True; otherwise, class indices with shape ``[n, 1]``.
    """
    _validate_size(n, "n")
    _validate_size(K, "K")
    if not isinstance(one_hot, bool):
        raise TypeError("one_hot must be a boolean")

    probabilities = _class_probabilities(K, p, device)
    x = torch.multinomial(probabilities, num_samples = n, replacement = True).unsqueeze(1)
    if one_hot:# Eventually one-hot-encode features
        x = F.one_hot(x.squeeze(1), num_classes = K).to(torch.float)

    return x


def soft_state(n: int, K: int, device: torch.device | str = "cpu",
               concentration: list[float] | torch.Tensor | None = None) -> torch.Tensor:
    """
    Sample n independent feature vectors from a Dirichlet distribution.

    Parameters
    ----------
    n : int
        Number of independent samples to generate.
    K : int
        Number of possible classes.
    device : torch.device | str, default = "cpu"
        Device on which to generate the states.
    concentration : list[float] | torch.Tensor | None, default = None
        Vector of K finite, strictly positive concentration parameters.
        None gives a uniform distribution on the simplex.

    Returns
    -------
    torch.Tensor
        Soft states with shape [n, K] whose rows sum to one.
    """
    _validate_size(n, "n")
    _validate_size(K, "K")
    if concentration is None:
        concentration = torch.ones(K, device=device)
    else:
        concentration = torch.as_tensor(concentration, dtype=torch.float, device=device)
    if concentration.ndim != 1 or concentration.numel() != K:
        raise ValueError("concentration must be a vector of length K")
    if not torch.isfinite(concentration).all() or (concentration <= 0).any():
        raise ValueError("concentration must contain finite, strictly positive values")

    return torch.distributions.Dirichlet(concentration).sample((n,))


def continuous_state(n: int, d: int, device: torch.device | str = "cpu",
                     mean: int | float | torch.Tensor | None = None,
                     variance: int | float | torch.Tensor | None = None) -> torch.Tensor:
    """
    Sample n independent Gaussian feature vectors, optionally correlated.

    Parameters
    ----------
    n : int
        Number of independent samples to generate.
    d : int
        Number of features per sample.
    device : torch.device | str, default = "cpu"
        Device on which to generate the states.
    mean : int | float | torch.Tensor | None, default = None
        Finite scalar or vector of length d. None defaults to zero.
    variance : int | float | torch.Tensor | None, default = None
        Scalar variance (number or zero-dimensional tensor), or a Torch
        covariance matrix of shape [d, d]. A scalar gives independent
        components with the same variance and may be zero. Matrices must be finite, symmetric
        and positive definite; off-diagonal entries encode covariances.
        None defaults to unit variances. This is not standard deviation.

    Returns
    -------
    torch.Tensor
        Continuous states with shape [n, d]. When both parameters are None,
        sampling is exactly torch.randn(n, d).
    """
    _validate_size(n, "n")
    _validate_size(d, "d")

    for name, value in (("mean", mean), ("variance", variance)):
        if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float, torch.Tensor))):
            raise TypeError(f"{name} must be a number, a torch.Tensor, or None")
        if isinstance(value, torch.Tensor):
            allowed_shapes = ((), (d,)) if name == "mean" else ((), (d, d))
            if tuple(value.shape) not in allowed_shapes:
                raise ValueError(f"{name} tensor must have one of these shapes: {allowed_shapes}")

    mean = None if mean is None else torch.as_tensor(mean, dtype=torch.float, device=device)
    variance = None if variance is None else torch.as_tensor(variance, dtype=torch.float, device=device)
    if variance is not None and variance.ndim == 2:
        location = variance.new_zeros(d) if mean is None else mean.expand(d)
        distribution = torch.distributions.MultivariateNormal(
            loc=location, covariance_matrix=variance, validate_args=True,
        )
        return distribution.sample((n,))

    x = torch.randn(n, d, device=device)
    if variance is not None:
        x = x * variance.sqrt()
    if mean is not None:
        x = x + mean
    return x


def sample_states(n: int, state_type: str, device: torch.device | str = "cpu",
                  **kwargs) -> torch.Tensor:
    """
    Sample independent feature vectors using the selected state generator.

    Parameters
    ----------
    n : int
        Number of independent samples to generate.
    state_type : str
        State generator to use. It can be ``"hard"``, ``"soft"``, or
        ``"continuous"``.
    device : torch.device | str, default = "cpu"
        Device on which to generate the states.
    **kwargs
        Additional arguments accepted by the selected state generator. For
        example, ``K``, ``one_hot``, and ``p`` for hard states; ``K`` and
        ``concentration`` for soft states; ``d``, ``mean``, and ``variance``
        for continuous states.

    Returns
    -------
    torch.Tensor
        Tensor of shape [n, n_features] containing the sampled states.

    Raises
    ------
    ValueError
        If ``state_type`` is unsupported.
    TypeError
        If a required argument is missing or a keyword argument is not
        accepted by the selected state generator.

    Examples
    --------
    ``sample_states(100, "hard", K = 3, one_hot = True)``

    ``sample_states(100, "continuous", d = 8)``
    """
    state_generators = {
        "hard": hard_state,
        "soft": soft_state,
        "continuous": continuous_state,
    }
    if state_type not in state_generators:
        supported_types = ", ".join(state_generators)
        raise ValueError(
            f"Unsupported state_type {state_type!r}. "
            f"Choose one of: {supported_types}."
        )

    return state_generators[state_type](
        n = n,
        device = device,
        **kwargs,
    )
