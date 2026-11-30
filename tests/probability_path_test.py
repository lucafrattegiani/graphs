import pytest
import torch

from graphtools._flow_matching.paths import linear_path, probability_path, linear_field, vector_field, sample_time


@pytest.mark.parametrize('device', ['cpu'] + (['cuda'] if torch.cuda.is_available() else []))
@pytest.mark.parametrize('shape', [(3, 4, 4), (3, 4, 2), (3, 4, 4, 2)])
def test_batched_times_and_derivative(shape, device):
    start = torch.randn(shape, device=device, dtype=torch.float64, requires_grad=True)
    end = torch.randn_like(start)
    t = torch.tensor([0., .3, 1.], device=device, dtype=torch.float64, requires_grad=True)
    result = probability_path(source=start, target=end, t=t)
    expected = torch.stack([linear_path(start[i], end[i], t[i]) for i in range(3)])
    torch.testing.assert_close(result, expected)
    torch.testing.assert_close(result[0], start[0])
    torch.testing.assert_close(result[-1], end[-1])
    derivative = torch.autograd.grad(result.sum(), t, retain_graph=True)[0]
    velocity = vector_field(source=start, target=end, t=t)
    torch.testing.assert_close(derivative, velocity.flatten(1).sum(1))
    result.sum().backward()
    torch.testing.assert_close(start.grad, (1 - t.detach()).reshape(3, *([1] * (len(shape)-1))).expand(shape))
    assert result.device == start.device
    assert result.dtype == start.dtype


def test_invalid_shapes():
    for function in (linear_path, linear_field):
        with pytest.raises(ValueError, match='shapes'):
            kwargs = {"t": .5} if function is linear_path else {}
            function(torch.zeros(2, 2), torch.ones(2, 1), **kwargs)
    with pytest.raises(ValueError, match='t must'):
        linear_path(torch.zeros(3, 2), torch.ones(3, 2), torch.ones(2))


@pytest.mark.parametrize('function', [probability_path, vector_field])
def test_unknown_method(function):
    with pytest.raises(ValueError, match='Unsupported'):
        function(torch.zeros(2), torch.ones(2), .5, method='unknown')


@pytest.mark.parametrize('device', ['cpu'] + (['cuda'] if torch.cuda.is_available() else []))
@pytest.mark.parametrize('dtype', [torch.float32, torch.float64])
@pytest.mark.parametrize('method,kwargs,mean', [('beta', None, .5), ('beta', {'alpha': 2., 'beta': 5.}, 2/7)])
def test_time_distribution(device, dtype, method, kwargs, mean):
    torch.manual_seed(42)
    times = sample_time(20000, device=device, dtype=dtype, method=method, method_kwargs=kwargs)
    assert times.shape == (20000,)
    assert times.device.type == device
    assert times.dtype == dtype
    assert ((times >= 0) & (times <= 1)).all()
    assert abs(times.mean().item() - mean) < .01


@pytest.mark.parametrize('kwargs', [{'alpha': 0}, {'beta': -1}, {'alpha': float('nan')}, {'beta': [1., 2.]}, {'unknown': 1}])
def test_invalid_beta_parameters(kwargs):
    with pytest.raises(ValueError):
        sample_time(3, method='beta', method_kwargs=kwargs)


def test_default_time_sampling_is_uniform_beta():
    torch.manual_seed(42)
    actual = sample_time(10)
    torch.manual_seed(42)
    expected = sample_time(10, method="beta", method_kwargs={"alpha": 1., "beta": 1.})
    torch.testing.assert_close(actual, expected)
    with pytest.raises(ValueError, match="Unsupported"):
        sample_time(10, method="uniform")
