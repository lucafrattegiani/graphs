import pytest
import torch

from graphtools.sampling.states import soft_state, sample_states


def test_dirichlet_default_distribution():
    torch.manual_seed(12)
    x = soft_state(40000, 3)
    assert x.shape == (40000, 3)
    assert (x > 0).all()
    torch.testing.assert_close(x.sum(-1), torch.ones(40000))
    torch.testing.assert_close(x.mean(0), torch.full((3,), 1 / 3), atol=.005, rtol=0)
    torch.testing.assert_close(x.var(0), torch.full((3,), 1 / 18), atol=.002, rtol=0)


def test_dirichlet_concentration():
    torch.manual_seed(13)
    x = sample_states(40000, "soft", K=3, concentration=[2., 3., 5.])
    torch.testing.assert_close(x.mean(0), torch.tensor([.2, .3, .5]), atol=.005, rtol=0)
    torch.testing.assert_close(soft_state(4, 1), torch.ones(4, 1))


@pytest.mark.parametrize("concentration", [1., [1., 2.], [[1., 2., 3.]], [0., 1., 1.],
                                            [-1., 1., 1.], [float('nan'), 1., 1.]])
def test_invalid_concentration(concentration):
    with pytest.raises(ValueError):
        soft_state(3, 3, concentration=concentration)


@pytest.mark.parametrize("mean,variance", [(None, None), (2., None), (None, 4.),
                                           (torch.tensor([1., 2., 3.]), torch.tensor(4.))])
def test_gaussian_parameters(mean, variance):
    torch.manual_seed(14)
    expected = torch.randn(10, 3)
    if variance is not None:
        expected *= torch.as_tensor(variance).sqrt()
    if mean is not None:
        expected += torch.as_tensor(mean)
    torch.manual_seed(14)
    actual = sample_states(10, "continuous", d=3, mean=mean, variance=variance)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def test_correlated_gaussian_moments():
    torch.manual_seed(21)
    covariance = torch.tensor([[2., -.8], [-.8, 1.]])
    mean = torch.tensor([1., -2.])
    samples = sample_states(60000, "continuous", d=2, mean=mean, variance=covariance)
    assert samples.shape == (60000, 2)
    torch.testing.assert_close(samples.mean(0), mean, atol=.02, rtol=0)
    torch.testing.assert_close(torch.cov(samples.T), covariance, atol=.03, rtol=0)


def test_identity_covariance_matches_default():
    torch.manual_seed(22)
    expected = sample_states(7, "continuous", d=3)
    torch.manual_seed(22)
    actual = sample_states(7, "continuous", d=3, variance=torch.eye(3))
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@pytest.mark.parametrize("covariance", [[[1., 0., 0.]], [[1., .5], [0., 1.]],
                                       [[float('nan'), 0.], [0., 1.]]])
def test_malformed_covariance(covariance):
    with pytest.raises(ValueError, match="covariance_matrix|variance tensor"):
        sample_states(5, "continuous", d=2, variance=torch.tensor(covariance))


def test_non_positive_definite_covariance():
    with pytest.raises(ValueError, match="covariance_matrix"):
        sample_states(5, "continuous", d=2, variance=torch.tensor([[1., 2.], [2., 1.]]))


def test_covariance_in_graph_sampling():
    from graphtools.graphon import sample_graph
    from graphtools.metrics import edge_feature_tensor
    graph = sample_graph(5, structure_kwargs={"p": .5}, edge_states="continuous",
                         edge_states_kwargs={"d": 2, "mean": torch.zeros(2),
                                             "variance": torch.tensor([[1., .7], [.7, 2.]])},
                         interpolation_method="fill")
    result = edge_feature_tensor(graph)
    assert result.shape == (5, 5, 2)
    assert torch.equal(result, result.transpose(0, 1))


@pytest.mark.parametrize("parameter", ["mean", "variance"])
@pytest.mark.parametrize("value", [[1., 2.], [[1., 0.], [0., 1.]], (1., 2.)])
def test_gaussian_rejects_sequences(parameter, value):
    with pytest.raises(TypeError, match=parameter):
        sample_states(3, "continuous", d=2, **{parameter: value})


@pytest.mark.parametrize("parameter,value", [("mean", torch.ones(1, 2)),
                                            ("variance", torch.ones(3)),
                                            ("variance", torch.ones(2))])
def test_gaussian_tensor_dimensions(parameter, value):
    with pytest.raises(ValueError, match=parameter):
        sample_states(3, "continuous", d=2, **{parameter: value})


@pytest.mark.parametrize("mean", [2., torch.tensor(2.), torch.tensor([2., -1.])])
def test_multivariate_mean_is_applied_once(mean):
    torch.manual_seed(25)
    baseline = sample_states(8, "continuous", d=2, variance=torch.eye(2))
    torch.manual_seed(25)
    actual = sample_states(8, "continuous", d=2, mean=mean, variance=torch.eye(2))
    torch.testing.assert_close(actual, baseline + torch.as_tensor(mean))
