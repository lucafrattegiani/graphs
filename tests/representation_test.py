import pytest
import torch
from torch_geometric.data import Batch, Data

from graphtools._opt.representation import extract_features
from graphtools.graphon import sample_graph


def example(n=3):
    return sample_graph(n, structure_kwargs={"p": .5}, node_states="soft",
                        node_state_kwargs={"K": 3}, edge_states="continuous",
                        edge_states_kwargs={"d": 2}, interpolation_method="fill")


def test_values_and_independence():
    x = torch.tensor([[1., 0.], [0., 1.], [.5, .5]], dtype=torch.float64, requires_grad=True)
    g = Data(num_nodes=3, x=x, edge_index=torch.tensor([[2, 0], [0, 2]]),
             edge_attr=torch.tensor([[3., 4.], [-3., -4.]]),
             missing_edge_index=torch.tensor([[0, 1, 0, 1, 2, 1, 2], [1, 2, 0, 1, 2, 0, 1]]),
             missing_edge_attr=torch.tensor([[1., 2.], [5., 6.], [0., 0.], [0., 0.], [0., 0.], [7., 8.], [9., 10.]]))
    before = g.clone()
    result = extract_features(g)
    assert isinstance(result, Data)
    assert set(result.keys()) == {"num_nodes", "A", "x", "F"}
    torch.testing.assert_close(result.A, torch.tensor([[0., 0., 1.], [0., 0., 0.], [1., 0., 0.]], dtype=torch.float64))
    torch.testing.assert_close(result.F, torch.tensor([[[0., 0.], [1., 2.], [-3., -4.]],
                                                      [[7., 8.], [0., 0.], [5., 6.]],
                                                      [[3., 4.], [9., 10.], [0., 0.]]], dtype=torch.float64))
    result.x.sum().backward()
    torch.testing.assert_close(x.grad, torch.ones_like(x))
    with torch.no_grad():
        result.x.zero_()
        result.F.zero_()
    for key in before.keys():
        if isinstance(before[key], torch.Tensor):
            assert torch.equal(g[key], before[key])


@pytest.mark.parametrize("as_batch", [False, True])
def test_variable_sizes(as_batch):
    graphs = [example(n) for n in (1, 3, 5)]
    if as_batch:
        graphs = Batch.from_data_list(graphs).to_data_list()
    output = [extract_features(graph) for graph in graphs]
    assert [g.num_nodes for g in output] == [1, 3, 5]
    for original, g, n in zip(graphs, output, (1, 3, 5)):
        assert g.A.shape == (n, n)
        assert g.x.shape == (n, 3)
        assert g.F.shape == (n, n, 2)
        torch.testing.assert_close(g.F[original.edge_index[0], original.edge_index[1]], original.edge_attr)
        torch.testing.assert_close(g.F[original.missing_edge_index[0], original.missing_edge_index[1]], original.missing_edge_attr)


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_explicit_placement(device):
    original = example()
    result = extract_features(original, device=device, dtype=torch.float64)
    for name in ("A", "x", "F"):
        assert result[name].device.type == device
        assert result[name].dtype == torch.float64
    assert original.x.device.type == "cpu"
    inferred = extract_features(example().to(device))
    assert inferred.F.device.type == device


def test_missing_pair_rejected():
    g = example(3)
    g.edge_index = torch.empty((2, 0), dtype=torch.long)
    g.edge_attr = torch.empty((0, 2))
    del g.missing_edge_index
    del g.missing_edge_attr
    with pytest.raises(ValueError, match="Both missing_edge_index"):
        extract_features(g)


def test_input_contract():
    with pytest.raises(TypeError):
        extract_features([])
    with pytest.raises(TypeError):
        extract_features("graph")
    with pytest.raises(TypeError, match="floating-point"):
        extract_features(example(), dtype=torch.long)
    g = example()
    g.x = None
    assert extract_features(g).x is None


def test_mixed_devices_rejected():
    g = example()
    g.x = g.x.to("meta")
    with pytest.raises(ValueError, match="same device"):
        extract_features(g)


def test_integer_features_become_float():
    g = example()
    g.x = g.x.long()
    g.edge_attr = g.edge_attr.long()
    g.missing_edge_attr = g.missing_edge_attr.long()
    result = extract_features(g)
    assert all(result[name].dtype == torch.float32 for name in ("A", "x", "F"))


def test_pair_feature_gradients():
    g = Data(num_nodes=2, x=torch.ones(2, 1),
             edge_index=torch.empty(2, 0, dtype=torch.long), edge_attr=torch.empty(0, 1),
             missing_edge_index=torch.tensor([[0, 0, 1, 1], [1, 0, 1, 0]]),
             missing_edge_attr=torch.tensor([[2.], [3.], [4.], [-2.]], requires_grad=True))
    weights = torch.tensor([[1., 2.], [3., 4.]])
    (extract_features(g).F[..., 0] * weights).sum().backward()
    torch.testing.assert_close(g.missing_edge_attr.grad, torch.tensor([[2.], [1.], [4.], [3.]]))


def incomplete_graph(orphan=None):
    graph = Data(num_nodes=3, x=torch.ones(3, 2),
                 edge_index=torch.tensor([[2, 0], [0, 2]]),
                 edge_attr=torch.tensor([[.2, .8], [.2, .8]]))
    if orphan == "index":
        graph.missing_edge_index = torch.tensor([[0], [1]])
    elif orphan == "attr":
        graph.missing_edge_attr = torch.ones(1, 2)
    return graph


@pytest.mark.parametrize("orphan", [None, "index", "attr"])
def test_missing_metadata_requires_policy(orphan):
    with pytest.raises(ValueError, match="Both missing_edge_index"):
        extract_features(incomplete_graph(orphan))


@pytest.mark.parametrize("orphan", [None, "index", "attr"])
@pytest.mark.parametrize("mode", ["zero", "discrete", torch.tensor([3., 4.])])
def test_impute_missing_features(orphan, mode):
    graph = incomplete_graph(orphan)
    original = graph.clone()
    result = extract_features(graph, interpolation_method=mode)
    discrete = isinstance(mode, str) and mode == "discrete"
    expected_existing = torch.tensor([.2, .8, 0.] if discrete else [.2, .8])
    expected_missing = mode if isinstance(mode, torch.Tensor) else torch.tensor([0., 0., 1.] if discrete else [0., 0.])
    torch.testing.assert_close(result.F[0, 2], expected_existing)
    torch.testing.assert_close(result.F[0, 1], expected_missing)
    torch.testing.assert_close(result.F[1, 2], expected_missing)
    assert torch.equal(result.F, result.F.transpose(0, 1))
    assert result.A.sum() == 2
    torch.testing.assert_close(result.F.diagonal(dim1=0, dim2=1).T, expected_missing.expand(3, -1))
    assert graph.keys() == original.keys()
    for key in original.keys():
        if isinstance(original[key], torch.Tensor):
            assert torch.equal(graph[key], original[key])


def test_existing_missing_features_preserved():
    graph = example()
    expected = extract_features(graph)
    result = extract_features(graph, interpolation_method="discrete")
    assert torch.equal(expected.F, result.F)


@pytest.mark.parametrize("n,p", [(1, 0.), (4, 0.), (4, 1.)])
def test_imputation_edge_cases(n, p):
    graph = sample_graph(n, structure_kwargs={"p": p}, node_states="soft", node_state_kwargs={"K": 2},
                         edge_states="soft", edge_states_kwargs={"K": 2})
    result = extract_features(graph, interpolation_method="discrete")
    assert result.F.shape == (n, n, 3)
    offdiag = ~torch.eye(n, dtype=torch.bool)
    torch.testing.assert_close(result.F[offdiag].sum(-1), torch.ones(n * (n - 1)))


@pytest.mark.parametrize("mode", ["unknown", 4, torch.ones(3), torch.ones(1, 2)])
def test_bad_imputation_mode(mode):
    with pytest.raises(ValueError):
        extract_features(incomplete_graph(), interpolation_method=mode)


def test_fill_vector_precision_and_gradient():
    fill = torch.tensor([3., 4.], dtype=torch.float64, requires_grad=True)
    result = extract_features(incomplete_graph(), interpolation_method=fill)
    assert result.F.dtype == torch.float64
    result.F.sum().backward()
    torch.testing.assert_close(fill.grad, torch.full_like(fill, 7.))


@pytest.mark.parametrize("n", [1, 3])
def test_existing_self_loop_is_preserved(n):
    graph = Data(num_nodes=n, edge_index=torch.tensor([[0], [0]]),
                 edge_attr=torch.tensor([[2., 3.]]))
    result = extract_features(graph, interpolation_method=torch.tensor([4., 5.]))
    assert result.A[0, 0] == 1
    assert result.A.sum() == 1
    torch.testing.assert_close(result.F[0, 0], graph.edge_attr[0])
    if n > 1:
        torch.testing.assert_close(result.F[1, 1], torch.tensor([4., 5.]))
        torch.testing.assert_close(result.F[0, 1], result.F[1, 1])


@pytest.mark.parametrize("mode", ["zero", "discrete", torch.tensor([3., 4.])])
def test_missing_interpolation_covers_ordered_pairs(mode):
    from graphtools.utils.preprocessing import interpolate_missing_edge_states
    from graphtools.utils.matrices import edge_feature_tensor

    graph = incomplete_graph()
    result = interpolate_missing_edge_states(graph, method=mode)
    keys = result.missing_edge_index[0] * 3 + result.missing_edge_index[1]
    assert set(keys.tolist()) == {0, 1, 3, 4, 5, 7, 8}
    assert torch.unique(keys).numel() == keys.numel()
    for index, (source, target) in enumerate(result.missing_edge_index.T):
        reverse = (result.missing_edge_index[0] == target) & (result.missing_edge_index[1] == source)
        torch.testing.assert_close(result.missing_edge_attr[index], result.missing_edge_attr[reverse][0])
    assert edge_feature_tensor(result).shape == (3, 3, result.edge_attr.shape[1])
