"""Contracts for sparse edge states and graph sampling integration."""
import pytest
import torch

from graphtools.graphon import sample_graph
from graphtools.sampling import states


CASES = [
    ("hard", {"K": 3}, 3),
    ("hard", {"K": 3, "one_hot": False}, 1),
    ("soft", {"K": 3}, 3),
    ("continuous", {"d": 4}, 4),
]
DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


@pytest.mark.parametrize("kind,kwargs,d", CASES)
@pytest.mark.parametrize("n,p", [(1, 0.), (5, 0.), (5, .5), (5, 1.)])
@pytest.mark.parametrize("device", DEVICES)
def test_graph_edge_features(kind, kwargs, d, n, p, device):
    torch.manual_seed(41)
    graph = sample_graph(n, device=device, structure_kwargs={"p": p},
                         node_states="continuous", node_state_kwargs={"d": 2},
                         edge_states=kind, edge_states_kwargs=kwargs)
    assert "edge_states" not in graph
    features = graph.edge_attr.new_zeros(n, n, d)
    features[graph.edge_index[0], graph.edge_index[1]] = graph.edge_attr
    assert features.shape == (n, n, d)
    assert features.device.type == device
    assert graph.x.shape == (n, 2)
    assert torch.equal(features, features.transpose(0, 1))
    adjacency = torch.zeros((n, n), dtype=torch.bool, device=device)
    adjacency[graph.edge_index[0], graph.edge_index[1]] = True
    assert torch.count_nonzero(features[~adjacency]) == 0
    assert torch.equal(graph.edge_attr, features[graph.edge_index[0], graph.edge_index[1]])
    assert graph.edge_attr.shape == (graph.num_edges, d)
    if kind in ("hard", "soft") and kwargs.get("one_hot", True):
        torch.testing.assert_close(features[adjacency].sum(-1), torch.ones(graph.num_edges, device=device))
    if kind == "hard" and not kwargs.get("one_hot", True):
        assert features.dtype == torch.long
        assert ((features >= 0) & (features < kwargs["K"])).all()


def test_categorical_probabilities():
    graph = sample_graph(4, structure_kwargs={"p": 1.},
                         edge_states="hard", edge_states_kwargs={"K": 3, "p": [0., 1., 0.]})
    assert torch.equal(graph.edge_attr, torch.tensor([[0., 1., 0.]]).expand(12, -1))


def test_optional_features_and_node_module():
    graph = sample_graph(4)
    assert "edge_states" not in graph and graph.edge_attr is None and graph.x is None
    assert states.continuous_state(4, 2).shape == (4, 2)
    with pytest.raises(TypeError):
        sample_graph(4, state="hard")


@pytest.mark.parametrize("kwargs", [{"node_state_kwargs": []}, {"edge_states_kwargs": []}])
def test_invalid_kwargs(kwargs):
    with pytest.raises(TypeError, match="dictionary"):
        sample_graph(3, **kwargs)


@pytest.mark.parametrize("kind,kwargs", [("unknown", {}), ("hard", {"K": 0}),
                                          ("soft", {"K": 2, "concentration": [0., 1.]}),
                                          ("continuous", {"d": 0})])
def test_invalid_generators_even_without_edges(kind, kwargs):
    with pytest.raises(ValueError):
        sample_graph(1, edge_states=kind, edge_states_kwargs=kwargs)


def test_shared_generator_parameters_and_batching():
    from torch_geometric.data import Batch
    graphs = [sample_graph(n, structure_kwargs={"p": 1.},
                          node_states="soft", node_state_kwargs={"K": 2, "concentration": [2., 3.]},
                          edge_states="continuous", edge_states_kwargs={"d": 2, "mean": torch.tensor([3., 5.]), "variance": 0.})
              for n in [1, 3, 5]]
    for graph in graphs:
        torch.testing.assert_close(graph.x.sum(-1), torch.ones(graph.num_nodes))
        assert torch.equal(graph.edge_attr, torch.tensor([[3., 5.]]).expand(graph.num_edges, -1))
    restored = Batch.from_data_list(graphs).to_data_list()
    for original, result in zip(graphs, restored):
        assert torch.equal(original.edge_attr, result.edge_attr)
        assert torch.equal(original.edge_index, result.edge_index)



@pytest.mark.parametrize("mode", ["unknown", False, 1])
def test_invalid_interpolation_mode(mode):
    with pytest.raises(ValueError, match="interpolation_method"):
        sample_graph(3, interpolation_method=mode)


@pytest.mark.parametrize("kind,kwargs,d", CASES)
@pytest.mark.parametrize("n,p", [(1, 0.), (5, 0.), (5, .5), (5, 1.)])
@pytest.mark.parametrize("device", DEVICES)
def test_fill_preserves_topology_and_existing_features(kind, kwargs, d, n, p, device):
    from graphtools.metrics import edge_feature_tensor
    parameters = dict(n=n, device=device, structure_kwargs={"p": p},
                      edge_states=kind, edge_states_kwargs=kwargs)
    torch.manual_seed(42)
    original = sample_graph(**parameters)
    torch.manual_seed(42)
    filled = sample_graph(**parameters, interpolation_method="fill")
    assert torch.equal(original.edge_index, filled.edge_index)
    assert torch.equal(original.edge_attr, filled.edge_attr)
    assert "missing_edge_attr" not in original
    missing = filled.missing_edge_index
    keys = torch.cat((filled.edge_index, missing), dim=1)
    keys = keys[0] * n + keys[1]
    assert keys.numel() == n * n
    assert torch.unique(keys).numel() == n * n
    assert filled.missing_edge_attr.shape == (missing.shape[1], d)
    result = edge_feature_tensor(filled)
    assert result.shape == (n, n, d)
    assert result.device.type == device
    assert torch.equal(result, result.transpose(0, 1))
    assert (missing[0] == missing[1]).sum() == n
    assert torch.equal(result[filled.edge_index[0], filled.edge_index[1]], filled.edge_attr)
    assert torch.equal(result[missing[0], missing[1]], filled.missing_edge_attr)
    if kind in ("hard", "soft") and kwargs.get("one_hot", True):
        torch.testing.assert_close(filled.missing_edge_attr.sum(-1), torch.ones(missing.shape[1], device=device))


def test_fill_without_states_is_noop():
    graph = sample_graph(3, interpolation_method="fill")
    assert graph.edge_attr is None
    assert "missing_edge_index" not in graph


def test_fill_parameters_and_batch_roundtrip():
    from torch_geometric.data import Batch
    from graphtools.metrics import edge_feature_tensor
    graphs = [sample_graph(n, structure_kwargs={"p": 0.}, edge_states="continuous",
                           edge_states_kwargs={"d": 2, "mean": torch.tensor([3., 5.]), "variance": 0.},
                           interpolation_method="fill") for n in (1, 3, 5)]
    for original, restored in zip(graphs, Batch.from_data_list(graphs).to_data_list()):
        assert torch.equal(original.missing_edge_index, restored.missing_edge_index)
        assert torch.equal(original.missing_edge_attr, restored.missing_edge_attr)
        assert torch.equal(edge_feature_tensor(original), edge_feature_tensor(restored))
        assert torch.equal(original.missing_edge_attr, torch.tensor([[3., 5.]]).expand(original.missing_edge_attr.shape[0], -1))


@pytest.mark.parametrize("method", ["zero", "discrete", torch.tensor([3., 5.], dtype=torch.float64)])
@pytest.mark.parametrize("n,p", [(1, 0.), (4, 0.), (4, .5), (4, 1.)])
@pytest.mark.parametrize("device", DEVICES)
def test_shared_missing_edge_interpolation(method, n, p, device):
    from graphtools.utils.preprocessing import interpolate_missing_edge_states
    from graphtools.metrics import edge_feature_tensor

    parameters = dict(n=n, device=device, structure_kwargs={"p": p},
                      node_states="soft", node_state_kwargs={"K": 3},
                      edge_states="soft", edge_states_kwargs={"K": 2},
                      positions="ring")
    torch.manual_seed(42)
    original = sample_graph(**parameters)
    expected = interpolate_missing_edge_states(original, method=method, device=device)
    torch.manual_seed(42)
    actual = sample_graph(**parameters, interpolation_method=method)
    for name in ("edge_index", "edge_attr", "missing_edge_index", "missing_edge_attr"):
        torch.testing.assert_close(actual[name], expected[name])
    torch.testing.assert_close(actual.x, original.x)
    torch.testing.assert_close(actual.pos, original.pos)
    assert edge_feature_tensor(actual).shape[:2] == (n, n)


def test_interpolation_tensor_width():
    with pytest.raises(ValueError, match="shape"):
        sample_graph(3, edge_states="soft", edge_states_kwargs={"K": 2},
                     interpolation_method=torch.ones(3))
