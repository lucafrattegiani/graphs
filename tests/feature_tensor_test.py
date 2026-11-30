import pytest
import torch
from torch_geometric.data import Data

from graphtools.metrics import edge_feature_tensor


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.long])
@pytest.mark.parametrize("reverse", [False, True])
def test_complete_pairs(dtype, reverse):
    edges = torch.tensor([[2, 1, 2, 0, 1, 2], [0, 0, 1, 0, 1, 2]])
    values = torch.tensor([[3, 4], [1, 2], [5, 6], [7, 8], [9, 10], [11, 12]], dtype=dtype)
    if reverse:
        edges = torch.cat([edges, edges.flip(0)], dim=1)
        values = torch.cat([values, values])
    graph = Data(num_nodes=3, edge_index=edges, edge_attr=values)
    result = edge_feature_tensor(graph, device="cpu")
    expected = torch.tensor([[[7, 8], [1, 2], [3, 4]],
                             [[1, 2], [9, 10], [5, 6]],
                             [[3, 4], [5, 6], [11, 12]]], dtype=dtype)
    assert torch.equal(result, expected)
    assert result.dtype == dtype
    assert torch.equal(graph.edge_index, edges)
    assert torch.equal(graph.edge_attr, values)


def test_missing_pair_despite_many_attributes():
    graph = Data(num_nodes=3, edge_index=torch.tensor([[0, 1] * 5, [1, 0] * 5]),
                 edge_attr=torch.ones(10, 2))
    with pytest.raises(ValueError, match="every node pair"):
        edge_feature_tensor(graph)


def test_missing_attributes():
    with pytest.raises(ValueError, match="edge_attr"):
        edge_feature_tensor(Data(num_nodes=2))


def test_conflicting_reverse_features():
    graph = Data(num_nodes=2, edge_index=torch.tensor([[0, 1, 0, 1], [1, 0, 0, 1]]),
                 edge_attr=torch.tensor([[1.], [2.], [0.], [0.]]))
    with pytest.raises(ValueError, match="identical"):
        edge_feature_tensor(graph)


@pytest.mark.parametrize("n", [0, 1])
def test_empty_and_singleton(n):
    graph = Data(num_nodes=n, edge_index=torch.empty(2, 0, dtype=torch.long),
                 edge_attr=torch.empty(0, 3))
    graph.missing_edge_index = torch.triu_indices(n, n)
    graph.missing_edge_attr = torch.ones(n, 3)
    assert edge_feature_tensor(graph).shape == (n, n, 3)


def test_gradient():
    features = torch.tensor([[2., 3.]], requires_grad=True)
    graph = Data(num_nodes=2, edge_index=torch.tensor([[1], [0]]), edge_attr=features,
                 missing_edge_index=torch.tensor([[0, 1], [0, 1]]), missing_edge_attr=torch.zeros(2, 2))
    edge_feature_tensor(graph).sum().backward()
    torch.testing.assert_close(features.grad, torch.full_like(features, 2.))


def test_mixed_devices_require_explicit_device():
    graph = Data(num_nodes=2, edge_index=torch.tensor([[0], [1]]),
                 edge_attr=torch.ones(1, 2, device="meta"))
    with pytest.raises(ValueError, match="same device"):
        edge_feature_tensor(graph)


@pytest.mark.parametrize("field", ["missing_edge_index", "missing_edge_attr"])
def test_incomplete_missing_pair_metadata(field):
    graph = Data(num_nodes=2, edge_index=torch.empty(2, 0, dtype=torch.long), edge_attr=torch.empty(0, 1))
    graph[field] = torch.empty(2, 0, dtype=torch.long) if field == "missing_edge_index" else torch.empty(0, 1)
    with pytest.raises(ValueError, match="supplied together"):
        edge_feature_tensor(graph)


def test_missing_pair_metadata_device():
    graph = Data(num_nodes=2, edge_index=torch.empty(2, 0, dtype=torch.long), edge_attr=torch.empty(0, 1),
                 missing_edge_index=torch.tensor([[0], [1]]), missing_edge_attr=torch.ones(1, 1, device="meta"))
    with pytest.raises(ValueError, match="same device"):
        edge_feature_tensor(graph)
