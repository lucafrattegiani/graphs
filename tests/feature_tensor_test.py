import pytest
import torch
from torch_geometric.data import Data

from graphtools.metrics import edge_feature_tensor


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.long])
def test_complete_ordered_pairs(dtype):
    edges = torch.tensor([[2, 1, 2, 0, 1, 2, 0, 0, 1],
                          [0, 0, 1, 0, 1, 2, 1, 2, 2]])
    values = torch.arange(18, dtype=dtype).reshape(9, 2)
    graph = Data(num_nodes=3, edge_index=edges, edge_attr=values)
    graph.missing_edge_index = torch.empty(2, 0, dtype=torch.long)
    graph.missing_edge_attr = graph.edge_attr.new_empty((0, graph.edge_attr.shape[1]))
    result = edge_feature_tensor(graph, device="cpu")
    for index, (source, target) in enumerate(edges.T):
        assert torch.equal(result[source, target], values[index])
    assert result.dtype == dtype
    assert torch.equal(graph.edge_index, edges)
    assert torch.equal(graph.edge_attr, values)


def test_missing_pair_despite_many_attributes():
    graph = Data(num_nodes=3, edge_index=torch.tensor([[0, 1] * 5, [1, 0] * 5]),
                 edge_attr=torch.ones(10, 2))
    graph.missing_edge_index = torch.empty(2, 0, dtype=torch.long)
    graph.missing_edge_attr = graph.edge_attr.new_empty((0, graph.edge_attr.shape[1]))
    with pytest.raises(ValueError, match="every node pair"):
        edge_feature_tensor(graph)


def test_missing_attributes():
    with pytest.raises(ValueError, match="edge_attr"):
        edge_feature_tensor(Data(num_nodes=2))


def test_distinct_reverse_features():
    graph = Data(num_nodes=2, edge_index=torch.tensor([[0, 1, 0, 1], [1, 0, 0, 1]]),
                 edge_attr=torch.tensor([[1.], [-1.], [0.], [0.]]))
    graph.missing_edge_index = torch.empty(2, 0, dtype=torch.long)
    graph.missing_edge_attr = graph.edge_attr.new_empty((0, graph.edge_attr.shape[1]))
    result = edge_feature_tensor(graph)
    assert result[0, 1, 0] == 1
    assert result[1, 0, 0] == -1


def test_overlap_between_existing_and_missing():
    graph = Data(num_nodes=2, edge_index=torch.tensor([[0, 1], [1, 0]]),
                 edge_attr=torch.ones(2, 1),
                 missing_edge_index=torch.tensor([[0, 0], [0, 1]]),
                 missing_edge_attr=torch.zeros(2, 1))
    with pytest.raises(ValueError, match="exactly once"):
        edge_feature_tensor(graph)


def test_duplicate_with_complete_coverage():
    graph = Data(num_nodes=1, edge_index=torch.tensor([[0, 0], [0, 0]]),
                 edge_attr=torch.ones(2, 1))
    graph.missing_edge_index = torch.empty(2, 0, dtype=torch.long)
    graph.missing_edge_attr = graph.edge_attr.new_empty((0, graph.edge_attr.shape[1]))
    with pytest.raises(ValueError, match="exactly once"):
        edge_feature_tensor(graph)


@pytest.mark.parametrize("n", [0, 1])
def test_empty_and_singleton(n):
    graph = Data(num_nodes=n, edge_index=torch.empty(2, 0, dtype=torch.long),
                 edge_attr=torch.empty(0, 3))
    nodes = torch.arange(n)
    graph.missing_edge_index = torch.cartesian_prod(nodes, nodes).T
    graph.missing_edge_attr = torch.ones(n * n, 3)
    assert edge_feature_tensor(graph).shape == (n, n, 3)


def test_gradient():
    features = torch.tensor([[2., 3.], [-2., -3.]], requires_grad=True)
    graph = Data(num_nodes=2, edge_index=torch.tensor([[1, 0], [0, 1]]), edge_attr=features,
                 missing_edge_index=torch.tensor([[0, 1], [0, 1]]), missing_edge_attr=torch.zeros(2, 2))
    weights = torch.tensor([[1., 2.], [3., 4.]])
    (edge_feature_tensor(graph) * weights.unsqueeze(-1)).sum().backward()
    torch.testing.assert_close(features.grad, torch.tensor([[3., 3.], [2., 2.]]))


def test_mixed_devices_require_explicit_device():
    graph = Data(num_nodes=2, edge_index=torch.tensor([[0], [1]]),
                 edge_attr=torch.ones(1, 2, device="meta"))
    graph.missing_edge_index = torch.empty(2, 0, dtype=torch.long)
    graph.missing_edge_attr = graph.edge_attr.new_empty((0, graph.edge_attr.shape[1]))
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


def test_missing_metadata_required_even_with_complete_edges():
    graph = Data(num_nodes=1, edge_index=torch.tensor([[0], [0]]), edge_attr=torch.ones(1, 2))
    with pytest.raises(ValueError, match="are required"):
        edge_feature_tensor(graph)


def test_distinct_missing_reverse_features():
    graph = Data(num_nodes=2, edge_index=torch.empty(2, 0, dtype=torch.long),
                 edge_attr=torch.empty(0, 2),
                 missing_edge_index=torch.tensor([[1, 0, 1, 0], [0, 0, 1, 1]]),
                 missing_edge_attr=torch.tensor([[7., 8.], [0., 0.], [1., 1.], [2., 3.]]))
    result = edge_feature_tensor(graph)
    torch.testing.assert_close(result[1, 0], torch.tensor([7., 8.]))
    torch.testing.assert_close(result[0, 1], torch.tensor([2., 3.]))
    assert not torch.equal(result, result.transpose(0, 1))


def test_missing_reverse_direction_rejected():
    graph = Data(num_nodes=2, edge_index=torch.empty(2, 0, dtype=torch.long),
                 edge_attr=torch.empty(0, 1),
                 missing_edge_index=torch.tensor([[0, 0, 1], [0, 1, 1]]),
                 missing_edge_attr=torch.ones(3, 1))
    with pytest.raises(ValueError, match="both directions"):
        edge_feature_tensor(graph)
