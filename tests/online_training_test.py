from copy import deepcopy

import pytest
import torch

from graphtools import fm, sampling
from graphtools._flow_matching import training
from graphtools.utils.matrices import adjacency_matrix, laplacian_matrix
from graphtools.utils.training import sample_batches


def make_target(n):
    graph = sampling.graphon(
        n, node_states="soft", node_state_kwargs={"K": 2},
        edge_states="continuous", edge_states_kwargs={"d": 1},
        interpolation_method="fill",
    )
    graph.C = adjacency_matrix(graph, sparse=False)
    return graph


def test_online_batch_indices_do_not_draw_fictitious_sources():
    generator = torch.Generator().manual_seed(7)
    expected_generator = torch.Generator().manual_seed(7)
    expected = torch.randperm(5, generator=expected_generator)
    batches = list(sample_batches(None, 5, 2, generator=generator))
    assert [len(indices) for _, indices in batches] == [2, 2, 1]
    assert all(indices is None for indices, _ in batches)
    torch.testing.assert_close(torch.cat([indices for _, indices in batches]), expected)
    torch.testing.assert_close(generator.get_state(), expected_generator.get_state())


def test_fixed_batch_indices_keep_original_contract():
    batches = list(sample_batches(3, 5, 2, shuffle=False))
    torch.testing.assert_close(torch.cat([indices for _, indices in batches]), torch.arange(5))
    assert all(len(left) == len(right) and ((left >= 0) & (left < 3)).all()
               for left, right in batches)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_online_sampling_partial_batches_and_continued_transform(monkeypatch, tmp_path, dtype):
    targets = [make_target(n) for n in (3, 4, 5)]
    before = [graph.clone() for graph in targets]
    source_config = {
        "n": {"start": 4, "end": 4, "step": 1},
        "sampling": {
            "structure": "random", "structure_kwargs": {"p": 0.5},
            "node_states": "soft", "node_state_kwargs": {"K": 2, "concentration": torch.ones(2)},
            "edge_states": "continuous", "edge_states_kwargs": {"d": 1},
            "interpolation_method": "fill",
        },
        "C": {"method": "laplacian", "kwargs": {"normalized": False}},
    }
    original_config = deepcopy(source_config)
    generated, sizes = [], []
    sampler = training.graphon

    def sample(**kwargs):
        graph = sampler(**kwargs)
        generated.append(graph)
        return graph

    def matching(first, second, **kwargs):
        count = len(first)
        assert count == len(second)
        sizes.append(count)
        for graph in first:
            assert graph.num_nodes == 4
            assert all(graph[name].dtype == dtype for name in ("x", "edge_attr", "missing_edge_attr", "C"))
            torch.testing.assert_close(graph.C, laplacian_matrix(graph, normalized=False, sparse=False).to(dtype))
        # Valid balanced rectangular plans, isolating the online lifecycle from solver convergence.
        plans = [torch.full((a.num_nodes, b.num_nodes), 1 / (a.num_nodes * b.num_nodes), dtype=dtype)
                 for a, b in zip(first, second)]
        return torch.eye(count), {"assignment": torch.arange(count), "node_couplings": plans}

    monkeypatch.setattr(training, "graphon", sample)
    monkeypatch.setattr(training, "hungarian_coupling", matching)
    flow = fm.GraphFlow(2, 1, hidden_dim=4, num_layers=1, dtype=dtype,
                        graph_components={"x": [], "edge_attr": []})
    optimizer = flow.optimizer
    records = flow.fit(source_config, targets, epochs=2, batch_size=2, grad_clip=1.,
                       batch_kwargs={"shuffle": False}, alignment_kwargs={"exclude_missing_edges": False})
    assert sizes == [2, 1, 2, 1]
    assert len(generated) == 6 and len({id(graph) for graph in generated}) == 6
    assert [record["epoch"] for record in records] == [1, 2]
    assert flow.training_config["online"] is True
    assert flow.optimizer is optimizer
    assert "device" not in source_config["sampling"]
    assert source_config["C"] == original_config["C"]
    torch.testing.assert_close(source_config["sampling"]["node_state_kwargs"]["concentration"],
                               original_config["sampling"]["node_state_kwargs"]["concentration"])
    for graph, saved in zip(targets, before):
        for name, value in saved:
            if isinstance(value, torch.Tensor):
                torch.testing.assert_close(graph[name], value)

    checkpoint = tmp_path / "online.pt"
    flow.save(checkpoint)
    loaded = fm.GraphFlow.load(checkpoint)
    assert loaded.training_config["online"] is True
    assert loaded.training_config["source_config"]["n"] == {"start": 4, "end": 4, "step": 1}
    assert loaded.epochs_trained == 2
    for left, right in zip(flow.model.parameters(), loaded.model.parameters()):
        torch.testing.assert_close(left, right)

    records = flow.transform(generated[:1], targets[:1], epochs=1, batch_size=1,
                             alignment_kwargs={"exclude_missing_edges": False})
    assert len(generated) == 6  # transform reuses a dataset, never calls the sampler.
    assert records[0]["epoch"] == 3 and len(flow.history) == 3
    assert flow.training_config["online"] is False
    assert flow.optimizer is optimizer


def test_public_methods_reject_the_wrong_source_type():
    flow = fm.GraphFlow(2, 1, hidden_dim=4, num_layers=1)
    with pytest.raises(TypeError, match="transform"):
        flow.fit([], [], epochs=1, batch_size=1)
    with pytest.raises(TypeError, match="fit"):
        flow.transform({}, [], epochs=1, batch_size=1)


def test_online_source_is_checked_before_coupling(monkeypatch):
    graph = make_target(3)
    del graph.missing_edge_attr
    del graph.missing_edge_index
    monkeypatch.setattr(training, "graphon", lambda **kwargs: graph)

    def unexpected_matching(*args, **kwargs):
        raise AssertionError("Invalid source reached coupling")

    monkeypatch.setattr(training, "hungarian_coupling", unexpected_matching)
    flow = fm.GraphFlow(2, 1, hidden_dim=4, num_layers=1,
                        graph_components={"x": [], "edge_attr": []})
    with pytest.raises(ValueError, match=r"online source\[0\].*missing"):
        flow.fit({"n": {"start": 3, "end": 3, "step": 1}, "sampling": {}}, [make_target(3)], epochs=1, batch_size=1)


def test_online_and_fixed_training_with_real_fgw():
    targets = [make_target(n) for n in (3, 4, 3)]
    source_config = {
        "n": {"start": 4, "end": 4, "step": 1},
        "sampling": {
            "node_states": "soft", "node_state_kwargs": {"K": 2},
            "edge_states": "continuous", "edge_states_kwargs": {"d": 1},
            "interpolation_method": "fill",
        },
        "C": "adjacency",
    }
    flow = fm.GraphFlow(2, 1, hidden_dim=4, num_layers=1,
                        graph_components={"x": [], "edge_attr": []})
    options = {
        "hungarian_kwargs": {"reg": 1., "max_iter": 4, "max_iter_inner": 50,
                             "pair_batch_size": 2, "verbose": False},
        "alignment_kwargs": {"exclude_missing_edges": False},
        "grad_clip": 1.,
    }
    online = flow.fit(source_config, targets, epochs=1, batch_size=2, **options)
    fixed = flow.transform([make_target(4)], targets[:1], epochs=1, batch_size=1, **options)
    assert [row["epoch"] for row in online + fixed] == [1, 2]
    assert all(torch.isfinite(torch.tensor(row["total"])) for row in online + fixed)
