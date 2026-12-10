import pytest
import torch
from torch_geometric.data import Data

from graphtools._flow_matching.training import resolve_sizes, resolve_sizes_no_padding


def graph(n, value, device="cpu"):
    return Data(A=torch.full((n, n), float(value), device=device, requires_grad=True),
                x=torch.full((n, 2), float(value), device=device),
                F=torch.full((n, n, 3), float(value), device=device))


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
@pytest.mark.parametrize("resolve", [resolve_sizes, resolve_sizes_no_padding])
@pytest.mark.parametrize("sizes", [[3, 3], [4, 2, 4, 3, 2]])
def test_grouping_pair_order_and_gradients(device, sizes, resolve):
    source = [graph(n, i, device) for i, n in enumerate(sizes)]
    target = [graph(n, i + 10, device) for i, n in enumerate(sizes)]
    before = [g.A.detach().clone() for g in source]
    left, right = resolve(source, target)
    assert isinstance(left, list) and isinstance(right, list)
    assert len(left) == len(right)
    assert len(left) == len(set(sizes))
    for n, start, end in zip(sorted(set(sizes)), left, right):
        indices = [i for i, size in enumerate(sizes) if size == n]
        assert set(start) == set(end) == {"A", "X", "F"}
        for key, attr in (("A", "A"), ("X", "x"), ("F", "F")):
            torch.testing.assert_close(start[key], torch.stack([source[i][attr] for i in indices]))
            torch.testing.assert_close(end[key], torch.stack([target[i][attr] for i in indices]))
            assert start[key].device.type == device
        start["A"].sum().backward()
        start["A"].detach().zero_()
    for original, saved in zip(source, before):
        torch.testing.assert_close(original.A, saved)
        torch.testing.assert_close(original.A.grad, torch.ones_like(original.A))


def test_invalid_pairs():
    for source, target in (([], []), ([graph(2, 0)], []), ([graph(2, 0)], [graph(3, 0)])):
        with pytest.raises(ValueError):
            resolve_sizes(source, target)
    incomplete = graph(2, 0)
    del incomplete.F
    with pytest.raises(ValueError, match="attributes"):
        resolve_sizes([incomplete], [graph(2, 0)])


@pytest.mark.parametrize("grad_clip", [None, 0.1])
def test_training_removes_matching_source_nodes_and_reports_warning(monkeypatch, capsys, grad_clip):
    import graphtools._flow_matching.training as training

    source = Data(
        num_nodes=3, A=torch.arange(9.).reshape(3, 3), x=torch.arange(6.).reshape(3, 2),
        F=torch.arange(27.).reshape(3, 3, 3), C=torch.eye(3),
        edge_index=torch.empty(2, 0, dtype=torch.long), edge_attr=torch.empty(0, 3),
    )
    target = source.clone()
    before = source.clone()

    def matching(first, second, **kwargs):
        partial = torch.diag(torch.tensor([1., 0., 1.]))
        return torch.eye(2), {"assignment": torch.arange(2),
                              "node_couplings": [partial, torch.eye(3)]}

    class RecordingModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor(0.5))
            self.inputs = []

        def forward(self, A, X, F, t):
            self.inputs.append((A.detach().clone(), X.detach().clone(), F.detach().clone()))
            return {"A": self.weight * A, "X": self.weight * X, "F": self.weight * F}

    monkeypatch.setattr(training, "hungarian_coupling", matching)
    # At t=0 the network sees exactly the retained source representation.
    monkeypatch.setattr(training, "sample_time", lambda n, **kwargs: torch.zeros(
        n, device=kwargs["device"], dtype=kwargs["dtype"]))
    model = RecordingModel()
    clipping_calls = []
    original_clip = torch.nn.utils.clip_grad_norm_

    def clip(parameters, max_norm, **kwargs):
        # Both subgroups must have completed backward before clipping starts.
        assert len(model.inputs) == 2
        clipping_calls.append(max_norm)
        return original_clip(parameters, max_norm, **kwargs)

    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", clip)
    history = training.train_model(
        [source], [target, target.clone()], model,
        torch.optim.SGD(model.parameters(), lr=0.01),
        epochs=1, batch_size=2, device="cpu",
        alignment_kwargs={"exclude_missing_edges": False},
        grad_clip=grad_clip,
    )
    assert len(history) == 1 and len(model.inputs) == 2
    assert clipping_calls == ([] if grad_clip is None else [grad_clip])
    if grad_clip is not None:
        # SGD's parameter displacement is bounded by learning rate * max norm.
        assert 0 < abs(model.weight.item() - 0.5) <= 0.01 * grad_clip + 1e-7
    for (A, X, F), indices in zip(model.inputs, (torch.tensor([0, 2]), torch.arange(3))):
        torch.testing.assert_close(A[0], before.A[indices][:, indices])
        torch.testing.assert_close(X[0], before.x[indices])
        torch.testing.assert_close(F[0], before.F[indices][:, indices])
    assert "1/3 source nodes (33.3%)" in capsys.readouterr().out
    assert source.num_nodes == 3
    for name in ("A", "x", "F", "C", "edge_index", "edge_attr"):
        torch.testing.assert_close(source[name], before[name])


@pytest.mark.parametrize("grad_clip", [0., -1., float("nan"), float("inf")])
def test_invalid_gradient_clip_threshold(grad_clip):
    from graphtools._flow_matching.training import train_model

    model = torch.nn.Linear(1, 1)
    with pytest.raises(ValueError, match="grad_clip"):
        train_model([], [], model, torch.optim.SGD(model.parameters(), lr=0.01),
                    epochs=1, batch_size=1, device="cpu", grad_clip=grad_clip)
