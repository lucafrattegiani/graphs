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
