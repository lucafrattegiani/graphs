import ot
import pytest
import torch

from graphtools import opt
from .utils import variable_coupling_batches, snapshot, assert_graph_unchanged


@pytest.mark.parametrize("alpha", [0., .5, 1.])
@pytest.mark.parametrize("chunk_size", [1, 4])
@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_selected_node_plans(alpha, chunk_size, device):
    first, second = variable_coupling_batches()
    before = [snapshot(g) for g in first + second]
    settings = dict(reg=1., max_iter=12, tol=0., max_iter_inner=100, tol_inner=1e-9)
    W, info = opt.hungarian_coupling(first, second, alpha=alpha, device=device,
                                    pair_batch_size=chunk_size, verbose=False,
                                    return_node_couplings=True, **settings)
    assert len(info["node_couplings"]) == len(first)
    for i, j in enumerate(info["assignment"].tolist()):
        g1, g2 = first[i], second[j]
        plan = info["node_couplings"][i]
        assert plan.shape == (g1.num_nodes, g2.num_nodes)
        assert plan.device.type == device
        assert plan.dtype == torch.float64
        assert not plan.requires_grad
        h1 = torch.full_like(g1.h, 1 / g1.num_nodes) if alpha == 0 else g1.h
        h2 = torch.full_like(g2.h, 1 / g2.num_nodes) if alpha == 0 else g2.h
        active1, active2 = h1 > 0, h2 > 0
        torch.testing.assert_close(plan.sum(1).cpu(), h1, atol=1e-7, rtol=1e-6)
        torch.testing.assert_close(plan.sum(0).cpu(), h2, atol=1e-7, rtol=1e-6)
        assert plan.cpu()[~active1].count_nonzero() == 0
        assert plan.cpu()[:, ~active2].count_nonzero() == 0
        C1, C2 = g1.C[active1][:, active1], g2.C[active2][:, active2]
        if alpha == 0:
            C1, C2 = torch.zeros_like(C1), torch.zeros_like(C2)
        M = (torch.cdist(g1.x[active1], g2.x[active2]).square() if alpha < 1
             else C1.new_zeros((C1.shape[0], C2.shape[0])))
        direct = ot.batch.solve_gromov_batch(
            C1[None].to(device), C2[None].to(device),
            a=h1[active1][None].to(device), b=h2[active2][None].to(device),
            M=M[None].to(device), alpha=alpha, symmetric=True, grad="detach", **settings)
        torch.testing.assert_close(plan[active1.to(device)][:, active2.to(device)],
                                   direct.plan[0], atol=1e-8, rtol=1e-6)
    for graph, saved in zip(first + second, before):
        assert_graph_unchanged(graph, saved)


def test_optional_plans_do_not_change_assignment_or_recompute(monkeypatch):
    first, second = variable_coupling_batches()
    original = ot.batch.solve_gromov_batch
    calls = []

    def tracked(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(ot.batch, "solve_gromov_batch", tracked)
    W, info = opt.hungarian_coupling(first, second, reg=1., verbose=False)
    count = len(calls)
    calls.clear()
    new_W, new_info = opt.hungarian_coupling(first, second, reg=1., verbose=False,
                                             return_node_couplings=True)
    assert len(calls) == count
    assert "node_couplings" not in info
    torch.testing.assert_close(W, new_W)
    for key in info:
        torch.testing.assert_close(info[key], new_info[key])


def test_node_plan_option_requires_boolean():
    first, second = variable_coupling_batches()
    with pytest.raises(TypeError, match="return_node_couplings"):
        opt.hungarian_coupling(first, second, return_node_couplings="yes")
