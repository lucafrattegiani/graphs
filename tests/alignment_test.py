import pytest
import torch
from torch_geometric.data import Data
from graphtools.opt import align_graphs, extract_features


def source_graph(n):
    return Data(num_nodes=n, edge_index=torch.empty(2, 0, dtype=torch.long))


def target_graph():
    return Data(num_nodes=3, edge_index=torch.tensor([[0,1,1,2],[1,0,2,1]]),
                x=torch.tensor([[1.,0.],[0.,1.],[.5,.5]]),
                edge_attr=torch.tensor([[2.,4.],[3.,5.],[6.,8.],[9.,11.]]),
                missing_edge_index=torch.tensor([[0,0,1,2,2],[2,0,1,2,0]]),
                missing_edge_attr=torch.tensor([[100.,200.],[10.,20.],[30.,40.],[50.,60.],[-70.,-80.]]))


@pytest.mark.parametrize('exclude', [False, True])
def test_hard_permutation(exclude):
    target = target_graph()
    dense = extract_features(target)
    order = torch.tensor([2,0,1])
    result, removed_nodes = align_graphs(target,extract_features(target),torch.eye(3)[order]/3,exclude_missing_edges=exclude)
    assert removed_nodes.dtype == torch.long and removed_nodes.numel() == 0
    expected_F = dense.F * dense.A.unsqueeze(-1) if exclude else dense.F
    torch.testing.assert_close(result.F, expected_F[order][:,order])
    torch.testing.assert_close(result.A, dense.A[order][:,order])
    torch.testing.assert_close(result.x, dense.x[order])


@pytest.mark.parametrize('exclude', [False, True])
def test_rectangular_soft_average(exclude):
    target = target_graph()
    dense = extract_features(target)
    T = torch.tensor([[.1,.1,0.],[0.,.2,.6]],dtype=torch.float64)
    R = T/T.sum(1,keepdim=True)
    expected = torch.zeros(2,2,2,dtype=torch.float64)
    for a in range(2):
        for b in range(2):
            mass = 0.
            for j in range(3):
                for k in range(3):
                    weight = R[a,j]*R[b,k]
                    if exclude:
                        weight = weight*dense.A[j,k]
                    expected[a,b] += weight*dense.F[j,k]
                    mass += weight
            if exclude and mass > 0:
                expected[a,b] /= mass
    result, removed_nodes = align_graphs(source_graph(2),extract_features(target),T,exclude_missing_edges=exclude)
    torch.testing.assert_close(result.F,expected)
    torch.testing.assert_close(result.A,R@dense.A.double()@R.T)
    torch.testing.assert_close(result.x,R@dense.x.double())
    assert not torch.allclose(result.F, result.F.transpose(0, 1))


@pytest.mark.parametrize('method', ['zero','discrete',torch.tensor([4.,5.])])
@pytest.mark.parametrize('exclude', [False, True])
def test_imputation_and_no_supported_edges(method,exclude):
    target = source_graph(2)
    target.edge_attr = torch.empty(0,2)
    result, removed_nodes = align_graphs(source_graph(2),extract_features(target, interpolation_method=method),torch.eye(2),exclude_missing_edges=exclude)
    expected = method if isinstance(method,torch.Tensor) else torch.tensor([0.,0.,1.] if method=='discrete' else [0.,0.])
    if exclude:
        expected = torch.zeros_like(expected)
    torch.testing.assert_close(result.F,expected.expand(2,2,-1))
    assert torch.isfinite(result.F).all()


def test_renormalization_preserves_constant_present_feature():
    target = target_graph()
    target.edge_attr.fill_(10.)
    result, removed_nodes = align_graphs(source_graph(1),extract_features(target),torch.ones(1,3))
    torch.testing.assert_close(result.F,torch.full((1,1,2),10.))


def test_discrete_target_requires_extraction():
    with pytest.raises(ValueError, match="extract_features"):
        align_graphs(source_graph(3), target_graph(), torch.eye(3))


def test_soft_adjacency_rejected_when_excluding_missing_edges():
    target = extract_features(target_graph())
    target.A.fill_(.5)
    with pytest.raises(ValueError, match="binary"):
        align_graphs(source_graph(3), target, torch.eye(3))
    result, removed_nodes = align_graphs(source_graph(3), target, torch.eye(3), exclude_missing_edges=False)
    torch.testing.assert_close(result.A, target.A)


@pytest.mark.parametrize('with_x,with_edges', [(False,False),(True,False),(False,True),(True,True)])
def test_optional_components(with_x,with_edges):
    target = target_graph()
    if not with_x:
        target.x = None
    if not with_edges:
        target.edge_attr = None
    result, removed_nodes = align_graphs(source_graph(3),extract_features(target),torch.eye(3))
    assert (result.x is not None)==with_x
    assert ('F' in result)==with_edges


@pytest.mark.parametrize('exclude',[True,False])
def test_gradients_and_no_mutation(exclude):
    target = target_graph()
    for key in ('x','edge_attr','missing_edge_attr'):
        target[key].requires_grad_()
    before = target.clone()
    T = torch.tensor([[1.,0.,0.],[0.,1.,0.]],requires_grad=True)
    result, removed_nodes = align_graphs(source_graph(2),extract_features(target),T,exclude_missing_edges=exclude)
    (result.A.sum()+result.x.sum()+result.F.sum()).backward()
    assert torch.isfinite(T.grad).all()
    for key in ('x','edge_attr','missing_edge_attr'):
        assert torch.equal(target[key],before[key])
        assert torch.isfinite(target[key].grad).all()
    if exclude:
        assert target.missing_edge_attr.grad.count_nonzero()==0


@pytest.mark.parametrize('T',[torch.zeros(2,3),torch.full((2,3),-1.),torch.full((2,3),float('nan')),torch.ones(3,2)])
def test_invalid_plan(T):
    with pytest.raises(ValueError):
        align_graphs(source_graph(2),extract_features(target_graph()),T)


@pytest.mark.parametrize('device',['cpu']+(['cuda'] if torch.cuda.is_available() else []))
def test_device(device):
    target = target_graph()
    result, removed_nodes = align_graphs(source_graph(3),extract_features(target),torch.eye(3),device=device)
    assert all(result[key].device.type==device for key in ('A','x','F'))
    assert target.x.device.type=='cpu'


def test_mixed_devices():
    with pytest.raises(ValueError,match='same device'):
        align_graphs(source_graph(3),extract_features(target_graph()),torch.eye(3,device='meta'))


@pytest.mark.parametrize('exclude', [False, True])
def test_zero_mass_rows_are_removed_without_mutating_inputs(exclude):
    source = source_graph(4)
    target = extract_features(target_graph())
    T = torch.tensor([[0., 0., 0.], [.1, .2, .3], [0., 0., 0.], [.6, 0., .2]],
                     requires_grad=True)
    original = T.detach().clone()
    result, removed = align_graphs(source, target, T, exclude_missing_edges=exclude)
    expected, empty = align_graphs(source_graph(2), target, T[[1, 3]],
                                  exclude_missing_edges=exclude)
    assert removed.tolist() == [0, 2]
    assert removed.dtype == torch.long and removed.device == result.A.device
    assert result.num_nodes == 2 and empty.numel() == 0
    for name in ('A', 'x', 'F'):
        torch.testing.assert_close(result[name], expected[name])
    assert source.num_nodes == 4
    torch.testing.assert_close(T, original)
    (result.A.sum() + result.x.sum() + result.F.sum()).backward()
    assert torch.isfinite(T.grad).all()
    assert T.grad[[0, 2]].count_nonzero() == 0


def test_all_zero_rows_cannot_produce_an_empty_graph():
    with pytest.raises(ValueError, match='at least one source row'):
        align_graphs(source_graph(2), extract_features(target_graph()), torch.zeros(2, 3))
