"""Contracts for graph component configuration in GraphFlow."""

import unittest
import tempfile
from pathlib import Path
from copy import deepcopy
import contextlib
import io
from unittest.mock import patch

import torch

from graphtools.fm import GraphFlow
from graphtools import sampling
from graphtools._flow_matching import training
from torch_geometric.data import Data
from graphtools.utils.preprocessing import extract_active_components, prepare_graph_fgw, prepare_graphs_fgw
from graphtools._opt.representation import extract_features
from graphtools._opt.coupling import hungarian_coupling, align_graphs
from graphtools.validity import _validate_training_graph
from graphtools._flow_matching.model import GraphVelocityField
from graphtools._flow_matching.training import resolve_sizes, resolve_sizes_no_padding
from graphtools._flow_matching.losses import flow_matching_loss, endpoint_loss, combine_losses


class GraphComponentsTest(unittest.TestCase):
    def make_flow(self, config=None):
        return GraphFlow(2, 1, hidden_dim=4, num_layers=1, graph_components=config)

    def test_default_is_topology_only(self):
        for config in (None, {}):
            flow = self.make_flow(config)
            self.assertEqual(flow.graph_components, {"edge_index": []})
            self.assertEqual(flow.matrix_properties, {"A": []})

    def test_all_four_component_selections(self):
        for config, expected in (({}, ("A",)),
                                 ({"x": []}, ("A", "X")),
                                 ({"edge_attr": []}, ("A", "F")),
                                 ({"edge_attr": [], "x": []}, ("A", "X", "F"))):
            matrices = self.make_flow(config).matrix_properties
            self.assertEqual(tuple(matrices), expected)

    def test_properties_are_translated_without_aliasing(self):
        config = {"edge_index": ["symmetric"], "x": ["soft"],
                  "edge_attr": ["antisymmetric", "no_self_loops"]}
        flow = self.make_flow(config)
        attributes, matrices = flow.graph_components, flow.matrix_properties
        self.assertEqual(matrices, {"A": ["symmetric"], "X": ["soft"],
                                    "F": ["antisymmetric", "no_self_loops"]})
        attributes["x"].clear()
        self.assertEqual(config["x"], ["soft"])
        self.assertEqual(matrices["X"], ["soft"])

    def test_invalid_component_or_property(self):
        for config in ({"X": []}, {"x": ["symmetric"]},
                       {"edge_attr": ["soft"]},
                       {"edge_index": ["symmetric", "antisymmetric"]}):
            with self.assertRaises(ValueError):
                self.make_flow(config)

    def test_configuration_requires_lists(self):
        for config in ([], {"x": "soft"}, {"edge_attr": None}):
            with self.assertRaises(TypeError):
                self.make_flow(config)

    def test_defaults_are_independent(self):
        first = self.make_flow().graph_components
        first["edge_index"].append("symmetric")
        self.assertEqual(self.make_flow().graph_components, {"edge_index": []})

    def test_feature_dimensions_are_required_only_for_declared_components(self):
        flow = GraphFlow(hidden_dim=4, num_layers=1)
        self.assertIsNone(flow.model_config["node_dim"])
        self.assertIsNone(flow.model_config["edge_dim"])
        self.assertEqual(set(flow.model(torch.zeros(3, 3), t=0.5)), {"A"})
        for component, dimension in (("x", "node_dim"), ("edge_attr", "edge_dim")):
            with self.subTest(component=component):
                with self.assertRaisesRegex(TypeError, dimension):
                    GraphFlow(graph_components={component: []})

    def test_checkpoint_roundtrip_with_optional_dimensions(self):
        for use_x, use_f in ((False, False), (True, False), (False, True), (True, True)):
            with self.subTest(X=use_x, F=use_f):
                components = {}
                if use_x:
                    components["x"] = []
                if use_f:
                    components["edge_attr"] = []
                # Extra dimensions for excluded components must not enter the checkpoint.
                flow = GraphFlow(3, 2, hidden_dim=4, num_layers=1, graph_components=components)
                self.assertEqual(flow.model_config["node_dim"], 3 if use_x else None)
                self.assertEqual(flow.model_config["edge_dim"], 2 if use_f else None)
                with tempfile.TemporaryDirectory() as directory:
                    path = Path(directory) / "model.pt"
                    flow.save(path)
                    restored = GraphFlow.load(path)
                self.assertEqual(restored.model_config, flow.model_config)
                self.assertEqual(restored.count_parameters(), flow.count_parameters())
                for name, value in flow.model.state_dict().items():
                    torch.testing.assert_close(restored.model.state_dict()[name], value)


class GraphVelocityComponentsTest(unittest.TestCase):
    def make_model(self, use_x, use_f, **kwargs):
        properties = {"A": ["symmetric"]}
        if use_x:
            properties["X"] = ["soft"]
        if use_f:
            properties["F"] = ["antisymmetric"]
        return GraphVelocityField(
            node_dim=3 if use_x else None, edge_dim=2 if use_f else None,
            hidden_dim=4, num_layers=2, matrix_properties=properties, **kwargs,
        )

    def test_forward_backward_and_permutation_equivariance(self):
        for use_x, use_f in ((False, False), (True, False), (False, True), (True, True)):
            for dtype in (torch.float32, torch.float64):
                with self.subTest(X=use_x, F=use_f, dtype=dtype):
                    torch.manual_seed(7)
                    model = self.make_model(use_x, use_f).to(dtype=dtype)
                    inputs = {"A": torch.rand(2, 5, 5, dtype=dtype, requires_grad=True)}
                    if use_x:
                        inputs["X"] = torch.rand(2, 5, 3, dtype=dtype, requires_grad=True)
                    if use_f:
                        inputs["F"] = torch.rand(2, 5, 5, 2, dtype=dtype, requires_grad=True)
                    t = torch.tensor([0.2, 0.8], dtype=dtype)
                    prediction = model(**inputs, t=t)
                    self.assertEqual(set(prediction), set(inputs))
                    for key in inputs:
                        self.assertEqual(prediction[key].shape, inputs[key].shape)
                    torch.testing.assert_close(prediction["A"], prediction["A"].transpose(1, 2))
                    if use_x:
                        torch.testing.assert_close(prediction["X"].sum(-1), torch.zeros(2, 5, dtype=dtype), atol=1e-6, rtol=0)
                    if use_f:
                        torch.testing.assert_close(prediction["F"], -prediction["F"].transpose(1, 2))

                    permutation = torch.tensor([3, 0, 4, 1, 2])
                    def permute(key, value):
                        value = value[:, permutation]
                        return value[:, :, permutation] if key in ("A", "F") else value
                    permuted = model(**{key: permute(key, value) for key, value in inputs.items()}, t=t)
                    for key in prediction:
                        torch.testing.assert_close(permuted[key], permute(key, prediction[key]))
                    single = model(**{key: value[0] for key, value in inputs.items()}, t=t[0])
                    for key in prediction:
                        torch.testing.assert_close(single[key], prediction[key][0])

                    sum(value.square().mean() for value in prediction.values()).backward()
                    for value in inputs.values():
                        self.assertIsNotNone(value.grad)
                        self.assertTrue(torch.isfinite(value.grad).all())
                    self.assertIsNotNone(next(model.time_encoder.parameters()).grad)
                    self.assertGreater(model.embeddings_storage([5, 5]), 0)

    def test_missing_modules_are_not_instantiated_and_settings_are_ignored(self):
        unused = {"node_encoder": {"activation": ["unused"]},
                  "node_head": {"hidden_dims": [0]},
                  "edge_head": {"hidden_dims": [0]}}
        model = self.make_model(False, False, mlp_kwargs=unused)
        self.assertIsNone(model.node_encoder)
        self.assertIsNone(model.node_head)
        self.assertIsNone(model.edge_head)
        self.assertEqual(model.edge_encoder[0].in_features, 1)
        self.assertFalse(any(name.startswith(("node_encoder.", "node_head.", "edge_head."))
                             for name, _ in model.named_parameters()))
        prediction = model(torch.zeros(1, 1), t=0.5)
        self.assertEqual(prediction["A"].shape, (1, 1))
        self.assertTrue(torch.isfinite(prediction["A"]).all())

    def test_forward_requires_exactly_the_enabled_features(self):
        A, X, F = torch.zeros(4, 4), torch.zeros(4, 3), torch.zeros(4, 4, 2)
        full = self.make_model(True, True)
        with self.assertRaisesRegex(ValueError, "X must be provided"):
            full(A, F=F, t=0.5)
        with self.assertRaisesRegex(ValueError, "F must be provided"):
            full(A, X=X, t=0.5)
        minimal = self.make_model(False, False)
        with self.assertRaisesRegex(ValueError, "X is not enabled"):
            minimal(A, X=X, t=0.5)
        with self.assertRaisesRegex(ValueError, "t must be specified"):
            minimal(A)
        with self.assertRaisesRegex(TypeError, "node_dim"):
            GraphVelocityField(matrix_properties={"X": []})


class ActiveComponentsPreparationTest(unittest.TestCase):
    def make_graph(self):
        return Data(
            num_nodes=3,
            edge_index=torch.tensor([[0, 1], [1, 0]]),
            x=torch.ones(3, 2, requires_grad=True),
            edge_attr=torch.tensor([[1., 2.], [-1., -2.]], requires_grad=True),
            missing_edge_index=torch.tensor([[0, 0, 1, 1, 2, 2, 2],
                                             [0, 2, 1, 2, 0, 1, 2]]),
            missing_edge_attr=torch.ones(7, 2, requires_grad=True),
            C=torch.eye(3), h=torch.full((3,), 1 / 3), pos=torch.zeros(3, 2),
        )

    def test_selection_and_extraction_in_all_four_configurations(self):
        for use_x, use_f in ((False, False), (True, False), (False, True), (True, True)):
            with self.subTest(X=use_x, F=use_f):
                graph = self.make_graph()
                config = {}
                if use_x:
                    config["x"] = []
                if use_f:
                    config["edge_attr"] = []
                _validate_training_graph(graph, "target[0]", graph_components=config)
                original_keys = set(graph.keys())
                filtered = extract_active_components(graph, config)
                expected = {"num_nodes", "edge_index", "C", "h"}
                if use_x:
                    expected.add("x")
                if use_f:
                    expected.update(("edge_attr", "missing_edge_index", "missing_edge_attr"))
                self.assertEqual(set(filtered.keys()), expected)
                self.assertEqual(set(graph.keys()), original_keys)
                for name in expected - {"num_nodes"}:
                    self.assertIs(filtered[name], graph[name])
                extracted = extract_features(filtered)
                self.assertEqual(set(extracted.keys()),
                                 {"num_nodes", "A"} | ({"x"} if use_x else set()) | ({"F"} if use_f else set()))
                self.assertEqual(extracted.A.shape, (3, 3))
                if use_f:
                    torch.testing.assert_close(extracted.F[0, 1], graph.edge_attr[0])
                    torch.testing.assert_close(extracted.F[1, 0], graph.edge_attr[1])

    def test_excluded_invalid_features_are_not_read(self):
        graph = self.make_graph()
        graph.x = "ignored"
        graph.edge_attr = "ignored"
        graph.F = torch.empty(3, 3, 2, device="meta")
        graph.missing_edge_attr = "ignored"
        _validate_training_graph(graph, "target[0]", graph_components={})
        filtered = extract_active_components(graph)
        extracted = extract_features(filtered)
        self.assertEqual(set(extracted.keys()), {"num_nodes", "A"})
        self.assertEqual(extracted.A.device.type, "cpu")
        with self.assertRaisesRegex(ValueError, "tensor attribute x"):
            _validate_training_graph(graph, "target[0]", graph_components={"x": []})
        with self.assertRaisesRegex(ValueError, "tensor attribute edge_attr"):
            _validate_training_graph(graph, "target[0]", graph_components={"edge_attr": []})

    def test_dense_representations_are_retained_only_when_selected(self):
        graph = self.make_graph()
        graph.A = torch.full((3, 3), 0.25)
        graph.F = torch.full((3, 3, 2), 7.)
        minimal = extract_active_components(graph, {})
        self.assertIs(minimal.A, graph.A)
        self.assertIsNone(getattr(minimal, "F", None))
        filtered = extract_active_components(graph, {"edge_attr": []})
        self.assertIs(filtered.F, graph.F)
        del filtered.missing_edge_index
        del filtered.missing_edge_attr
        _validate_training_graph(filtered, "target[0]", graph_components={"edge_attr": []})
        extracted = extract_features(filtered)
        torch.testing.assert_close(extracted.A, graph.A)
        torch.testing.assert_close(extracted.F, graph.F)

    def test_missing_pairs_are_checked_only_for_selected_edge_features(self):
        graph = self.make_graph()
        del graph.missing_edge_index
        del graph.missing_edge_attr
        _validate_training_graph(graph, "target[0]", graph_components={"x": []})
        with self.assertRaisesRegex(ValueError, "missing_edge_index"):
            _validate_training_graph(graph, "target[0]", graph_components={"edge_attr": []})
        _validate_training_graph(graph, "target[0]", interpolation_method="zero",
                                 graph_components={"edge_attr": []})
        filtered = extract_active_components(graph, {"edge_attr": []})
        extracted = extract_features(filtered, interpolation_method="zero")
        self.assertEqual(extracted.F.shape, (3, 3, 2))
        torch.testing.assert_close(extracted.F[0, 0], torch.zeros(2))
        self.assertIsNone(getattr(graph, "missing_edge_attr", None))

    def test_gradients_and_original_values_are_preserved(self):
        graph = self.make_graph()
        before = {name: value.detach().clone() for name, value in graph if isinstance(value, torch.Tensor)}
        filtered = extract_active_components(graph, {"x": [], "edge_attr": []})
        extracted = extract_features(filtered)
        (extracted.x.sum() + extracted.F.sum()).backward()
        for name in ("x", "edge_attr", "missing_edge_attr"):
            torch.testing.assert_close(graph[name].grad, torch.ones_like(graph[name]))
        with torch.no_grad():
            extracted.x.zero_()
            extracted.F.zero_()
        for name, value in before.items():
            torch.testing.assert_close(graph[name], value)

    def test_empty_connectivity_and_invalid_attribute_shapes(self):
        graph = Data(num_nodes=1, C=torch.zeros(1, 1), edge_index=torch.empty(2, 0, dtype=torch.long),
                     x=torch.ones(1, 2), edge_attr=torch.empty(0, 2),
                     missing_edge_index=torch.tensor([[0], [0]]), missing_edge_attr=torch.ones(1, 2))
        config = {"x": [], "edge_attr": []}
        _validate_training_graph(graph, "target[0]", graph_components=config)
        extracted = extract_features(extract_active_components(graph, config))
        self.assertEqual(extracted.A.item(), 0)
        self.assertEqual(extracted.F.shape, (1, 1, 2))
        graph.edge_attr = torch.ones(1, 2)
        with self.assertRaisesRegex(ValueError, "edge_attr must have shape"):
            _validate_training_graph(graph, "target[0]", graph_components=config)
        del graph.edge_index
        with self.assertRaisesRegex(ValueError, "tensor attribute edge_index"):
            _validate_training_graph(graph, "target[0]", graph_components={})


class OptionalFeaturesCouplingTest(unittest.TestCase):
    def make_graph(self, n, empty=False, dtype=torch.float64):
        edges = (torch.empty(2, 0, dtype=torch.long) if empty else
                 torch.tensor([(i, j) for i in range(n) for j in range(n) if abs(i - j) == 1]).T)
        candidates = torch.cartesian_prod(torch.arange(n), torch.arange(n)).T
        missing = candidates[:, ~torch.isin(candidates[0] * n + candidates[1], edges[0] * n + edges[1])]
        adjacency = torch.zeros(n, n, dtype=dtype)
        adjacency[edges[0], edges[1]] = 1
        values = torch.linspace(0.2, 0.8, n, dtype=dtype)
        return Data(num_nodes=n, edge_index=edges, C=adjacency,
                    x=torch.stack((values, 1 - values), dim=-1),
                    edge_attr=torch.arange(1, edges.shape[1] + 1, dtype=dtype)[:, None],
                    missing_edge_index=missing,
                    missing_edge_attr=torch.full((missing.shape[1], 1), 3., dtype=dtype))

    def test_training_selects_structural_alpha_only_without_node_features(self):
        # Isolate matching-option selection from the subsequent training stages.
        class MatchingReached(Exception):
            pass
        for use_x, use_f in ((False, False), (True, False), (False, True), (True, True)):
            for requested in (None, 0.35, 1.0):
                with self.subTest(X=use_x, F=use_f, alpha=requested):
                    config = {}
                    if use_x:
                        config["x"] = []
                    if use_f:
                        config["edge_attr"] = []
                    flow = GraphFlow(2, 1, hidden_dim=4, num_layers=1, graph_components=config)
                    kwargs = {} if requested is None else {"alpha": requested}
                    with patch("graphtools._flow_matching.training.hungarian_coupling", side_effect=MatchingReached) as matching:
                        with self.assertRaises(MatchingReached):
                            flow.transform([self.make_graph(3)], [self.make_graph(4)],
                                           epochs=1, batch_size=1, hungarian_kwargs=kwargs)
                    self.assertEqual(kwargs, {} if requested is None else {"alpha": requested})
                    actual = matching.call_args.kwargs
                    if not use_x:
                        self.assertEqual(actual["alpha"], 1.0)
                    elif requested is None:
                        self.assertNotIn("alpha", actual)
                    else:
                        self.assertEqual(actual["alpha"], requested)

    def test_real_coupling_and_alignment_with_variable_sizes(self):
        for use_x, use_f in ((False, False), (True, False), (False, True), (True, True)):
            for dtype in (torch.float32, torch.float64):
                with self.subTest(X=use_x, F=use_f, dtype=dtype):
                    originals = [self.make_graph(4, dtype=dtype), self.make_graph(3, empty=True, dtype=dtype),
                                 self.make_graph(5, dtype=dtype), self.make_graph(2, empty=True, dtype=dtype)]
                    originals[0].h = torch.tensor([0.5, 0., 0.25, 0.25], dtype=dtype)
                    originals[2].h = torch.tensor([0.25, 0., 0.25, 0.25, 0.25], dtype=dtype)
                    snapshots = [g.clone() for g in originals]
                    config = {}
                    if use_x:
                        config["x"] = []
                    if use_f:
                        config["edge_attr"] = []
                    filtered = [extract_active_components(g, config) for g in originals]
                    alpha = 0.35 if use_x else 1.0
                    W, info = hungarian_coupling(
                        filtered[:2], filtered[2:], alpha=alpha, feature_type="soft", device="cpu",
                        reg=1., max_iter=12, max_iter_inner=100, tol=0., tol_inner=1e-7,
                        return_node_couplings=True, verbose=False,
                    )
                    self.assertEqual(sorted(info["assignment"].tolist()), [0, 1])
                    torch.testing.assert_close(W.sum(0), torch.full((2,), 0.5, dtype=dtype))
                    self.assertTrue(torch.isfinite(info["C"]).all())
                    prepared = [extract_features(g) for g in filtered]
                    for i, j in enumerate(info["assignment"].tolist()):
                        source, target = filtered[i], filtered[2 + j]
                        T = info["node_couplings"][i]
                        self.assertEqual(T.shape, (source.num_nodes, target.num_nodes))
                        for dim, graph in ((1, source), (0, target)):
                            mass = getattr(graph, "h", None)
                            mass = torch.full((graph.num_nodes,), 1 / graph.num_nodes, dtype=dtype) if mass is None else mass
                            torch.testing.assert_close(T.sum(dim), mass, atol=2e-6, rtol=2e-6)
                        for exclude in (False, True):
                            aligned, removed = align_graphs(prepared[i], prepared[2 + j], T,
                                                             exclude_missing_edges=exclude)
                            expected_keys = {"num_nodes", "A"} | ({"x"} if use_x else set()) | ({"F"} if use_f else set())
                            self.assertEqual(set(aligned.keys()), expected_keys)
                            active = T.sum(1) > 0
                            self.assertEqual(removed.tolist(), torch.where(~active)[0].tolist())
                            R = T[active] / T[active].sum(1, keepdim=True)
                            dense_target = prepared[2 + j]
                            dense_A = dense_target.A.to(R)
                            expected_A = R @ dense_A @ R.T
                            torch.testing.assert_close(aligned.A, expected_A)
                            if use_x:
                                torch.testing.assert_close(aligned.x, R @ dense_target.x.to(R))
                            if use_f:
                                values = dense_target.F.to(R)
                                values = values * dense_A[..., None] if exclude else values
                                expected_F = torch.einsum("ia,abk,jb->ijk", R, values, R)
                                if exclude:
                                    supported = expected_A > 0
                                    denominator = torch.where(supported, expected_A, torch.ones_like(expected_A))
                                    expected_F = (expected_F / denominator[..., None]).masked_fill(~supported[..., None], 0)
                                torch.testing.assert_close(aligned.F, expected_F)
                            self.assertTrue(all(torch.isfinite(v).all() for _, v in aligned if isinstance(v, torch.Tensor)))
                    for graph, saved in zip(originals, snapshots):
                        self.assertEqual(set(graph.keys()), set(saved.keys()))
                        for name, value in saved:
                            if isinstance(value, torch.Tensor):
                                torch.testing.assert_close(graph[name], value, atol=0, rtol=0)

    def test_structural_preparation_ignores_node_features(self):
        graph = self.make_graph(3)
        graph.x = "must not be read"
        prepared = prepare_graph_fgw(graph, alpha=1., device="cpu")
        self.assertIsNone(prepared["x"])
        groups = prepare_graphs_fgw([graph], alpha=1., device="cpu", dtype=torch.float64)
        self.assertIsNone(groups[3]["x"])

    def test_alignment_with_empty_single_node_target_and_backward(self):
        for use_x, use_f in ((False, False), (True, False), (False, True), (True, True)):
            for exclude in (False, True):
                with self.subTest(X=use_x, F=use_f, exclude=exclude):
                    config = {}
                    if use_x:
                        config["x"] = []
                    if use_f:
                        config["edge_attr"] = []
                    target = extract_features(extract_active_components(self.make_graph(1, empty=True), config))
                    for name in ("A", "x", "F"):
                        value = getattr(target, name, None)
                        if value is not None:
                            value.requires_grad_(True)
                    T = torch.tensor([[0.], [0.4], [0.6]], dtype=torch.float64, requires_grad=True)
                    source = Data(num_nodes=3)
                    aligned, removed = align_graphs(source, target, T, exclude_missing_edges=exclude)
                    self.assertEqual(removed.tolist(), [0])
                    self.assertEqual(aligned.num_nodes, 2)
                    self.assertEqual(aligned.A.count_nonzero(), 0)
                    if use_f:
                        torch.testing.assert_close(aligned.F, torch.full((2, 2, 1), 0. if exclude else 3., dtype=torch.float64))
                    sum(value.sum() for _, value in aligned if isinstance(value, torch.Tensor)).backward()
                    self.assertTrue(torch.isfinite(T.grad).all())
                    torch.testing.assert_close(T.grad[0], torch.zeros(1, dtype=torch.float64))
                    with self.assertRaisesRegex(ValueError, "at least one source row"):
                        align_graphs(source, target, torch.zeros_like(T), exclude_missing_edges=exclude)


class OptionalComponentsGroupingTest(unittest.TestCase):
    def test_grouping_order_storage_and_gradients(self):
        for use_x, use_f in ((False, False), (True, False), (False, True), (True, True)):
            for sizes in ([1], [3, 3], [4, 2, 4, 3, 2]):
                for dtype in (torch.float32, torch.float64):
                    for resolve in (resolve_sizes, resolve_sizes_no_padding):
                        with self.subTest(X=use_x, F=use_f, sizes=sizes, dtype=dtype, resolve=resolve.__name__):
                            components = {"A": "A"}
                            if use_x:
                                components["X"] = "x"
                            if use_f:
                                components["F"] = "F"
                            def graph(n, value):
                                attributes = {"A": torch.full((n, n), float(value), dtype=dtype, requires_grad=True)}
                                if use_x:
                                    attributes["x"] = torch.full((n, 2), float(value), dtype=dtype, requires_grad=True)
                                if use_f:
                                    attributes["F"] = torch.full((n, n, 3), float(value), dtype=dtype, requires_grad=True)
                                return Data(**attributes)
                            source = [graph(n, i) for i, n in enumerate(sizes)]
                            target = [graph(n, 10 + i) for i, n in enumerate(sizes)]
                            snapshots = [g.clone() for g in source + target]
                            left, right = resolve(source, target)
                            self.assertIsInstance(left, list)
                            self.assertIsInstance(right, list)
                            self.assertEqual(len(left), len(set(sizes)))
                            self.assertEqual(len(right), len(left))
                            for n, a, b in zip(sorted(set(sizes)), left, right):
                                indices = [i for i, size in enumerate(sizes) if size == n]
                                self.assertEqual(tuple(a), tuple(components))
                                self.assertEqual(tuple(b), tuple(components))
                                for key, attribute in components.items():
                                    torch.testing.assert_close(a[key], torch.stack([source[i][attribute] for i in indices]))
                                    torch.testing.assert_close(b[key], torch.stack([target[i][attribute] for i in indices]))
                                    self.assertEqual(a[key].dtype, dtype)
                                    self.assertEqual(a[key].device, source[0][attribute].device)
                            sum(value.sum() for group in left + right for value in group.values()).backward()
                            with torch.no_grad():
                                for group in left + right:
                                    for value in group.values():
                                        value.zero_()
                            for original, saved in zip(source + target, snapshots):
                                for attribute in components.values():
                                    torch.testing.assert_close(original[attribute], saved[attribute])
                                    torch.testing.assert_close(original[attribute].grad, torch.ones_like(original[attribute]))

    def test_lists_must_be_nonempty_and_have_equal_lengths(self):
        graph = Data(A=torch.zeros(2, 2))
        for resolve in (resolve_sizes, resolve_sizes_no_padding):
            for source, target in (([], []), ([graph], []), ([], [graph]), ([graph], [graph, graph])):
                with self.assertRaisesRegex(ValueError, "nonempty lists of equal length"):
                    resolve(source, target)


class OptionalComponentsLossTest(unittest.TestCase):
    def components(self, use_x, use_f):
        shapes = {"A": (3, 2, 2)}
        if use_x:
            shapes["X"] = (3, 2, 3)
        if use_f:
            shapes["F"] = (3, 2, 2, 2)
        return shapes

    def test_flow_matching_values_reductions_and_analytic_gradients(self):
        weights = {"A": 2.5, "X": 0.75, "F": 1.2}
        offsets = {"A": 0., "X": 0.2, "F": 0.4}
        for use_x, use_f in ((False, False), (True, False), (False, True), (True, True)):
            for dtype in (torch.float32, torch.float64):
                for reduction in ("mean", "sum", "none"):
                    with self.subTest(X=use_x, F=use_f, dtype=dtype, reduction=reduction):
                        shapes = self.components(use_x, use_f)
                        prediction, target, differences = {}, {}, {}
                        expected = torch.zeros(3, dtype=dtype)
                        for key, shape in shapes.items():
                            delta = torch.arange(1, 4, dtype=dtype) + offsets[key]
                            differences[key] = delta
                            target[key] = torch.full(shape, 0.25, dtype=dtype)
                            prediction[key] = (target[key] + delta.reshape(3, *([1] * (len(shape) - 1)))).requires_grad_()
                            expected += weights[key] * delta.square()
                        loss = flow_matching_loss(prediction, target, reduction=reduction,
                                                  **{f"lambda_{key}": value for key, value in weights.items()})
                        wanted = expected if reduction == "none" else expected.mean() if reduction == "mean" else expected.sum()
                        torch.testing.assert_close(loss, wanted)
                        loss.sum().backward()
                        for key, shape in shapes.items():
                            gradient = 2 * weights[key] * differences[key] / prediction[key][0].numel()
                            if reduction == "mean":
                                gradient /= 3
                            gradient = gradient.reshape(3, *([1] * (len(shape) - 1))).expand(shape)
                            torch.testing.assert_close(prediction[key].grad, gradient)

    def test_endpoint_values_and_relation_to_linear_flow_matching(self):
        weights = {"A": 2.5, "X": 0.75, "F": 1.2}
        for use_x, use_f in ((False, False), (True, False), (False, True), (True, True)):
            for dtype in (torch.float32, torch.float64):
                for t_value in (0.25, [0., 0.4, 1.]):
                    for reduction in ("mean", "sum", "none"):
                        with self.subTest(X=use_x, F=use_f, dtype=dtype, t=t_value, reduction=reduction):
                            shapes = self.components(use_x, use_f)
                            t = torch.as_tensor(t_value, dtype=dtype)
                            times = t.expand(3) if t.ndim == 0 else t
                            prediction, state, target, truth = {}, {}, {}, {}
                            for key, shape in shapes.items():
                                broadcast = times.reshape(3, *([1] * (len(shape) - 1)))
                                target[key] = torch.full(shape, 2., dtype=dtype)
                                state[key] = (broadcast * target[key]).requires_grad_()
                                truth[key] = target[key]
                                prediction[key] = (truth[key] + 1).requires_grad_()
                            loss = endpoint_loss(prediction, state, target, t, reduction=reduction,
                                                 **{f"lambda_{key}": value for key, value in weights.items()})
                            expected = (1 - times).square() * sum(weights[key] for key in shapes)
                            wanted = expected if reduction == "none" else expected.mean() if reduction == "mean" else expected.sum()
                            torch.testing.assert_close(loss, wanted)
                            fm_per_graph = flow_matching_loss(prediction, truth, reduction="none",
                                                             **{f"lambda_{key}": value for key, value in weights.items()})
                            torch.testing.assert_close(expected, (1 - times).square() * fm_per_graph)
                            loss.sum().backward()
                            for key, shape in shapes.items():
                                scale = 2 * weights[key] / prediction[key][0].numel() / (3 if reduction == "mean" else 1)
                                expected_gradient = (scale * (1 - times).square()).reshape(3, *([1] * (len(shape) - 1))).expand(shape)
                                torch.testing.assert_close(prediction[key].grad, expected_gradient)
                                self.assertTrue(torch.isfinite(state[key].grad).all())

    def test_inactive_weights_are_ignored_and_combination_is_unchanged(self):
        prediction = {"A": torch.ones(2, 3, 3, requires_grad=True)}
        target = {"A": torch.zeros(2, 3, 3)}
        loss = flow_matching_loss(prediction, target, lambda_X=float("nan"), lambda_F=float("nan"))
        self.assertEqual(loss.item(), 1.)
        terminal = endpoint_loss(prediction, target, target, 0.5,
                                 lambda_X=float("nan"), lambda_F=float("nan"))
        self.assertEqual(terminal.item(), 0.25)
        combined = combine_losses({"flow_matching": loss, "endpoint": terminal}, {"endpoint": 2.})
        self.assertEqual(combined.item(), 1.5)
        combined.backward()
        self.assertTrue(torch.isfinite(prediction["A"].grad).all())

    def test_inconsistent_component_sets_and_shapes_are_rejected(self):
        A, X = torch.zeros(2, 3, 3), torch.zeros(2, 3, 2)
        for prediction, target in (({}, {}), ({"A": A, "X": X}, {"A": A}),
                                    ({"A": A}, {"A": A, "X": X}), ({"unknown": A}, {"unknown": A})):
            with self.assertRaises(ValueError):
                flow_matching_loss(prediction, target)
        for prediction, state, target in (({}, {}, {}),
                                          ({"A": A, "X": X}, {"A": A}, {"A": A, "X": X}),
                                          ({"A": A}, {"A": A}, {"A": A, "X": X})):
            with self.assertRaises(ValueError):
                endpoint_loss(prediction, state, target, 0.5)
        with self.assertRaisesRegex(ValueError, "matching batched"):
            flow_matching_loss({"A": A}, {"A": torch.zeros(2, 4, 4)})
        with self.assertRaisesRegex(ValueError, "same batch size"):
            data = {"A": A, "X": torch.zeros(3, 3, 2)}
            flow_matching_loss(data, data)
        with self.assertRaisesRegex(ValueError, "nonempty"):
            flow_matching_loss({"A": torch.empty(0, 3, 3)}, {"A": torch.empty(0, 3, 3)})

    def test_numerical_gradients_in_all_four_configurations(self):
        for use_x, use_f in ((False, False), (True, False), (False, True), (True, True)):
            shapes = {"A": (2, 2, 2)}
            if use_x:
                shapes["X"] = (2, 2, 2)
            if use_f:
                shapes["F"] = (2, 2, 2, 1)
            prediction = tuple(torch.randn(shape, dtype=torch.float64, requires_grad=True) for shape in shapes.values())
            state = {key: torch.randn(shape, dtype=torch.float64) for key, shape in shapes.items()}
            target = {key: torch.randn(shape, dtype=torch.float64) for key, shape in shapes.items()}
            times = torch.tensor([0.2, 0.8], dtype=torch.float64)
            def fm(*values):
                return flow_matching_loss(dict(zip(shapes, values)), target)
            def endpoint(*values):
                return endpoint_loss(dict(zip(shapes, values)), state, target, times)
            self.assertTrue(torch.autograd.gradcheck(fm, prediction))
            self.assertTrue(torch.autograd.gradcheck(endpoint, prediction))


class OptionalComponentsTrainingTest(unittest.TestCase):
    def make_graph(self, n, empty=False):
        graph = sampling.graphon(
            n, structure_kwargs={"p": 0. if empty else 0.5},
            node_states="soft", node_state_kwargs={"K": 2},
            edge_states="continuous", edge_states_kwargs={"d": 1},
            interpolation_method="fill",
        )
        graph.C = torch.zeros(n, n)
        graph.C[graph.edge_index[0], graph.edge_index[1]] = 1
        return graph

    def options(self, beta=0.):
        return {
            "hungarian_kwargs": {"alpha": 0.35, "reg": 1., "max_iter": 4,
                                 "max_iter_inner": 50, "pair_batch_size": 2},
            "alignment_kwargs": {"exclude_missing_edges": False},
            "loss_kwargs": {"beta_endpoint": beta},
            "batch_kwargs": {"shuffle": False},
            "grad_clip": 1.,
        }

    def test_real_training_in_all_modes_and_component_configurations(self):
        for use_x, use_f in ((False, False), (True, False), (False, True), (True, True)):
            for mode in ("fixed", "online_graphon", "online_spatial"):
                for dtype in (torch.float32, torch.float64):
                    for beta in (0., 0.4):
                        with self.subTest(X=use_x, F=use_f, mode=mode, dtype=dtype, endpoint=beta):
                            torch.manual_seed(7)
                            config = {"edge_index": ["symmetric"]}
                            if use_x:
                                config["x"] = ["soft"]
                            if use_f:
                                config["edge_attr"] = ["symmetric"]
                            flow = GraphFlow(2 if use_x else None, 1 if use_f else None,
                                             hidden_dim=4, num_layers=1, dtype=dtype,
                                             graph_components=config)
                            targets = [self.make_graph(n, empty=(n == 3)) for n in (3, 4, 5)]
                            originals = [g.clone() for g in targets]
                            if mode == "fixed":
                                source = [self.make_graph(n) for n in (2, 4)]
                                originals_source = [g.clone() for g in source]
                            else:
                                source = {"n": {"start": 3, "end": 5, "step": 1}, "sampling": {
                                    "structure": "random" if mode == "online_graphon" else "voronoi",
                                    "positions": "square" if mode == "online_spatial" else None,
                                    "node_states": "soft", "node_state_kwargs": {"K": 2},
                                    "edge_states": "continuous", "edge_states_kwargs": {"d": 1},
                                    "interpolation_method": "fill",
                                }}
                                originals_source = deepcopy(source)
                            weights = [p.detach().clone() for p in flow.model.parameters()]
                            sampler_name = "spatial_graph" if mode == "online_spatial" else "graphon"
                            samples = []
                            original_sampler = getattr(training, sampler_name)
                            def sampler(**kwargs):
                                self.assertEqual(kwargs["node_states"], "soft" if use_x else None)
                                self.assertEqual(kwargs["edge_states"], "continuous" if use_f else None)
                                if not use_x:
                                    self.assertEqual(kwargs["node_state_kwargs"], {})
                                if not use_f:
                                    self.assertIsNone(kwargs["interpolation_method"])
                                    self.assertEqual(kwargs["edge_states_kwargs"], {})
                                graph = original_sampler(**kwargs)
                                samples.append(graph)
                                return graph
                            with patch.object(training, sampler_name, side_effect=sampler):
                                records = (flow.transform(source, targets, epochs=2, batch_size=2, **self.options(beta))
                                           if mode == "fixed" else
                                           flow.fit(source, targets, epochs=2, batch_size=2, **self.options(beta)))
                            self.assertEqual([r["epoch"] for r in records], [1, 2])
                            for record in records:
                                self.assertTrue(all(torch.isfinite(torch.tensor(record[k])) for k in ("total", "flow_matching", "endpoint")))
                                self.assertAlmostEqual(record["total"], record["flow_matching"] + beta * record["endpoint"], places=5)
                            self.assertTrue(any(not torch.equal(p, q) for p, q in zip(flow.model.parameters(), weights)))
                            self.assertTrue(all(torch.isfinite(p).all() for p in flow.model.parameters()))
                            if mode != "fixed":
                                self.assertEqual(len(samples), 6)
                                self.assertEqual(len({id(g) for g in samples}), 6)
                                self.assertEqual(source, originals_source)
                            else:
                                for g, saved in zip(source, originals_source):
                                    for name, value in saved:
                                        if isinstance(value, torch.Tensor):
                                            torch.testing.assert_close(g[name], value, atol=0, rtol=0)
                            for g, saved in zip(targets, originals):
                                self.assertEqual(set(g.keys()), set(saved.keys()))
                                for name, value in saved:
                                    if isinstance(value, torch.Tensor):
                                        torch.testing.assert_close(g[name], value, atol=0, rtol=0)

    def test_training_with_no_extra_attributes_and_single_node_sources(self):
        for use_x, use_f in ((False, False), (True, False), (False, True), (True, True)):
            with self.subTest(X=use_x, F=use_f):
                config = {}
                if use_x:
                    config["x"] = []
                if use_f:
                    config["edge_attr"] = []
                source = [extract_active_components(self.make_graph(1, empty=True), config)]
                targets = [extract_active_components(self.make_graph(n, empty=True), config) for n in (1, 3)]
                flow = GraphFlow(2 if use_x else None, 1 if use_f else None,
                                 hidden_dim=4, num_layers=1, graph_components=config)
                records = flow.transform(source, targets, epochs=1, batch_size=2, **self.options(0.5))
                self.assertEqual(len(records), 1)
                self.assertTrue(torch.isfinite(torch.tensor(records[0]["total"])))

    def test_removed_source_nodes_and_subgroup_gradient_accumulation(self):
        for use_x, use_f in ((False, False), (True, False), (False, True), (True, True)):
            with self.subTest(X=use_x, F=use_f):
                config = {}
                if use_x:
                    config["x"] = []
                if use_f:
                    config["edge_attr"] = []
                flow = GraphFlow(2, 1, hidden_dim=4, num_layers=1, graph_components=config)
                source, targets = [self.make_graph(3)], [self.make_graph(4), self.make_graph(2)]
                before = source[0].clone()
                seen = []
                original_forward = flow.model.forward
                def forward(**kwargs):
                    seen.append(kwargs["A"].shape[1])
                    self.assertEqual("X" in kwargs, use_x)
                    self.assertEqual("F" in kwargs, use_f)
                    return original_forward(**kwargs)
                def matching(first, second, **kwargs):
                    plans = [torch.full((3, target.num_nodes), 1 / (3 * target.num_nodes)) for target in second]
                    plans[0][1] = 0
                    return torch.eye(2), {"assignment": torch.arange(2), "node_couplings": plans}
                original_step = flow.optimizer.step
                steps = []
                def step(*args, **kwargs):
                    self.assertEqual(seen, [2, 3])
                    steps.append(1)
                    return original_step(*args, **kwargs)
                output = io.StringIO()
                with patch.object(training, "hungarian_coupling", side_effect=matching), \
                     patch.object(flow.model, "forward", side_effect=forward), \
                     patch.object(flow.optimizer, "step", side_effect=step), \
                     contextlib.redirect_stdout(output):
                    records = flow.transform(source, targets, epochs=1, batch_size=2, **self.options(0.5))
                self.assertEqual(steps, [1])
                self.assertEqual(len(records), 1)
                self.assertIn("1/3 source nodes", output.getvalue())
                for name, value in before:
                    if isinstance(value, torch.Tensor):
                        torch.testing.assert_close(source[0][name], value)

    def test_ignored_input_features_and_settings_do_not_enter_training(self):
        graph = self.make_graph(3)
        graph.x = "ignored"
        graph.edge_attr = "ignored"
        graph.F = torch.empty(3, 3, 1, device="meta")
        graph.missing_edge_attr = "ignored"
        flow = GraphFlow(hidden_dim=4, num_layers=1)
        history = flow.transform([graph], [graph], epochs=1, batch_size=1, **self.options())
        self.assertEqual(len(history), 1)
        self.assertEqual(graph.x, "ignored")
        self.assertEqual(graph.F.device.type, "meta")
        source = {"n": {"start": 3, "end": 3, "step": 1}, "sampling": {
            "node_states": "unused", "node_state_kwargs": "unused",
            "edge_states": "unused", "edge_states_kwargs": "unused", "interpolation_method": "unused",
        }}
        history = flow.fit(source, [graph], epochs=1, batch_size=1, **self.options())
        self.assertEqual(history[0]["epoch"], 2)
        self.assertEqual(source["sampling"]["node_states"], "unused")

    def test_effective_feature_widths_are_checked_before_matching(self):
        graph = self.make_graph(3)
        cases = [({"x": []}, 3, None, {}, "node_dim=3"),
                 ({"edge_attr": []}, None, 2, {}, "edge_dim=2")]
        for config, node_dim, edge_dim, extraction, message in cases:
            flow = GraphFlow(node_dim, edge_dim, hidden_dim=4, num_layers=1, graph_components=config)
            with patch.object(training, "hungarian_coupling", side_effect=AssertionError("Matching should not run")):
                with self.assertRaisesRegex(ValueError, message):
                    flow.transform([graph], [graph], epochs=1, batch_size=1, feature_extraction_kwargs=extraction)

    def test_discrete_imputation_and_checkpoint_continuation(self):
        targets = [self.make_graph(3), self.make_graph(4)]
        for graph in targets:
            del graph.missing_edge_index
            del graph.missing_edge_attr
        flow = GraphFlow(edge_dim=2, hidden_dim=4, num_layers=1, graph_components={"edge_attr": []})
        source = {"n": {"start": 3, "end": 3, "step": 1}, "sampling": {
            "edge_states": "continuous", "edge_states_kwargs": {"d": 1}, "interpolation_method": "discrete",
        }}
        options = self.options(0.5)
        options["feature_extraction_kwargs"] = {"interpolation_method": "discrete"}
        records = flow.fit(source, targets, epochs=1, batch_size=2, **options)
        self.assertEqual(len(records), 1)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trained.pt"
            flow.save(path)
            restored = GraphFlow.load(path)
        self.assertEqual(restored.epochs_trained, 1)
        for name, value in flow.model.state_dict().items():
            torch.testing.assert_close(restored.model.state_dict()[name], value)
        for a, b in zip(flow.model.parameters(), restored.model.parameters()):
            for key, value in flow.optimizer.state[a].items():
                if isinstance(value, torch.Tensor):
                    torch.testing.assert_close(restored.optimizer.state[b][key], value)
        more = restored.fit(source, targets, epochs=1, batch_size=2, **options)
        self.assertEqual(more[0]["epoch"], 2)
        for graph in targets:
            self.assertIsNone(getattr(graph, "missing_edge_attr", None))


if __name__ == "__main__":
    unittest.main()
