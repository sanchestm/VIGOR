"""PCSF weights/forest fixes and the grounded-circuit model."""
import numpy as np
import pandas as pd
import pytest

from vigor.network import (degree_preserving_rewire, edge_costs_from_evidence, edge_table_to_csr,
                           extract_circuit_modules, grounded_circuit, pcsf_stability,
                           prize_collecting_steiner_forest)
from vigor.network.pcsf import _prepare_edges, _transform_prizes


def test_zero_prizes_stay_zero_in_every_mode():
    p = pd.Series({"a": 0.0, "b": 0.0, "c": 0.0, "d": 0.02, "e": 0.5, "f": 0.99})
    for mode in ("none", "cap", "softplus_cap", "log1p", "logbf", "logodds"):
        out, meta = _transform_prizes(p, mode)
        assert (out[["a", "b", "c"]] == 0).all(), mode
        # logodds keeps only PIPs above 1/2 (logit > tau = 0): just "f".
        assert meta["n_terminals"] == (1 if mode == "logodds" else 3), mode
    out, _ = _transform_prizes(p, "cap")
    # Ratios among positives are kept below the cap (no saturation to a constant).
    assert out["e"] / out["d"] == pytest.approx(25.0)
    lo, _ = _transform_prizes(p, "logodds", tau=0.0)
    assert lo["d"] == 0.0 and lo["f"] == pytest.approx(np.log(0.99 / 0.01))
    lb, _ = _transform_prizes(pd.Series({"x": 3.0, "y": 1.0}), "logbf", beta=2.0, tau=2.0)
    assert lb["x"] == pytest.approx(2.0) and lb["y"] == 0.0


def test_csr_does_not_sum_duplicate_or_reversed_edges():
    e = pd.DataFrame({"source": ["a", "b", "a"], "target": ["b", "a", "c"], "cost": [1.0, 1.0, 2.0]})
    A, nodes, idx = edge_table_to_csr(e)
    assert A[idx["a"], idx["b"]] == 1.0 and A[idx["b"], idx["a"]] == 1.0
    W, _, idx = edge_table_to_csr(e.assign(cost=[0.2, 0.9, 1.0]), duplicates="max")
    assert W[idx["a"], idx["b"]] == 0.9


def test_rewire_preserves_degrees_and_costs_without_nan():
    rng = np.random.default_rng(1)
    n = 30
    pairs = {tuple(sorted(rng.choice(n, 2, replace=False))) for _ in range(80)}
    e = pd.DataFrame([{"source": f"g{a:02d}", "target": f"g{b:02d}", "cost": float(rng.uniform(.1, 2))}
                      for a, b in pairs])
    out, done = degree_preserving_rewire(e, random_state=3)
    assert done > 0 and out.cost.notna().all()
    np.testing.assert_allclose(np.sort(out.cost), np.sort(e.cost))
    deg = lambda d: pd.concat([d.source, d.target]).value_counts().sort_index()
    pd.testing.assert_series_equal(deg(out), deg(e), check_names=False)
    assert not (out.source == out.target).any()
    assert not out[["source", "target"]].duplicated().any()


def test_noisy_or_evidence_and_degree_penalty():
    e = pd.DataFrame({"source": ["a", "b"], "target": ["b", "a"], "confidence": [0.5, 0.5],
                      "type": ["ppi", "coexp"]})
    g = edge_costs_from_evidence(e)
    assert len(g) == 1 and g.confidence.iloc[0] == pytest.approx(0.75)
    assert g.cost.iloc[0] == pytest.approx(-np.log(0.75))
    g2 = edge_costs_from_evidence(e, type_weights={"coexp": 0.0})
    assert g2.confidence.iloc[0] == pytest.approx(1.0)
    hub = pd.DataFrame({"source": ["h"] * 4, "target": list("wxyz"), "cost": 1.0})
    d = _prepare_edges(hub, degree_penalty=1.0)
    assert np.allclose(d.cost, 1.0 + 0.5 * np.log(4))


def test_virtual_root_makes_a_forest_with_greedy():
    edges = pd.DataFrame({"source": ["a", "b"], "target": ["g", "g"], "cost": [5.0, 5.0]})
    prizes = pd.Series({"a": 3.0, "b": 3.0, "g": 0.0})
    tree = prize_collecting_steiner_forest(edges, prizes, method="greedy", prize_transform="none")
    assert tree.metadata["n_trees"] == 1 and len(tree.nodes) == 1
    forest = prize_collecting_steiner_forest(edges, prizes, method="greedy", prize_transform="none", omega=1.0)
    assert forest.metadata["n_trees"] == 2 and set(forest.nodes.node) == {"a", "b"}
    assert forest.objective == pytest.approx(6.0)
    assert forest.metadata["rooted_objective"] == pytest.approx(4.0)


def test_stability_never_creates_terminals_from_zero_prizes():
    edges = pd.DataFrame({"source": ["a", "g1", "g2"], "target": ["g1", "g2", "b"], "cost": [.2, .2, .2]})
    prizes = pd.Series({"a": 1.0, "b": 1.0, "g1": 0.0, "g2": 0.0, "z": 0.0})
    st = pcsf_stability(edges, prizes, n_boot=20, method="greedy", prize_noise=.5, edge_noise=.3)
    assert "z" not in st["node_frequency"].index
    assert st["kind"] == "robustness_not_null"


def _toy_circuit(**kw):
    genes = pd.DataFrame({"source": ["A", "B", "C", "D", "E"], "target": ["B", "C", "D", "E", "F"],
                          "confidence": [.9, .9, .2, .9, .9]})
    loci = pd.DataFrame({"source": ["L1", "L1", "L2"], "target": ["A", "B", "F"],
                         "p_gene_given_locus": [.6, .3, 1.0]})
    src = pd.Series({"L1": .9, "L2": .8})
    return grounded_circuit(genes, loci, src, **kw)


def test_circuit_conserves_signal_and_matches_dense_solve():
    r = _toy_circuit(q0=.3, leak=.1)
    b = r.budget
    np.testing.assert_allclose(b.credited + b.lost, 1.0, atol=1e-8)
    np.testing.assert_allclose(r.transfer.sum(axis=0).to_numpy(), b.credited.to_numpy(), atol=1e-10)
    assert r.metadata["relative_residual"] < 1e-8 and r.metadata["conservation_error"] < 1e-8
    assert (r.transfer.to_numpy() >= -1e-12).all()
    # Every gene gets credit from both loci; mean hops is positive.
    assert (r.budget.mean_hops > 0).all()


def test_hub_leak_lowers_hub_credit_and_sinks_collect():
    leaves = [f"x{i}" for i in range(8)]
    genes = pd.DataFrame({"source": ["H"] * 8 + ["x0"], "target": leaves + ["y"], "confidence": .8})
    loci = pd.DataFrame({"source": ["L1", "L2"], "target": ["x1", "x5"], "p_gene_given_locus": [1.0, 1.0]})
    src = pd.Series({"L1": 1.0, "L2": 1.0})
    base = grounded_circuit(genes, loci, src, q0=.3)
    hub = grounded_circuit(genes, loci, src, q0=.3, hub_leak=1.0)
    assert hub.nodes.loc["H", "credit"] < base.nodes.loc["H", "credit"]
    assert hub.metadata["share_lost"] > base.metadata["share_lost"] == pytest.approx(0.0, abs=1e-12)
    sink = grounded_circuit(genes, loci, src, q0=.3, collection_sinks=["y"])
    assert sink.nodes.loc["y", "collected"] > 0 and sink.metadata["share_collected"] > 0


def test_modules_need_two_independent_loci():
    a = [f"a{i}" for i in range(5)]
    b = [f"b{i}" for i in range(5)]
    rows = [(u, v) for grp in (a, b) for i, u in enumerate(grp) for v in grp[i + 1:]] + [("a0", "b0")]
    genes = pd.DataFrame(rows, columns=["source", "target"]).assign(confidence=.9)
    genes.loc[genes.index[-1], "confidence"] = .05
    loci = pd.DataFrame({"source": ["L1", "L2", "L3", "L4"], "target": ["a2", "a3", "b2", "b3"],
                         "p_gene_given_locus": 1.0})
    src = pd.Series({"L1": 1.0, "L2": 1.0, "L3": 1.0, "L4": 1.0})
    r = grounded_circuit(genes, loci, src, q0=.3)
    mods = extract_circuit_modules(r, min_cluster_size=3, min_loci=2)
    assert len(mods) >= 1
    assert (mods.n_independent_loci >= 2).all()
    strict = extract_circuit_modules(r, min_cluster_size=3, min_loci=2,
                                     locus_groups={"L1": "1", "L2": "1", "L3": "2", "L4": "2"})
    # Two loci on one chromosome are one independent signal.
    assert all(n >= 2 for n in strict.n_independent_loci)
    assert len(strict) <= len(mods)
