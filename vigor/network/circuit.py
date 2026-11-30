"""Grounded-circuit (absorbing random walk) scoring of loci on a gene network.

Model
-----
Nodes are genes plus one node per locus (credible set). Locus -> gene edges
carry conductance ``P(gene | locus)``; gene-gene edges carry
``g = confidence ** w_type`` (evidence rows combined by noisy-OR, see
:func:`vigor.network.pcsf.edge_costs_from_evidence`), optionally normalised as
``g / sqrt(s_u s_v)`` by node strength to stop hubs from dominating. Each gene
has three conductances to ground, each the odds of a per-visit stopping
probability times its weighted degree ``d_v``:

- absorption ``kappa_abs = q0/(1-q0) d_v`` (credited to the gene; ``q0`` sets
  how far signal travels, about ``1/q0`` steps),
- loss ``kappa_loss = (leak/(1-leak) + hub_leak * max(0, log deg_v - median)) d_v``
  (dissipated, never credited, so hubs are not rewarded for leaking),
- collection ``kappa_col = q_collect/(1-q_collect) d_v`` on known genes
  (credited and reported separately).

The steady state solves ``(L + K) V = S`` with one source column per locus of
strength ``P(locus real)``. Conservation is automatic: every locus's input is
split between credited absorption, collection and loss. ``T[v, j] =
kappa_credit_v V_vj / s_j`` is the share of locus ``j`` absorbed at gene ``v``
(an absorbing-chain transfer matrix, read like ``P(gene | locus)`` after network
propagation). Grounding also avoids the degree-only behaviour of resistance
distance on large ungrounded graphs (von Luxburg et al.).

The output is dense (every gene gets some credit), so use
:func:`circuit_null` for calibration and :func:`extract_circuit_modules` for a
sparse readout, or :func:`pcsf_from_circuit` for a parsimonious forest with the
same weights.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse import linalg as spla

from .pcsf import edge_costs_from_evidence, prize_collecting_steiner_forest
from .sparse import degree_preserving_rewire

__all__ = ["CircuitResult", "grounded_circuit", "locus_pair_current", "circuit_null",
           "extract_circuit_modules", "pcsf_from_circuit", "tune_circuit", "tune_pcsf_readout"]


def _odds(q, name):
    q = float(q)
    if not 0 <= q < 1:
        raise ValueError(f"{name} must lie in [0, 1)")
    return q / (1.0 - q)


@dataclass
class CircuitResult:
    """Grounded-circuit solution.

    Attributes
    ----------
    nodes : DataFrame
        One row per node (index): ``kind`` ('gene'/'locus'), ``credit``
        (credited current to ground, absorption + collection), ``collected``
        (collection-sink part), ``lost`` (uncredited ground current),
        ``voltage``, ``current`` (through-current density), ``convergence``
        (second-largest per-locus share), ``n_loci`` (loci with share >=
        ``min_locus_share``), ``degree``, ``strength`` and the three kappas.
    transfer : DataFrame
        genes x loci shares ``T[v, j]`` of each locus's input credited at ``v``.
    budget : DataFrame
        Per locus: ``source``, ``credited``, ``collected``, ``lost`` (fractions
        of its input), ``max_node_share`` and ``mean_hops``.
    edges : DataFrame
        Graph edges with conductance and total current ``|I_e|``.
    metadata : dict
        Parameters, solver, totals and residual check.
    """
    nodes: pd.DataFrame
    transfer: pd.DataFrame
    budget: pd.DataFrame
    edges: pd.DataFrame
    metadata: dict = field(default_factory=dict)
    _solve: object = field(default=None, repr=False)
    _index: dict = field(default_factory=dict, repr=False)


def _locus_conductances(locus_edges):
    d = pd.DataFrame(locus_edges).copy()
    if not {"source", "target"}.issubset(d.columns):
        raise ValueError("locus_edges need source (locus) and target (gene)")
    if "p_gene_given_locus" in d:
        g = pd.to_numeric(d.p_gene_given_locus, errors="coerce")
    elif "conductance" in d:
        g = pd.to_numeric(d.conductance, errors="coerce")
    elif "cost" in d:
        g = np.exp(-pd.to_numeric(d.cost, errors="coerce"))
    else:
        raise ValueError("locus_edges need p_gene_given_locus, conductance or cost")
    d = pd.DataFrame({"source": d.source.astype(str), "target": d.target.astype(str), "g": np.asarray(g, float)})
    if not np.isfinite(d.g).all() or (d.g <= 0).any():
        raise ValueError("locus -> gene conductances must be positive and finite")
    return d.groupby(["source", "target"], sort=False, as_index=False).g.max()


def _same_locus_pairs(loc):
    """Unordered gene pairs that are candidates of a common locus."""
    pairs = set()
    for _, genes in loc.groupby("source").target:
        g = sorted(set(genes))
        for i in range(len(g)):
            for j in range(i + 1, len(g)):
                pairs.add((g[i], g[j]))
    return pairs


def grounded_circuit(gene_edges, locus_edges, sources, *, confidence_col="confidence", type_col="type",
                     type_weights=None, hub_normalize=True, q0=0.3, leak=0.0, hub_leak=0.0,
                     collection_sinks=None, q_collect=0.3, same_locus="drop", same_locus_factor=0.1,
                     gene_universe=None, min_locus_share=0.01, solver="auto", lu_max_nodes=50000,
                     cg_tol=1e-10, cg_maxiter=None):
    """Score genes by grounded-circuit propagation of locus signal.

    Parameters
    ----------
    gene_edges : DataFrame
        ``source``, ``target`` and ``confidence`` in [0, 1] (or ``cost``, read
        as ``exp(-cost)``), optional ``type`` for ``type_weights``.
    locus_edges : DataFrame
        ``source`` = locus node, ``target`` = gene, with ``p_gene_given_locus``
        (from :func:`vigor.integration.finemap_pcsf.finemap_pcsf_inputs`
        ``locus_gene_edges``), ``conductance`` or ``cost``.
    sources : Series
        Locus node -> source strength, ``P(locus real)`` (``circuit_sources``).
        Only relative sizes matter; avoid raw -log10 p so one huge locus does
        not dominate. Loci without candidate genes are dropped with a warning.
    type_weights : mapping, optional
        Evidence-type exponents ``w`` in ``confidence ** w``.
    hub_normalize : bool
        Use ``g / sqrt(s_u s_v)`` for gene-gene conductances.
    q0, leak, hub_leak, q_collect : float
        Per-visit absorption, background loss, hub loss slope (per unit
        log-degree above the median) and collection-sink stopping probability.
    collection_sinks : iterable, optional
        Known genes whose absorption is credited as collection. Do not validate
        on these genes.
    same_locus : {'drop', 'penalize', 'keep'}
        Gene-gene edges between candidates of the same locus (gene clusters,
        paralogs) are removed or scaled by ``same_locus_factor``.
    gene_universe : iterable, optional
        Fixed gene set (needed to align nulls); missing genes are added as
        isolated nodes.
    solver : {'auto', 'lu', 'cg'}
        Sparse LU (factorised once, many right-hand sides) or
        Jacobi-preconditioned CG. ``auto`` uses LU up to ``lu_max_nodes``.

    Returns
    -------
    CircuitResult
    """
    if not 0 < q0 < 1:
        raise ValueError("q0 must lie in (0, 1)")
    o_abs, o_leak, o_col = _odds(q0, "q0"), _odds(leak, "leak"), _odds(q_collect, "q_collect")
    if not np.isfinite(hub_leak) or hub_leak < 0:
        raise ValueError("hub_leak must be >= 0")
    if same_locus not in {"drop", "penalize", "keep"}:
        raise ValueError("same_locus must be drop, penalize or keep")
    loc = _locus_conductances(locus_edges)
    src = pd.Series(sources, dtype=float)
    src.index = src.index.map(str)
    if not np.isfinite(src).all() or (src < 0).any():
        raise ValueError("sources must be finite and >= 0")
    src = src[src > 0]
    missing = sorted(set(src.index) - set(loc.source))
    if missing:
        warnings.warn(f"{len(missing)} loci have no candidate gene and are dropped: {missing[:5]}",
                      RuntimeWarning, stacklevel=2)
        src = src.drop(missing)
    if not len(src):
        raise ValueError("no locus with a positive source and a candidate gene")
    loc = loc[loc.source.isin(src.index)]
    gg = edge_costs_from_evidence(gene_edges, confidence_col=confidence_col, type_col=type_col,
                                  type_weights=type_weights)[["source", "target", "conductance"]]
    gg = gg[gg.conductance > 0]
    if same_locus != "keep" and len(gg):
        same = _same_locus_pairs(loc)
        hit = np.fromiter(((a, b) in same for a, b in zip(gg.source, gg.target)), bool, len(gg))
        if same_locus == "drop":
            gg = gg[~hit]
        else:
            gg = gg.assign(conductance=np.where(hit, gg.conductance * float(same_locus_factor), gg.conductance))
    loci = list(src.index)
    genes = set(gg.source) | set(gg.target) | set(loc.target)
    if gene_universe is not None:
        genes |= set(map(str, gene_universe))
    if set(loci) & genes:
        raise ValueError("locus node names collide with gene names")
    genes = sorted(genes)
    names = genes + loci
    pos = {n: i for i, n in enumerate(names)}
    ng, n = len(genes), len(names)
    gi = gg.source.map(pos).to_numpy(np.int64)
    gj = gg.target.map(pos).to_numpy(np.int64)
    gw = gg.conductance.to_numpy(float)
    deg = np.bincount(np.r_[gi, gj], minlength=n).astype(float)
    strength = np.bincount(np.r_[gi, gj], weights=np.r_[gw, gw], minlength=n)
    if hub_normalize and len(gw):
        gw = gw / np.sqrt(strength[gi] * strength[gj])
    li = loc.source.map(pos).to_numpy(np.int64)
    lj = loc.target.map(pos).to_numpy(np.int64)
    lw = loc.g.to_numpy(float)
    ei, ej, ew = np.r_[gi, li], np.r_[gj, lj], np.r_[gw, lw]
    W = sparse.csr_matrix((np.r_[ew, ew], (np.r_[ei, ej], np.r_[ej, ei])), shape=(n, n))
    dw = np.asarray(W.sum(axis=1)).ravel()
    is_gene = np.arange(n) < ng
    logd = np.log(np.maximum(deg, 1.0))
    med = float(np.median(logd[is_gene & (deg > 0)])) if np.any(is_gene & (deg > 0)) else 0.0
    k_abs = np.where(is_gene, o_abs * dw, 0.0)
    k_loss = np.where(is_gene, (o_leak + float(hub_leak) * np.maximum(logd - med, 0.0)) * dw, 0.0)
    sink = np.zeros(n, bool)
    if collection_sinks is not None:
        for s in map(str, collection_sinks):
            if s in pos and pos[s] < ng:
                sink[pos[s]] = True
    k_col = np.where(sink, o_col * dw, 0.0)
    # Isolated genes would make L + K singular; a negligible ground keeps them at 0.
    floor = 1e-12 * max(float(np.median(dw[dw > 0])) if np.any(dw > 0) else 1.0, 1e-300)
    k_loss = np.where(is_gene & (dw == 0), floor, k_loss)
    kappa = k_abs + k_loss + k_col
    M = (sparse.diags(dw + kappa) - W).tocsc()
    S = np.zeros((n, len(loci)))
    S[[pos[l] for l in loci], np.arange(len(loci))] = src.to_numpy(float)
    method = ("lu" if n <= int(lu_max_nodes) else "cg") if solver == "auto" else solver
    if method == "lu":
        lu = spla.splu(M)

        def solve(B):
            return lu.solve(np.asarray(B, float))
    elif method == "cg":
        Dinv = sparse.diags(1.0 / (dw + kappa))
        maxit = cg_maxiter or max(1000, 10 * int(np.sqrt(n)))

        def solve(B):
            B = np.asarray(B, float)
            B2 = B[:, None] if B.ndim == 1 else B
            out = np.zeros_like(B2)
            for c in range(B2.shape[1]):
                if not B2[:, c].any():
                    continue
                try:  # scipy >= 1.12 renamed tol to rtol
                    x, info = spla.cg(M, B2[:, c], rtol=cg_tol, maxiter=maxit, M=Dinv)
                except TypeError:
                    x, info = spla.cg(M, B2[:, c], tol=cg_tol, maxiter=maxit, M=Dinv)
                if info != 0:
                    raise RuntimeError(f"CG did not converge for column {c} (info={info})")
                out[:, c] = x
            return out[:, 0] if B.ndim == 1 else out
    else:
        raise ValueError("solver must be auto, lu or cg")
    V = solve(S)
    k_credit = k_abs + k_col
    A = k_credit[:, None] * V
    s = src.to_numpy(float)
    T = A[:ng] / s[None, :]
    Vt = V.sum(axis=1)
    resid = float(np.abs(M @ V - S).max() / max(np.abs(S).max(), 1e-300))
    credited = A.sum(axis=0) / s
    collected = (k_col[:, None] * V).sum(axis=0) / s
    lost = (k_loss[:, None] * V).sum(axis=0) / s
    visits = ((dw + kappa)[:, None] * V).sum(axis=0) / s
    Ie = ew * (Vt[ei] - Vt[ej])
    through = np.bincount(np.r_[ei, ej], weights=np.r_[np.abs(Ie), np.abs(Ie)], minlength=n)
    inj = np.zeros(n)
    inj[[pos[l] for l in loci]] = s
    current = 0.5 * (through + inj + kappa * Vt)
    if T.shape[1] >= 2:
        conv = np.sort(T, axis=1)[:, -2]
    else:
        conv = np.zeros(ng)
    nloc = (T >= float(min_locus_share)).sum(axis=1)
    nodes = pd.DataFrame({
        "kind": np.where(is_gene, "gene", "locus"),
        "credit": A.sum(axis=1), "collected": k_col * Vt, "lost": k_loss * Vt,
        "voltage": Vt, "current": current,
        "convergence": np.r_[conv, np.zeros(len(loci))], "n_loci": np.r_[nloc, np.zeros(len(loci), int)],
        "degree": deg, "strength": strength,
        "kappa_absorb": k_abs, "kappa_loss": k_loss, "kappa_collect": k_col}, index=pd.Index(names, name="node"))
    budget = pd.DataFrame({"source": s, "credited": credited, "collected": collected, "lost": lost,
                           "max_node_share": T.max(axis=0), "mean_hops": visits - 1.0},
                          index=pd.Index(loci, name="locus"))
    edges = pd.DataFrame({"source": [names[i] for i in ei], "target": [names[j] for j in ej],
                          "kind": np.r_[np.full(len(gi), "gene_gene"), np.full(len(li), "locus_gene")],
                          "conductance": ew, "current": np.abs(Ie)})
    total = float(s.sum())
    md = {"q0": q0, "leak": leak, "hub_leak": float(hub_leak), "q_collect": q_collect,
          "hub_normalize": bool(hub_normalize), "type_weights": dict(type_weights or {}),
          "same_locus": same_locus, "solver": method, "relative_residual": resid,
          "n_genes": ng, "n_loci": len(loci), "n_gene_edges": int(len(gi)),
          "share_credited": float((credited * s).sum() / total),
          "share_collected": float((collected * s).sum() / total),
          "share_lost": float((lost * s).sum() / total),
          "conservation_error": float(abs((credited + lost).dot(s) - total) / total)}
    if md["share_lost"] > 0.9:
        warnings.warn("over 90% of the signal is lost to ground; leak/hub_leak are too large",
                      RuntimeWarning, stacklevel=2)
    return CircuitResult(nodes, pd.DataFrame(T, index=pd.Index(genes, name="gene"), columns=loci),
                         budget, edges, md, solve, pos)


def locus_pair_current(result, locus_a, locus_b):
    """Through-current per node for a unit current from ``locus_a`` to ``locus_b``.

    Genes carrying current between two independent loci are convergence
    candidates (the circuit analogue of a Steiner connection).
    """
    pos = result._index
    names = list(result.nodes.index)
    b = np.zeros(len(names))
    b[pos[str(locus_a)]] = 1.0
    b[pos[str(locus_b)]] = -1.0
    V = result._solve(b)
    e = result.edges
    i = e.source.map(pos).to_numpy()
    j = e.target.map(pos).to_numpy()
    I = np.abs(e.conductance.to_numpy() * (V[i] - V[j]))
    through = np.bincount(np.r_[i, j], weights=np.r_[I, I], minlength=len(names))
    kappa = result.nodes[["kappa_absorb", "kappa_loss", "kappa_collect"]].sum(axis=1).to_numpy()
    return pd.Series(0.5 * (through + np.abs(b) + kappa * np.abs(V)), index=names, name="pair_current")


def _permute_loci(loc, gene_order, rng):
    """Move each locus's candidate genes to a random window of as many consecutive genes."""
    out = []
    order = np.asarray([str(x) for x in gene_order])
    for locus, rows in loc.groupby("source", sort=False):
        k = len(rows)
        if k > len(order):
            raise ValueError("gene_order must list at least as many genes as each locus has candidates")
        start = int(rng.integers(0, len(order) - k + 1))
        g = rows.g.to_numpy()
        win = order[start:start + k]
        out.append(pd.DataFrame({"source": locus, "target": win, "g": rng.permutation(g)}))
    return pd.concat(out, ignore_index=True)


def circuit_null(gene_edges, locus_edges, sources, *, n_perm=100, null="locus_permutation", gene_order=None,
                 random_state=0, **circuit_kwargs):
    """Per-gene calibration of circuit credit against a null.

    ``null='locus_permutation'`` (genome-aware) moves every locus to a random
    window of consecutive genes in ``gene_order`` (genome order) with the same
    number of candidates and the same ``P(gene | locus)`` values, keeping the
    gene network fixed; ``null='degree_rewire'`` keeps the loci and rewires the
    gene network with degree-preserving swaps that carry conductances.

    Returns
    -------
    dict
        ``observed`` (CircuitResult), ``z`` and ``p`` (Series over genes,
        upper-tail empirical p with +1 correction), ``null_credit`` and
        ``null_convergence`` (DataFrames, replicate x gene), ``z_convergence``.
    """
    if null not in {"locus_permutation", "degree_rewire"}:
        raise ValueError("null must be locus_permutation or degree_rewire")
    if null == "locus_permutation" and gene_order is None:
        raise ValueError("locus_permutation needs gene_order (genes in genome order)")
    rng = np.random.default_rng(random_state)
    loc = _locus_conductances(locus_edges)
    ge0 = pd.DataFrame(gene_edges)
    universe = set(loc.target) | set(ge0.source.astype(str)) | set(ge0.target.astype(str))
    if gene_order is not None:
        universe |= {str(x) for x in gene_order}
    kw = dict(circuit_kwargs, gene_universe=sorted(universe))
    obs = grounded_circuit(gene_edges, locus_edges, sources, **kw)
    genes = obs.transfer.index
    if null == "degree_rewire":
        # Rewire the evidence-combined (type-weighted) conductances; swaps carry them.
        base = edge_costs_from_evidence(gene_edges, confidence_col=kw.get("confidence_col", "confidence"),
                                        type_col=kw.get("type_col", "type"), type_weights=kw.pop("type_weights", None))
        base = base[["source", "target", "confidence"]]
        kw["type_weights"] = None
        kw["confidence_col"] = "confidence"
    credit, conv = [], []
    for _ in range(int(n_perm)):
        if null == "locus_permutation":
            le = _permute_loci(loc, gene_order, rng).rename(columns={"g": "p_gene_given_locus"})
            r = grounded_circuit(gene_edges, le, sources, **kw)
        else:
            ge, done = degree_preserving_rewire(base, random_state=int(rng.integers(2**31 - 1)))
            if done == 0:
                continue
            r = grounded_circuit(ge, locus_edges, sources, **kw)
        nd = r.nodes.reindex(genes)
        credit.append(nd.credit.to_numpy())
        conv.append(nd.convergence.to_numpy())
    C = pd.DataFrame(np.vstack(credit), columns=genes) if credit else pd.DataFrame(columns=genes)
    Q = pd.DataFrame(np.vstack(conv), columns=genes) if conv else pd.DataFrame(columns=genes)
    o = obs.nodes.reindex(genes)

    def zp(null_mat, observed):
        mu, sd = null_mat.mean(axis=0), null_mat.std(axis=0, ddof=1)
        z = (observed - mu) / sd.where(sd > 0)
        p = (1 + (null_mat.to_numpy() >= observed.to_numpy()[None, :]).sum(axis=0)) / (len(null_mat) + 1)
        return z, pd.Series(p, index=genes)

    z, p = zp(C, o.credit)
    zc, pc = zp(Q, o.convergence)
    return {"observed": obs, "z": z.rename("z"), "p": p.rename("p"), "z_convergence": zc.rename("z_convergence"),
            "p_convergence": pc.rename("p_convergence"), "null_credit": C, "null_convergence": Q,
            "null": null, "n_valid": int(len(C))}


def _condensed_clusters(nodes, ei, ej, w, min_cluster_size):
    """HDBSCAN-style condensed tree on a superlevel filtration of edge weights.

    Returns a list of clusters (dict: members, birth, stability, children,
    parent, root) after union-find merging in descending weight order.
    """
    n = len(nodes)
    order = np.argsort(-w, kind="stable")
    parent = list(range(n))
    tree_node = list(range(n))
    left, right, lam, size = [], [], [], []
    leaf_size = [1] * n

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for k in order:
        ra, rb = find(int(ei[k])), find(int(ej[k]))
        if ra == rb:
            continue
        a, b = tree_node[ra], tree_node[rb]
        sa = leaf_size[a] if a < n else size[a - n]
        sb = leaf_size[b] if b < n else size[b - n]
        left.append(a)
        right.append(b)
        lam.append(float(w[k]))
        size.append(sa + sb)
        parent[ra] = rb
        tree_node[rb] = n + len(left) - 1
    m = len(left)
    is_child = np.zeros(m, bool)
    for x in left + right:
        if x >= n:
            is_child[x - n] = True

    def sz(x):
        return 1 if x < n else size[x - n]

    def leaves(x):
        out, stack = [], [x]
        while stack:
            y = stack.pop()
            if y < n:
                out.append(y)
            else:
                stack.extend((left[y - n], right[y - n]))
        return out

    clusters = []

    def new_cluster(x, birth, parent_id, root):
        clusters.append({"node": x, "birth": birth, "stability": 0.0, "children": [], "parent": parent_id,
                         "root": root})
        return len(clusters) - 1

    stack = []
    for r in range(m):
        if not is_child[r] and size[r] >= min_cluster_size:
            cid = new_cluster(n + r, lam[r], None, True)
            stack.append((cid, n + r))
    while stack:
        cid, x = stack.pop()
        c = clusters[cid]
        while True:
            if x < n:  # a single point (only if min_cluster_size == 1)
                break
            k = x - n
            a, b, lx = left[k], right[k], lam[k]
            sa, sb = sz(a), sz(b)
            if sa >= min_cluster_size and sb >= min_cluster_size:
                c["stability"] += sz(x) * (lx - c["birth"])
                for child in (a, b):
                    ch = new_cluster(child, lx, cid, False)
                    c["children"].append(ch)
                    stack.append((ch, child))
                break
            if sa >= min_cluster_size:
                c["stability"] += sb * (lx - c["birth"])
                x = a
            elif sb >= min_cluster_size:
                c["stability"] += sa * (lx - c["birth"])
                x = b
            else:
                c["stability"] += sz(x) * (lx - c["birth"])
                break
    for c in clusters:
        c["members"] = [nodes[i] for i in leaves(c["node"])]
    return clusters


def _select_eom(clusters):
    """Excess-of-mass selection (roots are never selected)."""
    value = [0.0] * len(clusters)
    selected = [False] * len(clusters)
    for cid in range(len(clusters) - 1, -1, -1):  # children are created after parents
        c = clusters[cid]
        child_sum = sum(value[ch] for ch in c["children"])
        if c["root"]:
            value[cid] = child_sum
            continue
        if not c["children"] or c["stability"] >= child_sum:
            value[cid] = c["stability"]
            selected[cid] = True
            stack = list(c["children"])
            while stack:
                d = stack.pop()
                selected[d] = False
                stack.extend(clusters[d]["children"])
        else:
            value[cid] = child_sum
    return [cid for cid, s in enumerate(selected) if s]


def _module_graph(result, scores, core_k):
    e = result.edges[result.edges.kind == "gene_gene"]
    genes = list(result.transfer.index)
    pos = {g: i for i, g in enumerate(genes)}
    s = pd.Series(scores, dtype=float).reindex(genes).to_numpy()
    ei = e.source.map(pos).to_numpy(np.int64)
    ej = e.target.map(pos).to_numpy(np.int64)
    w = np.minimum(s[ei], s[ej])
    ok = np.isfinite(w)
    ei, ej, w = ei[ok], ej[ok], w[ok]
    if core_k and core_k > 1 and len(w):
        inc = pd.DataFrame({"v": np.r_[ei, ej], "w": np.r_[w, w]})
        core = inc.groupby("v").w.apply(lambda x: np.sort(x.to_numpy())[::-1][min(core_k, len(x)) - 1])
        cv = np.full(len(genes), -np.inf)
        cv[core.index.to_numpy()] = core.to_numpy()
        w = np.minimum(w, np.minimum(cv[ei], cv[ej]))  # mutual-reachability analogue: no chaining via hubs
    return genes, ei, ej, w


def extract_circuit_modules(result, scores=None, *, min_cluster_size=5, min_loci=2, min_locus_share=0.01,
                            locus_groups=None, core_k=2, null_scores=None):
    """Stable gene modules from a superlevel-set filtration of circuit scores.

    Edge weight ``w_e = min(score_u, score_v)`` (made mutual-reachability-like
    with the ``core_k``-th largest incident weight); union-find in descending
    weight builds a merge tree that is condensed with ``min_cluster_size``;
    clusters are chosen by excess of mass with stability
    ``sum_v (lambda_v - lambda_birth)``. A module must draw at least
    ``min_locus_share`` of the signal of ``min_loci`` independent loci
    (``locus_groups`` maps locus -> independence group, e.g. chromosome).

    Parameters
    ----------
    scores : Series, optional
        Gene scores, ideally z-scores from :func:`circuit_null`. Default: the
        robust z of log credit.
    null_scores : DataFrame, optional
        Replicate x gene null scores (e.g. ``circuit_null(...)['null_credit']``
        transformed like ``scores``); each module gets ``p_stability`` against
        the maximum stability over each null replicate.

    Returns
    -------
    DataFrame
        One row per module: ``genes``, ``n_genes``, ``stability``, ``birth``,
        ``loci``, ``n_independent_loci``, ``locus_shares`` and optionally
        ``p_stability``; sorted by stability.
    """
    if min_cluster_size < 2:
        raise ValueError("min_cluster_size must be >= 2")
    if scores is None:
        c = np.log(np.maximum(result.nodes.loc[result.transfer.index, "credit"].to_numpy(), 1e-300))
        med = np.median(c)
        mad = 1.4826 * np.median(np.abs(c - med)) or 1.0
        scores = pd.Series((c - med) / mad, index=result.transfer.index)
    genes, ei, ej, w = _module_graph(result, scores, core_k)
    clusters = _condensed_clusters(genes, ei, ej, w, int(min_cluster_size))
    chosen = _select_eom(clusters)
    groups = (pd.Series(locus_groups).astype(str) if locus_groups is not None
              else pd.Series(result.transfer.columns, index=result.transfer.columns).astype(str))
    rows = []
    for cid in chosen:
        c = clusters[cid]
        share = result.transfer.loc[c["members"]].sum(axis=0)
        loci = share[share >= float(min_locus_share)]
        n_ind = int(groups.reindex(loci.index).nunique())
        if n_ind < int(min_loci):
            continue
        rows.append({"genes": sorted(c["members"]), "n_genes": len(c["members"]), "stability": c["stability"],
                     "birth": c["birth"], "loci": list(loci.sort_values(ascending=False).index),
                     "n_independent_loci": n_ind, "locus_shares": loci.sort_values(ascending=False).to_dict()})
    out = pd.DataFrame(rows, columns=["genes", "n_genes", "stability", "birth", "loci", "n_independent_loci",
                                      "locus_shares"])
    if null_scores is not None and len(out):
        null_max = []
        for _, srow in pd.DataFrame(null_scores).iterrows():
            g2, a, b, ww = _module_graph(result, srow, core_k)
            cl = _condensed_clusters(g2, a, b, ww, int(min_cluster_size))
            st = [c["stability"] for c in cl if not c["root"]]
            null_max.append(max(st) if st else 0.0)
        nm = np.asarray(null_max)
        out["p_stability"] = [(1 + np.sum(nm >= s)) / (1 + len(nm)) for s in out.stability]
    return out.sort_values("stability", ascending=False).reset_index(drop=True)


def pcsf_from_circuit(gene_edges, locus_nodes, locus_edges, *, type_weights=None, confidence_col="confidence",
                      type_col="type", omega=1.0, degree_penalty=0.0, prize_beta=1.0, prize_tau=0.0,
                      method="pcst_fast", same_locus="drop", **kwargs):
    """Sparse PCSF readout with the same evidence weights as the circuit.

    Gene-gene cost ``-log conf`` (``conf`` = noisy-OR of ``confidence ** w``,
    i.e. the circuit transmission), locus -> gene cost ``-log P(gene | locus)``,
    prizes ``beta * max(0, logBF - tau)`` on locus nodes, virtual-root cost
    ``omega`` and hub cost ``degree_penalty``.
    """
    loc = _locus_conductances(locus_edges)
    gg = edge_costs_from_evidence(gene_edges, confidence_col=confidence_col, type_col=type_col,
                                  type_weights=type_weights)
    if same_locus == "drop" and len(gg):
        same = _same_locus_pairs(loc)
        gg = gg[[(a, b) not in same for a, b in zip(gg.source, gg.target)]]
    edges = pd.concat([gg[["source", "target", "cost"]],
                       loc.assign(cost=-np.log(loc.g))[["source", "target", "cost"]]], ignore_index=True)
    ln = pd.DataFrame(locus_nodes)
    prizes = (ln.set_index("node").logbf if "node" in ln else ln.logbf).astype(float).fillna(0.0)
    return prize_collecting_steiner_forest(edges, prizes, method=method, prize_transform="logbf",
                                           prize_beta=prize_beta, prize_tau=prize_tau, omega=omega,
                                           degree_penalty=degree_penalty, **kwargs)


def _loco_folds(locus_chrom, sources):
    lc = pd.Series(locus_chrom).astype(str)
    lc.index = lc.index.map(str)
    lc = lc.reindex(pd.Series(sources).index.map(str)).dropna()
    return {c: list(idx) for c, idx in lc.groupby(lc).groups.items()}


def _sampler(n_trials, random_state):
    try:
        import optuna
    except ImportError:
        return None
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    return optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=random_state))


def _run_study(objective, space, n_trials, random_state):
    """Optuna TPE (Bayesian optimisation) when installed, otherwise random search."""
    study = _sampler(n_trials, random_state)
    rows = []
    if study is not None:
        def obj(trial):
            params = {}
            for k, (lo, hi, log) in space.items():
                params[k] = trial.suggest_float(k, lo, hi, log=log)
            val, info = objective(params)
            for kk, vv in info.items():
                trial.set_user_attr(kk, vv)
            rows.append({**params, "objective": val, **info})
            return val
        study.optimize(obj, n_trials=int(n_trials))
    else:
        rng = np.random.default_rng(random_state)
        for _ in range(int(n_trials)):
            params = {k: float(np.exp(rng.uniform(np.log(lo), np.log(hi))) if log else rng.uniform(lo, hi))
                      for k, (lo, hi, log) in space.items()}
            val, info = objective(params)
            rows.append({**params, "objective": val, **info})
    trials = pd.DataFrame(rows).sort_values("objective", ascending=False).reset_index(drop=True)
    return trials


def _split_params(params, types):
    tw = {t: params[f"w_{t}"] for t in types if f"w_{t}" in params}
    rest = {k: v for k, v in params.items() if not k.startswith("w_")}
    return tw, rest


def tune_circuit(gene_edges, locus_edges, sources, locus_chrom, *, gold_genes=None, n_trials=50,
                 edge_types=None, space=None, hub_penalty=1.0, random_state=0, **circuit_kwargs):
    """Learn circuit weights by leave-one-chromosome-out recovery of held-out loci.

    For each chromosome, the loci on it are removed from the sources; the
    circuit built from the other loci scores every gene, and the held-out
    locus ``j`` scores ``sum_g P(g | j) * percentile(credit_g)`` over its
    candidates (percentiles among genes not directly attached to a training
    locus, so no locus credits itself). With ``gold_genes`` the score is
    instead the within-locus percentile of the gold gene(s) among that locus's
    candidates. The objective is the mean recovery minus ``hub_penalty`` times
    the positive Spearman correlation between credit and log degree (hub
    enrichment). Parameters (at most ~6): ``q0``, ``hub_leak`` and one weight
    ``w_<type>`` per edge type in ``edge_types`` (default: up to three types
    present). Optuna TPE is used when installed (``VIGOR[hpo]``), else random
    search.

    Returns
    -------
    dict
        ``best_params`` (with ``type_weights``), ``best_objective``, ``trials``.
    """
    from scipy.stats import spearmanr
    folds = _loco_folds(locus_chrom, sources)
    if len(folds) < 2:
        raise ValueError("leave-one-chromosome-out needs loci on at least two chromosomes")
    ge = pd.DataFrame(gene_edges)
    if edge_types is None:
        edge_types = list(pd.unique(ge["type"].astype(str)))[:3] if "type" in ge else []
    sp = {"q0": (0.05, 0.8, False), "hub_leak": (1e-3, 2.0, True)}
    sp.update({f"w_{t}": (0.25, 4.0, True) for t in edge_types})
    if space:
        sp.update(space)
    loc = _locus_conductances(locus_edges)
    src = pd.Series(sources, dtype=float)
    src.index = src.index.map(str)
    gold = None if gold_genes is None else {str(k): set(map(str, v if not isinstance(v, str) else [v]))
                                           for k, v in dict(gold_genes).items()}

    def objective(params):
        tw, rest = _split_params(params, edge_types)
        kw = {k: v for k, v in circuit_kwargs.items() if k != "gene_universe"}
        kw.update(rest)
        kw["type_weights"] = tw or circuit_kwargs.get("type_weights")
        recs, hubs = [], []
        for chrom, held in folds.items():
            train = src.drop(held)
            if not len(train):
                continue
            r = grounded_circuit(ge, loc[loc.source.isin(train.index)].rename(columns={"g": "p_gene_given_locus"}),
                                 train, gene_universe=set(loc.target), **kw)
            nd = r.nodes[r.nodes.kind == "gene"]
            direct = set(loc[loc.source.isin(train.index)].target)
            pool = nd.credit[~nd.index.isin(direct)]
            pct = pool.rank(pct=True)
            if len(nd) > 2:
                rho = spearmanr(nd.credit, np.log(np.maximum(nd.degree, 1)))[0]
                hubs.append(max(0.0, float(rho)) if np.isfinite(rho) else 0.0)
            for j in held:
                cand = loc[loc.source == j]
                if not len(cand):
                    continue
                if gold is not None:
                    if j not in gold:
                        continue
                    cs = nd.credit.reindex(cand.target).fillna(0.0)
                    if len(cs) < 2:
                        continue
                    rk = cs.rank(pct=True)
                    recs.append(float(rk.reindex(list(gold[j] & set(cs.index))).mean()))
                else:
                    pg = cand.set_index("target").g
                    pp = pct.reindex(pg.index)
                    ok = pp.notna()
                    if ok.any():
                        recs.append(float((pg[ok] * pp[ok]).sum() / pg[ok].sum()))
        recs = [x for x in recs if np.isfinite(x)]
        rec = float(np.mean(recs)) if recs else 0.0
        hub = float(np.mean(hubs)) if hubs else 0.0
        return rec - float(hub_penalty) * hub, {"recovery": rec, "hub_enrichment": hub, "n_heldout": len(recs)}

    trials = _run_study(objective, sp, n_trials, random_state)
    best = trials.iloc[0].to_dict()
    tw, rest = _split_params({k: best[k] for k in sp}, edge_types)
    return {"best_params": {**rest, "type_weights": tw}, "best_objective": float(best["objective"]),
            "trials": trials}


def tune_pcsf_readout(gene_edges, locus_nodes, locus_edges, locus_chrom, *, n_trials=40, type_weights=None,
                      steiner_band=(0.5, 3.0), max_trees=None, space=None, penalty=1.0, random_state=0,
                      method="pcst_fast"):
    """Tune ``omega``, ``degree_penalty`` and ``prize_beta`` of the PCSF readout by LOCO.

    For each chromosome the forest is built from the other loci; held-out
    locus ``j`` scores ``sum_{g in forest} P(g | j)`` (its candidate mass that
    the forest reaches). The objective is the mean recovery minus ``penalty``
    times: the distance of the Steiner/terminal ratio outside ``steiner_band``,
    the excess tree count above ``max_trees`` (default: number of training
    loci / 2), and the mean log-degree excess of Steiner genes over all genes
    (hub enrichment). Use the circuit's tuned ``type_weights``.
    """
    ln = pd.DataFrame(locus_nodes).set_index("node")
    folds = _loco_folds(ln.get("chrom", locus_chrom) if locus_chrom is None else locus_chrom, ln.logbf)
    if len(folds) < 2:
        raise ValueError("leave-one-chromosome-out needs loci on at least two chromosomes")
    loc = _locus_conductances(locus_edges)
    sp = {"omega": (0.05, 10.0, True), "degree_penalty": (1e-3, 2.0, True), "prize_beta": (0.25, 4.0, True)}
    if space:
        sp.update(space)
    gg = edge_costs_from_evidence(gene_edges, type_weights=type_weights)
    deg = pd.concat([gg.source, gg.target]).value_counts()
    mean_logdeg = float(np.log(deg).mean()) if len(deg) else 0.0

    def objective(params):
        recs, pens = [], []
        for chrom, held in folds.items():
            train = ln.drop(index=held)
            if not len(train):
                continue
            le = loc[loc.source.isin(train.index)].rename(columns={"g": "p_gene_given_locus"})
            r = pcsf_from_circuit(gene_edges, train.reset_index(), le, type_weights=type_weights,
                                  method=method, **params)
            sel = set(r.nodes.node.astype(str))
            for j in held:
                cand = loc[loc.source == j]
                if len(cand):
                    recs.append(float(cand.g[cand.target.isin(sel)].sum()))
            ratio = r.metadata["steiner_terminal_ratio"]
            lo, hi = steiner_band
            pen = 0.0 if not np.isfinite(ratio) else max(0.0, lo - ratio) + max(0.0, ratio - hi)
            mt = max_trees if max_trees is not None else max(1, len(train) // 2)
            pen += max(0, r.metadata["n_trees"] - mt) / max(mt, 1)
            stein = [n for n in r.nodes.node[~r.nodes.terminal].astype(str) if n in deg.index]
            if stein:
                pen += max(0.0, float(np.log(deg.reindex(stein)).mean()) - mean_logdeg)
            pens.append(pen)
        rec = float(np.mean(recs)) if recs else 0.0
        pen = float(np.mean(pens)) if pens else 0.0
        return rec - float(penalty) * pen, {"recovery": rec, "penalty": pen}

    trials = _run_study(objective, sp, n_trials, random_state)
    best = trials.iloc[0].to_dict()
    return {"best_params": {k: best[k] for k in sp}, "best_objective": float(best["objective"]), "trials": trials}
