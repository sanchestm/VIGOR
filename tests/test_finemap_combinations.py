"""fine_map_region across combinations of data ingredients; the default uses all animals and traits.

Grid: missingness (none / random cells / overlapping projects with no complete animal)
x kinship (none / exact GLS / approx GLS) x genetic factors (none / DataFrame / array /
from a covariance fit) x LD-group prior (equal_group default / none). Separate tests cover
the observed-data auxiliary rankers (no imputation), real covariance-fit objects, the
trait-subset wrapper and the haplotype graph.
"""
import itertools

import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose

import vigor
from vigor import finemap_rankers as fr
from vigor.finemap_priors import resolve_covariance_fit
from vigor.multivariate import fine_map_region

T_NAMES = ["t1", "t2", "t3"]
CAUSAL = "s07"
G_TRUE = np.array([[.5, .3, .1], [.3, .4, .1], [.1, .1, .3]])
E_TRUE = np.array([[1.0, .3, 0.], [.3, 1.0, .2], [0., .2, 1.0]])
LOAD = np.array([[.6, .1], [.5, .2], [.1, .5]])


def _cohort(missing, seed=0, n=180, p=24):
    rng = np.random.default_rng(seed)
    ids = [f"r{i:03d}" for i in range(n)]
    fam = np.repeat(np.arange(n // 6), 6)[:n]
    base = rng.binomial(2, rng.uniform(.2, .5, p), size=(n // 6 + 1, p))[fam]
    X = np.where(rng.random((n, p)) < .5, base, rng.binomial(2, .35, size=(n, p))).astype(float)
    X[:, 1] = X[:, 0]                    # one perfect-LD pair (not the causal SNP)
    X[5, 3] = np.nan                     # a missing genotype call
    A = rng.normal(size=(n, 12)) + rng.normal(size=(n // 6 + 1, 12))[fam]
    K = A @ A.T / 12
    K = K / np.mean(np.diag(K))
    Lk = np.linalg.cholesky(K + 1e-6 * np.eye(n))
    g = Lk @ rng.normal(size=(n, 3)) @ np.linalg.cholesky(G_TRUE).T
    e = rng.normal(size=(n, 3)) @ np.linalg.cholesky(E_TRUE).T
    xc = (X[:, 7] - np.nanmean(X[:, 7])) / np.nanstd(X[:, 7])
    Y = g + e + np.outer(xc, [1.0, .8, -.6])
    if missing == "random":
        Y[rng.random(Y.shape) < .3] = np.nan
    elif missing == "projects":   # 3 overlapping projects; no animal has all three traits
        proj = np.arange(n) % 3
        Y[proj == 0, 2] = np.nan
        Y[proj == 1, 0] = np.nan
        Y[proj == 2, 1] = np.nan
    Y[np.isnan(Y).all(1), 0] = 0.0
    Xd = pd.DataFrame(X, index=ids, columns=[f"s{j:02d}" for j in range(p)])
    Yd = pd.DataFrame(Y, index=ids, columns=T_NAMES)
    return Xd, Yd, pd.DataFrame(K, index=ids, columns=ids)


def _factors(kind):
    if kind is None:
        return {}
    if kind == "frame":
        return {"factor_loadings": pd.DataFrame(LOAD, index=T_NAMES, columns=["Fa", "Fb"])}
    if kind == "array":
        return {"factor_loadings": LOAD}
    fit = {"G": pd.DataFrame(G_TRUE, index=T_NAMES, columns=T_NAMES),
           "E": pd.DataFrame(E_TRUE, index=T_NAMES, columns=T_NAMES),
           "G_spec": {"factor": LOAD, "diag": np.array([.1, .1, .05]), "factor_names": ["Fa", "Fb"]}}
    return {"covariance_fit": fit}


GRID = list(itertools.product(["none", "random", "projects"], [None, "exact", "approx"],
                              [None, "frame", "array", "fit"], ["equal_group", "none"]))


@pytest.mark.parametrize("missing,kin,factors,group", GRID)
def test_fine_map_region_combinations_use_all_data(missing, kin, factors, group):
    X, Y, K = _cohort(missing)
    kw = dict(methods=("bayes",), L=2, use_evidence_priors=False, hdbscan=True,
              ld_group_prior_mode=group, bayes_kwargs={"max_iter": 40, "tol": 1e-4})
    kw.update(_factors(factors))
    if factors != "fit":
        kw.update(G=G_TRUE, E=E_TRUE)
    if kin is not None:
        kw.update(kinship=K, bayes_kwargs={"max_iter": 40, "tol": 1e-4, "gls": kin})
    out = fine_map_region(X, Y, **kw)
    bayes = out["fits"]["bayes"]
    n_any = int(Y.notna().any(axis=1).sum())
    assert out["n_used"] == n_any
    observed_expected = missing != "none" or kin is not None
    assert bayes["likelihood"] == ("observed" if observed_expected else "complete")
    if observed_expected:
        assert bayes["n_used"] == n_any                     # no complete-case deletion
        assert bayes["precision"] == ("iid" if kin is None else kin)
        assert (bayes["n_used_per_trait"] == Y.notna().sum()).all()
    else:
        assert bayes["n_complete"] == len(Y)
    assert_allclose(bayes["alpha"].sum(axis=1), 1.0, atol=1e-9)
    pip = out["ranking"]["bayes_pip"]
    assert pip.between(0, 1).all() and np.isfinite(pip).all()
    gp = out["ranking"]["bayes_group_pip"]
    assert gp.between(0, 1 + 1e-12).all() and (gp >= pip - 1e-9).all()  # a group holds at least its SNP's mass
    if factors is None:
        assert "factor_posterior" not in bayes
    else:
        assert list(bayes["factor_posterior"].columns) == (["F1", "F2"] if factors == "array" else ["Fa", "Fb"])
        assert np.isfinite(bayes["factor_effects"].to_numpy()).all()
    if factors == "fit":
        assert out["covariance_source"].startswith("genetic_varcov_PSD") and "native factors" in out["covariance_source"]
    assert CAUSAL in list(out["ranking"].sort_values("bayes_pip", ascending=False).index[:3])


@pytest.mark.parametrize("aux", ["auto", "complete"])
def test_auxiliary_methods_under_projects_missingness(aux):
    X, Y, _ = _cohort("projects")
    out = fine_map_region(X, Y, G=G_TRUE, E=E_TRUE, methods=("bayes", "ridge", "elasticnet", "sparse_group"), L=2,
                          use_evidence_priors=False, hdbscan=False, compute_linear_shap=False,
                          auxiliary_likelihood=aux, bayes_kwargs={"max_iter": 30, "tol": 1e-4})
    assert out["fits"]["bayes"]["likelihood"] == "observed"
    if aux == "auto":
        assert out["auxiliary_likelihood"] == "observed" and not out["errors"]
        for key, col in [("ridge", "ridge_l2"), ("elasticnet", "elasticnet_l2"), ("sparse_group", "sparse_group_l2")]:
            fit = out["fits"][key]
            assert fit["likelihood"] == "observed" and fit["n"] == len(Y)          # every animal, no imputation
            assert (fit["n_used_per_trait"] == Y.notna().sum()).all()
            assert CAUSAL in fit["ranking"].sort_values(col, ascending=False).snp.head(3).tolist()
    else:
        # No animal has every trait: complete-case rankers cannot run and say so.
        assert out["auxiliary_likelihood"] == "complete"
        assert {"ridge", "elasticnet", "sparse_group"} <= set(out["errors"])


def test_observed_rankers_with_kinship_and_covariates():
    X, Y, K = _cohort("random", seed=2)
    cov = pd.DataFrame({"sex": np.arange(len(Y)) % 2}, index=Y.index)
    out = fine_map_region(X, Y, G=G_TRUE, E=E_TRUE, kinship=K, covariates=cov, methods=("ridge", "sparse_group"),
                          use_evidence_priors=False, hdbscan=False, compute_linear_shap=False)
    assert not out["errors"] and out["auxiliary_likelihood"] == "observed"
    assert out["fits"]["ridge"]["precision"] == "approx"
    assert out["fits"]["sparse_group"]["trait_basis"] == "G"
    assert np.isfinite(out["ranking"]["ridge"]).all()


def _dense_projector(su):
    """Dense P on observed cells (cell order i*t+k) and the per-SNP cell designs D_j."""
    n, t, q = su.n, su.t, su.C.shape[1]
    O = np.isfinite(su.Yb)
    cells = [(i, k) for i in range(n) for k in range(t) if O[i, k]]
    m = len(cells)
    Vinv = np.zeros((m, m))
    pos = {c: a for a, c in enumerate(cells)}
    for i in range(n):
        o = np.flatnonzero(O[i])
        ix = [pos[(i, k)] for k in o]
        Vinv[np.ix_(ix, ix)] = np.linalg.inv(su.E[np.ix_(o, o)])
    Cd = np.zeros((m, t * q))
    for a, (i, k) in enumerate(cells):
        Cd[a, k * q:(k + 1) * q] = su.C[i]
    M = Cd.T @ Vinv @ Cd
    P = Vinv - Vinv @ Cd @ np.linalg.pinv(M) @ Cd.T @ Vinv
    D = np.zeros((su.p, m, t))
    for a, (i, k) in enumerate(cells):
        D[:, a, k] = su.Xs[i]
    y = np.array([su.Yb[i, k] for i, k in cells])
    return P, D, y, Cd, Vinv, M


def test_observed_ranker_operator_matches_dense_gls_and_solvers_meet_optimality():
    rng = np.random.default_rng(11)
    n, p, t = 40, 6, 3
    X = pd.DataFrame(rng.binomial(2, .4, size=(n, p)).astype(float), columns=[f"v{j}" for j in range(p)])
    Y = pd.DataFrame(rng.normal(size=(n, t)) + np.outer(X["v2"] - X["v2"].mean(), [.7, .4, .0]), columns=["a", "b", "c"])
    Y = Y.mask(rng.random((n, t)) < .3)
    Y.iloc[Y.isna().all(axis=1).to_numpy(), 0] = .1
    cov = rng.normal(size=(n, 1))
    su = fr._ranker_setup(X, Y, covariates=cov, E=E_TRUE, G=None, kinship=None, n_calibration=0,
                          solver_tol=1e-8, solver_maxiter=100)
    P, D, y, Cd, Vinv, M = _dense_projector(su)
    prob = fr._Problem(su.Xs, su.op, np.eye(t))
    T = rng.normal(size=(p, t))
    mu_cells = np.einsum("jat,jt->a", D, T)
    assert_allclose(prob.hess(T), np.einsum("jat,ab,b->jt", D, P, mu_cells) / n, atol=1e-10)
    assert_allclose(prob.b, np.einsum("jat,ab,b->jt", D, P, y) / n, atol=1e-10)
    # GLS fixed effects (trait-major, covariate-minor) recovered by the operator.
    U = su.op.fixed_effects(su.Yb)
    assert_allclose(U.ravel(), np.linalg.pinv(M) @ Cd.T @ Vinv @ y, atol=1e-10)
    # Ridge normal equations and group-lasso KKT conditions.
    Tr, _ = fr._ridge_cg(prob, .05, None, tol=1e-12, maxiter=2000)
    assert_allclose(prob.hess(Tr) + .05 * Tr, prob.b, atol=1e-9)
    L = prob.lipschitz(0)
    lv, lr = .6 * float(np.linalg.norm(prob.b, axis=1).max()), .01
    Tl, _ = fr._fista(prob, L, [], lv, 0.0, lr, None, max_iter=20000, tol=1e-12)
    grad = prob.hess(Tl) - prob.b + lr * Tl
    norms = np.linalg.norm(Tl, axis=1)
    assert (norms == 0).any() and (norms > 0).any()
    for j in range(p):
        if norms[j] > 0:
            assert_allclose(grad[j] + lv * Tl[j] / norms[j], 0.0, atol=1e-6)
        else:
            assert np.linalg.norm(grad[j]) <= lv * (1 + 1e-6)
    groups = [np.array([0, 1, 2]), np.array([3, 4, 5])]
    Tg, _ = fr._fista(prob, L, groups, 0.0, 10 * lv, 0.0, None, max_iter=100)
    assert not np.any(Tg)                     # above the group bound everything is zero
    assert fr._alpha_max(prob, groups, .45, .35) == pytest.approx(
        min(np.linalg.norm(prob.b, axis=1).max() / .45, max(np.linalg.norm(prob.b[g]) for g in groups) / .35))


def test_observed_lightgbm_leaves_unobserved_cells_unexplained():
    pytest.importorskip("lightgbm")
    X, Y, _ = _cohort("projects", seed=4)
    z = fr.observed_lightgbm_finemap(X, Y, E=E_TRUE, n_splits=3)
    S = z["oof_shap"]
    assert S.shape == (len(Y), X.shape[1], 3)
    assert (np.isnan(S[:, 0, :]) == Y.isna().to_numpy()).all()
    assert (z["n_used_per_trait"] == Y.notna().sum()).all() and not z["skipped_traits"]
    assert CAUSAL in z["ranking"].snp.head(3).tolist()


def test_real_decompose_ge_and_native_sparse_fa_fits_are_resolved():
    X, Y, K = _cohort("random", seed=3)
    dec = vigor.decompose_GE(pd.DataFrame(G_TRUE, index=T_NAMES, columns=T_NAMES),
                             pd.DataFrame(E_TRUE, index=T_NAMES, columns=T_NAMES), rank_G=2, rank_E=2)
    r = resolve_covariance_fit(dec, T_NAMES)
    assert r["factor_loadings"].shape == (3, 2) and r["G"] is not None and r["E"] is not None
    native = vigor.genetic_varcov_PSD(K, Y, rank_G=2, rank_E=2, factor_structure_G="sparse_fa",
                                      factor_structure_E="sparse_fa", n_boot=0, progress=False)
    rn = resolve_covariance_fit(native, T_NAMES)
    assert rn["G"].shape == (3, 3) and rn["E"].shape == (3, 3)
    out = fine_map_region(X, Y, covariance_fit=native, kinship=K, methods=("bayes",), L=2,
                          use_evidence_priors=False, bayes_kwargs={"max_iter": 30, "tol": 1e-4})
    assert out["fits"]["bayes"]["precision"] == "approx"
    if rn["factor_loadings"] is not None:
        assert "factor_posterior" in out["fits"]["bayes"]


def test_wrapper_trait_subset_aligns_fit_by_label_and_reports_usage():
    X, Y, _ = _cohort("projects", seed=5)
    fit = {"G": pd.DataFrame(G_TRUE, index=T_NAMES, columns=T_NAMES),
           "E": pd.DataFrame(E_TRUE, index=T_NAMES, columns=T_NAMES)}
    res = vigor.fine_map_region(X, Y, trait_subset=["t3", "t1"], covariance_fit=fit, methods=("bayes",), L=2,
                                use_evidence_priors=False, bayes_kwargs={"max_iter": 30, "tol": 1e-4})
    assert res.metadata["selected_traits"] == ["t3", "t1"]
    assert res.metadata["n_used_samples"] == int(Y[["t3", "t1"]].notna().any(axis=1).sum())
    E_used = res.fits["bayes"]["residual_covariance"]
    assert_allclose(E_used.loc["t3", "t1"], E_TRUE[2, 0])
    assert E_used.loc["t3", "t3"] == pytest.approx(E_TRUE[2, 2])


def test_haplotype_graph_adds_joint_candidates():
    xr = pytest.importorskip("xarray")
    rng = np.random.default_rng(8)
    n, p = 120, 12
    ids = [f"h{i:03d}" for i in range(n)]
    founders_h = rng.integers(0, 2, size=(4, p)).astype(np.uint8)
    hap = founders_h[rng.integers(0, 4, size=(n, 2))]            # n x 2 x p phased haplotypes
    snps = [f"s{j:02d}" for j in range(p)]
    variants = pd.DataFrame({"chrom": "1", "pos": np.arange(1, p + 1) * 10, "ref": "A", "alt": "G"}, index=snps)
    Xh = xr.DataArray(hap, dims=("iid", "haplotype", "snp"),
                      coords={"iid": ids, "haplotype": [0, 1], "snp": snps})
    founders = pd.DataFrame(founders_h * 2, index=[f"F{k}" for k in range(4)], columns=snps)
    graph = vigor.build_haplotype_radix_dag(Xh, founders, variants=variants, window_bounds=(1, 10 * p + 10),
                                            hdbscan_min_cluster_size=2, hdbscan_min_samples=1)
    X = pd.DataFrame(hap.sum(axis=1).astype(float), index=ids, columns=snps)
    Y = pd.DataFrame(rng.normal(size=(n, 2)) + np.outer(X["s04"] - X["s04"].mean(), [.8, .5]),
                     index=ids, columns=["a", "b"])
    Y.iloc[::4, 1] = np.nan
    out = fine_map_region(X, Y, methods=("bayes",), L=2, use_evidence_priors=False, haplotype_graph=graph,
                          bayes_kwargs={"max_iter": 30, "tol": 1e-4})
    feats, _, meta = vigor.haplotype_graph_features(graph)
    if feats.shape[1]:
        hp = out["fits"]["bayes_haplotype"]["haplotype_pip"]
        assert len(hp) and hp.between(0, 1).all()
        assert out["ranking"]["joint_snp_pip"].between(0, 1).all()
        assert out["fits"]["bayes_haplotype"]["likelihood"] == "observed"
    else:
        assert "bayes_haplotype" not in out["fits"]


def test_native_loadings_keep_stored_order_and_sign():
    L = np.array([[-.2, .7], [-.1, .6], [-.9, .0]])   # canonicalisation would flip/reorder these
    fit = {"G": pd.DataFrame(G_TRUE, index=T_NAMES, columns=T_NAMES),
           "E": pd.DataFrame(E_TRUE, index=T_NAMES, columns=T_NAMES), "G_spec": {"factor": L, "diag": [.1, .1, .1]}}
    r = resolve_covariance_fit(fit, ["t3", "t1", "t2"])
    assert_allclose(r["factor_loadings"].loc["t3"].to_numpy(), L[2])
    assert list(r["factor_loadings"].columns) == ["F1", "F2"]


def test_unlabelled_decomposition_is_read_by_position_and_bare_matrix_is_rejected():
    dec = vigor.decompose_GE(G_TRUE, E_TRUE, rank_G=2, rank_E=2)   # numpy inputs -> RangeIndex labels
    r = resolve_covariance_fit(dec, T_NAMES)
    assert list(r["E"].index) == T_NAMES and np.isfinite(r["E"].to_numpy()).all()
    assert_allclose(np.diag(r["E"].to_numpy()), np.diag(E_TRUE), rtol=1e-6)  # preserve_diag=True
    assert list(r["factor_loadings"].index) == T_NAMES
    with pytest.raises(TypeError, match="covariance_fit"):
        resolve_covariance_fit(pd.DataFrame(G_TRUE, index=T_NAMES, columns=T_NAMES), T_NAMES)


def test_wrapper_subsets_array_loadings_and_consensus_ignores_group_pip():
    X, Y, _ = _cohort("random", seed=6)
    res = vigor.fine_map_region(X, Y, trait_subset=["t3", "t1"], G=G_TRUE, E=E_TRUE, factor_loadings=LOAD,
                                methods=("bayes",), L=2, use_evidence_priors=False,
                                bayes_kwargs={"max_iter": 30, "tol": 1e-4})
    assert list(res.fits["bayes"]["factor_effects"].columns) == ["F1", "F2"]
    rk = res.ranking
    assert "bayes_group_pip" in rk
    # The consensus is the mean percentile of independent method scores; group PIP is not a vote.
    assert_allclose(rk.consensus_score.to_numpy(), rk.bayes_pip.rank(pct=True).fillna(0.).to_numpy())
