"""Observed-data GLS fine mapping, prior families and EB weights (independent dense oracles)."""
import warnings

import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose
from scipy.special import logsumexp
from scipy.stats import multivariate_normal

from vigor.finemap_priors import (build_prior_family, calibrate_functional_priors, loco_prior_weights,
                                  pool_prior_weights)
from vigor.multivariate import multitrait_bayes_finemap


def _dense_projector(Y, E, C, K=None, G=None):
    """P on observed cells (sample-major), built directly from V and the fixed-effect design."""
    n, t = Y.shape
    cells = np.flatnonzero(np.isfinite(Y).ravel())
    V = np.kron(np.eye(n), E) if K is None else np.kron(K, G) + np.kron(np.eye(n), E)
    V = V[np.ix_(cells, cells)]
    Cf = np.kron(C, np.eye(t))[cells]
    Vi = np.linalg.inv(V)
    P = Vi - Vi @ Cf @ np.linalg.pinv(Cf.T @ Vi @ Cf) @ Cf.T @ Vi
    return P, cells


def _standardize(X):
    mu = np.nanmean(X, axis=0)
    Xi = np.where(np.isfinite(X), X, mu)
    return (Xi - mu) / Xi.std(axis=0)


def _oracle_alpha(Y, X, P, cells, priors, weights, pi):
    t = Y.shape[1]
    Xs = _standardize(X)
    y = Y.ravel()[cells]
    la, S, H = [], [], []
    for j in range(X.shape[1]):
        D = np.kron(Xs[:, [j]], np.eye(t))[cells]
        s = D.T @ P @ y
        h = D.T @ P @ D
        S.append(s)
        H.append(h)
        base = multivariate_normal.logpdf(s, cov=h)
        terms = [multivariate_normal.logpdf(s, cov=h + h @ W @ h) - base + np.log(w)
                 for W, w in zip(priors, weights) if w > 0]
        la.append(np.log(pi[j]) + logsumexp(terms))
    la = np.asarray(la)
    return np.exp(la - logsumexp(la)), np.asarray(S), np.asarray(H)


def _data(seed, n=80, t=3, p=6, missing=.3):
    rng = np.random.default_rng(seed)
    ids = [f"a{i}" for i in range(n)]
    X = rng.binomial(2, .4, size=(n, p)).astype(float)
    X[3, 1] = np.nan
    E = np.array([[1.0, .4, .1], [.4, 1.2, .3], [.1, .3, .9]])[:t, :t]
    Y = rng.multivariate_normal(np.zeros(t), E, n) + np.outer(X[:, 2] - X[:, 2].mean(), [.6, -.3, .2][:t])
    Y[rng.random((n, t)) < missing] = np.nan
    Y[np.isnan(Y).all(1), 0] = 0.1  # every animal keeps one trait
    cov = rng.normal(size=n)
    Y[:, 0] += .5 * cov
    return (pd.DataFrame(X, index=ids, columns=[f"s{j}" for j in range(p)]),
            pd.DataFrame(Y, index=ids, columns=[f"t{k}" for k in range(t)]), E, pd.Series(cov, index=ids))


def test_iid_observed_likelihood_matches_dense_oracle_with_missing_cells_and_covariates():
    X, Y, E, cov = _data(5)
    pi = np.array([1, 2, 1, 1, 3, 1], float)
    fit = multitrait_bayes_finemap(X, Y, E=E, covariates=cov.to_frame("c"), L=1, max_iter=3,
                                   prior_weights=pi, mixture_weight_mode="fixed", likelihood="observed")
    assert fit["likelihood"] == "observed" and fit["precision"] == "iid"
    C = np.column_stack([np.ones(len(Y)), cov.to_numpy()])
    P, cells = _dense_projector(Y.to_numpy(), E, C)
    priors = list(fit["prior_covariances"].values())
    w = fit["prior_mixture_weights"].to_numpy()
    expected, S, H = _oracle_alpha(Y.to_numpy(), X.to_numpy(), P, cells, priors, w, pi / pi.sum())
    assert_allclose(fit["score"].to_numpy(), S, rtol=1e-9, atol=1e-10)
    assert_allclose(fit["alpha"].iloc[0].to_numpy(), expected, rtol=1e-8, atol=1e-12)
    assert fit["n_used"] == len(Y) and fit["n_complete"] == int(Y.notna().all(1).sum())
    assert (fit["n_used_per_trait"] == Y.notna().sum()).all()


def test_exact_gls_with_kinship_matches_dense_oracle():
    X, Y, E, _ = _data(11, n=60, t=2)
    rng = np.random.default_rng(3)
    A = rng.normal(size=(len(Y), 15))
    K = A @ A.T / 15 + .2 * np.eye(len(Y))
    G = np.array([[.5, .2], [.2, .4]])
    fit = multitrait_bayes_finemap(X, Y, G=G, E=E, kinship=pd.DataFrame(K, index=Y.index, columns=Y.index),
                                   gls="exact", L=1, max_iter=3, mixture_weight_mode="fixed",
                                   solver_tol=1e-12, likelihood="observed")
    assert fit["precision"] == "exact"
    P, cells = _dense_projector(Y.to_numpy(), E, np.ones((len(Y), 1)), K=K, G=G)
    priors = list(fit["prior_covariances"].values())
    w = fit["prior_mixture_weights"].to_numpy()
    expected, S, _ = _oracle_alpha(Y.to_numpy(), X.to_numpy(), P, cells, priors, w, np.full(X.shape[1], 1 / X.shape[1]))
    assert_allclose(fit["score"].to_numpy(), S, rtol=1e-6, atol=1e-8)
    assert_allclose(fit["alpha"].iloc[0].to_numpy(), expected, rtol=1e-5, atol=1e-9)
    approx = multitrait_bayes_finemap(X, Y, G=G, E=E, kinship=pd.DataFrame(K, index=Y.index, columns=Y.index),
                                      gls="approx", L=1, max_iter=3, likelihood="observed")
    assert approx["precision"] == "approx" and approx["calibration"]["n_snps"] > 0
    assert np.isfinite(approx["calibration"]["median_abs_log_diag_ratio"])
    # LOCO-BLUP residualisation keeps the score exact (P_E y* = P y); only H is approximated.
    assert_allclose(approx["score"].to_numpy(), S, rtol=1e-6, atol=1e-8)


def test_no_animal_with_all_traits_is_still_fine_mapped():
    rng = np.random.default_rng(21)
    n, p, t = 600, 40, 3
    X = rng.binomial(2, rng.uniform(.2, .5, p), size=(n, p)).astype(float)
    Y = rng.normal(size=(n, t)) + np.outer(X[:, 7] - X[:, 7].mean(), [.5, .4, -.4])
    mask = np.zeros((n, t), bool)
    mask[np.arange(n), np.arange(n) % t] = True  # each animal observes exactly one trait
    Y[~mask] = np.nan
    Xd = pd.DataFrame(X, columns=[f"s{j}" for j in range(p)])
    Yd = pd.DataFrame(Y, columns=["a", "b", "c"])
    fit = multitrait_bayes_finemap(Xd, Yd, E=np.eye(t), L=2, max_iter=50)
    assert fit["likelihood"] == "observed"
    assert fit["pip"].iloc[0].snp == "s7"
    with pytest.raises(ValueError):
        multitrait_bayes_finemap(Xd, Yd, L=2, likelihood="complete")


def test_perfect_ld_duplicates_get_identical_evidence_observed():
    X, Y, E, _ = _data(8)
    X["dup"] = X["s2"]
    fit = multitrait_bayes_finemap(X, Y, E=E, L=2, max_iter=30, likelihood="observed")
    assert_allclose(fit["alpha"]["dup"], fit["alpha"]["s2"], rtol=1e-10, atol=1e-14)


def test_prior_family_structure_and_trait_units():
    names = ["a", "b", "c"]
    Lf = pd.DataFrame({"F1": [1.0, .8, 0.0], "F2": [0.0, .2, .9]}, index=names)
    fam = build_prior_family(names, G=np.diag([.5, .4, .3]) + .1, E=np.eye(3), factor_loadings=Lf,
                             factor_specific=[.1, .1, .2], scales=(.1,))
    shapes = set(fam.shape)
    assert {"singleton:a", "singleton:b", "singleton:c", "E_shaped", "G", "factor:F1", "factor:F2",
            "factor_mix", "specific", "independent", "null"} <= shapes
    assert not any(s.startswith("axis") for s in shapes)
    assert sorted(f for f in fam.factor if f) == ["F1", "F2"]
    assert fam.init_weights.sum() == pytest.approx(1.0)
    fams = pd.Series(fam.init_weights).groupby(np.asarray(fam.family)).sum()
    assert np.allclose(fams.to_numpy(), fams.iloc[0])  # uniform over families, not components
    for W, s, sh in zip(fam.covariances, fam.scales, fam.shape):
        if sh == "null":
            assert not W.any()
        else:  # largest per-trait variance fraction equals the scale
            assert (np.diag(W) / fam.trait_variance).max() == pytest.approx(s)
    generic = build_prior_family(names, Y=np.random.default_rng(0).normal(size=(50, 3)) * [1, 10, 100])
    assert "G" not in set(generic.shape) and "singleton:c" in set(generic.shape)


def test_pooled_and_loco_weights():
    X, Y, E, _ = _data(2)
    f1 = multitrait_bayes_finemap(X, Y, E=E, L=2, max_iter=20, likelihood="observed")
    f2 = multitrait_bayes_finemap(X.iloc[:, ::-1], Y, E=E, L=2, max_iter=20, likelihood="observed")
    w = pool_prior_weights([f1, f2])
    assert w.sum() == pytest.approx(1.0) and set(w.index) == set(f1["prior_mixture_weights"].index)
    loco = loco_prior_weights({"1": [f1], "2": [f2]})
    assert set(loco) == {"1", "2"}
    refit = multitrait_bayes_finemap(X, Y, E=E, L=2, max_iter=20, likelihood="observed",
                                     prior_mixture_weights=w, mixture_weight_mode="fixed")
    assert_allclose(refit["prior_mixture_weights"].reindex(w.index), w, rtol=1e-12)


def test_functional_priors_are_learned_on_other_chromosomes():
    rng = np.random.default_rng(4)
    snps = [f"c{c}_{j}" for c in range(3) for j in range(200)]
    chrom = pd.Series([s.split("_")[0] for s in snps], index=snps)
    coding = pd.Series(rng.random(len(snps)) < .2, index=snps)  # > 10% so the top decile is all coding
    pip = np.where(coding, rng.uniform(.2, .9, len(snps)), rng.uniform(0, .02, len(snps)))
    fits = [{"pip": pd.DataFrame({"snp": snps, "pip": pip})}]
    out = calibrate_functional_priors(coding.to_frame("coding"), fits, chrom)
    w = out["prior_weights"]
    assert w[coding].mean() > 3 * w[~coding].mean()
    assert (out["heldout_enrichment"] > 1).all()
    assert set(out["coefficients"].index) == {"c0", "c1", "c2"}


def test_complete_case_drop_warns():
    X, Y, E, _ = _data(9, missing=.5)
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        try:
            multitrait_bayes_finemap(X, Y, L=1, max_iter=5, likelihood="complete")
        except ValueError:
            pass  # may also have too few complete rows; the warning comes first
    assert any("complete-case fine mapping drops" in str(r.message) for r in rec)


def test_array_factor_loadings_give_named_factor_outputs():
    X, Y, E, _ = _data(13)
    Lf = np.array([[1.0, 0.0], [.7, .3], [0.0, 1.0]])
    fit = multitrait_bayes_finemap(X, Y, E=E, L=2, max_iter=20, likelihood="observed", factor_loadings=Lf)
    assert list(fit["factor_posterior"].columns) == ["F1", "F2"]
    assert list(fit["factor_effects"].columns) == ["F1", "F2"]
    assert np.isfinite(fit["factor_effects"].to_numpy()).all()
